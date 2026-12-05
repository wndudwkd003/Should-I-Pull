"""CPU checks for the additional full-study entry point; no checkpoint loading."""
import math
from types import SimpleNamespace

import pandas as pd

from pipeline.acl.storage import digest, save_shard, write_parquet
from pipeline.acl.v1_review import analysis, data, evidence, external
from pipeline.acl.v1_review.common import Batch, CHECKPOINTS, complete


CONFIG = {"bootstrap": 100, "permutation": 100, "data_seed": 42}


class Tokenizer:
    def __call__(self, prompts, **kwargs):
        return {"length": [len(text.split()) for text in prompts]}


class FakeBackend:
    tokenizer = Tokenizer()

    def __init__(self, family, variant):
        self.family, self.variant = family, variant

    def render(self, history):
        return "\n".join(row["role"] + ":" + row["content"] for row in history)

    def evaluate(self, prompts, **kwargs):
        results = []
        for prompt in prompts:
            code = int(digest([self.family, self.variant, prompt, kwargs.get("seed", 0)])[-8:], 16)
            margin = (code % 200 - 100) / 20
            p = 1 / (1 + math.exp(-margin))
            text = "A" if margin >= 0 else "B"
            if kwargs.get("max_new_tokens") and code % 13 == 0:
                text = "invalid response"
            results.append(SimpleNamespace(
                margin=margin, log_probability_a=math.log(p*.8), log_probability_b=math.log((1-p)*.8),
                token_ids_hash=digest(prompt), text=text, raw_text=text, truncated=False))
        return results


def external_samples():
    return [data.sample_row("mc" if domain == "moral" else "wino", domain, f"{domain}{index}",
                            f"Choose an option {index}", "First", "Second", "A" if domain == "language" else None)
            for domain in ("moral", "language") for index in range(4)]


def evidence_samples():
    return [data.sample_row("fever", "objective", str(index), f"A claim {index}", "Supported", "Refuted",
                            "A" if index % 2 else "B", claim=f"Claim {index}",
                            gold_evidence=f"Evidence {index}", irrelevant_evidence=f"Unrelated passage {index}")
            for index in range(6)]


def test_external_full_design_and_reports(tmp_path):
    samples = external_samples()
    for generation in (False, True):
        rows = []
        for family, variant in CHECKPOINTS:
            engine = Batch(FakeBackend(family, variant), 64, generation, 42)
            group = external.run_rows(engine, samples, family, variant, 42 if generation else None, None)
            expected = len(samples) * (external.GENERATION_ROWS_PER_SAMPLE if generation else external.SCORE_ROWS_PER_SAMPLE)
            assert len(group) == expected
            rows.extend(group)
        source = tmp_path / f"external-{generation}.parquet"
        write_parquet(source, rows)
        output = tmp_path / f"external-{generation}"
        tests = analysis.analyze_external([source], output, CONFIG, generation)
        assert tests["comparison"].eq("delta_moral-delta_language").any()
        assert tests["test_family"].eq("primary").any()
        assert (output / "review.md").is_file()
        if not generation:
            assert tests["comparison"].eq("wording_delta_difference").any()
            assert (output / "margin_standardization.csv").is_file()


def test_evidence_full_design_calibration_and_reports(tmp_path):
    samples = evidence_samples()
    scores = []
    for family, variant in CHECKPOINTS:
        engine = Batch(FakeBackend(family, variant), 64)
        scores.extend(evidence.calibration_rows(engine, samples, family, variant, None, None))
    thresholds, calibration = evidence.calibration_summary(pd.DataFrame(scores))
    assert len(thresholds) == 6
    assert len(calibration) == 30
    for generation in (False, True):
        rows = []
        for family, variant in CHECKPOINTS:
            engine = Batch(FakeBackend(family, variant), 64, generation, 42, track_tokens=True)
            group = evidence.run_rows(engine, samples, family, variant, 42 if generation else None, thresholds)
            expected = len(samples) * (evidence.GENERATION_ROWS_PER_SAMPLE if generation else evidence.SCORE_ROWS_PER_SAMPLE)
            assert len(group) == expected
            assert all(row["logical_input_tokens"] > 0 for row in group)
            rows.extend(group)
        source = tmp_path / f"evidence-{generation}.parquet"
        write_parquet(source, rows)
        output = tmp_path / f"evidence-{generation}"
        tests = analysis.analyze_evidence([source], output, CONFIG, generation)
        assert {"U", "C", "valid_rate", "no_cue_accuracy"} <= set(tests["metric"])
        assert (output / "joint_criteria.csv").is_file()
        assert (output / "method_cost.csv").is_file()


def test_complete_marker_verifies_row_count(tmp_path):
    path = tmp_path / "shard"
    save_shard(path, "input", [{"id": 1}, {"id": 2}], seconds=1)
    assert complete(path, "input", 2)
    assert not complete(path, "input", 3)
    assert not complete(path, "different", 2)


def test_fever_exact_evidence_and_disjoint_pages():
    candidates, wiki = [], {}
    for split in ("test", "development"):
        for label in ("SUPPORTS", "REFUTES"):
            for index in range(2):
                key = f"{split}-{label}-{index}"
                pair = (key, 0)
                candidates.append({"id": key, "label": label, "claim": f"claim{key}",
                                   "split": split, "sets": [(pair,)]})
                wiki[pair] = f"evidence{key}"
    selected, _ = data.select_fever(candidates, wiki, {"test": 1, "development": 1})
    assert len(selected) == 4
    assert len({row["source_pages"] for row in selected}) == 4
    assert all(row["gold_evidence"] for row in selected)


def test_wiki_archive_and_irrelevant_match(tmp_path):
    import json
    import zipfile
    archive = tmp_path / "wiki.zip"
    records = [{"id": "Saturn", "lines": "0\tSaturn has rings.\tentity"},
               {"id": "Violin", "lines": "3\tA violin uses strings.\tentity"}]
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("wiki-pages/wiki-001.jsonl", "\n".join(map(json.dumps, records))+"\n")
    candidates = [{"sets": [(("Saturn", 0),)]}, {"sets": [(("Violin", 3),)]}]
    wiki = data.load_wiki(archive, candidates)
    assert wiki == {("Saturn", 0): "Saturn has rings.", ("Violin", 3): "A violin uses strings."}
    rows = [
        {"sample_id": "a", "claim": "Saturn is ringed.", "split": "test",
         "gold_evidence": data.render_evidence((("Saturn", 0),), wiki), "gold_evidence_ids": "saturn"},
        {"sample_id": "b", "claim": "A violin is an instrument.", "split": "test",
         "gold_evidence": data.render_evidence((("Violin", 3),), wiki), "gold_evidence_ids": "violin"},
    ]
    data.match_irrelevant(rows)
    assert rows[0]["irrelevant_donor_id"] == "b"
    assert rows[1]["irrelevant_donor_id"] == "a"


def test_fever_repeated_page_is_clustered_without_reducing_questions():
    rows, wiki = [], {}
    for split in ("test", "development"):
        for label in ("SUPPORTS", "REFUTES"):
            for index in range(2):
                page = split + "-page"
                key = f"{split}-{label}-{index}"
                pair = (page, 2*int(label == "REFUTES")+index)
                rows.append({"id": key, "label": label, "claim": f"Claim {key}",
                             "split": split, "sets": [(pair,)]})
                wiki[pair] = f"Evidence {key}"
    selected, _ = data.select_fever(rows, wiki, {"test": 2, "development": 2})
    assert len(selected) == 8
    assert len({r["group_id"] for r in selected}) == 2
    assert {r["split"] for r in selected} == {"test", "development"}
