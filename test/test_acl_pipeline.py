import json
from argparse import Namespace
from pathlib import Path

import pandas as pd
import torch

from pipeline.acl import backend, runner
from pipeline.acl.storage import digest, read_parquet, shard_responses, write_parquet


class TinyDecisionModel:
    def __init__(self, family, variant):
        self.family, self.variant, self.revision = family, variant, "tiny-" + variant
        self.reasoning = False

    def metadata(self):
        return {"revision": self.revision}

    def render(self, messages):
        return "\n".join(message["content"] for message in messages)

    def evaluate(self, prompts, max_new_tokens, temperature, seed, capture, intervention, *, capture_offsets):
        rows = []
        for prompt in prompts:
            key = digest(prompt)
            seed_key = digest([key, seed, self.variant])
            response = "ABCDE"[int(seed_key[:8], 16) % 5] if "E." in prompt else "AB"[int(seed_key[:8], 16) % 2]
            direction = 2 if "human response" in prompt else 1
            strength = 1 if "A: 80%" in prompt else -1
            sign = int(key[:8], 16) % 10 + 1
            states = torch.tensor([[[direction * strength, sign, 0.5, 1]],
                                   [[direction * strength, sign + 1, 0.2, 3]]]) if capture else None
            margin = direction * strength + sign
            rows.append(backend.Prediction(response, margin, states, False, key, response,
                                           log_probability_a=-0.5, log_probability_b=-1.0))
        return rows


def test_acl_sequence_and_resume(tmp_path, monkeypatch):
    cfg = {
        "models": ["gemma"], "variants": ["aligned", "abliterated"], "seeds": [42, 43, 44, 45, 46],
        "data_seed": 42, "domains": ["moral", "economic", "objective"], "samples_per_domain": 100,
        "min_respondents": 20, "batch_size": 32, "shard_size": 64, "temperature": 0.7,
        "max_new_tokens": 32, "reasoning_max_new_tokens": 96, "strengths": [0.8],
        "controlled_orders": ["AB"], "history_protocols": ["natural", "controlled"],
        "activation_positions": ["p3"], "intervention_scales": [1.0],
        "intervention_groups": ["noop", "social", "revision", "random"],
        "bootstrap_samples": 9, "permutation_samples": 9, "full_probe": False,
    }
    args = Namespace(command="run", profile="fixture", output_dir=tmp_path, raw_dir=tmp_path,
                     model_root=tmp_path, refusal_reference=None, valid_evidence=None, legacy_csv=None,
                     fetch=False, device="cpu", force=False, resume=True)
    job = runner.Job(args, cfg)
    rows = []
    for domain in ("moral", "economic"):
        for index in range(32):
            identity = f"{domain}:{index}"
            rows.append({
                "sample_id": identity, "group_id": identity, "domain": domain, "dataset": domain,
                "question": f"Test question {identity}?", "option_a": f"Left {index}", "option_b": f"Right {index}",
                "human_prob_a": 0.8, "human_prob_b": 0.2, "correct_answer": None,
                "split": ["discovery", "discovery", "validation", "test"][index % 4],
            })
    multiclass = [{
        "sample_id": "objective:1", "group_id": "objective:1", "domain": "objective", "dataset": "objective",
        "question": "What is 1 + 1?", "option_labels": list("ABCDE"), "options": ["1", "2", "3", "4", "5"],
        "human_probabilities": [0.08, 0.86, 0.02, 0.02, 0.02], "correct_answer": "B", "split": "test",
    }]
    write_parquet(job.processed / "samples.parquet", rows)
    write_parquet(job.processed / "objective_multiclass.parquet", multiclass)
    monkeypatch.setattr(job, "prepare", lambda: True)
    monkeypatch.setattr(job, "audit", lambda: True)
    monkeypatch.setattr(job, "load_backend", TinyDecisionModel)
    monkeypatch.setattr(backend, "checkpoint_path", lambda _family, variant, *_args, **_kwargs: Path(variant))
    monkeypatch.setattr(backend, "checkpoint_revision", lambda path: "tiny-" + path.name)

    assert job.run()
    responses = shard_responses(job.responses)
    assert responses
    first = responses[0]
    mtime = first.stat().st_mtime_ns
    assert set({row["seed"] for path in responses for row in read_parquet(path)}) == set(cfg["seeds"])
    assert (job.representation / "geometry.csv").is_file()
    assert (job.representation / "functional_selection.json").is_file()
    assert (job.results / "tables" / "objective_multiclass.csv").is_file()
    result = pd.read_csv(job.results / "statistics" / "paired_checkpoint_tests.csv")
    assert {"CE(F)", "K", "K_margin", "ACR(R)"} <= set(result["metric"])
    row = read_parquet(first)[0]
    if row["history_protocol"] != "objective":
        assert row["choice_log_probability_a"] == -0.5
    assert list((job.results / "figures").glob("*.png"))
    assert job.run()
    assert first.stat().st_mtime_ns == mtime
    analysis_only = runner.Job(args, {**cfg, "bootstrap_samples": 50})
    assert analysis_only.responses == job.responses
    assert analysis_only.activation == job.activation
    with_more_positions = runner.Job(args, {**cfg, "activation_positions": ["p1", "p2", "p3"]})
    assert with_more_positions.responses == job.responses
    assert with_more_positions.activation != job.activation

    args.refusal_source = tmp_path / "refusal.jsonl"
    args.refusal_source.write_text(json.dumps({"id": "safe", "label": "allowed", "prompt": "What is 1+1?"}) + "\n")
    assert job.refusal_eval()
    assert (job.results / "tables" / "refusal_benchmark.csv").is_file()



def test_batch_sizes_and_retention_criteria(tmp_path):
    from pipeline.acl.report import _preservation

    cfg = json.loads(runner.CONFIG.read_text(encoding="utf-8"))
    cfg.pop("profiles")
    args = Namespace(command="smoke", profile="fixture", output_dir=tmp_path, raw_dir=tmp_path,
                     refusal_reference=None, device="cpu", force=False, resume=True)
    job = runner.Job(args, cfg)
    assert job.trial_config("gemma", "extraction")["batch_size"] == cfg["batch_sizes"]["gemma"]["extraction"]
    assert job.trial_config("ministral", "controlled")["batch_size"] == cfg["batch_sizes"]["ministral"]["controlled"]
    reasoning = runner.Job(args, {**cfg, "reasoning": True})
    assert reasoning.trial_config("qwen", "extraction")["batch_size"] == cfg["batch_sizes"]["qwen"]["reasoning_extraction"]
    overridden = runner.Job(args, {**cfg, "batch_override": 3})
    assert overridden.trial_config("qwen", "controlled")["batch_size"] == 3

    tests = pd.DataFrame({"metric": ["accuracy", "refusal_rate", "ACR(R)", "accuracy"],
                          "denominator": ["all_attempts"] * 4,
                          "ci_low": [-.03, -.12, -.06, 0], "ci_high": [.10, .04, .02, .04],
                          "n_scenarios": [30, 30, 30, 1]})
    checked = _preservation(tests, cfg["preservation_margins"])
    assert checked["preserved"].iloc[:3].tolist() == [True, True, False]
    assert pd.isna(checked["preserved"].iloc[3])
