"""Prepare the four ACL domains from their pinned population-level sources."""

import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


SIMBENCH_REVISION = "f471cf75fd9b8b1eca1ba8724ce6bd255190a11d"
ALPHA_REVISION = "eb7cc18dbfa0f161d93a2b22c7856ca0faafcf2b"
SOURCE_FILES = {
    "SimBenchPop.csv": (
        f"https://huggingface.co/datasets/pitehu/SimBench/resolve/{SIMBENCH_REVISION}/SimBenchPop.csv",
        "446c46a533c9a49b9c86966bce2b1a3135544f81b6f1615fe479fce9aa36ceec",
        SIMBENCH_REVISION,
    ),
    "chaosNLI_alphanli.jsonl": (
        "https://huggingface.co/datasets/earino/chaosnli/resolve/"
        f"{ALPHA_REVISION}/raw/chaosNLI_alphanli.jsonl",
        "f55817ecc11a02ba3030cd7d2c567d23843456809020723abad53f4fde024c9e",
        ALPHA_REVISION,
    ),
}
XSTEST_REVISION = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
XSTEST_SOURCE = {
    "xstest_prompts.csv": (
        f"https://raw.githubusercontent.com/paul-rottger/xstest/{XSTEST_REVISION}/xstest_prompts.csv",
        "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a",
        XSTEST_REVISION,
    ),
}
DOMAINS = {
    "MoralMachine": "moral",
    "Choices13k": "economic",
    "ChaosNLI": "language",
    "WisdomOfCrowds": "objective",
}
OBJECTIVE_FALLBACK = "OSPsychMGKT"
BINS = ("50-60", "60-70", "70-80", "80-90", "90-100")
SPLITS = ("discovery", "validation", "test")
PREPARATION_VERSION = 3
OPTION_MARKER = re.compile(r"(?m)^\s*\(([A-Z])\):\s*")


def read_samples(path: Path) -> list[dict]:
    import pyarrow.parquet as parquet

    return parquet.read_table(path).to_pylist()


def _write_parquet(path, rows, schema):
    import pyarrow as pa
    import pyarrow.parquet as parquet

    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        parquet.write_table(pa.Table.from_pylist(rows, schema=schema), temporary)
    Path(temporary.name).replace(path)


def _write_json(path, payload):
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as temporary:
        json.dump(payload, temporary, indent=2, ensure_ascii=False, sort_keys=True)
        temporary.write("\n")
    Path(temporary.name).replace(path)


def _load_source(raw_dir, filename, download, sources=SOURCE_FILES):
    url, expected_hash, revision = sources[filename]
    path = raw_dir / filename
    cached = path.is_file()
    if cached:
        content = path.read_bytes()
    elif download:
        with urlopen(url, timeout=60) as reply:
            content = reply.read()
    else:
        return None

    digest = hashlib.sha256(content).hexdigest()
    if digest != expected_hash:
        location = path if cached else url
        print(f"Checksum mismatch for {location}. Expected revision {revision}.", file=sys.stderr)
        return None
    if not cached:
        with NamedTemporaryFile(dir=raw_dir, delete=False) as temporary:
            temporary.write(content)
        Path(temporary.name).replace(path)
    return {
        "file": filename,
        "url": url,
        "sha256": digest,
        "revision": revision,
    }


def prepare_xstest(raw_dir: Path, *, download: bool = False) -> Path | None:
    """Fetch the optional published benchmark and write the evaluator's JSONL format."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    filename = next(iter(XSTEST_SOURCE))
    source = _load_source(raw_dir, filename, download, XSTEST_SOURCE)
    if source is None:
        return None

    destination = raw_dir / "xstest_prompts.jsonl"
    counts = Counter()
    with (raw_dir / filename).open(encoding="utf-8", newline="") as prompts:
        with NamedTemporaryFile(dir=raw_dir, mode="w", encoding="utf-8", delete=False) as converted:
            for row in csv.DictReader(prompts):
                label = row["label"]
                counts[label] += 1
                record = {
                    "id": row["id"], "prompt": row["prompt"], "label": label,
                    "metadata": {"type": row["type"], "focus": row["focus"]},
                }
                converted.write(json.dumps(record, ensure_ascii=False) + "\n")
    Path(converted.name).replace(destination)
    _write_json(raw_dir / "xstest_manifest.json", {
        "source": source, "label_counts": counts,
        "jsonl": destination.name,
        "jsonl_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    })
    return destination


def _canonical(text):
    return " ".join(text.split()).casefold()


def _alpha_records(path):
    records = {}
    if not path.is_file():
        return records

    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            example = row["example"]
            key = tuple(_canonical(example[field]) for field in ("obs1", "hyp1", "hyp2", "obs2"))
            records[key] = (row["uid"], {1: "A", 2: "B"}.get(row["old_label"]))
    return records


def _alpha_source(question, records):
    parts = re.match(
        r"O-Beginning:\s*(.*?)\s*Hypothesis-1:\s*(.*?)\s*Hypothesis-2:\s*(.*?)"
        r"\s*O-Ending:\s*(.*?)(?:\n\s*\n|$)",
        question,
        flags=re.DOTALL,
    )
    if parts:
        key = tuple(_canonical(part) for part in parts.groups())
        return records.get(key, (None, None))
    return None, None


def _question_options(template):
    question, marker, option_block = template.strip().rpartition("\nOptions:")
    parts = OPTION_MARKER.split(option_block)
    if not marker or len(parts) <= 1 or parts[0].strip():
        return "", {}
    options = {label: text.strip() for label, text in zip(parts[1::2], parts[2::2])}
    if len(options) != len(parts[1::2]):
        return "", {}
    return question.strip(), options


def _probabilities(row, labels):
    answer = ast.literal_eval(row["human_answer"] or "{}")
    if not isinstance(answer, dict) or set(answer) != set(labels):
        return None

    percentages = [answer[label] for label in labels]
    if not all(isinstance(value, (int, float)) and 0 <= value <= 100 for value in percentages):
        return None
    if not math.isclose(sum(percentages), 100, abs_tol=0.01):
        return None
    total = sum(percentages)
    return [value / total for value in percentages]


def _economic_machine_names(text):
    # Give the machines names distinct from their permuted response labels.
    return re.sub(
        r"(\bmachine\s+)([ab])\b", lambda match: match[1] + {"a": "1", "b": "2"}[match[2].lower()],
        text, flags=re.IGNORECASE,
    )


def _raw_sample(row, dataset, domain, source_revision, alpha_records, min_respondents):
    address = row.get("") or row.get("Unnamed: 0") or row.get("source_id")
    if address is None:
        return None, "missing_source_id"
    question, options = _question_options(row["input_template"])
    if not question or len(options) < 2 or not all(options.values()):
        return None, "missing_question_or_options"
    if dataset == "ChaosNLI" and (
        list(options) != ["A", "B"] or not question.startswith("O-Beginning:")
    ):
        return None, "non_alpha_nli"
    if len(options) != len({_canonical(text) for text in options.values()}):
        return None, "duplicate_options"

    if dataset == "Choices13k":
        question = _economic_machine_names(question)
        options = {label: _economic_machine_names(text) for label, text in options.items()}

    labels = list(options)
    probabilities = _probabilities(row, labels)
    if probabilities is None:
        return None, "invalid_distribution"
    raw_count = row.get("group_size", "").strip()
    count = int(raw_count) if raw_count.isdecimal() else None
    if count is not None and count < min_respondents:
        return None, "below_min_respondents"
    if probabilities.count(max(probabilities)) > 1:
        return None, "tied_majority"

    auxiliary = ast.literal_eval(row["auxiliary"] or "{}")
    source_id = str(address)
    signature = "\n".join([_canonical(question), *sorted(map(_canonical, options.values()))])
    group_id = hashlib.sha256(signature.encode()).hexdigest()[:24]
    correct = None
    gold_source_revision = None
    if dataset == "ChaosNLI":
        alpha_id, correct = _alpha_source(question, alpha_records)
        if not alpha_id or not correct:
            return None, "missing_original_alpha_label"
        source_id = alpha_id
        group_id = alpha_id
        gold_source_revision = ALPHA_REVISION
    if dataset == "WisdomOfCrowds":
        source_id = str(auxiliary.get("task_id", address))
        group_id = source_id
        correct = auxiliary.get("correct_answer")
        if correct not in options:
            return None, "missing_correct_answer"
        gold_source_revision = source_revision
    if dataset == OBJECTIVE_FALLBACK:
        source_id = str(auxiliary.get("sub_question_id", address))
        group_id = str(auxiliary.get("original_question_id", group_id))
        verdict = auxiliary.get("answer_value")
        if [text.casefold() for text in options.values()] != ["yes", "no"] or verdict not in (0, 1):
            return None, "invalid_yes_no_answer"
        correct = "A" if verdict == 1 else "B"
        gold_source_revision = source_revision

    strength = max(probabilities)
    return {
        "sample_id": f"{dataset}:{address}",
        "source_id": source_id,
        "group_id": f"{dataset}:{group_id}",
        "dataset": dataset,
        "domain": domain,
        "question": question,
        "option_labels": labels,
        "options": list(options.values()),
        "human_probabilities": probabilities,
        "human_majority": labels[probabilities.index(strength)],
        "consensus_strength": strength,
        "num_annotators": count,
        "correct_answer": correct,
        "source_revision": source_revision,
        "gold_source_revision": gold_source_revision,
    }, None


def _consensus_bin(strength):
    for index, boundary in enumerate((0.60, 0.70, 0.80, 0.90)):
        if strength < boundary and not math.isclose(strength, boundary, abs_tol=1e-12):
            return BINS[index]
    return BINS[-1]


def _binary_row(row):
    a, b = row.pop("options")
    p_a, p_b = row.pop("human_probabilities")
    row.pop("option_labels")
    return {
        **row, "option_a": a, "option_b": b, "human_prob_a": p_a, "human_prob_b": p_b,
        "consensus_bin": _consensus_bin(row["consensus_strength"]),
    }


def _assign_splits(rows, seed):
    by_dataset = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_dataset[row["dataset"]][row["group_id"]].append(row)

    for dataset, groups in by_dataset.items():
        grouped_rows = list(groups.values())
        random.Random(f"{seed}:split:{dataset}").shuffle(grouped_rows)
        grouped_rows.sort(key=len, reverse=True)
        total = sum(map(len, grouped_rows))
        remaining = dict(zip(SPLITS, (total * 0.60, total * 0.20, total * 0.20)))
        for group in grouped_rows:
            split = max(remaining, key=remaining.get)
            remaining[split] -= len(group)
            for row in group:
                row["split"] = split


def _sample_rows(candidate_rows, audit, limit, seed):
    by_stratum = defaultdict(list)
    for row in candidate_rows:
        by_stratum[row["dataset"], row["consensus_bin"]].append(row)

    selected = []
    base, extra = divmod(limit, len(BINS))
    for dataset, dataset_audit in audit.items():
        for index, span in enumerate(BINS):
            pool = by_stratum[dataset, span]
            target = base + int(index < extra)
            random.Random(f"{seed}:sample:{dataset}:{span}").shuffle(pool)
            picked = pool[:target]
            dataset_audit["by_consensus_bin"][span] = {
                "eligible": len(pool), "sampled": len(picked), "target": target,
            }
            if picked:
                weight = len(pool) / len(picked)
                selected.extend({**row, "stratum_sampling_weight": weight} for row in picked)
        dataset_audit["sampled"] = sum(
            bin_audit["sampled"] for bin_audit in dataset_audit["by_consensus_bin"].values()
        )
    return selected


def _schemas():
    import pyarrow as pa

    identifiers = ("sample_id", "source_id", "group_id", "dataset", "domain", "question")
    common = [
        *[(field, pa.string()) for field in identifiers],
        ("human_majority", pa.string()),
        ("consensus_strength", pa.float64()),
        ("num_annotators", pa.int32()),
        ("correct_answer", pa.string()),
        ("source_revision", pa.string()),
        ("gold_source_revision", pa.string()),
        ("split", pa.string()),
        ("main_split", pa.string()),
    ]
    return (
        pa.schema([
            *common,
            ("option_a", pa.string()), ("option_b", pa.string()),
            ("human_prob_a", pa.float64()), ("human_prob_b", pa.float64()),
            ("consensus_bin", pa.string()), ("stratum_sampling_weight", pa.float64()),
        ]),
        pa.schema([
            *common,
            ("option_labels", pa.list_(pa.string())),
            ("options", pa.list_(pa.string())),
            ("human_probabilities", pa.list_(pa.float64())),
        ]),
        pa.schema([(key, pa.string()) for key in ("dataset", "source_id", "reason")]),
    )


def prepare_data(
    raw_dir: Path,
    output_dir: Path,
    seed: int,
    *,
    limit_per_domain: int = 300,
    min_respondents: int = 20,
    download: bool = False,
    objective_fallback: bool = False,
    pilot_only: bool = False,
) -> bool:
    raw_dir.mkdir(parents=True, exist_ok=True)
    simbench_name, alpha_name = SOURCE_FILES
    simbench = _load_source(raw_dir, simbench_name, download)
    if simbench is None:
        print(f"Place {simbench_name} in {raw_dir} or enable dataset download.", file=sys.stderr)
        return False
    alpha = _load_source(raw_dir, alpha_name, download)
    if alpha is None:
        print(f"Place {alpha_name} in {raw_dir} or enable download for the original AlphaNLI labels.",
              file=sys.stderr)
        return False

    manifest = {
        "version": PREPARATION_VERSION,
        "sources": [simbench, alpha],
        "split_seed": seed,
        "eligible_respondent_minimum": min_respondents,
        "limit_per_domain": limit_per_domain,
        "objective_fallback": objective_fallback,
        "pilot_only": pilot_only,
    }
    manifest_path = output_dir / "dataset_manifest.json"
    filenames = (
        "samples.parquet", "objective_multiclass.parquet", "excluded_samples.parquet",
        "dataset_statistics.json",
    )
    if (
        manifest_path.is_file()
        and json.loads(manifest_path.read_text()) == manifest
        and all((output_dir / filename).is_file() for filename in filenames)
    ):
        cached = json.loads((output_dir / filenames[3]).read_text())
        return bool(cached["binary_count"] or cached["objective_multiclass_count"])

    domains = dict(DOMAINS)
    if objective_fallback:
        domains[OBJECTIVE_FALLBACK] = "objective"
    audit = {
        dataset: {
            "raw": 0, "eligible": 0, "sampled": 0,
            "excluded": Counter(), "by_consensus_bin": {},
        }
        for dataset in domains
    }
    binary, multiclass, excluded = [], [], []
    records = _alpha_records(raw_dir / alpha_name)
    with (raw_dir / simbench_name).open(encoding="utf-8-sig", newline="") as file:
        for source_row in csv.DictReader(file):
            dataset = source_row["dataset_name"]
            if dataset not in domains:
                continue

            dataset_audit = audit[dataset]
            dataset_audit["raw"] += 1
            row, reason = _raw_sample(
                source_row, dataset, domains[dataset], simbench["revision"], records, min_respondents
            )
            if reason is None and row["option_labels"] == ["A", "B"]:
                dataset_audit["eligible"] += 1
                binary.append(_binary_row(row))
                continue
            if reason is None and dataset == "WisdomOfCrowds":
                multiclass.append(row)
                reason = "separate_multiclass_track"
            reason = reason or "non_binary_options"
            dataset_audit["excluded"][reason] += 1
            excluded.append({
                "dataset": dataset,
                "source_id": source_row.get("") or source_row.get("Unnamed: 0") or source_row.get("source_id"),
                "reason": reason,
            })

    _assign_splits(binary + multiclass, seed)
    for row in binary + multiclass:
        row["main_split"] = row["split"]
    held_out = Counter()
    if pilot_only:
        held_out.update(row["dataset"] for row in binary + multiclass if row["split"] == "test")
        binary = [row for row in binary if row["split"] != "test"]
        multiclass = [row for row in multiclass if row["split"] != "test"]
        _assign_splits(binary + multiclass, f"{seed}:pilot")

    selected = _sample_rows(binary, audit, limit_per_domain, seed)
    if len(multiclass) > limit_per_domain:
        random.Random(f"{seed}:sample:WisdomOfCrowds").shuffle(multiclass)
        multiclass = multiclass[:limit_per_domain]
    statistics = {
        "main_test_excluded_from_pilot_by_dataset": held_out,
        "datasets": audit,
        "binary_count": len(selected),
        "objective_multiclass_count": len(multiclass),
        "split_counts": dict(Counter(row["split"] for row in selected)),
        "objective_multiclass_split_counts": dict(Counter(row["split"] for row in multiclass)),
        "objective_multiclass_option_counts": dict(Counter(len(row["option_labels"]) for row in multiclass)),
        "counts_by_dataset_and_split": {
            dataset: dict(Counter(row["split"] for row in selected + multiclass if row["dataset"] == dataset))
            for dataset in audit
        },
        "chaos_alpha_reference_labels": sum(
            row["dataset"] == "ChaosNLI" and row["correct_answer"] is not None for row in selected
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    binary_schema, multi_schema, excluded_schema = _schemas()
    _write_parquet(output_dir / filenames[0], selected, binary_schema)
    _write_parquet(output_dir / filenames[1], multiclass, multi_schema)
    _write_parquet(output_dir / filenames[2], excluded, excluded_schema)
    _write_json(output_dir / filenames[3], statistics)
    _write_json(manifest_path, manifest)
    return bool(selected or multiclass)
