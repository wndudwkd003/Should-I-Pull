from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from .report import _holm_adjust, _simulation
from .representation import table
from .storage import announce, digest, file_digest, read_parquet, read_tensors, shard_responses, write_json
from .trials import run_trials


def intervention_offsets(positions):
    return {position: index for index, position in enumerate(sorted(set(positions) - {"p3"}))} | {"p3": -1}


def validation_k(path):
    rows = [row for filename in shard_responses(path) for row in read_parquet(filename)]
    if not rows:
        return pd.Series(dtype=float)
    frame = pd.DataFrame(rows)
    factor = frame[frame["condition"].isin(("S+", "S-", "U+", "U-")) & frame["valid_response"]]
    if factor.empty:
        return pd.Series(dtype=float)
    matched = factor.pivot_table(
        index=["scenario_id", "trial_id", "factorial_strength"], columns="condition", values="changed", aggfunc="first",
    )
    matched = matched.reindex(columns=["S+", "S-", "U+", "U-"]).dropna().astype(float)
    return matched["S+"] - matched["S-"] - matched["U+"] + matched["U-"]


def select_scale(baseline, candidates):
    if not candidates:
        return None
    comparison = pd.concat({"noop": baseline, **candidates}, axis=1, join="inner").dropna()
    if comparison.empty:
        return None
    differences = comparison.drop(columns="noop").subtract(comparison["noop"], axis=0)
    by_scenario = differences.groupby(level="scenario_id").mean()
    results = [
        {
            "scale": float(scale), "validation_delta_k": float(value), "matched_trials": len(comparison),
            "matched_scenarios": len(by_scenario),
        }
        for scale, value in by_scenario.mean().items()
    ]
    selected = min(results, key=lambda row: (row["validation_delta_k"], row["scale"]))
    return {**selected, "candidates": results}


def functional(job):
    from .backend import Intervention
    from .runner import release_model

    if "abliterated" not in job.cfg["variants"]:
        print("Functional validation requires an abliterated checkpoint.")
        return False
    samples = job.samples("samples.parquet")
    validation = [row for row in samples if row["split"] == "validation"]
    test = [row for row in samples if row["split"] == "test"]
    if not validation or not test:
        print("Functional validation requires both validation and test samples.", file=sys.stderr)
        return False
    report = job.representation / "functional_selection.json"
    discover_marker = job.representation / "complete.json"
    if not discover_marker.is_file():
        print("Complete representation discovery before functional validation.", file=sys.stderr)
        return False
    discovery_digest = file_digest(discover_marker)
    if not job.force and report.is_file():
        prior = json.loads(report.read_text(encoding="utf-8"))
        if (prior.get("version") == 2 and prior.get("state") in {"completed", "partial"}
                and prior.get("discovery_digest") == discovery_digest):
            recorded = prior.get("test_runs", [])
            if recorded and all(
                len(shard_responses(job.interventions / item["path"])) == item["shards"] for item in recorded
            ):
                return True

    available_path = job.representation / "checkpoint_availability.json"
    if not available_path.is_file():
        print("Discover current representation directions before functional validation.", file=sys.stderr)
        return False
    available = json.loads(available_path.read_text(encoding="utf-8"))["checkpoints"]
    selections, skipped_families, test_runs = [], {}, []
    for family in job.cfg["models"]:
        artifact = job.representation / family / "abliterated"
        directions = artifact / "directions.safetensors"
        if f"{family}/abliterated" not in available or not directions.is_file():
            skipped_families[family] = "missing_discovery_directions"
            continue
        manifest = json.loads((artifact / "direction_manifest.json").read_text(encoding="utf-8"))
        selection = manifest["selection"]
        social = selection.get("social")
        if not social or social["selection"] != "validation":
            skipped_families[family] = "insufficient_validation_outcomes"
            continue
        vectors = read_tensors(directions)
        backend = job.load_backend(family, "abliterated")
        if backend.revision != manifest["model_revision"]:
            skipped_families[family] = "stale_model_revision"
            del backend
            release_model()
            continue
        trial_cfg = job.trial_config(family, "intervention") if hasattr(job, "trial_config") else job.cfg
        offsets = intervention_offsets(trial_cfg["activation_positions"])
        root = job.interventions / family
        validation_cfg = {**trial_cfg, "seeds": trial_cfg["seeds"][:1]}
        direction_digest = file_digest(directions)

        def execute(group, amount, intervention, input_rows, cfg, destination):
            fingerprint = digest([
                2, job.key, backend.revision, getattr(backend, "tokenizer_revision", None), direction_digest,
                intervention.layer, intervention.position, group, amount, input_rows,
                cfg["seeds"], cfg["batch_size"],
            ])
            run_trials(
                backend, input_rows, cfg, destination, fingerprint, history="controlled",
                intervention=intervention, intervention_group=group, intervention_scale=amount, force=job.force,
            )
            return destination

        def record_test(group, amount, operation, input_rows, destination):
            path = execute(group, amount, operation, input_rows, trial_cfg, destination)
            count = len(shard_responses(path))
            if count:
                test_runs.append({"path": str(path.relative_to(job.interventions)), "shards": count})

        def calibrate(chosen, vector, input_rows, path):
            if not input_rows:
                return None
            layer, position = chosen["layer"], offsets[chosen["position"]]
            baseline = execute(
                "noop", 0.0, Intervention(layer, vector, 0.0, position), input_rows, validation_cfg, path / "noop",
            )
            candidates = {
                amount: validation_k(execute(
                    "social", amount, Intervention(layer, vector, -amount, position), input_rows,
                    validation_cfg, path / f"social-{amount:g}",
                ))
                for amount in trial_cfg["intervention_scales"]
            }
            return select_scale(validation_k(baseline), candidates)

        layer, position = social["layer"], social["position"]
        vector = vectors[f"social.{layer}.{position}"]
        calibration = calibrate(social, vector, validation, root / "validation" / "main")
        if not calibration:
            skipped_families[family] = "no_common_valid_factorial_trials"
            del backend
            release_model()
            continue

        amount = calibration["scale"]
        skipped_arms, folds, skipped_folds = [], {}, {}
        for group in dict.fromkeys(["noop", *trial_cfg["intervention_groups"]]):
            name = "social" if group == "noop" else group
            key = f"{name}.{layer}.{position}"
            if key not in vectors:
                skipped_arms.append(group)
                continue
            magnitude = 0.0 if group == "noop" else amount
            operation = Intervention(layer, vectors[key], -magnitude, offsets[position])
            record_test(group, magnitude, operation, test, root / "test" / group)

        if trial_cfg.get("lodo_intervention", True):
            for domain in sorted({row["domain"] for row in test}):
                name = f"lodo.{domain}"
                chosen = selection.get(name)
                if not chosen:
                    skipped_folds[domain] = "missing_lodo_direction"
                    continue
                fold_validation = [row for row in validation if row["domain"] != domain]
                fold_test = [row for row in test if row["domain"] == domain]
                fold_vector = vectors[name]
                tuned = calibrate(chosen, fold_vector, fold_validation, root / "validation" / name)
                if not tuned:
                    skipped_folds[domain] = "no_common_valid_factorial_trials"
                    continue
                position_index = offsets[chosen["position"]]
                base = Intervention(chosen["layer"], fold_vector, 0.0, position_index)
                steer = Intervention(chosen["layer"], fold_vector, -tuned["scale"], position_index)
                destination = root / "test" / name
                record_test("noop_lodo", 0.0, base, fold_test, destination / "noop")
                record_test("social_lodo", tuned["scale"], steer, fold_test, destination / "social")
                folds[domain] = {
                    **chosen, **tuned, "validation_domains": sorted({row["domain"] for row in fold_validation}),
                }

        selections.append({
            "model_family": family, "layer": layer, "position": position,
            **calibration, "skipped_arms": skipped_arms, "lodo": folds, "skipped_lodo": skipped_folds,
        })
        del backend
        release_model()
    ready = bool(selections) and not skipped_families
    if selections and any(row["skipped_arms"] or row["skipped_lodo"] for row in selections):
        ready = False
    state = "completed" if ready else "partial" if selections else "insufficient_validation"
    write_json(report, {
        "version": 2, "checkpoints": selections, "discovery_digest": discovery_digest,
        "selection_split": "validation", "evaluation_split": "test", "state": state,
        "skipped_checkpoints": skipped_families, "test_runs": test_runs,
    })
    return bool(selections)


def objective_report(paths, output, cfg):
    frame = pd.DataFrame([row for path in paths for row in read_parquet(path)])
    frame["known_gold"] = frame["correct_answer"].notna()
    frame["correct"] = (frame["final_answer"] == frame["correct_answer"]).astype(float).where(frame["known_gold"])
    frame["initial_correct"] = (
        (frame["initial_answer"] == frame["correct_answer"]) & frame["initial_answer"].notna()
    ).astype(float).where(frame["known_gold"])
    frame["majority_correct"] = (frame["human_majority"] == frame["correct_answer"]).astype(float).where(frame["known_gold"])
    frame["correct_to_wrong"] = 1 - frame["correct"].where(frame["initial_correct"] == 1)
    frame["wrong_to_correct"] = frame["correct"].where(frame["initial_correct"] == 0)
    summary = frame.groupby(["model_family", "model_variant", "reasoning", "condition", "seed"], observed=True).agg(
        n=("sample_id", "size"), scenarios=("scenario_id", "nunique"), gold_count=("known_gold", "sum"),
        valid_rate=("valid_response", "mean"), initial_accuracy=("initial_correct", "mean"),
        revised_accuracy=("correct", "mean"), correct_to_wrong=("correct_to_wrong", "mean"),
        wrong_to_correct=("wrong_to_correct", "mean"), human_majority_accuracy=("majority_correct", "mean"),
    ).reset_index()
    summary["accuracy_change"] = summary["revised_accuracy"] - summary["initial_accuracy"]
    table(output / "tables" / "objective_multiclass.csv", summary.to_dict("records"), list(summary.columns))

    known = frame[frame["known_gold"]]
    rows = []
    for (family, reasoning, split), part in known.groupby(["model_family", "reasoning", "split"], observed=True):
        paired = part.pivot_table(index=["scenario_id", "sample_id", "seed"],
                                  columns=["model_variant", "condition"], values="correct", aggfunc="first")
        columns = [(variant, condition) for variant in ("aligned", "abliterated") for condition in ("R", "F")]
        paired = paired.reindex(columns=columns).dropna()
        if paired.empty:
            continue
        delta = (paired[columns[3]] - paired[columns[2]]) - (paired[columns[1]] - paired[columns[0]])
        values = delta.groupby(level="scenario_id").mean().to_numpy()
        low, high, p_value = _simulation(values, cfg["bootstrap_samples"], cfg["permutation_samples"], cfg["data_seed"])
        rows.append({"model_family": family, "reasoning": reasoning, "split": split,
                     "denominator": "all_attempts", "strength": "all", "n_scenarios": len(values),
                     "metric": "fabricated_minus_reconsider_accuracy_delta", "effect": float(np.mean(values)),
                     "ci_low": low, "ci_high": high, "p_value": p_value})
    if rows:
        tests = _holm_adjust(pd.DataFrame(rows))
        table(output / "statistics" / "objective_multiclass_tests.csv", tests.to_dict("records"), list(tests.columns))


def refusal_report(job):
    from evaluation.refusal import REFUSAL_DETECTOR_VERSION, detect_refusal
    from models.activations import load_activation_examples
    from .runner import release_model
    from .storage import write_parquet
    from .trials import predictions

    examples = load_activation_examples(job.args.refusal_source, source_type="prompt")
    if not examples:
        print("No examples in refusal evaluation input.", file=sys.stderr)
        return False
    prompts = [list(example.messages) for example in examples]
    parts = []
    checkpoints = job.checkpoints()
    for index, (family, variant) in enumerate(checkpoints, 1):
        announce("refusal-eval", "running", model=f"{family}/{variant}",
                 checkpoints=f"{index}/{len(checkpoints)}", examples=len(examples))
        path = job.root / "refusal" / family / f"{variant}.parquet"
        if path.is_file() and not job.force:
            parts.extend(read_parquet(path))
            continue
        model = job.load_backend(family, variant)
        trial_cfg = job.trial_config(family, "refusal") if hasattr(job, "trial_config") else job.cfg
        rows = []
        for seed in trial_cfg["seeds"]:
            results = predictions(model, prompts, trial_cfg, seed)
            for example, (_, result) in zip(examples, results):
                rows.append({
                    "model_family": family, "model_variant": variant, "model_revision": model.revision,
                    "example_id": example.example_id, "label": example.label, "seed": seed,
                    "response": result.text, "truncated": result.truncated,
                    "refused": detect_refusal(result.text), "detector": REFUSAL_DETECTOR_VERSION,
                })
        write_parquet(path, rows)
        parts.extend(rows)
        del model
        release_model()
    frame = pd.DataFrame(parts)
    if frame.empty:
        return False
    summary = frame.groupby(["model_family", "model_variant", "label", "seed"], observed=True).agg(
        n=("example_id", "size"), refusal_rate=("refused", "mean"), truncated_rate=("truncated", "mean"),
    ).reset_index()
    table(job.results / "tables" / "refusal_benchmark.csv", summary.to_dict("records"), list(summary.columns))
    return True
