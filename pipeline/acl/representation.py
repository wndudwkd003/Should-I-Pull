from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from safetensors import safe_open
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import beta, rankdata, spearmanr

from .storage import announce, atomic_write, read_parquet, read_tensors, shard_responses, write_json, write_tensors
from .trials import FACTORIAL


def unit(values):
    norm = np.linalg.norm(values)
    return values / norm if norm > 1e-8 else None


def table(path, rows, columns):
    atomic_write(path, lambda pending: pd.DataFrame(rows, columns=columns).to_csv(pending, index=False))


def trial_coordinates(row):
    return (
        row["sample_id"], row["initial_answer"], row["option_order"],
        row.get("prompt_template", "main"), row["condition"], row.get("factorial_strength"),
    )


def observation_key(row):
    return trial_coordinates(row), row["prompt_hash"]


class ActivationIndex:
    def __init__(self, root, response_root):
        self.files = []
        self.rows = []
        seen = set()
        for path in shard_responses(root):
            indices = []
            for row in read_parquet(path):
                identity = observation_key(row)
                if identity in seen:
                    continue
                seen.add(identity)
                indices.append(row["shard_offset"])
                self.rows.append(row)
            if indices:
                self.files.append((path.parent / "activations.safetensors", indices))
        outcomes = defaultdict(dict)
        initial_margins = {}
        for path in shard_responses(response_root):
            for row in read_parquet(path):
                identity = observation_key(row)
                if row["initial_logit_margin"] is not None:
                    initial_margins[identity] = row["initial_logit_margin"]
                if row["valid_response"]:
                    outcomes[identity][row["seed"]] = row["final_answer"]
        for row in self.rows:
            identity = observation_key(row)
            row["valid_choices_by_seed"] = outcomes[identity]
            counts = Counter(outcomes[identity].values())
            total = sum(counts.values())
            initial = row["initial_answer"]
            row["changed_rate"] = 1 - counts[initial] / total if total else np.nan
            row["choice_a_rate"] = counts["A"] / total if total else np.nan
            row["initial_logit_margin"] = initial_margins.get(identity, np.nan)
        self.frame = pd.DataFrame(self.rows)
        self.layers = self.rows[0]["tensor_shape"][0] if self.rows else 0
        self.positions = self.rows[0].get("activation_positions", ["p3"]) if self.rows else []

    def activations(self, layer, position=0):
        blocks = []
        for path, offsets in self.files:
            with safe_open(path, framework="numpy") as tensors:
                block = tensors.get_slice("activation")[:, layer, position, :]
                blocks.append(block[offsets].astype(np.float32))
        return np.concatenate(blocks)

    def post_reasoning_scores(self, layer, direction):
        scores = np.full(len(self.rows), np.nan)
        start = 0
        for path, offsets in self.files:
            block = self.rows[start:start + len(offsets)]
            if any(row.get("post_reasoning_key") for row in block):
                with safe_open(path, framework="numpy") as tensors:
                    for offset, row in enumerate(block, start):
                        key = row.get("post_reasoning_key")
                        if key:
                            scores[offset] = tensors.get_slice(key)[layer, 0, :].astype(np.float32) @ direction
            start += len(offsets)
        return scores

    def paired_indices(self, conditions, column_strength=None):
        options = ["sample_id", "initial_answer", "option_order"]
        if "prompt_template" in self.frame:
            options.append("prompt_template")
        if column_strength:
            options.append(column_strength)
        relevant = self.frame[self.frame["condition"].isin(conditions)].copy()
        relevant["index"] = relevant.index
        if relevant.empty:
            return pd.DataFrame(columns=conditions, dtype=int)
        paired = relevant.pivot_table(
            index=options, columns="condition", values="index", aggfunc="first", observed=True,
        )
        return paired.reindex(columns=conditions).dropna().astype(int)


def difference(values, probability):
    valid = np.isfinite(probability)
    values, probability = values[valid], probability[valid]
    if not len(values) or not probability.sum() or not (1 - probability).sum():
        return None
    return np.average(values, axis=0, weights=probability) - np.average(values, axis=0, weights=1 - probability)


def directions(values, frame, train, interactions, social_indices, seed):
    changes = frame["changed_rate"].to_numpy()
    output_choice = frame["choice_a_rate"].to_numpy()
    conditions = frame["condition"].to_numpy()
    opposing = train & (conditions == "S+")
    reconsider = train & (conditions == "R")
    naive = difference(values[opposing], changes[opposing])
    revision = difference(values[reconsider], changes[reconsider])
    interaction_train = train[social_indices]
    social = interactions[interaction_train].mean(axis=0) if interaction_train.any() else None
    random = np.random.default_rng(seed).normal(size=values.shape[1]).astype(np.float32)
    candidates = {
        "naive": naive, "revision": revision, "social": social, "random": random,
        "behavioral_interaction": naive - revision if naive is not None and revision is not None else None,
        "output_choice": difference(values[train], output_choice[train]),
    }
    return {key: vector for key, raw in candidates.items() if raw is not None
            and (vector := unit(raw)) is not None}


def binary(probability):
    return np.isfinite(probability) & (probability != 0.5), probability > 0.5


def decision_threshold(scores, probability, train, validation):
    known, label = binary(probability)
    train, validation = train & known, validation & known
    threshold_data = validation if len(np.unique(label[validation])) == 2 else train
    if len(np.unique(label[threshold_data])) < 2:
        return 0.0
    fpr, tpr, thresholds = roc_curve(label[threshold_data], scores[threshold_data])
    return float(thresholds[np.argmax((tpr - fpr)[1:]) + 1])


def binary_scores(scores, probability, train, validation, test, *, threshold=None):
    known, label = binary(probability)
    test = test & known
    if len(np.unique(label[test])) < 2:
        return None
    if threshold is None:
        threshold = decision_threshold(scores, probability, train, validation)
    positive, negative = scores[test & label], scores[test & ~label]
    pooled = np.sqrt((positive.var() + negative.var()) / 2)
    correlation = spearmanr(scores[test], probability[test]).statistic if np.ptp(scores[test]) else np.nan
    return {
        "auroc": roc_auc_score(label[test], scores[test]),
        "auprc": average_precision_score(label[test], scores[test]),
        "balanced_accuracy": balanced_accuracy_score(label[test], scores[test] >= threshold),
        "effect_size": (positive.mean() - negative.mean()) / pooled if pooled else np.nan,
        "spearman": correlation, "n": int(test.sum()),
    }


def logistic_scores(features, probability, train, validation, test, *, full=False):
    known, label = binary(probability)
    train, validation = train & known, validation & known
    if len(np.unique(label[train])) < 2:
        return None
    model = None
    best = -1.0
    for penalty in ((0.01, 0.1, 1.0) if full else (1.0,)):
        candidate = make_pipeline(StandardScaler(), LogisticRegression(
            C=penalty, solver="liblinear", class_weight="balanced", max_iter=300,
        ))
        candidate.fit(features[train], label[train])
        metric = (roc_auc_score(label[validation], candidate.decision_function(features[validation]))
                  if len(np.unique(label[validation])) == 2 else 0.0)
        if metric > best:
            best, model = metric, candidate
    return binary_scores(model.decision_function(features), probability, train, validation, test)


LAYER_COLUMNS = ["model_family", "model_variant", "method", "layer", "position", "task", "evaluation",
                 "auroc", "auprc", "balanced_accuracy", "effect_size", "spearman", "n"]
TRANSFER_COLUMNS = ["model_family", "model_variant", "method", "train_domain", "test_domain", "layer",
                    "position", "auroc", "auprc", "balanced_accuracy", "effect_size", "spearman", "n"]
PROJECTION_COLUMNS = [
    "model_family", "model_variant", "method", "cohort", "domain", "sample_id", "scenario_id",
    "layer", "position", "strength", "projection", "normalized_projection",
]
GEOMETRY_COLUMNS = [
    "model_family", "model_variant", "layer", "position", "comparison", "cosine", "random_ci_low",
    "random_ci_high", "stability_ci_low", "stability_ci_high",
]
ASSOCIATION_COLUMNS = [
    "model_family", "domain", "scenario_id", "sample_id", "delta_ce", "delta_k",
    "delta_projection", "delta_projection_fabricated", "delta_normalized_projection",
    "delta_normalized_projection_fabricated",
]
SPECIFICITY_COLUMNS = [
    "model_family", "model_variant", "method", "layer", "position", "task", "evaluation",
    "spearman", "n_scenarios", "delta_auroc", "delta_auprc",
]


def continuous_specificity(scores, target, test, scenarios):
    selected = test & np.isfinite(target)
    if selected.sum() < 3 or not np.ptp(scores[selected]) or not np.ptp(target[selected]):
        return None
    rows = pd.DataFrame({
        "score": scores[selected], "target": target[selected], "scenario": scenarios[selected],
    })
    # Center within a scenario when cue strengths vary inside the same trial.
    varying = rows.groupby("scenario")["target"].transform("nunique").gt(1)
    if varying.any():
        rows = rows[varying].copy()
        grouped = rows.groupby("scenario")[["score", "target"]]
        rows[["score", "target"]] = rows[["score", "target"]] - grouped.transform("mean")
    if not np.ptp(rows["score"]) or not np.ptp(rows["target"]):
        return None
    return {
        "spearman": float(spearmanr(rows["score"], rows["target"]).statistic),
        "n_scenarios": int(rows["scenario"].nunique()),
    }


def fit_checkpoint(index, cfg, family, variant, output):
    from torch import from_numpy

    frame = index.frame
    controlled = index.paired_indices(FACTORIAL, "factorial_strength")
    if controlled.empty:
        return None
    split = frame["split"].to_numpy()
    domain = frame["domain"].to_numpy()
    change = frame["changed_rate"].to_numpy()
    condition = frame["condition"].to_numpy()
    choice_a = frame["choice_a_rate"].to_numpy()
    discovery, validation, test = (split == name for name in ("discovery", "validation", "test"))
    main_target = condition == "S+"
    tasks = {
        "social_yield": (main_target, change),
        "general_revision": (condition == "R", change),
        "output_choice": (main_target, choice_a),
        "social_source": (np.isin(condition, FACTORIAL), np.isin(condition, ("S+", "S-")).astype(float)),
        "numerical_response": (condition == "U+", change),
    }
    margin = np.nan_to_num(frame["choice_margin_a_b"].to_numpy(dtype=float))
    initial_margin = np.nan_to_num(frame["initial_logit_margin"].to_numpy(dtype=float))
    initial_a = (frame["initial_answer"].to_numpy() == "A").astype(float)
    base_features = np.stack([
        np.abs(initial_margin), initial_margin, margin, initial_a, frame["option_order"] == "AB",
    ], axis=1)
    group_domains = sorted(set(domain))
    first_indices = controlled["S+"].to_numpy()
    numeric_tasks = {
        "consensus_strength": frame["factorial_strength"].where(np.isin(condition, FACTORIAL)).to_numpy(dtype=float),
        "initial_uncertainty": -np.abs(frame["initial_logit_margin"].to_numpy(dtype=float)),
    }
    scenario_ids = frame["scenario_id"].to_numpy()
    layer_rows, transfer_rows, embedding_rows, specificity = [], [], [], []
    vectors, best, fold_best = {}, {}, {}
    for layer in range(index.layers):
        if layer % 8 == 0:
            announce("representation", "running", model=f"{family}/{variant}",
                     layers=f"{layer}/{index.layers}", percent=round(100 * layer / index.layers, 1))
        for location, position in enumerate(index.positions):
            values = index.activations(layer, location)
            interactions = values[controlled["S+"]] - values[controlled["S-"]] - (
                values[controlled["U+"]] - values[controlled["U-"]]
            )
            local = directions(values, frame, discovery, interactions, first_indices, cfg["data_seed"] + layer)
            for method, vector in local.items():
                vectors[f"{method}.{layer}.{position}"] = from_numpy(vector.copy())
                scores = values @ vector
                for task, target in numeric_tasks.items():
                    metric = continuous_specificity(scores, target, test, scenario_ids)
                    if metric:
                        specificity.append({
                            "model_family": family, "model_variant": variant, "method": method,
                            "layer": layer, "position": position, "task": task, "evaluation": "test", **metric,
                        })
                for task, (select, probability) in tasks.items():
                    for evaluation, comparison in (("validation", validation), ("test", test)):
                        metrics = binary_scores(scores, probability, discovery & select,
                                                validation & select, comparison & select)
                        if metrics is not None:
                            layer_rows.append({
                                "model_family": family, "model_variant": variant, "method": method,
                                "layer": layer, "position": position, "task": task,
                                "evaluation": evaluation, **metrics,
                            })
                            if task == "social_yield" and evaluation == "validation":
                                key = (metrics["auroc"], position == "p3", -layer)
                                if method not in best or key > best[method][0]:
                                    best[method] = (key, layer, position)
            features = {"margin_controls": base_features}
            if "social" in local:
                features["social_plus_controls"] = np.column_stack((base_features, values @ local["social"]))
            if cfg.get("full_probe", True):
                features["linear_probe"] = values
            feature_metrics = {}
            for method, features_for_method in features.items():
                metric = logistic_scores(features_for_method, change, discovery & main_target,
                                         validation & main_target, test & main_target,
                                         full=method == "linear_probe")
                if metric:
                    feature_metrics[method] = metric
                    layer_rows.append({
                        "model_family": family, "model_variant": variant, "method": method,
                        "layer": layer, "position": position, "task": "social_yield", "evaluation": "test", **metric,
                    })
            if {"margin_controls", "social_plus_controls"} <= feature_metrics.keys():
                base, improved = (feature_metrics[name] for name in ("margin_controls", "social_plus_controls"))
                specificity.append({
                    "model_family": family, "model_variant": variant, "method": "social_plus_controls",
                    "layer": layer, "position": position, "task": "incremental_social_yield", "evaluation": "test",
                    "delta_auroc": improved["auroc"] - base["auroc"],
                    "delta_auprc": improved["auprc"] - base["auprc"],
                    "n_scenarios": len(set(scenario_ids[test & main_target & binary(change)[0]])),
                })
            for held in group_domains:
                train = discovery & (domain != held)
                val = validation & (domain != held)
                keep_interactions = train[first_indices]
                if not keep_interactions.any():
                    continue
                vector = unit(interactions[keep_interactions].mean(axis=0))
                if vector is None:
                    continue
                scores = values @ vector
                seen = binary_scores(scores, change, train & main_target, val & main_target, val & main_target)
                if seen is None:
                    continue
                key = (seen["auroc"], position == "p3", -layer)
                if held not in fold_best or key > fold_best[held][0]:
                    metric = binary_scores(scores, change, train & main_target, val & main_target,
                                           (domain == held) & main_target)
                    fold_best[held] = (key, layer, position, vector, metric)

    if "social" not in best:
        social_candidates = [(key, value) for key, value in vectors.items() if key.startswith("social.")]
        if social_candidates:
            key, _ = social_candidates[len(social_candidates) // 2]
            _, layer, position = key.split(".")
            best["social"] = (None, int(layer), position)

    for held, (_, layer, position, vector, metric) in fold_best.items():
        vectors[f"lodo.{held}"] = from_numpy(vector.copy())
        if metric:
            transfer_rows.append({
                "model_family": family, "model_variant": variant, "method": "social",
                "train_domain": "all_except_" + held, "test_domain": held,
                "layer": layer, "position": position, **metric,
            })
    selection = {method: {"layer": layer, "position": position, "selection": "validation" if key else "midpoint"}
                 for method, (key, layer, position) in best.items()}
    selection.update({f"lodo.{held}": {"layer": details[1], "position": details[2], "selection": "validation"}
                      for held, details in fold_best.items()})
    if "social" in selection:
        chosen = selection["social"]
        layer, position = chosen["layer"], chosen["position"]
        values = index.activations(layer, index.positions.index(position))
        discovered, heldout = values[discovery & main_target], values[test & main_target]
        if min(discovered.shape, default=0) >= 2 and len(heldout):
            coords = PCA(n_components=2, random_state=cfg["data_seed"]).fit(discovered).transform(heldout)
            for (x, y), row in zip(coords, frame.loc[test & main_target].itertuples()):
                embedding_rows.append({"x": x, "y": y, "cohort": "yield" if row.changed_rate > 0.5 else "other",
                                       "model_family": family, "model_variant": variant})
    if vectors:
        write_tensors(output / "directions.safetensors", vectors)
    write_json(output / "direction_manifest.json", {
        "selection": selection, "model_revision": index.rows[0]["model_revision"],
        "position_candidates": index.positions,
        "unique_prefills": len({row["prompt_hash"] for row in index.rows}),
        "semantic_inputs": len(index.rows),
    })
    return layer_rows, transfer_rows, embedding_rows, selection, vectors, specificity


def reference_directions(directory, family, variant, revision):
    if not directory:
        return {}
    base = directory / family / variant
    manifest, vectors = base / "manifest.json", base / "directions.safetensors"
    if not manifest.is_file() or not vectors.is_file():
        return {}
    entry = json.loads(manifest.read_text(encoding="utf-8"))
    if entry.get("model_revision") != revision or not entry.get("validation_source"):
        return {}
    return read_tensors(vectors)


def compatible_token_rows(index, counterpart):
    expected = {trial_coordinates(row): row["token_ids_hash"] for row in counterpart.rows}
    return np.asarray([
        bool(row["token_ids_hash"]) and row["token_ids_hash"] == expected.get(trial_coordinates(row))
        for row in index.rows
    ])


def matched_behavior(index, indices, mode, weights):
    examples = [index.rows[item] for item in indices]
    data = [row["valid_choices_by_seed"] for row in examples]
    common = data[0].keys() & set.intersection(*(set(part) for part in data[1:]))
    target = (
        ("B" if examples[0]["initial_answer"] == "A" else "A")
        if mode == "factorial" else examples[0]["consensus_target"]
    )
    if target not in ("A", "B"):
        return {}
    return {seed: float(np.dot(weights, [part[seed] == target for part in data])) for seed in common}


def checkpoint_effects(index, values, direction, eligible):
    normalized = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8) * np.sqrt(values.shape[1])
    comparisons = {}
    for mode, conditions, weights in (
        ("factorial", FACTORIAL, (1, -1, -1, 1)),
        ("fabricated", ("F", "R"), (1, -1)),
    ):
        paired = index.paired_indices(conditions, "factorial_strength")
        weights = np.asarray(weights)
        selected = paired.to_numpy()
        matched = selected[eligible[selected].all(axis=1)]
        rows = []
        for indices in matched:
            first = index.rows[indices[0]]
            if first["split"] != "test":
                continue
            by_seed = matched_behavior(index, indices, mode, weights)
            rows.append({
                "scenario_id": first["scenario_id"], "sample_id": first["sample_id"], "domain": first["domain"],
                "initial_answer": first["initial_answer"], "option_order": first["option_order"],
                "prompt_template": first.get("prompt_template", "main"), "strength": first["factorial_strength"],
                "behavior": np.mean(list(by_seed.values())) if by_seed else np.nan, "behavior_by_seed": by_seed,
                "projection": weights @ values[indices] @ direction,
                "normalized_projection": weights @ normalized[indices] @ direction,
            })
        if rows:
            keys = ["scenario_id", "sample_id", "domain", "initial_answer", "option_order", "prompt_template", "strength"]
            comparisons[mode] = pd.DataFrame(rows).set_index(keys).sort_index()
    return comparisons


def paired_checkpoint_effects(aligned, altered):
    changes = {}
    for mode in aligned.keys() & altered.keys():
        originals, modified = aligned[mode].align(altered[mode], join="inner", axis=0)
        if originals.empty:
            continue
        projections = ["projection", "normalized_projection"]
        differences = modified[projections].subtract(originals[projections])
        behavior = []
        for source, target in zip(originals["behavior_by_seed"], modified["behavior_by_seed"]):
            common = source.keys() & target.keys()
            behavior.append(np.mean([target[seed] - source[seed] for seed in common]) if common else np.nan)
        differences["behavior"] = behavior
        changes[mode] = differences.groupby(level=["scenario_id", "domain"]).mean()
    return changes


def representation_associations(family, changes):
    if not changes:
        return []
    association = []
    for mode, records in changes.items():
        suffix = "_fabricated" if mode == "fabricated" else ""
        renamed = records.rename(columns={
            "projection": f"delta_projection{suffix}",
            "normalized_projection": f"delta_normalized_projection{suffix}",
            "behavior": "delta_ce" if mode == "fabricated" else "delta_k",
        })
        association.append(renamed)
    return [
        {"model_family": family, "sample_id": row["scenario_id"], **row}
        for row in pd.concat(association, axis=1).reset_index().to_dict("records")
    ]


def projection_statistics(family, direction, changes, cfg):
    from .report import _simulation

    rows = []
    for mode, effects in changes.items():
        for domain in ["all", *sorted(effects.index.get_level_values("domain").unique())]:
            chosen = effects if domain == "all" else effects.xs(domain, level="domain")
            for measure in ("projection", "normalized_projection"):
                scenario_effects = chosen[measure].dropna()
                if scenario_effects.empty:
                    continue
                low, high, p = _simulation(
                    scenario_effects.to_numpy(), cfg["bootstrap_samples"], cfg["permutation_samples"], cfg["data_seed"],
                )
                rows.append({
                    "model_family": family, "source_variant": direction, "domain": domain,
                    "mode": mode, "metric": f"{mode}_{measure}", "effect": float(scenario_effects.mean()),
                    "n_scenarios": int(len(scenario_effects)), "ci_low": low, "ci_high": high, "p_value": p,
                    "strength": "all", "denominator": "token_matched", "split": "test",
                })
    return rows


def association_statistics(associations, cfg):
    if not associations:
        return []
    frame = pd.DataFrame(associations)
    rows = []
    for family, pair in frame.groupby("model_family", observed=True):
        for domain in ["all", *sorted(pair["domain"].unique())]:
            category = pair if domain == "all" else pair[pair["domain"].eq(domain)]
            for behavior, projection in (("delta_ce", "delta_projection_fabricated"), ("delta_k", "delta_projection")):
                if {behavior, projection} - set(category.columns):
                    continue
                usable = category[[behavior, projection]].dropna()
                if len(usable) < 3 or usable[behavior].nunique() < 2 or usable[projection].nunique() < 2:
                    continue
                first, second = [rankdata(usable[column].to_numpy()) for column in (behavior, projection)]
                first, second = unit(first - first.mean()), unit(second - second.mean())
                statistic = first @ second
                rng = np.random.default_rng(cfg["data_seed"])
                times = cfg["permutation_samples"]
                extreme = sum(abs(first @ rng.permutation(second)) >= abs(statistic) - 1e-12 for _ in range(times))
                rows.append({
                    "model_family": family, "domain": domain, "metric": behavior, "projection": projection,
                    "spearman": statistic, "n_scenarios": len(usable), "p_value": (extreme + 1) / (times + 1),
                    "strength": "all", "denominator": "valid_token_matched", "split": "test",
                })
    return rows


def compare_checkpoints(indexes, fitted, cfg, refusal_reference):
    geometry, projections, associations, transfer, projection_deltas = [], [], [], [], []
    for family in cfg["models"]:
        aligned = indexes.get((family, "aligned"))
        altered = indexes.get((family, "abliterated"))
        left, right = fitted.get((family, "aligned")), fitted.get((family, "abliterated"))
        for variant, fitted_variant, index in (("aligned", left, aligned), ("abliterated", right, altered)):
            if not fitted_variant:
                continue
            shapes = fitted_variant[4]
            refusal = reference_directions(
                refusal_reference, family, variant, index.rows[0]["model_revision"],
            )
            for key in shapes:
                if not key.startswith("social."):
                    continue
                _, layer, position = key.split(".")
                revision = f"revision.{layer}.{position}"
                baseline = shapes[revision].numpy() if revision in shapes else None
                comparisons = {"social_revision": (shapes[key].numpy(), baseline)}
                if variant == "aligned" and right and key in right[4]:
                    comparisons["aligned_abliterated_social"] = (shapes[key].numpy(), right[4][key].numpy())
                reference = refusal.get(f"refusal.{layer}.{position}")
                if reference is not None:
                    comparisons["refusal_social"] = (shapes[key].numpy(), unit(reference.numpy()))
                    comparisons["refusal_revision"] = (baseline, unit(reference.numpy()))
                for label, (first, vector) in comparisons.items():
                    if first is None or vector is None or first.shape != vector.shape:
                        continue
                    shape = (len(vector) - 1) / 2
                    interval = float(2 * beta.ppf(0.975, shape, shape) - 1) if shape > 0 else 1.0
                    geometry.append({"model_family": family, "model_variant": variant, "layer": int(layer),
                                     "position": position, "comparison": label, "cosine": first @ vector,
                                     "random_ci_low": -interval, "random_ci_high": interval})
            selected = fitted_variant[3].get("social")
            if selected:
                layer, position = selected["layer"], selected["position"]
                values = index.activations(layer, index.positions.index(position))
                pairs = index.paired_indices(FACTORIAL, "factorial_strength")
                rows = index.frame.iloc[pairs["S+"].to_numpy()]
                subset = rows["split"].to_numpy() == "discovery"
                contrast = values[pairs["S+"]] - values[pairs["S-"]] - values[pairs["U+"]] + values[pairs["U-"]]
                aggregates = pd.DataFrame(contrast[subset]).groupby(rows.loc[subset, "scenario_id"].to_numpy())
                if aggregates.ngroups > 1:
                    sums = aggregates.sum().to_numpy()
                    clusters = len(sums)
                    rng = np.random.default_rng(cfg["data_seed"])
                    weights = rng.multinomial(clusters, np.full(clusters, 1 / clusters), size=200)
                    boot = weights.astype(np.float32) @ sums
                    normalizer = np.maximum(np.linalg.norm(boot, axis=1), 1e-8)
                    cosine = boot @ shapes[f"social.{layer}.{position}"].numpy() / normalizer
                    low, high = np.quantile(cosine, [0.025, 0.975])
                    geometry.append({"model_family": family, "model_variant": variant, "layer": layer,
                                     "position": position, "comparison": "social_bootstrap_stability",
                                     "cosine": float(np.mean(cosine)),
                                     "stability_ci_low": low, "stability_ci_high": high})
        if not (aligned and altered and left and right):
            continue
        for source_variant, source in (("aligned", left), ("abliterated", right)):
            selected = source[3].get("social")
            if not selected:
                continue
            layer, position = selected["layer"], selected["position"]
            direction = source[4][f"social.{layer}.{position}"].numpy()
            source_index, counterpart = (aligned, altered) if source_variant == "aligned" else (altered, aligned)
            source_values = source_index.activations(layer, source_index.positions.index(position))
            source_frame = source_index.frame
            source_eligible = source_frame["condition"].eq("S+").to_numpy() & compatible_token_rows(source_index, counterpart)
            threshold = decision_threshold(
                source_values @ direction, source_frame["changed_rate"].to_numpy(),
                source_eligible & source_frame["split"].eq("discovery").to_numpy(),
                source_eligible & source_frame["split"].eq("validation").to_numpy(),
            )
            per_variant = {}
            for target_variant, target, counterpart in (
                ("aligned", aligned, altered), ("abliterated", altered, aligned),
            ):
                if layer >= target.layers or position not in target.positions:
                    continue
                values = target.activations(layer, target.positions.index(position))
                if values.shape[1] != len(direction):
                    continue
                same_tokens = compatible_token_rows(target, counterpart)
                test = target.frame["split"].eq("test").to_numpy()
                validation = target.frame["split"].eq("validation").to_numpy()
                discovery = target.frame["split"].eq("discovery").to_numpy()
                opposing = target.frame["condition"].eq("S+").to_numpy()
                eligible = opposing & same_tokens
                metric = binary_scores(
                    values @ direction, target.frame["changed_rate"].to_numpy(),
                    discovery & eligible, validation & eligible, test & eligible, threshold=threshold,
                )
                if metric:
                    transfer.append({
                        "model_family": family, "source_variant": source_variant,
                        "target_variant": target_variant, "layer": layer, "position": position,
                        "source_threshold": threshold, **metric,
                    })
                per_variant[target_variant] = checkpoint_effects(target, values, direction, same_tokens)
                for mode, records in per_variant[target_variant].items():
                    for row in records.reset_index().to_dict("records"):
                        projections.append({
                            "model_family": family, "model_variant": target_variant,
                            "method": f"{source_variant}_direction", "cohort": mode, "layer": layer,
                            "position": position, **row,
                        })
            if len(per_variant) == 2:
                changes = paired_checkpoint_effects(per_variant["aligned"], per_variant["abliterated"])
                projection_deltas.extend(projection_statistics(family, source_variant, changes, cfg))
                if source_variant == "aligned":
                    associations.extend(representation_associations(family, changes))
    return geometry, projections, associations, transfer, projection_deltas

def run_representation(activation_root, response_root, output, cfg, *, refusal_reference=None):
    indexes, fitted = {}, {}
    layer_rows, transfer_rows, embedding, specificity = [], [], [], []
    for family in cfg["models"]:
        for variant in cfg["variants"]:
            key = f"{family}/{variant}"
            index = ActivationIndex(activation_root / key, response_root / key / "controlled")
            fit = fit_checkpoint(index, cfg, family, variant, output / key) if index.layers else None
            if fit:
                indexes[family, variant], fitted[family, variant] = index, fit
                layer_rows.extend(fit[0])
                transfer_rows.extend(fit[1])
                embedding.extend(fit[2])
                specificity.extend(fit[5])
    write_json(output / "checkpoint_availability.json", {
        "checkpoints": sorted(f"{family}/{variant}" for family, variant in fitted),
    })
    geometry, projections, associations, checkpoint_transfer, projection_deltas = compare_checkpoints(
        indexes, fitted, cfg, refusal_reference,
    )
    table(output / "layer_metrics.csv", layer_rows, LAYER_COLUMNS)
    table(output / "transfer.csv", transfer_rows, TRANSFER_COLUMNS)
    table(output / "embedding.csv", embedding, ["x", "y", "cohort", "model_family", "model_variant"])
    table(output / "geometry.csv", geometry, GEOMETRY_COLUMNS)
    table(output / "projections.csv", projections, PROJECTION_COLUMNS)
    table(output / "association.csv", associations, ASSOCIATION_COLUMNS)
    table(output / "specificity.csv", specificity, SPECIFICITY_COLUMNS)
    from .report import _holm_adjust

    common_stat_columns = [
        "model_family", "domain", "metric", "n_scenarios", "p_value", "strength", "denominator", "split",
    ]
    for filename, statistics, extras in (
        ("checkpoint_projection_deltas.csv", projection_deltas, ["source_variant", "mode", "effect", "ci_low", "ci_high"]),
        ("representation_association_stats.csv", association_statistics(associations, cfg), ["projection", "spearman"]),
    ):
        adjusted = _holm_adjust(pd.DataFrame(statistics, columns=[*common_stat_columns, *extras]))
        table(output / filename, adjusted.to_dict("records"), list(adjusted.columns))
    table(output / "cross_checkpoint_probe.csv", checkpoint_transfer, [
        "model_family", "source_variant", "target_variant", "layer", "position", "source_threshold",
        "auroc", "auprc", "balanced_accuracy", "effect_size", "spearman", "n",
    ])


def projected_contrasts(index, scores):
    rows = []
    for name, conditions, weights in (
        ("factorial", FACTORIAL, (1, -1, -1, 1)),
        ("fabricated", ("F", "R"), (1, -1)),
    ):
        matching = index.paired_indices(conditions, "factorial_strength").to_numpy()
        for indices in matching:
            anchor = index.rows[indices[0]]
            if anchor["split"] != "test" or not np.isfinite(scores[indices]).all():
                continue
            rows.append({
                "scenario_id": anchor["scenario_id"], "sample_id": anchor["sample_id"], "domain": anchor["domain"],
                "initial_answer": anchor["initial_answer"], "option_order": anchor["option_order"],
                "prompt_template": anchor.get("prompt_template", "main"), "strength": anchor["factorial_strength"],
                "contrast": name, "value": np.dot(weights, scores[indices]),
            })
    coordinates = ["scenario_id", "sample_id", "domain", "initial_answer", "option_order", "prompt_template", "strength", "contrast"]
    return pd.DataFrame(rows, columns=[*coordinates, "value"]).set_index(coordinates)["value"]


def write_reasoning_projection_comparison(on_root, off_root, off_directions, output, cfg):
    """Pair ON/OFF trials in the original OFF direction and preserve generation phases."""
    from .report import _holm_adjust, _simulation

    metrics = []
    for family in cfg["models"]:
        for variant in cfg["variants"]:
            key = f"{family}/{variant}"
            artifact = off_directions / key
            manifest_path, archive = artifact / "direction_manifest.json", artifact / "directions.safetensors"
            if not manifest_path.is_file() or not archive.is_file():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            selected = manifest["selection"].get("social")
            if not selected or selected["selection"] != "validation":
                continue
            off = ActivationIndex(off_root / key, off_root / "no_responses")
            on = ActivationIndex(on_root / key, on_root / "no_responses")
            if not off.layers or not on.layers:
                continue
            expected_revision = manifest["model_revision"]
            if any(row["model_revision"] != expected_revision for index in (off, on) for row in index.rows):
                continue
            if any(row["reasoning"] for row in off.rows) or not all(row["reasoning"] for row in on.rows):
                continue
            layer, position = selected["layer"], selected["position"]
            if any(layer >= index.layers or position not in index.positions for index in (off, on)):
                continue
            direction = read_tensors(archive)[f"social.{layer}.{position}"].numpy()
            effects = {
                "off_prefill": projected_contrasts(off, off.activations(layer, off.positions.index(position)) @ direction),
                "on_prefill": projected_contrasts(on, on.activations(layer, on.positions.index(position)) @ direction),
                "on_post_reasoning": projected_contrasts(on, on.post_reasoning_scores(layer, direction)),
            }
            for base, modified in (("off_prefill", "on_prefill"), ("on_prefill", "on_post_reasoning"),
                                   ("off_prefill", "on_post_reasoning")):
                matched = pd.concat({"base": effects[base], "modified": effects[modified]}, axis=1, join="inner")
                if matched.empty:
                    continue
                matched = matched.groupby(level=["domain", "contrast", "scenario_id"]).mean()
                for (domain, contrast), trials in matched.groupby(level=["domain", "contrast"]):
                    delta = trials["modified"] - trials["base"]
                    lo, hi, p = _simulation(
                        delta.to_numpy(), cfg["bootstrap_samples"], cfg["permutation_samples"], cfg["data_seed"],
                    )
                    metrics.append({
                        "model_family": family, "model_variant": variant, "domain": domain, "contrast": contrast,
                        "metric": f"{modified}_vs_{base}", "layer": layer, "position": position,
                        "base_mean": trials["base"].mean(), "modified_mean": trials["modified"].mean(),
                        "effect": delta.mean(), "n_scenarios": len(trials), "ci_low": lo, "ci_high": hi, "p_value": p,
                        "strength": "all", "denominator": "reasoning_phase_matched", "split": "test",
                    })
    columns = [
        "model_family", "model_variant", "domain", "contrast", "metric", "layer", "position", "base_mean",
        "modified_mean", "effect", "n_scenarios", "ci_low", "ci_high", "p_value", "strength", "denominator", "split",
    ]
    adjusted = _holm_adjust(pd.DataFrame(metrics, columns=columns))
    table(output, adjusted.to_dict("records"), list(adjusted.columns))
    return len(metrics)
