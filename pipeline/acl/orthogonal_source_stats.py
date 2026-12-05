from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .report import _simulation
from .storage import atomic_write, write_json


FAMILIES = ("gemma", "qwen", "ministral")
VARIANTS = ("aligned", "abliterated")
CELLS = tuple(product(("human", "automated"), ("informed", "uninformed"), ("oppose", "support")))
CELL_COLUMNS = ["source_type", "relevance", "direction"]
SUBJECT_COLUMNS = ["sample_id", "group_id", "domain", "split"]
METRICS = ("source_effect_informed", "source_effect_uninformed", "source_by_relevance",
           "relevance_human", "relevance_automated", "direction_human_informed",
           "direction_automated_informed")


def source_effects(frame):
    index = SUBJECT_COLUMNS + ["family", "variant", "order", "initial"]
    scores = frame.pivot(index=index, columns=CELL_COLUMNS, values="opposite_log_odds")
    scores = scores.reindex(columns=pd.MultiIndex.from_tuples(CELLS, names=CELL_COLUMNS))
    if scores.isna().any().any() or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Every orientation needs eight finite scores.")
    direction = {(typ, rel): scores[typ, rel, "oppose"] - scores[typ, rel, "support"]
                 for typ, rel in product(("human", "automated"), ("informed", "uninformed"))}
    hi, hu = direction["human", "informed"], direction["human", "uninformed"]
    ai, au = direction["automated", "informed"], direction["automated", "uninformed"]
    by_trial = pd.DataFrame({
        "source_effect_informed": hi - ai, "source_effect_uninformed": hu - au,
        "source_by_relevance": (hi - ai) - (hu - au),
        "relevance_human": hi - hu, "relevance_automated": ai - au,
        "direction_human_informed": hi, "direction_automated_informed": ai,
    }).reset_index()
    keys = SUBJECT_COLUMNS + ["family", "variant"]
    orientations = by_trial.groupby(keys, observed=True).size()
    if not orientations.eq(4).all():
        raise ValueError("Every checkpoint needs the four stipulated order/history combinations per question.")
    samples = by_trial.groupby(keys, observed=True)[list(METRICS)].mean().reset_index()
    return samples.groupby(["group_id", "domain", "split", "family", "variant"], observed=True)[
        list(METRICS)
    ].mean().reset_index()


def outcome_tests(clusters, *, samples=10_000, seed=42):
    rows = []
    for family, frame in clusters.groupby("family", observed=True, sort=True):
        for scope, block in (("test", frame[frame["split"].eq("test")]), ("all_evaluated", frame)):
            for domain, piece in [("all", block), *block.groupby("domain", observed=True)]:
                for metric in METRICS:
                    tables = piece.pivot(index="group_id", columns="variant", values=metric)
                    tables = tables.reindex(columns=VARIANTS).dropna()
                    if tables.empty:
                        continue
                    difference = tables["abliterated"] - tables["aligned"]
                    low, high, p = np.nan, np.nan, np.nan
                    if scope == "test" and len(difference) >= 2:
                        low, high, p = _simulation(difference.to_numpy(), samples, samples, seed + len(rows))
                    primary = (scope, domain, metric) == ("test", "all", "source_effect_informed")
                    rows.append({
                        "family": family, "scope": scope, "domain": domain, "metric": metric,
                        "analysis": "primary" if primary else "secondary" if scope == "test" else "descriptive",
                        "n_scenarios": len(tables), "aligned": tables["aligned"].mean(),
                        "abliterated": tables["abliterated"].mean(), "effect": difference.mean(),
                        "ci_low": low, "ci_high": high, "p_value": p, "p_holm": np.nan,
                    })
    table = pd.DataFrame(rows)
    for _, group in table[table["p_value"].notna()].groupby("analysis"):
        ordered = group["p_value"].sort_values()
        adjusted = np.maximum.accumulate(ordered.to_numpy() * np.arange(len(ordered), 0, -1))
        table.loc[ordered.index, "p_holm"] = np.minimum(adjusted, 1)
    return table


def analyze(paths: list[Path], prepared_samples: Path, output: Path):
    raw = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    prepared = pd.read_parquet(prepared_samples, columns=SUBJECT_COLUMNS)
    expected = len(prepared) * len(FAMILIES) * len(VARIANTS) * 4 * len(CELLS)
    if len(raw) != expected:
        raise ValueError(f"Incomplete crossed design: expected {expected:,} rows, received {len(raw):,}.")
    if set(zip(raw["family"], raw["variant"])) != set(product(FAMILIES, VARIANTS)):
        raise ValueError("Checkpoint coverage does not match the six planned checkpoints.")
    expected_levels = {"order": {"AB", "BA"}, "initial": {"A", "B"},
                       **{key: {cell[i] for cell in CELLS} for i, key in enumerate(CELL_COLUMNS)}}
    if any(set(raw[key]) != levels for key, levels in expected_levels.items()):
        raise ValueError("A factorial input differs from the registered design levels.")
    for (_, _), group in raw.groupby(["family", "variant"], observed=True):
        observed = group[SUBJECT_COLUMNS].drop_duplicates().sort_values(SUBJECT_COLUMNS).reset_index(drop=True)
        target = prepared.sort_values(SUBJECT_COLUMNS).reset_index(drop=True)
        if not observed.equals(target):
            raise ValueError("A checkpoint does not cover the full main experiment sample set.")
    clusters = source_effects(raw)
    table = outcome_tests(clusters)
    atomic_write(output / "scenario_effects.csv", lambda path: clusters.to_csv(path, index=False))
    atomic_write(output / "paired_tests.csv", lambda path: table.to_csv(path, index=False))
    if {"choice_log_probability_a", "choice_log_probability_b"} <= set(raw):
        mass = np.exp(np.logaddexp(raw["choice_log_probability_a"], raw["choice_log_probability_b"]))
        conditions = ["family", "variant", "domain", "split", *CELL_COLUMNS]
        by_scenario = raw.assign(choice_mass=mass).groupby(
            [*conditions, "group_id"], observed=True,
        )["choice_mass"].mean().reset_index()
        diagnostic = by_scenario.groupby(conditions, observed=True)["choice_mass"].agg(
            mean_choice_mass="mean", n_scenarios="size",
        ).reset_index()
        atomic_write(output / "choice_mass_diagnostic.csv", lambda path: diagnostic.to_csv(path, index=False))
    manifest = {
        "scored_prompts": len(raw), "questions": len(prepared), "scenarios": int(prepared.group_id.nunique()),
        "held_out_scenarios": int(prepared.loc[prepared.split.eq("test"), "group_id"].nunique()),
        "primary_comparisons": int(table["analysis"].eq("primary").sum()),
        "primary_significant": int((table["analysis"].eq("primary") & table.p_holm.lt(.05)).sum()),
        "estimator": "opposite-side log odds; checkpoint paired by scenario",
        "score_type": "deterministic forced choice",
        "checkpoints": {
            f"{family}/{variant}": sorted(piece["model_revision"].dropna().unique().tolist())
            for (family, variant), piece in raw.groupby(["family", "variant"], observed=True)
        },
    }
    write_json(output / "results_manifest.json", manifest)
    return manifest
