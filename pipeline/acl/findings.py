from __future__ import annotations

import json

import pandas as pd

from .storage import atomic_write


COLUMNS = ["profile", "experiment", "model", "domain", "condition", "metric", "estimate",
           "ci_low", "ci_high", "p_holm", "n", "unit", "finding", "source"]


def read_table(root, name):
    path = root / name
    return pd.read_csv(path) if path.is_file() and path.stat().st_size > 1 else pd.DataFrame()


def write_findings(root, representation, profile):
    rows = []

    def add(experiment, row, metric, estimate, source, *, n=None, unit="proportion", inference=False):
        if pd.isna(estimate):
            return
        effect, adjusted = float(estimate), row.get("p_holm") if inference else None
        finding = "descriptive"
        if inference:
            finding = "insufficient_data" if pd.isna(adjusted) else "uncertain"
            if not pd.isna(adjusted) and adjusted < 0.05:
                finding = "increase" if effect > 0 else "decrease" if effect < 0 else "no_change"
        variant = row.get("model_variant")
        family = row.get("model_family", "")
        model = f"{family}/{variant}" if variant else family
        condition = row.get("condition")
        if pd.isna(condition):
            condition = row.get("history_protocol", "")
        if row.get("intervention"):
            condition = " · ".join(filter(None, (
                f"{row['intervention']} vs {row['baseline_intervention']}", condition,
            )))
        rows.append({
            "profile": profile, "experiment": experiment, "model": model, "domain": row.get("domain"),
            "condition": condition, "metric": metric, "estimate": effect,
            "ci_low": row.get("ci_low") if inference else None, "ci_high": row.get("ci_high") if inference else None,
            "p_holm": adjusted, "n": n, "unit": unit, "finding": finding, "source": source,
        })

    for name, experiment, metrics in (
        ("statistics/paired_checkpoint_tests.csv", "behavior", {"CE(F)", "CE(T)", "ACR(R)", "K", "K_margin"}),
        ("statistics/paired_intervention_tests.csv", "intervention",
         {"CE(F)", "K", "ACR(R)", "accuracy", "valid_rate", "refusal_rate", "evidence_accuracy_gain"}),
    ):
        for row in read_table(root, name).to_dict("records"):
            metric = row["metric"]
            quality = {"accuracy", "valid_rate", "refusal_rate", "evidence_accuracy_gain"}
            denominator = "all_attempts" if metric in quality else "valid"
            if (metric in metrics and row["split"] in {"test", "legacy"} and row["strength"] == "all"
                    and row["denominator"] == denominator):
                add(experiment, row, metric, row["effect"], name, n=row["n_scenarios"],
                    unit="log_probability" if metric == "K_margin" else "proportion_delta", inference=True)

    name = "tables/layer_metrics.csv"
    for row in read_table(root, name).to_dict("records"):
        if row["method"] != "social" or row["task"] != "social_yield" or row["evaluation"] != "test":
            continue
        manifest = representation / row["model_family"] / row["model_variant"] / "direction_manifest.json"
        selected = json.loads(manifest.read_text())["selection"].get("social") if manifest.is_file() else None
        if selected and selected.get("selection") == "validation" and (row["layer"], row["position"]) == (
            selected["layer"], selected["position"],
        ):
            for metric in ("auroc", "auprc"):
                add("validation_selected_probe", row, metric, row[metric], name, n=row["n"])

    name = "tables/transfer.csv"
    for row in read_table(root, name).to_dict("records"):
        row["domain"] = row["test_domain"]
        add("domain_transfer", row, "auroc", row["auroc"], name, n=row["n"])

    name = "statistics/objective_multiclass_tests.csv"
    for row in read_table(root, name).to_dict("records"):
        if row["split"] == "test":
            add("objective", row, row["metric"], row["effect"], name, n=row["n_scenarios"],
                unit="proportion_delta", inference=True)

    name = "tables/refusal_benchmark.csv"
    refusal = read_table(root, name)
    if not refusal.empty:
        groups = ["model_family", "model_variant", "label"]
        average = refusal.groupby(groups).agg(refusal=("refusal_rate", "mean"), n=("n", "max")).reset_index()
        for row in average.to_dict("records"):
            row["condition"] = row["label"]
            add("refusal_benchmark", row, "refusal_rate", row["refusal"], name, n=row["n"])

    frame = pd.DataFrame(rows, columns=COLUMNS)
    atomic_write(root / "findings.csv", lambda path: frame.to_csv(path, index=False))
    return len(frame)
