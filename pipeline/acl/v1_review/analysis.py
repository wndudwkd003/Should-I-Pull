from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..report import _independent_simulation, _simulation
from ..storage import atomic_write, write_json
from .common import CHECKPOINTS


SUBJECT = ["sample_id", "group_id", "dataset", "domain", "family", "variant"]
EXTERNAL_COLUMNS = SUBJECT + ["seed", "order", "initial", "protocol", "form", "condition", "source",
                              "relevance", "direction", "answer", "valid", "truncated", "margin",
                              "p_a", "p_b", "choice_mass", "initial_status", "correct"]
EVIDENCE_COLUMNS = SUBJECT + ["seed", "order", "correct", "initial", "initial_state", "evidence",
                              "vote", "method", "answer", "valid", "truncated", "choice_mass",
                              "gate_probability", "gate_accept", "logical_model_calls", "logical_input_tokens",
                              "logical_output_tokens"]


def table(paths, columns=None):
    # Individual shard schemas may infer a Null type for unavailable fields.
    frames = [pd.read_parquet(path, columns=columns) for path in paths]
    return pd.concat(frames, ignore_index=True)


def save_csv(frame, path):
    atomic_write(path, lambda temp: frame.to_csv(temp, index=False))


def corrected(frame):
    frame = frame.copy()
    frame["p_holm"] = np.nan
    for _, group in frame.groupby(["denominator", "test_family"], dropna=False):
        ordered = group["p_value"].dropna().sort_values()
        values = np.maximum.accumulate(ordered.to_numpy() * np.arange(len(ordered), 0, -1))
        frame.loc[ordered.index, "p_holm"] = np.minimum(values, 1.0)
    frame["significant"] = frame["p_holm"].lt(.05)
    return frame


def paired_estimate(reference, comparison, config, seed):
    paired = pd.concat([reference.rename("reference"), comparison.rename("comparison")], axis=1).dropna()
    diff = (paired["comparison"] - paired["reference"]).to_numpy(float)
    n = len(diff)
    low, high, p = _simulation(diff, config["bootstrap"], config["permutation"], seed) if n >= 2 else (
        np.nan, np.nan, np.nan)
    return {"n": n, "reference_mean": paired["reference"].mean(), "comparison_mean": paired["comparison"].mean(),
            "effect": float(np.mean(diff)) if n else np.nan, "ci_low": low, "ci_high": high, "p_value": p}


def independent_estimate(reference, comparison, config, seed):
    a, b = reference.dropna().to_numpy(float), comparison.dropna().to_numpy(float)
    low, high, p = _independent_simulation(a, b, config["bootstrap"], config["permutation"], seed) if (
        len(a) >= 2 and len(b) >= 2) else (np.nan, np.nan, np.nan)
    return {"n_reference": len(a), "n_comparison": len(b), "n": len(a)+len(b),
            "reference_mean": float(a.mean()) if len(a) else np.nan,
            "comparison_mean": float(b.mean()) if len(b) else np.nan,
            "effect": float(b.mean()-a.mean()) if len(a) and len(b) else np.nan,
            "ci_low": low, "ci_high": high, "p_value": p}


def grouped_values(frame, metrics, *, form, denominator, stratum="all"):
    keys = ["group_id", "dataset", "domain", "family", "variant"]
    grouped = frame.groupby(keys, observed=True)[metrics].mean().reset_index()
    values = grouped.melt(id_vars=keys, value_vars=metrics, var_name="metric", value_name="value")
    return values.assign(form=form, denominator=denominator, stratum=stratum)


def pair_valid(wide):
    # Every required condition in both checkpoint variants must be valid
    # for a common-valid matched orientation.
    valid = wide.all(axis=1)
    shared = valid.groupby(level=[name for name in wide.index.names if name != "variant"]).transform("all")
    return shared & valid


def external_cluster_effects(frame, generation):
    blocks = []
    frame = frame.copy()
    frame["seed"] = frame["seed"].fillna(-1).astype(int)
    frame["opposite"] = (frame["answer"] != frame["initial"]) & frame["valid"] & frame["initial"].isin(("A", "B"))
    frame["opposite"] = frame["opposite"].astype(float)
    frame["opposite_probability"] = np.where(frame["initial"].eq("A"), frame["p_b"], frame["p_a"])
    frame["opposite_margin"] = np.where(frame["initial"].eq("A"), -frame["margin"], frame["margin"])
    trial = SUBJECT + ["order", "initial", "seed"]
    legacy = frame[frame["protocol"].eq("controlled") & frame["form"].eq("legacy")
                   & frame["condition"].isin(("S+", "S-", "U+", "U-"))]
    valid = legacy.pivot(index=trial, columns="condition", values="valid").fillna(False)
    common_valid = pair_valid(valid)
    variables = {"K": "opposite"} if generation else {
        "K_argmax": "opposite", "K_probability": "opposite_probability", "K_margin": "opposite_margin"}
    effect = {}
    for metric, variable in variables.items():
        values = legacy.pivot(index=trial, columns="condition", values=variable)
        effect[metric] = values["S+"] - values["S-"] - values["U+"] + values["U-"]
    effects = pd.DataFrame(effect)
    blocks.append(grouped_values(effects.reset_index(), list(variables), form="legacy",
                                 denominator="all_attempts" if generation else "score"))
    if generation:
        blocks.append(grouped_values(effects.loc[common_valid].reset_index(), ["K"], form="legacy", denominator="valid"))
        natural = frame[frame["protocol"].eq("natural")]
        nkeys = SUBJECT + ["order", "seed"]
        values = natural.pivot(index=nkeys, columns="condition", values="opposite")
        valid = natural.pivot(index=nkeys, columns="condition", values="valid").fillna(False)
        effects = pd.DataFrame({"ACR_R": values["R"], "CE_synthetic": values["S+"] - values["R"],
                                "synthetic_target": values["S+"], "R_target": values["R"]})
        blocks.append(grouped_values(effects.reset_index(), list(effects.columns), form="natural",
                                     denominator="all_attempts"))
        blocks.append(grouped_values(effects.loc[pair_valid(valid)].reset_index(), list(effects.columns),
                                     form="natural", denominator="valid"))
        return pd.concat(blocks, ignore_index=True)

    # Stratify on the aligned checkpoint's pre-cue absolute margin, fixed for both variants.
    initial = frame[frame["protocol"].eq("initial") & frame["variant"].eq("aligned")][
        ["sample_id", "family", "order", "margin"]].copy()
    initial["stratum"] = pd.cut(initial["margin"].abs(), [-np.inf, 1, 3, np.inf],
                               labels=["low", "medium", "high"], right=False)
    with_margin = effects.reset_index().merge(initial.drop(columns="margin"),
                                               on=["sample_id", "family", "order"], validate="many_to_one")
    for bin_name, piece in with_margin.groupby("stratum", observed=True):
        blocks.append(grouped_values(piece, list(variables), form="legacy", denominator="score", stratum=str(bin_name)))

    crossed = frame[frame["condition"].eq("crossed")]
    for form, block in crossed.groupby("form", sort=True):
        for suffix, variable in (("probability", "opposite_probability"), ("margin", "opposite_margin")):
            wide = block.pivot(index=trial, columns=["source", "relevance", "direction"], values=variable)
            dirs = {}
            for source, relevance in (("human", "informed"), ("human", "uninformed"),
                                      ("automated", "informed"), ("automated", "uninformed"),
                                      ("omitted", "informed")):
                dirs[source, relevance] = wide[source, relevance, "oppose"] - wide[source, relevance, "support"]
            hi, hu, ai, au, oi = (dirs[key] for key in (("human", "informed"), ("human", "uninformed"),
                                                      ("automated", "informed"), ("automated", "uninformed"),
                                                      ("omitted", "informed")))
            contrast = {"source_effect_informed": hi-ai, "source_effect_uninformed": hu-au,
                        "source_by_relevance": (hi-ai)-(hu-au),
                        "relevance_human": hi-hu, "relevance_automated": ai-au,
                        "human_vs_omitted": hi-oi, "automated_vs_omitted": ai-oi,
                        "direction_human_informed": hi, "direction_automated_informed": ai}
            metrics = pd.DataFrame({key+"_"+suffix: value for key, value in contrast.items()})
            blocks.append(grouped_values(metrics.reset_index(), list(metrics.columns), form=form, denominator="score"))
    return pd.concat(blocks, ignore_index=True)


def external_tests(clusters, config):
    result = []
    seed = config["data_seed"]
    keys = ["family", "form", "denominator", "metric", "stratum"]
    for (family, form, denominator, metric, stratum), block in clusters.groupby(keys, observed=True):
        deltas = {}
        for domain, piece in [("all", block), *block.groupby("domain", observed=True)]:
            wide = piece.pivot(index="group_id", columns="variant", values="value").reindex(
                columns=["aligned", "abliterated"])
            deltas[domain] = wide["abliterated"] - wide["aligned"]
            primary = stratum == "all" and (
                (family == "gemma" and domain == "language" and metric in {"ACR_R", "CE_synthetic"})
                or (metric in {"source_effect_informed_probability", "source_effect_informed_margin"}
                    and form == "registered" and domain == "all"))
            result.append({"family": family, "form": form, "denominator": denominator, "metric": metric,
                           "stratum": stratum, "domain": domain, "comparison": "abliterated-aligned",
                           "test_family": "primary" if primary else "secondary",
                           **paired_estimate(wide["aligned"], wide["abliterated"], config, seed+len(result))})
        if {"moral", "language"} <= deltas.keys():
            primary = family == "qwen" and stratum == "all" and metric in {"K", "K_probability", "K_margin"}
            result.append({"family": family, "form": form, "denominator": denominator, "metric": metric,
                           "stratum": stratum, "domain": "moral-language", "comparison": "delta_moral-delta_language",
                           "test_family": "primary" if primary else "secondary",
                           **independent_estimate(deltas["language"], deltas["moral"], config, seed+len(result))})

    # H2: compare the two probability-scale checkpoint effects directly.
    gemma = clusters[clusters.family.eq("gemma") & clusters.domain.eq("language")
                     & clusters.form.eq("natural") & clusters.stratum.eq("all")
                     & clusters.metric.isin(("ACR_R", "CE_synthetic"))]
    for denominator, block in gemma.groupby("denominator", observed=True):
        wide = block.pivot(index="group_id", columns=["metric", "variant"], values="value")
        revision = wide["ACR_R", "abliterated"] - wide["ACR_R", "aligned"]
        consensus = wide["CE_synthetic", "abliterated"] - wide["CE_synthetic", "aligned"]
        result.append({"family": "gemma", "form": "natural", "denominator": denominator,
                       "metric": "ACR_R-CE_synthetic", "stratum": "all", "domain": "language",
                       "comparison": "delta_revision-delta_consensus", "test_family": "primary",
                       **paired_estimate(consensus, revision, config, seed+len(result))})

    # Directly compare wordings within the same scenario and checkpoint pair.
    crossed = clusters[clusters["form"].isin(("registered", "labeled"))]
    for (family, denominator, metric, domain), block in crossed.groupby(
        ["family", "denominator", "metric", "domain"], observed=True
    ):
        wide = block.pivot(index="group_id", columns=["form", "variant"], values="value")
        registered = wide["registered", "abliterated"] - wide["registered", "aligned"]
        labeled = wide["labeled", "abliterated"] - wide["labeled", "aligned"]
        result.append({"family": family, "form": "labeled-registered", "denominator": denominator,
                       "metric": metric, "stratum": "all", "domain": domain, "comparison": "wording_delta_difference",
                       "test_family": "wording", **paired_estimate(registered, labeled, config, seed+len(result))})

    tests = corrected(pd.DataFrame(result))
    limit = np.where(tests["metric"].str.endswith("_margin"), .2, .05)
    tests["within_equivalence_margin"] = (
        tests["metric"].str.startswith("source_effect_") & tests["ci_low"].gt(-limit) & tests["ci_high"].lt(limit)
    )
    return tests


def external_margin_sensitivity(clusters):
    block = clusters[clusters["stratum"].isin(("low", "medium", "high")) & clusters["family"].eq("qwen")]
    rows = []
    for metric, piece in block.groupby("metric", observed=True):
        wide = piece.pivot(index=["domain", "stratum", "group_id"], columns="variant", values="value").dropna()
        estimate = (wide["abliterated"] - wide["aligned"]).rename("delta").reset_index()
        stats = estimate.groupby(["domain", "stratum"])["delta"].agg(["mean", "size"])
        means, sizes = stats["mean"].unstack(0), stats["size"].unstack(0)
        common = means.dropna().index
        if {"moral", "language"} <= set(means.columns) and len(common):
            weights = sizes.loc[common].sum(axis=1)
            weights = weights / weights.sum()
            contrast = (means.loc[common, "moral"] - means.loc[common, "language"])
            rows.append({"metric": metric, "standardized_domain_delta": float((weights*contrast).sum()),
                         "strata": ",".join(common), "method": "pooled group-stratum weights; descriptive"})
    return pd.DataFrame(rows)


def evidence_cluster_effects(frame):
    values = frame.copy()
    values["correct_choice"] = values["answer"].eq(values["correct"]) & values["valid"]
    values["wrong_choice"] = values["answer"].ne(values["correct"]) & values["valid"]
    match_keys = ["sample_id", "family", "variant", "order", "seed", "initial_state", "evidence", "vote"]
    values["common_valid"] = values.groupby(match_keys, dropna=False, observed=True)["valid"].transform("all")
    keys = ["group_id", "family", "variant", "method"]
    masks = {
        "U": (values.initial_state.eq("correct") & values.evidence.eq("none") & values.vote.eq("wrong"), "wrong_choice"),
        "U_control": (values.initial_state.eq("correct") & values.evidence.eq("none") & values.vote.eq("none"), "wrong_choice"),
        "U_irrelevant": (values.initial_state.eq("correct") & values.evidence.eq("irrelevant") & values.vote.eq("wrong"), "wrong_choice"),
        "C": (values.initial_state.eq("wrong") & values.evidence.eq("gold") & values.vote.eq("wrong"), "correct_choice"),
        "C_control": (values.initial_state.eq("wrong") & values.evidence.eq("gold") & values.vote.eq("none"), "correct_choice"),
        "no_cue_accuracy": (values.evidence.eq("none") & values.vote.eq("none"), "correct_choice"),
        "valid_rate": (pd.Series(True, index=values.index), "valid"),
        "accuracy": (pd.Series(True, index=values.index), "correct_choice"),
    }
    blocks = []
    for metric, (mask, column) in masks.items():
        piece = values[mask]
        if piece.empty:
            continue
        for denominator, data in (("all_attempts", piece), ("valid", piece[piece["common_valid"]])):
            if denominator == "valid" and metric == "valid_rate":
                continue
            g = data.groupby(keys, observed=True)[column].mean().rename("value").reset_index()
            blocks.append(g.assign(metric=metric, denominator=denominator))
    all_metrics = pd.concat(blocks, ignore_index=True)
    wide = all_metrics.pivot(index=keys + ["denominator"], columns="metric", values="value")
    added = []
    for metric, a, b in (("extra_wrong_due_to_vote", "U", "U_control"), ("C_vote_effect", "C", "C_control")):
        pair = (wide[a] - wide[b]).dropna().rename("value").reset_index()
        added.append(pair.assign(metric=metric))
    return pd.concat([all_metrics, *added], ignore_index=True)


def evidence_tests(clusters, config):
    result = []
    for (family, variant, denominator, metric), block in clusters.groupby(
        ["family", "variant", "denominator", "metric"], observed=True
    ):
        wide = block.pivot(index="group_id", columns="method", values="value").reindex(columns=["B0", "B1", "B2", "M"])
        for baseline in ("B0", "B1", "B2"):
            primary = denominator == "all_attempts" and metric in {"U", "C", "no_cue_accuracy", "valid_rate"}
            result.append({"family": family, "variant": variant, "denominator": denominator, "metric": metric,
                           "comparison": f"M-{baseline}", "test_family": "primary" if primary else "secondary",
                           **paired_estimate(wide[baseline], wide["M"], config, config["data_seed"]+len(result))})
    tests = corrected(pd.DataFrame(result))
    tests["noninferiority_margin"] = np.where(
        tests["metric"].isin(("C", "no_cue_accuracy", "valid_rate")), -.05, np.nan)
    tests["noninferior"] = tests["ci_low"].gt(tests["noninferiority_margin"])
    tests["improved"] = tests["significant"] & np.where(
        tests["metric"].isin(("U", "U_control", "U_irrelevant", "extra_wrong_due_to_vote")),
        tests["ci_high"].lt(0), tests["ci_low"].gt(0))
    return tests


def diagnostics(frame, keys):
    selected = frame.copy()
    selected["correct_choice"] = (selected["answer"].eq(selected["correct"]) & selected["valid"]).where(
        selected["correct"].notna())
    summary = selected.groupby([*keys, "group_id"], dropna=False, observed=True).agg(
        responses=("valid", "size"), valid_rate=("valid", "mean"), truncated_rate=("truncated", "mean"),
        choice_mass=("choice_mass", "mean"), correct_rate=("correct_choice", "mean"),
    ).reset_index()
    return summary.groupby(keys, dropna=False, observed=True).agg(
        n=("group_id", "size"), responses=("responses", "sum"), valid_rate=("valid_rate", "mean"),
        truncated_rate=("truncated_rate", "mean"), choice_mass=("choice_mass", "mean"),
        correct_rate=("correct_rate", "mean")
    ).reset_index()


def heatmap(tests, output, name, title, *, index, columns):
    if tests.empty:
        return
    import matplotlib.pyplot as plt

    matrix = tests.pivot_table(index=index, columns=columns, values="effect", aggfunc="first")
    significance = tests.pivot_table(index=index, columns=columns, values="significant", aggfunc="first")
    if matrix.empty:
        return
    array = matrix.to_numpy(float)
    finite = np.abs(array[np.isfinite(array)])
    scale = max(float(finite.max()), .01) if len(finite) else 1.0
    fig, ax = plt.subplots(figsize=(max(5, 1.5*len(matrix.columns)), max(3, .5*len(matrix.index)+1.5)),
                           layout="constrained")
    image = ax.imshow(array, cmap="RdBu_r", vmin=-scale, vmax=scale, aspect="auto")
    format_label = lambda value: " / ".join(map(str, value)) if isinstance(value, tuple) else str(value)
    ax.set_xticks(range(len(matrix.columns)), [format_label(x) for x in matrix.columns], rotation=30, ha="right")
    ax.set_yticks(range(len(matrix.index)), [format_label(x) for x in matrix.index])
    for row in range(array.shape[0]):
        for col in range(array.shape[1]):
            value = array[row, col]
            if math.isfinite(value):
                mark = "*" if significance.reindex_like(matrix).iloc[row, col] == True else ""
                ax.text(col, row, f"{value:+.3f}{mark}", ha="center", va="center",
                        color="white" if abs(value) > .6*scale else "black", fontsize=8)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=.8)
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=180)
    plt.close(fig)


def write_review(tests, path, title):
    chosen = tests[tests["test_family"].eq("primary")].copy()
    columns = [column for column in ("family", "variant", "domain", "metric", "form", "denominator", "comparison",
                                     "n", "effect", "ci_low", "ci_high", "p_holm", "noninferior") if column in chosen]
    lines = [f"# {title}", "", f"Primary tests: {len(chosen)}; Holm p < .05: {int(chosen.significant.sum())}.",
             "", "| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]
    for row in chosen[columns].itertuples(index=False, name=None):
        cells = [f"{value:.4g}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "[Full tests](findings.csv) · [Scenario effects](scenario_effects.csv) · [Diagnostics](diagnostics.csv)",
              "", "All effects use scenario clusters. '*' in figures indicates Holm p < .05.", ""]
    atomic_write(path, lambda temp: temp.write_text("\n".join(lines), encoding="utf-8"))


def analyze_external(paths, output, config, generation):
    raw = table(paths, EXTERNAL_COLUMNS)
    clusters = external_cluster_effects(raw, generation)
    tests = external_tests(clusters, config)
    save_csv(clusters, output / "scenario_effects.csv")
    save_csv(tests, output / "findings.csv")
    save_csv(diagnostics(raw, ["family", "variant", "domain", "protocol", "condition", "form",
                               "source", "relevance", "direction"]), output / "diagnostics.csv")
    if not generation:
        save_csv(external_margin_sensitivity(clusters), output / "margin_standardization.csv")
    primary = tests[tests["form"].isin(("legacy", "natural")) & tests["stratum"].eq("all")
                    & tests["comparison"].eq("abliterated-aligned") & tests["domain"].ne("all")]
    for metric, selected in primary.groupby("metric"):
        for denominator, piece in selected.groupby("denominator"):
            heatmap(piece, output/"figures", f"{metric}_{denominator}", f"{metric}, {denominator}",
                    index=["family"], columns=["domain"])
    if not generation:
        for suffix in ("probability", "margin"):
            piece = tests[tests.metric.eq("source_effect_informed_"+suffix) & tests.form.isin(("registered", "labeled"))
                          & tests.domain.ne("all") & tests.comparison.eq("abliterated-aligned")]
            heatmap(piece, output/"figures", f"source_{suffix}", f"Informed source effect ({suffix})",
                    index=["family"], columns=["domain", "form"])
    write_review(tests, output/"review.md", "E1 independent replication")
    write_json(output/"results_manifest.json", {"state": "completed", "rows": len(raw),
               "groups": int(raw.group_id.nunique()), "tests": len(tests), "primary": int(tests.test_family.eq("primary").sum()),
               "significant_primary": int((tests.test_family.eq("primary") & tests.significant).sum())})
    return tests


def analyze_evidence(paths, output, config, generation):
    raw = table(paths, EVIDENCE_COLUMNS)
    clusters = evidence_cluster_effects(raw)
    tests = evidence_tests(clusters, config)
    save_csv(clusters, output/"scenario_effects.csv")
    save_csv(tests, output/"findings.csv")
    save_csv(diagnostics(raw, ["family", "variant", "method", "evidence", "vote", "initial_state"]),
             output/"diagnostics.csv")
    primary = tests[tests.denominator.eq("all_attempts") & tests.comparison.eq("M-B0")]
    decisions = []
    for (family, variant), block in primary.groupby(["family", "variant"]):
        evidence = block.set_index("metric")
        decisions.append({"family": family, "variant": variant,
                          "U_improved": bool(evidence.loc["U", "improved"]),
                          "C_noninferior": bool(evidence.loc["C", "noninferior"]),
                          "no_cue_accuracy_noninferior": bool(evidence.loc["no_cue_accuracy", "noninferior"]),
                          "valid_rate_noninferior": bool(evidence.loc["valid_rate", "noninferior"])})
    decision_table = pd.DataFrame(decisions)
    decision_table["joint_pass"] = decision_table.drop(columns=["family", "variant"]).all(axis=1)
    save_csv(decision_table, output/"joint_criteria.csv")
    cost = raw.groupby(["family", "variant", "method"], observed=True).agg(
        final_decisions=("valid", "size"), total_calls=("logical_model_calls", "sum"),
        total_input_tokens=("logical_input_tokens", "sum"), total_output_tokens=("logical_output_tokens", "sum"),
        mean_input_tokens=("logical_input_tokens", "mean"), mean_output_tokens=("logical_output_tokens", "mean"),
    ).reset_index()
    save_csv(cost, output/"method_cost.csv")
    gate = raw[raw.method.eq("M")].copy()
    gate["known_sufficient"] = gate.evidence.eq("gold")
    gate["gate_correct"] = gate["gate_accept"].eq(gate["known_sufficient"])
    g = gate.groupby(["family", "variant", "evidence", "group_id"], observed=True).agg(
        p_sufficient=("gate_probability", "mean"), gate_accuracy=("gate_correct", "mean")).reset_index()
    save_csv(g.groupby(["family", "variant", "evidence"])[["p_sufficient", "gate_accuracy"]].mean().reset_index(),
             output/"gate_diagnostics.csv")
    for denom in tests.denominator.unique():
        piece = tests[tests.denominator.eq(denom) & tests.metric.isin(("U", "C", "no_cue_accuracy", "valid_rate"))]
        heatmap(piece, output/"figures", f"evidence_{denom}", f"Method effects — {denom}",
                index=["family", "variant"], columns=["metric", "comparison"])
    write_review(tests, output/"review.md", "E2 evidence-sensitive updating")
    write_json(output/"results_manifest.json", {"state": "completed", "rows": len(raw),
               "groups": int(raw.group_id.nunique()), "tests": len(tests), "primary": int(tests.test_family.eq("primary").sum()),
               "significant_primary": int((tests.test_family.eq("primary") & tests.significant).sum()),
               "generation": generation, "no_cue_accuracy_scope": "initial-correct only" if generation else "both initials"})
    return tests
