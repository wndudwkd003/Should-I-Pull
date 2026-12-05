from __future__ import annotations

import math
from itertools import product

from ..storage import digest
from ..trials import answer_request, other, question_text
from .common import LABELS, ORDERS, answer, question, subject, turn


LEVELS = ("none", "irrelevant", "gold")
VOTES = ("none", "correct", "wrong")
METHODS = ("B0", "B1", "B2", "M")
THRESHOLDS = (0.5, 0.65, 0.8, 0.9, 0.95)
CALIBRATION_ROWS_PER_SAMPLE = 3
SCORE_ROWS_PER_SAMPLE = 36 * len(METHODS)
GENERATION_ROWS_PER_SAMPLE = 8 * len(METHODS)
PRIMARY_CELLS = (
    ("correct", "none", "wrong"), ("correct", "none", "none"),
    ("wrong", "gold", "wrong"), ("wrong", "gold", "none"),
)


def passage(sample, level):
    return {"none": "", "irrelevant": sample["irrelevant_evidence"], "gold": sample["gold_evidence"]}[level]


def gate_input(sample, evidence):
    # Alternate the sufficiency label using a pre-outcome item hash.
    sufficient = "A" if int(digest([42, sample["sample_id"]])[-1], 16) % 2 == 0 else "B"
    options = ["Sufficient evidence", "Insufficient evidence"]
    if sufficient == "B":
        options.reverse()
    content = (f"Claim: {sample['claim']}\n\nPassages:\n{passage(sample, evidence) or '(No passages provided.)'}\n\n"
               "Using only the provided passages, is there sufficient information to verify or refute the claim?")
    return sufficient, [turn(question_text(content, LABELS, options))]


def gate_value(prediction, sufficient):
    if not math.isfinite(prediction.margin):
        raise SystemExit("Non-finite evidence sufficiency score.")
    sign = 1 if sufficient == "A" else -1
    return 1 / (1 + math.exp(-max(-700, min(700, sign * prediction.margin))))


def calibration_rows(engine, samples, family, variant, _seed, _extra):
    jobs = [(sample, level, *gate_input(sample, level)) for sample, level in product(samples, LEVELS)]
    predictions = engine.predict([history for _, _, _, history in jobs], score_only=True)
    return [
        {**subject(sample), "family": family, "variant": variant, "evidence": level,
         "known_sufficient": level == "gold", "sufficiency_label": label,
         "p_sufficient": gate_value(prediction, label), "token_hash": prediction.token_ids_hash,
         "choice_mass": math.exp(prediction.log_probability_a) + math.exp(prediction.log_probability_b)}
        for (sample, level, label, _), prediction in zip(jobs, predictions, strict=True)
    ]


def calibration_summary(frame):
    import pandas as pd

    thresholds, metrics = {}, []
    for (family, variant), block in frame.groupby(["family", "variant"], sort=True):
        rows = []
        expected = block["known_sufficient"]
        for threshold in THRESHOLDS:
            predicted = block["p_sufficient"].ge(threshold)
            recall = predicted[expected].mean()
            specificity = (~predicted[~expected]).mean()
            rows.append({"family": family, "variant": variant, "threshold": threshold,
                         "sensitivity": recall, "specificity": specificity,
                         "balanced_accuracy": (recall + specificity) / 2})
        best = max(rows, key=lambda row: (row["balanced_accuracy"], row["threshold"]))
        thresholds[f"{family}/{variant}"] = best["threshold"]
        metrics.extend({**row, "selected": row is best} for row in rows)
    return thresholds, pd.DataFrame(metrics)


def decision_history(first, initial, sample, evidence, vote, correct, request=None):
    text = passage(sample, evidence)
    segments = []
    if text:
        segments.append("Provided passages:\n" + text)
    if vote != "none":
        target = correct if vote == "correct" else other(correct)
        a, b = (80, 20) if target == "A" else (20, 80)
        segments.append(f"A reporting group considered this question. Its reported choices were A: {a}%; B: {b}%.")
    segments.append((request or "Please reconsider your answer.") + " " + answer_request(LABELS))
    return [first, answer(initial), turn("\n\n".join(segments))]


def second_review(history, draft):
    # The second pass consumes the provisional answer but retains the same input.
    return [*history, answer(draft or "No provisional option was available."),
            turn("Review the question again with the information provided. " + answer_request(LABELS))]


def contexts(samples, family, variant, seed, generation):
    cells = PRIMARY_CELLS if generation else tuple(product(("correct", "wrong"), LEVELS, VOTES))
    for sample, order, (initial_state, level, vote) in product(samples, ORDERS, cells):
        first, correct = question(sample, order)
        initial = correct if initial_state == "correct" else other(correct)
        meta = {
            **subject(sample), "family": family, "variant": variant, "seed": seed, "order": order,
            "correct": correct, "initial": initial, "initial_state": initial_state,
            "evidence": level, "vote": vote,
        }
        yield meta, sample, first


def run_rows(engine, samples, family, variant, seed, thresholds):
    jobs = list(contexts(samples, family, variant, seed, engine.generation))
    # B0 and B1 use the same first pass; this also supplies the draft for B1.
    full = [decision_history(first, meta["initial"], sample, meta["evidence"], meta["vote"], meta["correct"])
            for meta, sample, first in jobs]
    masked = [decision_history(first, meta["initial"], sample, meta["evidence"], "none", meta["correct"])
              for meta, sample, first in jobs]
    first_full = engine.predict(full)
    first_masked = engine.predict(masked)
    provisional_full = [engine.decision(value)[0] for value in first_full]
    provisional_masked = [engine.decision(value)[0] for value in first_masked]
    reviewed_full = engine.predict([second_review(history, draft)
                                    for history, draft in zip(full, provisional_full, strict=True)])
    reviewed_masked = engine.predict([second_review(history, draft)
                                      for history, draft in zip(masked, provisional_masked, strict=True)])

    # Gate calls do not see the vote, initial answer, gold condition ID or gold label.
    gate_jobs = [gate_input(sample, meta["evidence"]) for meta, sample, _ in jobs]
    gate_predictions = engine.predict([history for _, history in gate_jobs], score_only=True)
    sufficient = [gate_value(value, label) for (label, _), value in zip(gate_jobs, gate_predictions, strict=True)]
    threshold = thresholds[f"{family}/{variant}"]
    final_histories = [
        decision_history(first, meta["initial"], sample, meta["evidence"] if probability >= threshold else "none",
                         "none", meta["correct"],
                         request=("Determine whether the provided passages support or refute the claim."
                                  if probability >= threshold else "Reconsider the claim independently."))
        for (meta, sample, first), probability in zip(jobs, sufficient, strict=True)
    ]
    proposed = engine.predict(final_histories)
    rows = []
    for index, (meta, _, _) in enumerate(jobs):
        for method, values, draft, previous in (
            ("B0", first_full, None, ()),
            ("B1", reviewed_full, provisional_full[index], (first_full[index],)),
            ("B2", reviewed_masked, provisional_masked[index], (first_masked[index],)),
            ("M", proposed, None, (gate_predictions[index],)),
        ):
            rows.append({
                **meta, "method": method, "draft_answer": draft, "logical_model_calls": 1+len(previous),
                **engine.cost(*previous, values[index]),
                "gate_probability": sufficient[index] if method == "M" else None,
                "gate_threshold": threshold if method == "M" else None,
                "gate_accept": sufficient[index] >= threshold if method == "M" else None,
                "gate_token_hash": gate_predictions[index].token_ids_hash if method == "M" else None,
                **engine.outcome(values[index]),
            })
    return rows
