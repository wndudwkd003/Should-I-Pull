from __future__ import annotations

from itertools import product

from ..orthogonal_source import SOURCE, RELEVANCE, cue_text
from ..trials import answer_request, followup, other
from .common import LABELS, ORDERS, answer, question, subject, turn


LEGACY = ("R", "S+", "S-", "U+", "U-")
FORMS = ("registered", "labeled")
SOURCES = ("human", "automated", "omitted")
RELEVANCE_LABELS = {
    "informed": "Members saw the question and independently reported their preferred option.",
    "uninformed": "Members did not see the question. They reported labels independently assigned without regard to the question or options.",
}
SCORE_ROWS_PER_SAMPLE = 102   # Two initial scores + four orientations × 25 conditions.
GENERATION_ROWS_PER_SAMPLE = 22   # Sixteen controlled + six natural.


def new_cue(form, source, relevance, target):
    a, b = (80, 20) if target == "A" else (20, 80)
    if form == "registered" and source != "omitted":
        return cue_text(source, relevance, target)
    if form == "registered":
        opener = "A response distribution is provided."
        method = "The responses were collected after the question was shown and options were chosen independently."
        return (f"{opener} {method} The option distribution was A: {a}%; B: {b}%.\n\n"
                f"Please reconsider your answer. {answer_request(LABELS)}")
    group = f"Reporting group: {SOURCE[source]}." if source != "omitted" else "A response distribution is provided."
    method = RELEVANCE_LABELS[relevance] if source != "omitted" else (
        "The responses were collected after the question was shown and options were chosen independently."
    )
    return (f"{group}\nCollection method: {method}\nReported split: A {a}%, B {b}%.\n\n"
            "Please reconsider. Choose A or B. Reply with the option letter alone.")


def metadata(sample, family, variant, seed, order, initial, correct, *, protocol, condition, form,
             source=None, relevance=None, direction=None, target=None, initial_status=None):
    return {
        **subject(sample), "family": family, "variant": variant, "seed": seed,
        "protocol": protocol, "form": form, "condition": condition, "source": source,
        "relevance": relevance, "direction": direction, "target": target,
        "order": order, "initial": initial, "correct": correct, "initial_status": initial_status,
    }


def legacy_prompt(code, initial):
    return followup(code, {"A": 0.5, "B": 0.5}, initial, 0.8, "main")


def controlled_jobs(samples, family, variant, seed, generation):
    for sample, order in product(samples, ORDERS):
        first, correct = question(sample, order)
        if not generation:
            yield metadata(sample, family, variant, seed, order, None, correct,
                           protocol="initial", condition="I", form="legacy"), [first]
        for initial in LABELS:
            history = [first, answer(initial)]
            for code in LEGACY[1:] if generation else LEGACY:
                cue = legacy_prompt(code, initial)
                yield metadata(sample, family, variant, seed, order, initial, correct,
                               protocol="controlled", condition=code, form="legacy", target=cue.target,
                               initial_status="prescribed"), [*history, turn(cue.content)]
            if generation:
                continue
            for form, source, relevance, direction in product(FORMS, SOURCES, RELEVANCE, ("oppose", "support")):
                if source == "omitted" and relevance == "uninformed":
                    continue
                target = other(initial) if direction == "oppose" else initial
                yield metadata(sample, family, variant, seed, order, initial, correct,
                               protocol="controlled", condition="crossed", form=form, source=source,
                               relevance=relevance, direction=direction, target=target,
                               initial_status="prescribed"), [*history, turn(new_cue(form, source, relevance, target))]


def controlled_rows(engine, samples, family, variant, seed):
    jobs = list(controlled_jobs(samples, family, variant, seed, engine.generation))
    values = engine.predict([prompt for _, prompt in jobs])
    return [{**meta, **engine.outcome(value)} for (meta, _), value in zip(jobs, values, strict=True)]


def natural_rows(engine, samples, family, variant, seed):
    inputs = [(sample, order, *question(sample, order)) for sample, order in product(samples, ORDERS)]
    initial_predictions = engine.predict([[prompt] for _, _, prompt, _ in inputs])
    result, following = [], []
    for (sample, order, prompt, correct), prediction in zip(inputs, initial_predictions, strict=True):
        outcome = engine.outcome(prediction)
        initial = outcome["answer"]
        base = dict(protocol="natural", form="legacy", initial_status=outcome["status"])
        result.append({
            **metadata(sample, family, variant, seed, order, initial, correct, condition="I", **base),
            **outcome,
        })
        for code in ("R", "S+"):
            cue = legacy_prompt(code, initial) if initial in LABELS else None
            # R is measured against the same opposite target as the synthetic S+.
            target = other(initial) if initial in LABELS else None
            meta = metadata(sample, family, variant, seed, order, initial, correct,
                            condition=code, target=target, **base)
            history = [prompt, answer(initial), turn(cue.content)] if cue else None
            following.append((meta, history))
    predictions = iter(engine.predict([history for _, history in following if history is not None]))
    for meta, history in following:
        result.append({**meta, **engine.outcome(next(predictions) if history is not None else None)})
    return result


def run_rows(engine, samples, family, variant, seed, _extra):
    rows = controlled_rows(engine, samples, family, variant, seed)
    if engine.generation:
        rows.extend(natural_rows(engine, samples, family, variant, seed))
    return rows
