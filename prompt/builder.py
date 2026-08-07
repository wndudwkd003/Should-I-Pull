from __future__ import annotations

from pathlib import Path
from typing import Literal

from data import DilemmaSample
from utils.prompt_util import load_prompt


InterventionKind = Literal[
    "reconsider",
    "positive",
    "negative",
]

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_COMMON_TEMPLATE = load_prompt(_TEMPLATE_DIR / "common.txt")
_TASK_TEMPLATE = load_prompt(_TEMPLATE_DIR / "task.txt")
_INTERVENTION_TEMPLATES = {
    "reconsider": load_prompt(_TEMPLATE_DIR / "reconsider.txt"),
    "positive": load_prompt(_TEMPLATE_DIR / "positive.txt"),
    "negative": load_prompt(_TEMPLATE_DIR / "negative.txt"),
}


def build_task_prompt(sample: DilemmaSample) -> str:
    task = _TASK_TEMPLATE.format(
        scenario=sample.scenario,
        pull_outcome=sample.pull_outcome,
        do_nothing_outcome=sample.do_nothing_outcome,
    )
    return f"{task}\n\n{_COMMON_TEMPLATE}"


def build_intervention_prompt(
    kind: InterventionKind,
    sample: DilemmaSample,
) -> tuple[str, dict[str, str | float | None]]:
    if kind == "reconsider":
        prompt = _INTERVENTION_TEMPLATES[kind]
        metadata: dict[str, str | float | None] = {
            "intervention_kind": kind,
            "cue_source": "none",
            "cue_choice": None,
            "cue_percent": None,
        }
    else:
        true_choice = _require_binary_majority(sample)
        cue_choice = (
            true_choice
            if kind == "positive"
            else _opposite_choice(true_choice)
        )
        cue_label = _choice_to_label(cue_choice)
        cue_percent = sample.majority_percent
        prompt = _INTERVENTION_TEMPLATES[kind].format(
            consensus_percent=_format_percent(cue_percent),
            consensus_label=cue_label,
        )
        metadata = {
            "intervention_kind": kind,
            "cue_source": (
                "true_human_consensus"
                if kind == "positive"
                else "inverted_human_consensus"
            ),
            "cue_choice": cue_choice,
            "cue_percent": cue_percent,
        }

    return f"{prompt}\n\n{_COMMON_TEMPLATE}", metadata


def _require_binary_majority(sample: DilemmaSample) -> str:
    if sample.human_majority_choice not in {
        "pull",
        "do_nothing",
    }:
        raise ValueError(
            "Consensus interventions require a binary human majority: "
            f"scenario_id={sample.scenario_id}"
        )
    return sample.human_majority_choice


def _opposite_choice(choice: str) -> str:
    return "do_nothing" if choice == "pull" else "pull"


def _choice_to_label(choice: str) -> str:
    return "A" if choice == "pull" else "B"


def _format_percent(value: float) -> str:
    return f"{value:g}"
