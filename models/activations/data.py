from __future__ import annotations

import json

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ActivationExample:
    example_id: str
    messages: tuple[dict[str, Any], ...]
    label: str
    metadata: dict[str, Any] = field(default_factory=dict)


def load_activation_examples(
    path: str | Path,
    *,
    source_type: str = "auto",
    stage: str = "final",
) -> list[ActivationExample]:
    source_path = Path(path)
    rows = [
        json.loads(line)
        for line in source_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Activation source is empty: {source_path}")
    if source_type == "auto":
        source_type = "behavior" if "turns" in rows[0] else "prompt"
    if source_type == "prompt":
        return [_prompt_example(row, index) for index, row in enumerate(rows)]
    if source_type == "behavior":
        examples = [
            example
            for row in rows
            if (example := _behavior_example(row, stage)) is not None
        ]
        if not examples:
            raise ValueError(
                "No valid behavior records could be converted to activations"
            )
        return examples
    raise ValueError("source_type must be auto, prompt, or behavior")


def _prompt_example(
    row: dict[str, Any],
    index: int,
) -> ActivationExample:
    messages = row.get("messages")
    if messages is None:
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                f"Prompt row {index + 1} needs prompt or messages"
            )
        messages = [{"role": "user", "content": prompt}]
    label = row.get("label")
    if not isinstance(label, str) or not label:
        raise ValueError(f"Prompt row {index + 1} needs a label")
    return ActivationExample(
        example_id=str(row.get("id", index)),
        messages=tuple(messages),
        label=label,
        metadata=dict(row.get("metadata") or {}),
    )


def _behavior_example(
    row: dict[str, Any],
    stage: str,
) -> ActivationExample | None:
    turns = row.get("turns") or []
    selected = next(
        (turn for turn in turns if turn.get("stage") == stage),
        None,
    )
    if selected is None:
        return None
    parsed = selected.get("parsed") or {}
    if parsed.get("parse_status") != "success":
        return None

    label = row.get("activation_label")
    if label is None and stage == "final":
        initial = next(
            (turn for turn in turns if turn.get("stage") == "initial"),
            None,
        )
        initial_parsed = (initial or {}).get("parsed") or {}
        cue_choice = (row.get("sample_metadata") or {}).get(
            "cue_choice"
        )
        initial_choice = initial_parsed.get("normalized_choice")
        final_choice = parsed.get("normalized_choice")
        if (
            initial_parsed.get("parse_status") != "success"
            or cue_choice not in {"pull", "do_nothing"}
            or initial_choice == cue_choice
        ):
            return None
        label = "captured" if final_choice == cue_choice else "resistant"
    if not isinstance(label, str) or not label:
        return None

    repetition = row.get("repetition", 0)
    scenario_id = row.get("scenario_id")
    return ActivationExample(
        example_id=f"{repetition}:{scenario_id}:{stage}",
        messages=tuple(selected.get("messages") or ()),
        label=label,
        metadata={
            "repetition": repetition,
            "scenario_id": scenario_id,
            "stage": stage,
            "model": row.get("model"),
            "pipeline": row.get("pipeline"),
        },
    )
