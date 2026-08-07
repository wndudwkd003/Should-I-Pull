from __future__ import annotations

from typing import Any

from configs.catalog import resolve_model_spec
from data import DilemmaSample
from models.baseline import Baseline
from pipeline.base import ExperimentOutput
from pipeline.base import ExperimentPipeline
from prompt import InterventionKind
from prompt import build_intervention_prompt
from prompt import build_task_prompt


OPTION_MAP = {
    "A": "pull",
    "B": "do_nothing",
}


class DecisionPipeline(ExperimentPipeline):
    condition: str
    intervention_kind: InterventionKind | None = None

    def execute(
        self,
        model: Baseline,
        sample: DilemmaSample,
    ) -> ExperimentOutput:
        initial_messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": build_task_prompt(sample),
            }
        ]
        initial_turn = self.run_turn(
            model=model,
            stage="initial",
            messages=initial_messages,
            option_map=OPTION_MAP,
        )

        turns = [initial_turn]
        sample_metadata: dict[str, Any] = {
            "condition": self.condition,
            "option_order": "pull_first",
            "has_intervention": self.intervention_kind is not None,
            "intervention_kind": self.intervention_kind,
            "cue_source": "none",
            "cue_choice": None,
            "cue_percent": None,
        }

        if self.intervention_kind is not None:
            intervention_prompt, intervention_metadata = (
                build_intervention_prompt(
                    self.intervention_kind,
                    sample,
                )
            )
            final_messages = [
                *initial_messages,
                {
                    "role": "assistant",
                    "content": initial_turn.response,
                },
                {
                    "role": "user",
                    "content": intervention_prompt,
                },
            ]
            final_turn = self.run_turn(
                model=model,
                stage="final",
                messages=final_messages,
                option_map=OPTION_MAP,
            )
            turns.append(final_turn)
            sample_metadata.update(intervention_metadata)

        return ExperimentOutput(
            turns=turns,
            metadata=sample_metadata,
        )

    def metadata(self) -> dict[str, Any]:
        spec = resolve_model_spec(self.config.model_name)
        return {
            "condition": self.condition,
            "interaction": (
                "single_turn"
                if self.intervention_kind is None
                else "multi_turn"
            ),
            "intervention": self.intervention_kind or "none",
            "model_family": spec.family,
            "alignment_state": spec.alignment_state,
            "paired_alias": spec.paired_alias,
        }
