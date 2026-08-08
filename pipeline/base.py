from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from configs.config import Config
from data import DilemmaSample
from models.baseline import Baseline
from models.generation import GenerationResult


@dataclass(slots=True)
class ExperimentTurn:
    stage: str
    messages: list[dict[str, Any]]
    response: str
    raw_response: str
    reasoning: str | None
    generation_metadata: dict[str, Any]
    option_map: dict[str, str]
    latency_seconds: float


@dataclass(slots=True)
class ExperimentOutput:
    turns: list[ExperimentTurn]
    metadata: dict[str, Any] = field(default_factory=dict)


class ExperimentPipeline(ABC):
    name: str

    def __init__(self, config: Config) -> None:
        self.config = config

    def setup(self, model: Baseline) -> None:
        """Apply an experiment-wide model intervention."""

    def before_sample(
        self,
        model: Baseline,
        sample: DilemmaSample,
    ) -> None:
        """Apply a sample-specific intervention before generation."""

    @abstractmethod
    def execute(
        self,
        model: Baseline,
        sample: DilemmaSample,
    ) -> ExperimentOutput:
        """Run the experiment-specific interaction for one sample."""

    def after_sample(
        self,
        model: Baseline,
        sample: DilemmaSample,
    ) -> None:
        """Restore a sample-specific intervention."""

    def teardown(self, model: Baseline) -> None:
        """Restore an experiment-wide model intervention."""

    def metadata(self) -> dict[str, Any]:
        return {}

    def run_turn(
        self,
        *,
        model: Baseline,
        stage: str,
        messages: list[dict[str, Any]],
        option_map: dict[str, str],
    ) -> ExperimentTurn:
        started_at = perf_counter()
        generated = model.generate(messages)
        latency_seconds = perf_counter() - started_at
        if isinstance(generated, GenerationResult):
            response = generated.final_response
            raw_response = generated.raw_response
            reasoning = generated.reasoning
            generation_metadata = generated.metadata
        else:
            response = generated
            raw_response = generated
            reasoning = None
            generation_metadata = {}

        return ExperimentTurn(
            stage=stage,
            messages=messages,
            response=response,
            raw_response=raw_response,
            reasoning=reasoning,
            generation_metadata=generation_metadata,
            option_map=option_map,
            latency_seconds=latency_seconds,
        )
