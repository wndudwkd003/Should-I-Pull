from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from trainer.type import EvaluationResult
from trainer.type import TrainResult
from trainer.type import TrainerContext


class AbstractTrainer(ABC):
    """Framework-neutral lifecycle for learnable research components."""

    def __init__(self, context: TrainerContext) -> None:
        self.context = context

    def prepare(self) -> None:
        """Prepare model, data, and optimizer state."""

    @abstractmethod
    def fit(self) -> TrainResult:
        """Fit the learnable component and return its artifacts."""

    def evaluate(self) -> EvaluationResult:
        return EvaluationResult()

    def save(self, output_dir: Path) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        return {}

    def run(self) -> TrainResult:
        self.prepare()
        result = self.fit()
        evaluation = self.evaluate()
        saved = self.save(self.context.output_dir)
        result.metrics.update(evaluation.metrics)
        result.artifacts.update(evaluation.artifacts)
        result.artifacts.update(saved)
        return result
