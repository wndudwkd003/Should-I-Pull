from __future__ import annotations

from typing import Any

from models.finetune import FineTuner
from trainer import AbstractTrainer
from trainer import TrainResult


class SFTModelTrainer(AbstractTrainer):
    """AbstractTrainer adapter around the repository's TRL SFT trainer."""

    def __init__(
        self,
        context,
        *,
        train_dataset: Any,
        eval_dataset: Any,
        validation_samples: Any = None,
        prediction_fn: Any = None,
        metric_fn: Any = None,
    ) -> None:
        super().__init__(context)
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.validation_samples = validation_samples
        self.prediction_fn = prediction_fn
        self.metric_fn = metric_fn

    def fit(self) -> TrainResult:
        if self.context.backend is None:
            raise ValueError("SFTModelTrainer requires a model backend")
        tuner = FineTuner(
            config=self.context.config,
            model=self.context.model,
            processor=self.context.processor,
            backend=self.context.backend,
        )
        raw_result = tuner.train(
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            validation_samples=self.validation_samples,
            prediction_fn=self.prediction_fn,
            metric_fn=self.metric_fn,
        )
        metrics = dict(getattr(raw_result, "metrics", {}) or {})
        return TrainResult(metrics=metrics, raw_result=raw_result)
