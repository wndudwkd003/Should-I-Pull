from __future__ import annotations

import json

from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from data.schema import KCultureSample
from utils.validation_io import save_validation_predictions


PredictionFunction = Callable[
    [Sequence[KCultureSample]],
    list[str],
]
MetricFunction = Callable[
    [Sequence[KCultureSample], Sequence[str]],
    dict[str, Any],
]


class EpochResultCallback(TrainerCallback):
    def __init__(
        self,
        output_dir: str | Path,
        validation_output_dir: str | Path | None = None,
        validation_samples: Sequence[KCultureSample] | None = None,
        prediction_fn: PredictionFunction | None = None,
        metric_fn: MetricFunction | None = None,
        restore_training_fn: Callable[[], None] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        self.validation_output_dir = (
            Path(validation_output_dir)
            if validation_output_dir is not None
            else None
        )
        self.validation_samples = (
            list(validation_samples)
            if validation_samples is not None
            else None
        )
        self.prediction_fn = prediction_fn
        self.metric_fn = metric_fn
        self.restore_training_fn = restore_training_fn

        if self.validation_output_dir is not None:
            self.validation_output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

    def on_evaluate(
        self,
        args: Any,
        state: Any,
        control: Any,
        metrics: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> Any:
        if not state.is_world_process_zero:
            return control

        epoch = float(state.epoch or 0.0)
        epoch_number = int(round(epoch))
        epoch_start = epoch_number - 1

        train_logs = [
            log
            for log in state.log_history
            if "loss" in log
            and "eval_loss" not in log
            and epoch_start
            < float(log.get("epoch", 0.0))
            <= epoch
        ]

        result = {
            "epoch": epoch,
            "global_step": state.global_step,
            "train": train_logs,
            "validation": metrics or {},
        }

        if (
            self.validation_output_dir is not None
            and self.validation_samples is not None
            and self.prediction_fn is not None
        ):
            print(
                f"[Epoch {epoch_number}] "
                "Generating validation predictions"
            )
            try:
                predictions = self.prediction_fn(
                    self.validation_samples
                )
            finally:
                if self.restore_training_fn is not None:
                    self.restore_training_fn()

            prediction_path = (
                self.validation_output_dir
                / f"epoch_{epoch_number:03d}.json"
            )
            save_validation_predictions(
                samples=self.validation_samples,
                predictions=predictions,
                output_path=prediction_path,
                epoch=epoch,
                global_step=state.global_step,
            )
            print(
                f"[Epoch] Predictions saved: "
                f"{prediction_path}"
            )

            if self.metric_fn is not None:
                result["official_metrics"] = self.metric_fn(
                    self.validation_samples,
                    predictions,
                )

        result_path = (
            self.output_dir
            / f"epoch_{epoch_number:03d}.json"
        )

        with result_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=2,
            )

        print(
            f"[Epoch] Results saved: "
            f"{result_path}"
        )

        return control
