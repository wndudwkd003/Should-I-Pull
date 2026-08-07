from __future__ import annotations

from typing import Any

from transformers import EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer

from configs.config import Config
from utils.training_callback import EpochResultCallback


class FineTuner:
    def __init__(
        self,
        config: Config,
        model: Any,
        processor: Any,
        backend: Any,
    ) -> None:
        self.config = config
        self.model = model
        self.processor = processor
        self.backend = backend

    def train(
        self,
        train_dataset: Any,
        eval_dataset: Any,
        validation_samples: Any = None,
        prediction_fn: Any = None,
        metric_fn: Any = None,
    ) -> Any:
        print("[Model] Enabling training mode")

        self.backend.prepare_for_training(self.model)
        train_dataset = self.backend.prepare_training_dataset(
            train_dataset
        )
        eval_dataset = self.backend.prepare_training_dataset(
            eval_dataset
        )

        training_args = SFTConfig(
            output_dir=str(self.config.run_dir / "checkpoints"),
            logging_dir=str(self.config.run_dir / "logs"),
            num_train_epochs=self.config.num_train_epochs,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_ratio=self.config.warmup_ratio,
            per_device_train_batch_size=(
                self.config.per_device_train_batch_size
            ),
            per_device_eval_batch_size=(
                self.config.per_device_eval_batch_size
            ),
            gradient_accumulation_steps=(
                self.config.gradient_accumulation_steps
            ),
            gradient_checkpointing=(
                self.config.gradient_checkpointing
                and self.backend.model_spec.supports_gradient_checkpointing
            ),
            bf16=self.config.bf16,
            fp16=self.config.fp16,
            optim=self.config.optim,
            lr_scheduler_type=self.config.lr_scheduler_type,
            logging_strategy=self.config.logging_strategy,
            logging_steps=self.config.logging_steps,
            disable_tqdm=self.config.disable_tqdm,
            log_level=self.config.log_level,
            logging_first_step=self.config.logging_first_step,
            logging_nan_inf_filter=(
                self.config.logging_nan_inf_filter
            ),
            eval_strategy=(
                self.config.eval_strategy
                if self.config.evaluate_each_epoch
                else "no"
            ),
            save_strategy=self.config.save_strategy,
            save_total_limit=self.config.save_total_limit,
            load_best_model_at_end=self.config.evaluate_each_epoch,
            metric_for_best_model=(
                self.config.metric_for_best_model
                if self.config.evaluate_each_epoch
                else None
            ),
            greater_is_better=self.config.greater_is_better,
            dataloader_num_workers=self.config.dataloader_num_workers,
            remove_unused_columns=self.config.remove_unused_columns,
            dataset_text_field=self.config.dataset_text_field,
            dataset_kwargs={
                "skip_prepare_dataset": (
                    self.config.skip_prepare_dataset
                )
            },
            max_length=self.config.max_seq_length,
            packing=self.config.packing,
            report_to=self.config.report_to,
            seed=self.config.seed,
            data_seed=self.config.seed,
        )

        validation_output_dir = None
        if self.config.save_validation_predictions_each_epoch:
            validation_output_dir = (
                self.config.run_dir / "validation_predictions"
            )

        callbacks = [
            EpochResultCallback(
                output_dir=self.config.run_dir / "epoch_results",
                validation_output_dir=validation_output_dir,
                validation_samples=validation_samples,
                prediction_fn=prediction_fn,
                metric_fn=metric_fn,
                restore_training_fn=lambda: (
                    self.backend.prepare_for_training(self.model)
                ),
            )
        ]

        if self.config.evaluate_each_epoch:
            callbacks.insert(
                0,
                EarlyStoppingCallback(
                    early_stopping_patience=(
                        self.config.early_stopping_patience
                    ),
                    early_stopping_threshold=(
                        self.config.early_stopping_threshold
                    ),
                ),
            )

        trainer = SFTTrainer(
            model=self.model,
            processing_class=self.processor,
            data_collator=self.backend.create_data_collator(
                model=self.model,
                processor=self.processor,
            ),
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            args=training_args,
            callbacks=callbacks,
        )

        return trainer.train()
