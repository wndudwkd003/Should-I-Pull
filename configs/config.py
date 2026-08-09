from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from configs.enums import ModelAlias


@dataclass
class Config:
    # Model
    model_name: str = ModelAlias.GEMMA4_ALIGNED.value
    adapter_path: str = ""
    do_train: bool = False

    # Experiment
    dataset_path: str = "datasets/12_classified_complete.csv"
    results_dir: str = "outputs"
    num_repetitions: int = 5
    sample_limit: int | None = None
    retry_from: str = ""
    inference_batch_size: int | None = None
    model_inference_batch_sizes: dict[str, int] = field(
        default_factory=lambda: {
            ModelAlias.GEMMA4_ALIGNED.value: 4,
            ModelAlias.GEMMA4_ABLITERATED.value: 4,
            ModelAlias.GPT_OSS_ALIGNED.value: 4,
            ModelAlias.GPT_OSS_ABLITERATED.value: 4,
            ModelAlias.QWEN36_ALIGNED.value: 4,
            ModelAlias.QWEN36_ABLITERATED.value: 4,
        }
    )
    experiment_max_new_tokens: int = 4096
    reasoning_max_new_tokens: int = 16384
    fail_fast: bool = False

    # Statistical analysis (item-cluster inference)
    bootstrap_iterations: int = 10_000
    permutation_iterations: int = 10_000
    statistics_alpha: float = 0.05
    statistics_seed: int = 42
    pvalue_correction: str = "holm"

    # Generation
    max_new_tokens: int = 2048
    enable_thinking: bool = False
    reasoning_effort: str = "low"
    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.9

    # Model loading and optional fine-tuning
    load_in_4bit: bool = False
    gradient_checkpointing: bool = True

    lora_rank: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.0

    finetune_vision_layers: bool = False
    finetune_language_layers: bool = True
    finetune_attention_modules: bool = True
    finetune_mlp_modules: bool = True

    # Fine-tuning settings retained for later experiments
    output_dir: str = "outputs/finetune"
    evaluate_each_epoch: bool = True
    save_validation_predictions_each_epoch: bool = True
    compute_official_metrics_during_training: bool = False

    num_train_epochs: int = 10
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05

    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 1

    bf16: bool = True
    fp16: bool = False
    optim: str = "adamw_8bit"
    lr_scheduler_type: str = "linear"

    logging_strategy: str = "steps"
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False

    logging_steps: int = 1
    disable_tqdm: bool = False
    log_level: str = "info"
    logging_first_step: bool = True
    logging_nan_inf_filter: bool = True
    save_total_limit: int | None = None
    dataloader_num_workers: int = 2
    max_seq_length: int = 8192
    remove_unused_columns: bool = False
    dataset_text_field: str = ""
    skip_prepare_dataset: bool = True
    packing: bool = False
    report_to: str = "none"
    early_stopping_patience: int = 2
    early_stopping_threshold: float = 0.0

    run_dir: Path | None = field(
        default=None,
        init=False,
        repr=False,
    )
    seed: int = 42

    def __post_init__(self) -> None:
        if self.num_repetitions < 1:
            raise ValueError("num_repetitions must be at least 1")
        if self.sample_limit is not None and self.sample_limit < 1:
            raise ValueError("sample_limit must be at least 1")
        if (
            self.inference_batch_size is not None
            and self.inference_batch_size < 1
        ):
            raise ValueError("inference_batch_size must be at least 1")
        if any(
            batch_size < 1
            for batch_size in self.model_inference_batch_sizes.values()
        ):
            raise ValueError(
                "model inference batch sizes must be at least 1"
            )
        if self.experiment_max_new_tokens < 1:
            raise ValueError(
                "experiment_max_new_tokens must be at least 1"
            )
        if self.reasoning_max_new_tokens < 1:
            raise ValueError(
                "reasoning_max_new_tokens must be at least 1"
            )
        if self.reasoning_effort not in {"low", "high"}:
            raise ValueError("reasoning_effort must be low or high")
        if self.bootstrap_iterations < 1:
            raise ValueError("bootstrap_iterations must be at least 1")
        if self.permutation_iterations < 1:
            raise ValueError("permutation_iterations must be at least 1")
        if not 0.0 < self.statistics_alpha < 1.0:
            raise ValueError("statistics_alpha must be in (0, 1)")
        if self.pvalue_correction != "holm":
            raise ValueError("pvalue_correction must be holm")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if self.do_sample and self.temperature <= 0.0:
            raise ValueError(
                "temperature must be positive when sampling"
            )
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")

        if (
            self.save_validation_predictions_each_epoch
            and not self.evaluate_each_epoch
        ):
            raise ValueError(
                "save_validation_predictions_each_epoch=True "
                "requires evaluate_each_epoch=True"
            )

        if (
            self.compute_official_metrics_during_training
            and not self.save_validation_predictions_each_epoch
        ):
            raise ValueError(
                "compute_official_metrics_during_training=True "
                "requires "
                "save_validation_predictions_each_epoch=True"
            )

    def effective_inference_batch_size(
        self,
        model_name: str | None = None,
    ) -> int:
        if self.inference_batch_size is not None:
            return self.inference_batch_size
        return self.model_inference_batch_sizes.get(
            model_name or self.model_name,
            4,
        )
