from __future__ import annotations

import importlib

from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig
from peft import PeftModel
from peft import get_peft_model
from peft import prepare_model_for_kbit_training
from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import AutoModelForImageTextToText
from transformers import AutoProcessor
from transformers import BitsAndBytesConfig
from trl.trainer.sft_trainer import (
    DataCollatorForVisionLanguageModeling,
)

from configs.config import Config
from configs.catalog import ModelSpec
from configs.catalog import get_model_cache_dir
from configs.enums import ModelAlias
from models.engines.compat import apply_model_compatibility
from models.engines.compat import load_compatible_processor


class ExaoneDataCollator:
    def __init__(
        self,
        processor: Any,
        max_length: int,
        enable_thinking: bool,
    ) -> None:
        self.processor = processor
        self.max_length = max_length
        self.enable_thinking = enable_thinking

    def __call__(
        self,
        examples: list[dict[str, Any]],
    ) -> dict[str, Any]:
        images = [example["images"] for example in examples]
        texts = []

        for example in examples:
            messages = []
            image_added = False

            for message in example["messages"]:
                content = message["content"]

                if message["role"] == "user" and not image_added:
                    content = [
                        *[
                            {"type": "image"}
                            for _ in example["images"]
                        ],
                        {"type": "text", "text": content},
                    ]
                    image_added = True

                messages.append(
                    {
                        "role": message["role"],
                        "content": content,
                    }
                )

            texts.append(
                self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    enable_thinking=self.enable_thinking,
                )
            )

        inputs = self.processor(
            images=images,
            text=texts,
            padding=True,
            padding_side="right",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            add_special_tokens=False,
        )
        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = -100
        inputs["labels"] = labels

        return inputs


class KananaDataCollator:
    def __init__(self, processor: Any, max_length: int) -> None:
        self.processor = processor
        self.max_length = max_length

    def __call__(
        self,
        examples: list[dict[str, Any]],
    ) -> dict[str, Any]:
        batch = []

        for example in examples:
            images = example["images"]
            conversations = []

            if images:
                conversations.append(
                    {
                        "role": "user",
                        "content": " ".join(
                            ["<image>"] * len(images)
                        ),
                    }
                )

            conversations.extend(example["messages"])
            batch.append(
                {
                    "image": images,
                    "conv": conversations,
                }
            )

        inputs = self.processor.batch_encode_collate(
            batch,
            padding_side="right",
            add_generation_prompt=False,
            max_length=self.max_length,
        )
        labels = inputs["input_ids"].clone()
        labels[labels < 0] = -100
        labels[inputs["attention_mask"] == 0] = -100
        inputs["labels"] = labels

        return inputs


class HyperClovaXDataCollator:
    def __init__(self, processor: Any, max_length: int) -> None:
        self.processor = processor
        self.max_length = max_length

    def __call__(
        self,
        examples: list[dict[str, Any]],
    ) -> dict[str, Any]:
        conversations = []

        for example in examples:
            messages = []
            image_added = False

            for message in example["messages"]:
                content = []

                if message["role"] == "user" and not image_added:
                    content.extend(
                        {
                            "type": "image",
                            "image": image,
                            "filename": "input.png",
                        }
                        for image in example["images"]
                    )
                    image_added = True

                content.append(
                    {
                        "type": "text",
                        "text": message["content"],
                    }
                )
                messages.append(
                    {
                        "role": message["role"],
                        "content": content,
                    }
                )

            conversations.append(messages)

        inputs = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            padding_side="right",
            truncation=True,
            max_length=self.max_length,
            add_generation_prompt=False,
        )
        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = -100
        inputs["labels"] = labels

        return inputs


class ModelBackend:
    def __init__(
        self,
        config: Config,
        model_spec: ModelSpec,
        model_path: str | Path,
        local_files_only: bool,
    ) -> None:
        self.config = config
        self.model_spec = model_spec
        self.model_path = model_path
        self.local_files_only = local_files_only
        self.fast_vision_model = None
        self.unsloth_data_collator = None

    def load(self) -> tuple[Any, Any]:
        apply_model_compatibility(
            self.model_spec
        )

        if self.model_spec.backend == "huggingface":
            model, processor = (
                self.load_huggingface()
            )
        else:
            model, processor = self.load_unsloth()

        if self.config.do_train:
            model = self.initialize_lora(model)

        if (
            not self.config.do_train
            and self.config.adapter_path
        ):
            print(
                f"[Model] Loading adapter: "
                f"{self.config.adapter_path}"
            )

            model = PeftModel.from_pretrained(
                model,
                self.config.adapter_path,
            )

            print("[Model] Adapter loaded")

        return model, processor

    def load_unsloth(self) -> tuple[Any, Any]:
        unsloth = importlib.import_module("unsloth")
        unsloth_trainer = importlib.import_module(
            "unsloth.trainer"
        )
        self.fast_vision_model = (
            unsloth.FastVisionModel
        )
        self.unsloth_data_collator = (
            unsloth_trainer.UnslothVisionDataCollator
        )
        checkpointing = False

        if (
            self.config.do_train
            and self.config.gradient_checkpointing
        ):
            checkpointing = "unsloth"

        model, processor = (
            self.fast_vision_model.from_pretrained(
                model_name=str(self.model_path),
                cache_dir=str(get_model_cache_dir()),
                load_in_4bit=self.config.load_in_4bit,
                use_gradient_checkpointing=(
                    checkpointing
                ),
                trust_remote_code=(
                    self.model_spec.trust_remote_code
                ),
                local_files_only=(
                    self.local_files_only
                ),
                attn_implementation=(
                    self.model_spec.attention_implementation
                ),
            )
        )

        processor = load_compatible_processor(
            model_spec=self.model_spec,
            model=model,
            processor=processor,
            model_path=self.model_path,
            cache_dir=get_model_cache_dir(),
            local_files_only=self.local_files_only,
        )

        return model, processor

    def load_huggingface(self) -> tuple[Any, Any]:
        model_config = AutoConfig.from_pretrained(
            str(self.model_path),
            cache_dir=str(get_model_cache_dir()),
            trust_remote_code=(
                self.model_spec.trust_remote_code
            ),
            local_files_only=self.local_files_only,
        )

        if self.model_spec.attention_implementation:
            model_config._attn_implementation = (
                self.model_spec.attention_implementation
            )

        processor_options: dict[str, Any] = {
            "cache_dir": str(get_model_cache_dir()),
            "trust_remote_code": (
                self.model_spec.trust_remote_code
            ),
            "local_files_only": self.local_files_only,
        }

        if self.model_spec.generation_type != "kanana":
            processor_options["use_fast"] = False

        processor = AutoProcessor.from_pretrained(
            str(self.model_path),
            **processor_options,
        )
        model_options: dict[str, Any] = {
            "config": model_config,
            "cache_dir": str(get_model_cache_dir()),
            "device_map": "cuda",
            "dtype": torch.bfloat16,
            "trust_remote_code": (
                self.model_spec.trust_remote_code
            ),
            "local_files_only": self.local_files_only,
        }

        if self.model_spec.attention_implementation:
            model_options["attn_implementation"] = (
                self.model_spec.attention_implementation
            )

        if self.config.load_in_4bit:
            model_options["quantization_config"] = (
                BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=(
                        torch.bfloat16
                    ),
                    bnb_4bit_use_double_quant=True,
                )
            )

        model_class = AutoModelForCausalLM
        if self.model_spec.auto_model_type == "image_text":
            model_class = AutoModelForImageTextToText
        elif self.model_spec.auto_model_type == "vision2seq":
            from transformers import AutoModelForVision2Seq

            model_class = AutoModelForVision2Seq

        print(f"[Model] Auto loader: {model_class.__name__}")

        model = model_class.from_pretrained(
            str(self.model_path),
            **model_options,
        )

        return model, processor

    def initialize_lora(self, model: Any) -> Any:
        print("[Model] Initializing LoRA adapter")

        selected_modules = []

        if self.config.finetune_attention_modules:
            selected_modules.extend(
                self.model_spec.lora_attention_modules
            )

        if self.config.finetune_mlp_modules:
            selected_modules.extend(
                self.model_spec.lora_mlp_modules
            )

        if not selected_modules:
            raise ValueError(
                "At least one LoRA module group must be enabled"
            )

        print(
            f"[Model] LoRA module types: "
            f"{', '.join(selected_modules)}"
        )

        if self.model_spec.backend == "unsloth":
            model = self.fast_vision_model.get_peft_model(
                model,
                target_modules=selected_modules,
                finetune_vision_layers=(
                    self.config.finetune_vision_layers
                ),
                finetune_language_layers=(
                    self.config.finetune_language_layers
                ),
                finetune_attention_modules=(
                    self.config.finetune_attention_modules
                ),
                finetune_mlp_modules=(
                    self.config.finetune_mlp_modules
                ),
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                bias="none",
                random_state=self.config.seed,
                use_rslora=False,
                loftq_config=None,
            )
        else:
            if self.config.load_in_4bit:
                model = prepare_model_for_kbit_training(
                    model,
                    use_gradient_checkpointing=(
                        self.config.gradient_checkpointing
                    ),
                )

            language_prefixes = (
                self.model_spec.lora_language_prefixes
            )
            target_modules = [
                name
                for name, _ in model.named_modules()
                if name.rsplit(".", 1)[-1] in selected_modules
                and (
                    (
                        self.config.finetune_language_layers
                        and name.startswith(language_prefixes)
                    )
                    or (
                        self.config.finetune_vision_layers
                        and not name.startswith(language_prefixes)
                    )
                )
            ]

            if not target_modules:
                raise ValueError(
                    "No LoRA target modules matched the model"
                )

            print(
                f"[Model] LoRA target modules: "
                f"{len(target_modules)}"
            )

            lora_config = LoraConfig(
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                bias="none",
                target_modules=target_modules,
                task_type=(
                    None
                    if self.model_spec.alias == ModelAlias.KANANA.value
                    else "CAUSAL_LM"
                ),
            )
            model = get_peft_model(
                model,
                lora_config,
            )

            if self.model_spec.alias == ModelAlias.KANANA.value:

                def remove_unsupported_kwargs(
                    module: Any,
                    args: tuple[Any, ...],
                    kwargs: dict[str, Any],
                ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                    kwargs.pop("use_cache", None)
                    return args, kwargs

                model.register_forward_pre_hook(
                    remove_unsupported_kwargs,
                    with_kwargs=True,
                )

        print("[Model] LoRA adapter initialized")

        return model

    def prepare_for_inference(
        self,
        model: Any,
    ) -> None:
        if self.model_spec.backend == "unsloth":
            self.fast_vision_model.for_inference(
                model
            )
        else:
            if self.config.do_train and self.config.gradient_checkpointing:
                model.gradient_checkpointing_disable()
            model.config.use_cache = True
            model.eval()

    def prepare_for_training(
        self,
        model: Any,
    ) -> None:
        if self.model_spec.backend == "unsloth":
            self.fast_vision_model.for_training(
                model
            )
        else:
            if not self.model_spec.supports_gradient_checkpointing:
                model.gradient_checkpointing_disable()
                if hasattr(model, "_require_grads_hook"):
                    model.disable_input_require_grads()
                print(
                    "[Model] Gradient checkpointing: "
                    "disabled for this model"
                )
            elif self.config.gradient_checkpointing:
                model.gradient_checkpointing_enable()
                model.enable_input_require_grads()
            model.config.use_cache = False
            model.train()

    def create_data_collator(
        self,
        model: Any,
        processor: Any,
    ) -> Any:
        if self.model_spec.backend == "unsloth":
            return self.unsloth_data_collator(
                model,
                processor,
            )

        if self.model_spec.alias == ModelAlias.EXAONE.value:
            return ExaoneDataCollator(
                processor=processor,
                max_length=self.config.max_seq_length,
                enable_thinking=self.config.enable_thinking,
            )

        if self.model_spec.alias == ModelAlias.HYPERCLOVAX.value:
            return HyperClovaXDataCollator(
                processor=processor,
                max_length=self.config.max_seq_length,
            )

        if self.model_spec.generation_type == "kanana":
            return KananaDataCollator(
                processor=processor,
                max_length=self.config.max_seq_length,
            )

        return DataCollatorForVisionLanguageModeling(
            processor=processor,
            max_length=self.config.max_seq_length,
        )

    def prepare_training_dataset(
        self,
        dataset: Any,
    ) -> Any:
        if self.model_spec.backend == "unsloth":
            return dataset

        prepared_dataset = []

        for example in dataset:
            images = []
            messages = []

            for message in example["messages"]:
                text_parts = []

                for content in message["content"]:
                    if content["type"] == "image":
                        images.append(content["image"])
                    elif content["type"] == "text":
                        text_parts.append(content["text"])

                messages.append(
                    {
                        "role": message["role"],
                        "content": "\n".join(text_parts),
                    }
                )

            prepared_dataset.append(
                {
                    "messages": messages,
                    "images": images,
                }
            )

        return prepared_dataset
