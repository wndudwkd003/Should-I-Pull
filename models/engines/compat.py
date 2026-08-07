from __future__ import annotations

import importlib

from collections.abc import Callable
from pathlib import Path
from typing import Any

from transformers import AutoProcessor
from transformers import DynamicCache
from transformers import GenerationMixin
from transformers import PreTrainedModel

from configs.catalog import ModelSpec


PHI4_PAD_TOKEN = "<|phi4_pad|>"
UNSLOTH_FIX_PAD_TOKEN = None
UNSLOTH_PAD_TOKEN_MODULE = None
UNSLOTH_TOKENIZER_UTILS_MODULE = None


def load_unsloth_pad_modules() -> tuple[Any, Any]:
    global UNSLOTH_FIX_PAD_TOKEN
    global UNSLOTH_PAD_TOKEN_MODULE
    global UNSLOTH_TOKENIZER_UTILS_MODULE

    if UNSLOTH_FIX_PAD_TOKEN is None:
        UNSLOTH_PAD_TOKEN_MODULE = importlib.import_module(
            "unsloth_zoo.pad_token"
        )
        UNSLOTH_TOKENIZER_UTILS_MODULE = (
            importlib.import_module(
                "unsloth_zoo.tokenizer_utils"
            )
        )
        UNSLOTH_FIX_PAD_TOKEN = (
            UNSLOTH_TOKENIZER_UTILS_MODULE.fix_pad_token
        )

    return (
        UNSLOTH_PAD_TOKEN_MODULE,
        UNSLOTH_TOKENIZER_UTILS_MODULE,
    )


def apply_legacy_generation_mixin() -> None:
    if hasattr(
        PreTrainedModel,
        "prepare_inputs_for_generation",
    ):
        return

    setattr(
        PreTrainedModel,
        "prepare_inputs_for_generation",
        GenerationMixin.prepare_inputs_for_generation,
    )


def get_legacy_usable_length(
    cache: DynamicCache,
    new_seq_length: int,
    layer_idx: int = 0,
) -> int:
    max_length = cache.get_max_cache_shape()
    previous_seq_length = cache.get_seq_length(layer_idx)

    if (
        max_length is not None
        and previous_seq_length + new_seq_length > max_length
    ):
        return max_length - new_seq_length

    return previous_seq_length


def apply_legacy_dynamic_cache() -> None:
    if hasattr(DynamicCache, "get_usable_length"):
        return

    setattr(
        DynamicCache,
        "get_usable_length",
        get_legacy_usable_length,
    )


def fix_phi4_multimodal_pad_token(
    tokenizer: Any,
    model: Any = None,
    model_config: Any = None,
    *args: Any,
    is_vision_model: bool | None = None,
    allow_add: bool = True,
) -> dict[str, Any]:
    load_unsloth_pad_modules()
    config = (
        model_config
        if model_config is not None
        else getattr(model, "config", None)
    )

    if getattr(config, "model_type", None) != "phi4mm":
        return UNSLOTH_FIX_PAD_TOKEN(
            tokenizer,
            model,
            model_config,
            *args,
            is_vision_model=is_vision_model,
            allow_add=allow_add,
        )

    inner_tokenizer = getattr(
        tokenizer,
        "tokenizer",
        None,
    )

    if inner_tokenizer is None:
        inner_tokenizer = tokenizer

    old_pad_token = getattr(
        inner_tokenizer,
        "pad_token",
        None,
    )
    old_pad_token_id = getattr(
        inner_tokenizer,
        "pad_token_id",
        None,
    )
    eos_token = getattr(
        inner_tokenizer,
        "eos_token",
        None,
    )
    eos_token_id = getattr(
        inner_tokenizer,
        "eos_token_id",
        None,
    )

    if (
        old_pad_token != eos_token
        and old_pad_token_id != eos_token_id
    ):
        return UNSLOTH_FIX_PAD_TOKEN(
            tokenizer,
            model,
            model_config,
            *args,
            is_vision_model=is_vision_model,
            allow_add=allow_add,
        )

    if not allow_add and model is None:
        return UNSLOTH_FIX_PAD_TOKEN(
            tokenizer,
            model,
            model_config,
            *args,
            is_vision_model=is_vision_model,
            allow_add=allow_add,
        )

    added_tokens = inner_tokenizer.add_special_tokens(
        {"pad_token": PHI4_PAD_TOKEN}
    )
    inner_tokenizer.pad_token = PHI4_PAD_TOKEN

    if inner_tokenizer is not tokenizer:
        tokenizer.pad_token = inner_tokenizer.pad_token
        tokenizer.pad_token_id = (
            inner_tokenizer.pad_token_id
        )

    if model is not None:
        embedding_count = (
            model.get_input_embeddings()
            .weight.shape[0]
        )

        if inner_tokenizer.pad_token_id >= embedding_count:
            model.resize_token_embeddings(
                len(inner_tokenizer)
            )

        model.config.update(
            {
                "pad_token_id": (
                    inner_tokenizer.pad_token_id
                )
            }
        )

        if model.generation_config is not None:
            model.generation_config.update(
                pad_token_id=(
                    inner_tokenizer.pad_token_id
                )
            )

    print(
        f"[Model] Phi-4 pad token: "
        f"{PHI4_PAD_TOKEN} "
        f"({inner_tokenizer.pad_token_id})"
    )

    return {
        "changed": True,
        "reason": "equals_eos",
        "old_pad": old_pad_token,
        "new_pad": PHI4_PAD_TOKEN,
        "added": bool(added_tokens),
    }


def apply_phi4_multimodal_pad_token() -> None:
    pad_token_module, tokenizer_utils_module = (
        load_unsloth_pad_modules()
    )
    pad_token_module.fix_pad_token = (
        fix_phi4_multimodal_pad_token
    )
    tokenizer_utils_module.fix_pad_token = (
        fix_phi4_multimodal_pad_token
    )


def load_compatible_processor(
    model_spec: ModelSpec,
    model: Any,
    processor: Any,
    model_path: str | Path,
    cache_dir: str | Path,
    local_files_only: bool,
) -> Any:
    if model_spec.processor_type != "auto_processor":
        return processor

    print(
        f"[Model] Loading processor: "
        f"{model_spec.processor_type}"
    )

    compatible_processor = AutoProcessor.from_pretrained(
        str(model_path),
        cache_dir=str(cache_dir),
        trust_remote_code=model_spec.trust_remote_code,
        local_files_only=local_files_only,
        use_fast=False,
    )

    if "phi4_multimodal_pad_token" in (
        model_spec.compatibilities
    ):
        fix_phi4_multimodal_pad_token(
            tokenizer=compatible_processor,
            model=model,
            model_config=model.config,
        )

    print(
        f"[Model] Processor loaded: "
        f"{type(compatible_processor).__name__}"
    )

    return compatible_processor


MODEL_COMPATIBILITIES: dict[str, Callable[[], None]] = {
    "legacy_generation_mixin": (
        apply_legacy_generation_mixin
    ),
    "legacy_dynamic_cache": (
        apply_legacy_dynamic_cache
    ),
    "phi4_multimodal_pad_token": (
        apply_phi4_multimodal_pad_token
    ),
}


def apply_model_compatibility(
    model_spec: ModelSpec,
) -> None:
    for compatibility in model_spec.compatibilities:
        print(
            f"[Model] Applying compatibility: "
            f"{compatibility}"
        )

        MODEL_COMPATIBILITIES[
            compatibility
        ]()
