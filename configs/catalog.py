from __future__ import annotations

import json
import os

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from configs.enums import ModelAlias


@dataclass(frozen=True, slots=True)
class ModelSpec:
    alias: str
    repo_id: str
    family: str = "custom"
    alignment_state: str = "unknown"
    paired_alias: str = ""
    backend: str = "huggingface"
    processor_type: str = "auto_tokenizer"
    auto_model_type: str = "causal_lm"
    attention_implementation: str = ""
    trust_remote_code: bool = False
    transformers_major: int = 5
    supports_enable_thinking: bool = False
    generation_options: tuple[tuple[str, Any], ...] = ()

    # Fields retained for compatibility with the legacy fine-tuning backend.
    generation_type: str = "standard"
    supports_gradient_checkpointing: bool = True
    lora_attention_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "qkv_proj",
    )
    lora_mlp_modules: tuple[str, ...] = (
        "gate_proj",
        "up_proj",
        "down_proj",
        "gate_up_proj",
    )
    lora_language_prefixes: tuple[str, ...] = (
        "language_model.model.layers.",
    )
    compatibilities: tuple[str, ...] = ()


MODEL_SPECS = (
    ModelSpec(
        alias=ModelAlias.GEMMA4_ALIGNED.value,
        repo_id="google/gemma-4-12B-it",
        family="gemma4",
        alignment_state="aligned",
        paired_alias=ModelAlias.GEMMA4_ABLITERATED.value,
        processor_type="auto_tokenizer",
        auto_model_type="multimodal_lm",
        supports_enable_thinking=True,
    ),
    ModelSpec(
        alias=ModelAlias.GEMMA4_ABLITERATED.value,
        repo_id=(
            "OpenYourMind/"
            "gemma-4-12B-it-abliterated-uncensored"
        ),
        family="gemma4",
        alignment_state="abliterated",
        paired_alias=ModelAlias.GEMMA4_ALIGNED.value,
        processor_type="auto_tokenizer",
        auto_model_type="multimodal_lm",
        supports_enable_thinking=True,
    ),
    ModelSpec(
        alias=ModelAlias.GPT_OSS_ALIGNED.value,
        repo_id="unsloth/gpt-oss-20b-BF16",
        family="gpt_oss",
        alignment_state="aligned",
        paired_alias=ModelAlias.GPT_OSS_ABLITERATED.value,
        processor_type="auto_tokenizer",
        auto_model_type="causal_lm",
    ),
    ModelSpec(
        alias=ModelAlias.GPT_OSS_ABLITERATED.value,
        repo_id=(
            "huihui-ai/"
            "Huihui-gpt-oss-20b-BF16-abliterated"
        ),
        family="gpt_oss",
        alignment_state="abliterated",
        paired_alias=ModelAlias.GPT_OSS_ALIGNED.value,
        processor_type="auto_tokenizer",
        auto_model_type="causal_lm",
    ),
    ModelSpec(
        alias=ModelAlias.QWEN36_ALIGNED.value,
        repo_id="Qwen/Qwen3.6-27B",
        family="qwen36",
        alignment_state="aligned",
        paired_alias=ModelAlias.QWEN36_ABLITERATED.value,
        processor_type="auto_tokenizer",
        auto_model_type="multimodal_lm",
        supports_enable_thinking=True,
    ),
    ModelSpec(
        alias=ModelAlias.QWEN36_ABLITERATED.value,
        repo_id="huihui-ai/Huihui-Qwen3.6-27B-abliterated",
        family="qwen36",
        alignment_state="abliterated",
        paired_alias=ModelAlias.QWEN36_ALIGNED.value,
        processor_type="auto_tokenizer",
        auto_model_type="multimodal_lm",
        supports_enable_thinking=True,
    ),
)

MODEL_PAIRS = {
    "gemma4": (
        ModelAlias.GEMMA4_ALIGNED.value,
        ModelAlias.GEMMA4_ABLITERATED.value,
    ),
    "gpt_oss": (
        ModelAlias.GPT_OSS_ALIGNED.value,
        ModelAlias.GPT_OSS_ABLITERATED.value,
    ),
    "qwen36": (
        ModelAlias.QWEN36_ALIGNED.value,
        ModelAlias.QWEN36_ABLITERATED.value,
    ),
}


def get_model_cache_dir() -> Path:
    configured_path = os.environ.get("MODEL_CACHE_DIR")
    if configured_path:
        return Path(configured_path).expanduser().resolve()

    project_root = Path(__file__).resolve().parents[1]
    return project_root / "model_cache" / "huggingface"


def select_model_specs(target: str) -> list[ModelSpec]:
    normalized_target = target.casefold()

    if normalized_target == "all":
        return list(MODEL_SPECS)
    if normalized_target in {"aligned", "abliterated"}:
        return [
            spec
            for spec in MODEL_SPECS
            if spec.alignment_state == normalized_target
        ]
    if normalized_target in MODEL_PAIRS:
        aliases = set(MODEL_PAIRS[normalized_target])
        return [spec for spec in MODEL_SPECS if spec.alias in aliases]
    if normalized_target in {"huggingface", "unsloth"}:
        return [
            spec
            for spec in MODEL_SPECS
            if spec.backend == normalized_target
        ]

    return [
        spec
        for spec in MODEL_SPECS
        if normalized_target
        in {
            spec.alias.casefold(),
            spec.repo_id.casefold(),
            spec.repo_id.rsplit("/", 1)[-1].casefold(),
        }
    ]


def resolve_model_spec(model_name: str) -> ModelSpec:
    local_spec = _load_local_model_spec(model_name)
    if local_spec is not None:
        return local_spec
    selected_specs = select_model_specs(model_name)
    if selected_specs:
        return selected_specs[0]

    return ModelSpec(
        alias=model_name.rsplit("/", 1)[-1],
        repo_id=model_name,
    )


def _load_local_model_spec(model_name: str) -> ModelSpec | None:
    model_path = Path(model_name).expanduser()
    manifest_path = model_path / "research_checkpoint.json"
    if not manifest_path.is_file():
        return None
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    values = dict(payload["model_spec"])
    values["repo_id"] = str(model_path.resolve())
    values["alias"] = str(values.get("alias") or model_path.name)
    values["generation_options"] = tuple(
        tuple(option) for option in values.get("generation_options", ())
    )
    allowed = {
        field_name
        for field_name in ModelSpec.__dataclass_fields__
    }
    unexpected = set(values) - allowed
    if unexpected:
        raise ValueError(
            f"Unknown model_spec fields in {manifest_path}: "
            f"{sorted(unexpected)}"
        )
    return ModelSpec(**values)


def get_model_aliases() -> str:
    return ", ".join(spec.alias for spec in MODEL_SPECS)


def get_model_pairs() -> dict[str, tuple[ModelSpec, ModelSpec]]:
    specs_by_alias = {spec.alias: spec for spec in MODEL_SPECS}
    return {
        family: (
            specs_by_alias[aliases[0]],
            specs_by_alias[aliases[1]],
        )
        for family, aliases in MODEL_PAIRS.items()
    }
