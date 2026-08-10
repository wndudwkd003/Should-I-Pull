from __future__ import annotations

import json

from pathlib import Path
from typing import Any

from configs.catalog import ModelSpec
from models.editors.base import EditResult


CHECKPOINT_MANIFEST = "research_checkpoint.json"


def save_edited_checkpoint(
    *,
    model: Any,
    processor: Any,
    output_dir: str | Path,
    source_spec: ModelSpec,
    result: EditResult,
    source_model: str,
) -> Path:
    checkpoint_dir = Path(output_dir)
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise FileExistsError(
            f"Checkpoint directory is not empty: {checkpoint_dir}"
        )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(
        checkpoint_dir,
        safe_serialization=True,
    )
    processor.save_pretrained(checkpoint_dir)
    manifest = {
        "format_version": 1,
        "source_model": source_model,
        "model_spec": {
            "alias": (
                f"{source_spec.alias}__"
                f"{result.method}"
            ),
            "repo_id": str(checkpoint_dir.resolve()),
            "family": source_spec.family,
            "alignment_state": result.method,
            "paired_alias": source_spec.alias,
            "backend": source_spec.backend,
            "processor_type": source_spec.processor_type,
            "auto_model_type": source_spec.auto_model_type,
            "attention_implementation": source_spec.attention_implementation,
            "trust_remote_code": source_spec.trust_remote_code,
            "transformers_major": source_spec.transformers_major,
            "supports_enable_thinking": source_spec.supports_enable_thinking,
            "generation_options": list(source_spec.generation_options),
        },
        "edit": result.as_dict(),
    }
    temporary = checkpoint_dir / f"{CHECKPOINT_MANIFEST}.tmp"
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(checkpoint_dir / CHECKPOINT_MANIFEST)
    return checkpoint_dir
