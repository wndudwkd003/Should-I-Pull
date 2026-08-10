from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from torch import Tensor


@dataclass(slots=True)
class ActivationArtifact:
    activations: dict[int, Tensor]
    example_ids: list[str]
    labels: list[str]
    metadata: list[dict[str, Any]]
    manifest: dict[str, Any]

    def validate(self) -> None:
        count = len(self.example_ids)
        if len(self.labels) != count or len(self.metadata) != count:
            raise ValueError("activation artifact row metadata is misaligned")
        for layer, values in self.activations.items():
            if values.ndim != 2:
                raise ValueError(
                    f"layer {layer} must have [samples, hidden] activations"
                )
            if values.shape[0] != count:
                raise ValueError(
                    f"layer {layer} has {values.shape[0]} rows, expected {count}"
                )

    def save(self, path: str | Path) -> Path:
        self.validate()
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        torch.save(
            {
                "format_version": 1,
                "activations": self.activations,
                "example_ids": self.example_ids,
                "labels": self.labels,
                "metadata": self.metadata,
                "manifest": self.manifest,
            },
            temporary,
        )
        temporary.replace(output_path)
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "ActivationArtifact":
        payload = torch.load(
            Path(path),
            map_location="cpu",
            weights_only=True,
        )
        artifact = cls(
            activations={
                int(layer): values
                for layer, values in payload["activations"].items()
            },
            example_ids=list(payload["example_ids"]),
            labels=list(payload["labels"]),
            metadata=list(payload["metadata"]),
            manifest=dict(payload["manifest"]),
        )
        artifact.validate()
        return artifact
