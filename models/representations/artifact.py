from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from torch import Tensor

from models.representations.geometry import orthonormalize


@dataclass(slots=True)
class SubspaceArtifact:
    bases: dict[int, Tensor]
    method: str
    positive_label: str
    negative_label: str
    metadata: dict[str, Any]

    def validate(self) -> None:
        if not self.bases:
            raise ValueError("subspace artifact has no layer bases")
        for layer, basis in self.bases.items():
            if basis.ndim != 2:
                raise ValueError(
                    f"layer {layer} basis must have [hidden, rank] shape"
                )
            gram = basis.float().T @ basis.float()
            identity = torch.eye(gram.shape[0], dtype=gram.dtype)
            if not torch.allclose(gram, identity, atol=1e-4, rtol=1e-4):
                raise ValueError(f"layer {layer} basis is not orthonormal")

    def save(self, path: str | Path) -> Path:
        self.validate()
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        torch.save(
            {
                "format_version": 1,
                "bases": self.bases,
                "method": self.method,
                "positive_label": self.positive_label,
                "negative_label": self.negative_label,
                "metadata": self.metadata,
            },
            temporary,
        )
        temporary.replace(output_path)
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "SubspaceArtifact":
        payload = torch.load(
            Path(path),
            map_location="cpu",
            weights_only=True,
        )
        artifact = cls(
            bases={
                int(layer): orthonormalize(basis.float())
                for layer, basis in payload["bases"].items()
            },
            method=str(payload["method"]),
            positive_label=str(payload["positive_label"]),
            negative_label=str(payload["negative_label"]),
            metadata=dict(payload.get("metadata") or {}),
        )
        artifact.validate()
        return artifact
