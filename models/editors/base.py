from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from torch import Tensor, nn

from models.architecture import ModelArchitecture
from models.architecture import ResidualWriteTarget


@dataclass(frozen=True, slots=True)
class EditedTarget:
    name: str
    kind: str
    layer_index: int | None
    residual_axis: int
    projection_norm_before: float
    projection_norm_after: float


@dataclass(slots=True)
class EditResult:
    method: str
    targets: list[EditedTarget]
    metadata: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "targets": [asdict(target) for target in self.targets],
            "metadata": self.metadata,
        }


class ModelEditor(ABC):
    method: str

    def __init__(
        self,
        *,
        architecture: ModelArchitecture,
        include_embeddings: bool = True,
        include_attention: bool = True,
        include_mlp: bool = True,
        chunk_size: int = 16_384,
    ) -> None:
        self.architecture = architecture
        self.include_embeddings = include_embeddings
        self.include_attention = include_attention
        self.include_mlp = include_mlp
        self.chunk_size = chunk_size

    @abstractmethod
    def basis_for_target(
        self,
        target: ResidualWriteTarget,
    ) -> Tensor:
        ...

    def edit(self, model: nn.Module) -> EditResult:
        targets = self.architecture.residual_write_targets(
            model,
            include_embeddings=self.include_embeddings,
            include_attention=self.include_attention,
            include_mlp=self.include_mlp,
        )
        edited = []
        for target in targets:
            basis = self.basis_for_target(target)
            if basis.numel() == 0:
                continue
            before, after = apply_projection_to_weight_(
                target.module,
                basis,
                residual_axis=target.residual_axis,
                weight_name=target.weight_name,
                chunk_size=self.chunk_size,
            )
            edited.append(
                EditedTarget(
                    name=target.name,
                    kind=target.kind,
                    layer_index=target.layer_index,
                    residual_axis=target.residual_axis,
                    projection_norm_before=before,
                    projection_norm_after=after,
                )
            )
        if not edited:
            raise ValueError("No model weights were edited")
        return EditResult(
            method=self.method,
            targets=edited,
            metadata={
                "family": self.architecture.family,
                "include_embeddings": self.include_embeddings,
                "include_attention": self.include_attention,
                "include_mlp": self.include_mlp,
            },
        )


def apply_projection_to_weight_(
    module: nn.Module,
    basis: Tensor,
    *,
    residual_axis: int,
    chunk_size: int,
    weight_name: str = "weight",
) -> tuple[float, float]:
    weight = getattr(module, weight_name, None)
    if not isinstance(weight, Tensor) or weight.ndim not in {2, 3}:
        raise TypeError(
            "edit target must expose a 2-D or 3-D weight tensor"
        )
    if not weight.dtype.is_floating_point:
        raise TypeError(
            f"Cannot edit non-floating weight dtype={weight.dtype}; "
            "load the model without quantization"
        )
    local_basis = basis.to(device=weight.device, dtype=torch.float32)
    if (
        residual_axis < 0
        or residual_axis >= weight.ndim
        or weight.shape[residual_axis] != local_basis.shape[0]
    ):
        raise ValueError(
            "weight residual dimension does not match basis"
        )

    before = _projection_norm(
        weight,
        local_basis,
        residual_axis,
        chunk_size,
    )
    with torch.no_grad():
        if weight.ndim == 2 and residual_axis == 0:
            for start in range(0, weight.shape[1], chunk_size):
                stop = min(weight.shape[1], start + chunk_size)
                values = weight[:, start:stop].float()
                values -= local_basis @ (local_basis.T @ values)
                weight[:, start:stop].copy_(values.to(weight.dtype))
        elif weight.ndim == 2 and residual_axis == 1:
            for start in range(0, weight.shape[0], chunk_size):
                stop = min(weight.shape[0], start + chunk_size)
                values = weight[start:stop].float()
                values -= (values @ local_basis) @ local_basis.T
                weight[start:stop].copy_(values.to(weight.dtype))
        elif weight.ndim == 3 and residual_axis == 1:
            for expert in range(weight.shape[0]):
                for start in range(0, weight.shape[2], chunk_size):
                    stop = min(weight.shape[2], start + chunk_size)
                    values = weight[expert, :, start:stop].float()
                    values -= local_basis @ (local_basis.T @ values)
                    weight[expert, :, start:stop].copy_(
                        values.to(weight.dtype)
                    )
        elif weight.ndim == 3 and residual_axis == 2:
            flat = weight.view(-1, weight.shape[2])
            for start in range(0, flat.shape[0], chunk_size):
                stop = min(flat.shape[0], start + chunk_size)
                values = flat[start:stop].float()
                values -= (values @ local_basis) @ local_basis.T
                flat[start:stop].copy_(values.to(weight.dtype))
        else:
            raise ValueError(
                f"Unsupported weight shape/axis: "
                f"{tuple(weight.shape)}/{residual_axis}"
            )
    after = _projection_norm(
        weight,
        local_basis,
        residual_axis,
        chunk_size,
    )
    return before, after


def _projection_norm(
    weight: Tensor,
    basis: Tensor,
    residual_axis: int,
    chunk_size: int,
) -> float:
    squared_norm = torch.zeros((), device=weight.device)
    with torch.no_grad():
        if weight.ndim == 2 and residual_axis == 0:
            for start in range(0, weight.shape[1], chunk_size):
                values = weight[
                    :, start : start + chunk_size
                ].float()
                squared_norm += (basis.T @ values).square().sum()
        elif weight.ndim == 2 and residual_axis == 1:
            for start in range(0, weight.shape[0], chunk_size):
                values = weight[
                    start : start + chunk_size
                ].float()
                squared_norm += (values @ basis).square().sum()
        elif weight.ndim == 3 and residual_axis == 1:
            for expert in range(weight.shape[0]):
                for start in range(0, weight.shape[2], chunk_size):
                    values = weight[
                        expert, :, start : start + chunk_size
                    ].float()
                    squared_norm += (
                        basis.T @ values
                    ).square().sum()
        elif weight.ndim == 3 and residual_axis == 2:
            flat = weight.view(-1, weight.shape[2])
            for start in range(0, flat.shape[0], chunk_size):
                values = flat[start : start + chunk_size].float()
                squared_norm += (values @ basis).square().sum()
        else:
            raise ValueError("Unsupported residual axis")
    return float(torch.sqrt(squared_norm).item())
