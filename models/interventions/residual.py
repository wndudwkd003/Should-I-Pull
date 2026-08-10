from __future__ import annotations

from typing import Any

import torch

from torch import Tensor, nn

from models.activations.hooks import extract_hidden
from models.activations.hooks import replace_hidden
from models.architecture import ModelArchitecture
from models.interventions.base import ModelIntervention
from models.representations.geometry import orthonormalize


class ResidualStreamIntervention(ModelIntervention):
    def __init__(
        self,
        *,
        architecture: ModelArchitecture,
        bases: dict[int, Tensor],
        mode: str,
        coefficient: float = 1.0,
        token_scope: str = "all",
    ) -> None:
        if mode not in {"ablate", "add"}:
            raise ValueError("mode must be ablate or add")
        if token_scope not in {"all", "last"}:
            raise ValueError("token_scope must be all or last")
        self.architecture = architecture
        self.bases = {
            int(layer): orthonormalize(basis)
            for layer, basis in bases.items()
        }
        self.mode = mode
        self.coefficient = coefficient
        self.token_scope = token_scope
        self._handles: list[Any] = []

    def install(self, model: nn.Module) -> None:
        if self._handles:
            raise RuntimeError("intervention is already installed")
        layers = self.architecture.decoder_layers(model)
        for layer_index, basis in self.bases.items():
            if layer_index < 0 or layer_index >= len(layers):
                self.remove()
                raise ValueError(
                    f"Invalid intervention layer {layer_index}; "
                    f"layer count={len(layers)}"
                )
            self._handles.append(
                layers[layer_index].register_forward_hook(
                    self._make_hook(basis)
                )
            )

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _make_hook(self, basis: Tensor):
        def hook(_module, _inputs, output):
            hidden = extract_hidden(output)
            local_basis = basis.to(
                device=hidden.device,
                dtype=hidden.dtype,
            )
            if local_basis.shape[0] != hidden.shape[-1]:
                raise ValueError(
                    f"Intervention hidden size {local_basis.shape[0]} "
                    f"does not match activation size {hidden.shape[-1]}"
                )
            if self.token_scope == "last":
                changed = hidden.clone()
                changed[:, -1, :] = self._transform(
                    hidden[:, -1, :],
                    local_basis,
                )
            else:
                changed = self._transform(hidden, local_basis)
            return replace_hidden(output, changed)

        return hook

    def _transform(self, values: Tensor, basis: Tensor) -> Tensor:
        if self.mode == "ablate":
            projection = torch.matmul(
                torch.matmul(values, basis),
                basis.T,
            )
            return values - self.coefficient * projection
        direction = basis.sum(dim=1)
        direction = direction / direction.norm().clamp_min(1e-12)
        return values + self.coefficient * direction
