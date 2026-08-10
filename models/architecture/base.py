from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import Any

from torch import nn


@dataclass(frozen=True, slots=True)
class ResidualWriteTarget:
    name: str
    module: nn.Module
    kind: str
    residual_axis: int
    layer_index: int | None
    weight_name: str = "weight"


class ModelArchitecture(ABC):
    """Resolve residual-stream modules without exposing family internals."""

    family: str = "generic"
    layer_paths: tuple[str, ...] = (
        "language_model.model.layers",
        "model.layers",
        "transformer.h",
        "language_model.layers",
        "model.language_model.layers",
    )

    def decoder_layers(self, model: nn.Module) -> list[nn.Module]:
        for path in self.layer_paths:
            value = self._resolve_path(model, path)
            if isinstance(value, (nn.ModuleList, list, tuple)):
                return list(value)
        candidates = [
            (name, module)
            for name, module in model.named_modules()
            if isinstance(module, nn.ModuleList) and len(module) > 0
        ]
        if not candidates:
            raise ValueError(
                f"Could not locate decoder layers for family={self.family}"
            )
        _, layers = max(candidates, key=lambda item: len(item[1]))
        return list(layers)

    def residual_write_targets(
        self,
        model: nn.Module,
        *,
        include_embeddings: bool,
        include_attention: bool,
        include_mlp: bool,
    ) -> list[ResidualWriteTarget]:
        targets: list[ResidualWriteTarget] = []
        seen: set[int] = set()
        if include_embeddings:
            embedding = model.get_input_embeddings()
            if embedding is not None:
                targets.append(
                    ResidualWriteTarget(
                        name=self._module_name(model, embedding),
                        module=embedding,
                        kind="embedding",
                        residual_axis=1,
                        layer_index=None,
                    )
                )
                seen.add(id(embedding))

        for layer_index, layer in enumerate(self.decoder_layers(model)):
            if include_attention:
                attention = self._first_attr(
                    layer, ("self_attn", "attention", "attn")
                )
                projection = self._first_attr(
                    attention,
                    ("o_proj", "out_proj", "dense", "c_proj"),
                )
                self._append_linear_target(
                    model,
                    targets,
                    seen,
                    projection,
                    "attention",
                    layer_index,
                )
            if include_mlp:
                mlp = self._first_attr(
                    layer, ("mlp", "feed_forward", "ffn")
                )
                projection = self._first_attr(
                    mlp,
                    (
                        "down_proj",
                        "c_proj",
                        "dense_4h_to_h",
                        "wo",
                    ),
                )
                self._append_linear_target(
                    model,
                    targets,
                    seen,
                    projection,
                    "mlp",
                    layer_index,
                )
        return targets

    def hidden_size(self, model: nn.Module) -> int:
        config = getattr(model, "config", None)
        for candidate in (
            config,
            getattr(config, "text_config", None),
            getattr(config, "language_config", None),
        ):
            for name in ("hidden_size", "n_embd", "d_model"):
                value = getattr(candidate, name, None)
                if isinstance(value, int) and value > 0:
                    return value
        embedding = model.get_input_embeddings()
        if embedding is None:
            raise ValueError("Could not determine model hidden size")
        return int(embedding.weight.shape[1])

    @staticmethod
    def _resolve_path(root: Any, path: str) -> Any | None:
        value = root
        for part in path.split("."):
            value = getattr(value, part, None)
            if value is None:
                return None
        return value

    @staticmethod
    def _first_attr(root: Any, names: tuple[str, ...]) -> Any | None:
        if root is None:
            return None
        for name in names:
            value = getattr(root, name, None)
            if value is not None:
                return value
        return None

    @staticmethod
    def _module_name(model: nn.Module, target: nn.Module) -> str:
        for name, module in model.named_modules():
            if module is target:
                return name
        return target.__class__.__name__

    def _append_linear_target(
        self,
        model: nn.Module,
        targets: list[ResidualWriteTarget],
        seen: set[int],
        module: Any,
        kind: str,
        layer_index: int,
    ) -> None:
        if not isinstance(module, nn.Module) or id(module) in seen:
            return
        weight = getattr(module, "weight", None)
        if weight is None or getattr(weight, "ndim", 0) != 2:
            return
        targets.append(
            ResidualWriteTarget(
                name=self._module_name(model, module),
                module=module,
                kind=kind,
                residual_axis=0,
                layer_index=layer_index,
            )
        )
        seen.add(id(module))
