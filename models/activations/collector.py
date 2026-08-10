from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from models.activations.data import ActivationExample
from models.activations.hooks import ResidualCaptureHooks
from models.activations.storage import ActivationArtifact
from models.architecture import ModelArchitecture


class ActivationCollector:
    def __init__(
        self,
        *,
        model: Any,
        processor: Any,
        architecture: ModelArchitecture,
        layers: Sequence[int] = (),
        batch_size: int = 4,
        storage_dtype: torch.dtype = torch.float32,
        template_options: dict[str, Any] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model = model
        self.processor = processor
        self.architecture = architecture
        self.batch_size = batch_size
        self.storage_dtype = storage_dtype
        self.template_options = dict(template_options or {})
        decoder_layers = architecture.decoder_layers(model)
        self.layer_indices = (
            tuple(layers)
            if layers
            else tuple(range(len(decoder_layers)))
        )
        invalid = [
            index
            for index in self.layer_indices
            if index < 0 or index >= len(decoder_layers)
        ]
        if invalid:
            raise ValueError(
                f"Invalid layer indices {invalid}; layer count={len(decoder_layers)}"
            )
        self.decoder_layers = decoder_layers

    def collect(
        self,
        examples: Sequence[ActivationExample],
    ) -> ActivationArtifact:
        if not examples:
            raise ValueError("No activation examples were provided")
        hooks = ResidualCaptureHooks(
            self.decoder_layers,
            self.layer_indices,
            self.storage_dtype,
        )
        hooks.install()
        try:
            for start in range(0, len(examples), self.batch_size):
                batch = examples[start : start + self.batch_size]
                messages_batch = [list(example.messages) for example in batch]
                inputs = self.processor.apply_chat_template(
                    messages_batch,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    padding=True,
                    **self.template_options,
                )
                inputs = self._move_inputs(inputs)
                hooks.attention_mask = inputs.get("attention_mask")
                forward_inputs = dict(inputs)
                forward_inputs.pop("token_type_ids", None)
                with torch.inference_mode():
                    self.model(
                        **forward_inputs,
                        use_cache=False,
                        return_dict=True,
                    )
        finally:
            hooks.remove()

        activations = {
            layer: torch.cat(chunks, dim=0)
            for layer, chunks in hooks.captured.items()
        }
        return ActivationArtifact(
            activations=activations,
            example_ids=[example.example_id for example in examples],
            labels=[example.label for example in examples],
            metadata=[dict(example.metadata) for example in examples],
            manifest={
                "family": self.architecture.family,
                "layers": list(self.layer_indices),
                "token_position": "last",
                "batch_size": self.batch_size,
                "storage_dtype": str(self.storage_dtype),
                "examples": len(examples),
            },
        )

    def _move_inputs(self, inputs: Any) -> Any:
        device = getattr(self.model, "device", None)
        if device is None or str(device) == "meta":
            device = next(
                (
                    parameter.device
                    for parameter in self.model.parameters()
                    if str(parameter.device) != "meta"
                ),
                torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            )
        if hasattr(inputs, "to"):
            return inputs.to(device)
        return {
            name: value.to(device)
            if isinstance(value, torch.Tensor)
            else value
            for name, value in inputs.items()
        }
