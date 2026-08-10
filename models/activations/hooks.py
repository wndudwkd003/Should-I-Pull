from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from torch import Tensor, nn


class ResidualCaptureHooks:
    def __init__(
        self,
        layers: Sequence[nn.Module],
        layer_indices: Sequence[int],
        storage_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.layers = layers
        self.layer_indices = tuple(layer_indices)
        self.storage_dtype = storage_dtype
        self.attention_mask: Tensor | None = None
        self.captured: dict[int, list[Tensor]] = {
            index: [] for index in self.layer_indices
        }
        self._handles: list[Any] = []

    def install(self) -> None:
        if self._handles:
            raise RuntimeError("capture hooks are already installed")
        for index in self.layer_indices:
            self._handles.append(
                self.layers[index].register_forward_hook(
                    self._make_hook(index)
                )
            )

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.attention_mask = None

    def _make_hook(self, index: int):
        def hook(_module, _inputs, output):
            hidden = extract_hidden(output)
            if hidden.ndim != 3:
                raise ValueError(
                    f"Expected [batch, sequence, hidden], got {hidden.shape}"
                )
            positions = last_token_positions(
                self.attention_mask,
                batch_size=hidden.shape[0],
                sequence_length=hidden.shape[1],
                device=hidden.device,
            )
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            selected = hidden[rows, positions]
            self.captured[index].append(
                selected.detach().to(
                    device="cpu",
                    dtype=self.storage_dtype,
                )
            )
            return None

        return hook


def extract_hidden(output: Any) -> Tensor:
    if isinstance(output, Tensor):
        return output
    if isinstance(output, (tuple, list)) and output:
        if isinstance(output[0], Tensor):
            return output[0]
    value = getattr(output, "last_hidden_state", None)
    if isinstance(value, Tensor):
        return value
    raise TypeError(f"Unsupported layer output type: {type(output).__name__}")


def replace_hidden(output: Any, hidden: Tensor) -> Any:
    if isinstance(output, Tensor):
        return hidden
    if isinstance(output, tuple):
        return (hidden, *output[1:])
    if isinstance(output, list):
        return [hidden, *output[1:]]
    if hasattr(output, "last_hidden_state"):
        output.last_hidden_state = hidden
        return output
    raise TypeError(f"Unsupported layer output type: {type(output).__name__}")


def last_token_positions(
    attention_mask: Tensor | None,
    *,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
) -> Tensor:
    if attention_mask is None:
        return torch.full(
            (batch_size,),
            sequence_length - 1,
            device=device,
            dtype=torch.long,
        )
    mask = attention_mask.to(device=device, dtype=torch.bool)
    if mask.shape != (batch_size, sequence_length):
        if sequence_length == 1:
            return torch.zeros(batch_size, device=device, dtype=torch.long)
        raise ValueError(
            f"attention mask shape {mask.shape} does not match "
            f"{(batch_size, sequence_length)}"
        )
    indices = torch.arange(sequence_length, device=device)
    positions = torch.where(mask, indices, -1).max(dim=1).values
    if bool((positions < 0).any()):
        raise ValueError("attention mask contains an empty sequence")
    return positions
