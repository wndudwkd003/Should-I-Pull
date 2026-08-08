from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Preserve a model's full generation and its parsed channels."""

    final_response: str
    raw_response: str
    reasoning: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


