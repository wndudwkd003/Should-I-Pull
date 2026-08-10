from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class TrainerContext:
    config: Any
    model: Any
    processor: Any
    output_dir: Path
    backend: Any | None = None


@dataclass(slots=True)
class EvaluationResult:
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, Path] = field(default_factory=dict)


@dataclass(slots=True)
class TrainResult:
    metrics: dict[str, float] = field(default_factory=dict)
    checkpoint_path: Path | None = None
    artifacts: dict[str, Path] = field(default_factory=dict)
    raw_result: Any = None
