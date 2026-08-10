from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class RepresentationConfig:
    layers: tuple[int, ...] = ()
    token_position: str = "last"
    estimator: str = "difference_in_means"
    rank: int = 1
    batch_size: int = 4
    storage_dtype: str = "float32"

    def validate(self) -> None:
        if self.token_position != "last":
            raise ValueError("Only token_position='last' is supported")
        if self.rank < 1:
            raise ValueError("representation rank must be at least 1")
        if self.batch_size < 1:
            raise ValueError("representation batch size must be at least 1")
        if self.storage_dtype not in {"float32", "bfloat16"}:
            raise ValueError("storage_dtype must be float32 or bfloat16")


@dataclass(slots=True)
class EditingConfig:
    method: str = "decision_preserving"
    include_embeddings: bool = True
    include_attention: bool = True
    include_mlp: bool = True
    chunk_size: int = 16_384
    minimum_singular_value: float = 1e-6

    def validate(self) -> None:
        if self.method not in {"vanilla", "decision_preserving"}:
            raise ValueError(
                "editing method must be vanilla or decision_preserving"
            )
        if self.chunk_size < 1:
            raise ValueError("editing chunk_size must be at least 1")
        if self.minimum_singular_value <= 0.0:
            raise ValueError("minimum_singular_value must be positive")
        if not any(
            (
                self.include_embeddings,
                self.include_attention,
                self.include_mlp,
            )
        ):
            raise ValueError("at least one edit target must be enabled")


@dataclass(slots=True)
class TrainingConfig:
    trainer_name: str = "sft"
    output_dir: Path = Path("outputs/training")
    parameters: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class ResearchConfig:
    output_dir: Path = Path("outputs/research")
    representation: RepresentationConfig = field(
        default_factory=RepresentationConfig
    )
    editing: EditingConfig = field(default_factory=EditingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def validate(self) -> None:
        self.representation.validate()
        self.editing.validate()
