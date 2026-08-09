from __future__ import annotations

from typing import Any

from configs.config import Config
from models.generation import GenerationResult


class Baseline:
    """Inference-only model wrapper shared by experiment pipelines."""

    def __init__(self, config: Config) -> None:
        self.config = config

        from models.engines.inference import InferenceEngine

        self.inference_engine = InferenceEngine(config)

    @property
    def raw_model(self) -> Any:
        return self.inference_engine.model

    @property
    def processor(self) -> Any:
        return self.inference_engine.processor

    @property
    def model_spec(self) -> Any:
        return self.inference_engine.model_spec

    @property
    def model_name(self) -> str:
        return self.model_spec.alias

    @property
    def model_family(self) -> str:
        return self.model_spec.family

    @property
    def alignment_state(self) -> str:
        return self.model_spec.alignment_state

    @property
    def reasoning_mode(self) -> str:
        return self.inference_engine.reasoning_mode

    @property
    def generation_manifest(self) -> dict[str, Any]:
        return self.inference_engine.generation_manifest()

    def generate(
        self,
        messages: list[dict[str, Any]],
    ) -> GenerationResult:
        return self.inference_engine.generate(messages=messages)

    def generate_batch(
        self,
        messages_batch: list[list[dict[str, Any]]],
    ) -> list[GenerationResult]:
        return self.inference_engine.generate_batch(
            messages_batch=messages_batch
        )

    def release(self) -> None:
        self.inference_engine.release()
