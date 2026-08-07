from __future__ import annotations

from typing import Any

from configs.config import Config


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

    def generate(
        self,
        messages: list[dict[str, Any]],
    ) -> str:
        return self.inference_engine.generate(
            messages=messages,
            max_new_tokens=(
                self.config.experiment_max_new_tokens
            ),
        )

    def release(self) -> None:
        self.inference_engine.release()
