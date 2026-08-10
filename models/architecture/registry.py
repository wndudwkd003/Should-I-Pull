from __future__ import annotations

from models.architecture.base import ModelArchitecture
from models.architecture.gemma4 import Gemma4Architecture
from models.architecture.gpt_oss import GptOssArchitecture
from models.architecture.qwen36 import Qwen36Architecture


_ARCHITECTURES: dict[str, type[ModelArchitecture]] = {
    "gemma4": Gemma4Architecture,
    "gpt_oss": GptOssArchitecture,
    "qwen36": Qwen36Architecture,
}


def resolve_architecture(family: str) -> ModelArchitecture:
    architecture_class = _ARCHITECTURES.get(family, ModelArchitecture)
    return architecture_class()
