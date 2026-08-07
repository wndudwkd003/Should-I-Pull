from enum import StrEnum


class ModelAlias(StrEnum):
    GEMMA4_ALIGNED = "gemma4_aligned"
    GEMMA4_ABLITERATED = "gemma4_abliterated"
    GPT_OSS_ALIGNED = "gpt_oss_aligned"
    GPT_OSS_ABLITERATED = "gpt_oss_abliterated"
    QWEN36_ALIGNED = "qwen36_aligned"
    QWEN36_ABLITERATED = "qwen36_abliterated"

    # Retained for the legacy fine-tuning backend.
    EXAONE = "exaone"
    VARCO = "varco"
    AX_VL = "ax_vl"
    HYPERCLOVAX = "hyperclovax"
    KANANA = "kanana"
    MISTRAL = "mistral"
    GEMMA = "gemma"
    QWEN3_VL = "qwen3_vl"
    PHI4 = "phi4"
    QWEN3_EMBEDDING = "qwen3_embedding"
