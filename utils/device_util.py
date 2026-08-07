from __future__ import annotations

import gc

import torch


def clear_cuda_memory() -> None:
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
