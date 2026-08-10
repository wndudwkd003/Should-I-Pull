from __future__ import annotations

from abc import ABC, abstractmethod

from torch import nn


class ModelIntervention(ABC):
    @abstractmethod
    def install(self, model: nn.Module) -> None:
        ...

    @abstractmethod
    def remove(self) -> None:
        ...

    def __enter__(self):
        return self

    def __exit__(self, _error_type, _error, _traceback) -> None:
        self.remove()
