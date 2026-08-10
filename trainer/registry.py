from __future__ import annotations

from collections.abc import Callable

from trainer.base import AbstractTrainer
from trainer.type import TrainerContext


TrainerFactory = Callable[[TrainerContext], AbstractTrainer]


class TrainerRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, TrainerFactory] = {}

    def register(self, name: str, factory: TrainerFactory) -> None:
        if not name:
            raise ValueError("trainer name must not be empty")
        if name in self._factories:
            raise ValueError(f"trainer already registered: {name}")
        self._factories[name] = factory

    def create(
        self,
        name: str,
        context: TrainerContext,
    ) -> AbstractTrainer:
        try:
            factory = self._factories[name]
        except KeyError as error:
            available = ", ".join(sorted(self._factories))
            raise ValueError(
                f"unknown trainer {name!r}; available: {available}"
            ) from error
        return factory(context)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))
