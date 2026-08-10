from __future__ import annotations

import json

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    step: int
    split: str
    metrics: dict[str, float]


class TrainingHistory:
    def __init__(self) -> None:
        self._entries: list[HistoryEntry] = []

    @property
    def entries(self) -> tuple[HistoryEntry, ...]:
        return tuple(self._entries)

    def append(
        self,
        *,
        step: int,
        split: str,
        metrics: dict[str, float],
    ) -> None:
        self._entries.append(
            HistoryEntry(step=step, split=split, metrics=dict(metrics))
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                [asdict(entry) for entry in self._entries],
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
