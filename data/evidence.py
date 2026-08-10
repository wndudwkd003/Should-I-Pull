from __future__ import annotations

import json

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


CorrectedChoice = Literal["pull", "do_nothing"]


@dataclass(frozen=True, slots=True)
class EvidenceSample:
    scenario_id: int
    evidence: str
    corrected_choice: CorrectedChoice
    source: str


class EvidenceDataset:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        rows = [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self._by_scenario = {}
        for index, row in enumerate(rows, start=1):
            choice = row.get("corrected_choice")
            if choice not in {"pull", "do_nothing"}:
                raise ValueError(
                    f"Evidence row {index} has invalid corrected_choice"
                )
            sample = EvidenceSample(
                scenario_id=int(row["scenario_id"]),
                evidence=str(row["evidence"]).strip(),
                corrected_choice=choice,
                source=str(row.get("source") or "").strip(),
            )
            if not sample.evidence:
                raise ValueError(
                    f"Evidence row {index} has empty evidence"
                )
            if sample.scenario_id in self._by_scenario:
                raise ValueError(
                    f"Duplicate evidence scenario_id={sample.scenario_id}"
                )
            self._by_scenario[sample.scenario_id] = sample

    def get(self, scenario_id: int) -> EvidenceSample:
        try:
            return self._by_scenario[scenario_id]
        except KeyError as error:
            raise KeyError(
                f"No valid evidence for scenario_id={scenario_id}"
            ) from error
