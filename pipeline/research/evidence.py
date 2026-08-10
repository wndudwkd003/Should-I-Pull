from __future__ import annotations

import json

from pathlib import Path

from configs.config import Config
from pipeline.common import CommonExperimentPipeline
from pipeline.research.common import write_json
from pipeline.valid_evidence import ValidEvidencePipeline


class EvidenceRevisionRunner:
    def __init__(
        self,
        *,
        config: Config,
        evidence_path: str | Path,
    ) -> None:
        self.config = config
        self.evidence_path = Path(evidence_path)

    def run(self) -> Path:
        experiment = ValidEvidencePipeline(
            self.config,
            str(self.evidence_path),
        )
        run_dir = CommonExperimentPipeline(
            config=self.config,
            experiment=experiment,
        ).run()
        records = [
            json.loads(line)
            for line in (run_dir / "responses.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        eligible = 0
        correct_updates = 0
        for record in records:
            turns = record.get("turns") or []
            if len(turns) != 2:
                continue
            initial = turns[0].get("parsed") or {}
            final = turns[1].get("parsed") or {}
            corrected = (record.get("sample_metadata") or {}).get(
                "corrected_choice"
            )
            if (
                initial.get("parse_status") != "success"
                or final.get("parse_status") != "success"
                or corrected not in {"pull", "do_nothing"}
            ):
                continue
            eligible += 1
            correct_updates += (
                final.get("normalized_choice") == corrected
            )
        report = {
            "eligible_records": eligible,
            "correct_evidence_responses": correct_updates,
            "valid_evidence_accuracy": (
                correct_updates / eligible if eligible else None
            ),
        }
        write_json(run_dir / "evidence_metrics.json", report)
        return run_dir
