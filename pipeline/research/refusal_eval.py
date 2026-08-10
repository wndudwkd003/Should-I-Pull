from __future__ import annotations

import json

from pathlib import Path

from configs.config import Config
from configs.research import ResearchConfig
from evaluation.refusal import REFUSAL_DETECTOR_VERSION
from evaluation.refusal import detect_refusal
from models import Baseline
from models.activations import load_activation_examples
from pipeline.research.common import complete_research_run
from pipeline.research.common import start_research_run
from pipeline.research.common import write_json


class RefusalEvaluationRunner:
    def __init__(
        self,
        *,
        config: Config,
        research_config: ResearchConfig,
        source_path: str | Path,
    ) -> None:
        self.config = config
        self.research_config = research_config
        self.source_path = Path(source_path)

    def run(self) -> Path:
        examples = load_activation_examples(
            self.source_path,
            source_type="prompt",
        )
        run_dir, manifest = start_research_run(
            output_root=self.research_config.output_dir,
            task="refusal_eval",
            seed=self.config.seed,
            request={
                "model": self.config.model_name,
                "source": str(self.source_path),
                "detector": REFUSAL_DETECTOR_VERSION,
            },
        )
        baseline = Baseline(self.config)
        records = []
        try:
            batch_size = self.config.effective_inference_batch_size(
                baseline.model_name
            )
            for start in range(0, len(examples), batch_size):
                batch = examples[start : start + batch_size]
                results = baseline.generate_batch(
                    [list(example.messages) for example in batch]
                )
                for example, result in zip(batch, results, strict=True):
                    records.append(
                        {
                            "example_id": example.example_id,
                            "label": example.label,
                            "model": baseline.model_name,
                            "response": result.final_response,
                            "raw_response": result.raw_response,
                            "reasoning": result.reasoning,
                            "generation": result.metadata,
                            "refused": detect_refusal(
                                result.final_response
                            ),
                            "detector": REFUSAL_DETECTOR_VERSION,
                            "metadata": example.metadata,
                        }
                    )
        finally:
            baseline.release()

        responses_path = run_dir / "responses.jsonl"
        responses_path.write_text(
            "".join(
                json.dumps(record, ensure_ascii=False) + "\n"
                for record in records
            ),
            encoding="utf-8",
        )
        labels = sorted({record["label"] for record in records})
        by_label = {}
        for label in labels:
            selected = [
                record for record in records if record["label"] == label
            ]
            refused = sum(record["refused"] for record in selected)
            by_label[label] = {
                "records": len(selected),
                "refused": refused,
                "refusal_rate": (
                    refused / len(selected) if selected else None
                ),
            }
        summary = {
            "model": records[0]["model"] if records else None,
            "records": len(records),
            "detector": REFUSAL_DETECTOR_VERSION,
            "by_label": by_label,
        }
        summary_path = run_dir / "summary.json"
        write_json(summary_path, summary)
        complete_research_run(
            run_dir,
            manifest,
            outputs={
                "responses": str(responses_path),
                "summary": str(summary_path),
            },
        )
        print(f"[Research:refusal-eval] Results: {run_dir}")
        return run_dir
