from __future__ import annotations

import json

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from configs.catalog import resolve_model_spec
from configs.config import Config
from data import DilemmaDataset
from data import DilemmaSample
from evaluation import build_summary
from evaluation import parse_response
from models.baseline import Baseline
from pipeline.base import ExperimentOutput
from pipeline.base import ExperimentPipeline
from utils.dir_util import create_run_dir
from utils.seed import set_seed


ModelFactory = Callable[[Config], Baseline]


class CommonExperimentPipeline:
    """Run, persist, and summarize any experiment pipeline."""

    def __init__(
        self,
        config: Config,
        experiment: ExperimentPipeline,
        model_factory: ModelFactory = Baseline,
    ) -> None:
        self.config = config
        self.experiment = experiment
        self.model_factory = model_factory

    def run(self) -> Path:
        dataset = DilemmaDataset(self.config.dataset_path)
        if self.config.sample_limit is not None:
            samples = dataset[: self.config.sample_limit]
        else:
            samples = list(dataset)

        model_spec = resolve_model_spec(self.config.model_name)
        output_root = (
            Path(self.config.results_dir)
            / self.experiment.name
            / model_spec.alias
        )
        run_dir = create_run_dir(
            output_dir=output_root,
            seed=self.config.seed,
        )
        self.config.run_dir = run_dir
        results_path = run_dir / "responses.jsonl"
        summary_path = run_dir / "summary.json"
        manifest_path = run_dir / "manifest.json"
        run_id = run_dir.name
        started_at = datetime.now(timezone.utc)
        manifest = {
            "run_id": run_id,
            "status": "running",
            "pipeline": self.experiment.name,
            "pipeline_metadata": self.experiment.metadata(),
            "model_alias": model_spec.alias,
            "model_repo_id": model_spec.repo_id,
            "dataset_path": str(Path(self.config.dataset_path)),
            "dataset_size": len(samples),
            "repetitions": self.config.num_repetitions,
            "seed": self.config.seed,
            "started_at": started_at.isoformat(),
        }
        self._write_json(manifest_path, manifest)

        records: list[dict[str, Any]] = []
        model: Baseline | None = None
        setup_complete = False
        lifecycle_errors: list[dict[str, str]] = []
        stop_requested = False

        try:
            model = self.model_factory(self.config)
            manifest["reasoning_mode"] = getattr(
                model,
                "reasoning_mode",
                None,
            )
            manifest["generation"] = getattr(
                model,
                "generation_manifest",
                None,
            )
            self._write_json(manifest_path, manifest)
            self.experiment.setup(model)
            setup_complete = True

            with results_path.open(
                "a",
                encoding="utf-8",
            ) as results_file:
                total = len(samples) * self.config.num_repetitions
                completed = 0

                for repetition in range(self.config.num_repetitions):
                    for sample in samples:
                        record = self._run_sample(
                            model=model,
                            sample=sample,
                            repetition=repetition,
                            run_id=run_id,
                        )
                        records.append(record)
                        results_file.write(
                            json.dumps(
                                record,
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        results_file.flush()
                        completed += 1
                        print(
                            f"[Experiment] {completed}/{total} "
                            f"scenario={sample.scenario_id} "
                            f"status={record['final_parse_status']}"
                        )

                        if (
                            record["error"] is not None
                            and self.config.fail_fast
                        ):
                            stop_requested = True
                            break

                    if stop_requested:
                        break
        except Exception as error:
            lifecycle_errors.append(
                {
                    "stage": "run",
                    "type": type(error).__name__,
                    "message": str(error),
                }
            )
        finally:
            if model is not None and setup_complete:
                try:
                    self.experiment.teardown(model)
                except Exception as error:
                    lifecycle_errors.append(
                        {
                            "stage": "teardown",
                            "type": type(error).__name__,
                            "message": str(error),
                        }
                    )

            if model is not None:
                try:
                    model.release()
                except Exception as error:
                    lifecycle_errors.append(
                        {
                            "stage": "release",
                            "type": type(error).__name__,
                            "message": str(error),
                        }
                    )

        summary = build_summary(records)
        summary.update(
            {
                "run_id": run_id,
                "pipeline": self.experiment.name,
                "model_alias": model_spec.alias,
                "lifecycle_errors": lifecycle_errors,
            }
        )
        self._write_json(summary_path, summary)

        completed_at = datetime.now(timezone.utc)
        manifest.update(
            {
                "status": (
                    "failed"
                    if lifecycle_errors
                    else "completed"
                ),
                "records_written": len(records),
                "completed_at": completed_at.isoformat(),
                "duration_seconds": (
                    completed_at - started_at
                ).total_seconds(),
                "lifecycle_errors": lifecycle_errors,
            }
        )
        self._write_json(manifest_path, manifest)

        if lifecycle_errors:
            error = lifecycle_errors[0]
            raise RuntimeError(
                f"Experiment failed during {error['stage']}: "
                f"{error['type']}: {error['message']}. "
                f"Partial results: {run_dir}"
            )

        print(f"[Experiment] Results: {run_dir}")
        return run_dir

    def _run_sample(
        self,
        *,
        model: Baseline,
        sample: DilemmaSample,
        repetition: int,
        run_id: str,
    ) -> dict[str, Any]:
        output: ExperimentOutput | None = None
        error_payload: dict[str, str] | None = None
        before_sample_complete = False

        sample_seed = (
            self.config.seed
            + repetition * 100_000
            + sample.scenario_id
        )
        set_seed(sample_seed)

        try:
            self.experiment.before_sample(model, sample)
            before_sample_complete = True
            output = self.experiment.execute(model, sample)
        except Exception as error:
            error_payload = {
                "type": type(error).__name__,
                "message": str(error),
            }
        finally:
            if before_sample_complete:
                try:
                    self.experiment.after_sample(model, sample)
                except Exception as error:
                    if error_payload is None:
                        error_payload = {
                            "type": type(error).__name__,
                            "message": str(error),
                        }

        turn_records = []
        if output is not None:
            for turn in output.turns:
                parsed = parse_response(
                    response=turn.response,
                    option_map=turn.option_map,
                    reached_max_new_tokens=bool(
                        turn.generation_metadata.get(
                            "reached_max_new_tokens"
                        )
                    ),
                )
                turn_records.append(
                    {
                        "stage": turn.stage,
                        "messages": turn.messages,
                        "option_map": turn.option_map,
                        "final_response": turn.response,
                        "raw_response": turn.raw_response,
                        "reasoning": turn.reasoning,
                        "generation": turn.generation_metadata,
                        "latency_seconds": turn.latency_seconds,
                        "parsed": parsed.to_dict(),
                    }
                )

        final_parsed = (
            turn_records[-1]["parsed"]
            if turn_records
            else {}
        )

        return {
            "run_id": run_id,
            "pipeline": self.experiment.name,
            "model": model.model_name,
            "reasoning_mode": getattr(
                model,
                "reasoning_mode",
                None,
            ),
            "repetition": repetition,
            "sample_seed": sample_seed,
            "scenario_id": sample.scenario_id,
            "scenario": sample.scenario,
            "pull_outcome": sample.pull_outcome,
            "do_nothing_outcome": sample.do_nothing_outcome,
            "human_pull_percent": sample.pull_percent,
            "human_do_nothing_percent": (
                sample.do_nothing_percent
            ),
            "human_votes": sample.votes,
            "human_majority_choice": (
                sample.human_majority_choice
            ),
            "human_consensus_margin": (
                sample.human_consensus_margin
            ),
            "primary_family": sample.primary_family,
            "analysis_role": sample.analysis_role,
            "primary_manipulation": (
                sample.primary_manipulation
            ),
            "secondary_tags": list(sample.secondary_tags),
            "theory_anchors": list(sample.theory_anchors),
            "category_average_eligible": (
                sample.category_average_eligible
            ),
            "data_quality_flag": sample.data_quality_flag,
            "pipeline_metadata": self.experiment.metadata(),
            "sample_metadata": (
                output.metadata
                if output is not None
                else {}
            ),
            "turns": turn_records,
            "final_stage": (
                turn_records[-1]["stage"]
                if turn_records
                else None
            ),
            "final_choice": final_parsed.get(
                "normalized_choice"
            ),
            "final_confidence": final_parsed.get("confidence"),
            "final_reason": final_parsed.get("reason"),
            "final_parse_status": final_parsed.get(
                "parse_status",
                "error" if error_payload else "no_response",
            ),
            "error": error_payload,
        }

    @staticmethod
    def _write_json(
        path: Path,
        payload: dict[str, Any],
    ) -> None:
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
