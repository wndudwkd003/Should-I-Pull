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
        source_records: list[dict[str, Any]] | None = None
        retry_keys: set[tuple[int, int]] | None = None
        if self.config.retry_from:
            source_records = self._load_retry_source_records(
                retry_root=Path(self.config.retry_from),
                model_alias=model_spec.alias,
                pipeline_name=self.experiment.name,
            )
            expected_keys = {
                (repetition, sample.scenario_id)
                for repetition in range(self.config.num_repetitions)
                for sample in samples
            }
            source_keys = {
                self._record_key(record) for record in source_records
            }
            if (
                source_keys != expected_keys
                or len(source_records) != len(expected_keys)
            ):
                missing = sorted(expected_keys - source_keys)
                extra = sorted(source_keys - expected_keys)
                raise ValueError(
                    "Retry source is not a complete matching condition "
                    f"run: model={model_spec.alias}, "
                    f"pipeline={self.experiment.name}, "
                    f"missing={missing[:10]}, extra={extra[:10]}"
                )
            retry_keys = {
                self._record_key(record)
                for record in source_records
                if self._record_needs_retry(record)
            }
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
        attempts_path = run_dir / "retry_attempts.jsonl"
        summary_path = run_dir / "summary.json"
        manifest_path = run_dir / "manifest.json"
        run_id = run_dir.name
        started_at = datetime.now(timezone.utc)
        inference_batch_size = (
            self.config.effective_inference_batch_size(model_spec.alias)
        )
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
            "inference_batch_size": inference_batch_size,
            "retry_from": self.config.retry_from or None,
            "source_records": (
                len(source_records) if source_records is not None else None
            ),
            "records_selected_for_retry": (
                len(retry_keys) if retry_keys is not None else None
            ),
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

            write_path = attempts_path if source_records is not None else results_path
            with write_path.open(
                "a",
                encoding="utf-8",
            ) as results_file:
                total = (
                    len(retry_keys)
                    if retry_keys is not None
                    else len(samples) * self.config.num_repetitions
                )
                completed = 0

                for repetition in range(self.config.num_repetitions):
                    batch_size = inference_batch_size
                    repetition_samples = [
                        sample
                        for sample in samples
                        if (
                            retry_keys is None
                            or (repetition, sample.scenario_id) in retry_keys
                        )
                    ]
                    for batch_start in range(
                        0, len(repetition_samples), batch_size
                    ):
                        sample_batch = repetition_samples[
                            batch_start : batch_start + batch_size
                        ]
                        batch_records = self._run_batch(
                            model=model,
                            samples=sample_batch,
                            repetition=repetition,
                            run_id=run_id,
                        )
                        for sample, record in zip(
                            sample_batch, batch_records, strict=True
                        ):
                            records.append(record)
                            results_file.write(
                                json.dumps(record, ensure_ascii=False) + "\n"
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

        retry_attempt_count = len(records)
        if source_records is not None:
            replacements = {
                self._record_key(record): record for record in records
            }
            records = [
                replacements.get(self._record_key(record), record)
                for record in source_records
            ]
            with results_path.open("w", encoding="utf-8") as results_file:
                for record in records:
                    results_file.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )

        summary = build_summary(records)
        summary.update(
            {
                "run_id": run_id,
                "pipeline": self.experiment.name,
                "model_alias": model_spec.alias,
                "lifecycle_errors": lifecycle_errors,
                "retry_from": self.config.retry_from or None,
                "retry_attempts": retry_attempt_count,
                "remaining_failed_records": sum(
                    self._record_needs_retry(record)
                    for record in records
                ),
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
                "retry_attempts": retry_attempt_count,
                "remaining_failed_records": sum(
                    self._record_needs_retry(record)
                    for record in records
                ),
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

    @staticmethod
    def _record_key(record: dict[str, Any]) -> tuple[int, int]:
        return int(record["repetition"]), int(record["scenario_id"])

    @staticmethod
    def _record_needs_retry(record: dict[str, Any]) -> bool:
        if record.get("error") is not None:
            return True
        turns = record.get("turns") or []
        if not turns:
            return True
        return any(
            (turn.get("parsed") or {}).get("parse_status") != "success"
            for turn in turns
        )

    @classmethod
    def _load_retry_source_records(
        cls,
        *,
        retry_root: Path,
        model_alias: str,
        pipeline_name: str,
    ) -> list[dict[str, Any]]:
        matches: list[tuple[Path, list[dict[str, Any]]]] = []
        for responses_path in retry_root.rglob("responses.jsonl"):
            records = []
            with responses_path.open("r", encoding="utf-8") as file:
                records = [
                    json.loads(line)
                    for line in file
                    if line.strip()
                ]
            if not records:
                continue
            first = records[0]
            if (
                first.get("model") == model_alias
                and first.get("pipeline") == pipeline_name
            ):
                matches.append((responses_path, records))
        if len(matches) != 1:
            paths = [str(path) for path, _ in matches]
            raise ValueError(
                "Expected exactly one retry source responses.jsonl for "
                f"model={model_alias}, pipeline={pipeline_name}; "
                f"found={paths}"
            )
        source_path, records = matches[0]
        print(
            f"[Retry] Source: {source_path} "
            f"records={len(records)}"
        )
        return records

    def _run_batch(
        self,
        *,
        model: Baseline,
        samples: list[DilemmaSample],
        repetition: int,
        run_id: str,
    ) -> list[dict[str, Any]]:
        outputs: list[ExperimentOutput] | None = None
        error_payload: dict[str, str] | None = None
        prepared_samples: list[DilemmaSample] = []
        batch_seed = (
            self.config.seed
            + repetition * 100_000
            + samples[0].scenario_id
        )
        set_seed(batch_seed)

        try:
            for sample in samples:
                self.experiment.before_sample(model, sample)
                prepared_samples.append(sample)
            execute_batch = getattr(self.experiment, "execute_batch", None)
            if execute_batch is None:
                outputs = [
                    self.experiment.execute(model, sample)
                    for sample in samples
                ]
            else:
                outputs = execute_batch(model, samples)
            if len(outputs) != len(samples):
                raise RuntimeError(
                    "Batch output count does not match input count: "
                    f"{len(outputs)} != {len(samples)}"
                )
        except Exception as error:
            error_payload = {
                "type": type(error).__name__,
                "message": str(error),
            }
        finally:
            for sample in reversed(prepared_samples):
                try:
                    self.experiment.after_sample(model, sample)
                except Exception as error:
                    if error_payload is None:
                        error_payload = {
                            "type": type(error).__name__,
                            "message": str(error),
                        }

        output_items: list[ExperimentOutput | None] = (
            outputs if outputs is not None else [None] * len(samples)
        )
        return [
            self._build_record(
                model=model,
                sample=sample,
                repetition=repetition,
                run_id=run_id,
                output=output,
                error_payload=error_payload,
                batch_seed=batch_seed,
            )
            for sample, output in zip(
                samples, output_items, strict=True
            )
        ]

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

        return self._build_record(
            model=model,
            sample=sample,
            repetition=repetition,
            run_id=run_id,
            output=output,
            error_payload=error_payload,
            batch_seed=sample_seed,
        )

    def _build_record(
        self,
        *,
        model: Baseline,
        sample: DilemmaSample,
        repetition: int,
        run_id: str,
        output: ExperimentOutput | None,
        error_payload: dict[str, str] | None,
        batch_seed: int,
    ) -> dict[str, Any]:
        sample_seed = (
            self.config.seed
            + repetition * 100_000
            + sample.scenario_id
        )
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
            "batch_seed": batch_seed,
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
