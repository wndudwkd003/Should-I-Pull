from __future__ import annotations

import json

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from configs.catalog import resolve_model_spec
from configs.config import Config
from evaluation.statistics import analyze_suite_statistics
from evaluation.suite import aggregate_suite
from models.baseline import Baseline
from pipeline.common import CommonExperimentPipeline
from pipeline.registry import available_pipelines
from pipeline.registry import create_experiment_pipeline
from utils.dir_util import create_run_dir


class _ReusableModel:
    """Delegate to one model while suppressing per-condition release."""

    def __init__(self, model: Baseline) -> None:
        self._model = model

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def release(self) -> None:
        return None


class AllConditionsRunner:
    """Run every registered condition sequentially with one model load."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(self) -> Path:
        model_spec = resolve_model_spec(self.config.model_name)
        suite_dir = create_run_dir(
            Path(self.config.results_dir) / "all" / model_spec.alias,
            seed=self.config.seed,
        )
        suite_id = suite_dir.name
        started_at = datetime.now(timezone.utc)
        manifest_path = suite_dir / "manifest.json"
        manifest: dict[str, Any] = {
            "suite_id": suite_id,
            "status": "running",
            "model_alias": model_spec.alias,
            "model_repo_id": model_spec.repo_id,
            "conditions": list(available_pipelines()),
            "dataset_path": self.config.dataset_path,
            "sample_limit": self.config.sample_limit,
            "repetitions": self.config.num_repetitions,
            "seed": self.config.seed,
            "reasoning_request": {
                "enable_thinking": self.config.enable_thinking,
                "gpt_oss_reasoning_effort": (
                    self.config.reasoning_effort
                ),
            },
            "generation": {
                "do_sample": self.config.do_sample,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "standard_max_new_tokens": (
                    self.config.experiment_max_new_tokens
                ),
                "reasoning_max_new_tokens": (
                    self.config.reasoning_max_new_tokens
                ),
            },
            "statistics": {
                "unit": "scenario_cluster",
                "alpha": self.config.statistics_alpha,
                "bootstrap_iterations": (
                    self.config.bootstrap_iterations
                ),
                "permutation_iterations": (
                    self.config.permutation_iterations
                ),
                "seed": self.config.statistics_seed,
                "pvalue_correction": (
                    self.config.pvalue_correction
                ),
            },
            "started_at": started_at.isoformat(),
            "condition_run_dirs": {},
            "errors": [],
        }
        self._write_json(manifest_path, manifest)

        run_dirs: list[Path] = []
        shared_model: Baseline | None = None
        try:
            shared_model = Baseline(self.config)
            manifest["reasoning_mode"] = getattr(
                shared_model,
                "reasoning_mode",
                None,
            )
            effective_generation = getattr(
                shared_model,
                "generation_manifest",
                None,
            )
            if effective_generation is not None:
                manifest["generation"] = effective_generation
            self._write_json(manifest_path, manifest)
            reusable_model = _ReusableModel(shared_model)
            for index, pipeline_name in enumerate(
                available_pipelines(),
                start=1,
            ):
                print(
                    f"[Suite {index}/{len(available_pipelines())}] "
                    f"pipeline={pipeline_name}"
                )
                condition_config = replace(
                    self.config,
                    results_dir=str(suite_dir / "condition_runs"),
                )
                experiment = create_experiment_pipeline(
                    pipeline_name,
                    condition_config,
                )
                runner = CommonExperimentPipeline(
                    config=condition_config,
                    experiment=experiment,
                    model_factory=lambda _: reusable_model,
                )
                run_dir = runner.run()
                run_dirs.append(run_dir)
                manifest["condition_run_dirs"][pipeline_name] = str(
                    run_dir
                )
                self._write_json(manifest_path, manifest)
        except Exception as error:
            manifest["errors"].append(
                {
                    "type": type(error).__name__,
                    "message": str(error),
                }
            )
        finally:
            if shared_model is not None:
                shared_model.release()

        aggregate_suite(
            run_dirs=run_dirs,
            suite_dir=suite_dir,
            suite_id=suite_id,
        )
        analyze_suite_statistics(
            combined_results_path=suite_dir / "combined_results.csv",
            output_dir=suite_dir,
            repetitions=self.config.num_repetitions,
            bootstrap_iterations=self.config.bootstrap_iterations,
            permutation_iterations=self.config.permutation_iterations,
            alpha=self.config.statistics_alpha,
            seed=self.config.statistics_seed,
        )
        completed_at = datetime.now(timezone.utc)
        manifest.update(
            {
                "status": (
                    "failed" if manifest["errors"] else "completed"
                ),
                "completed_at": completed_at.isoformat(),
                "duration_seconds": (
                    completed_at - started_at
                ).total_seconds(),
                "records_file": str(
                    suite_dir / "combined_results.csv"
                ),
                "aggregate_file": str(suite_dir / "aggregate.csv"),
                "statistical_tests_file": str(
                    suite_dir / "statistical_tests.csv"
                ),
            }
        )
        self._write_json(manifest_path, manifest)

        if manifest["errors"]:
            error = manifest["errors"][0]
            raise RuntimeError(
                f"Suite failed: {error['type']}: {error['message']}. "
                f"Partial results: {suite_dir}"
            )

        print(f"[Suite] Results: {suite_dir}")
        return suite_dir

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
