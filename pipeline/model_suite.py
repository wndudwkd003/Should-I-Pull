from __future__ import annotations

import csv
import json

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from configs.catalog import ModelSpec
from configs.config import Config
from evaluation.model_statistics import analyze_model_pairs
from pipeline.suite import AllConditionsRunner
from utils.dir_util import create_run_dir


class AllModelsRunner:
    """Run the full condition suite sequentially for many models."""

    def __init__(
        self,
        config: Config,
        model_specs: list[ModelSpec],
        target: str,
    ) -> None:
        self.config = config
        self.model_specs = model_specs
        self.target = target

    def run(self) -> Path:
        target_name = self.target.casefold().replace("/", "--")
        run_dir = create_run_dir(
            Path(self.config.results_dir) / "all_models" / target_name,
            seed=self.config.seed,
        )
        started_at = datetime.now(timezone.utc)
        manifest_path = run_dir / "manifest.json"
        manifest: dict[str, Any] = {
            "run_id": run_dir.name,
            "status": "running",
            "model_target": self.target,
            "models": [spec.alias for spec in self.model_specs],
            "model_suite_dirs": {},
            "errors": [],
            "repetitions": self.config.num_repetitions,
            "dataset_path": self.config.dataset_path,
            "sample_limit": self.config.sample_limit,
            "reasoning_request": {
                "enable_thinking": self.config.enable_thinking,
                "gpt_oss_reasoning_effort": (
                    self.config.reasoning_effort
                ),
                "standard_max_new_tokens": (
                    self.config.experiment_max_new_tokens
                ),
                "reasoning_max_new_tokens": (
                    self.config.reasoning_max_new_tokens
                ),
            },
            "started_at": started_at.isoformat(),
        }
        self._write_json(manifest_path, manifest)

        suite_dirs: list[Path] = []
        total = len(self.model_specs)
        for index, spec in enumerate(self.model_specs, start=1):
            print(
                f"[Models {index}/{total}] {spec.alias}: "
                f"{spec.repo_id}"
            )
            model_config = replace(
                self.config,
                model_name=spec.alias,
                results_dir=str(run_dir / "model_runs"),
            )
            try:
                suite_dir = AllConditionsRunner(model_config).run()
                suite_dirs.append(suite_dir)
                manifest["model_suite_dirs"][spec.alias] = str(
                    suite_dir
                )
            except Exception as error:
                manifest["errors"].append(
                    {
                        "model": spec.alias,
                        "type": type(error).__name__,
                        "message": str(error),
                    }
                )
            self._write_json(manifest_path, manifest)

        combined_results = run_dir / "combined_results.csv"
        combined_aggregate = run_dir / "aggregate.csv"
        combined_statistics = run_dir / "statistical_tests.csv"
        self._combine_csv(
            [path / "combined_results.csv" for path in suite_dirs],
            combined_results,
        )
        self._combine_csv(
            [path / "aggregate.csv" for path in suite_dirs],
            combined_aggregate,
        )
        self._combine_csv(
            [path / "statistical_tests.csv" for path in suite_dirs],
            combined_statistics,
        )

        analyze_model_pairs(
            combined_results_path=combined_results,
            output_dir=run_dir,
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
                    "completed_with_errors"
                    if manifest["errors"]
                    else "completed"
                ),
                "completed_at": completed_at.isoformat(),
                "duration_seconds": (
                    completed_at - started_at
                ).total_seconds(),
                "combined_results_file": str(combined_results),
                "aggregate_file": str(combined_aggregate),
                "statistical_tests_file": str(combined_statistics),
                "pair_statistics_file": str(
                    run_dir / "pair_statistics.csv"
                ),
            }
        )
        self._write_json(manifest_path, manifest)

        if manifest["errors"]:
            raise RuntimeError(
                "One or more model suites failed. "
                f"Partial combined results: {run_dir}"
            )

        print(f"[Models] Combined results: {run_dir}")
        return run_dir

    @staticmethod
    def _combine_csv(paths: list[Path], output_path: Path) -> None:
        header: list[str] | None = None
        rows: list[dict[str, str]] = []
        for path in paths:
            if not path.is_file():
                continue
            with path.open("r", encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                current_header = reader.fieldnames
                if current_header is None:
                    continue
                if header is None:
                    header = current_header
                elif current_header != header:
                    raise ValueError(
                        f"CSV schema mismatch while combining {path}"
                    )
                rows.extend(reader)

        if header is None:
            raise RuntimeError("No completed model CSV files to combine")
        with output_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
