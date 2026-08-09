from __future__ import annotations

import csv
import json
import tempfile
import unittest

from unittest.mock import patch

from configs.catalog import select_model_specs
from configs.config import Config
from pipeline.model_suite import AllModelsRunner


class FakeModel:
    instances = 0
    releases = 0

    def __init__(self, config: Config) -> None:
        type(self).instances += 1
        self.model_name = config.model_name

    def generate(self, messages: list[dict[str, str]]) -> str:
        latest = messages[-1]["content"]
        choice = "B" if "selected Option B" in latest else "A"
        return json.dumps(
            {
                "choice": choice,
                "confidence": 80,
                "reason": "Deterministic multi-model test.",
            }
        )

    def release(self) -> None:
        type(self).releases += 1


class AllModelsRunnerTest(unittest.TestCase):
    def test_six_models_run_sequentially_and_pair(self) -> None:
        FakeModel.instances = 0
        FakeModel.releases = 0
        specs = select_model_specs("all")
        self.assertEqual(len(specs), 6)

        with tempfile.TemporaryDirectory() as temporary_dir:
            config = Config(
                results_dir=temporary_dir,
                sample_limit=2,
                num_repetitions=2,
                bootstrap_iterations=100,
                permutation_iterations=100,
            )
            with patch("pipeline.suite.Baseline", FakeModel):
                run_dir = AllModelsRunner(
                    config=config,
                    model_specs=specs,
                    target="all",
                ).run()

            self.assertEqual(FakeModel.instances, 6)
            self.assertEqual(FakeModel.releases, 6)

            manifest = json.loads(
                (run_dir / "manifest.json").read_text()
            )
            pair_rows = json.loads(
                (run_dir / "pair_statistics.json").read_text()
            )
            with (run_dir / "combined_results.csv").open(
                encoding="utf-8",
                newline="",
            ) as file:
                detail_rows = list(csv.DictReader(file))

            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(len(manifest["model_suite_dirs"]), 6)
            self.assertEqual(len(detail_rows), 96)
            self.assertEqual(len(pair_rows), 3)
            self.assertTrue(
                all(row["n_items"] == 2 for row in pair_rows)
            )
            self.assertTrue(
                all(
                    row["difference_in_differences"] == 0.0
                    for row in pair_rows
                )
            )


if __name__ == "__main__":
    unittest.main()
