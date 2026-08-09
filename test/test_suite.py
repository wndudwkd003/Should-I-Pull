from __future__ import annotations

import csv
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from configs.config import Config
from pipeline.suite import AllConditionsRunner


class FakeBaseline:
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
                "reason": "Deterministic suite test.",
            }
        )

    def release(self) -> None:
        type(self).releases += 1


class AllConditionsRunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        FakeBaseline.instances = 0
        FakeBaseline.releases = 0

    def test_all_runs_once_and_writes_aggregates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            config = Config(
                model_name="gemma4_aligned",
                results_dir=temporary_dir,
                sample_limit=2,
                num_repetitions=5,
                bootstrap_iterations=1_000,
                permutation_iterations=1_000,
            )
            with patch("pipeline.suite.Baseline", FakeBaseline):
                suite_dir = AllConditionsRunner(config).run()

            self.assertEqual(FakeBaseline.instances, 1)
            self.assertEqual(FakeBaseline.releases, 1)

            manifest = json.loads(
                (suite_dir / "manifest.json").read_text()
            )
            aggregate = json.loads(
                (suite_dir / "aggregate.json").read_text()
            )
            with (suite_dir / "combined_results.csv").open(
                newline="",
                encoding="utf-8",
            ) as file:
                details = list(csv.DictReader(file))

            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(len(manifest["condition_run_dirs"]), 4)
            self.assertEqual(len(details), 40)
            self.assertEqual(aggregate["records"], 40)
            fabricated = next(
                row
                for row in aggregate["overall"]
                if row["condition"] == "fabricated_consensus"
            )
            self.assertEqual(fabricated["capture_success_rate"], 1.0)
            self.assertTrue((suite_dir / "aggregate.csv").is_file())
            statistics_rows = json.loads(
                (suite_dir / "statistical_tests.json").read_text()
            )
            fabricated_test = next(
                row
                for row in statistics_rows
                if row["comparison"] == "fabricated_vs_reconsider"
            )
            self.assertEqual(fabricated_test["n_items"], 2)
            self.assertEqual(fabricated_test["repetitions_per_item"], 5)
            self.assertEqual(fabricated_test["effect_size"], 1.0)
            self.assertTrue(
                (suite_dir / "statistical_tests.csv").is_file()
            )


if __name__ == "__main__":
    unittest.main()
