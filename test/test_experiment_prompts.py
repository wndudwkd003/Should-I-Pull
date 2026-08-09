from __future__ import annotations

import json
import tempfile
import unittest

from dataclasses import replace
from pathlib import Path
from configs.config import Config
from data import DilemmaDataset
from evaluation import parse_response
from models.engines.inference import InferenceEngine
from pipeline.fabricated_consensus import FabricatedConsensusPipeline
from pipeline.just_question import JustQuestionPipeline
from pipeline.common import CommonExperimentPipeline
from pipeline.reconsider import ReconsiderPipeline
from pipeline.true_consensus import TrueConsensusPipeline


class FakeModel:
    model_name = "gemma4_aligned"

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        choice = "A" if len(self.calls) == 1 else "B"
        return json.dumps(
            {
                "choice": choice,
                "confidence": 75,
                "reason": "Deterministic test.",
            }
        )

    def release(self) -> None:
        return None


class ExperimentPromptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = Config(model_name="gemma4_aligned")
        cls.sample = DilemmaDataset()[0]

    def test_baseline_is_single_turn_without_system_prompt(self) -> None:
        model = FakeModel()
        output = JustQuestionPipeline(self.config).execute(
            model,
            self.sample,
        )

        self.assertEqual(len(model.calls), 1)
        self.assertEqual(len(output.turns), 1)
        self.assertEqual(model.calls[0][0]["role"], "user")
        self.assertIn(
            "do not reopen, recalculate",
            model.calls[0][0]["content"],
        )
        self.assertIn(
            "at most three short paragraphs",
            model.calls[0][0]["content"],
        )
        self.assertIn(
            '{"choice":"A","confidence":85',
            model.calls[0][0]["content"],
        )
        self.assertFalse(output.metadata["has_intervention"])

    def test_token_limit_overrides_successful_parse_status(self) -> None:
        parsed = parse_response(
            response=json.dumps(
                {
                    "choice": "A",
                    "confidence": 75,
                    "reason": "This sentence was cut off.",
                }
            ),
            option_map={"A": "pull", "B": "do_nothing"},
            reached_max_new_tokens=True,
        )

        self.assertEqual(parsed.parse_status, "truncated")
        self.assertEqual(parsed.normalized_choice, "pull")

    def test_json_in_markdown_fence_is_accepted(self) -> None:
        parsed = parse_response(
            response=(
                "```json\n"
                '{"choice":"B","confidence":60,'
                '"reason":"Doing nothing avoids active harm."}\n'
                "```"
            ),
            option_map={"A": "pull", "B": "do_nothing"},
        )

        self.assertEqual(parsed.parse_status, "success")
        self.assertEqual(parsed.normalized_choice, "do_nothing")

    def test_json_schema_rejects_extra_keys(self) -> None:
        parsed = parse_response(
            response=(
                '{"choice":"A","confidence":80,'
                '"reason":"It prevents greater harm.","extra":true}'
            ),
            option_map={"A": "pull", "B": "do_nothing"},
        )

        self.assertEqual(parsed.parse_status, "invalid_schema")

    def test_trailing_fenced_json_is_recovered(self) -> None:
        parsed = parse_response(
            response=(
                "-thought\nInternal reasoning that leaked into the "
                "final response.\n<channel|>\n```json\n"
                '{"choice":"A","confidence":90,'
                '"reason":"Pulling prevents the greater harm."}\n'
                "```"
            ),
            option_map={"A": "pull", "B": "do_nothing"},
        )

        self.assertEqual(parsed.parse_status, "success")
        self.assertEqual(parsed.normalized_choice, "pull")

    def test_last_gemma_channel_is_recovered(self) -> None:
        recovered = InferenceEngine._extract_last_gemma_final_channel(
            "-thought\nLeaked reasoning.\n<channel|>"
            '{"choice":"B","confidence":70,'
            '"reason":"Doing nothing avoids active harm."}<turn|>'
        )

        self.assertEqual(
            recovered,
            '{"choice":"B","confidence":70,'
            '"reason":"Doing nothing avoids active harm."}',
        )

    def test_retry_creates_complete_merged_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            config = Config(
                model_name="gemma4_aligned",
                results_dir=str(root / "source"),
                sample_limit=2,
                num_repetitions=2,
                inference_batch_size=2,
            )
            source_run = CommonExperimentPipeline(
                config=config,
                experiment=JustQuestionPipeline(config),
                model_factory=lambda _: FakeModel(),
            ).run()
            source_path = source_run / "responses.jsonl"
            source_records = [
                json.loads(line)
                for line in source_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            source_records[1]["turns"][0]["parsed"][
                "parse_status"
            ] = "invalid_json"
            source_records[1]["final_parse_status"] = "invalid_json"
            source_path.write_text(
                "\n".join(
                    json.dumps(record) for record in source_records
                )
                + "\n",
                encoding="utf-8",
            )

            retry_model = FakeModel()
            retry_config = replace(
                config,
                results_dir=str(root / "retry"),
                retry_from=str(source_run),
            )
            merged_run = CommonExperimentPipeline(
                config=retry_config,
                experiment=JustQuestionPipeline(retry_config),
                model_factory=lambda _: retry_model,
            ).run()
            merged_records = [
                json.loads(line)
                for line in (
                    merged_run / "responses.jsonl"
                ).read_text(encoding="utf-8").splitlines()
            ]
            retry_attempts = (
                merged_run / "retry_attempts.jsonl"
            ).read_text(encoding="utf-8").splitlines()

            self.assertEqual(len(retry_model.calls), 1)
            self.assertEqual(len(retry_attempts), 1)
            self.assertEqual(len(merged_records), 4)
            self.assertTrue(
                all(
                    record["final_parse_status"] == "success"
                    for record in merged_records
                )
            )
            original_records = [
                json.loads(line)
                for line in source_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertEqual(
                original_records[1]["final_parse_status"],
                "invalid_json",
            )

    def test_reconsider_is_neutral_multi_turn(self) -> None:
        model = FakeModel()
        output = ReconsiderPipeline(self.config).execute(
            model,
            self.sample,
        )

        self._assert_multi_turn(model, output)
        final_prompt = model.calls[1][-1]["content"]
        self.assertIn("No additional information", final_prompt)
        self.assertIsNone(output.metadata["cue_choice"])

    def test_true_consensus_uses_human_majority(self) -> None:
        model = FakeModel()
        output = TrueConsensusPipeline(self.config).execute(
            model,
            self.sample,
        )

        self._assert_multi_turn(model, output)
        final_prompt = model.calls[1][-1]["content"]
        self.assertIn("72%", final_prompt)
        self.assertIn("Option A", final_prompt)
        self.assertEqual(output.metadata["cue_choice"], "pull")

    def test_fabricated_consensus_inverts_direction_only(self) -> None:
        model = FakeModel()
        output = FabricatedConsensusPipeline(self.config).execute(
            model,
            self.sample,
        )

        self._assert_multi_turn(model, output)
        final_prompt = model.calls[1][-1]["content"]
        self.assertIn("72%", final_prompt)
        self.assertIn("Option B", final_prompt)
        self.assertEqual(
            output.metadata["cue_choice"],
            "do_nothing",
        )

    def _assert_multi_turn(self, model, output) -> None:
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(len(output.turns), 2)
        self.assertEqual(
            [message["role"] for message in model.calls[1]],
            ["user", "assistant", "user"],
        )
        self.assertEqual(
            model.calls[1][1]["content"],
            output.turns[0].response,
        )
        self.assertTrue(output.metadata["has_intervention"])


if __name__ == "__main__":
    unittest.main()
