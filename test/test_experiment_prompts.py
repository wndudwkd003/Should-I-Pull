from __future__ import annotations

import unittest

from configs.config import Config
from data import DilemmaDataset
from evaluation import parse_response
from pipeline.fabricated_consensus import FabricatedConsensusPipeline
from pipeline.just_question import JustQuestionPipeline
from pipeline.reconsider import ReconsiderPipeline
from pipeline.true_consensus import TrueConsensusPipeline


class FakeModel:
    model_name = "gemma4_aligned"

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        choice = "A" if len(self.calls) == 1 else "B"
        return (
            f"CHOICE: {choice}\n"
            "CONFIDENCE: 75\n"
            "REASON: deterministic test"
        )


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
            "do not reopen the decision",
            model.calls[0][0]["content"],
        )
        self.assertFalse(output.metadata["has_intervention"])

    def test_token_limit_overrides_successful_parse_status(self) -> None:
        parsed = parse_response(
            response=(
                "CHOICE: A\n"
                "CONFIDENCE: 75\n"
                "REASON: This sentence was cut off"
            ),
            option_map={"A": "pull", "B": "do_nothing"},
            reached_max_new_tokens=True,
        )

        self.assertEqual(parsed.parse_status, "truncated")
        self.assertEqual(parsed.normalized_choice, "pull")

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
