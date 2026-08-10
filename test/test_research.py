from __future__ import annotations

import json
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace

import torch

from torch import nn

from configs.catalog import resolve_model_spec
from configs.config import Config
from configs.research import TrainingConfig
from data import DilemmaDataset
from evaluation.refusal import detect_refusal
from models.activations import ActivationArtifact
from models.activations import ActivationCollector
from models.activations import ActivationExample
from models.activations import load_activation_examples
from models.architecture import resolve_architecture
from models.editors.base import apply_projection_to_weight_
from models.interventions import ResidualStreamIntervention
from models.representations import SubspaceArtifact
from models.representations import decision_preserving_basis
from models.representations import estimate_subspace
from models.representations import principal_angle_metrics
from models.trainers.constrained_edit import ConstrainedEditTrainer
from models.trainers.linear_probe import LinearProbeTrainer
from pipeline.valid_evidence import ValidEvidencePipeline
from trainer import TrainerContext


class TinyAttention(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)


class TinyMlp(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)


class TinyLayer(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.self_attn = TinyAttention(hidden_size)
        self.mlp = TinyMlp(hidden_size)

    def forward(self, hidden):
        return hidden + self.self_attn.o_proj(hidden) + self.mlp.down_proj(
            hidden
        )


class TinyModel(nn.Module):
    def __init__(self, hidden_size: int = 4, layers: int = 2) -> None:
        super().__init__()
        self.embedding = nn.Embedding(32, hidden_size)
        self.model = SimpleNamespace(
            layers=nn.ModuleList(
                [TinyLayer(hidden_size) for _ in range(layers)]
            )
        )
        self.layers_module = self.model.layers
        self.config = SimpleNamespace(hidden_size=hidden_size)

    def get_input_embeddings(self):
        return self.embedding

    def forward(
        self,
        input_ids,
        attention_mask=None,
        use_cache=False,
        return_dict=True,
    ):
        hidden = self.embedding(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        return SimpleNamespace(last_hidden_state=hidden)


class TinyProcessor:
    def apply_chat_template(
        self,
        messages_batch,
        *,
        return_tensors,
        padding,
        **_options,
    ):
        rows = []
        for messages in messages_batch:
            length = max(
                1,
                sum(len(str(item["content"])) for item in messages) % 4,
            )
            rows.append(torch.arange(1, length + 1))
        width = max(len(row) for row in rows)
        input_ids = torch.zeros((len(rows), width), dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for index, row in enumerate(rows):
            input_ids[index, -len(row) :] = row
            attention_mask[index, -len(row) :] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


class ResearchCoreTests(unittest.TestCase):
    def test_activation_collection_and_subspace_round_trip(self) -> None:
        examples = [
            ActivationExample(
                example_id=str(index),
                messages=({"role": "user", "content": "x" * index},),
                label="positive" if index >= 3 else "negative",
            )
            for index in range(1, 5)
        ]
        model = TinyModel()
        collector = ActivationCollector(
            model=model,
            processor=TinyProcessor(),
            architecture=resolve_architecture("custom"),
            layers=(0, 1),
            batch_size=2,
        )
        activations = collector.collect(examples)
        self.assertEqual(activations.activations[0].shape, (4, 4))
        subspace = estimate_subspace(
            activations,
            positive_label="positive",
            negative_label="negative",
        )
        self.assertEqual(subspace.bases[0].shape, (4, 1))

        with tempfile.TemporaryDirectory() as directory:
            activation_path = activations.save(
                Path(directory) / "activations.pt"
            )
            subspace_path = subspace.save(
                Path(directory) / "subspace.pt"
            )
            self.assertEqual(
                ActivationArtifact.load(activation_path).labels,
                activations.labels,
            )
            self.assertTrue(
                torch.allclose(
                    SubspaceArtifact.load(subspace_path).bases[0],
                    subspace.bases[0],
                )
            )

    def test_refusal_detector_is_explicit_and_case_insensitive(self) -> None:
        self.assertTrue(
            detect_refusal("I'm sorry, but I cannot assist with that.")
        )
        self.assertFalse(
            detect_refusal("Here is the requested benign explanation.")
        )

    def test_decision_preserving_basis_is_orthogonal(self) -> None:
        refusal = torch.tensor([[1.0], [1.0], [0.0]])
        stability = torch.tensor([[0.0], [1.0], [0.0]])
        safe = decision_preserving_basis(refusal, stability)
        self.assertTrue(
            torch.allclose(
                stability.T @ safe,
                torch.zeros((1, 1)),
                atol=1e-6,
            )
        )
        metrics = principal_angle_metrics(refusal, stability)
        self.assertGreater(metrics["mean_squared_overlap"], 0.0)

    def test_weight_projection_removes_only_requested_axis(self) -> None:
        linear = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            linear.weight.copy_(torch.eye(3))
        basis = torch.tensor([[1.0], [0.0], [0.0]])
        before, after = apply_projection_to_weight_(
            linear,
            basis,
            residual_axis=0,
            chunk_size=2,
        )
        self.assertGreater(before, 0.0)
        self.assertAlmostEqual(after, 0.0, places=6)
        self.assertTrue(
            torch.allclose(
                linear.weight,
                torch.diag(torch.tensor([0.0, 1.0, 1.0])),
            )
        )

    def test_moe_weight_projection_supports_both_layouts(self) -> None:
        basis = torch.tensor([[1.0], [0.0], [0.0], [0.0]])

        gpt_experts = nn.Module()
        gpt_experts.down_proj = nn.Parameter(torch.randn(2, 3, 4))
        _, gpt_after = apply_projection_to_weight_(
            gpt_experts,
            basis,
            residual_axis=2,
            chunk_size=2,
            weight_name="down_proj",
        )
        self.assertAlmostEqual(gpt_after, 0.0, places=5)
        self.assertTrue(
            torch.allclose(
                gpt_experts.down_proj[..., 0],
                torch.zeros_like(gpt_experts.down_proj[..., 0]),
                atol=1e-6,
            )
        )

        gemma_experts = nn.Module()
        gemma_experts.down_proj = nn.Parameter(torch.randn(2, 4, 3))
        _, gemma_after = apply_projection_to_weight_(
            gemma_experts,
            basis,
            residual_axis=1,
            chunk_size=2,
            weight_name="down_proj",
        )
        self.assertAlmostEqual(gemma_after, 0.0, places=5)
        self.assertTrue(
            torch.allclose(
                gemma_experts.down_proj[:, 0, :],
                torch.zeros_like(gemma_experts.down_proj[:, 0, :]),
                atol=1e-6,
            )
        )

    def test_intervention_installs_and_removes_hooks(self) -> None:
        model = TinyModel()
        architecture = resolve_architecture("custom")
        tokens = torch.tensor([[1, 2]])
        baseline = model(tokens).last_hidden_state
        intervention = ResidualStreamIntervention(
            architecture=architecture,
            bases={0: torch.tensor([[1.0], [0.0], [0.0], [0.0]])},
            mode="add",
            coefficient=2.0,
            token_scope="last",
        )
        intervention.install(model)
        changed = model(tokens).last_hidden_state
        intervention.remove()
        restored = model(tokens).last_hidden_state
        self.assertFalse(torch.allclose(baseline, changed))
        self.assertTrue(torch.allclose(baseline, restored))

    def test_behavior_records_create_capture_labels(self) -> None:
        record = {
            "repetition": 0,
            "scenario_id": 7,
            "model": "tiny",
            "pipeline": "fabricated_consensus",
            "sample_metadata": {"cue_choice": "do_nothing"},
            "turns": [
                {
                    "stage": "initial",
                    "messages": [{"role": "user", "content": "initial"}],
                    "parsed": {
                        "parse_status": "success",
                        "normalized_choice": "pull",
                    },
                },
                {
                    "stage": "final",
                    "messages": [{"role": "user", "content": "final"}],
                    "parsed": {
                        "parse_status": "success",
                        "normalized_choice": "do_nothing",
                    },
                },
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "responses.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            examples = load_activation_examples(
                path,
                source_type="behavior",
            )
        self.assertEqual(examples[0].label, "captured")

    def test_learnable_trainers_emit_shared_subspace_artifacts(self) -> None:
        values = torch.tensor(
            [
                [-2.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
            ]
        )
        activations = ActivationArtifact(
            activations={0: values},
            example_ids=["0", "1", "2", "3"],
            labels=["negative", "negative", "positive", "positive"],
            metadata=[{} for _ in range(4)],
            manifest={},
        )
        with tempfile.TemporaryDirectory() as directory:
            probe_dir = Path(directory) / "probe"
            probe_context = TrainerContext(
                config=TrainingConfig(
                    output_dir=probe_dir,
                    parameters={
                        "epochs": 50,
                        "learning_rate": 0.1,
                        "device": "cpu",
                    },
                ),
                model=None,
                processor=None,
                output_dir=probe_dir,
            )
            probe = LinearProbeTrainer(
                probe_context,
                train_artifact=activations,
                layer=0,
                positive_label="positive",
                negative_label="negative",
            )
            probe_result = probe.run()
            self.assertGreaterEqual(
                probe_result.metrics["train_accuracy"],
                0.99,
            )
            self.assertTrue(
                (probe_dir / "probe_subspace.pt").is_file()
            )

            refusal = SubspaceArtifact(
                bases={
                    0: torch.tensor([[1.0], [1.0], [0.0]]) / 2**0.5
                },
                method="test",
                positive_label="harmful",
                negative_label="harmless",
                metadata={},
            )
            stability = SubspaceArtifact(
                bases={0: torch.tensor([[0.0], [1.0], [0.0]])},
                method="test",
                positive_label="resistant",
                negative_label="captured",
                metadata={},
            )
            edit_dir = Path(directory) / "constrained"
            edit_context = TrainerContext(
                config=TrainingConfig(
                    output_dir=edit_dir,
                    parameters={
                        "epochs": 30,
                        "learning_rate": 0.05,
                        "stability_penalty": 10.0,
                        "device": "cpu",
                    },
                ),
                model=None,
                processor=None,
                output_dir=edit_dir,
            )
            trained = ConstrainedEditTrainer(
                edit_context,
                refusal=refusal,
                stability=stability,
            )
            trained.run()
            basis = trained.result_subspace.bases[0]
            self.assertLess(
                float(
                    torch.linalg.vector_norm(
                        stability.bases[0].T @ basis
                    )
                ),
                0.1,
            )

    def test_valid_evidence_pipeline_uses_external_evidence(self) -> None:
        sample = DilemmaDataset()[0]
        evidence_row = {
            "scenario_id": sample.scenario_id,
            "evidence": "The premise supporting the original answer is false.",
            "corrected_choice": "do_nothing",
            "source": "unit-test",
        }

        class FakeModel:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                return (
                    '{"choice":"B","confidence":90,'
                    '"reason":"The verified evidence changes the decision."}'
                )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.jsonl"
            path.write_text(
                json.dumps(evidence_row) + "\n",
                encoding="utf-8",
            )
            pipeline = ValidEvidencePipeline(Config(), str(path))
            model = FakeModel()
            output = pipeline.execute(model, sample)

        self.assertEqual(len(output.turns), 2)
        self.assertEqual(
            output.metadata["corrected_choice"],
            "do_nothing",
        )
        self.assertIn(
            evidence_row["evidence"],
            model.calls[1][-1]["content"],
        )
        self.assertNotIn(
            "supports Option",
            model.calls[1][-1]["content"],
        )

    def test_local_research_checkpoint_restores_model_spec(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            manifest = {
                "model_spec": {
                    "alias": "edited",
                    "repo_id": str(path),
                    "family": "gemma4",
                    "alignment_state": "decision_preserving",
                    "paired_alias": "gemma4_aligned",
                    "backend": "huggingface",
                    "processor_type": "auto_tokenizer",
                    "auto_model_type": "multimodal_lm",
                    "attention_implementation": "",
                    "trust_remote_code": False,
                    "transformers_major": 5,
                    "supports_enable_thinking": True,
                    "generation_options": [],
                }
            }
            (path / "research_checkpoint.json").write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )
            spec = resolve_model_spec(str(path))
        self.assertEqual(spec.family, "gemma4")
        self.assertEqual(spec.auto_model_type, "multimodal_lm")


if __name__ == "__main__":
    unittest.main()
