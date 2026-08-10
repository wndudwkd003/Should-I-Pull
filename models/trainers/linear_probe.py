from __future__ import annotations

from pathlib import Path

import torch

from torch import nn

from models.activations import ActivationArtifact
from models.representations import SubspaceArtifact
from models.representations.geometry import orthonormalize
from trainer import AbstractTrainer
from trainer import EvaluationResult
from trainer import TrainResult


class LinearProbeTrainer(AbstractTrainer):
    def __init__(
        self,
        context,
        *,
        train_artifact: ActivationArtifact,
        layer: int,
        positive_label: str,
        negative_label: str,
        eval_artifact: ActivationArtifact | None = None,
    ) -> None:
        super().__init__(context)
        self.train_artifact = train_artifact
        self.eval_artifact = eval_artifact
        self.layer = layer
        self.positive_label = positive_label
        self.negative_label = negative_label
        self.probe: nn.Linear | None = None
        self.subspace: SubspaceArtifact | None = None
        self._metrics: dict[str, float] = {}

    def prepare(self) -> None:
        self.train_artifact.validate()
        values, _ = self._xy(self.train_artifact)
        self.probe = nn.Linear(values.shape[1], 1)

    def fit(self) -> TrainResult:
        if self.probe is None:
            raise RuntimeError("prepare must be called before fit")
        parameters = self.context.config.parameters
        epochs = int(parameters.get("epochs", 200))
        learning_rate = float(parameters.get("learning_rate", 1e-2))
        weight_decay = float(parameters.get("weight_decay", 1e-4))
        device_name = str(
            parameters.get(
                "device",
                "cuda" if torch.cuda.is_available() else "cpu",
            )
        )
        device = torch.device(device_name)
        values, labels = self._xy(self.train_artifact)
        values = values.to(device)
        labels = labels.to(device)
        self.probe.to(device)
        optimizer = torch.optim.AdamW(
            self.probe.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        loss_fn = nn.BCEWithLogitsLoss()
        self.probe.train()
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            logits = self.probe(values).squeeze(-1)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

        self.probe.eval()
        self._metrics["train_accuracy"] = self._accuracy(
            self.train_artifact,
            device,
        )
        direction = self.probe.weight.detach().float().cpu().T
        self.subspace = SubspaceArtifact(
            bases={self.layer: orthonormalize(direction)},
            method="linear_probe",
            positive_label=self.positive_label,
            negative_label=self.negative_label,
            metadata={
                "layer": self.layer,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "train_examples": len(self.train_artifact.labels),
            },
        )
        return TrainResult(metrics=dict(self._metrics))

    def evaluate(self) -> EvaluationResult:
        if self.eval_artifact is None or self.probe is None:
            return EvaluationResult()
        device = next(self.probe.parameters()).device
        value = self._accuracy(self.eval_artifact, device)
        self._metrics["eval_accuracy"] = value
        return EvaluationResult(metrics={"eval_accuracy": value})

    def save(self, output_dir: Path) -> dict[str, Path]:
        if self.probe is None or self.subspace is None:
            raise RuntimeError("fit must complete before save")
        output_dir.mkdir(parents=True, exist_ok=True)
        probe_path = output_dir / "linear_probe.pt"
        temporary = probe_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "format_version": 1,
                "layer": self.layer,
                "positive_label": self.positive_label,
                "negative_label": self.negative_label,
                "state_dict": {
                    name: value.detach().cpu()
                    for name, value in self.probe.state_dict().items()
                },
                "metrics": self._metrics,
            },
            temporary,
        )
        temporary.replace(probe_path)
        subspace_path = self.subspace.save(
            output_dir / "probe_subspace.pt"
        )
        return {
            "probe": probe_path,
            "subspace": subspace_path,
        }

    def _xy(
        self,
        artifact: ActivationArtifact,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            values = artifact.activations[self.layer].float()
        except KeyError as error:
            raise ValueError(
                f"Activation artifact has no layer {self.layer}"
            ) from error
        keep = torch.tensor(
            [
                label in {self.positive_label, self.negative_label}
                for label in artifact.labels
            ],
            dtype=torch.bool,
        )
        if not bool(keep.any()):
            raise ValueError("No requested labels in activation artifact")
        labels = torch.tensor(
            [
                1.0 if label == self.positive_label else 0.0
                for label, selected in zip(artifact.labels, keep, strict=True)
                if selected
            ],
            dtype=torch.float32,
        )
        if labels.unique().numel() != 2:
            raise ValueError("Linear probe needs both positive and negative labels")
        return values[keep], labels

    def _accuracy(
        self,
        artifact: ActivationArtifact,
        device: torch.device,
    ) -> float:
        if self.probe is None:
            raise RuntimeError("probe is unavailable")
        values, labels = self._xy(artifact)
        with torch.inference_mode():
            predictions = (
                self.probe(values.to(device)).squeeze(-1) >= 0
            ).float().cpu()
        return float((predictions == labels).float().mean().item())
