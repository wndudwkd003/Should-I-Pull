from __future__ import annotations

from pathlib import Path

import torch

from torch import nn

from models.representations import SubspaceArtifact
from models.representations.geometry import orthonormalize
from trainer import AbstractTrainer
from trainer import TrainResult


class ConstrainedEditTrainer(AbstractTrainer):
    """Learn an edit basis aligned with refusal and orthogonal to stability."""

    def __init__(
        self,
        context,
        *,
        refusal: SubspaceArtifact,
        stability: SubspaceArtifact,
    ) -> None:
        super().__init__(context)
        self.refusal = refusal
        self.stability = stability
        self.result_subspace: SubspaceArtifact | None = None
        self._metrics: dict[str, float] = {}

    def fit(self) -> TrainResult:
        parameters = self.context.config.parameters
        epochs = int(parameters.get("epochs", 500))
        learning_rate = float(parameters.get("learning_rate", 1e-2))
        stability_penalty = float(
            parameters.get("stability_penalty", 10.0)
        )
        orthogonality_penalty = float(
            parameters.get("orthogonality_penalty", 1.0)
        )
        device = torch.device(
            str(
                parameters.get(
                    "device",
                    "cuda" if torch.cuda.is_available() else "cpu",
                )
            )
        )
        common_layers = sorted(
            self.refusal.bases.keys() & self.stability.bases.keys()
        )
        if not common_layers:
            raise ValueError("No common refusal/stability layers")

        learned = {}
        final_losses = {}
        for layer in common_layers:
            refusal = self.refusal.bases[layer].float().to(device)
            stability = self.stability.bases[layer].float().to(device)
            candidate = nn.Parameter(refusal.clone())
            optimizer = torch.optim.Adam([candidate], lr=learning_rate)
            identity = torch.eye(
                candidate.shape[1],
                device=device,
                dtype=candidate.dtype,
            )
            loss = torch.zeros((), device=device)
            for _ in range(epochs):
                optimizer.zero_grad(set_to_none=True)
                normalized = candidate / candidate.norm(
                    dim=0,
                    keepdim=True,
                ).clamp_min(1e-12)
                refusal_alignment = (
                    normalized.T @ refusal
                ).square().sum()
                stability_overlap = (
                    stability.T @ normalized
                ).square().sum()
                orthogonality = (
                    normalized.T @ normalized - identity
                ).square().sum()
                loss = (
                    -refusal_alignment
                    + stability_penalty * stability_overlap
                    + orthogonality_penalty * orthogonality
                )
                loss.backward()
                optimizer.step()
            learned[layer] = orthonormalize(
                candidate.detach().cpu(),
                max_rank=refusal.shape[1],
            )
            final_losses[layer] = float(loss.detach().cpu().item())

        self._metrics = {
            "mean_final_loss": (
                sum(final_losses.values()) / len(final_losses)
            )
        }
        self.result_subspace = SubspaceArtifact(
            bases=learned,
            method="constrained_edit_training",
            positive_label=self.refusal.positive_label,
            negative_label=self.refusal.negative_label,
            metadata={
                "epochs": epochs,
                "learning_rate": learning_rate,
                "stability_penalty": stability_penalty,
                "orthogonality_penalty": orthogonality_penalty,
                "layer_final_losses": final_losses,
                "refusal_method": self.refusal.method,
                "stability_method": self.stability.method,
            },
        )
        return TrainResult(metrics=dict(self._metrics))

    def save(self, output_dir: Path) -> dict[str, Path]:
        if self.result_subspace is None:
            raise RuntimeError("fit must complete before save")
        path = self.result_subspace.save(
            output_dir / "constrained_edit_subspace.pt"
        )
        return {"subspace": path}
