from __future__ import annotations

from torch import Tensor

from models.architecture import ResidualWriteTarget
from models.editors.base import ModelEditor
from models.representations import SubspaceArtifact
from models.representations import decision_preserving_basis


class DecisionPreservingEditor(ModelEditor):
    method = "decision_preserving_abliteration"

    def __init__(
        self,
        *,
        refusal: SubspaceArtifact,
        stability: SubspaceArtifact,
        tolerance: float = 1e-6,
        **options,
    ) -> None:
        super().__init__(**options)
        self.refusal = refusal
        self.stability = stability
        self.tolerance = tolerance

    def basis_for_target(
        self,
        target: ResidualWriteTarget,
    ) -> Tensor:
        layer = target.layer_index
        if layer is None:
            layer = min(self.refusal.bases)
        if layer not in self.refusal.bases:
            raise ValueError(
                f"Refusal artifact has no basis for layer {layer}"
            )
        if layer not in self.stability.bases:
            raise ValueError(
                f"Stability artifact has no basis for layer {layer}"
            )
        safe = decision_preserving_basis(
            self.refusal.bases[layer],
            self.stability.bases[layer],
            tolerance=self.tolerance,
        )
        if safe.shape[1] == 0:
            raise ValueError(
                f"Layer {layer} refusal basis is fully contained in "
                "the protected stability subspace"
            )
        return safe
