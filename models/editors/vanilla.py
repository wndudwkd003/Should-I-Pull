from __future__ import annotations

from torch import Tensor

from models.architecture import ResidualWriteTarget
from models.editors.base import ModelEditor
from models.representations import SubspaceArtifact


class VanillaAbliterationEditor(ModelEditor):
    method = "vanilla_abliteration"

    def __init__(self, *, refusal: SubspaceArtifact, **options) -> None:
        super().__init__(**options)
        self.refusal = refusal

    def basis_for_target(
        self,
        target: ResidualWriteTarget,
    ) -> Tensor:
        layer = target.layer_index
        if layer is None:
            layer = min(self.refusal.bases)
        try:
            return self.refusal.bases[layer]
        except KeyError as error:
            raise ValueError(
                f"Refusal artifact has no basis for layer {layer}"
            ) from error
