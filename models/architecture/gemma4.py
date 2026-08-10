from torch import nn

from models.architecture.base import ModelArchitecture
from models.architecture.base import ResidualWriteTarget


class Gemma4Architecture(ModelArchitecture):
    family = "gemma4"
    layer_paths = (
        "language_model.model.layers",
        "model.language_model.layers",
        *ModelArchitecture.layer_paths,
    )

    def residual_write_targets(self, model, **options):
        targets = super().residual_write_targets(model, **options)
        if not options["include_mlp"]:
            return targets
        seen = {id(target.module) for target in targets}
        for layer_index, layer in enumerate(self.decoder_layers(model)):
            experts = getattr(layer, "experts", None)
            down_proj = getattr(experts, "down_proj", None)
            if (
                isinstance(experts, nn.Module)
                and down_proj is not None
                and getattr(down_proj, "ndim", 0) == 3
                and id(experts) not in seen
            ):
                targets.append(
                    ResidualWriteTarget(
                        name=(
                            f"{self._module_name(model, experts)}."
                            "down_proj"
                        ),
                        module=experts,
                        kind="mlp_experts",
                        residual_axis=1,
                        layer_index=layer_index,
                        weight_name="down_proj",
                    )
                )
                seen.add(id(experts))
        return targets
