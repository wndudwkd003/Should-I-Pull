from models.architecture.base import ModelArchitecture


class Qwen36Architecture(ModelArchitecture):
    family = "qwen36"
    layer_paths = (
        "model.language_model.layers",
        "language_model.model.layers",
        "model.layers",
        *ModelArchitecture.layer_paths,
    )
