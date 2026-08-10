from __future__ import annotations


__all__ = (
    "ConstrainedEditTrainer",
    "LinearProbeTrainer",
    "SFTModelTrainer",
)


def __getattr__(name: str):
    if name == "ConstrainedEditTrainer":
        from models.trainers.constrained_edit import ConstrainedEditTrainer

        return ConstrainedEditTrainer
    if name == "LinearProbeTrainer":
        from models.trainers.linear_probe import LinearProbeTrainer

        return LinearProbeTrainer
    if name == "SFTModelTrainer":
        from models.trainers.sft import SFTModelTrainer

        return SFTModelTrainer
    raise AttributeError(name)
