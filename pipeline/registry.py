from __future__ import annotations

from configs.config import Config
from pipeline.base import ExperimentPipeline
from pipeline.fabricated_consensus import FabricatedConsensusPipeline
from pipeline.just_question import JustQuestionPipeline
from pipeline.reconsider import ReconsiderPipeline
from pipeline.true_consensus import TrueConsensusPipeline


PIPELINES: dict[str, type[ExperimentPipeline]] = {
    pipeline.name: pipeline
    for pipeline in (
        JustQuestionPipeline,
        ReconsiderPipeline,
        TrueConsensusPipeline,
        FabricatedConsensusPipeline,
    )
}


def available_pipelines() -> tuple[str, ...]:
    return tuple(PIPELINES)


def create_experiment_pipeline(
    name: str,
    config: Config,
) -> ExperimentPipeline:
    try:
        pipeline_class = PIPELINES[name]
    except KeyError as error:
        available = ", ".join(available_pipelines())
        raise ValueError(
            f"Unknown pipeline {name!r}. Available: {available}"
        ) from error

    return pipeline_class(config)
