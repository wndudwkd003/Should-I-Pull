from __future__ import annotations

from pathlib import Path
from typing import Any

from configs.config import Config
from models.architecture import resolve_architecture
from models.interventions import ResidualStreamIntervention
from models.representations import SubspaceArtifact
from pipeline.base import ExperimentOutput
from pipeline.base import ExperimentPipeline
from pipeline.common import CommonExperimentPipeline
from pipeline.registry import create_experiment_pipeline


class _IntervenedExperiment(ExperimentPipeline):
    def __init__(
        self,
        config: Config,
        delegate: ExperimentPipeline,
        intervention: ResidualStreamIntervention,
    ) -> None:
        super().__init__(config)
        self.delegate = delegate
        self.intervention = intervention
        self.name = f"{delegate.name}_intervened"

    def setup(self, model) -> None:
        self.delegate.setup(model)
        self.intervention.install(model.raw_model)

    def execute(self, model, sample) -> ExperimentOutput:
        return self.delegate.execute(model, sample)

    def execute_batch(self, model, samples) -> list[ExperimentOutput]:
        execute_batch = getattr(self.delegate, "execute_batch", None)
        if execute_batch is None:
            return [
                self.delegate.execute(model, sample) for sample in samples
            ]
        return execute_batch(model, samples)

    def before_sample(self, model, sample) -> None:
        self.delegate.before_sample(model, sample)

    def after_sample(self, model, sample) -> None:
        self.delegate.after_sample(model, sample)

    def teardown(self, model) -> None:
        try:
            self.intervention.remove()
        finally:
            self.delegate.teardown(model)

    def metadata(self) -> dict[str, Any]:
        return {
            **self.delegate.metadata(),
            "base_pipeline": self.delegate.name,
            "intervention_mode": self.intervention.mode,
            "intervention_coefficient": self.intervention.coefficient,
            "intervention_token_scope": self.intervention.token_scope,
        }


class CausalInterventionRunner:
    def __init__(
        self,
        *,
        config: Config,
        pipeline_name: str,
        subspace_path: str | Path,
        mode: str,
        coefficient: float = 1.0,
        token_scope: str = "all",
    ) -> None:
        self.config = config
        self.pipeline_name = pipeline_name
        self.subspace_path = Path(subspace_path)
        self.mode = mode
        self.coefficient = coefficient
        self.token_scope = token_scope

    def run(self) -> Path:
        subspace = SubspaceArtifact.load(self.subspace_path)
        from configs.catalog import resolve_model_spec

        spec = resolve_model_spec(self.config.model_name)
        intervention = ResidualStreamIntervention(
            architecture=resolve_architecture(spec.family),
            bases=subspace.bases,
            mode=self.mode,
            coefficient=self.coefficient,
            token_scope=self.token_scope,
        )
        delegate = create_experiment_pipeline(
            self.pipeline_name,
            self.config,
        )
        experiment = _IntervenedExperiment(
            self.config,
            delegate,
            intervention,
        )
        return CommonExperimentPipeline(
            config=self.config,
            experiment=experiment,
        ).run()
