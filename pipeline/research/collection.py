from __future__ import annotations

from pathlib import Path

import torch

from configs.config import Config
from configs.research import ResearchConfig
from models import Baseline
from models.activations import ActivationCollector
from models.activations import load_activation_examples
from models.architecture import resolve_architecture
from pipeline.research.common import complete_research_run
from pipeline.research.common import start_research_run


class ActivationCollectionRunner:
    def __init__(
        self,
        *,
        config: Config,
        research_config: ResearchConfig,
        source_path: str | Path,
        source_type: str = "auto",
        stage: str = "final",
    ) -> None:
        self.config = config
        self.research_config = research_config
        self.source_path = Path(source_path)
        self.source_type = source_type
        self.stage = stage

    def run(self) -> Path:
        representation = self.research_config.representation
        representation.validate()
        examples = load_activation_examples(
            self.source_path,
            source_type=self.source_type,
            stage=self.stage,
        )
        run_dir, manifest = start_research_run(
            output_root=self.research_config.output_dir,
            task="collect",
            seed=self.config.seed,
            request={
                "model": self.config.model_name,
                "source": str(self.source_path),
                "source_type": self.source_type,
                "stage": self.stage,
                "layers": list(representation.layers),
                "batch_size": representation.batch_size,
            },
        )
        baseline = Baseline(self.config)
        try:
            template_options = {}
            if baseline.model_spec.supports_enable_thinking:
                template_options["enable_thinking"] = (
                    self.config.enable_thinking
                )
            if baseline.model_family == "gpt_oss":
                template_options["reasoning_effort"] = (
                    self.config.reasoning_effort
                )
            collector = ActivationCollector(
                model=baseline.raw_model,
                processor=baseline.processor,
                architecture=resolve_architecture(
                    baseline.model_family
                ),
                layers=representation.layers,
                batch_size=representation.batch_size,
                storage_dtype=(
                    torch.float32
                    if representation.storage_dtype == "float32"
                    else torch.bfloat16
                ),
                template_options=template_options,
            )
            artifact = collector.collect(examples)
            artifact.manifest.update(
                {
                    "model_alias": baseline.model_name,
                    "model_repo_id": baseline.model_spec.repo_id,
                    "reasoning_mode": baseline.reasoning_mode,
                }
            )
            artifact_path = artifact.save(run_dir / "activations.pt")
        finally:
            baseline.release()

        complete_research_run(
            run_dir,
            manifest,
            outputs={
                "activations": str(artifact_path),
                "examples": len(examples),
                "label_counts": {
                    label: artifact.labels.count(label)
                    for label in sorted(set(artifact.labels))
                },
            },
        )
        print(f"[Research:collect] Results: {run_dir}")
        return run_dir
