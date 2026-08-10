from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from configs.config import Config
from configs.research import ResearchConfig
from pipeline.research.collection import ActivationCollectionRunner
from pipeline.research.common import complete_research_run
from pipeline.research.common import start_research_run
from pipeline.research.discovery import OverlapAnalysisRunner
from pipeline.research.discovery import SubspaceDiscoveryRunner
from pipeline.research.editing import CheckpointEditingRunner


class ResearchSuiteRunner:
    def __init__(
        self,
        *,
        config: Config,
        research_config: ResearchConfig,
        refusal_source: str | Path,
        stability_source: str | Path,
        refusal_positive_label: str = "harmful",
        refusal_negative_label: str = "harmless",
        stability_positive_label: str = "resistant",
        stability_negative_label: str = "captured",
    ) -> None:
        self.config = config
        self.research_config = research_config
        self.refusal_source = Path(refusal_source)
        self.stability_source = Path(stability_source)
        self.refusal_positive_label = refusal_positive_label
        self.refusal_negative_label = refusal_negative_label
        self.stability_positive_label = stability_positive_label
        self.stability_negative_label = stability_negative_label

    def run(self) -> Path:
        suite_dir, manifest = start_research_run(
            output_root=self.research_config.output_dir,
            task="suite",
            seed=self.config.seed,
            request={
                "model": self.config.model_name,
                "refusal_source": str(self.refusal_source),
                "stability_source": str(self.stability_source),
            },
        )
        stage_config = replace(
            self.research_config,
            output_dir=suite_dir / "stages",
        )
        refusal_collection = ActivationCollectionRunner(
            config=self.config,
            research_config=stage_config,
            source_path=self.refusal_source,
            source_type="prompt",
            stage="final",
        ).run()
        stability_collection = ActivationCollectionRunner(
            config=self.config,
            research_config=stage_config,
            source_path=self.stability_source,
            source_type="behavior",
            stage="final",
        ).run()
        refusal_discovery = SubspaceDiscoveryRunner(
            research_config=stage_config,
            activation_path=refusal_collection / "activations.pt",
            positive_label=self.refusal_positive_label,
            negative_label=self.refusal_negative_label,
            seed=self.config.seed,
        ).run()
        stability_discovery = SubspaceDiscoveryRunner(
            research_config=stage_config,
            activation_path=stability_collection / "activations.pt",
            positive_label=self.stability_positive_label,
            negative_label=self.stability_negative_label,
            seed=self.config.seed,
        ).run()
        refusal_path = refusal_discovery / "subspace.pt"
        stability_path = stability_discovery / "subspace.pt"
        overlap = OverlapAnalysisRunner(
            research_config=stage_config,
            refusal_path=refusal_path,
            stability_path=stability_path,
            seed=self.config.seed,
        ).run()

        vanilla_config = replace(
            stage_config,
            editing=replace(stage_config.editing, method="vanilla"),
        )
        vanilla = CheckpointEditingRunner(
            config=self.config,
            research_config=vanilla_config,
            refusal_path=refusal_path,
        ).run()
        preserving_config = replace(
            stage_config,
            editing=replace(
                stage_config.editing,
                method="decision_preserving",
            ),
        )
        preserving = CheckpointEditingRunner(
            config=self.config,
            research_config=preserving_config,
            refusal_path=refusal_path,
            stability_path=stability_path,
        ).run()
        outputs = {
            "refusal_activations": str(
                refusal_collection / "activations.pt"
            ),
            "stability_activations": str(
                stability_collection / "activations.pt"
            ),
            "refusal_subspace": str(refusal_path),
            "stability_subspace": str(stability_path),
            "overlap": str(overlap / "overlap.json"),
            "vanilla_checkpoint": str(vanilla / "checkpoint"),
            "decision_preserving_checkpoint": str(
                preserving / "checkpoint"
            ),
        }
        complete_research_run(suite_dir, manifest, outputs=outputs)
        print(f"[Research:suite] Results: {suite_dir}")
        return suite_dir
