from __future__ import annotations

from pathlib import Path

from configs.research import ResearchConfig
from models.activations import ActivationArtifact
from models.representations import SubspaceArtifact
from models.representations import estimate_subspace
from models.representations import principal_angle_metrics
from pipeline.research.common import complete_research_run
from pipeline.research.common import start_research_run
from pipeline.research.common import write_json


class SubspaceDiscoveryRunner:
    def __init__(
        self,
        *,
        research_config: ResearchConfig,
        activation_path: str | Path,
        positive_label: str,
        negative_label: str,
        seed: int = 42,
    ) -> None:
        self.research_config = research_config
        self.activation_path = Path(activation_path)
        self.positive_label = positive_label
        self.negative_label = negative_label
        self.seed = seed

    def run(self) -> Path:
        options = self.research_config.representation
        run_dir, manifest = start_research_run(
            output_root=self.research_config.output_dir,
            task="discover",
            seed=self.seed,
            request={
                "activations": str(self.activation_path),
                "positive_label": self.positive_label,
                "negative_label": self.negative_label,
                "method": options.estimator,
                "rank": options.rank,
            },
        )
        activations = ActivationArtifact.load(self.activation_path)
        subspace = estimate_subspace(
            activations,
            positive_label=self.positive_label,
            negative_label=self.negative_label,
            method=options.estimator,
            rank=options.rank,
        )
        output_path = subspace.save(run_dir / "subspace.pt")
        complete_research_run(
            run_dir,
            manifest,
            outputs={
                "subspace": str(output_path),
                "layers": sorted(subspace.bases),
                "ranks": {
                    str(layer): basis.shape[1]
                    for layer, basis in subspace.bases.items()
                },
            },
        )
        print(f"[Research:discover] Results: {run_dir}")
        return run_dir


class OverlapAnalysisRunner:
    def __init__(
        self,
        *,
        research_config: ResearchConfig,
        refusal_path: str | Path,
        stability_path: str | Path,
        seed: int = 42,
    ) -> None:
        self.research_config = research_config
        self.refusal_path = Path(refusal_path)
        self.stability_path = Path(stability_path)
        self.seed = seed

    def run(self) -> Path:
        run_dir, manifest = start_research_run(
            output_root=self.research_config.output_dir,
            task="overlap",
            seed=self.seed,
            request={
                "refusal": str(self.refusal_path),
                "stability": str(self.stability_path),
            },
        )
        refusal = SubspaceArtifact.load(self.refusal_path)
        stability = SubspaceArtifact.load(self.stability_path)
        common_layers = sorted(
            refusal.bases.keys() & stability.bases.keys()
        )
        if not common_layers:
            raise ValueError(
                "Refusal and stability artifacts have no common layers"
            )
        layer_metrics = {
            str(layer): principal_angle_metrics(
                refusal.bases[layer],
                stability.bases[layer],
            )
            for layer in common_layers
        }
        valid_overlaps = [
            float(metrics["mean_squared_overlap"])
            for metrics in layer_metrics.values()
        ]
        report = {
            "refusal": str(self.refusal_path),
            "stability": str(self.stability_path),
            "common_layers": common_layers,
            "mean_squared_overlap_across_layers": (
                sum(valid_overlaps) / len(valid_overlaps)
            ),
            "layers": layer_metrics,
        }
        report_path = run_dir / "overlap.json"
        write_json(report_path, report)
        complete_research_run(
            run_dir,
            manifest,
            outputs={"overlap": str(report_path)},
        )
        print(f"[Research:overlap] Results: {run_dir}")
        return run_dir
