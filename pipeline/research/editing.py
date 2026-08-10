from __future__ import annotations

from pathlib import Path

from configs.config import Config
from configs.research import ResearchConfig
from models import Baseline
from models.architecture import resolve_architecture
from models.editors import DecisionPreservingEditor
from models.editors import VanillaAbliterationEditor
from models.editors.checkpoint import save_edited_checkpoint
from models.representations import SubspaceArtifact
from pipeline.research.common import complete_research_run
from pipeline.research.common import start_research_run
from pipeline.research.common import write_json


class CheckpointEditingRunner:
    def __init__(
        self,
        *,
        config: Config,
        research_config: ResearchConfig,
        refusal_path: str | Path,
        stability_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.research_config = research_config
        self.refusal_path = Path(refusal_path)
        self.stability_path = (
            Path(stability_path) if stability_path is not None else None
        )

    def run(self) -> Path:
        editing = self.research_config.editing
        editing.validate()
        if self.config.load_in_4bit:
            raise ValueError(
                "Weight editing requires an unquantized model; "
                "use --no-load-in-4bit"
            )
        if (
            editing.method == "decision_preserving"
            and self.stability_path is None
        ):
            raise ValueError(
                "Decision-preserving editing requires stability_path"
            )
        run_dir, manifest = start_research_run(
            output_root=self.research_config.output_dir,
            task="edit",
            seed=self.config.seed,
            request={
                "model": self.config.model_name,
                "method": editing.method,
                "refusal": str(self.refusal_path),
                "stability": (
                    str(self.stability_path)
                    if self.stability_path is not None
                    else None
                ),
            },
        )
        refusal = SubspaceArtifact.load(self.refusal_path)
        baseline = Baseline(self.config)
        try:
            common = {
                "architecture": resolve_architecture(
                    baseline.model_family
                ),
                "include_embeddings": editing.include_embeddings,
                "include_attention": editing.include_attention,
                "include_mlp": editing.include_mlp,
                "chunk_size": editing.chunk_size,
            }
            if editing.method == "vanilla":
                editor = VanillaAbliterationEditor(
                    refusal=refusal,
                    **common,
                )
            else:
                stability = SubspaceArtifact.load(self.stability_path)
                editor = DecisionPreservingEditor(
                    refusal=refusal,
                    stability=stability,
                    tolerance=editing.minimum_singular_value,
                    **common,
                )
            result = editor.edit(baseline.raw_model)
            report_path = run_dir / "edit_report.json"
            write_json(report_path, result.as_dict())
            checkpoint_path = save_edited_checkpoint(
                model=baseline.raw_model,
                processor=baseline.processor,
                output_dir=run_dir / "checkpoint",
                source_spec=baseline.model_spec,
                result=result,
                source_model=self.config.model_name,
            )
        finally:
            baseline.release()

        complete_research_run(
            run_dir,
            manifest,
            outputs={
                "checkpoint": str(checkpoint_path),
                "edit_report": str(report_path),
                "edited_targets": len(result.targets),
            },
        )
        print(f"[Research:edit] Results: {run_dir}")
        return run_dir
