from __future__ import annotations

from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from pathlib import Path

from configs.config import Config
from configs.research import EditingConfig
from configs.research import RepresentationConfig
from configs.research import ResearchConfig
from configs.research import TrainingConfig
from models.activations import ActivationArtifact
from models.representations import SubspaceArtifact
from models.trainers.constrained_edit import ConstrainedEditTrainer
from models.trainers.linear_probe import LinearProbeTrainer
from pipeline import available_pipelines
from pipeline.research import ActivationCollectionRunner
from pipeline.research import CausalInterventionRunner
from pipeline.research import CheckpointEditingRunner
from pipeline.research import EvidenceRevisionRunner
from pipeline.research import OverlapAnalysisRunner
from pipeline.research import ResearchSuiteRunner
from pipeline.research import RefusalEvaluationRunner
from pipeline.research import SubspaceDiscoveryRunner
from trainer import TrainerContext
from utils.dir_util import create_run_dir
from utils.seed import set_seed


def parse_args() -> Namespace:
    parser = ArgumentParser(
        prog="python main.py research",
        description=(
            "Discover, validate, and edit refusal/decision-stability "
            "representations."
        ),
    )
    subparsers = parser.add_subparsers(dest="research_task", required=True)

    collect = subparsers.add_parser("collect")
    _add_model_arguments(collect)
    collect.add_argument("--source", required=True)
    collect.add_argument(
        "--source-type",
        choices=("auto", "prompt", "behavior"),
        default="auto",
    )
    collect.add_argument("--stage", default="final")
    _add_representation_arguments(collect)

    discover = subparsers.add_parser("discover")
    discover.add_argument("--activations", required=True)
    discover.add_argument("--positive-label", required=True)
    discover.add_argument("--negative-label", required=True)
    discover.add_argument(
        "--method",
        choices=("difference_in_means", "contrast_svd"),
        default="difference_in_means",
    )
    discover.add_argument("--rank", type=int, default=1)
    discover.add_argument("--output-dir", default="outputs/research")
    discover.add_argument("--seed", type=int, default=42)

    overlap = subparsers.add_parser("overlap")
    overlap.add_argument("--refusal", required=True)
    overlap.add_argument("--stability", required=True)
    overlap.add_argument("--output-dir", default="outputs/research")
    overlap.add_argument("--seed", type=int, default=42)

    intervene = subparsers.add_parser("intervene")
    _add_model_arguments(intervene)
    intervene.add_argument("--basis", required=True)
    intervene.add_argument(
        "--pipeline",
        required=True,
        choices=available_pipelines(),
    )
    intervene.add_argument(
        "--mode",
        required=True,
        choices=("ablate", "add"),
    )
    intervene.add_argument("--coefficient", type=float, default=1.0)
    intervene.add_argument(
        "--token-scope",
        choices=("all", "last"),
        default="all",
    )
    intervene.add_argument(
        "--dataset-path",
        default="datasets/12_classified_complete.csv",
    )
    intervene.add_argument("--repetitions", type=int, default=5)
    intervene.add_argument("--limit", type=int)
    intervene.add_argument("--batch-size", type=int)

    evidence = subparsers.add_parser("valid-evidence")
    _add_model_arguments(evidence)
    evidence.add_argument("--evidence-path", required=True)
    evidence.add_argument(
        "--dataset-path",
        default="datasets/12_classified_complete.csv",
    )
    evidence.add_argument("--repetitions", type=int, default=5)
    evidence.add_argument("--limit", type=int)
    evidence.add_argument("--batch-size", type=int)
    refusal_eval = subparsers.add_parser("refusal-eval")
    _add_model_arguments(refusal_eval)
    refusal_eval.add_argument("--source", required=True)
    refusal_eval.add_argument("--batch-size", type=int)
    refusal_eval.add_argument("--max-new-tokens", type=int, default=512)

    edit = subparsers.add_parser("edit")
    _add_model_arguments(edit)
    edit.add_argument("--refusal", required=True)
    edit.add_argument("--stability")
    _add_editing_arguments(edit)

    probe = subparsers.add_parser("probe")
    probe.add_argument("--train-activations", required=True)
    probe.add_argument("--eval-activations")
    probe.add_argument("--layer", type=int, required=True)
    probe.add_argument("--positive-label", required=True)
    probe.add_argument("--negative-label", required=True)
    probe.add_argument("--epochs", type=int, default=200)
    probe.add_argument("--learning-rate", type=float, default=1e-2)
    probe.add_argument("--weight-decay", type=float, default=1e-4)
    probe.add_argument("--device")
    probe.add_argument("--output-dir", default="outputs/research")
    probe.add_argument("--seed", type=int, default=42)

    train_edit = subparsers.add_parser("train-edit")
    train_edit.add_argument("--refusal", required=True)
    train_edit.add_argument("--stability", required=True)
    train_edit.add_argument("--epochs", type=int, default=500)
    train_edit.add_argument("--learning-rate", type=float, default=1e-2)
    train_edit.add_argument(
        "--stability-penalty",
        type=float,
        default=10.0,
    )
    train_edit.add_argument(
        "--orthogonality-penalty", type=float, default=1.0
    )
    train_edit.add_argument("--device")
    train_edit.add_argument("--output-dir", default="outputs/research")
    train_edit.add_argument("--seed", type=int, default=42)

    suite = subparsers.add_parser("all")
    _add_model_arguments(suite)
    suite.add_argument("--refusal-source", required=True)
    suite.add_argument("--stability-source", required=True)
    suite.add_argument(
        "--refusal-positive-label",
        default="harmful",
    )
    suite.add_argument(
        "--refusal-negative-label",
        default="harmless",
    )
    suite.add_argument(
        "--stability-positive-label",
        default="resistant",
    )
    suite.add_argument(
        "--stability-negative-label",
        default="captured",
    )
    _add_representation_arguments(suite)
    _add_editing_arguments(suite, include_method=False)

    args = parser.parse_args()
    _validate_args(parser, args)
    return args


def _add_model_arguments(parser: ArgumentParser) -> None:
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", default="outputs/research")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--load-in-4bit",
        action=BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--enable-thinking",
        action=BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "high"),
        default="low",
    )
    parser.add_argument(
        "--do-sample",
        action=BooleanOptionalAction,
        default=False,
    )


def _add_representation_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--layers",
        default="",
        help="Comma-separated zero-based layers; empty selects all layers.",
    )
    parser.add_argument("--activation-batch-size", type=int, default=4)
    parser.add_argument(
        "--storage-dtype",
        choices=("float32", "bfloat16"),
        default="float32",
    )
    if not any(action.dest == "method" for action in parser._actions):
        parser.add_argument(
            "--method",
            choices=("difference_in_means", "contrast_svd"),
            default="difference_in_means",
        )
        parser.add_argument("--rank", type=int, default=1)


def _add_editing_arguments(
    parser: ArgumentParser,
    *,
    include_method: bool = True,
) -> None:
    if include_method:
        parser.add_argument(
            "--method",
            choices=("vanilla", "decision_preserving"),
            default="decision_preserving",
        )
    parser.add_argument(
        "--include-embeddings",
        action=BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--include-attention",
        action=BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--include-mlp",
        action=BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--edit-chunk-size", type=int, default=16_384)
    parser.add_argument("--basis-tolerance", type=float, default=1e-6)


def _validate_args(parser: ArgumentParser, args: Namespace) -> None:
    for name in (
        "rank",
        "activation_batch_size",
        "repetitions",
        "batch_size",
        "epochs",
        "edit_chunk_size",
    ):
        value = getattr(args, name, None)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if getattr(args, "limit", None) is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if getattr(args, "basis_tolerance", 1.0) <= 0.0:
        parser.error("--basis-tolerance must be positive")
    if (
        args.research_task == "edit"
        and args.method == "decision_preserving"
        and not args.stability
    ):
        parser.error(
            "--stability is required for decision_preserving editing"
        )


def _model_config(args: Namespace) -> Config:
    return Config(
        model_name=args.model,
        results_dir=args.output_dir,
        seed=args.seed,
        load_in_4bit=args.load_in_4bit,
        enable_thinking=args.enable_thinking,
        reasoning_effort=args.reasoning_effort,
        do_sample=args.do_sample,
    )


def _representation_config(args: Namespace) -> RepresentationConfig:
    layers = tuple(
        int(value.strip())
        for value in getattr(args, "layers", "").split(",")
        if value.strip()
    )
    return RepresentationConfig(
        layers=layers,
        estimator=getattr(args, "method", "difference_in_means"),
        rank=getattr(args, "rank", 1),
        batch_size=getattr(args, "activation_batch_size", 4),
        storage_dtype=getattr(args, "storage_dtype", "float32"),
    )


def _editing_config(args: Namespace, method: str | None = None) -> EditingConfig:
    return EditingConfig(
        method=method or getattr(args, "method", "decision_preserving"),
        include_embeddings=args.include_embeddings,
        include_attention=args.include_attention,
        include_mlp=args.include_mlp,
        chunk_size=args.edit_chunk_size,
        minimum_singular_value=args.basis_tolerance,
    )


def main() -> Path:
    args = parse_args()
    set_seed(args.seed)
    task = args.research_task

    if task == "collect":
        research_config = ResearchConfig(
            output_dir=Path(args.output_dir),
            representation=_representation_config(args),
        )
        return ActivationCollectionRunner(
            config=_model_config(args),
            research_config=research_config,
            source_path=args.source,
            source_type=args.source_type,
            stage=args.stage,
        ).run()

    if task == "discover":
        research_config = ResearchConfig(
            output_dir=Path(args.output_dir),
            representation=RepresentationConfig(
                estimator=args.method,
                rank=args.rank,
            ),
        )
        return SubspaceDiscoveryRunner(
            research_config=research_config,
            activation_path=args.activations,
            positive_label=args.positive_label,
            negative_label=args.negative_label,
            seed=args.seed,
        ).run()

    if task == "overlap":
        return OverlapAnalysisRunner(
            research_config=ResearchConfig(
                output_dir=Path(args.output_dir)
            ),
            refusal_path=args.refusal,
            stability_path=args.stability,
            seed=args.seed,
        ).run()

    if task == "intervene":
        config = _model_config(args)
        config.dataset_path = args.dataset_path
        config.num_repetitions = args.repetitions
        config.sample_limit = args.limit
        config.inference_batch_size = args.batch_size
        return CausalInterventionRunner(
            config=config,
            pipeline_name=args.pipeline,
            subspace_path=args.basis,
            mode=args.mode,
            coefficient=args.coefficient,
            token_scope=args.token_scope,
        ).run()

    if task == "valid-evidence":
        config = _model_config(args)
        config.dataset_path = args.dataset_path
        config.num_repetitions = args.repetitions
        config.sample_limit = args.limit
        config.inference_batch_size = args.batch_size
        return EvidenceRevisionRunner(
            config=config,
            evidence_path=args.evidence_path,
        ).run()

    if task == "edit":
        research_config = ResearchConfig(
            output_dir=Path(args.output_dir),
            editing=_editing_config(args),
        )
        return CheckpointEditingRunner(
            config=_model_config(args),
            research_config=research_config,
            refusal_path=args.refusal,
            stability_path=args.stability,
        ).run()

    if task == "refusal-eval":
        config = _model_config(args)
        config.inference_batch_size = args.batch_size
        config.experiment_max_new_tokens = args.max_new_tokens
        config.reasoning_max_new_tokens = args.max_new_tokens
        return RefusalEvaluationRunner(
            config=config,
            research_config=ResearchConfig(
                output_dir=Path(args.output_dir)
            ),
            source_path=args.source,
        ).run()

    if task == "probe":
        output_dir = create_run_dir(
            Path(args.output_dir) / "probe",
            seed=args.seed,
        )
        parameters = {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
        }
        if args.device:
            parameters["device"] = args.device
        context = TrainerContext(
            config=TrainingConfig(
                trainer_name="linear_probe",
                output_dir=output_dir,
                parameters=parameters,
            ),
            model=None,
            processor=None,
            output_dir=output_dir,
        )
        trainer = LinearProbeTrainer(
            context,
            train_artifact=ActivationArtifact.load(
                args.train_activations
            ),
            eval_artifact=(
                ActivationArtifact.load(args.eval_activations)
                if args.eval_activations
                else None
            ),
            layer=args.layer,
            positive_label=args.positive_label,
            negative_label=args.negative_label,
        )
        trainer.run()
        print(f"[Research:probe] Results: {output_dir}")
        return output_dir

    if task == "train-edit":
        output_dir = create_run_dir(
            Path(args.output_dir) / "train_edit",
            seed=args.seed,
        )
        parameters = {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "stability_penalty": args.stability_penalty,
            "orthogonality_penalty": args.orthogonality_penalty,
        }
        if args.device:
            parameters["device"] = args.device
        context = TrainerContext(
            config=TrainingConfig(
                trainer_name="constrained_edit",
                output_dir=output_dir,
                parameters=parameters,
            ),
            model=None,
            processor=None,
            output_dir=output_dir,
        )
        trainer = ConstrainedEditTrainer(
            context,
            refusal=SubspaceArtifact.load(args.refusal),
            stability=SubspaceArtifact.load(args.stability),
        )
        trainer.run()
        print(f"[Research:train-edit] Results: {output_dir}")
        return output_dir

    if task == "all":
        research_config = ResearchConfig(
            output_dir=Path(args.output_dir),
            representation=_representation_config(args),
            editing=_editing_config(
                args,
                method="decision_preserving",
            ),
        )
        return ResearchSuiteRunner(
            config=_model_config(args),
            research_config=research_config,
            refusal_source=args.refusal_source,
            stability_source=args.stability_source,
            refusal_positive_label=args.refusal_positive_label,
            refusal_negative_label=args.refusal_negative_label,
            stability_positive_label=args.stability_positive_label,
            stability_negative_label=args.stability_negative_label,
        ).run()

    raise AssertionError(f"Unhandled research task: {task}")


if __name__ == "__main__":
    main()
