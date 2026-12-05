from __future__ import annotations

import sys

from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from pathlib import Path

from utils.runtime_env import configure_runtime_cache


configure_runtime_cache()

from configs.catalog import get_model_aliases
from configs.catalog import select_model_specs
from configs.config import Config
from pipeline import CommonExperimentPipeline
from pipeline import available_pipelines
from pipeline import create_experiment_pipeline
from pipeline.model_suite import AllModelsRunner
from pipeline.suite import AllConditionsRunner
from utils.seed import set_seed


ALL_PIPELINE = "all"


def parse_args() -> Namespace:
    defaults = Config()
    pipeline_choices = (*available_pipelines(), ALL_PIPELINE)
    parser = ArgumentParser(
        description=(
            "Run one consensus-capture condition or the complete "
            "condition suite through the shared experiment pipeline."
        )
    )
    parser.add_argument(
        "--pipeline",
        choices=pipeline_choices,
        required=True,
        help=(
            "Experiment condition, or 'all' to run every condition "
            "sequentially and aggregate the results."
        ),
    )
    parser.add_argument(
        "--model",
        default=defaults.model_name,
        help=(
            "Model alias, family, aligned, abliterated, all, or "
            "Hugging Face repository ID. "
            f"Known aliases: {get_model_aliases()}"
        ),
    )
    parser.add_argument(
        "--dataset-path",
        default=defaults.dataset_path,
    )
    parser.add_argument(
        "--output-dir",
        default=defaults.results_dir,
    )
    parser.add_argument(
        "--adapter-path",
        default=defaults.adapter_path,
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=defaults.num_repetitions,
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--retry-from",
        default=defaults.retry_from,
        help=(
            "Completed run directory whose failed records should be "
            "regenerated into a new complete run."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=defaults.inference_batch_size,
        help=(
            "Override the model-specific GPU batch size configured in "
            "Config."
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=defaults.experiment_max_new_tokens,
    )
    parser.add_argument(
        "--reasoning-max-new-tokens",
        type=int,
        default=defaults.reasoning_max_new_tokens,
        help="Generation limit for thinking-on and GPT-OSS high runs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
    )
    parser.add_argument(
        "--load-in-4bit",
        action=BooleanOptionalAction,
        default=defaults.load_in_4bit,
    )
    parser.add_argument(
        "--enable-thinking",
        action=BooleanOptionalAction,
        default=defaults.enable_thinking,
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "high"),
        default=defaults.reasoning_effort,
        help="GPT-OSS reasoning effort; ignored by other families.",
    )
    parser.add_argument(
        "--do-sample",
        action=BooleanOptionalAction,
        default=defaults.do_sample,
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first sample-level error.",
    )

    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")
    if args.reasoning_max_new_tokens < 1:
        parser.error(
            "--reasoning-max-new-tokens must be at least 1"
        )
    if args.retry_from and not Path(args.retry_from).is_dir():
        parser.error(
            f"--retry-from is not a directory: {args.retry_from}"
        )
    if not Path(args.dataset_path).is_file():
        parser.error(
            f"--dataset-path does not exist: {args.dataset_path}"
        )

    return args


def build_config(args: Namespace) -> Config:
    config = Config()
    config.model_name = args.model
    config.dataset_path = args.dataset_path
    config.results_dir = args.output_dir
    config.adapter_path = args.adapter_path
    config.num_repetitions = args.repetitions
    config.sample_limit = args.limit
    config.retry_from = args.retry_from
    config.inference_batch_size = args.batch_size
    config.experiment_max_new_tokens = args.max_new_tokens
    config.reasoning_max_new_tokens = (
        args.reasoning_max_new_tokens
    )
    config.seed = args.seed
    config.load_in_4bit = args.load_in_4bit
    config.enable_thinking = args.enable_thinking
    config.reasoning_effort = args.reasoning_effort
    config.do_sample = args.do_sample
    config.fail_fast = args.fail_fast
    config.do_train = False
    return config


def main() -> Path:
    args = parse_args()
    config = build_config(args)
    set_seed(config.seed)

    if args.pipeline == ALL_PIPELINE:
        selected_specs = select_model_specs(args.model)
        if len(selected_specs) > 1:
            return AllModelsRunner(
                config=config,
                model_specs=selected_specs,
                target=args.model,
            ).run()
        return AllConditionsRunner(config).run()

    experiment = create_experiment_pipeline(
        name=args.pipeline,
        config=config,
    )
    runner = CommonExperimentPipeline(
        config=config,
        experiment=experiment,
    )
    return runner.run()


if __name__ == "__main__":
    from pipeline.acl.runner import COMMANDS

    if len(sys.argv) > 1 and (sys.argv[1] == "acl" or sys.argv[1] in COMMANDS):
        from pipeline.acl.runner import main as acl_main

        offset = 2 if sys.argv[1] == "acl" else 1
        sys.exit(acl_main(sys.argv[offset:]))
    if len(sys.argv) > 1 and sys.argv[1] == "research":
        sys.argv.pop(1)
        from research import main as research_main

        research_main()
    else:
        main()
