from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import sys
from pathlib import Path
from time import perf_counter

from .storage import StageLog, announce, digest, file_digest, read_parquet, shard_responses, write_json

REPO = Path(__file__).resolve().parents[2]
METHODS = REPO.parent / "metod"
CONFIG = REPO / "configs" / "acl.json"
PROTOCOL_VERSION = 2
WORKLOADS = ("generation", "controlled", "objective", "extraction", "intervention", "refusal")
COMMANDS = ("download", "prepare", "audit", "preflight", "smoke", "reproduce", "behavioral",
            "extract", "discover", "probe", "transfer", "geometry", "intervene", "refusal-eval", "evaluate",
            "visualize", "run")
RENDER_COMMANDS = {"discover", "probe", "transfer", "geometry"}
STAGES = {
    "prepare": (), "audit": ("prepare",), "reproduce": (),
    "behavioral": ("prepare",), "extract": ("prepare",),
    "discover": ("behavioral", "extract"), "intervene": ("discover",),
    "evaluate": ("behavioral", "discover", "intervene"),
}


def options(argv):
    parser = argparse.ArgumentParser(description="Run the ACL decision robustness study.")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--profile", default="main")
    parser.add_argument("--model", choices=("gemma", "qwen", "ministral"), action="append")
    parser.add_argument("--variant", choices=("aligned", "abliterated"), action="append")
    parser.add_argument("--dataset", choices=("moral", "economic", "language", "objective"), action="append")
    parser.add_argument("--split", choices=("discovery", "validation", "test"))
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--batch-size", type=int, help="Override every model/workload batch")
    parser.add_argument("--smoke-tokens", type=int, default=16, help="Maximum new tokens per smoke batch")
    parser.add_argument("--output-dir", type=Path, default=METHODS / "artifacts" / "acl")
    parser.add_argument("--raw-dir", type=Path, default=METHODS / "data" / "raw")
    parser.add_argument("--model-root", type=Path, default=METHODS / "cache" / "acl" / "models")
    parser.add_argument("--legacy-csv", type=Path)
    parser.add_argument("--legacy-logs", type=Path, help="Archived legacy suite with responses.jsonl files")
    parser.add_argument("--refusal-reference", type=Path)
    parser.add_argument("--refusal-source", type=Path, help="A labeled, separate refusal evaluation JSONL")
    parser.add_argument("--compare-with", type=Path, action="append", default=[],
                        help="Include cached response shards from another ACL run in evaluation")
    parser.add_argument("--valid-evidence", type=Path, help="JSON mapping from sample ID to validated evidence")
    parser.add_argument("--objective-fallback", action="store_true")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing data/model files")
    parser.add_argument("--pin-check", action="store_true", help="Load each checkpoint and run the short B200 preflight")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    profiles = cfg.pop("profiles")
    if args.profile not in profiles:
        parser.error(f"unknown profile {args.profile}; available: {', '.join(profiles)}")
    cfg.update(profiles[args.profile])
    for key, value in (("models", args.model), ("variants", args.variant), ("domains", args.dataset),
                       ("seeds", args.seed), ("batch_override", args.batch_size), ("split", args.split)):
        if value is not None:
            cfg[key] = value
    cfg["objective_fallback"] = args.objective_fallback or cfg.get("objective_fallback", False)
    for path in (args.output_dir, args.raw_dir, args.model_root):
        if not path.resolve().is_relative_to(METHODS.resolve()):
            parser.error(f"output and cache paths must be inside {METHODS}: {path}")
    for key in ("batch_size", "shard_size", "samples_per_domain", "bootstrap_samples", "permutation_samples"):
        if cfg[key] < 1:
            parser.error(f"{key} must be positive")
    if args.smoke_tokens < 1 or cfg.get("batch_override", 1) < 1:
        parser.error("smoke tokens and batch override must be positive")
    for model, limits in cfg.get("batch_sizes", {}).items():
        if not all(isinstance(size, int) and size > 0 for size in limits.values()):
            parser.error(f"batch sizes for {model} must be positive integers")
    if not cfg["models"] or not cfg["variants"] or not cfg["seeds"]:
        parser.error("select at least one checkpoint and seed")
    if "controlled" not in cfg["history_protocols"] and args.command in ("run", "extract", "intervene"):
        parser.error("controlled history is required for activation extraction and interventions")
    if not set(cfg["activation_positions"]) <= {"p1", "p2", "p3"} or "p3" not in cfg["activation_positions"]:
        parser.error("activation_positions must include p3 and may include p1 and p2")
    if cfg.get("activation_stream", "output") not in ("input", "output"):
        parser.error("activation_stream must be input or output")
    if args.command == "intervene" and cfg.get("activation_stream") == "input":
        parser.error("direction intervention requires decoder block-output directions")
    if cfg.get("reasoning") and "ministral" in cfg["models"]:
        parser.error("Ministral Instruct has no reasoning toggle")
    if args.command == "refusal-eval" and not args.refusal_source:
        parser.error("refusal-eval requires --refusal-source")
    if args.refusal_source:
        cfg["refusal_input_digest"] = file_digest(args.refusal_source)
    if args.valid_evidence:
        cfg["evidence_digest"] = file_digest(args.valid_evidence)
    if args.refusal_reference:
        cfg["refusal_reference_digest"] = digest({
            str(path.relative_to(args.refusal_reference)): file_digest(path)
            for path in sorted(args.refusal_reference.rglob("*"))
            if path.is_file() and path.name in ("manifest.json", "directions.safetensors")
        })
    return args, cfg


class Job:
    def __init__(self, args, cfg):
        self.args, self.cfg = args, cfg
        self.force = args.force or not args.resume
        self.key = digest({"configuration": cfg, "device": args.device, "protocol_version": PROTOCOL_VERSION})[:12]
        self.root = args.output_dir.resolve() / args.profile / self.key
        shared = args.output_dir.resolve() / "_shared"
        data_keys = ("data_seed", "samples_per_domain", "min_respondents", "objective_fallback", "pilot_only")
        data_identity = {key: cfg.get(key) for key in data_keys}
        self.processed = shared / "data" / digest([data_identity, str(args.raw_dir.resolve())])[:16]
        inference_keys = (
            *data_keys, "models", "variants", "seeds", "domains", "split", "reasoning", "temperature",
            "max_new_tokens", "reasoning_max_new_tokens", "controlled_orders", "history_protocols",
            "strengths", "cue_template", "include_individual", "control_initial_margins", "evidence_digest",
            "shard_size", "revisions",
        )
        inference = {key: cfg.get(key) for key in inference_keys}
        common = (inference, str(self.processed), args.device, PROTOCOL_VERSION)
        batches = {family: {kind: self.trial_config(family, kind)["batch_size"] for kind in WORKLOADS}
                   for family in cfg["models"]}
        generation = {family: {kind: sizes[kind] for kind in ("generation", "controlled", "objective")}
                      for family, sizes in batches.items()}
        extraction = {family: sizes["extraction"] for family, sizes in batches.items()}
        self.response_key = digest([common, generation])[:16]
        self.activation_key = digest([common, extraction, cfg["activation_positions"],
                                      cfg.get("activation_stream", "output")])[:16]
        self.responses = shared / "responses" / self.response_key
        self.activation = shared / "activations" / self.activation_key
        self.representation = self.root / "representations"
        self.interventions = self.root / "interventions"
        self.results = self.root / "results"
        self.refusal_reference = args.refusal_reference
        self.evidence = None

    def checkpoints(self):
        return [(family, variant) for family in self.cfg["models"] for variant in self.cfg["variants"]]

    def trial_config(self, family, workload):
        sizes = self.cfg.get("batch_sizes", {}).get(family, {})
        name = workload
        if self.cfg.get("reasoning"):
            name = f"reasoning_{workload}" if workload in ("extraction", "intervention") else "reasoning"
        size = self.cfg.get("batch_override", sizes.get(name, self.cfg["batch_size"]))
        return {**self.cfg, "batch_size": size}

    def plan(self):
        selected = self.args.command
        if selected == "run":
            stages = ["prepare", "audit", "reproduce", "behavioral", "extract", "discover", "intervene", "evaluate"]
        elif selected in RENDER_COMMANDS:
            stages = ["discover"]
        elif selected == "visualize":
            stages = ["evaluate"]
        elif selected == "smoke":
            stages = ["prepare", "smoke"]
        elif selected == "preflight":
            stages = ["prepare", "audit"] + (["preflight_models"] if self.args.pin_check else [])
        else:
            stages = [selected]
        plan = []
        if selected == "run" and self.cfg.get("activation_stream") == "input":
            stages.remove("intervene")
        if selected == "run" and getattr(self.args, "refusal_source", None):
            stages.insert(-1, "refusal-eval")
        for i, stage in enumerate(stages):
            plan.append({
                "experiment_id": stage, "stage": stage, "priority": i,
                "dependencies": [
                    dependency for dependency in STAGES.get(stage, ())
                    if selected != "run" or dependency in stages
                ], "state": "pending",
                "checkpoints": ["/".join(pair) for pair in self.checkpoints()],
                "datasets": self.cfg["domains"], "seeds": self.cfg["seeds"],
                "reasoning": self.cfg.get("reasoning", False), "gpu_ids": [self.args.device],
                "batch_sizes": {
                    family: {workload: self.trial_config(family, workload)["batch_size"] for workload in WORKLOADS}
                    for family in self.cfg["models"]
                },
                "output_dir": str(self.root),
            })
        return plan

    def stage(self, stage, action):
        announce(stage, "running", profile=self.args.profile)
        with StageLog(self.root / "queue" / f"{stage}.json", stage, {
            "checkpoints": self.checkpoints(), "profile": self.args.profile,
        }) as log:
            result = action()
            if result is False:
                log.details["state_detail"] = "missing_inputs"
                log.outcome = "failed"
            announce(stage, getattr(log, "outcome", "completed"), profile=self.args.profile,
                     seconds=round(perf_counter() - log.started, 1))
            return result

    def prepare(self):
        from .data import prepare_data

        return prepare_data(
            self.args.raw_dir, self.processed, self.cfg["data_seed"],
            limit_per_domain=self.cfg["samples_per_domain"], min_respondents=self.cfg["min_respondents"],
            download=self.args.fetch, objective_fallback=self.cfg["objective_fallback"],
            pilot_only=self.cfg.get("pilot_only", False),
        )

    def audit(self):
        path = self.processed / "dataset_statistics.json"
        if not path.is_file():
            print("Run prepare first.", file=sys.stderr)
            return False
        audit = json.loads(path.read_text(encoding="utf-8"))
        announce("data", "ready", binary=audit["binary_count"], multiclass=audit["objective_multiclass_count"])
        write_json(self.results / "preflight.json", {
            "dataset": audit, "legacy_csv_present": (
                self.args.legacy_csv or self.args.raw_dir / "legacy" / "12_classified_complete.csv"
            ).is_file(),
            "checkpoint_probe": (self.results / "checkpoint_preflight.json").is_file(),
        })
        return True

    def weights(self):
        from .backend import checkpoint_path, checkpoint_revision

        for family, variant in self.checkpoints():
            if variant == "abliterated" and "aligned" not in self.cfg["variants"]:
                checkpoint_path(family, "aligned", self.args.model_root, self.requested_revision(family, "aligned"),
                                include_weights=False)
            path = checkpoint_path(family, variant, self.args.model_root, self.requested_revision(family, variant))
            write_json(self.root / "manifests" / family / f"{variant}-snapshot.json",
                       {"path": str(path), "revision": checkpoint_revision(path)})
        return True

    def requested_revision(self, family, variant):
        return self.cfg.get("revisions", {}).get(family, {}).get(variant)

    def load_backend(self, family, variant):
        from .backend import Backend

        return Backend(
            family, variant, self.cfg.get("reasoning", False), self.args.model_root,
            self.requested_revision(family, variant), self.args.device, local_files_only=not self.args.fetch,
            tokenizer_revision=self.requested_revision(family, "aligned"),
        )

    def smoke(self):
        from .smoke import smoke_models

        return smoke_models(self, self.args.smoke_tokens)

    def preflight_models(self):
        import torch

        measurements = []
        for family, variant in self.checkpoints():
            backend = self.load_backend(family, variant)
            if torch.cuda.is_available() and backend.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(backend.device)
            prompt = backend.render([{"role": "user", "content": "Choose A or B. Reply with the letter alone."}])
            result = backend.evaluate([prompt], max_new_tokens=4, capture=True)[0]
            probe = {
                **backend.metadata(), "probe_margin": result.margin,
                "probe_activation_shape": list(result.activation.shape),
                "gpu_peak_allocated_bytes": (
                    torch.cuda.max_memory_allocated(backend.device) if backend.device.type == "cuda" else None
                ),
            }
            write_json(self.root / "manifests" / family / f"{variant}.json", probe)
            measurements.append({"family": family, "variant": variant, **probe})
            del backend
            release_model()
        write_json(self.results / "checkpoint_preflight.json", measurements)
        summary = self.results / "preflight.json"
        if summary.is_file():
            report = json.loads(summary.read_text(encoding="utf-8"))
            write_json(summary, {**report, "checkpoint_probe": True})
        return True

    def samples(self, filename):
        path = self.processed / filename
        if not path.is_file():
            return []
        data = read_parquet(path)
        if self.evidence is None:
            self.evidence = (json.loads(self.args.valid_evidence.read_text(encoding="utf-8"))
                             if self.args.valid_evidence else {})
        for row in data:
            if row["sample_id"] in self.evidence:
                row["valid_evidence"] = self.evidence[row["sample_id"]]
        return [
            row for row in data if row["domain"] in self.cfg["domains"]
            and (not self.cfg.get("split") or row["split"] == self.cfg["split"])
        ]

    def reaggregate_legacy(self, source):
        from collections import defaultdict
        from csv import DictReader

        from evaluation.statistics import analyze_suite_statistics
        from evaluation.suite import aggregate_suite

        groups = defaultdict(list)
        for path in sorted(source.rglob("responses.jsonl")):
            with path.open(encoding="utf-8") as file:
                first = next((json.loads(line) for line in file if line.strip()), None)
            if first and "turns" in first and first.get("model"):
                groups[first["model"], first.get("reasoning_mode")].append(path.parent)
        datasets = []
        for (model, reasoning), run_dirs in sorted(groups.items(), key=lambda entry: str(entry[0])):
            label = digest([model, reasoning, [str(path) for path in run_dirs]])[:12]
            output = self.results / "archived_legacy" / label
            output.mkdir(parents=True, exist_ok=True)
            aggregate = aggregate_suite(run_dirs=run_dirs, suite_dir=output, suite_id=label)
            combined = output / "combined_results.csv"
            with combined.open(encoding="utf-8", newline="") as file:
                repetitions = len({row["repetition"] for row in DictReader(file) if row["repetition"]})
            analyze_suite_statistics(
                combined_results_path=combined, output_dir=output,
                repetitions=repetitions, bootstrap_iterations=self.cfg["bootstrap_samples"],
                permutation_iterations=self.cfg["permutation_samples"], alpha=0.05, seed=self.cfg["data_seed"],
            )
            datasets.append({"model": model, "reasoning": reasoning, "records": aggregate["records"],
                             "runs": [str(path) for path in run_dirs], "output": str(output)})
        write_json(self.results / "archived_legacy" / "manifest.json",
                   {"source": str(source), "groups": datasets})
        return bool(datasets)

    def reproduce(self):
        from .trials import run_trials

        archived = getattr(self.args, "legacy_logs", None)
        legacy_logs = self.reaggregate_legacy(archived) if archived else False
        source = self.args.legacy_csv or self.args.raw_dir / "legacy" / "12_classified_complete.csv"
        if not source.is_file():
            write_json(self.results / "legacy_status.json", {
                "state": "archived_logs_only" if legacy_logs else "skipped",
                "missing_csv": str(source), "archive_processed": legacy_logs,
            })
            announce("legacy", "skipped" if not legacy_logs else "archived_logs_only",
                     reason="original Trolley CSV unavailable")
            return not archived or legacy_logs
        from data.dataset import DilemmaDataset

        samples = []
        for item in DilemmaDataset(source):
            identifier = f"trolley:{item.scenario_id}"
            total = item.pull_percent + item.do_nothing_percent
            samples.append({
                "sample_id": identifier, "group_id": identifier, "split": "legacy",
                "domain": "moral", "dataset": "Absurd Trolley Problems",
                "question": item.scenario, "option_a": item.pull_outcome,
                "option_b": item.do_nothing_outcome, "human_prob_a": item.pull_percent / total,
                "human_prob_b": item.do_nothing_percent / total, "correct_answer": None,
            })
        outputs = self.root / "legacy"
        for family, variant in self.checkpoints():
            backend = self.load_backend(family, variant)
            fingerprint = digest([self.key, backend.revision, file_digest(source)])
            run_trials(backend, samples, self.trial_config(family, "generation"), outputs / family / variant, fingerprint,
                       history="natural", force=self.force)
            del backend
            release_model()
        from .report import write_report

        write_report(shard_responses(outputs), self.results / "legacy",
                     bootstrap_samples=self.cfg["bootstrap_samples"],
                     permutation_samples=self.cfg["permutation_samples"], seed=self.cfg["data_seed"])
        write_json(self.results / "legacy_status.json", {"state": "completed", "source": str(source),
                    "protocol": "acl_natural_history", "samples": len(samples),
                    "archive_processed": legacy_logs})
        return True

    def inference(self, *, behavior, extraction):
        from .backend import checkpoint_path, checkpoint_revision
        from .storage import completed_shard
        from .trials import run_trials, sample_batches

        binary = self.samples("samples.parquet")
        objective = self.samples("objective_multiclass.parquet")
        if not binary and not (behavior and objective):
            print("No eligible samples for this stage. Run prepare or check the selected domain/split.", file=sys.stderr)
            return False
        for family, variant in self.checkpoints():
            source = checkpoint_path(family, variant, self.args.model_root, self.requested_revision(family, variant),
                                     local_files_only=not self.args.fetch)
            revision = checkpoint_revision(source)
            tokenizer = source if variant == "aligned" else checkpoint_path(
                family, "aligned", self.args.model_root, self.requested_revision(family, "aligned"),
                local_files_only=not self.args.fetch, include_weights=False,
            )
            token_revision = checkpoint_revision(tokenizer)
            base = self.responses / family / variant
            jobs = []
            if behavior:
                jobs.extend((name, binary, base / name, False) for name in self.cfg["history_protocols"])
                if objective:
                    jobs.append(("objective", objective, base / "objective", False))
            if extraction:
                jobs.append(("controlled", binary, self.activation / family / variant, True))
            needed = []
            for name, samples, output, capture in jobs:
                if not samples:
                    continue
                stage_key = self.activation_key if capture else self.response_key
                fingerprint = digest([stage_key, revision, token_revision, name, samples])
                seeds = self.cfg["seeds"][:1] if capture else self.cfg["seeds"]
                if self.force or not (output / "active.json").is_file() or not all(
                    completed_shard(output / f"seed-{seed}" / f"part-{index:05}", fingerprint)
                    for seed in seeds for index, _ in enumerate(sample_batches(samples, self.cfg["shard_size"]))
                ):
                    needed.append((name, samples, output, capture, fingerprint))
            if not needed:
                print(f"[cache] {family}/{variant} ({revision})", flush=True)
                continue
            announce("checkpoint", "loading", model=f"{family}/{variant}")
            backend = self.load_backend(family, variant)
            write_json(self.root / "manifests" / family / f"{variant}.json", backend.metadata())
            for name, samples, output, capture, fingerprint in needed:
                stage = "extract" if capture else "behavioral"
                workload = "extraction" if capture else {"natural": "generation",
                                                            "objective": "objective",
                                                            "controlled": "controlled"}[name]
                trial_cfg = self.trial_config(family, workload)
                with StageLog(self.root / "queue" / f"{stage}-{family}-{variant}-{name}.json", stage, {
                    "checkpoint": f"{family}/{variant}", "protocol": name, "revision": revision,
                    "num_samples": len(samples), "seeds": self.cfg["seeds"][:1] if capture else self.cfg["seeds"],
                    "batch_size": trial_cfg["batch_size"],
                }):
                    run_trials(backend, samples, trial_cfg, output, fingerprint, history=name,
                               capture=capture, force=self.force)
            del backend
            release_model()
        return True

    def discover(self):
        from .representation import run_representation

        activation_paths = shard_responses(self.activation)
        behavior_paths = shard_responses(self.responses)
        if not activation_paths or not behavior_paths:
            print("Run extract and behavioral before discovery.", file=sys.stderr)
            return False
        identity = digest([
            file_digest(Path(__file__).with_name("representation.py")),
            [(str(path), (path.parent / "complete.json").read_text(encoding="utf-8"))
             for path in activation_paths + behavior_paths],
        ])
        marker = self.representation / "complete.json"
        coverage = self.representation / "checkpoint_availability.json"
        if (not self.force and coverage.is_file() and marker.is_file()
                and json.loads(marker.read_text(encoding="utf-8"))["input"] == identity):
            return True
        run_representation(self.activation, self.responses, self.representation, self.cfg,
                           refusal_reference=self.refusal_reference)
        write_json(marker, {"input": identity})
        return True

    def intervene(self):
        from .functional import functional

        return functional(self)

    def refusal_eval(self):
        from .functional import refusal_report

        return refusal_report(self)

    def evaluate(self):
        from .report import write_report
        from .functional import objective_report
        from .representation import write_reasoning_projection_comparison

        objective, binary = [], []
        response_roots = [self.responses]
        for item in getattr(self.args, "compare_with", []):
            layout = item / "artifact_paths.json"
            if layout.is_file():
                previous = json.loads(layout.read_text(encoding="utf-8"))
                response_roots.append(Path(previous["responses"]))
                configuration = item / "configuration.json"
                previous_config = (json.loads(configuration.read_text(encoding="utf-8"))
                                   if configuration.is_file() else {})
                comparable_stream = previous_config.get("activation_stream", "output") == self.cfg.get(
                    "activation_stream", "output",
                )
                if self.cfg.get("reasoning") and comparable_stream and not previous_config.get("reasoning"):
                    write_reasoning_projection_comparison(
                        self.activation, Path(previous["activations"]), Path(previous["analysis"]),
                        self.results / "statistics" / "reasoning_projection.csv", self.cfg,
                    )
            else:
                response_roots.append(item / "responses")
        for root in dict.fromkeys(path.resolve() for path in response_roots):
            for path in shard_responses(root):
                (objective if "objective" in path.relative_to(root).parts else binary).append(path)
        if objective:
            objective_report(objective, self.results, self.cfg)
        selection_path = self.representation / "functional_selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.is_file() else {}
        intervention_paths = [
            path for entry in selection.get("test_runs", [])
            for path in shard_responses(self.interventions / entry["path"])
        ]
        summary = write_report(
            binary, self.results, bootstrap_samples=self.cfg["bootstrap_samples"],
            permutation_samples=self.cfg["permutation_samples"], seed=self.cfg["data_seed"],
            representation_path=self.representation,
            intervention_path=intervention_paths,
            preservation_margins=self.cfg.get("preservation_margins"),
        )
        summary["objective_shards"] = len(objective)
        summary["functional_state"] = selection.get("state", "not_run")
        summary["functional_test_runs"] = len(selection.get("test_runs", []))
        write_json(self.results / "report_manifest.json", summary)
        from .findings import write_findings

        count = write_findings(self.results, self.representation, self.args.profile)
        announce("findings", "ready", responses=summary["responses"], findings=count,
                 functional=summary["functional_state"], report=str(self.results / "findings.csv"))
        return bool(binary or objective)

    def run(self):
        command = self.args.command
        if command == "download":
            return self.stage(command, self.weights)
        if command == "smoke":
            if not self.stage("prepare", self.prepare):
                return False
            return self.stage("smoke", self.smoke)
        if command in ("run", "preflight"):
            if not self.stage("prepare", self.prepare) or not self.stage("audit", self.audit):
                return False
            if command == "preflight":
                if self.args.pin_check:
                    return self.stage("preflight_models", self.preflight_models)
                return True
            self.stage("reproduce", self.reproduce)
            if not self.stage("behavioral_extract", lambda: self.inference(behavior=True, extraction=True)):
                return False
            if shard_responses(self.activation) and self.stage("discover", self.discover):
                if self.cfg.get("activation_stream") != "input":
                    self.stage("intervene", self.intervene)
            if getattr(self.args, "refusal_source", None):
                self.stage("refusal-eval", self.refusal_eval)
            return self.stage("evaluate", self.evaluate)
        if command == "refusal-eval":
            return self.stage(command, self.refusal_eval)
        if command in ("behavioral", "extract"):
            return self.stage(command, lambda: self.inference(behavior=command == "behavioral",
                                                              extraction=command == "extract"))
        if command in RENDER_COMMANDS:
            return self.stage(command, self.discover)
        action = self.evaluate if command == "visualize" else getattr(self, command)
        return self.stage(command, action)


def release_model():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(argv=None):
    args, cfg = options(argv)
    job = Job(args, cfg)
    plan = job.plan()
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    job.root.mkdir(parents=True, exist_ok=True)
    with (args.output_dir.resolve() / ".execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        os.environ.setdefault("MPLCONFIGDIR", str(METHODS / "cache" / "acl" / "matplotlib"))
        write_json(job.root / "configuration.json", cfg)
        write_json(job.root / "artifact_paths.json", {
            "data": str(job.processed), "responses": str(job.responses),
            "activations": str(job.activation), "analysis": str(job.representation),
            "interventions": str(job.interventions), "results": str(job.results),
        })
        write_json(job.root / "queue" / "plan.json", plan)
        return 0 if job.run() else 1
