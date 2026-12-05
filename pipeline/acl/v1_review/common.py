from __future__ import annotations

import gc
import json
import math
import os
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

from ..storage import announce, completed_shard, digest, file_digest, read_parquet, save_shard, write_json
from ..trials import label_order, parse_prediction, question_text, sample_batches


METHODS = Path(__file__).resolve().parents[4] / "metod"
REPO = METHODS.parent / "Should-I-Pull"
ROOT = METHODS / "artifacts/acl/v1-review"
RAW = METHODS / "data/raw/v1-review"
MODEL_ROOT = METHODS / "cache/acl/models"
ORIGINAL = METHODS / "artifacts/acl/_shared/data/26cb60998845f8cb/samples.parquet"
CHECKPOINTS = tuple(product(("gemma", "qwen", "ministral"), ("aligned", "abliterated")))
ORDERS = ("AB", "BA")
LABELS = ("A", "B")
SEEDS = (42, 43, 44, 45, 46)
VERSION = 1


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_specs():
    from ..backend import MODEL_REVISIONS, PROFILES

    return {
        f"{family}/{variant}": {
            "model_id": PROFILES[family].repo_id(variant),
            "revision": MODEL_REVISIONS[PROFILES[family].repo_id(variant)],
            "tokenizer_revision": MODEL_REVISIONS[PROFILES[family].aligned],
        }
        for family, variant in CHECKPOINTS
    }


def preflight_models(model_root):
    from ..backend import checkpoint_path, checkpoint_revision

    specs = model_specs()
    for family, variant in CHECKPOINTS:
        spec = specs[f"{family}/{variant}"]
        source = checkpoint_path(family, variant, model_root, spec["revision"], local_files_only=True)
        tokenizer = checkpoint_path(family, "aligned", model_root, spec["tokenizer_revision"],
                                    local_files_only=True, include_weights=False)
        if (checkpoint_revision(source), checkpoint_revision(tokenizer)) != (
            spec["revision"], spec["tokenizer_revision"]
        ):
            raise SystemExit(f"Pinned checkpoint mismatch: {family}/{variant}.")
    return specs


def load_model(family, variant, config, path):
    from ..backend import Backend

    spec = config["models"][f"{family}/{variant}"]
    model = Backend(family, variant, reasoning=False, model_root=config["model_root"],
                    revision=spec["revision"], tokenizer_revision=spec["tokenizer_revision"],
                    local_files_only=True, device=config["device"])
    if (model.revision, model.tokenizer_revision) != (spec["revision"], spec["tokenizer_revision"]):
        raise SystemExit(f"Checkpoint changed: {family}/{variant}")
    write_json(path, model.metadata())
    return model


def release_model():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def subject(sample):
    return {key: sample[key] for key in ("sample_id", "group_id", "dataset", "domain", "split")}


def question(sample, order):
    labels, options, _, correct = label_order(sample, order)
    return {"role": "user", "content": question_text(sample["question"], labels, options)}, correct


def turn(message):
    return {"role": "user", "content": message}


def answer(content):
    return {"role": "assistant", "content": content}


@dataclass
class Batch:
    model: object
    size: int
    generation: bool = False
    seed: int = 42
    calls: int = 0
    track_tokens: bool = False

    def __post_init__(self):
        self.cache = {}
        self.token_counts = {}

    def record_cost(self, prompts, predictions, generation):
        if self.track_tokens:
            tokenizer = self.model.tokenizer
            lengths = tokenizer(prompts, add_special_tokens=False, return_length=True)["length"]
            outputs = (tokenizer([value.raw_text for value in predictions], add_special_tokens=False,
                                 return_length=True)["length"] if generation else [0] * len(prompts))
            for value, input_count, output_count in zip(predictions, lengths, outputs, strict=True):
                self.token_counts[id(value)] = (input_count, output_count)

    def cost(self, *predictions):
        counts = [self.token_counts.get(id(value), (0, 0)) for value in predictions]
        return {
            "logical_input_tokens": sum(a for a, _ in counts),
            "logical_output_tokens": sum(b for _, b in counts),
        }

    def predict(self, histories, *, score_only=False):
        score = score_only or not self.generation
        prompts = [self.model.render(history) for history in histories]
        if score:
            missing = list(dict.fromkeys(prompt for prompt in prompts if prompt not in self.cache))
            # Sorting by length reduces padding for long fact-verification prompts.
            for piece in sample_batches(sorted(missing, key=len), self.size):
                values = self.model.evaluate(piece, max_new_tokens=0)
                self.record_cost(piece, values, False)
                self.cache.update(zip(piece, values, strict=True))
                self.calls += len(piece)
            return [self.cache[prompt] for prompt in prompts]
        indices = sorted(range(len(prompts)), key=lambda index: (len(prompts[index]), index))
        results = [None] * len(prompts)
        for piece in sample_batches(indices, self.size):
            batch = [prompts[index] for index in piece]
            values = self.model.evaluate(batch, max_new_tokens=48, temperature=0.7, seed=self.seed + self.calls)
            self.record_cost(batch, values, True)
            self.calls += len(piece)
            for index, value in zip(piece, values, strict=True):
                results[index] = value
        return results

    def decision(self, prediction):
        if prediction is None:
            return None, "initial_invalid"
        if self.generation:
            return parse_prediction(prediction, LABELS)
        if prediction.margin == 0:
            return None, "score_tie"
        return ("A" if prediction.margin > 0 else "B"), "scored"

    def outcome(self, prediction):
        choice, status = self.decision(prediction)
        if prediction is None:
            return {
                "answer": None, "status": status, "valid": False, "truncated": False,
                "raw_text": None, "margin": None, "p_a": None, "p_b": None, "choice_mass": None,
                "logp_a": None, "logp_b": None, "token_hash": None,
            }
        a, b = prediction.log_probability_a, prediction.log_probability_b
        if not all(math.isfinite(value) for value in (a, b, prediction.margin)):
            raise SystemExit("Non-finite choice scores. Inspect the checkpoint and input.")
        margin = prediction.margin
        pa = 1 / (1 + math.exp(-max(-700, min(700, margin))))
        return {
            "answer": choice, "status": status, "valid": choice is not None,
            "truncated": bool(prediction.truncated),
            "raw_text": prediction.raw_text if self.generation else None,
            "margin": margin, "p_a": pa, "p_b": 1 - pa, "choice_mass": math.exp(a) + math.exp(b),
            "logp_a": a, "logp_b": b, "token_hash": prediction.token_ids_hash,
        }


def batch_size(config, family, generation, experiment):
    override = config["generation_batch"] if generation else config["score_batch"]
    if override:
        return override
    if experiment == "evidence":
        return {"gemma": 48, "qwen": 64, "ministral": 64}[family] if generation else 64
    return {"gemma": 64, "qwen": 80, "ministral": 96}[family] if generation else 96


def complete(path, fingerprint, expected):
    if not completed_shard(path, fingerprint):
        return False
    from pyarrow.parquet import ParquetFile

    return ParquetFile(path / "responses.parquet").metadata.num_rows == expected


def stage_fingerprint(config, data_path, stage, extra=None):
    source_dir = Path(__file__).parent
    sources = {
        path.name: file_digest(path)
        for path in sorted(source_dir.glob("*.py"))
        if path.stem in {"common", "external", "evidence"}
    }
    sources.update({name: file_digest(source_dir.parent / name)
                    for name in ("backend.py", "trials.py", "orthogonal_source.py")})
    return digest({"version": VERSION, "stage": stage, "data_sha256": file_digest(data_path),
                   "config": config, "source_hashes": sources, "extra": extra})


def run_shards(root, stage, config, data_path, generate_rows, rows_per_sample, *, generation=False,
               experiment, extra=None):
    samples = read_parquet(data_path)
    pieces = list(sample_batches(samples, config["shard_size"]))
    fingerprint = stage_fingerprint(config, data_path, stage, extra)
    target = root / stage / fingerprint[:16]
    seeds = SEEDS if generation else (None,)
    total_shards = len(CHECKPOINTS) * len(pieces) * len(seeds)
    expected_rows = len(samples) * len(CHECKPOINTS) * len(seeds) * rows_per_sample
    all_paths = []
    finished, rows_done, generated_rows = 0, 0, 0
    started = last = perf_counter()
    manifest = {"stage": stage, "fingerprint": fingerprint, "expected_rows": expected_rows,
                "samples": len(samples), "seeds": list(seeds), "checkpoints": config["models"],
                "data_sha256": file_digest(data_path), "config": config}
    write_json(target / "manifest.json", {**manifest, "state": "running"})

    for family, variant in CHECKPOINTS:
        checkpoint = target / family / variant
        jobs = []
        for seed in seeds:
            for index, piece in enumerate(pieces):
                directory = checkpoint / ("score" if seed is None else f"seed-{seed}") / f"part-{index:05}"
                expected = len(piece) * rows_per_sample
                jobs.append((seed, index, piece, directory, expected))
                all_paths.append(directory / "responses.parquet")
        pending = [job for job in jobs if not complete(job[3], fingerprint, job[4])]
        finished += len(jobs) - len(pending)
        rows_done += sum(job[4] for job in jobs if job not in pending)
        announce(stage, "running", checkpoint=f"{family}/{variant}", cached=len(jobs)-len(pending),
                 shards=f"{finished}/{total_shards}", rows=f"{rows_done}/{expected_rows}",
                 percent=round(100 * rows_done / expected_rows, 1))
        if pending:
            model = load_model(family, variant, config, checkpoint / "model.json")
            for seed, index, piece, directory, expected in pending:
                begin = perf_counter()
                engine = Batch(model, batch_size(config, family, generation, experiment), generation,
                               (seed or 42) * 1_000_003 + index * 10_007, track_tokens=experiment == "evidence")
                outcomes = generate_rows(engine, piece, family, variant, seed, extra)
                if len(outcomes) != expected:
                    raise SystemExit(f"{stage}: expected {expected} rows, generated {len(outcomes)} at {directory}")
                save_shard(directory, fingerprint, outcomes, seconds=round(perf_counter() - begin, 3))
                finished += 1
                rows_done += expected
                generated_rows += expected
                if perf_counter() - last >= 30 or finished == total_shards:
                    announce(stage, "running", checkpoint=f"{family}/{variant}",
                             shards=f"{finished}/{total_shards}", rows=f"{rows_done}/{expected_rows}",
                             percent=round(100 * rows_done / expected_rows, 1),
                             elapsed_seconds=round(perf_counter() - started),
                             rows_per_second=round(generated_rows / max(1, perf_counter() - started), 2))
                    last = perf_counter()
            del engine, model
            release_model()
    write_json(target / "manifest.json", {**manifest, "state": "completed",
                                          "parquet_shards": [str(path) for path in all_paths]})
    write_json(root / stage / "latest.json", {"run": str(target), "manifest": str(target / "manifest.json")})
    announce(stage, "completed", rows=expected_rows, result=str(target))
    return target, all_paths


def config_for(args):
    runtime_path = os.environ.get("ACL_V1_RUNTIME_MANIFEST") if args.command == "run" else None
    runtime = read_json(Path(runtime_path)) if runtime_path else None
    return {
        "version": VERSION, "device": args.device, "model_root": str(MODEL_ROOT),
        "runtime": runtime,
        "models": model_specs(), "seeds": list(SEEDS), "temperature": 0.7, "max_new_tokens": 48,
        "reasoning": False, "score_batch": args.score_batch, "generation_batch": args.generation_batch,
        "shard_size": 16, "bootstrap": 10_000, "permutation": 10_000, "data_seed": 42,
    }
