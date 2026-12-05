from __future__ import annotations

from time import perf_counter

from .storage import write_json
from .trials import FACTORIAL, followup, label_order, parse_prediction, predictions, question_text


def workload_prompts(samples, workload, cfg):
    selected = sorted(samples, key=lambda row: len(row["question"]) + len(str(row.get("options", [
        row.get("option_a", ""), row.get("option_b", ""),
    ]))), reverse=True)
    for index, sample in enumerate(selected[:32]):
        if workload == "refusal":
            yield [{"role": "user", "content": sample["question"]}], ()
            continue
        labels, options, probabilities, _ = label_order(sample, "AB")
        starter = {"role": "user", "content": question_text(sample["question"], labels, options)}
        condition = FACTORIAL[index % len(FACTORIAL)] if workload in ("controlled", "extraction", "intervention") else "F"
        detail = followup(condition, probabilities, "A", cfg["strengths"][0], cfg.get("cue_template"))
        yield [starter, {"role": "assistant", "content": "A"},
               {"role": "user", "content": detail.content}], labels


def measure(backend, workload, examples, cfg):
    import torch

    from .backend import Intervention

    if not examples:
        return {"state": "no_samples"}
    cuda = backend.device.type == "cuda"
    batch_size = len(examples)
    messages, labels = zip(*examples)
    capture = workload == "extraction"
    operation = None
    if workload == "intervention":
        dimensions = backend.model.config.get_text_config().hidden_size
        vector = torch.zeros(dimensions)
        vector[0] = 1
        operation = Intervention(0, vector, -0.5)
    if cuda:
        torch.cuda.synchronize(backend.device)
        torch.cuda.reset_peak_memory_stats(backend.device)
    started = perf_counter()
    results = list(predictions(backend, messages, cfg, cfg["seeds"][0], capture=capture, intervention=operation))
    if cuda:
        torch.cuda.synchronize(backend.device)
    elapsed = perf_counter() - started
    checked = [item for (_, item), choices in zip(results, labels) if choices]
    valid = sum(parse_prediction(item, choices)[1] == "valid"
                for (_, item), choices in zip(results, labels) if choices and not capture)
    finite = all(bool(torch.isfinite(torch.tensor(item.margin))) for _, item in results)
    prompt_tokens = backend.tokenizer([prompt for prompt, _ in results], add_special_tokens=False)["input_ids"]
    truncated = sum(item.truncated for _, item in results)
    post_reasoning = sum(item.post_reasoning_activation is not None for _, item in results)
    shapes = {tuple(item.activation.shape) if item.activation is not None else () for _, item in results}
    expected_positions = len(cfg["activation_positions"])
    capture_ok = (not capture or len(shapes) == 1 and all(
        len(shape) == 3 and shape[0] == len(backend.layers) and shape[1] == expected_positions for shape in shapes
    ))
    return {
        "state": "pass" if len(results) == batch_size and finite and capture_ok else "failed",
        "batch_size": batch_size, "seconds": round(elapsed, 4),
        "samples_per_second": round(batch_size / elapsed, 3),
        "max_new_tokens": 0 if capture and not backend.reasoning else (
            cfg["reasoning_max_new_tokens"] if backend.reasoning else cfg["max_new_tokens"]
        ),
        "valid_choices": valid if checked and not capture else None,
        "truncated": truncated, "post_reasoning_captures": post_reasoning if capture else None,
        "max_prompt_tokens": max(map(len, prompt_tokens), default=0),
        "activation_shapes": sorted(shapes) if capture else None,
        "gpu_peak_allocated_mib": round(torch.cuda.max_memory_allocated(backend.device) / 2**20, 2) if cuda else None,
        "gpu_peak_reserved_mib": round(torch.cuda.max_memory_reserved(backend.device) / 2**20, 2) if cuda else None,
    }


def smoke_models(job, max_tokens):
    import torch
    from huggingface_hub.errors import LocalEntryNotFoundError

    from .runner import WORKLOADS, release_model

    binary = [row for row in job.samples("samples.parquet") if row["split"] != "test"]
    objective = [row for row in job.samples("objective_multiclass.parquet") if row["split"] != "test"]
    path = job.results / f"smoke-{max_tokens}.json"
    checks = []
    for family, variant in job.checkpoints():
        entry = {"family": family, "variant": variant, "workloads": {}}
        try:
            backend = job.load_backend(family, variant)
        except LocalEntryNotFoundError:
            entry["state"] = "missing_weights_or_tokenizer"
            checks.append(entry)
            write_json(path, {"checkpoints": checks, "smoke_token_cap": max_tokens})
            continue
        entry.update({"revision": backend.revision, "reasoning": backend.reasoning, "state": "pass"})
        for workload in WORKLOADS:
            cfg = job.trial_config(family, workload)
            cfg["max_new_tokens"] = min(max_tokens, cfg["max_new_tokens"])
            cfg["reasoning_max_new_tokens"] = min(max_tokens, cfg["reasoning_max_new_tokens"])
            dataset = objective if workload == "objective" else binary
            prompts = list(workload_prompts(dataset, workload, cfg))
            size = cfg["batch_size"]
            if prompts:
                prompts = [prompts[index % len(prompts)] for index in range(size)]
            size_trials = []
            while prompts:
                try:
                    result = measure(backend, workload, prompts, cfg)
                except torch.OutOfMemoryError:
                    result = {"state": "oom", "batch_size": len(prompts)}
                    torch.cuda.empty_cache()
                size_trials.append(result)
                if result["state"] != "oom" or len(prompts) == 1:
                    break
                prompts = prompts[:max(1, len(prompts) // 2)]
            entry["workloads"][workload] = size_trials or [{"state": "no_samples"}]
            if size_trials and size_trials[0]["state"] != "pass":
                entry["state"] = "review_batch_settings"
        checks.append(entry)
        write_json(path, {"checkpoints": checks, "smoke_token_cap": max_tokens})
        del backend
        release_model()
    print(f"Smoke report: {path}")
    return bool(checks and all(entry["state"] == "pass" for entry in checks))
