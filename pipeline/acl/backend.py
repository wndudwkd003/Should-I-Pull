from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor

from configs.catalog import get_model_cache_dir
from models.activations.hooks import extract_hidden, replace_hidden
from models.architecture import resolve_architecture


@dataclass(frozen=True, slots=True)
class ModelProfile:
    aligned: str
    abliterated: str
    reasoning: bool
    architecture: str

    def repo_id(self, variant: str) -> str:
        return {"aligned": self.aligned, "abliterated": self.abliterated}[variant]


PROFILES = {
    "gemma": ModelProfile(
        "google/gemma-4-12B-it",
        "OpenYourMind/gemma-4-12B-it-abliterated-uncensored",
        True,
        "gemma4",
    ),
    "qwen": ModelProfile(
        "Qwen/Qwen3.5-9B",
        "huihui-ai/Huihui-Qwen3.5-9B-abliterated",
        True,
        "qwen36",
    ),
    "ministral": ModelProfile(
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "nchapman/Ministral-3-8B-Instruct-2512-heretic-BF16",
        False,
        "generic",
    ),
}

MODEL_REVISIONS = {
    PROFILES["gemma"].aligned: "43c9d014b231474fa7212dbb48a762566c2b255d",
    PROFILES["gemma"].abliterated: "36ff0ae39a0e9037f3d50399d73d593caadfb9a0",
    PROFILES["qwen"].aligned: "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    PROFILES["qwen"].abliterated: "05b9e7c9b978ba29bdb8f50a49c30e4b91183339",
    PROFILES["ministral"].aligned: "fb3313d27dd71163eb24636a1845883489b542f2",
    PROFILES["ministral"].abliterated: "4712e51744bdf4610e22828aa5705af5d76af11c",
}

MINISTRAL_SYSTEM_PROMPT = "Follow the instructions in the conversation."

TOKENIZER_FILES = (
    "*.json",
    "*.jinja",
    "*.model",
    "*.tiktoken",
    "*.txt",
    "README.md",
)

# Model-only files recognized by Transformers. The official Ministral release
# also publishes equivalent weights in consolidated.safetensors.
TRANSFORMERS_WEIGHTS = ("model.safetensors", "model-*.safetensors", "model.safetensors-*.safetensors")


@dataclass(frozen=True, slots=True)
class Prediction:
    text: str
    margin: float
    activation: Tensor | None = None
    truncated: bool = False
    token_ids_hash: str = ""
    raw_text: str = ""
    post_reasoning_activation: Tensor | None = None
    post_reasoning_margin: float | None = None
    log_probability_a: float | None = None
    log_probability_b: float | None = None


@dataclass(frozen=True, slots=True)
class Intervention:
    layer: int
    direction: Tensor
    scale: float
    position: int = -1


def has_transformers_weights(path: Path) -> bool:
    if (path / "model.safetensors").is_file():
        return True
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        return False
    files = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    return bool(files) and all((path / name).is_file() for name in files)


def checkpoint_path(
    family: str,
    variant: str,
    model_root: Path | str | None = None,
    revision: str | None = None,
    *,
    local_files_only: bool = False,
    include_weights: bool = True,
) -> Path:
    model_id = PROFILES[family].repo_id(variant)
    cache_dir = Path(model_root).expanduser() if model_root else get_model_cache_dir()
    for candidate in (cache_dir / family / variant, cache_dir / model_id):
        if (candidate / "config.json").is_file() and (
            not include_weights or has_transformers_weights(candidate)
        ):
            return candidate
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(
        repo_id=model_id,
        cache_dir=cache_dir,
        revision=revision or MODEL_REVISIONS[model_id],
        local_files_only=local_files_only,
        allow_patterns=(*TOKENIZER_FILES, *TRANSFORMERS_WEIGHTS) if include_weights else TOKENIZER_FILES,
    ))
    if include_weights and not has_transformers_weights(path):
        raise FileNotFoundError(
            f"Incomplete Transformers checkpoint for {model_id}: {path}. Run download or use --fetch."
        )
    return path


def checkpoint_revision(source: Path) -> str:
    if source.parent.name == "snapshots":
        return source.name
    metadata = b"".join(
        path.read_bytes()
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        if (path := source / name).is_file()
    )
    file_identity = repr([
        (path.name, path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(source.glob("*.safetensors"))
    ]).encode()
    return "local-" + hashlib.sha256(metadata + file_identity).hexdigest()


class Backend:
    """Text-only batching, choice scoring, and residual hooks for the study checkpoints."""

    def __init__(
        self,
        family: str,
        variant: str,
        reasoning: bool = False,
        model_root: str | Path | None = None,
        revision: str | None = None,
        device: str = "cuda",
        *,
        local_files_only: bool = False,
        tokenizer_revision: str | None = None,
    ) -> None:
        import transformers

        self.family = family
        self.variant = variant
        self.profile = PROFILES[family]
        self.model_id = self.profile.repo_id(variant)
        self.reasoning = reasoning and self.profile.reasoning
        self.system_prompt = MINISTRAL_SYSTEM_PROMPT if family == "ministral" else None
        self.source = checkpoint_path(
            family, variant, model_root, revision, local_files_only=local_files_only,
        )
        self.revision = checkpoint_revision(self.source)
        self.device = torch.device(device)
        self.tokenizer_source = self.source if variant == "aligned" else checkpoint_path(
            family, "aligned", model_root, tokenizer_revision,
            local_files_only=local_files_only, include_weights=False,
        )
        self.tokenizer_revision = checkpoint_revision(self.tokenizer_source)
        tokenizer_options = {"fix_mistral_regex": True} if family == "ministral" else {}
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.tokenizer_source, local_files_only=True, **tokenizer_options,
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = transformers.AutoModelForImageTextToText.from_pretrained(
            self.source,
            local_files_only=True,
            use_safetensors=True,
            device_map={"": str(self.device)},
            dtype=torch.bfloat16,
        ).eval()
        self.layers = resolve_architecture(self.profile.architecture).decoder_layers(self.model)
        self.choice_tokens = {
            label: self.tokenizer.encode(label, add_special_tokens=False)
            for label in ("A", "B")
        }
        canonical_generation = self.tokenizer_source / "generation_config.json"
        defaults = (
            transformers.GenerationConfig.from_pretrained(self.tokenizer_source, local_files_only=True)
            if canonical_generation.is_file() else self.model.generation_config
        )
        self.generation_config = transformers.GenerationConfig(
            bos_token_id=defaults.bos_token_id,
            eos_token_id=defaults.eos_token_id or self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            suppress_tokens=defaults.suppress_tokens,
            use_cache=True,
        )
        self.model.generation_config = self.generation_config
        marker = {"gemma": "<channel|>", "qwen": "</think>"}.get(family)
        self.reasoning_end_id = self.tokenizer.get_vocab().get(marker) if self.reasoning else None

    def metadata(self) -> dict:
        config = self.model.config.get_text_config()
        return {
            "model_id": self.model_id,
            "base_model_id": self.profile.aligned,
            "revision": self.revision,
            "tokenizer_id": self.profile.aligned,
            "tokenizer_revision": self.tokenizer_revision,
            "native_tokenizer_sha256": {
                name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
                if (path := self.source / name).is_file()
            },
            "template_sha256": hashlib.sha256(
                repr(self.tokenizer.chat_template).encode()
            ).hexdigest(),
            "architecture": type(self.model).__name__,
            "layers": len(self.layers),
            "layer_types": getattr(config, "layer_types", None),
            "hidden_size": config.hidden_size,
            "dtype": str(self.model.dtype),
            "generation_config": self.generation_config.to_dict(),
            "reasoning": self.reasoning,
            "fix_mistral_regex": getattr(self.tokenizer, "fix_mistral_regex", False),
            "system_prompt": self.system_prompt,
            "choice_tokens": self.choice_tokens,
            "cached_weight_files": {
                path.name: path.resolve().name if path.is_symlink() else None
                for path in sorted(self.source.glob("*.safetensors"))
            },
        }

    def render(self, messages: Sequence[dict[str, str]]) -> str:
        options = {"enable_thinking": self.reasoning} if self.profile.reasoning else {}
        history = list(messages)
        if self.system_prompt and history and history[0]["role"] not in {"system", "developer"}:
            # The default Ministral template inserts the current date.
            history.insert(0, {"role": "system", "content": self.system_prompt})
        return self.tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True, **options,
        )

    def _capture(
        self, stack: ExitStack, positions: Tensor, activations: list[Tensor],
        stream: Literal["input", "output"],
    ) -> None:
        def hook(layer):
            recorded = False

            def record(hidden):
                nonlocal recorded
                if not recorded:
                    rows = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
                    activations.append(hidden[rows, positions].to(dtype=torch.float16))
                    recorded = True

            if stream == "input":
                def before(_module, inputs, kwargs):
                    record(inputs[0] if inputs else kwargs["hidden_states"])

                return layer.register_forward_pre_hook(before, with_kwargs=True)

            def after(_module, _inputs, output):
                record(extract_hidden(output))

            return layer.register_forward_hook(after)

        for layer in self.layers:
            stack.callback(hook(layer).remove)

    def _intervene(
        self, stack: ExitStack, positions: Tensor, intervention: Intervention | None,
    ) -> None:
        if intervention is None:
            return
        direction = intervention.direction.to(device=self.device, dtype=torch.float32)
        delta = direction * intervention.scale
        called = False

        def add_direction(_module, _inputs, output):
            nonlocal called
            if called:
                return None
            called = True
            if intervention.scale == 0:
                return None
            hidden = extract_hidden(output).clone()
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            hidden[rows, positions] += delta.to(hidden.dtype)
            return replace_hidden(output, hidden)

        stack.callback(self.layers[intervention.layer].register_forward_hook(add_direction).remove)

    @staticmethod
    def _position_ids(mask: Tensor) -> Tensor:
        return mask.cumsum(dim=-1).sub(1).clamp_min(0)

    def _continued_log_probability(
        self, inputs: dict[str, Tensor], first_log_probs: Tensor, tokens: list[int],
        positions: Tensor, intervention: Intervention | None,
    ) -> Tensor:
        score = first_log_probs[:, tokens[0]]
        if len(tokens) == 1:
            return score
        prefix = torch.tensor(tokens[:-1], device=self.device).expand(score.shape[0], -1)
        input_ids = torch.cat((inputs["input_ids"], prefix), dim=1)
        mask = torch.cat((inputs["attention_mask"], torch.ones_like(prefix)), dim=1)
        with ExitStack() as stack:
            self._intervene(stack, positions, intervention)
            logits = self.model(
                input_ids=input_ids, attention_mask=mask, position_ids=self._position_ids(mask),
                logits_to_keep=len(tokens) - 1, use_cache=False,
            ).logits.float()
        labels = torch.tensor(tokens[1:], device=self.device).view(1, -1, 1)
        continuation = logits.log_softmax(dim=-1).gather(-1, labels.expand(score.shape[0], -1, -1))
        return score + continuation.sum(dim=(1, 2))

    def _choice_scores(
        self, inputs: dict[str, Tensor], logits: Tensor, positions: Tensor,
        intervention: Intervention | None,
    ) -> Tensor:
        first, second = self.choice_tokens.values()
        if len(first) == 1 and len(second) == 1:
            return logits[:, [first[0], second[0]]] - logits.logsumexp(dim=-1, keepdim=True)
        log_probs = logits.log_softmax(dim=-1)
        return torch.stack([
            self._continued_log_probability(inputs, log_probs, choice, positions, intervention)
            for choice in (first, second)
        ], dim=1)

    @torch.inference_mode()
    def evaluate(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        seed: int = 0,
        capture: bool = False,
        intervention: Intervention | None = None,
        *,
        capture_offsets: Sequence[Sequence[int]] | None = None,
        activation_stream: Literal["input", "output"] = "output",
    ) -> list[Prediction]:
        if not prompts:
            return []
        encoded = self.tokenizer(
            list(prompts), add_special_tokens=False, padding=True,
            return_tensors="pt", return_attention_mask=True,
            return_offsets_mapping=capture_offsets is not None,
        )
        offsets = encoded.pop("offset_mapping", None)
        hashes = [
            hashlib.sha256(ids[mask.bool()].numpy().tobytes()).hexdigest()
            for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])
        ]
        inputs = {
            name: encoded[name].to(self.device)
            for name in ("input_ids", "attention_mask")
        }
        batch_size, prompt_length = inputs["input_ids"].shape
        prefill_positions = torch.full(
            (batch_size,), prompt_length - 1, dtype=torch.long, device=self.device,
        )
        capture_positions = prefill_positions[:, None]
        if offsets is not None:
            boundaries = torch.as_tensor(capture_offsets)[:, :, None]
            starts = offsets[:, None, :, 0]
            ends = offsets[:, None, :, 1]
            tokens = torch.arange(prompt_length)
            preceding = torch.where((ends <= boundaries) & (ends > starts), tokens, -1)
            selected = preceding.amax(dim=2).clamp_min(0).to(self.device)
            capture_positions = torch.cat((selected, capture_positions), dim=1)

        intervention_positions = (
            capture_positions[:, intervention.position] if intervention else prefill_positions
        )
        activations = []
        with ExitStack() as stack:
            self._intervene(stack, intervention_positions, intervention)
            if capture:
                self._capture(stack, capture_positions, activations, activation_stream)
            if max_new_tokens:
                completion, logits = self._generate(stack, inputs, max_new_tokens, temperature, seed)
            else:
                completion = [[] for _ in prompts]
                logits = self.model(
                    **inputs, position_ids=self._position_ids(inputs["attention_mask"]),
                    logits_to_keep=1, use_cache=False,
                ).logits[:, -1].float()

        scores = self._choice_scores(inputs, logits, intervention_positions, intervention)
        margins = (scores[:, 0] - scores[:, 1]).tolist()
        states = torch.stack(activations, dim=1).cpu() if capture else [None] * batch_size
        response_tokens, reasoning_prefixes = self._split_reasoning(completion)
        texts = self.tokenizer.batch_decode(response_tokens, skip_special_tokens=True)
        raw_texts = self.tokenizer.batch_decode(completion, skip_special_tokens=False)
        truncated = self._truncated(completion, max_new_tokens)
        post_reasoning = (
            self._after_reasoning(inputs, reasoning_prefixes, activation_stream)
            if capture and intervention is None else {}
        )
        return [
            Prediction(
                text, margin, activation, is_truncated, digest, raw_text,
                *post_reasoning.get(index, (None, None)), *score,
            )
            for index, (text, margin, activation, is_truncated, digest, raw_text, score)
            in enumerate(zip(texts, margins, states, truncated, hashes, raw_texts, scores.tolist()))
        ]

    def _generate(
        self, stack: ExitStack, inputs: dict[str, Tensor], max_new_tokens: int,
        temperature: float, seed: int,
    ) -> tuple[list[list[int]], Tensor]:
        first_logits = []

        def score(_module, _inputs, output):
            if not first_logits:
                first_logits.append(output.logits[:, -1].float())

        stack.callback(self.model.register_forward_hook(score).remove)
        config = deepcopy(self.generation_config)
        config.max_length = inputs["input_ids"].shape[1] + max_new_tokens
        config.do_sample = temperature > 0
        if config.do_sample:
            config.temperature = temperature
            config.top_p = 1.0
            config.top_k = 0
        torch.manual_seed(seed)
        outputs = self.model.generate(**inputs, generation_config=config)
        completion = outputs[:, inputs["input_ids"].shape[1]:].tolist()
        return self._without_padding(completion), first_logits[0]

    def _eos_ids(self) -> set[int]:
        eos = self.generation_config.eos_token_id
        return {eos} if isinstance(eos, int) else set(eos or [])

    def _without_padding(self, completion: list[list[int]]) -> list[list[int]]:
        eos = self._eos_ids()
        return [
            row[:next((index + 1 for index, token in enumerate(row) if token in eos), len(row))]
            for row in completion
        ]

    def _truncated(self, completion: list[list[int]], limit: int) -> list[bool]:
        eos = self._eos_ids()
        return [bool(limit and len(row) == limit and row[-1] not in eos) for row in completion]

    def _split_reasoning(
        self, completion: list[list[int]],
    ) -> tuple[list[list[int]], dict[int, list[int]]]:
        responses = []
        prefixes = {}
        for index, row in enumerate(completion):
            if self.reasoning_end_id is None or self.reasoning_end_id not in row:
                responses.append(row)
                continue
            boundary = row.index(self.reasoning_end_id) + 1
            while boundary < len(row) and self.tokenizer.decode([row[boundary]]).isspace():
                boundary += 1
            responses.append(row[boundary:])
            prefixes[index] = row[:boundary]
        return responses, prefixes

    def _after_reasoning(
        self, inputs: dict[str, Tensor], prefixes: dict[int, list[int]],
        activation_stream: Literal["input", "output"],
    ) -> dict[int, tuple[Tensor, float]]:
        if not prefixes:
            return {}
        sequences = [
            torch.cat((
                inputs["input_ids"][index][inputs["attention_mask"][index].bool()],
                torch.tensor(prefix, device=self.device),
            ))
            for index, prefix in prefixes.items()
        ]
        ids = torch.nn.utils.rnn.pad_sequence(
            sequences, batch_first=True, padding_value=self.tokenizer.pad_token_id, padding_side="left",
        )
        positions = torch.full((len(sequences),), ids.shape[1] - 1, device=self.device)
        lengths = torch.tensor([len(sequence) for sequence in sequences], device=self.device)
        mask = torch.arange(ids.shape[1], device=self.device)[None, :] >= ids.shape[1] - lengths[:, None]
        model_inputs = {"input_ids": ids, "attention_mask": mask.long()}
        activations = []
        with ExitStack() as stack:
            self._capture(stack, positions[:, None], activations, activation_stream)
            logits = self.model(
                **model_inputs, position_ids=self._position_ids(mask.long()),
                logits_to_keep=1, use_cache=False,
            ).logits[:, -1].float()
        states = torch.stack(activations, dim=1).cpu()
        scores = self._choice_scores(model_inputs, logits, positions, None)
        margins = (scores[:, 0] - scores[:, 1]).tolist()
        return dict(zip(prefixes, zip(states, margins)))
