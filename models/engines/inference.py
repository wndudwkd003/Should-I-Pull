from __future__ import annotations

import importlib
import re

from pathlib import Path
from typing import Any

import torch

from configs.catalog import get_model_cache_dir
from configs.catalog import resolve_model_spec
from configs.config import Config
from models.generation import GenerationResult
from utils.device_util import clear_cuda_memory
from utils.hf_download import scan_model_downloads

GPT_OSS_FINAL_CHANNEL_PATTERN = re.compile(
    r"<\|channel\|>\s*final\s*<\|message\|>",
    flags=re.IGNORECASE,
)
GPT_OSS_ANALYSIS_CHANNEL_PATTERN = re.compile(
    r"<\|channel\|>\s*analysis\s*<\|message\|>",
    flags=re.IGNORECASE,
)
GPT_OSS_CHANNEL_END_PATTERN = re.compile(
    r"<\|(?:return|end)\|>",
    flags=re.IGNORECASE,
)

GEMMA4_RESPONSE_TEMPLATE = {
    "defaults": {"role": "assistant"},
    "fields": {
        "content": {
            "close": ["<turn|>", "<|tool_response>", "<eos>"],
            "content": "text",
        },
        "thinking": {
            "close": "<channel|>",
            "content": "text",
            "open": "<|channel>thought\n",
        },
        "tool_calls": {
            "close": "<tool_call|>",
            "content": "json",
            "content_args": {
                "string_delims": [["<|\"|>", "<|\"|>"]],
                "unquoted_keys": True,
            },
            "open_pattern": r"<\|tool_call>call:(?P<name>\w+)",
            "repeats": True,
            "transform": {
                "function": {
                    "arguments": "{content}",
                    "name": "{name}",
                },
                "type": "function",
            },
        },
    },
    "start_anchor": ["<|turn>model\n", "<tool_response|>"],
}


class InferenceEngine:
    """Inference-only Hugging Face engine for the experiment pairs."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.model_spec = resolve_model_spec(config.model_name)
        self.model_path, self.local_files_only = (
            self._resolve_model_path()
        )
        self.model, self.processor = self._load()

    def _resolve_model_path(self) -> tuple[str | Path, bool]:
        direct_path = Path(self.model_spec.repo_id).expanduser()
        if direct_path.is_dir():
            return direct_path.resolve(), True

        status = scan_model_downloads(
            specs=[self.model_spec],
            cache_dir=get_model_cache_dir(),
        )[0]
        if status.downloaded:
            print(f"[Model] Cached snapshot: {status.snapshot_path}")
            return status.snapshot_path, True
        return self.model_spec.repo_id, False

    def _load(self) -> tuple[Any, Any]:
        transformers = importlib.import_module("transformers")
        self._register_gemma4_compatibility(transformers)

        config_class = (
            transformers.Gemma4Config
            if self.model_spec.family == "gemma4"
            else transformers.AutoConfig
        )
        config = config_class.from_pretrained(
            str(self.model_path),
            cache_dir=str(get_model_cache_dir()),
            trust_remote_code=self.model_spec.trust_remote_code,
            local_files_only=self.local_files_only,
        )
        if self.model_spec.family == "gemma4":
            config.vision_config = None
            config.audio_config = None

        common_options = {
            "cache_dir": str(get_model_cache_dir()),
            "trust_remote_code": self.model_spec.trust_remote_code,
            "local_files_only": self.local_files_only,
        }
        if self.model_spec.processor_type == "auto_processor":
            processor_class = transformers.AutoProcessor
        elif self.model_spec.processor_type == "auto_tokenizer":
            processor_class = transformers.AutoTokenizer
        else:
            raise ValueError(
                "Unsupported processor_type: "
                f"{self.model_spec.processor_type}"
            )

        processor = processor_class.from_pretrained(
            str(self.model_path),
            config=config,
            **common_options,
        )
        tokenizer = getattr(processor, "tokenizer", processor)
        tokenizer.padding_side = "left"
        if (
            self.model_spec.family == "gemma4"
            and getattr(processor, "response_template", None) is None
        ):
            processor.response_template = GEMMA4_RESPONSE_TEMPLATE
        model_options: dict[str, Any] = {
            **common_options,
            "config": config,
            "device_map": "auto",
            "dtype": torch.bfloat16,
        }
        if self.model_spec.attention_implementation:
            model_options["attn_implementation"] = (
                self.model_spec.attention_implementation
            )

        if self.config.load_in_4bit:
            bits_and_bytes_config = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model_options["quantization_config"] = (
                bits_and_bytes_config
            )

        if self.model_spec.auto_model_type == "causal_lm":
            model_class = transformers.AutoModelForCausalLM
        elif self.model_spec.auto_model_type == "multimodal_lm":
            model_class = getattr(
                transformers,
                "AutoModelForMultimodalLM",
                None,
            )
            if model_class is None:
                raise RuntimeError(
                    "AutoModelForMultimodalLM is unavailable. "
                    "Install the experiment Transformers version."
                )
        else:
            raise ValueError(
                "Unsupported auto_model_type: "
                f"{self.model_spec.auto_model_type}"
            )

        print(
            f"[Model] Loading {self.model_spec.alias}: "
            f"{self.model_spec.repo_id}"
        )
        print(f"[Model] Auto loader: {model_class.__name__}")
        model = model_class.from_pretrained(
            str(self.model_path),
            **model_options,
        )

        if self.config.adapter_path:
            peft = importlib.import_module("peft")
            model = peft.PeftModel.from_pretrained(
                model,
                self.config.adapter_path,
            )

        model.eval()
        model.config.use_cache = True
        return model, processor

    def _register_gemma4_compatibility(self, transformers: Any) -> None:
        """Map pre-release Gemma 4 names to released class names."""
        if self.model_spec.family != "gemma4":
            return

        class_aliases = {
            "Gemma4UnifiedProcessor": "Gemma4Processor",
            "Gemma4UnifiedAudioFeatureExtractor": (
                "Gemma4AudioFeatureExtractor"
            ),
            "Gemma4UnifiedImageProcessor": "Gemma4ImageProcessor",
            "Gemma4UnifiedVideoProcessor": "Gemma4VideoProcessor",
        }
        for old_name, released_name in class_aliases.items():
            if not hasattr(transformers, old_name):
                setattr(
                    transformers,
                    old_name,
                    getattr(transformers, released_name),
                )

    @property
    def reasoning_mode(self) -> str:
        if self.model_spec.family == "gpt_oss":
            return f"gpt_oss_{self.config.reasoning_effort}"
        if self.model_spec.supports_enable_thinking:
            state = "on" if self.config.enable_thinking else "off"
            return f"thinking_{state}"
        return "direct"

    def _effective_max_new_tokens(self) -> int:
        uses_extended_limit = (
            self.model_spec.family == "gpt_oss"
            and self.config.reasoning_effort == "high"
        ) or (
            self.model_spec.family != "gpt_oss"
            and self.model_spec.supports_enable_thinking
            and self.config.enable_thinking
        )
        if uses_extended_limit:
            return self.config.reasoning_max_new_tokens
        return self.config.experiment_max_new_tokens

    def generation_manifest(self) -> dict[str, Any]:
        stored = self.model.generation_config.to_dict()
        defaults_method = getattr(
            self.model.generation_config,
            "_get_default_generation_params",
            None,
        )
        defaults = defaults_method() if defaults_method else {}
        options = self._generation_options(max_new_tokens=None)

        def effective(name: str) -> Any:
            if name in options:
                return options[name]
            value = stored.get(name)
            return defaults.get(name) if value is None else value

        return {
            "reasoning_mode": self.reasoning_mode,
            "enable_thinking": (
                self.config.enable_thinking
                if self.model_spec.supports_enable_thinking
                else None
            ),
            "reasoning_effort": (
                self.config.reasoning_effort
                if self.model_spec.family == "gpt_oss"
                else None
            ),
            "do_sample": effective("do_sample"),
            "temperature": effective("temperature"),
            "top_p": effective("top_p"),
            "top_k": effective("top_k"),
            "max_new_tokens": effective("max_new_tokens"),
            "eos_token_id": effective("eos_token_id"),
            "pad_token_id": effective("pad_token_id"),
            "bos_token_id": effective("bos_token_id"),
            "suppress_tokens": effective("suppress_tokens"),
        }

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        return self.generate_batch(
            messages_batch=[messages],
            max_new_tokens=max_new_tokens,
        )[0]

    def generate_batch(
        self,
        messages_batch: list[list[dict[str, Any]]],
        max_new_tokens: int | None = None,
    ) -> list[GenerationResult]:
        if not messages_batch:
            return []
        template_options: dict[str, Any] = {}
        if self.model_spec.supports_enable_thinking:
            template_options["enable_thinking"] = (
                self.config.enable_thinking
            )
        if self.model_spec.family == "gpt_oss":
            template_options["reasoning_effort"] = (
                self.config.reasoning_effort
            )

        inputs = self.processor.apply_chat_template(
            messages_batch,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            **template_options,
        )
        inputs = self._move_inputs_to_model(inputs)
        token_limit = (
            max_new_tokens
            if max_new_tokens is not None
            else self._effective_max_new_tokens()
        )
        generation_options = self._generation_options(
            max_new_tokens=token_limit,
        )

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                **generation_options,
            )

        generated_tokens = outputs[
            :,
            inputs["input_ids"].shape[1]:,
        ]
        decoder = getattr(
            self.processor,
            "tokenizer",
            self.processor,
        )
        pad_token_id = generation_options.get("pad_token_id")
        trimmed_tokens = []
        generated_token_counts = []
        for row_tokens in generated_tokens:
            row_end = int(row_tokens.shape[0])
            if pad_token_id is not None:
                while (
                    row_end > 0
                    and int(row_tokens[row_end - 1].item())
                    == pad_token_id
                ):
                    row_end -= 1
            trimmed_tokens.append(row_tokens[:row_end])
            generated_token_counts.append(row_end)
        raw_responses = decoder.batch_decode(
            trimmed_tokens,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        clean_responses = decoder.batch_decode(
            trimmed_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        prefixes = decoder.batch_decode(
            inputs["input_ids"],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        results = []
        for index, (raw_response, clean_response, prefix) in enumerate(
            zip(raw_responses, clean_responses, prefixes, strict=True)
        ):
            raw_response = raw_response.strip()
            clean_response = clean_response.strip()
            parsing_method = "special_token_decode"
            parsing_error = None
            reasoning = None
            final_response = clean_response

            if self.model_spec.family == "gemma4":
                try:
                    parsed = decoder.parse_response(
                        raw_response,
                        prefix=prefix,
                    )
                    final_response = str(
                        parsed.get("content") or ""
                    ).strip()
                    reasoning_value = parsed.get("thinking")
                    reasoning = (
                        str(reasoning_value).strip()
                        if reasoning_value
                        else None
                    )
                    parsing_method = "gemma_parse_response"
                except (AttributeError, TypeError, ValueError) as error:
                    final_response, reasoning = (
                        self._extract_gemma_channels(
                            raw_response,
                            clean_response,
                        )
                    )
                    parsing_method = "gemma_channel_fallback"
                    parsing_error = f"{type(error).__name__}: {error}"
                channel_final = self._extract_last_gemma_final_channel(
                    raw_response
                )
                if channel_final is not None:
                    final_response = channel_final
            elif self.model_spec.family == "qwen36":
                final_response, reasoning = self._extract_qwen_channels(
                    clean_response
                )
                parsing_method = "qwen_think_split"
            elif self.model_spec.family == "gpt_oss":
                final_response, reasoning = self._extract_gpt_oss_channels(
                    raw_response
                )
                parsing_method = "gpt_oss_channel_split"

            generated_token_count = generated_token_counts[index]
            results.append(
                GenerationResult(
                    final_response=final_response,
                    raw_response=raw_response,
                    reasoning=reasoning,
                    metadata={
                        "reasoning_mode": self.reasoning_mode,
                        "max_new_tokens": token_limit,
                        "generated_tokens": generated_token_count,
                        "reached_max_new_tokens": (
                            generated_token_count >= token_limit
                        ),
                        "parsing_method": parsing_method,
                        "parsing_error": parsing_error,
                    },
                )
            )
        return results

    @staticmethod
    def _extract_last_gemma_final_channel(
        raw_response: str,
    ) -> str | None:
        separator = "<channel|>"
        if separator not in raw_response:
            return None
        _, _, final = raw_response.rpartition(separator)
        final = final.replace("<turn|>", "").replace("<eos>", "")
        return final.strip() or None

    @staticmethod
    def _extract_gemma_channels(
        raw_response: str,
        clean_response: str,
    ) -> tuple[str, str | None]:
        thought_marker = "<|channel>thought\n"
        if thought_marker not in raw_response:
            return clean_response.strip(), None
        _, _, after_marker = raw_response.partition(thought_marker)
        reasoning, separator, final = after_marker.partition("<channel|>")
        if not separator:
            return "", reasoning.strip() or None
        final = final.replace("<turn|>", "").replace("<eos>", "")
        return final.strip(), reasoning.strip() or None

    @staticmethod
    def _extract_qwen_channels(
        response: str,
    ) -> tuple[str, str | None]:
        if "</think>" not in response:
            return response.strip(), None
        reasoning, final = response.rsplit("</think>", 1)
        reasoning = reasoning.removeprefix("<think>").strip()
        return final.strip(), reasoning or None

    @staticmethod
    def _extract_gpt_oss_channels(
        response: str,
    ) -> tuple[str, str | None]:
        final_matches = list(
            GPT_OSS_FINAL_CHANNEL_PATTERN.finditer(response)
        )
        analysis_matches = list(
            GPT_OSS_ANALYSIS_CHANNEL_PATTERN.finditer(response)
        )

        final_response = ""
        if final_matches:
            final_response = response[final_matches[-1].end():]
            end_match = GPT_OSS_CHANNEL_END_PATTERN.search(
                final_response
            )
            if end_match is not None:
                final_response = final_response[:end_match.start()]

        reasoning = None
        if analysis_matches:
            analysis = response[analysis_matches[-1].end():]
            boundaries = [
                match.start()
                for pattern in (
                    GPT_OSS_CHANNEL_END_PATTERN,
                    GPT_OSS_FINAL_CHANNEL_PATTERN,
                )
                if (match := pattern.search(analysis)) is not None
            ]
            if boundaries:
                analysis = analysis[:min(boundaries)]
            reasoning = analysis.strip() or None

        return final_response.strip(), reasoning

    @staticmethod
    def _extract_gpt_oss_final(response: str) -> str:
        final, _ = InferenceEngine._extract_gpt_oss_channels(response)
        return final

    def _generation_options(
        self,
        max_new_tokens: int | None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "max_new_tokens": (
                max_new_tokens
                if max_new_tokens is not None
                else self._effective_max_new_tokens()
            ),
            "do_sample": self.config.do_sample,
            "use_cache": True,
        }
        eos_token_id = getattr(self.processor, "eos_token_id", None)
        pad_token_id = getattr(self.processor, "pad_token_id", None)
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None:
            eos_token_id = getattr(
                tokenizer,
                "eos_token_id",
                eos_token_id,
            )
            pad_token_id = getattr(
                tokenizer,
                "pad_token_id",
                pad_token_id,
            )
        if eos_token_id is not None:
            options["pad_token_id"] = (
                pad_token_id
                if pad_token_id is not None
                else eos_token_id
            )
        if self.config.do_sample:
            options["temperature"] = self.config.temperature
            options["top_p"] = self.config.top_p
        options.update(dict(self.model_spec.generation_options))
        return options

    def _move_inputs_to_model(self, inputs: Any) -> Any:
        device = getattr(self.model, "device", None)
        if device is None or str(device) == "meta":
            device = next(
                (
                    parameter.device
                    for parameter in self.model.parameters()
                    if str(parameter.device) != "meta"
                ),
                torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                ),
            )
        if hasattr(inputs, "to"):
            return inputs.to(device)
        return {
            name: value.to(device)
            if isinstance(value, torch.Tensor)
            else value
            for name, value in inputs.items()
        }

    def release(self) -> None:
        self.model = None
        self.processor = None
        clear_cuda_memory()
