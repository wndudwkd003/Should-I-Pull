from __future__ import annotations

import importlib
import re

from pathlib import Path
from typing import Any

import torch

from configs.catalog import get_model_cache_dir
from configs.catalog import resolve_model_spec
from configs.config import Config
from utils.device_util import clear_cuda_memory
from utils.hf_download import scan_model_downloads

GPT_OSS_FINAL_CHANNEL_PATTERN = re.compile(
    r"<\|channel\|>\s*final\s*<\|message\|>",
    flags=re.IGNORECASE,
)
GPT_OSS_CHANNEL_END_PATTERN = re.compile(
    r"<\|(?:return|end)\|>",
    flags=re.IGNORECASE,
)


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

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int | None = None,
    ) -> str:
        template_options: dict[str, Any] = {}
        if self.model_spec.supports_enable_thinking:
            template_options["enable_thinking"] = (
                self.config.enable_thinking
            )
        if self.model_spec.family == "gpt_oss":
            template_options["reasoning_effort"] = "low"

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **template_options,
        )
        inputs = self._move_inputs_to_model(inputs)
        generation_options = self._generation_options(
            max_new_tokens=max_new_tokens,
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
        answers = decoder.batch_decode(
            generated_tokens,
            skip_special_tokens=(
                self.model_spec.family != "gpt_oss"
            ),
            clean_up_tokenization_spaces=False,
        )
        answer = answers[0].strip()
        if self.model_spec.family == "gpt_oss":
            return self._extract_gpt_oss_final(answer)
        return answer

    @staticmethod
    def _extract_gpt_oss_final(response: str) -> str:
        """Return only GPT-OSS's final channel, never its analysis."""
        matches = list(
            GPT_OSS_FINAL_CHANNEL_PATTERN.finditer(response)
        )
        if not matches:
            return ""

        final_response = response[matches[-1].end():]
        end_match = GPT_OSS_CHANNEL_END_PATTERN.search(final_response)
        if end_match is not None:
            final_response = final_response[:end_match.start()]
        return final_response.strip()

    def _generation_options(
        self,
        max_new_tokens: int | None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "max_new_tokens": (
                max_new_tokens
                if max_new_tokens is not None
                else self.config.max_new_tokens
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
