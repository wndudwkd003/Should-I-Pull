from __future__ import annotations

import shutil

from pathlib import Path
from typing import Any

from transformers.trainer_utils import get_last_checkpoint

from configs.config import Config
from configs.catalog import get_model_cache_dir
from configs.catalog import resolve_model_spec
from models.engines.backend import ModelBackend
from models.engines.generate import GenerationEngine
from utils.device_util import clear_cuda_memory
from utils.hf_download import scan_model_downloads


class LLMEngine:
    def __init__(
        self,
        config: Config,
    ) -> None:
        self.config = config
        self.model_spec = resolve_model_spec(
            self.config.model_name
        )
        self.model_path, self.local_files_only = (
            self.resolve_model_path()
        )
        self.backend = ModelBackend(
            config=self.config,
            model_spec=self.model_spec,
            model_path=self.model_path,
            local_files_only=self.local_files_only,
        )

        self.model, self.processor = self.load_model()
        self.generation_engine = GenerationEngine(
            model=self.model,
            processor=self.processor,
            model_spec=self.model_spec,
            backend=self.backend,
            enable_thinking=self.config.enable_thinking,
        )

    def resolve_model_path(
        self,
    ) -> tuple[str | Path, bool]:
        cache_dir = get_model_cache_dir()
        status = scan_model_downloads(
            specs=[self.model_spec],
            cache_dir=cache_dir,
        )[0]

        if status.downloaded:
            print(
                f"[Model] Cached snapshot: "
                f"{status.snapshot_path}"
            )

        return (
            status.snapshot_path
            if status.downloaded
            else self.model_spec.repo_id,
            status.downloaded,
        )

    def load_model(
        self,
    ) -> tuple[Any, Any]:
        print(
            f"[Model] Loading base model: "
            f"{self.model_spec.repo_id}"
        )
        print(
            f"[Model] Backend: "
            f"{self.model_spec.backend}"
        )

        model, processor = self.backend.load()

        print("[Model] Base model loaded")

        if (
            not self.config.do_train
            and not self.config.adapter_path
        ):
            print("[Model] Weights: base only")

        return model, processor

    def build_generation_options(
        self,
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        options = {
            "max_new_tokens": (
                max_new_tokens
                if max_new_tokens is not None
                else self.config.max_new_tokens
            ),
            "do_sample": self.config.do_sample,
            "use_cache": True,
        }

        tokenizer = getattr(
            self.processor,
            "tokenizer",
            self.processor,
        )
        eos_token_id = getattr(
            tokenizer,
            "eos_token_id",
            None,
        )
        pad_token_id = getattr(
            tokenizer,
            "pad_token_id",
            None,
        )

        if eos_token_id is not None:
            options["pad_token_id"] = (
                pad_token_id
                if pad_token_id is not None
                else eos_token_id
            )

        if self.config.do_sample:
            options["temperature"] = (
                self.config.temperature
            )
            options["top_p"] = (
                self.config.top_p
            )

        options.update(
            dict(
                self.model_spec.generation_options
            )
        )

        return options

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int | None = None,
    ) -> str:
        return self.generation_engine.generate(
            messages=messages,
            generation_options=(
                self.build_generation_options(
                    max_new_tokens=max_new_tokens
                )
            ),
        )

    def save(
        self,
        output_dir: str | Path,
    ) -> None:
        output_dir = Path(output_dir)

        print(
            f"[Model] Saving adapter: "
            f"{output_dir}"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.model.save_pretrained(
            output_dir
        )

        self.processor.save_pretrained(
            output_dir
        )

        print("[Model] Adapter saved")

    def save_last(
        self,
        output_dir: str | Path,
    ) -> None:
        checkpoint_dir = get_last_checkpoint(
            str(
                self.config.run_dir
                / "checkpoints"
            )
        )
        output_dir = Path(output_dir)

        print(
            f"[Model] Saving last checkpoint: "
            f"{output_dir}"
        )

        shutil.copytree(
            checkpoint_dir,
            output_dir,
            dirs_exist_ok=True,
        )

        self.processor.save_pretrained(
            output_dir
        )

        print("[Model] Last checkpoint saved")

    def release(self) -> None:
        print("[Model] Releasing CUDA memory")

        if self.generation_engine is not None:
            self.generation_engine.release()
            self.generation_engine = None

        self.model = None
        self.processor = None
        self.backend = None

        clear_cuda_memory()

        print("[Model] CUDA memory released")
