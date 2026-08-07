from __future__ import annotations

from typing import Any

import torch
from PIL import Image
from PIL import ImageDraw

from configs.catalog import ModelSpec
from configs.enums import ModelAlias
from models.engines.backend import ModelBackend


class GenerationEngine:
    def __init__(
        self,
        model: Any,
        processor: Any,
        model_spec: ModelSpec,
        backend: ModelBackend,
        enable_thinking: bool,
    ) -> None:
        self.model = model
        self.processor = processor
        self.model_spec = model_spec
        self.backend = backend
        self.enable_thinking = enable_thinking

    def generate(
        self,
        messages: list[dict[str, Any]],
        generation_options: dict[str, Any],
    ) -> str:
        self.backend.prepare_for_inference(self.model)

        if not self.has_image(messages):
            answer = self.generate_text(
                messages=messages,
                generation_options=generation_options,
            )
        elif self.model_spec.generation_type == "hyperclovax":
            answer = self.generate_hyperclovax(
                messages=messages,
                generation_options=generation_options,
            )
        elif self.model_spec.generation_type == "phi4":
            answer = self.generate_phi4(
                messages=messages,
                generation_options=generation_options,
            )
        elif self.model_spec.generation_type == "kanana":
            answer = self.generate_kanana(
                messages=messages,
                generation_options=generation_options,
            )
        else:
            answer = self.generate_standard(
                messages=messages,
                generation_options=generation_options,
            )

        return answer.strip()

    def generate_text(
        self,
        messages: list[dict[str, Any]],
        generation_options: dict[str, Any],
    ) -> str:
        template_processor = getattr(
            self.processor,
            "tokenizer",
            self.processor,
        )
        if hasattr(self.processor, "apply_chat_template"):
            template_processor = self.processor

        template_options: dict[str, Any] = {}
        if self.model_spec.alias == ModelAlias.EXAONE.value:
            template_options["enable_thinking"] = self.enable_thinking

        input_text = template_processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            **template_options,
        )
        inputs = self._encode_text(input_text)
        inputs = self._move_inputs_to_model(inputs)

        return self.run_generation(
            inputs=inputs,
            generation_options=generation_options,
        )

    def _encode_text(self, input_text: str) -> Any:
        try:
            return self.processor(
                text=input_text,
                add_special_tokens=False,
                return_tensors="pt",
            )
        except (TypeError, ValueError):
            tokenizer = getattr(self.processor, "tokenizer", None)
            if tokenizer is None:
                raise
            return tokenizer(
                input_text,
                add_special_tokens=False,
                return_tensors="pt",
            )

    def generate_standard(
        self,
        messages: list[dict[str, Any]],
        generation_options: dict[str, Any],
    ) -> str:
        template_options: dict[str, Any] = {}
        if self.model_spec.alias == ModelAlias.EXAONE.value:
            template_options["enable_thinking"] = self.enable_thinking

        input_text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            **template_options,
        )
        image = self.extract_image_and_text(messages)[0]
        inputs = self.processor(
            image,
            input_text,
            add_special_tokens=False,
            return_tensors="pt",
        )
        inputs = self._move_inputs_to_model(inputs)

        return self.run_generation(
            inputs=inputs,
            generation_options=generation_options,
        )

    def generate_hyperclovax(
        self,
        messages: list[dict[str, Any]],
        generation_options: dict[str, Any],
    ) -> str:
        options = dict(generation_options)
        max_new_tokens = options.pop("max_new_tokens", None)
        if max_new_tokens is not None:
            options["max_length"] = max_new_tokens

        if not options["do_sample"]:
            options.update(
                temperature=1.0,
                top_p=1.0,
                top_k=50,
            )

        inputs = self.processor.apply_chat_template(
            self.build_hyperclovax_messages(messages),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        inputs = self._move_inputs_to_model(inputs)

        return self.run_generation(
            inputs=inputs,
            generation_options=options,
            output_includes_prompt=False,
        )

    def generate_phi4(
        self,
        messages: list[dict[str, Any]],
        generation_options: dict[str, Any],
    ) -> str:
        image, prompt = self.extract_image_and_text(messages)
        formatted_prompt = (
            f"<|user|><|image_1|>{prompt}"
            f"<|end|><|assistant|>"
        )
        inputs = self.processor(
            text=formatted_prompt,
            images=image,
            return_tensors="pt",
        )
        inputs = self._move_inputs_to_model(inputs)

        return self.run_generation(
            inputs=inputs,
            generation_options=generation_options,
            clean_up_tokenization_spaces=False,
        )

    def generate_kanana(
        self,
        messages: list[dict[str, Any]],
        generation_options: dict[str, Any],
    ) -> str:
        image, prompt = self.extract_image_and_text(messages)
        sample = {
            "image": [image],
            "conv": [
                {"role": "user", "content": "<image>"},
                {"role": "user", "content": prompt},
            ],
        }
        inputs = self.processor.batch_encode_collate(
            [sample],
            padding_side="left",
            add_generation_prompt=True,
            max_length=8192,
        )
        inputs = self._move_inputs_to_model(inputs)

        return self.run_generation(
            inputs=inputs,
            generation_options=generation_options,
            clean_up_tokenization_spaces=False,
            output_includes_prompt=False,
        )

    def run_generation(
        self,
        inputs: Any,
        generation_options: dict[str, Any],
        clean_up_tokenization_spaces: bool = False,
        output_includes_prompt: bool = True,
    ) -> str:
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                **generation_options,
            )

        if output_includes_prompt:
            generated_tokens = outputs[
                :,
                inputs["input_ids"].shape[1]:,
            ]
        else:
            generated_tokens = outputs

        decoder = getattr(
            self.processor,
            "tokenizer",
            self.processor,
        )
        answers = decoder.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=(
                clean_up_tokenization_spaces
            ),
        )
        return answers[0]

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

    @staticmethod
    def _content_items(message: dict[str, Any]) -> list[dict[str, Any]]:
        content = message.get("content", "")
        if isinstance(content, str):
            return [{"type": "text", "text": content}]
        if isinstance(content, list):
            return [
                item
                for item in content
                if isinstance(item, dict)
            ]
        return []

    def has_image(self, messages: list[dict[str, Any]]) -> bool:
        return any(
            item.get("type") == "image"
            for message in messages
            for item in self._content_items(message)
        )

    def build_hyperclovax_messages(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        converted_messages = []

        for message in messages:
            content = []
            for item in self._content_items(message):
                if item.get("type") == "image":
                    content.append(
                        {
                            "type": "image",
                            "filename": "input.png",
                            "image": item.get(
                                "image",
                                item.get("url"),
                            ),
                        }
                    )
                elif item.get("type") == "text":
                    content.append(
                        {
                            "type": "text",
                            "text": item.get("text", ""),
                        }
                    )

            converted_messages.append(
                {
                    "role": message.get("role", "user"),
                    "content": content,
                }
            )

        return converted_messages

    def extract_image_and_text(
        self,
        messages: list[dict[str, Any]],
    ) -> tuple[Any, str]:
        image = None
        text_parts = []

        for message in messages:
            if message.get("role") != "user":
                continue
            for item in self._content_items(message):
                if item.get("type") == "image":
                    image = item.get(
                        "image",
                        item.get("url"),
                    )
                elif item.get("type") == "text":
                    text_parts.append(item.get("text", ""))

        return image, "\n".join(text_parts)

    def release(self) -> None:
        self.model = None
        self.processor = None
        self.backend = None


def create_check_messages() -> list[dict[str, Any]]:
    image = Image.new(
        "RGB",
        (256, 256),
        color="white",
    )
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (48, 48, 208, 208),
        fill="red",
    )

    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image,
                },
                {
                    "type": "text",
                    "text": (
                        "이미지에서 가장 큰 도형의 색상을 "
                        "한국어 한 문장으로 답하세요."
                    ),
                },
            ],
        }
    ]
