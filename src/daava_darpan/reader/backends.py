"""Model backends for live Patram inference, recording, and deterministic replay."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol

from PIL import Image

from .store import RecordingStore


class Backend(Protocol):
    """Protocol for any backend that turns a page image and prompt into raw text."""

    def generate(self, image: Path, prompt_id: str, prompt: str) -> str: ...


class MissingRecording(KeyError):
    """Raised by ReplayBackend when a requested image and prompt id is not recorded."""

    def __init__(self, image: Path, prompt_id: str) -> None:
        self.image = Path(image)
        self.prompt_id = prompt_id
        super().__init__(f"no recording for {self.image} ({prompt_id})")


class ReplayBackend:
    """Backend that serves previously recorded outputs and never calls a model."""

    def __init__(self, store: RecordingStore) -> None:
        self._store = store

    def generate(self, image: Path, prompt_id: str, prompt: str) -> str:
        """Return the recorded raw output or raise MissingRecording."""
        output = self._store.get(image, prompt_id, prompt)
        if output is None:
            raise MissingRecording(image, prompt_id)
        return output


class RecordingBackend:
    """Backend wrapper that returns cached outputs or records fresh calls from inner."""

    def __init__(self, inner: Backend, store: RecordingStore) -> None:
        self._inner = inner
        self._store = store

    def generate(self, image: Path, prompt_id: str, prompt: str) -> str:
        """Return a stored output if present, otherwise run inner and persist its output."""
        cached = self._store.get(image, prompt_id, prompt)
        if cached is not None:
            return cached
        start = time.perf_counter()
        output = self._inner.generate(image, prompt_id, prompt)
        self._store.put(image, prompt_id, prompt, output, seconds=time.perf_counter() - start)
        return output


# nf4 and int8 fit one 16 GB T4; fp16 needs about 16 GB of weights, so spread it over two.
QUANTS = ("nf4", "int8", "fp16")


def device_map(quant: str, cuda: bool) -> dict[str, int] | str:
    """Pin quantised weights to GPU 0; "auto" would split them over both GPUs for no gain."""
    return {"": 0} if cuda and quant != "fp16" else "auto"


class PatramBackend:
    """Live Hugging Face Transformers backend for Patram 1.5 image-to-text inference."""

    def __init__(
        self,
        model_id: str = "bharatgenai/Patram1.5-7B",
        quant: str = "nf4",
    ) -> None:
        if quant not in QUANTS:
            raise ValueError(f"quant must be one of {QUANTS}, got {quant!r}")
        start = time.perf_counter()
        # Lazy import so replay and tests run without GPU/ML dependencies installed.
        import torch
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model_kwargs: dict[str, object] = {
            "trust_remote_code": True,
            "device_map": device_map(quant, torch.cuda.is_available()),
            "torch_dtype": torch.float16,
        }
        if quant == "nf4":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        elif quant == "int8":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        self._model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
        # From constructor entry (library imports included) until the model can generate.
        self.load_seconds = round(time.perf_counter() - start, 1)

    def generate(self, image: Path, prompt_id: str, prompt: str) -> str:
        """Run greedy decoding on the page image and return only the newly generated text."""
        with Image.open(image) as img:
            rgb = img.convert("RGB")
        # Same call sequence as the model card's examples/hf_examples.py: the chat template writes
        # the image placeholder, and the processor pairs it with the pixels.
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        ]
        text = self._processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(text=text, images=[rgb], return_tensors="pt")
        # T4 GPUs have no bfloat16, so the 4-bit model computes in float16 and pixels must match.
        inputs = inputs.to(self._model.device, dtype=self._torch.float16)
        with self._torch.inference_mode():
            generated = self._model.generate(**inputs, do_sample=False, max_new_tokens=1024)
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        return self._processor.post_process_image_text_to_text(new_tokens)[0].strip()
