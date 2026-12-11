from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from typing import Optional

import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)


@dataclass
class VLMGenerationOutput:
    text: str
    num_tokens: int
    predictive_entropy: Optional[float]  # Length-normalized H(A_0) in nats


def _resize_longest_side(image: Image.Image, max_side: int) -> Image.Image:
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return image.resize(new_size, Image.Resampling.BICUBIC)


class Qwen3VLWrapper:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-4B-Instruct",
        load_in_4bit: bool = True,
        attn_implementation: str = "sdpa",
        max_image_side: int = 1024,
        min_pixels: int = 224 * 224,
        max_pixels: int = 1024 * 1024,
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.attn_implementation = attn_implementation
        self.max_image_side = max_image_side
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.device = device or self._detect_device()

        self.processor = None
        self.model = None

    @staticmethod
    def _detect_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load(self) -> None:
        if self.model is not None:
            return

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )

        load_kwargs: dict = {
            "attn_implementation": self.attn_implementation,
        }

        if self.device == "cuda":
            compute_dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
            load_kwargs["device_map"] = "auto"
            if self.load_in_4bit:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
            else:
                load_kwargs["dtype"] = compute_dtype
        elif self.device == "mps":
            # bitsandbytes 4-bit is unsupported on Apple Silicon MPS; use fp16 (~8 GB)
            load_kwargs["dtype"] = torch.float16
            load_kwargs["device_map"] = {"": "mps"}
        else:
            load_kwargs["dtype"] = torch.float32
            load_kwargs["device_map"] = {"": "cpu"}

        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, **load_kwargs
        )
        self.model.eval()

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        image: Optional[Image.Image] = None,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 256,
        return_entropy: bool = False,
    ) -> VLMGenerationOutput:
        if self.model is None or self.processor is None:
            self.load()

        messages: list[dict] = []
        if system_prompt:
            messages.append(
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
            )

        user_content: list[dict] = []
        if image is not None:
            rgb_img = _resize_longest_side(image.convert("RGB"), self.max_image_side)
            user_content.append({"type": "image", "image": rgb_img})
        user_content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": user_content})

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        target_device = next(self.model.parameters()).device
        inputs = {
            k: v.to(target_device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }

        gen_out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=return_entropy,
        )

        input_len = inputs["input_ids"].shape[1]
        gen_ids = gen_out.sequences[0, input_len:]
        text = self.processor.decode(gen_ids, skip_special_tokens=True).strip()

        entropy: Optional[float] = None
        if return_entropy and gen_out.scores:
            entropy = self._compute_mean_entropy(
                scores=gen_out.scores,
                generated_ids=gen_ids,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )

        return VLMGenerationOutput(
            text=text,
            num_tokens=int(gen_ids.numel()),
            predictive_entropy=entropy,
        )

    @staticmethod
    def _compute_mean_entropy(
        scores: tuple[torch.Tensor, ...],
        generated_ids: torch.Tensor,
        eos_token_id: Optional[int],
    ) -> float:
        entropies: list[float] = []
        for step_idx, step_logits in enumerate(scores):
            tok_id = int(generated_ids[step_idx].item())
            if eos_token_id is not None and tok_id == eos_token_id and step_idx > 0:
                break
            logits_f32 = step_logits[0].float()
            log_probs = torch.log_softmax(logits_f32, dim=-1)
            probs = log_probs.exp()
            # Guard against 0 * -inf -> NaN
            terms = torch.where(probs > 0.0, probs * log_probs, torch.zeros_like(probs))
            step_h = float(-terms.sum().item())
            if math.isfinite(step_h):
                entropies.append(step_h)
        return float(sum(entropies) / len(entropies)) if entropies else 0.0