from __future__ import annotations

import gc
import inspect
import math
from typing import Optional

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from src.schemas import BoundingBox, DetectionResult


def _prob_to_logit(prob: float, eps: float = 1e-6) -> float:
    p = min(max(float(prob), eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class BlindGroundingDINOWrapper:
    """
    Strictly isolated visual grounder.
    Accepts ONLY (PIL.Image, atomic phrase) — never VLM drafts or reasoning traces.
    """

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-base",
        raw_box_threshold: float = 0.05,
        raw_text_threshold: float = 0.05,
        temperature: float = 1.0,
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.raw_box_threshold = raw_box_threshold
        self.raw_text_threshold = raw_text_threshold
        self.temperature = max(float(temperature), 1e-4)
        self.device = device or self._detect_device()

        self.processor = None
        self.model = None
        self._uses_new_threshold_arg: bool = True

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
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id
        ).to(self.device)
        self.model.eval()

        sig = inspect.signature(self.processor.post_process_grounded_object_detection)
        self._uses_new_threshold_arg = "threshold" in sig.parameters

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

    def set_temperature(self, temperature: float) -> None:
        self.temperature = max(float(temperature), 1e-4)

    @torch.inference_mode()
    def detect(
        self,
        image: Image.Image,
        phrase: str,
        top_k: int = 5,
    ) -> list[DetectionResult]:
        if self.model is None or self.processor is None:
            self.load()

        clean_phrase = phrase.strip().lower().rstrip(".")
        if not clean_phrase:
            return []

        rgb_img = image.convert("RGB")
        # transformers>=4.50 prefers nested list [[phrase]]; falls back cleanly if needed
        text_input = [[clean_phrase]] if self._uses_new_threshold_arg else f"{clean_phrase}."
        inputs = self.processor(
            images=rgb_img,
            text=text_input,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)

        # PIL.size is (W, H); GroundingDINO target_sizes expects (H, W)
        target_sizes = [(rgb_img.height, rgb_img.width)]
        if self._uses_new_threshold_arg:
            post_kwargs = {
                "outputs": outputs,
                "input_ids": inputs.input_ids,
                "threshold": self.raw_box_threshold,
                "text_threshold": self.raw_text_threshold,
                "target_sizes": target_sizes,
            }
            if "text_labels" in inspect.signature(
                self.processor.post_process_grounded_object_detection
            ).parameters:
                post_kwargs["text_labels"] = text_input
            raw_results = self.processor.post_process_grounded_object_detection(
                **post_kwargs
            )
        else:
            raw_results = self.processor.post_process_grounded_object_detection(
                outputs=outputs,
                input_ids=inputs.input_ids,
                box_threshold=self.raw_box_threshold,
                text_threshold=self.raw_text_threshold,
                target_sizes=target_sizes,
            )

        res = raw_results[0]
        boxes = res["boxes"].detach().cpu().tolist()
        scores = res["scores"].detach().cpu().tolist()

        detections: list[DetectionResult] = []
        for box_coords, raw_prob in zip(boxes, scores):
            raw_logit = _prob_to_logit(raw_prob)
            cal_prob = _sigmoid(raw_logit / self.temperature)
            detections.append(
                DetectionResult(
                    phrase=clean_phrase,
                    box=BoundingBox(
                        x1=float(box_coords[0]),
                        y1=float(box_coords[1]),
                        x2=float(box_coords[2]),
                        y2=float(box_coords[3]),
                    ),
                    raw_logit=raw_logit,
                    raw_prob=float(raw_prob),
                    calibrated_prob=cal_prob,
                )
            )

        detections.sort(key=lambda d: d.raw_logit, reverse=True)
        return detections[:top_k]

    def best_detection(
        self, image: Image.Image, phrase: str
    ) -> Optional[DetectionResult]:
        dets = self.detect(image=image, phrase=phrase, top_k=1)
        return dets[0] if dets else None