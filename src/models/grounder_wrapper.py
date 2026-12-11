from __future__ import annotations

import gc
import math
from typing import Optional

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from src.schemas import BoundingBox, DetectionResult

_STOPWORDS = {"a", "an", "the", "of", "in", "on", "at", "with", "to"}


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class BlindGroundingDINOWrapper:
    """
    Strictly isolated visual grounder with Conjunctive Word-Level Logit Scoring.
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

    def _extract_word_token_groups(
        self, input_ids: torch.Tensor
    ) -> list[tuple[str, list[int]]]:
        """
        Groups BERT WordPiece subword indices into content words,
        excluding [CLS], [SEP], [PAD], punctuation, and articles.
        """
        tokenizer = self.processor.tokenizer
        ids = input_ids[0].detach().cpu().tolist()
        tokens = tokenizer.convert_ids_to_tokens(ids)
        special = set(tokenizer.all_special_tokens)

        raw_groups: list[tuple[str, list[int]]] = []
        for idx, tok in enumerate(tokens):
            if tok in special or tok in {".", ",", ";", ":", "!", "?"}:
                continue
            if tok.startswith("##") and raw_groups:
                prev_word, prev_idxs = raw_groups[-1]
                raw_groups[-1] = (prev_word + tok[2:], prev_idxs + [idx])
            else:
                raw_groups.append((tok, [idx]))

        content_groups = [
            (w, idxs) for (w, idxs) in raw_groups if w.lower() not in _STOPWORDS
        ]
        return content_groups if content_groups else raw_groups

    @torch.inference_mode()
    def detect(
        self,
        image: Image.Image,
        phrase: str,
        top_k: int = 5,
        scoring: str = "conjunctive",  # "conjunctive" (min-word) or "max" (ablation)
    ) -> list[DetectionResult]:
        if self.model is None or self.processor is None:
            self.load()

        clean_phrase = phrase.strip().lower().rstrip(".")
        if not clean_phrase:
            return []

        rgb_img = image.convert("RGB")
        img_w, img_h = rgb_img.size

        inputs = self.processor(
            images=rgb_img,
            text=f"{clean_phrase}.",
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)
        logits = outputs.logits[0]          # [num_queries, text_len]
        pred_boxes = outputs.pred_boxes[0]  # [num_queries, 4] in normalized (cx, cy, w, h)

        word_groups = self._extract_word_token_groups(inputs.input_ids)
        if not word_groups:
            return []

        # Per-word logit for each query (mean across WordPiece subwords of the same word)
        word_logits = torch.stack(
            [logits[:, idxs].mean(dim=-1) for _, idxs in word_groups], dim=-1
        )  # [num_queries, num_words]

        if scoring == "max":
            query_logits = word_logits.max(dim=-1).values
        else:
            # Conjunctive scoring: every content word in the phrase must match the box
            query_logits = word_logits.min(dim=-1).values

        raw_probs = torch.sigmoid(query_logits)
        keep_mask = raw_probs >= self.raw_box_threshold
        kept_indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
        if kept_indices.numel() == 0:
            return []

        # Sort kept queries by raw conjunctive logit descending
        order = torch.argsort(query_logits[kept_indices], descending=True)[:top_k]
        top_indices = kept_indices[order].detach().cpu().tolist()

        detections: list[DetectionResult] = []
        for q_idx in top_indices:
            raw_logit = float(query_logits[q_idx].item())
            raw_prob = float(raw_probs[q_idx].item())
            cal_prob = _sigmoid(raw_logit / self.temperature)

            cx, cy, bw, bh = pred_boxes[q_idx].detach().cpu().tolist()
            x1 = max(0.0, (cx - 0.5 * bw) * img_w)
            y1 = max(0.0, (cy - 0.5 * bh) * img_h)
            x2 = min(float(img_w), (cx + 0.5 * bw) * img_w)
            y2 = min(float(img_h), (cy + 0.5 * bh) * img_h)

            detections.append(
                DetectionResult(
                    phrase=clean_phrase,
                    box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    raw_logit=raw_logit,
                    raw_prob=raw_prob,
                    calibrated_prob=cal_prob,
                )
            )
        return detections

    def best_detection(
        self,
        image: Image.Image,
        phrase: str,
        scoring: str = "conjunctive",
    ) -> Optional[DetectionResult]:
        dets = self.detect(image=image, phrase=phrase, top_k=1, scoring=scoring)
        return dets[0] if dets else None