from __future__ import annotations

import gc
import math
from typing import Optional

import torch
from PIL import Image
from transformers import (
    AutoModel,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
)

from src.schemas import BoundingBox, DetectionResult

_STOPWORDS = {"a", "an", "the", "of", "in", "on", "at", "with", "to"}


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _box_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


def _crop_with_padding(
    image: Image.Image,
    box: BoundingBox,
    pad_ratio: float = 0.15,
    min_side: int = 32,
) -> Image.Image:
    img_w, img_h = image.size
    bw = max(box.width, float(min_side))
    bh = max(box.height, float(min_side))
    cx, cy = box.centroid

    x1 = max(0, int(math.floor(cx - (0.5 + pad_ratio) * bw)))
    y1 = max(0, int(math.floor(cy - (0.5 + pad_ratio) * bh)))
    x2 = min(img_w, int(math.ceil(cx + (0.5 + pad_ratio) * bw)))
    y2 = min(img_h, int(math.ceil(cy + (0.5 + pad_ratio) * bh)))

    if x2 <= x1:
        x2 = min(img_w, x1 + 1)
    if y2 <= y1:
        y2 = min(img_h, y1 + 1)
    return image.crop((x1, y1, x2, y2))


class BlindGroundingDINOWrapper:
    """
    Strictly isolated visual grounder:
      Stage A (Proposer): GroundingDINO proposes top-K NMS-filtered bounding boxes.
      Stage B (Verifier): SigLIP 2 scores each padded region crop independently via
                          pairwise sigmoid alignment (zero cross-modal contamination).
    Accepts ONLY (PIL.Image, atomic phrase) — never VLM drafts or reasoning traces.
    """

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-base",
        verifier_id: Optional[str] = "google/siglip2-base-patch16-384",
        raw_box_threshold: float = 0.05,
        raw_text_threshold: float = 0.05,
        proposal_top_k: int = 5,
        nms_iou_threshold: float = 0.65,
        verify_box_pad: float = 0.15,
        temperature: float = 1.0,
        platt_bias: float = 0.0,
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.verifier_id = verifier_id
        self.raw_box_threshold = raw_box_threshold
        self.raw_text_threshold = raw_text_threshold
        self.proposal_top_k = proposal_top_k
        self.nms_iou_threshold = nms_iou_threshold
        self.verify_box_pad = verify_box_pad
        self.temperature = max(float(temperature), 1e-4)
        self.platt_bias = float(platt_bias)
        self.device = device or self._detect_device()

        self.processor = None
        self.model = None
        self.verifier_processor = None
        self.verifier_model = None
        self.verifier_dtype = torch.float32

    @staticmethod
    def _detect_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load(self) -> None:
        if self.model is None:
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_id
            ).to(self.device)
            self.model.eval()

        if self.verifier_id and self.verifier_model is None:
            self.verifier_dtype = (
                torch.float16 if self.device in {"cuda", "mps"} else torch.float32
            )
            self.verifier_processor = AutoProcessor.from_pretrained(self.verifier_id)
            self.verifier_model = AutoModel.from_pretrained(
                self.verifier_id,
                dtype=self.verifier_dtype,
            ).to(self.device)
            self.verifier_model.eval()

    def unload(self) -> None:
        for attr in ("model", "processor", "verifier_model", "verifier_processor"):
            if getattr(self, attr) is not None:
                setattr(self, attr, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def set_calibration(self, temperature: float, platt_bias: float = 0.0) -> None:
        self.temperature = max(float(temperature), 1e-4)
        self.platt_bias = float(platt_bias)

    def _calibrate(self, raw_logit: float) -> float:
        return _sigmoid((raw_logit + self.platt_bias) / self.temperature)

    def _extract_word_token_groups(
        self, input_ids: torch.Tensor
    ) -> list[tuple[str, list[int]]]:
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
    def _propose_boxes(
        self, rgb_img: Image.Image, clean_phrase: str, max_proposals: int
    ) -> list[tuple[BoundingBox, float, float]]:
        img_w, img_h = rgb_img.size
        inputs = self.processor(
            images=rgb_img,
            text=f"{clean_phrase}.",
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)
        logits = outputs.logits[0]
        pred_boxes = outputs.pred_boxes[0]

        word_groups = self._extract_word_token_groups(inputs.input_ids)
        if not word_groups:
            return []

        word_logits = torch.stack(
            [logits[:, idxs].mean(dim=-1) for _, idxs in word_groups], dim=-1
        )
        query_logits = word_logits.min(dim=-1).values
        raw_probs = torch.sigmoid(query_logits)

        keep_mask = raw_probs >= self.raw_box_threshold
        kept_indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
        if kept_indices.numel() == 0:
            return []

        order = torch.argsort(query_logits[kept_indices], descending=True)
        sorted_indices = kept_indices[order].detach().cpu().tolist()

        # Greedy IoU NMS so SigLIP 2 evaluates distinct spatial regions
        proposals: list[tuple[BoundingBox, float, float]] = []
        for q_idx in sorted_indices:
            cx, cy, bw, bh = pred_boxes[q_idx].detach().cpu().tolist()
            box = BoundingBox(
                x1=max(0.0, (cx - 0.5 * bw) * img_w),
                y1=max(0.0, (cy - 0.5 * bh) * img_h),
                x2=min(float(img_w), (cx + 0.5 * bw) * img_w),
                y2=min(float(img_h), (cy + 0.5 * bh) * img_h),
            )
            if box.width < 2.0 or box.height < 2.0:
                continue
            if any(_box_iou(box, prev_box) >= self.nms_iou_threshold for prev_box, _, _ in proposals):
                continue
            proposals.append(
                (box, float(query_logits[q_idx].item()), float(raw_probs[q_idx].item()))
            )
            if len(proposals) >= max_proposals:
                break
        return proposals

    @torch.inference_mode()
    def _verify_crops_siglip2(
        self, crops: list[Image.Image], clean_phrase: str
    ) -> list[float]:
        # SigLIP 2 was trained with lowercased text padded to max_length=64
        templates = [
            f"a photo of {clean_phrase}",
            f"this shows {clean_phrase}",
        ]
        inputs = self.verifier_processor(
            text=templates,
            images=crops,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        moved_inputs = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                if v.is_floating_point():
                    moved_inputs[k] = v.to(device=self.device, dtype=self.verifier_dtype)
                else:
                    moved_inputs[k] = v.to(device=self.device)
            else:
                moved_inputs[k] = v

        outputs = self.verifier_model(**moved_inputs)
        # logits_per_image: [num_crops, num_templates] (already includes scale + bias)
        crop_logits = outputs.logits_per_image.float().mean(dim=-1)
        return [float(x) for x in crop_logits.detach().cpu().tolist()]

    @torch.inference_mode()
    def detect(
        self,
        image: Image.Image,
        phrase: str,
        top_k: int = 5,
        use_verifier: bool = True,
    ) -> list[DetectionResult]:
        if self.model is None or self.processor is None:
            self.load()

        clean_phrase = phrase.strip().lower().rstrip(".")
        if not clean_phrase:
            return []

        rgb_img = image.convert("RGB")
        n_prop = max(top_k, self.proposal_top_k)
        proposals = self._propose_boxes(rgb_img, clean_phrase, max_proposals=n_prop)
        if not proposals:
            return []

        if use_verifier and self.verifier_model is not None:
            crops = [
                _crop_with_padding(rgb_img, box, pad_ratio=self.verify_box_pad)
                for box, _, _ in proposals
            ]
            ver_logits = self._verify_crops_siglip2(crops, clean_phrase)
            detections = [
                DetectionResult(
                    phrase=clean_phrase,
                    box=box,
                    raw_logit=v_logit,
                    raw_prob=_sigmoid(v_logit),
                    calibrated_prob=self._calibrate(v_logit),
                    detector_prob=det_prob,
                )
                for (box, _, det_prob), v_logit in zip(proposals, ver_logits)
            ]
        else:
            # GroundingDINO-only ablation mode
            detections = [
                DetectionResult(
                    phrase=clean_phrase,
                    box=box,
                    raw_logit=det_logit,
                    raw_prob=det_prob,
                    calibrated_prob=self._calibrate(det_logit),
                    detector_prob=det_prob,
                )
                for box, det_logit, det_prob in proposals
            ]

        detections.sort(key=lambda d: d.raw_logit, reverse=True)
        return detections[:top_k]

    def best_detection(
        self,
        image: Image.Image,
        phrase: str,
        use_verifier: bool = True,
    ) -> Optional[DetectionResult]:
        dets = self.detect(
            image=image, phrase=phrase, top_k=1, use_verifier=use_verifier
        )
        return dets[0] if dets else None