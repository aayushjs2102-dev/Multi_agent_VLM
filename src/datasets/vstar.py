from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from huggingface_hub import snapshot_download

from src.datasets.base import BenchmarkSample


def extract_mcq_choice(text: str) -> str:
    """Extracts option letter A/B/C/D from a V* Bench prediction."""
    cleaned = text.strip()
    if not cleaned:
        return "unknown"

    # Match leading "(A)", "A.", "A:", or bare "A "
    m = re.match(r"^[\s\*\-\"'\[]*\(?([A-D])\)?(?:[\.\:\)\]\s]|$)", cleaned, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # Match explicit phrasing like "answer is (B)" or "option C"
    m = re.search(
        r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-D])\)?\b",
        cleaned,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).upper()

    # Fallback: first parenthesized option (A)-(D)
    m = re.search(r"\(([A-D])\)", cleaned)
    if m:
        return m.group(1).upper()
    return "unknown"


def evaluate_vstar_predictions(
    preds: list[str], gts: list[str], categories: list[str]
) -> dict[str, float]:
    correct = 0
    unknown = 0
    by_cat: dict[str, list[int]] = {}

    for raw_p, raw_g, cat in zip(preds, gts, categories):
        p = extract_mcq_choice(raw_p)
        g = extract_mcq_choice(raw_g)
        if p == "unknown":
            unknown += 1
        hit = int(p == g and g != "unknown")
        correct += hit
        by_cat.setdefault(cat, []).append(hit)

    total = max(len(gts), 1)
    metrics: dict[str, float] = {
        "n": float(len(gts)),
        "accuracy": correct / total,
        "unknown_rate": unknown / total,
    }
    for cat, hits in sorted(by_cat.items()):
        metrics[f"acc_{cat}"] = sum(hits) / max(len(hits), 1)
    return metrics


def load_vstar_samples(
    local_dir: str | Path = "data/vstar_bench",
    max_samples: Optional[int] = None,
) -> list[BenchmarkSample]:
    """
    Downloads craigwu/vstar_bench preserving full-resolution originals on disk
    for Module 3's deterministic OpenCV cropper.
    """
    root = Path(local_dir)
    if not (root / "test_questions.jsonl").exists():
        snapshot_download(
            repo_id="craigwu/vstar_bench",
            repo_type="dataset",
            local_dir=str(root),
        )

    q_file = root / "test_questions.jsonl"
    samples: list[BenchmarkSample] = []
    with q_file.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            q_id = str(row.get("question_id", idx))
            rel_img = str(row["image"]).lstrip("./")
            img_path = root / rel_img
            if not img_path.exists():
                raise FileNotFoundError(f"Missing V* Bench image: {img_path}")

            question = str(row.get("text") or row.get("question")).strip()
            label = str(row.get("label") or row.get("answer")).strip().upper()
            category = str(row.get("category", "unknown")).strip()

            samples.append(
                BenchmarkSample(
                    sample_id=f"vstar_{q_id}",
                    dataset="vstar",
                    image_path=str(img_path),
                    question=question,
                    ground_truth=label,
                    category=category,
                    meta={"rel_image": rel_img},
                )
            )
            if max_samples is not None and len(samples) >= max_samples:
                break
    return samples