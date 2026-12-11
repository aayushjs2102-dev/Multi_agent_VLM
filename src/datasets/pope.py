from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path
from typing import Literal

from datasets import load_dataset
from PIL import Image

from src.datasets.base import BenchmarkSample


def extract_yes_no(text: str) -> str:
    """Deterministic binary parser prioritizing the leading decision token."""
    cleaned = text.strip().lower()
    if not cleaned:
        return "unknown"

    # Strip leading markdown / punctuation
    cleaned_lead = re.sub(r"^[\s\*\-\"'\(\[]+", "", cleaned)
    m = re.match(r"^(yes|no)\b", cleaned_lead)
    if m:
        return m.group(1)

    # Secondary check on the first sentence only
    first_sent = re.split(r"[\.\!\?\n]", cleaned_lead)[0]
    has_yes = bool(re.search(r"\byes\b", first_sent))
    has_no = bool(re.search(r"\bno\b", first_sent))
    if has_yes and not has_no:
        return "yes"
    if has_no and not has_yes:
        return "no"
    return "unknown"


def evaluate_pope_predictions(
    preds: list[str], gts: list[str]
) -> dict[str, float]:
    tp = fp = tn = fn = unknown = 0
    for raw_p, raw_g in zip(preds, gts):
        p = extract_yes_no(raw_p)
        g = raw_g.strip().lower()
        if p == "unknown":
            unknown += 1
            if g == "yes":
                fn += 1
            else:
                fp += 1
            continue
        if p == "yes" and g == "yes":
            tp += 1
        elif p == "yes" and g == "no":
            fp += 1
        elif p == "no" and g == "no":
            tn += 1
        elif p == "no" and g == "yes":
            fn += 1

    total = max(len(gts), 1)
    acc = (tp + tn) / total
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec) / max(prec + rec, 1e-12)
    yes_ratio = (tp + fp) / total
    return {
        "n": float(len(gts)),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "yes_ratio": yes_ratio,
        "unknown_rate": unknown / total,
    }


def _cache_image(img: Image.Image, cache_dir: Path, img_key: str) -> str:
    safe_key = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", img_key)
    out_path = cache_dir / f"{safe_key}.jpg"
    if not out_path.exists():
        img.convert("RGB").save(out_path, format="JPEG", quality=95)
    return str(out_path)


def load_pope_samples(
    pope_split: Literal["adversarial", "popular", "random"] = "adversarial",
    split_role: Literal["cal", "test", "all"] = "test",
    cal_size: int = 200,
    max_samples: int = 500,
    seed: int = 42,
    cache_dir: str | Path = "data/pope_images",
) -> list[BenchmarkSample]:
    """
    Loads lmms-lab/POPE and creates a deterministic, stratified cal/test partition
    so Stage 3 Platt calibration (cal_size=200) never leaks into test metrics.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    # lmms-lab/POPE stores all splits under config "Full" (or default test with category column)
    try:
        ds = load_dataset("lmms-lab/POPE", "Full", split="test")
    except Exception:
        ds = load_dataset("lmms-lab/POPE", split="test")

    # Filter to requested POPE category (adversarial / popular / random)
    cat_indices = [
        idx
        for idx, cat in enumerate(ds["category"])
        if str(cat).strip().lower() == pope_split
    ]
    if not cat_indices:
        cat_indices = list(range(len(ds)))

    # Stratified shuffle (preserve 50/50 yes/no balance in both cal and test)
    yes_idx = [i for i in cat_indices if str(ds[i]["answer"]).strip().lower() == "yes"]
    no_idx = [i for i in cat_indices if str(ds[i]["answer"]).strip().lower() == "no"]
    rng = random.Random(seed)
    rng.shuffle(yes_idx)
    rng.shuffle(no_idx)

    # Interleave yes/no deterministically
    interleaved: list[int] = []
    for y_i, n_i in zip(yes_idx, no_idx):
        interleaved.extend([y_i, n_i])

    if split_role == "cal":
        chosen = interleaved[:cal_size]
    elif split_role == "test":
        chosen = interleaved[cal_size : cal_size + max_samples]
    else:
        chosen = interleaved[:max_samples]

    samples: list[BenchmarkSample] = []
    for idx in chosen:
        row = ds[idx]
        q_id = str(row.get("question_id", idx))
        img_source = str(row.get("image_source", ""))
        if not img_source:
            img_source = hashlib.md5(f"{pope_split}_{idx}".encode()).hexdigest()[:12]
        img_path = _cache_image(row["image"], cache_path, img_source)

        samples.append(
            BenchmarkSample(
                sample_id=f"pope_{pope_split}_{q_id}",
                dataset="pope",
                image_path=img_path,
                question=str(row["question"]).strip(),
                ground_truth=str(row["answer"]).strip().lower(),
                category=pope_split,
                meta={"image_source": img_source, "split_role": split_role},
            )
        )
    return samples