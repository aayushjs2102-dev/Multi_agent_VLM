from __future__ import annotations

import sys
import time
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import torch
import yaml
from PIL import Image, ImageDraw

# Ensure repo root is importable when executed as `python scripts/run_smoke_test.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.grounder_wrapper import BlindGroundingDINOWrapper
from src.models.vlm_wrapper import Qwen3VLWrapper


def get_peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    return 0.0


def load_test_image() -> Image.Image:
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    try:
        with urlopen(url, timeout=10) as resp:
            return Image.open(BytesIO(resp.read())).convert("RGB")
    except Exception:
        # Offline fallback: high-res synthetic image to verify resizing & memory safety
        img = Image.new("RGB", (2048, 1536), color=(230, 230, 230))
        draw = ImageDraw.Draw(img)
        draw.rectangle([300, 400, 900, 1100], fill=(200, 40, 40))
        draw.ellipse([1200, 500, 1700, 1000], fill=(40, 90, 200))
        return img


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    mcfg = cfg["models"]
    gcfg = cfg["grounding"]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    img = load_test_image()
    print(f"[INFO] Test image loaded: {img.size[0]}x{img.size[1]}")

    # --- Test 1: Qwen3-VL-4B-Instruct + Predictive Entropy H(A_0) ---
    t0 = time.perf_counter()
    vlm = Qwen3VLWrapper(
        model_id=mcfg["vlm_id"],
        load_in_4bit=mcfg["vlm_load_in_4bit"],
        attn_implementation=mcfg["vlm_attn_implementation"],
        max_image_side=mcfg["vlm_max_image_side"],
        min_pixels=mcfg["vlm_min_pixels"],
        max_pixels=mcfg["vlm_max_pixels"],
    )
    vlm.load()
    vlm_out = vlm.generate(
        prompt="List the main objects visible in this image in one short sentence.",
        image=img,
        max_new_tokens=64,
        return_entropy=True,
    )
    vlm_time = time.perf_counter() - t0
    vram_after_vlm = get_peak_vram_mb()

    print(f"[VLM] Output: {vlm_out.text}")
    print(
        f"[VLM] Tokens: {vlm_out.num_tokens} | "
        f"H(A_0): {vlm_out.predictive_entropy:.4f} | "
        f"Time: {vlm_time:.2f}s | Peak VRAM: {vram_after_vlm:.1f} MB"
    )

    # --- Test 2: Co-resident GroundingDINO raw logit extraction ---
    t1 = time.perf_counter()
    grounder = BlindGroundingDINOWrapper(
        model_id=mcfg["grounder_id"],
        verifier_id=mcfg["verifier_id"],
        raw_box_threshold=gcfg["raw_box_threshold"],
        raw_text_threshold=gcfg["raw_text_threshold"],
        proposal_top_k=gcfg["proposal_top_k"],
        nms_iou_threshold=gcfg["nms_iou_threshold"],
        verify_box_pad=gcfg["verify_box_pad"],
        temperature=gcfg["temperature"],
        platt_bias=gcfg["platt_bias"],
    )
    grounder.load()

    test_phrases = ["cat", "striped cat", "remote control", "pink couch", "red bicycle", "blue dog"]
    for phrase in test_phrases:
        det_ver = grounder.best_detection(img, phrase, use_verifier=True)
        det_only = grounder.best_detection(img, phrase, use_verifier=False)
        v_str = f"logit={det_ver.raw_logit:+6.2f} (p={det_ver.raw_prob:.4f})" if det_ver else "NO DET"
        d_str = f"p={det_only.raw_prob:.3f}" if det_only else "NO DET"
        print(f"[GROUNDER] '{phrase:14s}' | GDINO+SigLIP2: {v_str:25s} | GDINO-only: {d_str}")

    grounder_time = time.perf_counter() - t1
    peak_total = get_peak_vram_mb()
    print(f"[GROUNDER] Time: {grounder_time:.2f}s | Co-resident Peak VRAM: {peak_total:.1f} MB")

    # --- Test 3: Clean unload check ---
    vlm.unload()
    grounder.unload()
    if torch.cuda.is_available():
        post_unload = torch.cuda.memory_allocated() / (1024.0 ** 2)
        print(f"[MEMORY] Post-unload allocated VRAM: {post_unload:.1f} MB")

    assert vlm_out.num_tokens > 0, "VLM returned empty response."
    assert vlm_out.predictive_entropy is not None, "Entropy failed to compute."
    if torch.cuda.is_available():
        assert peak_total < 12288.0, f"Peak VRAM {peak_total:.1f} MB exceeded 12 GB gate!"
    print("\n[PASS] Stage 0 Go/No-Go Gate cleared.")


if __name__ == "__main__":
    main()