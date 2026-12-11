from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.pope import evaluate_pope_predictions, extract_yes_no, load_pope_samples
from src.datasets.vstar import (
    evaluate_vstar_predictions,
    extract_mcq_choice,
    load_vstar_samples,
)
from src.models.vlm_wrapper import Qwen3VLWrapper
from src.pipeline import BenchmarkPipeline
from src.schemas import PipelineTrace


def _print_b2_flips(traces: list[PipelineTrace], dataset: str) -> None:
    parser = extract_yes_no if dataset == "pope" else extract_mcq_choice
    r2w = w2r = stayed_r = stayed_w = 0
    for t in traces:
        gt = parser(t.ground_truth or "")
        d_ok = parser(t.draft_answer) == gt
        f_ok = parser(t.final_answer) == gt
        if d_ok and f_ok:
            stayed_r += 1
        elif d_ok and not f_ok:
            r2w += 1
        elif not d_ok and f_ok:
            w2r += 1
        else:
            stayed_w += 1
    print(
        f"[B2 FLIP DIAGNOSTIC] stayed_right={stayed_r} | stayed_wrong={stayed_w} | "
        f"wrong->right={w2r} | right->wrong (snowball)={r2w}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["pope", "vstar"], required=True)
    ap.add_argument(
        "--pope-split",
        choices=["adversarial", "popular", "random"],
        default="adversarial",
    )
    ap.add_argument("--split-role", choices=["cal", "test", "all"], default="test")
    ap.add_argument("--mode", choices=["B1", "B2"], required=True)
    ap.add_argument("--max-samples", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--config", type=str, default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    mcfg = cfg["models"]

    if args.dataset == "pope":
        samples = load_pope_samples(
            pope_split=args.pope_split,
            split_role=args.split_role,
            max_samples=args.max_samples,
        )
        out_name = f"pope_{args.pope_split}_{args.split_role}_{args.mode}.jsonl"
    else:
        samples = load_vstar_samples(max_samples=args.max_samples)
        out_name = f"vstar_{args.mode}.jsonl"

    vlm = Qwen3VLWrapper(
        model_id=mcfg["vlm_id"],
        load_in_4bit=mcfg["vlm_load_in_4bit"],
        attn_implementation=mcfg["vlm_attn_implementation"],
        max_image_side=mcfg["vlm_max_image_side"],
        min_pixels=mcfg["vlm_min_pixels"],
        max_pixels=mcfg["vlm_max_pixels"],
    )
    pipe = BenchmarkPipeline(vlm=vlm, max_new_tokens=128)
    traces = pipe.run_dataset(
        samples=samples,
        mode=args.mode,
        output_jsonl=ROOT / "outputs" / out_name,
        resume=args.resume,
    )
    vlm.unload()

    preds = [t.final_answer for t in traces]
    gts = [t.ground_truth or "" for t in traces]
    cats = [str(t.meta.get("category", "unknown")) for t in traces]

    if args.dataset == "pope":
        metrics = evaluate_pope_predictions(preds, gts)
    else:
        metrics = evaluate_vstar_predictions(preds, gts, cats)

    avg_lat = sum(t.latency_sec for t in traces) / max(len(traces), 1)
    peak_vram = max((t.peak_vram_mb for t in traces), default=0.0)

    print(f"\n=== {args.dataset.upper()} | {args.mode} RESULTS ===")
    for k, v in metrics.items():
        print(f"  {k:22s}: {v:.4f}" if k != "n" else f"  {k:22s}: {int(v)}")
    print(f"  {'avg_latency_sec':22s}: {avg_lat:.2f}")
    print(f"  {'peak_vram_mb':22s}: {peak_vram:.1f}")

    if args.mode == "B2":
        _print_b2_flips(traces, args.dataset)


if __name__ == "__main__":
    main()