from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import torch
from tqdm import tqdm

from src.datasets.base import BenchmarkSample
from src.models.vlm_wrapper import Qwen3VLWrapper
from src.schemas import PipelineTrace


def _format_task_prompt(sample: BenchmarkSample) -> str:
    if sample.dataset == "pope":
        return (
            f"{sample.question}\n"
            "Start with 'Yes' or 'No', followed by one short sentence stating the visual evidence."
        )
    if sample.dataset == "vstar":
        return (
            f"{sample.question}\n"
            "Start with the single option letter (A, B, C, or D), followed by one short sentence explaining why."
        )
    return sample.question


def _format_critique_prompt(sample: BenchmarkSample, draft: str) -> str:
    return (
        f"Question: {sample.question}\n"
        f"Proposed Answer: {draft}\n\n"
        "Carefully re-examine the image and critique the proposed answer. "
        "Identify any objects, attributes, or spatial relations in the proposed answer that may be hallucinated or unsupported. "
        "Keep your critique concise (2-3 sentences)."
    )


def _format_revise_prompt(sample: BenchmarkSample, draft: str, critique: str) -> str:
    format_hint = (
        "Start with 'Yes' or 'No', followed by one short sentence."
        if sample.dataset == "pope"
        else "Start with the single option letter (A, B, C, or D), followed by one short sentence."
    )
    return (
        f"Question: {sample.question}\n"
        f"Initial Answer: {draft}\n"
        f"Critic Review: {critique}\n\n"
        f"Produce your final revised answer based strictly on the image. {format_hint}"
    )


def load_completed_traces(jsonl_path: Path) -> dict[str, PipelineTrace]:
    completed: dict[str, PipelineTrace] = {}
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                trace = PipelineTrace.model_validate_json(line)
                completed[trace.sample_id] = trace
            except Exception:
                continue
    return completed


def _peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    return 0.0


class BenchmarkPipeline:
    def __init__(self, vlm: Qwen3VLWrapper, max_new_tokens: int = 128) -> None:
        self.vlm = vlm
        self.max_new_tokens = max_new_tokens

    def run_b1(self, sample: BenchmarkSample) -> PipelineTrace:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        img = sample.load_image()
        prompt = _format_task_prompt(sample)
        out = self.vlm.generate(
            prompt=prompt,
            image=img,
            max_new_tokens=self.max_new_tokens,
            return_entropy=True,
        )

        return PipelineTrace(
            sample_id=sample.sample_id,
            dataset=sample.dataset,
            mode="B1",
            image_path=sample.image_path,
            question=sample.question,
            ground_truth=sample.ground_truth,
            draft_answer=out.text,
            draft_entropy=out.predictive_entropy,
            final_answer=out.text,
            latency_sec=time.perf_counter() - t0,
            peak_vram_mb=_peak_vram_mb(),
            meta={"category": sample.category, **sample.meta},
        )

    def run_b2(self, sample: BenchmarkSample) -> PipelineTrace:
        """Homogeneous self-critique debate baseline (Draft -> Self-Critique -> Revise)."""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        img = sample.load_image()

        # Round 1: Initial draft A_0
        draft_out = self.vlm.generate(
            prompt=_format_task_prompt(sample),
            image=img,
            max_new_tokens=self.max_new_tokens,
            return_entropy=True,
        )

        # Round 2: Homogeneous VLM Critic (sees A_0 -> vulnerable to confirmation bias)
        critique_out = self.vlm.generate(
            prompt=_format_critique_prompt(sample, draft_out.text),
            image=img,
            max_new_tokens=self.max_new_tokens,
            return_entropy=False,
        )

        # Round 3: Revision
        final_out = self.vlm.generate(
            prompt=_format_revise_prompt(sample, draft_out.text, critique_out.text),
            image=img,
            max_new_tokens=self.max_new_tokens,
            return_entropy=False,
        )

        return PipelineTrace(
            sample_id=sample.sample_id,
            dataset=sample.dataset,
            mode="B2",
            image_path=sample.image_path,
            question=sample.question,
            ground_truth=sample.ground_truth,
            draft_answer=draft_out.text,
            draft_entropy=draft_out.predictive_entropy,
            final_answer=final_out.text,
            latency_sec=time.perf_counter() - t0,
            peak_vram_mb=_peak_vram_mb(),
            meta={
                "category": sample.category,
                "b2_critique": critique_out.text,
                **sample.meta,
            },
        )

    def run_dataset(
        self,
        samples: list[BenchmarkSample],
        mode: Literal["B1", "B2"],
        output_jsonl: Path,
        run_benchmark.pyresume: bool = True,
    ) -> list[PipelineTrace]:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        existing = load_completed_traces(output_jsonl) if resume else {}
        if not resume and output_jsonl.exists():
            output_jsonl.unlink()

        pending = [s for s in samples if s.sample_id not in existing]
        print(
            f"[RUNNER] Mode={mode} | Total={len(samples)} | "
            f"Cached={len(existing)} | Remaining={len(pending)} | File={output_jsonl}"
        )

        if pending:
            self.vlm.load()
            with output_jsonl.open("a", encoding="utf-8") as f:
                for sample in tqdm(pending, desc=f"{mode}"):
                    trace = self.run_b1(sample) if mode == "B1" else self.run_b2(sample)
                    f.write(trace.model_dump_json() + "\n")
                    f.flush()
                    existing[trace.sample_id] = trace

        return [existing[s.sample_id] for s in samples if s.sample_id in existing]