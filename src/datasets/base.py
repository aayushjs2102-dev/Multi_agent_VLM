from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass
class BenchmarkSample:
    sample_id: str
    dataset: str
    image_path: str
    question: str
    ground_truth: str
    category: str = "default"
    meta: dict[str, Any] = field(default_factory=dict)

    def load_image(self) -> Image.Image:
        return Image.open(Path(self.image_path)).convert("RGB")