from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, model_validator


class ClaimType(str, Enum):
    EXIST = "exist"
    ATTR = "attr"
    SPATIAL = "spatial"


class SpatialRelation(str, Enum):
    LEFT_OF = "left_of"
    RIGHT_OF = "right_of"
    ABOVE = "above"
    BELOW = "below"
    INSIDE = "inside"
    ON = "on"
    HOLDING = "holding"


class LedgerState(str, Enum):
    CONFIRMED = "Confirmed"
    CONTESTED = "Contested"
    UNSUPPORTED = "Unsupported"


class BoundingBox(BaseModel):
    """Pixel coordinates [x1, y1, x2, y2] in the original image frame."""
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def area(self) -> float:
        return self.width * self.height


class DetectionResult(BaseModel):
    phrase: str
    box: BoundingBox
    raw_logit: float          # Verifier (SigLIP 2) logit when enabled, else detector logit
    raw_prob: float           # sigmoid(raw_logit)
    calibrated_prob: float    # sigmoid((raw_logit + platt_bias) / temperature)
    detector_prob: float = 0.0


class AtomicClaim(BaseModel):
    claim_id: str
    phrase: str = Field(..., min_length=1)
    claim_type: ClaimType
    is_core: bool = True  # gamma_i in {0, 1}
    # Required only when claim_type == SPATIAL
    subject: Optional[str] = None
    relation: Optional[SpatialRelation] = None
    obj: Optional[str] = None

    @model_validator(mode="after")
    def validate_spatial_fields(self) -> "AtomicClaim":
        if self.claim_type == ClaimType.SPATIAL:
            if not (self.subject and self.relation and self.obj):
                raise ValueError(
                    "Spatial claims require non-empty subject, relation, and obj."
                )
        return self


class CropHopRecord(BaseModel):
    hop: int
    crop_box: BoundingBox
    crop_prob: float
    fused_prob: float
    used_tile_fallback: bool = False


class LedgerEntry(BaseModel):
    claim: AtomicClaim
    best_box: Optional[BoundingBox] = None
    raw_logit: Optional[float] = None
    initial_prob: float = 0.0
    final_prob: float = 0.0
    state: LedgerState = LedgerState.UNSUPPORTED
    hops: list[CropHopRecord] = Field(default_factory=list)


class PipelineTrace(BaseModel):
    sample_id: str
    dataset: str
    mode: Literal["B1", "B2", "B3", "B4"]
    image_path: str
    question: str
    ground_truth: Optional[str] = None
    draft_answer: str = ""
    draft_entropy: Optional[float] = None  # H(A_0)
    claims: list[AtomicClaim] = Field(default_factory=list)
    ledger: list[LedgerEntry] = Field(default_factory=list)
    core_score: Optional[float] = None     # S_core
    abstained: bool = False
    final_answer: str = ""
    latency_sec: float = 0.0
    peak_vram_mb: float = 0.0
    meta: dict[str, Any] = Field(default_factory=dict)