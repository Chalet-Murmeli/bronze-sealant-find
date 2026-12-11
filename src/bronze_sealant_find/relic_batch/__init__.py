"""Public facade for bronze assay micro-batch slicing and blank-slot masking."""

from .contracts import (
    FEATURE_NAMES,
    AssayCandidate,
    BatchPlanSummary,
    MicroBatchSlice,
    TaggedCandidate,
)
from .service import RelicBatchPlanner

__all__ = [
    "AssayCandidate",
    "BatchPlanSummary",
    "FEATURE_NAMES",
    "MicroBatchSlice",
    "RelicBatchPlanner",
    "TaggedCandidate",
]
