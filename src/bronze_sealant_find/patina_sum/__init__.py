"""Public facade for exact-precision multi-storeroom feature and gradient reduction."""

from .contracts import (
    FIXED_SCALE_EXP,
    FIXED_SCALE_INT,
    FinalizedReduction,
    PartialReductionShard,
)
from .service import PatinaDeterministicReducer

__all__ = [
    "FIXED_SCALE_EXP",
    "FIXED_SCALE_INT",
    "FinalizedReduction",
    "PartialReductionShard",
    "PatinaDeterministicReducer",
]
