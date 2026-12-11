"""Public facade for shift-invariant bronze alloy/sealant feature scaling."""

from .contracts import (
    ScaleSnapshot,
    ScaledCandidate,
    ScalingOutcome,
    SentinelHit,
    XrfSentinelRule,
)
from .service import AlloyFeatureScaler

__all__ = [
    "AlloyFeatureScaler",
    "ScaleSnapshot",
    "ScaledCandidate",
    "ScalingOutcome",
    "SentinelHit",
    "XrfSentinelRule",
]
