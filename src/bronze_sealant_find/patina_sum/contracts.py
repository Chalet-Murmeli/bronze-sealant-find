"""Contracts for exact-precision multi-storeroom feature and gradient reduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FIXED_SCALE_EXP: int = 12
FIXED_SCALE_INT: int = 10**FIXED_SCALE_EXP


@dataclass(frozen=True)
class PartialReductionShard:
    shard_label: str
    active_count: int
    blank_skipped: int
    quarantined_skipped: int
    sum_weight_q: int
    sum_weighted_features_q: tuple[int, int, int, int, int, int]
    sum_weighted_score_q: int
    sum_grad_weights_q: tuple[int, int, int, int, int, int]
    sum_grad_bias_q: int
    sum_sq_residual_q: int
    canonical_keys: tuple[tuple[str, str, str, int], ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "shard_label": self.shard_label,
            "active_count": self.active_count,
            "blank_skipped": self.blank_skipped,
            "quarantined_skipped": self.quarantined_skipped,
            "sum_weight": self.sum_weight_q / FIXED_SCALE_INT,
        }


@dataclass(frozen=True)
class FinalizedReduction:
    active_count: int
    blank_skipped: int
    quarantined_skipped: int
    total_effective_weight: float
    mean_scaled_features: tuple[float, float, float, float, float, float]
    mean_protection_score: float
    grad_weights: tuple[float, float, float, float, float, float]
    grad_bias: float
    weighted_mse: float
    canonical_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count,
            "blank_skipped": self.blank_skipped,
            "quarantined_skipped": self.quarantined_skipped,
            "total_effective_weight": self.total_effective_weight,
            "mean_scaled_features": list(self.mean_scaled_features),
            "mean_protection_score": self.mean_protection_score,
            "grad_weights": list(self.grad_weights),
            "grad_bias": self.grad_bias,
            "weighted_mse": self.weighted_mse,
            "canonical_fingerprint": self.canonical_fingerprint,
        }
