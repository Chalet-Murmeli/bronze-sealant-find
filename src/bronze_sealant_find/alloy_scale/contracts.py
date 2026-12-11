"""Contracts for shift-invariant bronze alloy/sealant feature scaling and XRF sentinel isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bronze_sealant_find.relic_batch.contracts import FEATURE_NAMES, AssayCandidate


@dataclass(frozen=True)
class XrfSentinelRule:
    min_bounds: tuple[float, ...] = (0.1, 0.0, 0.0, 0.0, 0.0, 0.0)
    max_bounds: tuple[float, ...] = (500.0, 5e7, 5e7, 100.0, 100.0, 100.0)
    sentinel_codes: tuple[float, ...] = (-999.0, -9999.0, -1.0)
    variance_eps: float = 1e-12


@dataclass(frozen=True)
class SentinelHit:
    relic_query_id: str
    formula_code: str
    storeroom_id: str
    feature_name: str
    raw_value: float
    reason: str


@dataclass(frozen=True)
class ScaleSnapshot:
    policy_revision: str
    sample_count: int
    total_weight: float
    anchors: tuple[float, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    zero_var_dims: tuple[str, ...]
    sentinel_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_revision": self.policy_revision,
            "sample_count": self.sample_count,
            "total_weight": self.total_weight,
            "anchors": list(self.anchors),
            "means": list(self.means),
            "stds": list(self.stds),
            "zero_var_dims": list(self.zero_var_dims),
            "sentinel_count": self.sentinel_count,
        }


@dataclass(frozen=True)
class ScaledCandidate:
    candidate: AssayCandidate
    scaled_features: tuple[float, float, float, float, float, float]
    is_valid: bool
    sentinel_reason: str = ""


@dataclass(frozen=True)
class ScalingOutcome:
    snapshot: ScaleSnapshot
    scaled_candidates: tuple[ScaledCandidate, ...]
    sentinel_hits: tuple[SentinelHit, ...]

    @property
    def valid_candidates(self) -> list[ScaledCandidate]:
        return [item for item in self.scaled_candidates if item.is_valid]

    def feature_name_at(self, idx: int) -> str:
        return FEATURE_NAMES[idx]
