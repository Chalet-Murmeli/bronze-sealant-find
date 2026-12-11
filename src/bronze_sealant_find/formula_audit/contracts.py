"""Contracts for pre/post-commit ranking reconciliation and score-drift telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DriftTelemetry:
    max_score_drift: float
    mean_score_drift: float
    weight_delta_l2: float
    bias_delta: float
    topk_overlap_ratio: float
    rank_inversions: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_score_drift": round(self.max_score_drift, 8),
            "mean_score_drift": round(self.mean_score_drift, 8),
            "weight_delta_l2": round(self.weight_delta_l2, 8),
            "bias_delta": round(self.bias_delta, 8),
            "topk_overlap_ratio": round(self.topk_overlap_ratio, 6),
            "rank_inversions": self.rank_inversions,
        }


@dataclass(frozen=True)
class BatchReconciliationSummary:
    commit_token: str
    policy_revision: str
    prior_version: int
    checkpoint_version: int
    verdict: str
    hold_reasons: tuple[str, ...]
    active_count: int
    quarantined_count: int
    quarantine_ratio: float
    telemetry: DriftTelemetry
    canonical_fingerprint: str

    @property
    def is_held(self) -> bool:
        return self.verdict.startswith("HOLD")

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_token": self.commit_token,
            "policy_revision": self.policy_revision,
            "prior_version": self.prior_version,
            "checkpoint_version": self.checkpoint_version,
            "verdict": self.verdict,
            "is_held": self.is_held,
            "hold_reasons": list(self.hold_reasons),
            "active_count": self.active_count,
            "quarantined_count": self.quarantined_count,
            "quarantine_ratio": round(self.quarantine_ratio, 6),
            "telemetry": self.telemetry.to_dict(),
            "canonical_fingerprint": self.canonical_fingerprint,
        }


@dataclass(frozen=True)
class LedgerAuditSnapshot:
    active_policy_revision: str
    latest_checkpoint_version: int
    latest_weights: tuple[float, ...]
    latest_bias: float
    total_commits: int
    active_commits: int
    retracted_commits: int
    rolled_back_commits: int
    quarantined_total: int
    recent_reconciliations: tuple[BatchReconciliationSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_policy_revision": self.active_policy_revision,
            "latest_checkpoint_version": self.latest_checkpoint_version,
            "latest_weights": list(self.latest_weights),
            "latest_bias": self.latest_bias,
            "total_commits": self.total_commits,
            "active_commits": self.active_commits,
            "retracted_commits": self.retracted_commits,
            "rolled_back_commits": self.rolled_back_commits,
            "quarantined_total": self.quarantined_total,
            "recent_reconciliations": [r.to_dict() for r in self.recent_reconciliations],
        }
