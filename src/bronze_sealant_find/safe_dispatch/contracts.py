"""Contracts for safety-first per-relic recommendation dispatch and early release."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Safety tiers are ordered from safest to most hazardous. The tier is the PRIMARY
# ordering key inside every relic board: a hazardous formula can never rank ahead of
# a safe formula for the same relic, regardless of its raw model score.
SAFE = "SAFE"
CAUTION = "CAUTION"
HIGH_RISK = "HIGH_RISK"
UNVERIFIED = "UNVERIFIED"

TIER_ORDER: tuple[str, ...] = (SAFE, CAUTION, HIGH_RISK, UNVERIFIED)
TIER_RANK: dict[str, int] = {tier: idx for idx, tier in enumerate(TIER_ORDER)}

# Release states decided by the dispatch policy for each relic.
RELEASE_READY = "READY"                  # all lab evidence in, final board
RELEASE_PROVISIONAL = "PROVISIONAL"      # safe pick available, partial evidence -> early release
RELEASE_PENDING = "PENDING_LAB"          # evidence missing, nothing safe to hand over
RELEASE_BLOCKED_NO_SAFE = "BLOCKED_NO_SAFE"      # relic has candidates but none adjudicated safe
RELEASE_BLOCKED_HIGH_RISK = "BLOCKED_HIGH_RISK"  # only hazardous/unverified formulas
RELEASE_WITHDRAWN = "WITHDRAWN"          # publication withdrawn by rollback/retraction

DELIVERY_FINAL = "FINAL"
DELIVERY_EARLY = "EARLY_RELEASE"
DELIVERY_WITHHELD = "WITHHELD"

PUBLICATION_PUBLISHED = "PUBLISHED"
PUBLICATION_WITHDRAWN = "WITHDRAWN"
PUBLICATION_SUPERSEDED = "SUPERSEDED"


def normalize_safety_verdict(raw: str | None) -> str:
    """Map free-form safety annotations onto the four canonical tiers."""
    if not raw:
        return ""
    token = str(raw).strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "SAFE": SAFE,
        "SAFE_FORMULA": SAFE,
        "SAFE_RECIPE": SAFE,
        "OK": SAFE,
        "PASS": SAFE,
        "PASSED": SAFE,
        "LOW_RISK": SAFE,
        "SECURE": SAFE,
        "CONSERVATION_SAFE": SAFE,
        "CAUTION": CAUTION,
        "CAUTIONARY": CAUTION,
        "DOWNWEIGHTED": CAUTION,
        "MODERATE": CAUTION,
        "MEDIUM_RISK": CAUTION,
        "MODERATE_RISK": CAUTION,
        "WATCH": CAUTION,
        "ELEVATED_RISK": CAUTION,
        "HIGH_RISK": HIGH_RISK,
        "HIGH": HIGH_RISK,
        "RISKY": HIGH_RISK,
        "RISK": HIGH_RISK,
        "DANGER": HIGH_RISK,
        "HAZARDOUS": HIGH_RISK,
        "QUARANTINED": HIGH_RISK,
        "BLOCKED": HIGH_RISK,
        "REJECTED": HIGH_RISK,
        "UNVERIFIED": UNVERIFIED,
        "UNKNOWN": UNVERIFIED,
        "PENDING": UNVERIFIED,
        "LAB_PENDING": UNVERIFIED,
    }
    return aliases.get(token, "")


@dataclass(frozen=True)
class DispatchPolicy:
    """Tunable safety/release decision policy (deterministic, pinned to a strategy)."""

    per_relic_top_k: int = 0          # 0 = keep every candidate per relic
    allow_provisional_release: bool = True
    # A relic with at least one SAFE formula always gets that formula as primary.
    require_safe_primary_for_delivery: bool = True
    # Resource guardrails for staged/parity runs.
    max_board_items: int = 200_000
    max_parity_elapsed_ms: float = 15_000.0
    max_parity_peak_kib: float = 65_536.0

    def validated(self) -> "DispatchPolicy":
        if self.per_relic_top_k < 0:
            raise ValueError("per_relic_top_k must be >= 0")
        if self.max_board_items < 1:
            raise ValueError("max_board_items must be >= 1")
        return self


@dataclass(frozen=True)
class FormulaRecommendation:
    """One ranked formula inside a relic dispatch board."""

    rank: int
    relic_query_id: str
    formula_code: str
    storeroom_id: str
    score: float
    quantized_score: int
    tier: str
    gate_status: str
    gate_factor: float
    severity_score: float
    reason: str
    explicit_verdict: str = ""

    @property
    def is_safe(self) -> bool:
        return self.tier == SAFE

    @property
    def is_high_risk(self) -> bool:
        return self.tier == HIGH_RISK

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "relic_query_id": self.relic_query_id,
            "formula_code": self.formula_code,
            "storeroom_id": self.storeroom_id,
            "score": round(self.score, 8),
            "quantized_score": self.quantized_score,
            "safety_tier": self.tier,
            "safe": self.is_safe,
            "gate_status": self.gate_status,
            "gate_factor": round(self.gate_factor, 6),
            "severity_score": round(self.severity_score, 4),
            "reason": self.reason,
            "explicit_safety_verdict": self.explicit_verdict,
        }


@dataclass(frozen=True)
class RelicDispatch:
    """Per-relic safety-first recommendation list plus the release decision."""

    relic_query_id: str
    release_state: str
    delivery_class: str
    deliverable: bool
    primary: FormulaRecommendation | None
    recommendations: tuple[FormulaRecommendation, ...]
    safe_formula_codes: tuple[str, ...]
    pending_assay_count: int
    reasons: tuple[str, ...]
    fingerprint: str

    @property
    def primary_is_safe(self) -> bool:
        return self.primary is not None and self.primary.is_safe

    def to_dict(self) -> dict[str, Any]:
        return {
            "relic_query_id": self.relic_query_id,
            "release_state": self.release_state,
            "delivery_class": self.delivery_class,
            "deliverable": self.deliverable,
            "primary_recommendation": self.primary.to_dict() if self.primary is not None else None,
            "primary_is_safe": self.primary_is_safe,
            "recommendations": [item.to_dict() for item in self.recommendations],
            "safe_formula_codes": list(self.safe_formula_codes),
            "safe_formula_count": len(self.safe_formula_codes),
            "pending_assay_count": self.pending_assay_count,
            "reasons": list(self.reasons),
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class RelicChange:
    relic_query_id: str
    previous_primary_code: str | None
    new_primary_code: str | None
    previous_primary_tier: str | None
    new_primary_tier: str | None
    safety_tier_flips: tuple[dict[str, Any], ...]
    order_changed: bool
    added_formula_codes: tuple[str, ...]
    removed_formula_codes: tuple[str, ...]

    @property
    def has_safety_change(self) -> bool:
        return bool(self.safety_tier_flips) or (
            self.previous_primary_tier != self.new_primary_tier
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "relic_query_id": self.relic_query_id,
            "previous_primary_code": self.previous_primary_code,
            "new_primary_code": self.new_primary_code,
            "previous_primary_tier": self.previous_primary_tier,
            "new_primary_tier": self.new_primary_tier,
            "safety_tier_flips": list(self.safety_tier_flips),
            "order_changed": self.order_changed,
            "added_formula_codes": list(self.added_formula_codes),
            "removed_formula_codes": list(self.removed_formula_codes),
            "has_safety_change": self.has_safety_change,
        }


@dataclass(frozen=True)
class BoardChange:
    order_token: str
    from_revision: int | None
    to_revision: int
    relic_changes: tuple[RelicChange, ...]

    @property
    def has_safety_change(self) -> bool:
        return any(change.has_safety_change for change in self.relic_changes)

    @property
    def changed_relic_count(self) -> int:
        return sum(
            1
            for change in self.relic_changes
            if change.order_changed or change.has_safety_change or change.added_formula_codes
            or change.removed_formula_codes
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_token": self.order_token,
            "from_revision": self.from_revision,
            "to_revision": self.to_revision,
            "has_safety_change": self.has_safety_change,
            "changed_relic_count": self.changed_relic_count,
            "relic_changes": [change.to_dict() for change in self.relic_changes],
        }


@dataclass(frozen=True)
class DispatchBoard:
    order_token: str
    revision: int
    policy_revision: str
    checkpoint_version: int
    created_ts: int
    relics: tuple[RelicDispatch, ...]
    early_releases: tuple[FormulaRecommendation, ...]
    final_releases: tuple[FormulaRecommendation, ...]
    withheld_relic_ids: tuple[str, ...]
    change: BoardChange | None
    fingerprint: str
    request_fingerprint: str
    idempotent_replay: bool = False
    retry_after_withdrawal: bool = False
    invariants: dict[str, bool] = field(default_factory=dict)

    @property
    def deliverable_recommendations(self) -> tuple[FormulaRecommendation, ...]:
        return self.final_releases + self.early_releases

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_token": self.order_token,
            "revision": self.revision,
            "policy_revision": self.policy_revision,
            "checkpoint_version": self.checkpoint_version,
            "created_ts": self.created_ts,
            "idempotent_replay": self.idempotent_replay,
            "retry_after_withdrawal": self.retry_after_withdrawal,
            "relic_count": len(self.relics),
            "deliverable_count": len(self.deliverable_recommendations),
            "final_release_count": len(self.final_releases),
            "early_release_count": len(self.early_releases),
            "withheld_relics": list(self.withheld_relic_ids),
            "early_releases": [item.to_dict() for item in self.early_releases],
            "final_releases": [item.to_dict() for item in self.final_releases],
            "relics": [relic.to_dict() for relic in self.relics],
            "change": self.change.to_dict() if self.change is not None else None,
            "fingerprint": self.fingerprint,
            "request_fingerprint": self.request_fingerprint,
            "invariants": dict(self.invariants),
        }


@dataclass(frozen=True)
class DispatchParityReport:
    item_count: int
    batch_count: int
    parity_exact: bool
    board_signature_whole: str
    board_signature_staged: str
    max_quantized_score_diff: int
    elapsed_ms: float
    peak_kib: float
    bytes_per_item: float
    memory_bounded: bool
    latency_bounded: bool
    resource_caps: dict[str, float]

    @property
    def passed(self) -> bool:
        return self.parity_exact and self.memory_bounded and self.latency_bounded

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_count": self.item_count,
            "batch_count": self.batch_count,
            "parity_exact": self.parity_exact,
            "board_signature_whole": self.board_signature_whole,
            "board_signature_staged": self.board_signature_staged,
            "max_quantized_score_diff": self.max_quantized_score_diff,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "peak_kib": round(self.peak_kib, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "memory_bounded": self.memory_bounded,
            "latency_bounded": self.latency_bounded,
            "resource_caps": dict(self.resource_caps),
            "passed": self.passed,
        }


class DispatchNotFoundError(KeyError):
    """Raised when a late lab record targets an unknown dispatch order."""
