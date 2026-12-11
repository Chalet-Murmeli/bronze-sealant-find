"""Contracts for active bronze-disease chloride-spike detection and quarantine arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bronze_sealant_find.alloy_scale.contracts import ScaledCandidate
from bronze_sealant_find.museum_store.contracts import QuarantineRecord


@dataclass(frozen=True)
class GatePolicyLimits:
    chloride_alarm_ppm: float = 650.0
    rh_alarm_pct: float = 62.0
    mad_z_limit: float = 3.5
    severe_multiplier: float = 1.6
    extreme_multiplier: float = 2.5
    max_quarantine_ratio: float = 0.55


@dataclass(frozen=True)
class GatedCandidate:
    scaled: ScaledCandidate
    gate_status: str
    gate_factor: float
    effective_weight: float
    chloride_mad_z: float
    severity_score: float
    reason: str

    @property
    def is_quarantined(self) -> bool:
        return self.gate_status == "QUARANTINED"

    def to_summary_dict(self) -> dict[str, Any]:
        c = self.scaled.candidate
        return {
            "relic_query_id": c.relic_query_id,
            "formula_code": c.formula_code,
            "storeroom_id": c.storeroom_id,
            "gate_status": self.gate_status,
            "gate_factor": round(self.gate_factor, 6),
            "effective_weight": round(self.effective_weight, 6),
            "chloride_mad_z": round(self.chloride_mad_z, 4),
            "severity_score": round(self.severity_score, 4),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateArbitrationReport:
    policy_revision: str
    total_evaluated: int
    passed_count: int
    downweighted_count: int
    quarantined_count: int
    quarantine_ratio: float
    batch_safe: bool
    median_chloride_ppm: float
    mad_chloride_ppm: float
    gated_candidates: tuple[GatedCandidate, ...]
    quarantine_records: tuple[QuarantineRecord, ...]
