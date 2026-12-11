"""Contracts for bronze cultural-relic desalination sealant micro-batch candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "cu_sn_ratio",
    "chloride_ppm",
    "patina_thickness_um",
    "inhibitor_bta_pct",
    "resin_conc_wt",
    "rh_exposure_pct",
)


@dataclass(frozen=True)
class AssayCandidate:
    relic_query_id: str
    formula_code: str
    cu_sn_ratio: float
    chloride_ppm: float
    patina_thickness_um: float
    inhibitor_bta_pct: float
    resin_conc_wt: float
    rh_exposure_pct: float
    protection_score: float
    vault_weight: float
    is_blank_formula: bool = False
    assay_ts: int = 0
    storeroom_id: str = "VAULT-MAIN"

    def feature_vector(self) -> tuple[float, float, float, float, float, float]:
        return (
            self.cu_sn_ratio,
            self.chloride_ppm,
            self.patina_thickness_um,
            self.inhibitor_bta_pct,
            self.resin_conc_wt,
            self.rh_exposure_pct,
        )

    def canonical_key(self) -> tuple[str, str, str, int]:
        return (
            self.relic_query_id,
            self.formula_code,
            self.storeroom_id,
            self.assay_ts,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "relic_query_id": self.relic_query_id,
            "formula_code": self.formula_code,
            "storeroom_id": self.storeroom_id,
            "cu_sn_ratio": self.cu_sn_ratio,
            "chloride_ppm": self.chloride_ppm,
            "patina_thickness_um": self.patina_thickness_um,
            "inhibitor_bta_pct": self.inhibitor_bta_pct,
            "resin_conc_wt": self.resin_conc_wt,
            "rh_exposure_pct": self.rh_exposure_pct,
            "protection_score": self.protection_score,
            "vault_weight": self.vault_weight,
            "is_blank_formula": self.is_blank_formula,
            "assay_ts": self.assay_ts,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AssayCandidate:
        return cls(
            relic_query_id=str(raw.get("relic_query_id", "")),
            formula_code=str(raw.get("formula_code", "")),
            storeroom_id=str(raw.get("storeroom_id", "VAULT-MAIN")),
            cu_sn_ratio=float(raw.get("cu_sn_ratio", 0.0)),
            chloride_ppm=float(raw.get("chloride_ppm", 0.0)),
            patina_thickness_um=float(raw.get("patina_thickness_um", 0.0)),
            inhibitor_bta_pct=float(raw.get("inhibitor_bta_pct", 0.0)),
            resin_conc_wt=float(raw.get("resin_conc_wt", 0.0)),
            rh_exposure_pct=float(raw.get("rh_exposure_pct", 0.0)),
            protection_score=float(raw.get("protection_score", 0.0)),
            vault_weight=float(raw.get("vault_weight", 1.0)),
            is_blank_formula=bool(raw.get("is_blank_formula", False)),
            assay_ts=int(raw.get("assay_ts", 0)),
        )


@dataclass(frozen=True)
class TaggedCandidate:
    candidate: AssayCandidate
    active_mask: bool
    mask_reason: str


@dataclass(frozen=True)
class MicroBatchSlice:
    slice_index: int
    storeroom_scope: str
    items: tuple[TaggedCandidate, ...]
    active_count: int
    blank_count: int
    expired_count: int


@dataclass(frozen=True)
class BatchPlanSummary:
    total_input: int
    active_count: int
    blank_count: int
    expired_count: int
    zero_weight_count: int
    slice_count: int
    window_cutoff: int | None
    storerooms: tuple[str, ...]
