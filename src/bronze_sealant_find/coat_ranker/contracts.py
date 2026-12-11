"""Contracts for bronze sealant ranking gradient accumulation and deterministic top-K scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bronze_sealant_find.alloy_scale.contracts import ScaleSnapshot
from bronze_sealant_find.chloride_gate.contracts import GateArbitrationReport
from bronze_sealant_find.museum_store.contracts import RankerCheckpoint
from bronze_sealant_find.patina_sum.contracts import FinalizedReduction


@dataclass(frozen=True)
class RankedFormula:
    rank: int
    relic_query_id: str
    formula_code: str
    storeroom_id: str
    score: float
    quantized_score: int
    gate_status: str
    gate_factor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "relic_query_id": self.relic_query_id,
            "formula_code": self.formula_code,
            "storeroom_id": self.storeroom_id,
            "score": round(self.score, 8),
            "gate_status": self.gate_status,
            "gate_factor": round(self.gate_factor, 6),
        }


@dataclass(frozen=True)
class GradientUpdateStep:
    step_index: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    grad_weights: tuple[float, float, float, float, float, float]
    grad_bias: float
    new_weights: tuple[float, float, float, float, float, float]
    new_bias: float


@dataclass(frozen=True)
class RankCommitResult:
    commit_token: str
    idempotent_replay: bool
    policy_revision: str
    prior_checkpoint: RankerCheckpoint
    new_checkpoint: RankerCheckpoint
    scale_snapshot: ScaleSnapshot
    gate_report: GateArbitrationReport
    reduction: FinalizedReduction
    update_step: GradientUpdateStep
    pre_ranked: tuple[RankedFormula, ...]
    post_ranked: tuple[RankedFormula, ...]
    commit_status: str = "ACTIVE"
    replay_after_withdrawal: bool = False

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "commit_token": self.commit_token,
            "idempotent_replay": self.idempotent_replay,
            "policy_revision": self.policy_revision,
            "prior_version": self.prior_checkpoint.checkpoint_version,
            "checkpoint_version": self.new_checkpoint.checkpoint_version,
            "commit_status": self.commit_status,
            "replay_after_withdrawal": self.replay_after_withdrawal,
            "weights": list(self.new_checkpoint.weights),
            "bias": self.new_checkpoint.bias,
            "step_count": self.new_checkpoint.step_count,
            "effective_lr": self.update_step.effective_lr,
            "was_clipped": self.update_step.was_clipped,
            "raw_grad_norm": self.update_step.raw_grad_norm,
            "clipped_grad_norm": self.update_step.clipped_grad_norm,
            "quarantined_count": self.gate_report.quarantined_count,
            "active_count": self.reduction.active_count,
            "blank_skipped": self.reduction.blank_skipped,
            "canonical_fingerprint": self.reduction.canonical_fingerprint,
            "ranked_formulas": [item.to_dict() for item in self.post_ranked],
        }
