"""Pre/post-commit ranking reconciliation, score-drift telemetry, and anomalous batch hold."""

from __future__ import annotations

import math
from typing import Sequence

from bronze_sealant_find.coat_ranker.contracts import RankCommitResult, RankedFormula
from bronze_sealant_find.museum_store.contracts import ConservationPolicy
from bronze_sealant_find.museum_store.service import MuseumLedgerStore

from .contracts import (
    BatchReconciliationSummary,
    DriftTelemetry,
    LedgerAuditSnapshot,
)


class FormulaAuditService:
    """Reconciles pre/post-commit bronze sealant rankings and flags anomalous drift batches."""

    def __init__(
        self,
        store: MuseumLedgerStore,
        max_history: int = 64,
    ) -> None:
        self._store = store
        self._max_history = max_history
        self._history: list[BatchReconciliationSummary] = []

    def clear_history(self) -> None:
        self._history.clear()

    def recent_summaries(self, limit: int = 20) -> tuple[BatchReconciliationSummary, ...]:
        if limit <= 0:
            return ()
        return tuple(self._history[-limit:])

    def compute_drift_telemetry(
        self,
        pre_ranked: Sequence[RankedFormula],
        post_ranked: Sequence[RankedFormula],
        prior_weights: Sequence[float],
        new_weights: Sequence[float],
        prior_bias: float,
        new_bias: float,
    ) -> DriftTelemetry:
        pre_map = {(r.relic_query_id, r.formula_code, r.storeroom_id): r for r in pre_ranked}
        post_map = {(r.relic_query_id, r.formula_code, r.storeroom_id): r for r in post_ranked}

        common_keys = sorted(set(pre_map) & set(post_map))
        drifts = [abs(post_map[k].score - pre_map[k].score) for k in common_keys]
        max_drift = max(drifts) if drifts else 0.0
        mean_drift = (sum(drifts) / len(drifts)) if drifts else 0.0

        union_size = len(set(pre_map) | set(post_map))
        overlap = (len(common_keys) / union_size) if union_size > 0 else 1.0

        inversions = self._count_rank_inversions(pre_ranked, post_ranked)

        sq_delta = sum((nw - pw) * (nw - pw) for pw, nw in zip(prior_weights, new_weights))
        weight_l2 = math.sqrt(sq_delta)
        bias_delta = abs(new_bias - prior_bias)

        return DriftTelemetry(
            max_score_drift=max_drift,
            mean_score_drift=mean_drift,
            weight_delta_l2=weight_l2,
            bias_delta=bias_delta,
            topk_overlap_ratio=overlap,
            rank_inversions=inversions,
        )

    def reconcile_commit(
        self,
        result: RankCommitResult,
        policy: ConservationPolicy | None = None,
        record_history: bool = True,
    ) -> BatchReconciliationSummary:
        pol = policy or self._store.get_policy(result.policy_revision)
        telemetry = self.compute_drift_telemetry(
            pre_ranked=result.pre_ranked,
            post_ranked=result.post_ranked,
            prior_weights=result.prior_checkpoint.weights,
            new_weights=result.new_checkpoint.weights,
            prior_bias=result.prior_checkpoint.bias,
            new_bias=result.new_checkpoint.bias,
        )

        hold_reasons: list[str] = []
        if result.reduction.active_count == 0:
            hold_reasons.append("empty_active_candidate_batch")
        if not result.gate_report.batch_safe:
            hold_reasons.append(
                f"quarantine_ratio_exceeded:{result.gate_report.quarantine_ratio:.3f}"
            )
        if telemetry.max_score_drift > pol.drift_hold_threshold:
            hold_reasons.append(
                f"score_drift_exceeded:{telemetry.max_score_drift:.4f}>{pol.drift_hold_threshold:.4f}"
            )
        if telemetry.weight_delta_l2 > pol.max_grad_norm * pol.base_lr * 2.5:
            hold_reasons.append(f"weight_jump_exceeded:{telemetry.weight_delta_l2:.4f}")

        if not hold_reasons:
            verdict = "APPROVED"
        elif "empty_active_candidate_batch" in hold_reasons:
            verdict = "HOLD_EMPTY_BATCH"
        elif any(r.startswith("quarantine_ratio_exceeded") for r in hold_reasons):
            verdict = "HOLD_HIGH_QUARANTINE"
        else:
            verdict = "HOLD_SCORE_DRIFT"

        summary = BatchReconciliationSummary(
            commit_token=result.commit_token,
            policy_revision=result.policy_revision,
            prior_version=result.prior_checkpoint.checkpoint_version,
            checkpoint_version=result.new_checkpoint.checkpoint_version,
            verdict=verdict,
            hold_reasons=tuple(hold_reasons),
            active_count=result.reduction.active_count,
            quarantined_count=result.gate_report.quarantined_count,
            quarantine_ratio=result.gate_report.quarantine_ratio,
            telemetry=telemetry,
            canonical_fingerprint=result.reduction.canonical_fingerprint,
        )
        if record_history:
            self._history.append(summary)
            if len(self._history) > self._max_history:
                del self._history[: len(self._history) - self._max_history]
        return summary

    def record_dispatch_revision(
        self,
        board: Any,
        change: Any,
        previous_board: Any | None = None,
        *,
        prior_weights: Sequence[float] | None = None,
        new_weights: Sequence[float] | None = None,
        prior_bias: float = 0.0,
        new_bias: float = 0.0,
    ) -> BatchReconciliationSummary:
        """Record a safety-dispatch board revision (late assay / retry) in the audit history.

        This keeps recommendation revisions and reconciliation entries synchronised:
        every persisted dispatch revision appends exactly one reconciliation summary that
        carries the same order token and board fingerprint.
        """
        pre_seq = self._board_to_ranked(previous_board) if previous_board is not None else ()
        post_seq = self._board_to_ranked(board)
        telemetry = self.compute_drift_telemetry(
            pre_seq,
            post_seq,
            prior_weights if prior_weights is not None else (0.0,) * 6,
            new_weights if new_weights is not None else (0.0,) * 6,
            prior_bias,
            new_bias,
        )

        hold_reasons: list[str] = []
        for relic_change in getattr(change, "relic_changes", ()) or ():
            for flip in getattr(relic_change, "safety_tier_flips", ()) or ():
                hold_reasons.append(
                    f"safety_tier_flip:{flip.get('relic_query_id', relic_change.relic_query_id)}:"
                    f"{flip.get('formula_code')}:{flip.get('from_tier')}->{flip.get('to_tier')}"
                )
            if getattr(relic_change, "previous_primary_tier", None) != getattr(
                relic_change, "new_primary_tier", None
            ) and relic_change.previous_primary_code is not None:
                hold_reasons.append(
                    f"primary_safety_change:{relic_change.relic_query_id}:"
                    f"{relic_change.previous_primary_code}({relic_change.previous_primary_tier})->"
                    f"{relic_change.new_primary_code}({relic_change.new_primary_tier})"
                )

        if hold_reasons:
            verdict = "DISPATCH_SAFETY_UPDATED"
        elif change is not None and getattr(change, "from_revision", None) is not None:
            verdict = "DISPATCH_REBUILT"
        else:
            verdict = "DISPATCH_PUBLISHED"

        total_recs = sum(len(relic.recommendations) for relic in board.relics)
        quarantined = sum(
            1
            for relic in board.relics
            for rec in relic.recommendations
            if rec.gate_status == "QUARANTINED"
        )
        prior_version = (
            previous_board.checkpoint_version if previous_board is not None else board.checkpoint_version
        )
        summary = BatchReconciliationSummary(
            commit_token=board.order_token,
            policy_revision=board.policy_revision,
            prior_version=prior_version,
            checkpoint_version=board.checkpoint_version,
            verdict=verdict,
            hold_reasons=tuple(hold_reasons),
            active_count=total_recs,
            quarantined_count=quarantined,
            quarantine_ratio=(quarantined / total_recs) if total_recs else 0.0,
            telemetry=telemetry,
            canonical_fingerprint=board.fingerprint,
        )
        self._history.append(summary)
        if len(self._history) > self._max_history:
            del self._history[: len(self._history) - self._max_history]
        return summary

    @staticmethod
    def _board_to_ranked(board: Any) -> tuple[RankedFormula, ...]:
        """Flatten a DispatchBoard into RankedFormula records for drift telemetry."""
        ranked: list[RankedFormula] = []
        idx = 0
        for relic in board.relics:
            for rec in relic.recommendations:
                idx += 1
                ranked.append(
                    RankedFormula(
                        rank=idx,
                        relic_query_id=rec.relic_query_id,
                        formula_code=rec.formula_code,
                        storeroom_id=rec.storeroom_id,
                        score=float(rec.score),
                        quantized_score=int(rec.quantized_score),
                        gate_status=rec.gate_status,
                        gate_factor=float(rec.gate_factor),
                    )
                )
        return tuple(ranked)

    def build_ledger_snapshot(self, recent_limit: int = 10) -> LedgerAuditSnapshot:
        active_pol = self._store.get_active_policy()
        latest_ckpt = self._store.get_latest_checkpoint()
        logs = self._store.list_commit_logs()
        quarantines = self._store.list_quarantined_relics(limit=500)

        active_cnt = sum(1 for item in logs if item.status == "ACTIVE")
        retracted_cnt = sum(1 for item in logs if item.status == "RETRACTED")
        rolled_back_cnt = sum(1 for item in logs if item.status == "ROLLED_BACK")

        return LedgerAuditSnapshot(
            active_policy_revision=active_pol.policy_revision,
            latest_checkpoint_version=latest_ckpt.checkpoint_version,
            latest_weights=latest_ckpt.weights,
            latest_bias=latest_ckpt.bias,
            total_commits=len(logs),
            active_commits=active_cnt,
            retracted_commits=retracted_cnt,
            rolled_back_commits=rolled_back_cnt,
            quarantined_total=len(quarantines),
            recent_reconciliations=self.recent_summaries(limit=recent_limit),
        )

    @staticmethod
    def _count_rank_inversions(
        pre_ranked: Sequence[RankedFormula],
        post_ranked: Sequence[RankedFormula],
    ) -> int:
        post_pos = {
            (r.relic_query_id, r.formula_code, r.storeroom_id): idx
            for idx, r in enumerate(post_ranked)
        }
        seq = [
            post_pos[(r.relic_query_id, r.formula_code, r.storeroom_id)]
            for r in pre_ranked
            if (r.relic_query_id, r.formula_code, r.storeroom_id) in post_pos
        ]
        inversions = 0
        for i in range(len(seq)):
            for j in range(i + 1, len(seq)):
                if seq[i] > seq[j]:
                    inversions += 1
        return inversions
