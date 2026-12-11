"""Ranking gradient accumulation, norm clipping, decay step update, and deterministic top-K scoring."""

from __future__ import annotations

from decimal import Decimal, localcontext
import json
import math
import time
from typing import Sequence

from bronze_sealant_find.alloy_scale.service import AlloyFeatureScaler
from bronze_sealant_find.chloride_gate.contracts import GateArbitrationReport, GatedCandidate
from bronze_sealant_find.chloride_gate.service import ChlorideSafetyGate
from bronze_sealant_find.museum_store.contracts import (
    CommitEnvelope, ConservationPolicy, RankerCheckpoint,
)
from bronze_sealant_find.museum_store.service import MuseumLedgerStore
from bronze_sealant_find.patina_sum.contracts import FinalizedReduction
from bronze_sealant_find.patina_sum.service import PatinaDeterministicReducer
from bronze_sealant_find.relic_batch.contracts import FEATURE_NAMES, AssayCandidate
from bronze_sealant_find.relic_batch.service import RelicBatchPlanner
from bronze_sealant_find.alloy_scale.contracts import ScaleSnapshot

from .contracts import GradientUpdateStep, RankCommitResult, RankedFormula

_DIM_COUNT = len(FEATURE_NAMES)

# Commit log statuses whose cached checkpoint/board was withdrawn by rollback/retraction.
WITHDRAWN_COMMIT_STATUSES: frozenset[str] = frozenset({"ROLLED_BACK", "RETRACTED"})

# Safety-first ordering for the legacy global Top-K: a PASS formula always precedes a
# DOWNWEIGHTED (caution) formula regardless of raw score. QUARANTINED rows are excluded
# from the legacy Top-K entirely (they remain visible in the per-relic dispatch board).
_GATE_SAFETY_RANK: dict[str, int] = {"PASS": 0, "DOWNWEIGHTED": 1}


class SealantRankerEngine:
    """Executes deterministic micro-batch gradient accumulation and top-K bronze sealant ranking."""

    def __init__(
        self,
        store: MuseumLedgerStore,
        planner: RelicBatchPlanner | None = None,
        scaler: AlloyFeatureScaler | None = None,
        gate: ChlorideSafetyGate | None = None,
        reducer: PatinaDeterministicReducer | None = None,
    ) -> None:
        self._store = store
        self._planner = planner or RelicBatchPlanner(default_batch_size=8)
        self._scaler = scaler or AlloyFeatureScaler(store=store)
        self._gate = gate or ChlorideSafetyGate(store=store)
        self._reducer = reducer or PatinaDeterministicReducer()

    @property
    def store(self) -> MuseumLedgerStore:
        return self._store

    @property
    def scaler(self) -> AlloyFeatureScaler:
        return self._scaler

    def compute_update_step(
        self,
        reduction: FinalizedReduction,
        current_weights: Sequence[float],
        current_bias: float,
        step_count: int,
        policy: ConservationPolicy,
    ) -> GradientUpdateStep:
        if len(current_weights) != _DIM_COUNT:
            raise ValueError(f"Expected {_DIM_COUNT} weights, got {len(current_weights)}")
        if reduction.active_count == 0 or reduction.total_effective_weight <= 0.0:
            return GradientUpdateStep(
                step_count, 0.0, 0.0, 0.0, False, (0.0,) * _DIM_COUNT, 0.0,
                tuple(float(w) for w in current_weights), float(current_bias),
            )

        with localcontext() as ctx:
            ctx.prec = 34
            gw = [Decimal(str(g)) for g in reduction.grad_weights]
            gb = Decimal(str(reduction.grad_bias))
            sq_norm = sum((g * g for g in gw), Decimal("0")) + gb * gb
            raw_norm = sq_norm.sqrt() if sq_norm > 0 else Decimal("0")
            max_norm = Decimal(str(policy.max_grad_norm))
            was_clipped = raw_norm > max_norm and raw_norm > 0
            if was_clipped:
                scale = max_norm / raw_norm
                gw = [g * scale for g in gw]
                gb = gb * scale
                clipped_norm = max_norm
            else:
                clipped_norm = raw_norm

            lr = Decimal(str(policy.base_lr)) / (Decimal("1") + Decimal(str(policy.lr_decay)) * Decimal(step_count))
            new_w = tuple(float(Decimal(str(current_weights[i])) - lr * gw[i]) for i in range(_DIM_COUNT))
            new_b = float(Decimal(str(current_bias)) - lr * gb)

        return GradientUpdateStep(
            step_count + 1, float(lr), float(raw_norm), float(clipped_norm), was_clipped,
            tuple(float(v) for v in gw), float(gb), new_w, new_b,
        )

    def score_candidates(
        self,
        gated_candidates: Sequence[GatedCandidate],
        weights: Sequence[float],
        bias: float,
        top_k: int = 5,
    ) -> tuple[RankedFormula, ...]:
        if top_k < 1:
            return ()
        scored: list[tuple[int, int, str, str, str, float, GatedCandidate]] = []
        with localcontext() as ctx:
            ctx.prec = 34
            w_dec = [Decimal(str(w)) for w in weights]
            b_dec = Decimal(str(bias))
            for item in gated_candidates:
                cand = item.scaled.candidate
                if cand.is_blank_formula or not item.scaled.is_valid or item.is_quarantined or item.effective_weight <= 0.0:
                    continue
                pred = b_dec + sum(w_dec[d] * Decimal(str(item.scaled.scaled_features[d])) for d in range(_DIM_COUNT))
                adj = float(pred * Decimal(str(item.gate_factor)))
                if math.isfinite(adj):
                    q_score = self._reducer.quantize_score(adj)
                    safety_rank = _GATE_SAFETY_RANK.get(item.gate_status, 2)
                    scored.append((safety_rank, -q_score, cand.formula_code, cand.storeroom_id, cand.relic_query_id, adj, item))

        scored.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4]))
        return tuple(
            RankedFormula(idx, r[4], r[2], r[3], r[5], -r[1], r[6].gate_status, r[6].gate_factor)
            for idx, r in enumerate(scored[:top_k], start=1)
        )

    def evaluate_without_commit(
        self,
        candidates: Sequence[AssayCandidate],
        *,
        policy: ConservationPolicy | None = None,
        checkpoint: RankerCheckpoint | None = None,
        batch_size: int = 4,
        shard_by_storeroom: bool = False,
        window_cutoff: int | None = None,
        top_k: int = 5,
        commit_token: str = "preview",
    ) -> tuple[
        ScaleSnapshot, GateArbitrationReport, FinalizedReduction, GradientUpdateStep,
        tuple[RankedFormula, ...], tuple[RankedFormula, ...],
    ]:
        active_pol = policy or self._store.get_active_policy()
        base_ckpt = checkpoint or self._store.get_latest_checkpoint()
        if shard_by_storeroom:
            slices, _ = self._planner.shard_by_storeroom(candidates, window_cutoff=window_cutoff)
        else:
            slices, _ = self._planner.build_micro_batches(candidates, batch_size=batch_size, window_cutoff=window_cutoff)

        active_cands = self._planner.extract_active_candidates(slices)
        scaling = self._scaler.fit_transform(active_cands, policy_revision=active_pol.policy_revision)
        gate_report = self._gate.evaluate_batch(scaling.scaled_candidates, commit_token=commit_token, policy=active_pol)
        gated_map = {g.scaled.candidate.canonical_key(): g for g in gate_report.gated_candidates}

        micro_batches = [
            [gated_map[t.candidate.canonical_key()] for t in sl.items if t.active_mask and t.candidate.canonical_key() in gated_map]
            for sl in slices
        ]
        micro_batches = [b for b in micro_batches if b]
        reduction = self._reducer.reduce_micro_batches(micro_batches, base_ckpt.weights, base_ckpt.bias)
        step = self.compute_update_step(reduction, base_ckpt.weights, base_ckpt.bias, base_ckpt.step_count, active_pol)
        pre_ranked = self.score_candidates(gate_report.gated_candidates, base_ckpt.weights, base_ckpt.bias, top_k=top_k)
        post_ranked = self.score_candidates(gate_report.gated_candidates, step.new_weights, step.new_bias, top_k=top_k)
        return (scaling.snapshot, gate_report, reduction, step, pre_ranked, post_ranked)

    def apply_batch_update(
        self,
        candidates: Sequence[AssayCandidate],
        *,
        commit_token: str,
        expected_version: int,
        policy_revision: str | None = None,
        batch_size: int = 4,
        shard_by_storeroom: bool = False,
        window_cutoff: int | None = None,
        top_k: int = 5,
    ) -> RankCommitResult:
        active_pol = self._store.get_active_policy()
        pinned_rev = policy_revision or active_pol.policy_revision
        if pinned_rev != active_pol.policy_revision:
            raise ValueError(f"Policy revision mismatch: pinned {pinned_rev}, active {active_pol.policy_revision}")
        prior_ckpt = self._store.get_latest_checkpoint()
        snap, gate_report, reduction, step, pre_ranked, post_ranked = self.evaluate_without_commit(
            candidates, policy=active_pol, checkpoint=prior_ckpt, batch_size=batch_size,
            shard_by_storeroom=shard_by_storeroom, window_cutoff=window_cutoff, top_k=top_k, commit_token=commit_token,
        )
        rooms = sorted({c.storeroom_id for c in candidates if not c.is_blank_formula})
        room_tag = rooms[0] if len(rooms) == 1 else ("MULTI-VAULT" if rooms else "EMPTY")
        envelope = CommitEnvelope(
            commit_token, room_tag, pinned_rev, expected_version, step.new_weights, step.new_bias,
            step.step_index, reduction.active_count, reduction.total_effective_weight,
            window_cutoff, json.dumps([c.to_dict() for c in candidates], sort_keys=True), int(time.time()),
        )
        receipt = self._store.commit_ranker_update(envelope, quarantines=gate_report.quarantine_records)
        commit_status = receipt.status
        replay_after_withdrawal = (
            receipt.idempotent_replay and receipt.status in WITHDRAWN_COMMIT_STATUSES
        )
        effective_checkpoint = receipt.checkpoint
        if replay_after_withdrawal:
            # Same order token retried after its previous attempt was rolled back or
            # retracted. The idempotency ledger keeps the historical (withdrawn) log row,
            # but the retry must be authoritative under the currently active strategy:
            # persist the freshly evaluated step as a new live checkpoint so the response
            # never surfaces the withdrawn checkpoint weights/recommendations.
            effective_checkpoint = self._store.append_retry_checkpoint(
                pinned_rev,
                step.new_weights,
                step.new_bias,
                step.step_index,
                f"retry:{commit_token}",
            )
        return RankCommitResult(
            commit_token=commit_token,
            idempotent_replay=receipt.idempotent_replay,
            policy_revision=pinned_rev,
            prior_checkpoint=prior_ckpt,
            new_checkpoint=effective_checkpoint,
            scale_snapshot=snap,
            gate_report=gate_report,
            reduction=reduction,
            update_step=step,
            pre_ranked=pre_ranked,
            post_ranked=post_ranked,
            commit_status=commit_status,
            replay_after_withdrawal=replay_after_withdrawal,
        )

    def retract_storeroom_commit(self, commit_token: str) -> RankerCheckpoint:
        """Retract a late storeroom commit and deterministically recompute weights from surviving commits."""
        surviving = self._store.mark_commit_retracted(commit_token)
        self._scaler.invalidate_cache()
        base = self._store.get_checkpoint(0)
        weights, bias, step_count = base.weights, base.bias, base.step_count
        active_pol = self._store.get_active_policy()
        for entry in surviving:
            cands = [AssayCandidate.from_dict(item) for item in json.loads(entry.payload_json)]
            pol = self._store.get_policy(entry.policy_revision)
            cur_ckpt = RankerCheckpoint(
                entry.base_version, pol.policy_revision, weights, bias, step_count,
                entry.commit_token, False, entry.committed_ts,
            )
            _, _, _, step, _, _ = self.evaluate_without_commit(
                cands, policy=pol, checkpoint=cur_ckpt, window_cutoff=entry.window_cutoff, commit_token=entry.commit_token,
            )
            weights, bias, step_count = step.new_weights, step.new_bias, step.step_index
        return self._store.append_recomputed_checkpoint(
            active_pol.policy_revision, weights, bias, step_count, f"retract:{commit_token}"
        )

    def rollback_policy(self, target_policy_revision: str, target_checkpoint_version: int) -> RankerCheckpoint:
        """Roll back policy and checkpoint cleanly while purging cached scaling state."""
        restored = self._store.rollback_to_policy_and_version(target_policy_revision, target_checkpoint_version)
        self._scaler.invalidate_cache()
        return restored
