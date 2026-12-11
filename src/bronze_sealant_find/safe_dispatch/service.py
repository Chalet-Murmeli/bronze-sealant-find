"""Safety-first per-relic recommendation dispatch, late-lab refresh, and batch parity.

Orchestration seam for the seven conservation-dispatch invariants:

1. every relic in a multi-relic batch gets its own board slot (a relic that owns a safe
   formula can no longer be squeezed out by a global Top-K across other relics);
2. within a relic, hazardous formulas are ordered behind safe ones (safety tier is the
   primary sort key, raw score only breaks ties inside a tier);
3. whenever a relic owns at least one SAFE formula, its primary recommendation is SAFE;
4. late lab records that flip a safety conclusion rebuild the board and the audit trail
   under a new publication revision, and both are returned/queryable together;
5. a same-order retry after strategy rollback/retraction gets a fresh revision built from
   the restored strategy; the withdrawn board is marked WITHDRAWN and never replayed;
6. assay records ingested in batches and merged by canonical formula identity produce the
   same board signature as one whole-batch build, with bounded time and memory;
7. the dispatch policy decides per relic READY / PROVISIONAL / PENDING_LAB / BLOCKED and
   only safe primaries are released (final or early/provisional).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
import hashlib
import json
import math
import time
import tracemalloc
from typing import Any, Sequence

from bronze_sealant_find.alloy_scale.service import AlloyFeatureScaler
from bronze_sealant_find.chloride_gate.contracts import GatedCandidate
from bronze_sealant_find.chloride_gate.service import ChlorideSafetyGate
from bronze_sealant_find.coat_ranker.contracts import RankCommitResult
from bronze_sealant_find.coat_ranker.service import SealantRankerEngine
from bronze_sealant_find.formula_audit.service import FormulaAuditService
from bronze_sealant_find.museum_store.contracts import ConservationPolicy
from bronze_sealant_find.museum_store.service import (
    DEFAULT_BIAS,
    DEFAULT_FEATURE_WEIGHTS,
    MuseumLedgerStore,
)
from bronze_sealant_find.patina_sum.service import PatinaDeterministicReducer
from bronze_sealant_find.relic_batch.contracts import AssayCandidate
from bronze_sealant_find.relic_batch.service import RelicBatchPlanner

from .contracts import (
    CAUTION,
    DELIVERY_EARLY,
    DELIVERY_FINAL,
    DELIVERY_WITHHELD,
    HIGH_RISK,
    PUBLICATION_PUBLISHED,
    RELEASE_BLOCKED_HIGH_RISK,
    RELEASE_BLOCKED_NO_SAFE,
    RELEASE_PENDING,
    RELEASE_PROVISIONAL,
    RELEASE_READY,
    SAFE,
    TIER_RANK,
    UNVERIFIED,
    BoardChange,
    DispatchBoard,
    DispatchNotFoundError,
    DispatchParityReport,
    DispatchPolicy,
    FormulaRecommendation,
    RelicChange,
    RelicDispatch,
    normalize_safety_verdict,
)

_GATE_TIER = {
    "PASS": SAFE,
    "DOWNWEIGHTED": CAUTION,
    "QUARANTINED": HIGH_RISK,
}

_RISK_TAG_MARKERS = ("HIGH_RISK", "QUARANTINE", "QUARANTINED", "HAZARD", "DANGER", "CHLORIDE_SPIKE", "BRONZE_DISEASE")


@dataclass(frozen=True)
class DispatchSubmission:
    """Result of a direct :meth:`SafetyDispatchService.submit_order` call."""

    result: RankCommitResult
    board: DispatchBoard
    reconciliation: Any | None = None


def candidate_set_fingerprint(candidates: Sequence[AssayCandidate]) -> str:
    """Stable fingerprint of a candidate set independent of input ordering."""
    hasher = hashlib.sha256()
    for cand in sorted(candidates, key=lambda c: c.canonical_key()):
        hasher.update(json.dumps(cand.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()[:16]


def resolve_candidate_tier(gated: GatedCandidate) -> str:
    """Combine the chloride-gate verdict with any explicit lab safety annotation.

    The more conservative tier always wins, so an explicit ``safe`` annotation can never
    override a quarantine arbitration (defense in depth for safety-critical dispatch).
    """
    tier = _GATE_TIER.get(gated.gate_status, UNVERIFIED)
    cand = gated.scaled.candidate
    explicit = normalize_safety_verdict(cand.safety_verdict)
    if explicit and TIER_RANK[explicit] > TIER_RANK[tier]:
        tier = explicit
    tags = " ".join(cand.safety_tags).upper()
    if any(marker in tags for marker in _RISK_TAG_MARKERS) and TIER_RANK[HIGH_RISK] > TIER_RANK[tier]:
        tier = HIGH_RISK
    return tier


def _score_gated_rows(
    gated_candidates: Sequence[GatedCandidate],
    weights: Sequence[float],
    bias: float,
) -> list[dict[str, Any]]:
    """Score every adjudicated candidate with the same fixed-point quantisation as ranker."""
    reducer = PatinaDeterministicReducer()
    w_dec = [Decimal(str(w)) for w in weights]
    b_dec = Decimal(str(bias))
    rows: list[dict[str, Any]] = []
    with localcontext() as ctx:
        ctx.prec = 34
        for gated in gated_candidates:
            cand = gated.scaled.candidate
            pred = b_dec + sum(
                w_dec[d] * Decimal(str(gated.scaled.scaled_features[d])) for d in range(len(w_dec))
            )
            adjusted = float(pred * Decimal(str(gated.gate_factor)))
            if not math.isfinite(adjusted):
                adjusted = 0.0
            quantized = reducer.quantize_score(adjusted)
            rows.append(
                {
                    "gated": gated,
                    "candidate": cand,
                    "score": adjusted,
                    "q": quantized,
                    "tier": resolve_candidate_tier(gated),
                }
            )
    return rows


def board_signature(relics: Sequence[RelicDispatch]) -> str:
    """Canonical order+ tier+ quantized-score signature used for batch/whole parity."""
    hasher = hashlib.sha256()
    for relic in sorted(relics, key=lambda r: r.relic_query_id):
        hasher.update(relic.relic_query_id.encode("utf-8"))
        hasher.update(b"|")
        for rec in relic.recommendations:
            hasher.update(
                f"{rec.formula_code}|{rec.storeroom_id}|{rec.tier}|{rec.quantized_score}\n".encode("utf-8")
            )
    return hasher.hexdigest()[:16]


def _relic_fingerprint(relic_id: str, recs: Sequence[FormulaRecommendation]) -> str:
    hasher = hashlib.sha256()
    hasher.update(relic_id.encode("utf-8"))
    for rec in recs:
        hasher.update(
            f"{rec.formula_code}|{rec.storeroom_id}|{rec.tier}|{rec.quantized_score}".encode("utf-8")
        )
    return hasher.hexdigest()[:12]


def build_relic_dispatches(
    rows: Sequence[dict[str, Any]],
    policy: DispatchPolicy,
    pending_assays: dict[str, int] | None = None,
    expected_relic_ids: Sequence[str] | None = None,
) -> tuple[RelicDispatch, ...]:
    """Group scored rows by relic, apply safety-first ordering and the release decision."""
    pending_map = {str(k): int(v) for k, v in (pending_assays or {}).items()}
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["candidate"].relic_query_id, []).append(row)

    expected_ids = {str(r) for r in (expected_relic_ids or ()) if str(r)}
    relic_ids = sorted(set(groups) | expected_ids | set(pending_map))
    relics: list[RelicDispatch] = []
    for relic_id in relic_ids:
        group = groups.get(relic_id, [])
        group.sort(
            key=lambda r: (
                TIER_RANK[r["tier"]],
                -int(r["q"]),
                r["candidate"].formula_code,
                r["candidate"].storeroom_id,
            )
        )
        if policy.per_relic_top_k and policy.per_relic_top_k > 0:
            group = group[: policy.per_relic_top_k]

        recommendations: list[FormulaRecommendation] = []
        for idx, row in enumerate(group, start=1):
            gated: GatedCandidate = row["gated"]
            cand = row["candidate"]
            recommendations.append(
                FormulaRecommendation(
                    rank=idx,
                    relic_query_id=relic_id,
                    formula_code=cand.formula_code,
                    storeroom_id=cand.storeroom_id,
                    score=float(row["score"]),
                    quantized_score=int(row["q"]),
                    tier=str(row["tier"]),
                    gate_status=gated.gate_status,
                    gate_factor=float(gated.gate_factor),
                    severity_score=float(gated.severity_score),
                    reason=gated.reason,
                    explicit_verdict=(normalize_safety_verdict(cand.safety_verdict) or ""),
                )
            )
        rec_tuple = tuple(recommendations)
        safe_codes = tuple(rec.formula_code for rec in rec_tuple if rec.tier == SAFE)
        primary = rec_tuple[0] if rec_tuple else None
        pending_count = max(0, int(pending_map.get(relic_id, 0)))

        reasons: list[str] = []
        if rec_tuple and safe_codes:
            if pending_count > 0:
                if policy.allow_provisional_release:
                    state = RELEASE_PROVISIONAL
                    delivery = DELIVERY_EARLY
                    deliverable = True
                    reasons.append(f"partial_assay_evidence:{pending_count}_pending")
                    reasons.append("safe_primary_supported_by_current_lab_record")
                else:
                    state = RELEASE_PENDING
                    delivery = DELIVERY_WITHHELD
                    deliverable = False
                    reasons.append("provisional_release_disabled_by_policy")
                    reasons.append(f"awaiting_{pending_count}_pending_assays")
            else:
                state = RELEASE_READY
                delivery = DELIVERY_FINAL
                deliverable = True
                reasons.append("all_assay_records_present")
                reasons.append("safety_first_primary_verified")
        elif rec_tuple and any(rec.tier == CAUTION for rec in rec_tuple):
            state = RELEASE_BLOCKED_NO_SAFE
            delivery = DELIVERY_WITHHELD
            deliverable = False
            reasons.append("no_safe_formula_in_current_evidence")
            reasons.append("best_available_is_downweighted_caution")
        elif rec_tuple and any(rec.tier == HIGH_RISK for rec in rec_tuple):
            state = RELEASE_BLOCKED_HIGH_RISK
            delivery = DELIVERY_WITHHELD
            deliverable = False
            reasons.append("all_candidates_high_risk_or_quarantined")
        elif rec_tuple:
            state = RELEASE_PENDING
            delivery = DELIVERY_WITHHELD
            deliverable = False
            reasons.append("no_verified_safety_tier_for_candidates")
        else:
            state = RELEASE_PENDING
            delivery = DELIVERY_WITHHELD
            deliverable = False
            reasons.append("no_assay_records_for_relic_yet")

        relics.append(
            RelicDispatch(
                relic_query_id=relic_id,
                release_state=state,
                delivery_class=delivery,
                deliverable=bool(deliverable and (primary is not None and primary.is_safe)),
                primary=primary,
                recommendations=rec_tuple,
                safe_formula_codes=safe_codes,
                pending_assay_count=pending_count,
                reasons=tuple(reasons),
                fingerprint=_relic_fingerprint(relic_id, rec_tuple),
            )
        )
    return tuple(relics)


def build_board_from_pipeline(
    candidates: Sequence[AssayCandidate],
    *,
    order_token: str,
    revision: int,
    policy: ConservationPolicy,
    weights: Sequence[float],
    bias: float,
    dispatch_policy: DispatchPolicy | None = None,
    batch_size: int = 4,
    window_cutoff: int | None = None,
    checkpoint_version: int = 0,
    created_ts: int | None = None,
    pending_assays: dict[str, int] | None = None,
    expected_relic_ids: Sequence[str] | None = None,
    change: BoardChange | None = None,
    request_fingerprint: str = "",
    idempotent_replay: bool = False,
    retry_after_withdrawal: bool = False,
    gate_report: Any | None = None,
) -> DispatchBoard:
    """Run scaling + safety gate over candidates and assemble the per-relic board."""
    dp = (dispatch_policy or DispatchPolicy()).validated()
    if len(candidates) > dp.max_board_items:
        raise ValueError(f"candidate count {len(candidates)} exceeds max_board_items {dp.max_board_items}")

    if gate_report is None:
        planner = RelicBatchPlanner(default_batch_size=batch_size)
        slices, _ = planner.build_micro_batches(candidates, batch_size=batch_size, window_cutoff=window_cutoff)
        active = planner.extract_active_candidates(slices)
        scaler = AlloyFeatureScaler(store=None)
        scaling = scaler.fit_transform(active, policy_revision=policy.policy_revision)
        gate = ChlorideSafetyGate(store=None)
        gate_report = gate.evaluate_batch(
            scaling.scaled_candidates, commit_token=order_token, policy=policy
        )

    rows = _score_gated_rows(gate_report.gated_candidates, weights, bias)
    relics = build_relic_dispatches(rows, dp, pending_assays, expected_relic_ids)

    final_releases = tuple(
        relic.primary
        for relic in relics
        if relic.release_state == RELEASE_READY and relic.primary is not None and relic.primary.is_safe
    )
    early_releases = tuple(
        relic.primary
        for relic in relics
        if relic.release_state == RELEASE_PROVISIONAL and relic.primary is not None and relic.primary.is_safe
    )
    withheld = tuple(relic.relic_query_id for relic in relics if not relic.deliverable)

    invariants = {
        "all_primary_safe_when_safe_exists": all(
            (not relic.safe_formula_codes) or relic.primary_is_safe for relic in relics
        ),
        "safety_order_respected": all(
            all(
                TIER_RANK[relic.recommendations[i].tier] <= TIER_RANK[relic.recommendations[i + 1].tier]
                for i in range(len(relic.recommendations) - 1)
            )
            for relic in relics
        ),
        "all_deliverable_primaries_safe": all(
            not relic.deliverable or relic.primary_is_safe for relic in relics
        ),
        "no_blank_formula_in_board": all(
            not rec.formula_code.startswith("BLANK-PAD")
            for relic in relics
            for rec in relic.recommendations
        ),
        "every_requested_relic_covered": all(
            any(relic.relic_query_id == rid for relic in relics)
            for rid in (expected_relic_ids or ())
        ),
    }

    return DispatchBoard(
        order_token=order_token,
        revision=revision,
        policy_revision=policy.policy_revision,
        checkpoint_version=checkpoint_version,
        created_ts=int(time.time()) if created_ts is None else int(created_ts),
        relics=relics,
        early_releases=early_releases,
        final_releases=final_releases,
        withheld_relic_ids=withheld,
        change=change,
        fingerprint=board_signature(relics),
        request_fingerprint=request_fingerprint or candidate_set_fingerprint(candidates),
        idempotent_replay=idempotent_replay,
        retry_after_withdrawal=retry_after_withdrawal,
        invariants=invariants,
    )


def diff_boards(old: DispatchBoard | None, new: DispatchBoard) -> BoardChange:
    """Compute per-relic primary changes and safety-tier flips between revisions."""
    old_map = {relic.relic_query_id: relic for relic in (old.relics if old else ())}
    new_map = {relic.relic_query_id: relic for relic in new.relics}
    changes: list[RelicChange] = []
    for relic_id in sorted(set(old_map) | set(new_map)):
        old_relic = old_map.get(relic_id)
        new_relic = new_map.get(relic_id)
        old_primary = old_relic.primary if old_relic is not None else None
        new_primary = new_relic.primary if new_relic is not None else None
        old_recs = {
            (rec.formula_code, rec.storeroom_id): rec for rec in (old_relic.recommendations if old_relic else ())
        }
        new_recs = {
            (rec.formula_code, rec.storeroom_id): rec for rec in (new_relic.recommendations if new_relic else ())
        }
        flips: list[dict[str, Any]] = []
        for key in sorted(set(old_recs) & set(new_recs)):
            if old_recs[key].tier != new_recs[key].tier:
                flips.append(
                    {
                        "formula_code": key[0],
                        "storeroom_id": key[1],
                        "from_tier": old_recs[key].tier,
                        "to_tier": new_recs[key].tier,
                    }
                )
        old_seq = [(rec.formula_code, rec.storeroom_id) for rec in (old_relic.recommendations if old_relic else ())]
        new_seq = [(rec.formula_code, rec.storeroom_id) for rec in (new_relic.recommendations if new_relic else ())]
        added = tuple(code for code, _room in new_seq if (code, _room) not in old_seq)
        removed = tuple(code for code, _room in old_seq if (code, _room) not in new_seq)
        changes.append(
            RelicChange(
                relic_query_id=relic_id,
                previous_primary_code=old_primary.formula_code if old_primary else None,
                new_primary_code=new_primary.formula_code if new_primary else None,
                previous_primary_tier=old_primary.tier if old_primary else None,
                new_primary_tier=new_primary.tier if new_primary else None,
                safety_tier_flips=tuple(flips),
                order_changed=old_seq != new_seq,
                added_formula_codes=added,
                removed_formula_codes=removed,
            )
        )
    return BoardChange(
        order_token=new.order_token,
        from_revision=old.revision if old is not None else None,
        to_revision=new.revision,
        relic_changes=tuple(changes),
    )


def recommendation_from_dict(raw: dict[str, Any]) -> FormulaRecommendation:
    return FormulaRecommendation(
        rank=int(raw["rank"]),
        relic_query_id=str(raw["relic_query_id"]),
        formula_code=str(raw["formula_code"]),
        storeroom_id=str(raw["storeroom_id"]),
        score=float(raw["score"]),
        quantized_score=int(raw["quantized_score"]),
        tier=str(raw["safety_tier"]),
        gate_status=str(raw["gate_status"]),
        gate_factor=float(raw["gate_factor"]),
        severity_score=float(raw.get("severity_score", 0.0)),
        reason=str(raw.get("reason", "")),
        explicit_verdict=str(raw.get("explicit_safety_verdict", "")),
    )


def relic_from_dict(raw: dict[str, Any]) -> RelicDispatch:
    primary_raw = raw.get("primary_recommendation")
    return RelicDispatch(
        relic_query_id=str(raw["relic_query_id"]),
        release_state=str(raw["release_state"]),
        delivery_class=str(raw["delivery_class"]),
        deliverable=bool(raw["deliverable"]),
        primary=recommendation_from_dict(primary_raw) if primary_raw else None,
        recommendations=tuple(recommendation_from_dict(r) for r in raw.get("recommendations", ())),
        safe_formula_codes=tuple(raw.get("safe_formula_codes", ())),
        pending_assay_count=int(raw.get("pending_assay_count", 0)),
        reasons=tuple(raw.get("reasons", ())),
        fingerprint=str(raw.get("fingerprint", "")),
    )


def change_from_dict(raw: dict[str, Any] | None) -> BoardChange | None:
    if not raw:
        return None
    return BoardChange(
        order_token=str(raw["order_token"]),
        from_revision=None if raw.get("from_revision") is None else int(raw["from_revision"]),
        to_revision=int(raw["to_revision"]),
        relic_changes=tuple(
            RelicChange(
                relic_query_id=str(c["relic_query_id"]),
                previous_primary_code=c.get("previous_primary_code"),
                new_primary_code=c.get("new_primary_code"),
                previous_primary_tier=c.get("previous_primary_tier"),
                new_primary_tier=c.get("new_primary_tier"),
                safety_tier_flips=tuple(c.get("safety_tier_flips", ())),
                order_changed=bool(c.get("order_changed", False)),
                added_formula_codes=tuple(c.get("added_formula_codes", ())),
                removed_formula_codes=tuple(c.get("removed_formula_codes", ())),
            )
            for c in raw.get("relic_changes", ())
        ),
    )


def board_from_dict(raw: dict[str, Any]) -> DispatchBoard:
    return DispatchBoard(
        order_token=str(raw["order_token"]),
        revision=int(raw["revision"]),
        policy_revision=str(raw["policy_revision"]),
        checkpoint_version=int(raw.get("checkpoint_version", 0)),
        created_ts=int(raw.get("created_ts", 0)),
        relics=tuple(relic_from_dict(r) for r in raw.get("relics", ())),
        early_releases=tuple(recommendation_from_dict(r) for r in raw.get("early_releases", ())),
        final_releases=tuple(recommendation_from_dict(r) for r in raw.get("final_releases", ())),
        withheld_relic_ids=tuple(raw.get("withheld_relics", ())),
        change=change_from_dict(raw.get("change")),
        fingerprint=str(raw.get("fingerprint", "")),
        request_fingerprint=str(raw.get("request_fingerprint", "")),
        idempotent_replay=bool(raw.get("idempotent_replay", False)),
        retry_after_withdrawal=bool(raw.get("retry_after_withdrawal", False)),
        invariants=dict(raw.get("invariants", {})),
    )


class SafetyDispatchService:
    """Persisted dispatch board lifecycle with late-lab refresh and rollback isolation."""

    def __init__(
        self,
        store: MuseumLedgerStore,
        engine: SealantRankerEngine | None = None,
        audit: FormulaAuditService | None = None,
        policy: DispatchPolicy | None = None,
    ) -> None:
        self._store = store
        self._engine = engine or SealantRankerEngine(store=store)
        self._audit = audit
        self._policy = (policy or DispatchPolicy()).validated()

    @property
    def store(self) -> MuseumLedgerStore:
        return self._store

    @property
    def engine(self) -> SealantRankerEngine:
        return self._engine

    @property
    def audit(self) -> FormulaAuditService | None:
        return self._audit

    @property
    def policy(self) -> DispatchPolicy:
        return self._policy

    # ------------------------------------------------------------------ submission

    def submit_order(
        self,
        candidates: Sequence[AssayCandidate],
        *,
        order_token: str,
        expected_version: int = 0,
        policy_revision: str | None = None,
        batch_size: int = 4,
        top_k: int = 5,
        window_cutoff: int | None = None,
        pending_assays: dict[str, int] | None = None,
        expected_relic_ids: Sequence[str] | None = None,
        reconcile: bool = True,
    ) -> DispatchSubmission:
        """Run the full ranker commit and publish the safety-first dispatch board."""
        result = self._engine.apply_batch_update(
            candidates,
            commit_token=order_token,
            expected_version=expected_version,
            policy_revision=policy_revision,
            batch_size=batch_size,
            window_cutoff=window_cutoff,
            top_k=top_k,
        )
        reconciliation = None
        if self._audit is not None and reconcile:
            reconciliation = self._audit.reconcile_commit(result)
        board = self.publish_from_rank_result(
            result,
            candidates,
            pending_assays=pending_assays,
            expected_relic_ids=expected_relic_ids,
        )
        return DispatchSubmission(result=result, board=board, reconciliation=reconciliation)

    def publish_from_rank_result(
        self,
        result: RankCommitResult,
        candidates: Sequence[AssayCandidate],
        *,
        pending_assays: dict[str, int] | None = None,
        expected_relic_ids: Sequence[str] | None = None,
    ) -> DispatchBoard:
        """Build and persist the dispatch board attached to a completed rank commit."""
        token = result.commit_token
        request_fp = candidate_set_fingerprint(candidates)
        latest_pub = self._store.get_latest_publication(token)

        # Healthy idempotent retry: replay the exact published board without a new revision.
        if (
            result.idempotent_replay
            and not result.replay_after_withdrawal
            and latest_pub is not None
            and latest_pub.status == PUBLICATION_PUBLISHED
            and latest_pub.fingerprint == request_fp
        ):
            return replace(board_from_dict(json.loads(latest_pub.board_json)), idempotent_replay=True)

        request_json = json.dumps([c.to_dict() for c in candidates], sort_keys=True, ensure_ascii=False)
        self._store.upsert_dispatch_order(
            token, result.policy_revision, request_json, request_fp, source="rank", status="OPEN"
        )

        revision = self._store.next_dispatch_revision(token)
        previous = board_from_dict(json.loads(latest_pub.board_json)) if latest_pub is not None else None
        board = build_board_from_pipeline(
            candidates,
            order_token=token,
            revision=revision,
            policy=ConservationPolicy(policy_revision=result.policy_revision),
            weights=result.new_checkpoint.weights,
            bias=result.new_checkpoint.bias,
            dispatch_policy=self._policy,
            checkpoint_version=result.new_checkpoint.checkpoint_version,
            pending_assays=pending_assays,
            expected_relic_ids=expected_relic_ids,
            request_fingerprint=request_fp,
            retry_after_withdrawal=result.replay_after_withdrawal,
            gate_report=result.gate_report,
        )
        change = diff_boards(previous, board)
        board = replace(board, change=change)

        attempt_no = latest_pub.attempt_no + 1 if (latest_pub is not None and result.replay_after_withdrawal) else 1
        self._store.insert_dispatch_publication(
            order_token=token,
            revision=revision,
            attempt_no=attempt_no,
            policy_revision=result.policy_revision,
            commit_token=token,
            checkpoint_version=result.new_checkpoint.checkpoint_version,
            status=PUBLICATION_PUBLISHED,
            board_json=json.dumps(board.to_dict(), ensure_ascii=False, sort_keys=True),
            fingerprint=request_fp,
            change_json=json.dumps(change.to_dict(), ensure_ascii=False, sort_keys=True),
        )
        if result.replay_after_withdrawal:
            event_type = "ORDER_RETRY_AFTER_WITHDRAWAL"
        elif previous is not None:
            event_type = "BOARD_REPUBLISHED"
        else:
            event_type = "BOARD_PUBLISHED"
        self._store.insert_dispatch_audit_event(
            order_token=token,
            revision=revision,
            event_type=event_type,
            policy_revision=result.policy_revision,
            detail={
                "checkpoint_version": result.new_checkpoint.checkpoint_version,
                "replay_after_withdrawal": result.replay_after_withdrawal,
                "commit_status": result.commit_status,
                "invariants": board.invariants,
                "changed_relic_count": change.changed_relic_count,
                "safety_change": change.has_safety_change,
            },
        )
        self._sync_audit_history(
            board,
            change,
            previous,
            prior_weights=result.prior_checkpoint.weights,
            new_weights=result.new_checkpoint.weights,
            prior_bias=result.prior_checkpoint.bias,
            new_bias=result.new_checkpoint.bias,
        )
        return board

    # ------------------------------------------------------------------ late lab / batches

    def ingest_late_records(
        self,
        order_token: str,
        records: Sequence[AssayCandidate],
        *,
        note: str = "",
        pending_assays: dict[str, int] | None = None,
        expected_relic_ids: Sequence[str] | None = None,
    ) -> DispatchBoard:
        """Persist late lab records and atomically rebuild the board + audit revision."""
        order = self._store.get_dispatch_order(order_token)
        if order is None:
            raise DispatchNotFoundError(f"Unknown dispatch order: {order_token}")
        if not records:
            raise ValueError("at least one late lab record is required")
        for cand in records:
            self._store.insert_lab_record(
                order_token=order_token,
                batch_id="late-lab",
                candidate=cand,
                payload_json=json.dumps(cand.to_dict(), ensure_ascii=False, sort_keys=True),
                safety_override=cand.safety_verdict,
            )
        return self._rebuild_order_board(
            order_token,
            event_type="SAFETY_CONCLUSION_CHANGED",
            detail={"note": note, "late_record_count": len(records)},
            pending_assays=pending_assays,
            expected_relic_ids=expected_relic_ids,
            force_event_type=True,
        )

    def ingest_assay_batch(
        self,
        order_token: str,
        candidates: Sequence[AssayCandidate],
        *,
        batch_id: str | None = None,
        rebuild: bool = True,
        note: str = "",
        pending_assays: dict[str, int] | None = None,
        expected_relic_ids: Sequence[str] | None = None,
    ) -> dict[str, Any] | DispatchBoard:
        """Store one assay micro-batch; optionally merge and republish the board."""
        order = self._store.get_dispatch_order(order_token)
        active_pol = self._store.get_active_policy()
        if order is None:
            self._store.upsert_dispatch_order(
                order_token,
                active_pol.policy_revision,
                "[]",
                candidate_set_fingerprint(()),
                source="assay_batch",
                status="OPEN",
            )
        existing = self._store.list_lab_records(order_token)
        bid = batch_id or f"B{len(existing) + 1:04d}"
        for cand in candidates:
            self._store.insert_lab_record(
                order_token=order_token,
                batch_id=bid,
                candidate=cand,
                payload_json=json.dumps(cand.to_dict(), ensure_ascii=False, sort_keys=True),
                safety_override=cand.safety_verdict,
            )
        if not rebuild:
            return {"order_token": order_token, "batch_id": bid, "stored": len(candidates),
                    "total_records": len(self._store.list_lab_records(order_token))}
        board = self._rebuild_order_board(
            order_token,
            event_type="ASSAY_BATCH_MERGED",
            detail={"batch_id": bid, "batch_record_count": len(candidates), "note": note},
            pending_assays=pending_assays,
            expected_relic_ids=expected_relic_ids,
        )
        return board

    def _merged_candidates(self, order: DispatchOrderRecord) -> list[AssayCandidate]:
        """Merge the original order payload with all lab records by formula identity.

        The latest arrival wins for a repeated ``(relic, formula, storeroom)`` identity;
        the winner rule is deterministic so staged merges equal one whole-batch build.
        """
        winners: dict[tuple[str, str, str], tuple[int, int, int, AssayCandidate]] = {}

        def _consider(cand: AssayCandidate, assay_ts: int, ingest_seq: int, record_id: int) -> None:
            key = (cand.relic_query_id, cand.formula_code, cand.storeroom_id)
            rank_key = (int(assay_ts), int(ingest_seq), int(record_id))
            current = winners.get(key)
            if current is None or rank_key > current[:3]:
                winners[key] = (rank_key[0], rank_key[1], rank_key[2], cand)

        try:
            base_items = [AssayCandidate.from_dict(item) for item in json.loads(order.request_json or "[]")]
        except (json.JSONDecodeError, TypeError):
            base_items = []
        for cand in base_items:
            _consider(cand, cand.assay_ts, 0, 0)
        for row in self._store.list_lab_records(order.order_token):
            cand = AssayCandidate.from_dict(json.loads(row.payload_json))
            if row.safety_override and not cand.safety_verdict:
                cand = replace(cand, safety_verdict=row.safety_override)
            _consider(cand, row.assay_ts, row.ingest_seq, row.record_id)
        return [entry[3] for entry in sorted(winners.values(), key=lambda e: e[3].canonical_key())]

    def _rebuild_order_board(
        self,
        order_token: str,
        *,
        event_type: str,
        detail: dict[str, Any],
        pending_assays: dict[str, int] | None,
        expected_relic_ids: Sequence[str] | None,
        force_event_type: bool = False,
    ) -> DispatchBoard:
        order = self._store.get_dispatch_order(order_token)
        if order is None:
            raise DispatchNotFoundError(f"Unknown dispatch order: {order_token}")
        candidates = self._merged_candidates(order)
        active_pol = self._store.get_active_policy()
        checkpoint = self._store.get_latest_checkpoint()
        revision = self._store.next_dispatch_revision(order_token)
        latest_pub = self._store.get_latest_publication(order_token)
        previous = board_from_dict(json.loads(latest_pub.board_json)) if latest_pub is not None else None

        board = build_board_from_pipeline(
            candidates,
            order_token=order_token,
            revision=revision,
            policy=active_pol,
            weights=checkpoint.weights,
            bias=checkpoint.bias,
            dispatch_policy=self._policy,
            checkpoint_version=checkpoint.checkpoint_version,
            pending_assays=pending_assays,
            expected_relic_ids=expected_relic_ids,
            request_fingerprint=candidate_set_fingerprint(candidates),
        )
        change = diff_boards(previous, board)
        board = replace(board, change=change)

        resolved_event = event_type
        if event_type == "SAFETY_CONCLUSION_CHANGED" and not force_event_type and not change.has_safety_change:
            resolved_event = "LATE_ASSAY_REBUILT"
        if force_event_type and change.has_safety_change:
            resolved_event = "SAFETY_CONCLUSION_CHANGED"
        elif force_event_type:
            resolved_event = "LATE_ASSAY_REBUILT"

        self._store.insert_dispatch_publication(
            order_token=order_token,
            revision=revision,
            attempt_no=1,
            policy_revision=active_pol.policy_revision,
            commit_token=order_token,
            checkpoint_version=checkpoint.checkpoint_version,
            status=PUBLICATION_PUBLISHED,
            board_json=json.dumps(board.to_dict(), ensure_ascii=False, sort_keys=True),
            fingerprint=board.request_fingerprint,
            change_json=json.dumps(change.to_dict(), ensure_ascii=False, sort_keys=True),
        )
        self._store.insert_dispatch_audit_event(
            order_token=order_token,
            revision=revision,
            event_type=resolved_event,
            policy_revision=active_pol.policy_revision,
            detail={**detail, "change": change.to_dict(), "invariants": board.invariants},
        )
        self._sync_audit_history(
            board,
            change,
            previous,
            prior_weights=checkpoint.weights,
            new_weights=checkpoint.weights,
            prior_bias=checkpoint.bias,
            new_bias=checkpoint.bias,
        )
        return board

    def _sync_audit_history(
        self,
        board: DispatchBoard,
        change: BoardChange,
        previous: DispatchBoard | None = None,
        *,
        prior_weights: Sequence[float] | None = None,
        new_weights: Sequence[float] | None = None,
        prior_bias: float = 0.0,
        new_bias: float = 0.0,
    ) -> None:
        if self._audit is None:
            return
        try:
            self._audit.record_dispatch_revision(
                board,
                change,
                previous,
                prior_weights=prior_weights,
                new_weights=new_weights,
                prior_bias=prior_bias,
                new_bias=new_bias,
            )
        except Exception:  # audit telemetry must never break the publication path
            pass

    # ------------------------------------------------------------------ queries / withdrawal

    def get_latest_board(self, order_token: str) -> DispatchBoard | None:
        pub = self._store.get_latest_publication(order_token)
        if pub is None:
            return None
        return board_from_dict(json.loads(pub.board_json))

    def list_boards(self, limit: int = 20) -> tuple[DispatchBoard, ...]:
        return tuple(
            board_from_dict(json.loads(pub.board_json))
            for pub in self._store.list_latest_publications(limit)
        )

    # Descriptive aliases are declared at the end of the class body so every referenced
    # method is already bound in the class namespace.

    def withdraw_order(self, order_token: str, reason: str = "rollback_or_retraction") -> list[int]:
        """Mark every published board of one order WITHDRAWN (same-token retry then revises)."""
        return self._store.withdraw_order_publications(order_token, reason)

    def withdraw_for_rollback(
        self,
        target_policy_revision: str,
        target_checkpoint_version: int,
        reason: str = "policy_rollback",
    ) -> list[int]:
        """Withdraw boards pinned to a non-restored policy or checkpoint above the rollback point."""
        return self._store.withdraw_publications_for_rollback(
            target_policy_revision, target_checkpoint_version, reason
        )

    def audit_snapshot_dict(self, *, event_limit: int = 20) -> dict[str, Any]:
        events = self._store.list_dispatch_audit_events(limit=event_limit)
        pubs = self._store.list_latest_publications(limit=event_limit)
        all_pubs = self._store.list_all_publications()
        status_counts: dict[str, int] = {}
        for pub in all_pubs:
            status_counts[pub.status] = status_counts.get(pub.status, 0) + 1
        return {
            "dispatch_revision_count": len(all_pubs),
            "publication_status_counts": status_counts,
            "latest_boards": [
                {
                    "order_token": pub.order_token,
                    "revision": pub.revision,
                    "status": pub.status,
                    "policy_revision": pub.policy_revision,
                    "checkpoint_version": pub.checkpoint_version,
                    "fingerprint": pub.fingerprint,
                    "created_ts": pub.created_ts,
                }
                for pub in pubs
            ],
            "recent_events": [
                {
                    "event_id": ev.event_id,
                    "order_token": ev.order_token,
                    "revision": ev.revision,
                    "event_type": ev.event_type,
                    "policy_revision": ev.policy_revision,
                    "detail": json.loads(ev.detail_json),
                    "created_ts": ev.created_ts,
                }
                for ev in events
            ],
        }

    # ------------------------------------------------------------------ batch parity / resources

    def run_batch_parity(
        self,
        candidates: Sequence[AssayCandidate],
        *,
        batch_count: int | None = None,
        batch_sizes: Sequence[int] | None = None,
        weights: Sequence[float] | None = None,
        bias: float | None = None,
        dispatch_policy: DispatchPolicy | None = None,
    ) -> DispatchParityReport:
        """Compare one whole-batch board against canonical-merged staged assay batches."""
        dp = (dispatch_policy or self._policy).validated()
        items = list(candidates)
        if len(items) > dp.max_board_items:
            raise ValueError(f"candidate count {len(items)} exceeds max_board_items {dp.max_board_items}")

        chunks = _partition_candidates(items, batch_count=batch_count, batch_sizes=batch_sizes)
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        start = time.perf_counter()
        try:
            policy = ConservationPolicy("pol-v1")
            whole = build_board_from_pipeline(
                items,
                order_token="parity-whole",
                revision=1,
                policy=policy,
                weights=weights if weights is not None else DEFAULT_FEATURE_WEIGHTS,
                bias=bias if bias is not None else DEFAULT_BIAS,
                dispatch_policy=dp,
            )

            merged: dict[tuple[str, str, str], AssayCandidate] = {}
            for chunk in chunks:
                for cand in chunk:
                    merged[(cand.relic_query_id, cand.formula_code, cand.storeroom_id)] = cand
            staged_items = list(merged.values())
            staged = build_board_from_pipeline(
                staged_items,
                order_token="parity-staged",
                revision=1,
                policy=policy,
                weights=weights if weights is not None else DEFAULT_FEATURE_WEIGHTS,
                bias=bias if bias is not None else DEFAULT_BIAS,
                dispatch_policy=dp,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            _current, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()

        sig_w = whole.fingerprint
        sig_s = staged.fingerprint
        max_q_diff = _max_quantized_diff(whole, staged)
        parity_exact = sig_w == sig_s and max_q_diff == 0 and _board_sequence_equal(whole, staged)
        peak_kib = peak_bytes / 1024.0
        caps = {
            "max_elapsed_ms": dp.max_parity_elapsed_ms,
            "max_peak_kib": dp.max_parity_peak_kib,
        }
        return DispatchParityReport(
            item_count=len(items),
            batch_count=len(chunks),
            parity_exact=parity_exact,
            board_signature_whole=sig_w,
            board_signature_staged=sig_s,
            max_quantized_score_diff=max_q_diff,
            elapsed_ms=elapsed_ms,
            peak_kib=peak_kib,
            bytes_per_item=peak_bytes / max(len(items), 1),
            memory_bounded=peak_kib <= dp.max_parity_peak_kib,
            latency_bounded=elapsed_ms <= dp.max_parity_elapsed_ms,
            resource_caps=caps,
        )

    # Descriptive aliases for callers using the orchestration / recommendation vocabulary.
    submit_dispatch = submit_order
    recommend_order = submit_order
    ingest_late_assay = ingest_late_records
    ingest_assay_records = ingest_assay_batch
    get_board = get_latest_board
    list_dispatch_boards = list_boards
    withdraw_order_boards = withdraw_order


def _partition_candidates(
    items: Sequence[AssayCandidate],
    *,
    batch_count: int | None,
    batch_sizes: Sequence[int] | None,
) -> list[list[AssayCandidate]]:
    if batch_sizes:
        chunks: list[list[AssayCandidate]] = []
        start = 0
        for size in batch_sizes:
            if size < 1:
                raise ValueError("batch sizes must be >= 1")
            chunks.append(list(items[start : start + size]))
            start += size
        if start < len(items):
            chunks.append(list(items[start:]))
        return [chunk for chunk in chunks if chunk]
    if batch_count is not None:
        if batch_count < 1:
            raise ValueError("batch_count must be >= 1")
        size = max(1, (len(items) + batch_count - 1) // batch_count)
        return [list(items[i : i + size]) for i in range(0, len(items), size)]
    default_count = max(1, min(30, max(1, len(items) // 20)))
    size = max(1, (len(items) + default_count - 1) // default_count)
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def _max_quantized_diff(whole: DispatchBoard, staged: DispatchBoard) -> int:
    w_map = {
        (r.relic_query_id, rec.formula_code, rec.storeroom_id): rec.quantized_score
        for r in whole.relics
        for rec in r.recommendations
    }
    worst = 0
    for r in staged.relics:
        for rec in r.recommendations:
            key = (r.relic_query_id, rec.formula_code, rec.storeroom_id)
            if key in w_map:
                worst = max(worst, abs(w_map[key] - rec.quantized_score))
    return worst


def _board_sequence_equal(whole: DispatchBoard, staged: DispatchBoard) -> bool:
    def seq(board: DispatchBoard) -> list[tuple[str, str, str, str, int]]:
        out: list[tuple[str, str, str, str, int]] = []
        for relic in sorted(board.relics, key=lambda r: r.relic_query_id):
            for rec in relic.recommendations:
                out.append(
                    (relic.relic_query_id, rec.formula_code, rec.storeroom_id, rec.tier, rec.quantized_score)
                )
        return out

    def states(board: DispatchBoard) -> list[tuple[str, str, bool]]:
        return [(r.relic_query_id, r.release_state, r.deliverable) for r in sorted(board.relics, key=lambda r: r.relic_query_id)]

    return seq(whole) == seq(staged) and states(whole) == states(staged)
