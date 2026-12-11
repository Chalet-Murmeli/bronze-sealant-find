"""Shift-invariant bronze alloy/sealant feature scaler with XRF sentinel isolation."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from bronze_sealant_find.museum_store.contracts import ConservationPolicy
from bronze_sealant_find.museum_store.service import MuseumLedgerStore
from bronze_sealant_find.relic_batch.contracts import FEATURE_NAMES, AssayCandidate

from .contracts import (
    ScaleSnapshot, ScaledCandidate, ScalingOutcome, SentinelHit, XrfSentinelRule,
)

_DIM_COUNT = len(FEATURE_NAMES)


class AlloyFeatureScaler:
    """Computes shift-invariant, order-invariant scaled features pinned to active policy."""

    def __init__(
        self,
        store: MuseumLedgerStore | None = None,
        rule: XrfSentinelRule | None = None,
    ) -> None:
        self._store = store
        self._rule = rule or XrfSentinelRule()
        self._cached_policy_revision: str | None = None
        self._last_snapshot: ScaleSnapshot | None = None

    @property
    def last_snapshot(self) -> ScaleSnapshot | None:
        return self._last_snapshot

    def invalidate_cache(self) -> None:
        """Drop cached policy-bound scaling statistics on rollback or policy swap."""
        self._cached_policy_revision = None
        self._last_snapshot = None

    def resolve_policy_revision(self, policy_revision: str | None = None) -> str:
        if self._store is not None:
            active: ConservationPolicy = self._store.get_active_policy()
            if self._cached_policy_revision is not None and self._cached_policy_revision != active.policy_revision:
                self.invalidate_cache()
            if policy_revision is not None and policy_revision != active.policy_revision:
                raise ValueError(
                    f"Scaler policy revision mismatch: requested {policy_revision}, active {active.policy_revision}"
                )
            self._cached_policy_revision = active.policy_revision
            return active.policy_revision
        rev = policy_revision or "pol-v1"
        if self._cached_policy_revision is not None and self._cached_policy_revision != rev:
            self.invalidate_cache()
        self._cached_policy_revision = rev
        return rev

    def inspect_candidate_sentinels(self, candidate: AssayCandidate) -> SentinelHit | None:
        for idx, val in enumerate(candidate.feature_vector()):
            fname = FEATURE_NAMES[idx]
            if not math.isfinite(val):
                return SentinelHit(candidate.relic_query_id, candidate.formula_code, candidate.storeroom_id, fname, val, "non_finite_reading")
            if val in self._rule.sentinel_codes:
                return SentinelHit(candidate.relic_query_id, candidate.formula_code, candidate.storeroom_id, fname, val, "xrf_sentinel_code")
            if val < self._rule.min_bounds[idx] or val > self._rule.max_bounds[idx]:
                return SentinelHit(candidate.relic_query_id, candidate.formula_code, candidate.storeroom_id, fname, val, "out_of_physical_range")
        return None

    def fit_snapshot(
        self,
        candidates: Sequence[AssayCandidate],
        policy_revision: str | None = None,
    ) -> tuple[ScaleSnapshot, list[AssayCandidate], list[SentinelHit]]:
        resolved_rev = self.resolve_policy_revision(policy_revision)
        active_valid: list[AssayCandidate] = []
        sentinel_hits: list[SentinelHit] = []
        for cand in candidates:
            if cand.is_blank_formula or not cand.formula_code.strip():
                continue
            if not math.isfinite(cand.vault_weight) or cand.vault_weight <= 0.0:
                continue
            hit = self.inspect_candidate_sentinels(cand)
            if hit is not None:
                sentinel_hits.append(hit)
            else:
                active_valid.append(cand)

        active_valid.sort(key=lambda c: c.canonical_key())
        sentinel_hits.sort(key=lambda h: (h.relic_query_id, h.formula_code, h.storeroom_id, h.feature_name))
        if not active_valid:
            empty_snap = ScaleSnapshot(
                resolved_rev, 0, 0.0, (0.0,) * _DIM_COUNT, (0.0,) * _DIM_COUNT,
                (1.0,) * _DIM_COUNT, FEATURE_NAMES, len(sentinel_hits),
            )
            self._last_snapshot = empty_snap
            return empty_snap, active_valid, sentinel_hits

        with localcontext() as ctx:
            ctx.prec = 34
            weights_d = [Decimal(str(c.vault_weight)) for c in active_valid]
            total_w = sum(weights_d, Decimal("0"))
            anchors_d = [Decimal(str(v)) for v in active_valid[0].feature_vector()]
            shifted_cols: list[list[Decimal]] = [[] for _ in range(_DIM_COUNT)]
            weighted_shift_sums = [Decimal("0")] * _DIM_COUNT
            for c, w_d in zip(active_valid, weights_d):
                vec = c.feature_vector()
                for dim in range(_DIM_COUNT):
                    diff = Decimal(str(vec[dim])) - anchors_d[dim]
                    shifted_cols[dim].append(diff)
                    weighted_shift_sums[dim] += w_d * diff

            delta_means = [s / total_w for s in weighted_shift_sums]
            means_out: list[float] = []
            stds_out: list[float] = []
            zero_var_dims: list[str] = []
            eps_d = Decimal(str(self._rule.variance_eps))
            for dim in range(_DIM_COUNT):
                dm = delta_means[dim]
                sq_sum = sum((w_d * (diff - dm) * (diff - dm) for diff, w_d in zip(shifted_cols[dim], weights_d)), Decimal("0"))
                var_d = sq_sum / total_w
                means_out.append(float(anchors_d[dim] + dm))
                if var_d <= eps_d:
                    stds_out.append(1.0)
                    zero_var_dims.append(FEATURE_NAMES[dim])
                else:
                    stds_out.append(float(var_d.sqrt()))

        snapshot = ScaleSnapshot(
            resolved_rev, len(active_valid), float(total_w), tuple(float(a) for a in anchors_d),
            tuple(means_out), tuple(stds_out), tuple(zero_var_dims), len(sentinel_hits),
        )
        self._last_snapshot = snapshot
        return snapshot, active_valid, sentinel_hits

    def transform_with_snapshot(
        self, candidates: Sequence[AssayCandidate], snapshot: ScaleSnapshot
    ) -> list[ScaledCandidate]:
        zero_set = set(snapshot.zero_var_dims)
        results: list[ScaledCandidate] = []
        with localcontext() as ctx:
            ctx.prec = 34
            anchor_d = [Decimal(str(v)) for v in snapshot.anchors]
            delta_mean_d = [Decimal(str(snapshot.means[i])) - anchor_d[i] for i in range(_DIM_COUNT)]
            std_d = [Decimal(str(v)) for v in snapshot.stds]
            for cand in candidates:
                if cand.is_blank_formula or not cand.formula_code.strip():
                    results.append(ScaledCandidate(cand, (0.0,) * _DIM_COUNT, False, "blank_slot"))
                    continue
                hit = self.inspect_candidate_sentinels(cand)
                if hit is not None:
                    results.append(ScaledCandidate(cand, (0.0,) * _DIM_COUNT, False, f"{hit.feature_name}:{hit.reason}"))
                    continue
                vec = cand.feature_vector()
                vals = tuple(
                    0.0 if FEATURE_NAMES[d] in zero_set
                    else float(((Decimal(str(vec[d])) - anchor_d[d]) - delta_mean_d[d]) / std_d[d])
                    for d in range(_DIM_COUNT)
                )
                results.append(ScaledCandidate(cand, vals, True, ""))
        return results

    def fit_transform(
        self, candidates: Sequence[AssayCandidate], policy_revision: str | None = None
    ) -> ScalingOutcome:
        snapshot, active_valid, sentinel_hits = self.fit_snapshot(candidates, policy_revision=policy_revision)
        scaled = self.transform_with_snapshot(active_valid, snapshot)
        return ScalingOutcome(snapshot, tuple(scaled), tuple(sentinel_hits))
