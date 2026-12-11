"""Active bronze-disease chloride-spike detection, down-weighting, and safety arbitration."""

from __future__ import annotations

import math
import time
from typing import Sequence

from bronze_sealant_find.alloy_scale.contracts import ScaledCandidate
from bronze_sealant_find.museum_store.contracts import ConservationPolicy, QuarantineRecord
from bronze_sealant_find.museum_store.service import MuseumLedgerStore

from .contracts import GateArbitrationReport, GatedCandidate, GatePolicyLimits

_MAD_SCALE = 1.4826
_CALIBRATED_CL_CEILING = 1e5


class ChlorideSafetyGate:
    """Evaluates bronze assay candidates for active chloride corrosion spikes."""

    def __init__(
        self,
        store: MuseumLedgerStore | None = None,
        limits: GatePolicyLimits | None = None,
    ) -> None:
        self._store = store
        self._limits = limits or GatePolicyLimits()

    def resolve_limits(self, policy: ConservationPolicy | None = None) -> tuple[str, GatePolicyLimits]:
        if policy is not None:
            return (
                policy.policy_revision,
                GatePolicyLimits(
                    chloride_alarm_ppm=policy.chloride_alarm_ppm,
                    rh_alarm_pct=policy.rh_alarm_pct,
                    mad_z_limit=policy.mad_z_limit,
                    severe_multiplier=self._limits.severe_multiplier,
                    extreme_multiplier=self._limits.extreme_multiplier,
                    max_quarantine_ratio=self._limits.max_quarantine_ratio,
                ),
            )
        if self._store is not None:
            active = self._store.get_active_policy()
            return self.resolve_limits(active)
        return ("pol-v1", self._limits)

    @staticmethod
    def compute_robust_chloride_stats(values: Sequence[float]) -> tuple[float, float]:
        if not values:
            return (0.0, 0.0)
        ordered = sorted(values)
        n = len(ordered)
        mid = n // 2
        median = ordered[mid] if n % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
        abs_devs = sorted(abs(v - median) for v in ordered)
        mad = abs_devs[mid] if n % 2 == 1 else 0.5 * (abs_devs[mid - 1] + abs_devs[mid])
        return (median, mad)

    def evaluate_batch(
        self,
        scaled_candidates: Sequence[ScaledCandidate],
        commit_token: str = "preview",
        policy: ConservationPolicy | None = None,
        recorded_ts: int | None = None,
    ) -> GateArbitrationReport:
        policy_rev, limits = self.resolve_limits(policy)
        now_ts = int(time.time()) if recorded_ts is None else recorded_ts

        valid_items = sorted(
            [item for item in scaled_candidates if item.is_valid and not item.candidate.is_blank_formula],
            key=lambda s: s.candidate.canonical_key(),
        )
        cl_values = [item.candidate.chloride_ppm for item in valid_items]
        median_cl, mad_cl = self.compute_robust_chloride_stats(cl_values)
        mad_denom = max(mad_cl * _MAD_SCALE, 1e-6)

        gated_list: list[GatedCandidate] = []
        quarantine_records: list[QuarantineRecord] = []
        passed_cnt = 0
        down_cnt = 0
        quar_cnt = 0

        for item in valid_items:
            cand = item.candidate
            cl = cand.chloride_ppm
            rh = cand.rh_exposure_pct
            mad_z = 0.0 if len(valid_items) < 3 or mad_cl <= 1e-12 else abs(cl - median_cl) / mad_denom
            calibrated = cl <= _CALIBRATED_CL_CEILING

            cl_ratio = (cl / max(limits.chloride_alarm_ppm, 1e-6)) if calibrated else 0.0
            rh_excess = max(0.0, (rh - limits.rh_alarm_pct) / 20.0)
            z_ratio = mad_z / max(limits.mad_z_limit, 1e-6)
            severity = round(max(cl_ratio, z_ratio) + 0.5 * rh_excess, 6)

            severe_bronze_disease = (
                (calibrated and cl >= limits.chloride_alarm_ppm * limits.severe_multiplier and rh >= limits.rh_alarm_pct)
                or (calibrated and cl >= limits.chloride_alarm_ppm * limits.extreme_multiplier)
                or (mad_z >= limits.mad_z_limit * 1.8 and cl > median_cl)
            )
            moderate_spike = (
                (calibrated and cl >= limits.chloride_alarm_ppm)
                or (mad_z >= limits.mad_z_limit and cl > median_cl)
                or (rh >= limits.rh_alarm_pct + 15.0 and cand.inhibitor_bta_pct < 1.0)
            )

            if severe_bronze_disease:
                status = "QUARANTINED"
                factor = 0.0
                reason = self._format_reason(cl, rh, mad_z, limits, severe=True)
                quar_cnt += 1
                quarantine_records.append(
                    QuarantineRecord(
                        commit_token=commit_token,
                        relic_query_id=cand.relic_query_id,
                        formula_code=cand.formula_code,
                        storeroom_id=cand.storeroom_id,
                        chloride_ppm=cl,
                        rh_exposure_pct=rh,
                        severity_score=severity,
                        reason=reason,
                        recorded_ts=now_ts,
                    )
                )
            elif moderate_spike:
                status = "DOWNWEIGHTED"
                excess = max(cl_ratio - 1.0, z_ratio - 1.0, rh_excess, 0.1)
                factor = max(0.15, min(0.85, 1.0 / (1.0 + excess)))
                reason = self._format_reason(cl, rh, mad_z, limits, severe=False)
                down_cnt += 1
            else:
                status = "PASS"
                factor = 1.0
                reason = "within_conservation_envelope"
                passed_cnt += 1

            eff_w = cand.vault_weight * factor
            if not math.isfinite(eff_w) or eff_w < 0.0:
                eff_w = 0.0
            gated_list.append(
                GatedCandidate(
                    scaled=item,
                    gate_status=status,
                    gate_factor=factor,
                    effective_weight=eff_w,
                    chloride_mad_z=mad_z,
                    severity_score=severity,
                    reason=reason,
                )
            )

        total_eval = len(valid_items)
        q_ratio = (quar_cnt / total_eval) if total_eval > 0 else 0.0
        batch_safe = total_eval > 0 and q_ratio <= limits.max_quarantine_ratio and (passed_cnt + down_cnt) > 0

        return GateArbitrationReport(
            policy_revision=policy_rev,
            total_evaluated=total_eval,
            passed_count=passed_cnt,
            downweighted_count=down_cnt,
            quarantined_count=quar_cnt,
            quarantine_ratio=q_ratio,
            batch_safe=batch_safe,
            median_chloride_ppm=median_cl,
            mad_chloride_ppm=mad_cl,
            gated_candidates=tuple(gated_list),
            quarantine_records=tuple(quarantine_records),
        )

    @staticmethod
    def _format_reason(
        cl: float,
        rh: float,
        mad_z: float,
        limits: GatePolicyLimits,
        severe: bool,
    ) -> str:
        tags: list[str] = []
        if cl <= _CALIBRATED_CL_CEILING and cl >= limits.chloride_alarm_ppm:
            tags.append("active_chloride_spike")
        if rh >= limits.rh_alarm_pct:
            tags.append("high_rh_corrosion_risk")
        if mad_z >= limits.mad_z_limit:
            tags.append("mad_chloride_outlier")
        if not tags:
            tags.append("bronze_disease_guard")
        prefix = "quarantine:" if severe else "downweight:"
        return prefix + "+".join(tags)
