"""Unit tests for active bronze-disease chloride-spike detection and quarantine arbitration."""

from __future__ import annotations

import unittest

from bronze_sealant_find.alloy_scale import AlloyFeatureScaler
from bronze_sealant_find.chloride_gate import ChlorideSafetyGate
from bronze_sealant_find.museum_store import ConservationPolicy, MuseumLedgerStore
from bronze_sealant_find.relic_batch import AssayCandidate


def _cand(idx: int, chloride: float, rh: float = 45.0, bta: float = 3.0) -> AssayCandidate:
    return AssayCandidate(
        relic_query_id=f"REL-QIN-{idx:02d}",
        formula_code=f"BTA30-{idx:02d}",
        storeroom_id="VAULT-EAST-C",
        cu_sn_ratio=5.5,
        chloride_ppm=chloride,
        patina_thickness_um=40.0 + idx,
        inhibitor_bta_pct=bta,
        resin_conc_wt=8.5,
        rh_exposure_pct=rh,
        protection_score=84.0,
        vault_weight=1.0,
        assay_ts=1735680000 + idx,
    )


class TestChlorideSafetyGate(unittest.TestCase):
    def setUp(self) -> None:
        self.scaler = AlloyFeatureScaler()
        self.gate = ChlorideSafetyGate()

    def test_severe_bronze_disease_chloride_and_rh_quarantined(self) -> None:
        items = [
            _cand(1, chloride=140.0, rh=42.0),
            _cand(2, chloride=160.0, rh=44.0),
            _cand(3, chloride=155.0, rh=45.0),
            _cand(4, chloride=1350.0, rh=71.0),
        ]
        scaled = self.scaler.fit_transform(items).scaled_candidates
        report = self.gate.evaluate_batch(scaled, commit_token="tok-quar-1")
        self.assertEqual(report.quarantined_count, 1)
        self.assertEqual(report.passed_count, 3)
        self.assertTrue(report.batch_safe)
        self.assertEqual(report.quarantine_records[0].formula_code, "BTA30-04")
        quar_item = [g for g in report.gated_candidates if g.scaled.candidate.formula_code == "BTA30-04"][0]
        self.assertEqual(quar_item.effective_weight, 0.0)
        self.assertEqual(quar_item.gate_status, "QUARANTINED")

    def test_moderate_chloride_spike_is_downweighted_not_dropped(self) -> None:
        items = [
            _cand(1, chloride=240.0, rh=44.0),
            _cand(2, chloride=360.0, rh=45.0),
            _cand(3, chloride=480.0, rh=46.0),
            _cand(4, chloride=720.0, rh=50.0),
        ]
        scaled = self.scaler.fit_transform(items).scaled_candidates
        report = self.gate.evaluate_batch(scaled)
        self.assertEqual(report.quarantined_count, 0)
        self.assertEqual(report.downweighted_count, 1)
        dw = [g for g in report.gated_candidates if g.gate_status == "DOWNWEIGHTED"][0]
        self.assertGreater(dw.gate_factor, 0.14)
        self.assertLess(dw.gate_factor, 0.90)

    def test_excessive_quarantine_ratio_marks_batch_unsafe(self) -> None:
        items = [
            _cand(1, chloride=150.0, rh=44.0),
            _cand(2, chloride=1900.0, rh=72.0),
            _cand(3, chloride=2100.0, rh=74.0),
            _cand(4, chloride=2300.0, rh=76.0),
        ]
        scaled = self.scaler.fit_transform(items).scaled_candidates
        report = self.gate.evaluate_batch(scaled)
        self.assertEqual(report.quarantined_count, 3)
        self.assertGreater(report.quarantine_ratio, 0.55)
        self.assertFalse(report.batch_safe)

    def test_mad_outlier_isolated_even_under_shifted_baseline(self) -> None:
        offset = 1_000_000.0
        items = [
            _cand(1, chloride=offset + 100.0),
            _cand(2, chloride=offset + 105.0),
            _cand(3, chloride=offset + 110.0),
            _cand(4, chloride=offset + 112.0),
            _cand(5, chloride=offset + 108.0),
            _cand(6, chloride=offset + 450.0),
        ]
        scaled = self.scaler.fit_transform(items).scaled_candidates
        report = self.gate.evaluate_batch(scaled)
        self.assertEqual(report.quarantined_count, 1)
        self.assertEqual(report.quarantine_records[0].formula_code, "BTA30-06")

    def test_gate_respects_active_policy_from_museum_store(self) -> None:
        store = MuseumLedgerStore(":memory:")
        try:
            store.register_policy(
                ConservationPolicy(policy_revision="pol-strict", chloride_alarm_ppm=300.0, rh_alarm_pct=55.0),
                activate=True,
            )
            gate = ChlorideSafetyGate(store=store)
            items = [_cand(1, chloride=120.0, rh=42.0), _cand(2, chloride=520.0, rh=58.0)]
            scaled = self.scaler.fit_transform(items).scaled_candidates
            report = gate.evaluate_batch(scaled)
            self.assertEqual(report.policy_revision, "pol-strict")
            self.assertEqual(report.quarantined_count, 1)
        finally:
            store.close()

    def test_order_invariance_of_arbitration_report(self) -> None:
        items = [
            _cand(1, chloride=120.0),
            _cand(2, chloride=180.0),
            _cand(3, chloride=800.0, rh=50.0),
            _cand(4, chloride=2200.0, rh=70.0),
        ]
        s_fwd = self.scaler.fit_transform(items).scaled_candidates
        s_rev = self.scaler.fit_transform(list(reversed(items))).scaled_candidates
        r_fwd = self.gate.evaluate_batch(s_fwd, recorded_ts=1700000000)
        r_rev = self.gate.evaluate_batch(s_rev, recorded_ts=1700000000)
        self.assertEqual(r_fwd, r_rev)


if __name__ == "__main__":
    unittest.main()
