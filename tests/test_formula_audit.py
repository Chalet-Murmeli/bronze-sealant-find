"""Unit tests for pre/post-commit ranking reconciliation and score-drift hold telemetry."""

from __future__ import annotations

import unittest

from bronze_sealant_find.coat_ranker import SealantRankerEngine
from bronze_sealant_find.coat_ranker.contracts import RankedFormula
from bronze_sealant_find.formula_audit import FormulaAuditService
from bronze_sealant_find.museum_store import ConservationPolicy, MuseumLedgerStore
from bronze_sealant_find.relic_batch import AssayCandidate, RelicBatchPlanner
from bronze_sealant_find.relic_fuzz import generate_synthetic_assays


class TestFormulaAuditService(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MuseumLedgerStore(":memory:")
        self.engine = SealantRankerEngine(store=self.store)
        self.audit = FormulaAuditService(store=self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_healthy_batch_receives_approved_verdict(self) -> None:
        assays = generate_synthetic_assays(item_count=20, seed=314, blank_slots=2, spike_count=1)
        res = self.engine.apply_batch_update(assays, commit_token="tok-ok-1", expected_version=0)
        summary = self.audit.reconcile_commit(res)
        self.assertEqual(summary.verdict, "APPROVED")
        self.assertFalse(summary.is_held)
        self.assertGreater(summary.active_count, 0)
        self.assertGreaterEqual(summary.telemetry.topk_overlap_ratio, 0.0)

    def test_excessive_score_drift_triggers_hold_verdict(self) -> None:
        self.store.register_policy(
            ConservationPolicy(
                policy_revision="pol-tight-drift",
                drift_hold_threshold=0.001,
                base_lr=0.12,
                max_grad_norm=2.5,
            ),
            activate=True,
        )
        assays = generate_synthetic_assays(item_count=16, seed=271, blank_slots=1, spike_count=0)
        res = self.engine.apply_batch_update(
            assays, commit_token="tok-drift-1", expected_version=0, policy_revision="pol-tight-drift"
        )
        summary = self.audit.reconcile_commit(res)
        self.assertEqual(summary.verdict, "HOLD_SCORE_DRIFT")
        self.assertTrue(summary.is_held)
        self.assertTrue(any("score_drift_exceeded" in r for r in summary.hold_reasons))

    def test_high_quarantine_batch_triggers_hold_high_quarantine(self) -> None:
        assays = [
            AssayCandidate(
                relic_query_id=f"REL-HZ-{i}",
                formula_code=f"BTA-{i}",
                storeroom_id="VAULT-D",
                cu_sn_ratio=5.0 + i * 0.2,
                chloride_ppm=150.0 if i == 0 else 2200.0 + i * 100.0,
                patina_thickness_um=40.0 + i * 3.0,
                inhibitor_bta_pct=2.5,
                resin_conc_wt=7.5,
                rh_exposure_pct=45.0 if i == 0 else 72.0,
                protection_score=80.0,
                vault_weight=1.0,
                assay_ts=1735680000 + i,
            )
            for i in range(4)
        ]
        res = self.engine.apply_batch_update(assays, commit_token="tok-haz-1", expected_version=0)
        summary = self.audit.reconcile_commit(res)
        self.assertEqual(summary.verdict, "HOLD_HIGH_QUARANTINE")
        self.assertTrue(summary.is_held)
        self.assertGreater(summary.quarantine_ratio, 0.55)

    def test_blank_only_batch_triggers_hold_empty_batch(self) -> None:
        blanks = [RelicBatchPlanner.make_blank_slot(slot_idx=i) for i in range(3)]
        res = self.engine.apply_batch_update(blanks, commit_token="tok-empty-1", expected_version=0)
        summary = self.audit.reconcile_commit(res)
        self.assertEqual(summary.verdict, "HOLD_EMPTY_BATCH")
        self.assertEqual(summary.active_count, 0)

    def test_rank_inversion_telemetry_counts_order_swaps_accurately(self) -> None:
        pre = (
            RankedFormula(1, "R1", "F-A", "V1", 90.0, 90, "PASS", 1.0),
            RankedFormula(2, "R1", "F-B", "V1", 85.0, 85, "PASS", 1.0),
            RankedFormula(3, "R1", "F-C", "V1", 80.0, 80, "PASS", 1.0),
        )
        post = (
            RankedFormula(1, "R1", "F-C", "V1", 88.0, 88, "PASS", 1.0),
            RankedFormula(2, "R1", "F-B", "V1", 86.0, 86, "PASS", 1.0),
            RankedFormula(3, "R1", "F-A", "V1", 81.0, 81, "PASS", 1.0),
        )
        telemetry = self.audit.compute_drift_telemetry(
            pre, post, (0.0,) * 6, (0.3, 0.4, 0.0, 0.0, 0.0, 0.0), 50.0, 51.0
        )
        self.assertEqual(telemetry.rank_inversions, 3)
        self.assertAlmostEqual(telemetry.weight_delta_l2, 0.5, places=9)
        self.assertAlmostEqual(telemetry.max_score_drift, 9.0, places=9)

    def test_ledger_snapshot_reflects_active_retracted_and_quarantined_counts(self) -> None:
        b1 = generate_synthetic_assays(14, seed=601, blank_slots=2, spike_count=1)
        b2 = generate_synthetic_assays(14, seed=602, blank_slots=1, spike_count=1)
        r1 = self.engine.apply_batch_update(b1, commit_token="tok-s1", expected_version=0)
        self.audit.reconcile_commit(r1)
        r2 = self.engine.apply_batch_update(
            b2, commit_token="tok-s2", expected_version=r1.new_checkpoint.checkpoint_version
        )
        self.audit.reconcile_commit(r2)
        self.engine.retract_storeroom_commit("tok-s2")

        snap = self.audit.build_ledger_snapshot()
        self.assertEqual(snap.total_commits, 2)
        self.assertEqual(snap.active_commits, 1)
        self.assertEqual(snap.retracted_commits, 1)
        self.assertEqual(snap.quarantined_total, 1)
        self.assertEqual(len(snap.recent_reconciliations), 2)


if __name__ == "__main__":
    unittest.main()
