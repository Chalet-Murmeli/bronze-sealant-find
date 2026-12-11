"""Unit tests for ranking gradient accumulation, norm clipping, decay, and top-K tie-breaking."""

from __future__ import annotations

import math
import unittest

from bronze_sealant_find.alloy_scale.contracts import ScaledCandidate
from bronze_sealant_find.chloride_gate.contracts import GatedCandidate
from bronze_sealant_find.coat_ranker import SealantRankerEngine
from bronze_sealant_find.museum_store import ConservationPolicy, MuseumLedgerStore
from bronze_sealant_find.patina_sum.contracts import FinalizedReduction
from bronze_sealant_find.relic_batch import AssayCandidate
from bronze_sealant_find.relic_fuzz import generate_synthetic_assays


class TestSealantRankerEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MuseumLedgerStore(":memory:")
        self.engine = SealantRankerEngine(store=self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_global_gradient_norm_clipping_caps_update_magnitude(self) -> None:
        huge = FinalizedReduction(
            active_count=10,
            blank_skipped=0,
            quarantined_skipped=0,
            total_effective_weight=10.0,
            mean_scaled_features=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            mean_protection_score=80.0,
            grad_weights=(40.0, -30.0, 20.0, -10.0, 15.0, -25.0),
            grad_bias=-50.0,
            weighted_mse=250.0,
            canonical_fingerprint="abcd1234",
        )
        pol = ConservationPolicy(policy_revision="pol-clip", max_grad_norm=1.2, base_lr=0.1, lr_decay=0.05)
        step = self.engine.compute_update_step(
            huge, (0.1, 0.1, 0.1, 0.1, 0.1, 0.1), 50.0, step_count=0, policy=pol
        )
        self.assertTrue(step.was_clipped)
        actual_norm = math.sqrt(sum(g * g for g in step.grad_weights) + step.grad_bias**2)
        self.assertAlmostEqual(actual_norm, 1.2, places=9)
        self.assertAlmostEqual(step.clipped_grad_norm, 1.2, places=9)

    def test_decay_schedule_reduces_step_size_monotonically(self) -> None:
        red = FinalizedReduction(
            active_count=4,
            blank_skipped=0,
            quarantined_skipped=0,
            total_effective_weight=4.0,
            mean_scaled_features=(0.0,) * 6,
            mean_protection_score=75.0,
            grad_weights=(0.2, -0.1, 0.05, 0.15, -0.05, 0.1),
            grad_bias=-0.3,
            weighted_mse=4.0,
            canonical_fingerprint="efgh5678",
        )
        pol = self.store.get_active_policy()
        s0 = self.engine.compute_update_step(red, (0.0,) * 6, 55.0, step_count=0, policy=pol)
        s5 = self.engine.compute_update_step(red, (0.0,) * 6, 55.0, step_count=5, policy=pol)
        s10 = self.engine.compute_update_step(red, (0.0,) * 6, 55.0, step_count=10, policy=pol)
        self.assertGreater(s0.effective_lr, s5.effective_lr)
        self.assertGreater(s5.effective_lr, s10.effective_lr)

    def test_deterministic_tie_breaking_by_formula_and_storeroom(self) -> None:
        tied: list[GatedCandidate] = []
        for formula, room in [("BTA-Z", "VAULT-B"), ("BTA-A", "VAULT-C"), ("BTA-A", "VAULT-A")]:
            cand = AssayCandidate(
                relic_query_id="REL-TIE-01",
                formula_code=formula,
                storeroom_id=room,
                cu_sn_ratio=5.0,
                chloride_ppm=150.0,
                patina_thickness_um=35.0,
                inhibitor_bta_pct=3.0,
                resin_conc_wt=8.0,
                rh_exposure_pct=45.0,
                protection_score=85.0,
                vault_weight=1.0,
                assay_ts=1735680000,
            )
            tied.append(
                GatedCandidate(
                    scaled=ScaledCandidate(candidate=cand, scaled_features=(0.0,) * 6, is_valid=True),
                    gate_status="PASS",
                    gate_factor=1.0,
                    effective_weight=1.0,
                    chloride_mad_z=0.0,
                    severity_score=0.2,
                    reason="ok",
                )
            )
        ranked_a = self.engine.score_candidates(tied, (0.2,) * 6, 70.0, top_k=3)
        ranked_b = self.engine.score_candidates(list(reversed(tied)), (0.2,) * 6, 70.0, top_k=3)
        order = [(r.formula_code, r.storeroom_id) for r in ranked_a]
        self.assertEqual(order, [("BTA-A", "VAULT-A"), ("BTA-A", "VAULT-C"), ("BTA-Z", "VAULT-B")])
        self.assertEqual(ranked_a, ranked_b)

    def test_apply_batch_update_commits_and_replays_idempotently(self) -> None:
        assays = generate_synthetic_assays(item_count=20, seed=111, blank_slots=3, spike_count=1)
        first = self.engine.apply_batch_update(
            assays, commit_token="tok-idem-01", expected_version=0, policy_revision="pol-v1"
        )
        replay = self.engine.apply_batch_update(
            assays, commit_token="tok-idem-01", expected_version=0, policy_revision="pol-v1"
        )
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(first.new_checkpoint.checkpoint_version, replay.new_checkpoint.checkpoint_version)
        self.assertEqual(first.new_checkpoint.weights, replay.new_checkpoint.weights)

    def test_retract_late_storeroom_commit_matches_clean_recompute(self) -> None:
        b1 = generate_synthetic_assays(14, seed=501, blank_slots=2, spike_count=1)
        b_late = generate_synthetic_assays(12, seed=502, blank_slots=1, spike_count=1)
        b2 = generate_synthetic_assays(14, seed=503, blank_slots=2, spike_count=1)

        r1 = self.engine.apply_batch_update(b1, commit_token="tok-1", expected_version=0)
        r_late = self.engine.apply_batch_update(
            b_late, commit_token="tok-late", expected_version=r1.new_checkpoint.checkpoint_version
        )
        self.engine.apply_batch_update(
            b2, commit_token="tok-2", expected_version=r_late.new_checkpoint.checkpoint_version
        )
        recomputed = self.engine.retract_storeroom_commit("tok-late")

        clean_store = MuseumLedgerStore(":memory:")
        try:
            clean_eng = SealantRankerEngine(store=clean_store)
            c1 = clean_eng.apply_batch_update(b1, commit_token="tok-1", expected_version=0)
            c2 = clean_eng.apply_batch_update(
                b2, commit_token="tok-2", expected_version=c1.new_checkpoint.checkpoint_version
            )
            self.assertEqual(recomputed.weights, c2.new_checkpoint.weights)
            self.assertEqual(recomputed.bias, c2.new_checkpoint.bias)
            self.assertEqual(recomputed.step_count, c2.new_checkpoint.step_count)
        finally:
            clean_store.close()

    def test_policy_mismatch_rejected_before_commit(self) -> None:
        assays = generate_synthetic_assays(10, seed=700, blank_slots=1, spike_count=0)
        with self.assertRaises(ValueError):
            self.engine.apply_batch_update(
                assays, commit_token="tok-bad-pol", expected_version=0, policy_revision="pol-nonexistent"
            )


if __name__ == "__main__":
    unittest.main()
