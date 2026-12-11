"""Unit tests for deterministic multi-storeroom exact-precision reduction."""

from __future__ import annotations

import random
import unittest

from bronze_sealant_find.alloy_scale import AlloyFeatureScaler
from bronze_sealant_find.chloride_gate import ChlorideSafetyGate
from bronze_sealant_find.chloride_gate.contracts import GatedCandidate
from bronze_sealant_find.alloy_scale.contracts import ScaledCandidate
from bronze_sealant_find.museum_store import DEFAULT_BIAS, DEFAULT_FEATURE_WEIGHTS
from bronze_sealant_find.patina_sum import PatinaDeterministicReducer
from bronze_sealant_find.relic_batch import RelicBatchPlanner
from bronze_sealant_find.relic_fuzz import generate_synthetic_assays


class TestPatinaDeterministicReducer(unittest.TestCase):
    def setUp(self) -> None:
        self.scaler = AlloyFeatureScaler()
        self.gate = ChlorideSafetyGate()
        self.reducer = PatinaDeterministicReducer()
        self.raw = generate_synthetic_assays(item_count=24, seed=404, blank_slots=3, spike_count=2)
        scaling = self.scaler.fit_transform(self.raw)
        self.gated = list(self.gate.evaluate_batch(scaling.scaled_candidates).gated_candidates)

    def test_five_mode_reduction_is_bit_identical(self) -> None:
        single = self.reducer.reduce_micro_batches(
            [[g] for g in self.gated], DEFAULT_FEATURE_WEIGHTS, DEFAULT_BIAS
        )
        micro = self.reducer.reduce_micro_batches(
            [self.gated[i : i + 5] for i in range(0, len(self.gated), 5)],
            DEFAULT_FEATURE_WEIGHTS,
            DEFAULT_BIAS,
        )
        full = self.reducer.reduce_micro_batches(
            [self.gated], DEFAULT_FEATURE_WEIGHTS, DEFAULT_BIAS
        )
        shuffled = list(self.gated)
        random.Random(99).shuffle(shuffled)
        shuf_res = self.reducer.reduce_micro_batches(
            [shuffled[i : i + 4] for i in range(0, len(shuffled), 4)],
            DEFAULT_FEATURE_WEIGHTS,
            DEFAULT_BIAS,
        )
        by_room: dict[str, list[GatedCandidate]] = {}
        for g in shuffled:
            by_room.setdefault(g.scaled.candidate.storeroom_id, []).append(g)
        sharded = self.reducer.reduce_micro_batches(
            [by_room[k] for k in sorted(by_room)],
            DEFAULT_FEATURE_WEIGHTS,
            DEFAULT_BIAS,
        )

        for candidate_res in (micro, full, shuf_res, sharded):
            self.assertEqual(candidate_res.grad_weights, single.grad_weights)
            self.assertEqual(candidate_res.grad_bias, single.grad_bias)
            self.assertEqual(candidate_res.mean_scaled_features, single.mean_scaled_features)
            self.assertEqual(candidate_res.total_effective_weight, single.total_effective_weight)
            self.assertEqual(candidate_res.canonical_fingerprint, single.canonical_fingerprint)

    def test_blank_slot_contributes_exact_zero(self) -> None:
        clean = self.reducer.reduce_micro_batches([self.gated], DEFAULT_FEATURE_WEIGHTS, DEFAULT_BIAS)
        blank_cand = RelicBatchPlanner.make_blank_slot(slot_idx=7)
        blank_gated = GatedCandidate(
            scaled=ScaledCandidate(
                candidate=blank_cand,
                scaled_features=(9.0, 9.0, 9.0, 9.0, 9.0, 9.0),
                is_valid=True,
            ),
            gate_status="PASS",
            gate_factor=1.0,
            effective_weight=100.0,
            chloride_mad_z=0.0,
            severity_score=0.0,
            reason="blank",
        )
        with_blank = self.reducer.reduce_micro_batches(
            [self.gated + [blank_gated]], DEFAULT_FEATURE_WEIGHTS, DEFAULT_BIAS
        )
        self.assertEqual(with_blank.blank_skipped, 1)
        self.assertEqual(with_blank.active_count, clean.active_count)
        self.assertEqual(with_blank.grad_weights, clean.grad_weights)
        self.assertEqual(with_blank.grad_bias, clean.grad_bias)

    def test_quarantined_items_skipped_from_gradients(self) -> None:
        quar_items = [g for g in self.gated if g.is_quarantined]
        self.assertGreater(len(quar_items), 0)
        only_quar = self.reducer.reduce_micro_batches(
            [quar_items], DEFAULT_FEATURE_WEIGHTS, DEFAULT_BIAS
        )
        self.assertEqual(only_quar.active_count, 0)
        self.assertEqual(only_quar.quarantined_skipped, len(quar_items))
        self.assertEqual(only_quar.grad_weights, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(only_quar.grad_bias, 0.0)

    def test_shard_merge_order_is_commutative(self) -> None:
        s1 = self.reducer.reduce_shard(self.gated[:8], DEFAULT_FEATURE_WEIGHTS, DEFAULT_BIAS, "s1")
        s2 = self.reducer.reduce_shard(self.gated[8:16], DEFAULT_FEATURE_WEIGHTS, DEFAULT_BIAS, "s2")
        s3 = self.reducer.reduce_shard(self.gated[16:], DEFAULT_FEATURE_WEIGHTS, DEFAULT_BIAS, "s3")
        f_abc = self.reducer.finalize_shard(self.reducer.merge_shards([s1, s2, s3]))
        f_cba = self.reducer.finalize_shard(self.reducer.merge_shards([s3, s2, s1]))
        self.assertEqual(f_abc, f_cba)

    def test_empty_batch_returns_zero_reduction(self) -> None:
        res = self.reducer.reduce_micro_batches([], DEFAULT_FEATURE_WEIGHTS, DEFAULT_BIAS)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.total_effective_weight, 0.0)
        self.assertEqual(res.weighted_mse, 0.0)

    def test_invalid_weight_dimension_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.reducer.reduce_shard(self.gated, (0.1, 0.2), DEFAULT_BIAS)


if __name__ == "__main__":
    unittest.main()
