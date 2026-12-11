"""Unit tests for 5-mode parity fuzzer, rollback dirty-state replay, and linear memory benchmark."""

from __future__ import annotations

import unittest

from bronze_sealant_find.relic_fuzz import RelicParityFuzzer, generate_synthetic_assays


class TestRelicParityFuzzer(unittest.TestCase):
    def setUp(self) -> None:
        self.fuzzer = RelicParityFuzzer()

    def test_five_mode_parity_exact_across_all_execution_modes(self) -> None:
        assays = generate_synthetic_assays(item_count=32, seed=1114, blank_slots=5, spike_count=2)
        report = self.fuzzer.run_five_mode_parity(assays, micro_batch_size=5, top_k=6)
        self.assertTrue(report.all_bit_exact)
        self.assertTrue(report.ranking_exact)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_grad_diff, 0.0)
        self.assertEqual(report.max_bias_diff, 0.0)
        self.assertEqual(len(report.modes), 5)

    def test_five_mode_parity_holds_under_large_chloride_offset(self) -> None:
        shifted = generate_synthetic_assays(
            item_count=24, seed=2025, blank_slots=4, spike_count=0, chloride_offset=2_000_000.0
        )
        report = self.fuzzer.run_five_mode_parity(shifted, micro_batch_size=4, top_k=5)
        self.assertTrue(report.all_bit_exact)
        self.assertTrue(report.ranking_exact)
        self.assertEqual(report.max_weight_diff, 0.0)

    def test_policy_rollback_and_retraction_replay_zero_dirty_leak(self) -> None:
        report = self.fuzzer.run_policy_rollback_replay(seed=2026)
        self.assertTrue(report.passed)
        self.assertTrue(report.conflict_caught)
        self.assertTrue(report.policy_restored)
        self.assertTrue(report.cache_purged)
        self.assertTrue(report.zero_dirty_leak)
        self.assertTrue(report.retraction_exact)
        self.assertEqual(report.clean_vs_rolled_max_diff, 0.0)
        self.assertEqual(report.clean_vs_retracted_max_diff, 0.0)

    def test_linear_memory_bench_stays_bounded(self) -> None:
        bench = self.fuzzer.run_linear_memory_bench(total_items=96, batches=6, seed=1114)
        self.assertTrue(bench.memory_bounded)
        self.assertGreater(bench.items_per_sec, 0.0)
        self.assertGreater(bench.total_items, 90)
        self.assertLess(bench.peak_kib, 16384.0)

    def test_synthetic_generator_is_seed_deterministic(self) -> None:
        a = generate_synthetic_assays(item_count=15, seed=888, blank_slots=2, spike_count=1)
        b = generate_synthetic_assays(item_count=15, seed=888, blank_slots=2, spike_count=1)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 17)

    def test_invalid_bench_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.fuzzer.run_linear_memory_bench(total_items=0, batches=5)


if __name__ == "__main__":
    unittest.main()
