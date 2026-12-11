"""Unit tests for shift-invariant bronze alloy/sealant feature scaling and XRF sentinel isolation."""

from __future__ import annotations

import math
import unittest

from bronze_sealant_find.alloy_scale import AlloyFeatureScaler
from bronze_sealant_find.museum_store import ConservationPolicy, MuseumLedgerStore
from bronze_sealant_find.relic_batch import AssayCandidate, RelicBatchPlanner


def _assay(
    idx: int,
    *,
    cu_sn: float = 5.0,
    chloride: float = 150.0,
    patina: float = 40.0,
    bta: float = 3.0,
    resin: float = 8.0,
    rh: float = 45.0,
    weight: float = 1.0,
) -> AssayCandidate:
    return AssayCandidate(
        relic_query_id=f"REL-HAN-{idx:02d}",
        formula_code=f"BTA-{idx:02d}",
        storeroom_id="VAULT-A",
        cu_sn_ratio=cu_sn,
        chloride_ppm=chloride,
        patina_thickness_um=patina,
        inhibitor_bta_pct=bta,
        resin_conc_wt=resin,
        rh_exposure_pct=rh,
        protection_score=82.0,
        vault_weight=weight,
        assay_ts=1735680000 + idx,
    )


class TestAlloyFeatureScaler(unittest.TestCase):
    def test_large_offset_shift_invariance_for_chloride_and_patina(self) -> None:
        base = [
            _assay(1, chloride=110.25, patina=22.4, cu_sn=4.1, bta=2.0, resin=6.5, rh=40.0),
            _assay(2, chloride=245.75, patina=58.9, cu_sn=6.3, bta=3.5, resin=9.0, rh=48.0),
            _assay(3, chloride=390.50, patina=91.1, cu_sn=8.0, bta=4.2, resin=11.5, rh=54.0),
        ]
        shifted = [
            _assay(
                i + 1,
                chloride=c.chloride_ppm + 1_000_000.0,
                patina=c.patina_thickness_um + 1_000_000.0,
                cu_sn=c.cu_sn_ratio,
                bta=c.inhibitor_bta_pct,
                resin=c.resin_conc_wt,
                rh=c.rh_exposure_pct,
            )
            for i, c in enumerate(base)
        ]
        scaler = AlloyFeatureScaler()
        out_base = scaler.fit_transform(base)
        out_shifted = scaler.fit_transform(shifted)

        for std_a, std_b in zip(out_base.snapshot.stds, out_shifted.snapshot.stds):
            self.assertAlmostEqual(std_a, std_b, places=10)
        for item_a, item_b in zip(out_base.scaled_candidates, out_shifted.scaled_candidates):
            for fa, fb in zip(item_a.scaled_features, item_b.scaled_features):
                self.assertAlmostEqual(fa, fb, places=10)

    def test_zero_variance_dimension_guarded_with_unit_denominator(self) -> None:
        items = [
            _assay(1, bta=3.0, resin=8.0, chloride=100.0),
            _assay(2, bta=3.0, resin=8.0, chloride=200.0),
            _assay(3, bta=3.0, resin=8.0, chloride=300.0),
        ]
        scaler = AlloyFeatureScaler()
        out = scaler.fit_transform(items)
        self.assertIn("inhibitor_bta_pct", out.snapshot.zero_var_dims)
        self.assertIn("resin_conc_wt", out.snapshot.zero_var_dims)
        self.assertEqual(out.snapshot.stds[3], 1.0)
        self.assertEqual(out.snapshot.stds[4], 1.0)
        for sc in out.scaled_candidates:
            self.assertEqual(sc.scaled_features[3], 0.0)
            self.assertEqual(sc.scaled_features[4], 0.0)
            self.assertTrue(all(math.isfinite(v) for v in sc.scaled_features))

    def test_xrf_sentinel_isolation_prevents_stat_pollution(self) -> None:
        clean = [
            _assay(1, chloride=120.0, patina=30.0),
            _assay(2, chloride=220.0, patina=50.0),
            _assay(3, chloride=320.0, patina=70.0),
        ]
        poisoned = clean + [
            _assay(4, chloride=-999.0, patina=40.0),
            _assay(5, chloride=float("nan"), patina=40.0),
            _assay(6, cu_sn=-5.0, chloride=200.0),
        ]
        scaler = AlloyFeatureScaler()
        out_clean = scaler.fit_transform(clean)
        out_poison = scaler.fit_transform(poisoned)
        self.assertEqual(out_poison.snapshot.sentinel_count, 3)
        self.assertEqual(out_clean.snapshot.means, out_poison.snapshot.means)
        self.assertEqual(out_clean.snapshot.stds, out_poison.snapshot.stds)

    def test_blank_formula_slots_do_not_change_scaling_statistics(self) -> None:
        clean = [
            _assay(1, chloride=115.0, rh=42.0),
            _assay(2, chloride=265.0, rh=51.0),
            _assay(3, chloride=330.0, rh=57.0),
        ]
        padded = clean + [
            RelicBatchPlanner.make_blank_slot(slot_idx=0),
            RelicBatchPlanner.make_blank_slot(slot_idx=1),
        ]
        scaler = AlloyFeatureScaler()
        out_clean = scaler.fit_transform(clean)
        out_padded = scaler.fit_transform(padded)
        self.assertEqual(out_clean.snapshot.sample_count, out_padded.snapshot.sample_count)
        self.assertEqual(out_clean.snapshot.means, out_padded.snapshot.means)
        self.assertEqual(out_clean.snapshot.stds, out_padded.snapshot.stds)

    def test_policy_revision_pinning_and_cache_invalidation(self) -> None:
        store = MuseumLedgerStore(":memory:")
        try:
            scaler = AlloyFeatureScaler(store=store)
            items = [_assay(1, chloride=120.0), _assay(2, chloride=240.0)]
            out1 = scaler.fit_transform(items, policy_revision="pol-v1")
            self.assertEqual(out1.snapshot.policy_revision, "pol-v1")
            with self.assertRaises(ValueError):
                scaler.fit_transform(items, policy_revision="pol-v9")

            store.register_policy(ConservationPolicy(policy_revision="pol-v2"), activate=True)
            out2 = scaler.fit_transform(items)
            self.assertEqual(out2.snapshot.policy_revision, "pol-v2")
            scaler.invalidate_cache()
            self.assertIsNone(scaler.last_snapshot)
        finally:
            store.close()

    def test_order_invariance_across_reversed_candidates(self) -> None:
        items = [
            _assay(1, cu_sn=4.0, chloride=110.0, patina=25.0, bta=2.0, resin=6.0, rh=40.0, weight=0.9),
            _assay(2, cu_sn=6.5, chloride=250.0, patina=55.0, bta=3.4, resin=8.8, rh=49.0, weight=1.4),
            _assay(3, cu_sn=8.2, chloride=380.0, patina=82.0, bta=4.1, resin=11.0, rh=56.0, weight=1.1),
        ]
        scaler = AlloyFeatureScaler()
        out_fwd = scaler.fit_transform(items)
        out_rev = scaler.fit_transform(list(reversed(items)))
        self.assertEqual(out_fwd.snapshot.means, out_rev.snapshot.means)
        self.assertEqual(out_fwd.snapshot.stds, out_rev.snapshot.stds)
        self.assertEqual(
            [c.scaled_features for c in out_fwd.scaled_candidates],
            [c.scaled_features for c in out_rev.scaled_candidates],
        )


if __name__ == "__main__":
    unittest.main()
