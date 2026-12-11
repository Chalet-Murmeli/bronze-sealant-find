"""Unit tests for bronze assay micro-batch slicing, blank-slot masking, and window cutoffs."""

from __future__ import annotations

import unittest

from bronze_sealant_find.relic_batch import AssayCandidate, RelicBatchPlanner


def _make_candidate(
    idx: int,
    *,
    room: str = "VAULT-NORTH-A",
    ts: int = 1735680000,
    weight: float = 1.0,
    is_blank: bool = False,
    formula: str | None = None,
) -> AssayCandidate:
    return AssayCandidate(
        relic_query_id=f"REL-ZHOU-{idx:02d}",
        formula_code=f"BTA30-B72-{idx:02d}" if formula is None else formula,
        storeroom_id=room,
        cu_sn_ratio=5.2,
        chloride_ppm=140.0 + idx * 12.0,
        patina_thickness_um=38.0 + idx * 2.0,
        inhibitor_bta_pct=3.0,
        resin_conc_wt=8.0,
        rh_exposure_pct=45.0,
        protection_score=86.5,
        vault_weight=weight,
        is_blank_formula=is_blank,
        assay_ts=ts + idx * 10,
    )


class TestRelicBatchPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.planner = RelicBatchPlanner(default_batch_size=3)

    def test_blank_slot_mask_excludes_padded_formulas(self) -> None:
        items = [
            _make_candidate(1),
            RelicBatchPlanner.make_blank_slot(slot_idx=1),
            _make_candidate(2, is_blank=True),
            _make_candidate(3, formula="   "),
        ]
        slices, summary = self.planner.build_micro_batches(items, batch_size=2)
        active = self.planner.extract_active_candidates(slices)
        self.assertEqual(summary.total_input, 4)
        self.assertEqual(summary.active_count, 1)
        self.assertEqual(summary.blank_count, 3)
        self.assertEqual([c.formula_code for c in active], ["BTA30-B72-01"])

    def test_assay_window_cutoff_drops_late_samples(self) -> None:
        items = [
            _make_candidate(1, ts=1000),
            _make_candidate(2, ts=1500),
            _make_candidate(3, ts=2200),
        ]
        slices, summary = self.planner.build_micro_batches(items, batch_size=2, window_cutoff=1600)
        active = self.planner.extract_active_candidates(slices)
        self.assertEqual(summary.expired_count, 1)
        self.assertEqual(summary.active_count, 2)
        self.assertEqual(len(active), 2)
        self.assertTrue(all(c.assay_ts <= 1600 for c in active))

    def test_pad_to_multiple_adds_zero_leak_blanks(self) -> None:
        items = [_make_candidate(i) for i in range(1, 5)]
        slices, summary = self.planner.build_micro_batches(items, batch_size=3, pad_to_multiple=True)
        self.assertEqual(len(slices), 2)
        self.assertEqual(len(slices[1].items), 3)
        self.assertEqual(summary.active_count, 4)
        self.assertEqual(summary.blank_count, 2)
        self.assertEqual(len(self.planner.extract_active_candidates(slices)), 4)

    def test_shard_by_storeroom_groups_active_records_deterministically(self) -> None:
        items = [
            _make_candidate(1, room="VAULT-SOUTH-B"),
            _make_candidate(2, room="VAULT-NORTH-A"),
            _make_candidate(3, room="VAULT-SOUTH-B"),
            RelicBatchPlanner.make_blank_slot(slot_idx=0),
        ]
        slices, summary = self.planner.shard_by_storeroom(items)
        self.assertEqual(summary.storerooms, ("VAULT-NORTH-A", "VAULT-SOUTH-B"))
        scopes = [sl.storeroom_scope for sl in slices]
        self.assertEqual(scopes, ["VAULT-NORTH-A", "VAULT-SOUTH-B", "__INACTIVE__"])
        self.assertEqual(summary.active_count, 3)

    def test_zero_and_non_finite_weights_are_masked(self) -> None:
        items = [
            _make_candidate(1, weight=1.5),
            _make_candidate(2, weight=0.0),
            _make_candidate(3, weight=-0.4),
            _make_candidate(4, weight=float("nan")),
        ]
        _, summary = self.planner.build_micro_batches(items, batch_size=4)
        self.assertEqual(summary.active_count, 1)
        self.assertEqual(summary.zero_weight_count, 3)

    def test_canonicalize_active_is_order_invariant(self) -> None:
        items = [_make_candidate(3), _make_candidate(1), _make_candidate(2)]
        canon_a = self.planner.canonicalize_active(items)
        canon_b = self.planner.canonicalize_active(list(reversed(items)))
        self.assertEqual([c.canonical_key() for c in canon_a], [c.canonical_key() for c in canon_b])


if __name__ == "__main__":
    unittest.main()
