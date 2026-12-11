"""Five-mode parity fuzzer, rollback dirty-state replay, and linear tracemalloc benchmark."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from bronze_sealant_find.coat_ranker.service import SealantRankerEngine
from bronze_sealant_find.formula_audit.service import FormulaAuditService
from bronze_sealant_find.museum_store.contracts import ConservationPolicy, StoreConflictError
from bronze_sealant_find.museum_store.service import MuseumLedgerStore
from bronze_sealant_find.relic_batch.contracts import AssayCandidate
from bronze_sealant_find.relic_batch.service import RelicBatchPlanner

from .contracts import (
    FiveModeParityReport, MemoryBenchReport, ModeParitySummary, RollbackReplayReport,
)

_STOREROOMS: tuple[str, ...] = ("VAULT-NORTH-A", "VAULT-SOUTH-B", "VAULT-EAST-C", "VAULT-WEST-D")
_FORMULA_BASES: tuple[str, ...] = ("BTA25-B72", "BTA30-B72", "BTA35-B44", "AMT20-B72", "PMTA15-WAX", "BTA40-SIL")


def generate_synthetic_assays(
    item_count: int = 36,
    *,
    seed: int = 1114,
    blank_slots: int = 4,
    spike_count: int = 2,
    chloride_offset: float = 0.0,
    base_ts: int = 1735680000,
) -> list[AssayCandidate]:
    """Generate deterministic bronze desalination candidate formulations across 4 storerooms."""
    rng = random.Random(seed)
    items: list[AssayCandidate] = []
    for idx in range(item_count):
        cu_sn = round(3.8 + rng.uniform(0.0, 5.4), 4)
        chloride = round(85.0 + rng.uniform(0.0, 320.0) + chloride_offset, 4)
        patina = round(18.0 + rng.uniform(0.0, 95.0), 4)
        bta = round(1.5 + rng.uniform(0.0, 3.8), 4)
        resin = round(5.0 + rng.uniform(0.0, 9.0), 4)
        rh = round(36.0 + rng.uniform(0.0, 20.0), 4)
        if idx < spike_count and chloride_offset == 0.0:
            chloride = round(1850.0 + idx * 240.0, 4)
            rh = round(68.0 + idx * 3.0, 4)
        raw_score = (
            62.0 + 2.4 * bta + 0.75 * resin + 0.9 * cu_sn
            - 0.018 * (chloride - chloride_offset) - 0.08 * patina - 0.25 * rh + rng.uniform(-1.5, 1.5)
        )
        items.append(
            AssayCandidate(
                f"REL-SHANG-{(idx // 6) + 1:03d}", f"{_FORMULA_BASES[idx % len(_FORMULA_BASES)]}-{idx:03d}",
                cu_sn, chloride, patina, bta, resin, rh,
                round(max(10.0, min(98.5, raw_score)), 4), round(0.6 + rng.uniform(0.0, 1.8), 4),
                False, base_ts + idx * 60, _STOREROOMS[idx % len(_STOREROOMS)],
            )
        )
    for b_idx in range(blank_slots):
        items.append(RelicBatchPlanner.make_blank_slot(slot_idx=b_idx))
    return items


class RelicParityFuzzer:
    """Runs 5-mode equivalence fuzzing, rollback dirty-state replay, and memory benchmarks."""

    def run_five_mode_parity(
        self,
        candidates: Sequence[AssayCandidate],
        micro_batch_size: int = 5,
        seed: int = 1114,
        top_k: int = 6,
    ) -> FiveModeParityReport:
        store = MuseumLedgerStore(":memory:")
        try:
            engine = SealantRankerEngine(store=store)
            shuffled = list(candidates)
            random.Random(seed + 77).shuffle(shuffled)
            shuffled_blanks = shuffled + [RelicBatchPlanner.make_blank_slot(slot_idx=90 + i) for i in range(3)]
            mode_specs = [
                ("single_formula", candidates, 1, False),
                ("micro_batch", candidates, max(2, micro_batch_size), False),
                ("full_batch", candidates, max(1, len(candidates)), False),
                ("shuffled_order", shuffled_blanks, max(2, micro_batch_size), False),
                ("storeroom_sharded", shuffled, max(2, micro_batch_size), True),
            ]
            summaries: list[ModeParitySummary] = []
            for mode_name, data, bsize, sharded in mode_specs:
                _, _, red, step, _, post = engine.evaluate_without_commit(
                    data, batch_size=bsize, shard_by_storeroom=sharded, top_k=top_k, commit_token=f"fuzz-{mode_name}"
                )
                summaries.append(
                    ModeParitySummary(
                        mode_name, red.active_count, red.canonical_fingerprint, step.new_weights,
                        step.new_bias, red.grad_weights, red.grad_bias, tuple(r.formula_code for r in post),
                    )
                )
            ref = summaries[0]
            max_w = max_g = max_b = 0.0
            bit_ok = rank_ok = True
            for cur in summaries[1:]:
                if (cur.weights, cur.bias, cur.grad_weights, cur.grad_bias, cur.canonical_fingerprint) != (
                    ref.weights, ref.bias, ref.grad_weights, ref.grad_bias, ref.canonical_fingerprint
                ):
                    bit_ok = False
                if cur.top_formula_codes != ref.top_formula_codes:
                    rank_ok = False
                max_w = max(max_w, *(abs(a - b) for a, b in zip(cur.weights, ref.weights)))
                max_g = max(max_g, *(abs(a - b) for a, b in zip(cur.grad_weights, ref.grad_weights)))
                max_b = max(max_b, abs(cur.bias - ref.bias))
            return FiveModeParityReport(len(candidates), micro_batch_size, bit_ok, rank_ok, max_w, max_g, max_b, tuple(summaries))
        finally:
            store.close()

    def run_policy_rollback_replay(self, seed: int = 2026) -> RollbackReplayReport:
        batch_a = generate_synthetic_assays(18, seed=seed, blank_slots=2, spike_count=1)
        batch_dirty = generate_synthetic_assays(16, seed=seed + 1, blank_slots=2, spike_count=2)
        batch_b = generate_synthetic_assays(18, seed=seed + 2, blank_slots=2, spike_count=1)
        ref_store, dirty_store, retract_store = MuseumLedgerStore(":memory:"), MuseumLedgerStore(":memory:"), MuseumLedgerStore(":memory:")
        try:
            ref_eng = SealantRankerEngine(store=ref_store)
            r1 = ref_eng.apply_batch_update(batch_a, commit_token="tok-a", expected_version=0, policy_revision="pol-v1")
            clean_final = ref_eng.apply_batch_update(
                batch_b, commit_token="tok-b", expected_version=r1.new_checkpoint.checkpoint_version, policy_revision="pol-v1"
            ).new_checkpoint

            dirty_eng = SealantRankerEngine(store=dirty_store)
            d1 = dirty_eng.apply_batch_update(batch_a, commit_token="tok-a", expected_version=0, policy_revision="pol-v1")
            dirty_store.register_policy(
                ConservationPolicy("pol-v2-exp", 400.0, 55.0, 2.5, 3.0, 0.22, 0.01, 10.0), activate=True
            )
            dirty_eng.apply_batch_update(
                batch_dirty, commit_token="tok-v2-dirty", expected_version=d1.new_checkpoint.checkpoint_version, policy_revision="pol-v2-exp"
            )
            conflict_caught = False
            try:
                dirty_eng.apply_batch_update(batch_b, commit_token="tok-stale", expected_version=0, policy_revision="pol-v2-exp")
            except StoreConflictError:
                conflict_caught = True

            restored = dirty_eng.rollback_policy("pol-v1", d1.new_checkpoint.checkpoint_version)
            policy_restored = dirty_store.get_active_policy().policy_revision == "pol-v1"
            cache_purged = dirty_eng.scaler.last_snapshot is None
            d_after = dirty_eng.apply_batch_update(
                batch_b, commit_token="tok-b-rb", expected_version=restored.checkpoint_version, policy_revision="pol-v1"
            )
            rolled_diff = max(
                max(abs(a - b) for a, b in zip(d_after.new_checkpoint.weights, clean_final.weights)),
                abs(d_after.new_checkpoint.bias - clean_final.bias),
            )

            ret_eng = SealantRankerEngine(store=retract_store)
            t1 = ret_eng.apply_batch_update(batch_a, commit_token="tok-a", expected_version=0, policy_revision="pol-v1")
            t_late = ret_eng.apply_batch_update(
                batch_dirty, commit_token="tok-late", expected_version=t1.new_checkpoint.checkpoint_version, policy_revision="pol-v1"
            )
            ret_eng.apply_batch_update(
                batch_b, commit_token="tok-b", expected_version=t_late.new_checkpoint.checkpoint_version, policy_revision="pol-v1"
            )
            recomp = ret_eng.retract_storeroom_commit("tok-late")
            retract_diff = max(
                max(abs(a - b) for a, b in zip(recomp.weights, clean_final.weights)),
                abs(recomp.bias - clean_final.bias),
            )
            return RollbackReplayReport(
                conflict_caught, policy_restored, cache_purged, rolled_diff == 0.0,
                retract_diff == 0.0, rolled_diff, retract_diff,
            )
        finally:
            ref_store.close()
            dirty_store.close()
            retract_store.close()

    def run_linear_memory_bench(self, total_items: int = 600, batches: int = 30, seed: int = 1114) -> MemoryBenchReport:
        if total_items < 1 or batches < 1:
            raise ValueError("total_items and batches must be >= 1")
        per_batch = max(1, total_items // batches)
        store = MuseumLedgerStore(":memory:")
        audit = FormulaAuditService(store=store, max_history=16)
        engine = SealantRankerEngine(store=store)
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        start_t = time.perf_counter()
        processed = 0
        try:
            for b_idx in range(batches):
                batch_items = generate_synthetic_assays(
                    item_count=per_batch, seed=seed + b_idx, blank_slots=2, spike_count=1 if per_batch >= 8 else 0
                )
                ckpt = store.get_latest_checkpoint()
                res = engine.apply_batch_update(
                    batch_items, commit_token=f"bench-b{b_idx:04d}", expected_version=ckpt.checkpoint_version,
                    policy_revision="pol-v1", batch_size=max(2, per_batch // 3), top_k=5,
                )
                audit.reconcile_commit(res)
                processed += len(batch_items)
            elapsed_sec = max(time.perf_counter() - start_t, 1e-6)
            cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()
            store.close()
        peak_kib, cur_kib = peak_bytes / 1024.0, cur_bytes / 1024.0
        return MemoryBenchReport(
            processed, batches, elapsed_sec * 1000.0, processed / elapsed_sec,
            peak_kib, cur_kib, peak_bytes / max(processed, 1), peak_kib < 16384.0,
        )
