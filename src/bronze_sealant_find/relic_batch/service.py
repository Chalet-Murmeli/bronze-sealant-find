"""Micro-batch slicing, blank-formula masking, and assay-window filtering for bronze assays."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .contracts import AssayCandidate, BatchPlanSummary, MicroBatchSlice, TaggedCandidate


class RelicBatchPlanner:
    """Prepares candidate streams into masked micro-batches or storeroom-scoped shards."""

    def __init__(self, default_batch_size: int = 8) -> None:
        if default_batch_size < 1:
            raise ValueError("default_batch_size must be >= 1")
        self._default_batch_size = default_batch_size

    def tag_candidate(
        self,
        candidate: AssayCandidate,
        window_cutoff: int | None = None,
    ) -> TaggedCandidate:
        if candidate.is_blank_formula or not candidate.formula_code.strip():
            return TaggedCandidate(candidate=candidate, active_mask=False, mask_reason="blank_slot")
        if not candidate.relic_query_id.strip():
            return TaggedCandidate(candidate=candidate, active_mask=False, mask_reason="blank_query")
        if window_cutoff is not None and candidate.assay_ts > window_cutoff:
            return TaggedCandidate(candidate=candidate, active_mask=False, mask_reason="after_window_cutoff")
        if not math.isfinite(candidate.vault_weight) or candidate.vault_weight <= 0.0:
            return TaggedCandidate(candidate=candidate, active_mask=False, mask_reason="zero_or_invalid_weight")
        if not math.isfinite(candidate.protection_score):
            return TaggedCandidate(candidate=candidate, active_mask=False, mask_reason="invalid_score")
        return TaggedCandidate(candidate=candidate, active_mask=True, mask_reason="active")

    def tag_stream(
        self,
        candidates: Iterable[AssayCandidate],
        window_cutoff: int | None = None,
    ) -> list[TaggedCandidate]:
        return [self.tag_candidate(item, window_cutoff=window_cutoff) for item in candidates]

    def build_micro_batches(
        self,
        candidates: Sequence[AssayCandidate],
        batch_size: int | None = None,
        window_cutoff: int | None = None,
        pad_to_multiple: bool = False,
    ) -> tuple[list[MicroBatchSlice], BatchPlanSummary]:
        size = self._default_batch_size if batch_size is None else batch_size
        if size < 1:
            raise ValueError("batch_size must be >= 1")

        tagged = self.tag_stream(candidates, window_cutoff=window_cutoff)
        if pad_to_multiple and tagged:
            rem = len(tagged) % size
            if rem != 0:
                pad_needed = size - rem
                for idx in range(pad_needed):
                    blank = self.make_blank_slot(slot_idx=idx)
                    tagged.append(TaggedCandidate(candidate=blank, active_mask=False, mask_reason="blank_slot"))

        slices: list[MicroBatchSlice] = []
        for slice_idx, start in enumerate(range(0, len(tagged), size)):
            chunk = tuple(tagged[start : start + size])
            active_cnt = sum(1 for t in chunk if t.active_mask)
            blank_cnt = sum(1 for t in chunk if t.mask_reason in {"blank_slot", "blank_query"})
            expired_cnt = sum(1 for t in chunk if t.mask_reason == "after_window_cutoff")
            rooms = sorted({t.candidate.storeroom_id for t in chunk if t.active_mask})
            scope = rooms[0] if len(rooms) == 1 else ("MIXED" if rooms else "EMPTY")
            slices.append(
                MicroBatchSlice(
                    slice_index=slice_idx,
                    storeroom_scope=scope,
                    items=chunk,
                    active_count=active_cnt,
                    blank_count=blank_cnt,
                    expired_count=expired_cnt,
                )
            )

        summary = self._summarize(tagged, slices, window_cutoff)
        return slices, summary

    def shard_by_storeroom(
        self,
        candidates: Sequence[AssayCandidate],
        window_cutoff: int | None = None,
    ) -> tuple[list[MicroBatchSlice], BatchPlanSummary]:
        tagged = self.tag_stream(candidates, window_cutoff=window_cutoff)
        buckets: dict[str, list[TaggedCandidate]] = {}
        for item in tagged:
            room = item.candidate.storeroom_id if item.active_mask else "__INACTIVE__"
            buckets.setdefault(room, []).append(item)

        slices: list[MicroBatchSlice] = []
        for idx, room in enumerate(sorted(buckets)):
            chunk = tuple(buckets[room])
            active_cnt = sum(1 for t in chunk if t.active_mask)
            blank_cnt = sum(1 for t in chunk if t.mask_reason in {"blank_slot", "blank_query"})
            expired_cnt = sum(1 for t in chunk if t.mask_reason == "after_window_cutoff")
            slices.append(
                MicroBatchSlice(
                    slice_index=idx,
                    storeroom_scope=room,
                    items=chunk,
                    active_count=active_cnt,
                    blank_count=blank_cnt,
                    expired_count=expired_cnt,
                )
            )
        summary = self._summarize(tagged, slices, window_cutoff)
        return slices, summary

    def extract_active_candidates(
        self,
        slices: Sequence[MicroBatchSlice],
    ) -> list[AssayCandidate]:
        result: list[AssayCandidate] = []
        for sl in slices:
            for item in sl.items:
                if item.active_mask:
                    result.append(item.candidate)
        return result

    def canonicalize_active(
        self,
        candidates: Iterable[AssayCandidate],
        window_cutoff: int | None = None,
    ) -> list[AssayCandidate]:
        active = [
            t.candidate
            for t in self.tag_stream(candidates, window_cutoff=window_cutoff)
            if t.active_mask
        ]
        active.sort(key=lambda c: c.canonical_key())
        return active

    @staticmethod
    def make_blank_slot(
        slot_idx: int = 0,
        storeroom_id: str = "VAULT-PAD",
        poison_chloride_ppm: float = 999999.0,
    ) -> AssayCandidate:
        """Create a padded blank slot with extreme decoy features to verify zero-leakage masking."""
        return AssayCandidate(
            relic_query_id="",
            formula_code=f"BLANK-PAD-{slot_idx:03d}",
            storeroom_id=storeroom_id,
            cu_sn_ratio=99.9,
            chloride_ppm=poison_chloride_ppm,
            patina_thickness_um=88888.0,
            inhibitor_bta_pct=50.0,
            resin_conc_wt=90.0,
            rh_exposure_pct=99.0,
            protection_score=0.0,
            vault_weight=100.0,
            is_blank_formula=True,
            assay_ts=0,
        )

    @staticmethod
    def _summarize(
        tagged: Sequence[TaggedCandidate],
        slices: Sequence[MicroBatchSlice],
        window_cutoff: int | None,
    ) -> BatchPlanSummary:
        active_cnt = sum(1 for t in tagged if t.active_mask)
        blank_cnt = sum(1 for t in tagged if t.mask_reason in {"blank_slot", "blank_query"})
        expired_cnt = sum(1 for t in tagged if t.mask_reason == "after_window_cutoff")
        zero_w_cnt = sum(1 for t in tagged if t.mask_reason == "zero_or_invalid_weight")
        rooms = tuple(sorted({t.candidate.storeroom_id for t in tagged if t.active_mask}))
        return BatchPlanSummary(
            total_input=len(tagged),
            active_count=active_cnt,
            blank_count=blank_cnt,
            expired_count=expired_cnt,
            zero_weight_count=zero_w_cnt,
            slice_count=len(slices),
            window_cutoff=window_cutoff,
            storerooms=rooms,
        )
