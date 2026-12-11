"""Contracts for 5-mode parity fuzzing, rollback dirty-state replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModeParitySummary:
    mode_name: str
    active_count: int
    canonical_fingerprint: str
    weights: tuple[float, ...]
    bias: float
    grad_weights: tuple[float, ...]
    grad_bias: float
    top_formula_codes: tuple[str, ...]


@dataclass(frozen=True)
class FiveModeParityReport:
    item_count: int
    micro_batch_size: int
    all_bit_exact: bool
    ranking_exact: bool
    max_weight_diff: float
    max_grad_diff: float
    max_bias_diff: float
    modes: tuple[ModeParitySummary, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_count": self.item_count,
            "micro_batch_size": self.micro_batch_size,
            "all_bit_exact": self.all_bit_exact,
            "ranking_exact": self.ranking_exact,
            "max_weight_diff": self.max_weight_diff,
            "max_grad_diff": self.max_grad_diff,
            "max_bias_diff": self.max_bias_diff,
            "modes": [
                {
                    "mode_name": m.mode_name,
                    "active_count": m.active_count,
                    "canonical_fingerprint": m.canonical_fingerprint,
                    "top_formula_codes": list(m.top_formula_codes),
                }
                for m in self.modes
            ],
        }


@dataclass(frozen=True)
class RollbackReplayReport:
    conflict_caught: bool
    policy_restored: bool
    cache_purged: bool
    zero_dirty_leak: bool
    retraction_exact: bool
    clean_vs_rolled_max_diff: float
    clean_vs_retracted_max_diff: float

    @property
    def passed(self) -> bool:
        return (
            self.conflict_caught
            and self.policy_restored
            and self.cache_purged
            and self.zero_dirty_leak
            and self.retraction_exact
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["passed"] = self.passed
        return data


@dataclass(frozen=True)
class MemoryBenchReport:
    total_items: int
    batch_count: int
    elapsed_ms: float
    items_per_sec: float
    peak_kib: float
    current_kib: float
    bytes_per_item: float
    memory_bounded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "batch_count": self.batch_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 1),
            "peak_kib": round(self.peak_kib, 2),
            "current_kib": round(self.current_kib, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "memory_bounded": self.memory_bounded,
        }
