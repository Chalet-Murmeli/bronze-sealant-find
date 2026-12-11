"""Public facade for 5-mode parity fuzzing, rollback dirty-state replay, and memory benchmarks."""

from .contracts import (
    FiveModeParityReport,
    MemoryBenchReport,
    ModeParitySummary,
    RollbackReplayReport,
)
from .service import RelicParityFuzzer, generate_synthetic_assays

__all__ = [
    "FiveModeParityReport",
    "MemoryBenchReport",
    "ModeParitySummary",
    "RelicParityFuzzer",
    "RollbackReplayReport",
    "generate_synthetic_assays",
]
