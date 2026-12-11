"""Compatibility facade for the safety-first dispatch subsystem.

The canonical implementation lives in :mod:`bronze_sealant_find.safe_dispatch`; this
package re-exports its public surface so callers using the ``safety_dispatch`` vocabulary
resolve the same implementation.
"""

from bronze_sealant_find.safe_dispatch import *  # noqa: F401,F403
from bronze_sealant_find.safe_dispatch import (  # noqa: F401
    BoardChange,
    DispatchBoard,
    DispatchNotFoundError,
    DispatchParityReport,
    DispatchPolicy,
    DispatchSubmission,
    FormulaRecommendation,
    RecommendationDispatchService,
    RelicChange,
    RelicDispatch,
    SafetyDispatchOrchestrator,
    SafetyDispatchService,
    board_from_dict,
    build_board_from_pipeline,
    build_relic_dispatches,
    diff_boards,
)

__all__ = [
    "BoardChange",
    "DispatchBoard",
    "DispatchNotFoundError",
    "DispatchParityReport",
    "DispatchPolicy",
    "DispatchSubmission",
    "FormulaRecommendation",
    "RecommendationDispatchService",
    "RelicChange",
    "RelicDispatch",
    "SafetyDispatchOrchestrator",
    "SafetyDispatchService",
    "board_from_dict",
    "build_board_from_pipeline",
    "build_relic_dispatches",
    "diff_boards",
]
