"""SQLite WAL persistence contracts for bronze conservation policies and ranker checkpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class StoreConflictError(RuntimeError):
    """Raised when optimistic lock expected_version does not match the latest checkpoint."""


class PolicyMismatchError(ValueError):
    """Raised when a commit pins a policy revision that differs from the active policy."""


class CommitNotFoundError(KeyError):
    """Raised when retracting or inspecting an unknown commit token."""


@dataclass(frozen=True)
class ConservationPolicy:
    policy_revision: str
    chloride_alarm_ppm: float = 650.0
    rh_alarm_pct: float = 62.0
    mad_z_limit: float = 3.5
    max_grad_norm: float = 1.5
    base_lr: float = 0.08
    lr_decay: float = 0.04
    drift_hold_threshold: float = 6.5
    is_active: bool = True
    created_ts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RankerCheckpoint:
    checkpoint_version: int
    policy_revision: str
    weights: tuple[float, ...]
    bias: float
    step_count: int
    commit_token: str
    is_retracted: bool
    updated_ts: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class CommitEnvelope:
    commit_token: str
    storeroom_id: str
    policy_revision: str
    expected_version: int
    weights: tuple[float, ...]
    bias: float
    step_count: int
    candidate_count: int
    effective_weight: float
    window_cutoff: int | None
    payload_json: str
    committed_ts: int


@dataclass(frozen=True)
class CommitReceipt:
    commit_token: str
    checkpoint: RankerCheckpoint
    idempotent_replay: bool
    status: str


@dataclass(frozen=True)
class QuarantineRecord:
    commit_token: str
    relic_query_id: str
    formula_code: str
    storeroom_id: str
    chloride_ppm: float
    rh_exposure_pct: float
    severity_score: float
    reason: str
    recorded_ts: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CommitLogEntry:
    commit_token: str
    storeroom_id: str
    policy_revision: str
    base_version: int
    resulting_version: int
    candidate_count: int
    effective_weight: float
    status: str
    window_cutoff: int | None
    payload_json: str
    committed_ts: int


@dataclass(frozen=True)
class DispatchOrderRecord:
    order_token: str
    policy_revision: str
    request_json: str
    fingerprint: str
    source: str
    status: str
    created_ts: int
    updated_ts: int


@dataclass(frozen=True)
class LabRecordRow:
    record_id: int
    order_token: str
    batch_id: str
    relic_query_id: str
    formula_code: str
    storeroom_id: str
    assay_ts: int
    record_key: str
    payload_json: str
    safety_override: str
    ingest_seq: int
    created_ts: int


@dataclass(frozen=True)
class DispatchPublicationRecord:
    publication_id: int
    order_token: str
    revision: int
    attempt_no: int
    policy_revision: str
    commit_token: str
    checkpoint_version: int
    status: str
    board_json: str
    fingerprint: str
    change_json: str
    created_ts: int


@dataclass(frozen=True)
class DispatchAuditEventRecord:
    event_id: int
    order_token: str
    revision: int
    event_type: str
    policy_revision: str
    detail_json: str
    created_ts: int
