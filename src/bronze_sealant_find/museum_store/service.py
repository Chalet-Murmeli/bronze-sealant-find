"""SQLite WAL ledger for bronze conservation policies, checkpoints, and rollback isolation."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Iterator, Sequence

from .contracts import (
    CommitEnvelope, CommitLogEntry, CommitNotFoundError, CommitReceipt,
    ConservationPolicy, PolicyMismatchError, QuarantineRecord, RankerCheckpoint,
    StoreConflictError,
)

DEFAULT_FEATURE_WEIGHTS: tuple[float, ...] = (0.18, -0.34, -0.14, 0.36, 0.22, -0.20)
DEFAULT_BIAS: float = 55.0

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS conservation_policies ("
    "policy_revision TEXT PRIMARY KEY, chloride_alarm_ppm REAL NOT NULL, "
    "rh_alarm_pct REAL NOT NULL, mad_z_limit REAL NOT NULL, max_grad_norm REAL NOT NULL, "
    "base_lr REAL NOT NULL, lr_decay REAL NOT NULL, drift_hold_threshold REAL NOT NULL, "
    "is_active INTEGER NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS ranker_checkpoints ("
    "checkpoint_version INTEGER PRIMARY KEY, policy_revision TEXT NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, step_count INTEGER NOT NULL, "
    "commit_token TEXT NOT NULL, is_retracted INTEGER NOT NULL DEFAULT 0, "
    "updated_ts INTEGER NOT NULL, FOREIGN KEY(policy_revision) REFERENCES conservation_policies(policy_revision));"
    "CREATE TABLE IF NOT EXISTS assay_commit_log ("
    "commit_token TEXT PRIMARY KEY, storeroom_id TEXT NOT NULL, policy_revision TEXT NOT NULL, "
    "base_version INTEGER NOT NULL, resulting_version INTEGER NOT NULL, candidate_count INTEGER NOT NULL, "
    "effective_weight REAL NOT NULL, status TEXT NOT NULL, window_cutoff INTEGER, "
    "payload_json TEXT NOT NULL, committed_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS quarantined_relics ("
    "quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT, commit_token TEXT NOT NULL, "
    "relic_query_id TEXT NOT NULL, formula_code TEXT NOT NULL, storeroom_id TEXT NOT NULL, "
    "chloride_ppm REAL NOT NULL, rh_exposure_pct REAL NOT NULL, severity_score REAL NOT NULL, "
    "reason TEXT NOT NULL, recorded_ts INTEGER NOT NULL);"
)


class MuseumLedgerStore:
    """Thread-safe SQLite WAL store with optimistic locking, idempotency, and rollback."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        if self._db_path != ":memory:":
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
        cur.execute("PRAGMA busy_timeout = 3000;")
        self._conn.executescript(_SCHEMA_SQL)
        if int(self._conn.execute("SELECT COUNT(*) FROM conservation_policies").fetchone()[0]) == 0:
            now = int(time.time())
            with self._write_tx():
                self._conn.execute(
                    "INSERT INTO conservation_policies VALUES (?,?,?,?,?,?,?,?,?,?)",
                    ("pol-v1", 650.0, 62.0, 3.5, 1.5, 0.08, 0.04, 6.5, 1, now),
                )
                self._conn.execute(
                    "INSERT INTO ranker_checkpoints VALUES (?,?,?,?,?,?,0,?)",
                    (0, "pol-v1", json.dumps(list(DEFAULT_FEATURE_WEIGHTS)), DEFAULT_BIAS, 0, "bootstrap-v0", now),
                )

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def register_policy(self, policy: ConservationPolicy, activate: bool = False) -> ConservationPolicy:
        now = policy.created_ts or int(time.time())
        with self._write_tx() as conn:
            if activate:
                conn.execute("UPDATE conservation_policies SET is_active = 0")
            conn.execute(
                "INSERT OR REPLACE INTO conservation_policies VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    policy.policy_revision, policy.chloride_alarm_ppm, policy.rh_alarm_pct,
                    policy.mad_z_limit, policy.max_grad_norm, policy.base_lr, policy.lr_decay,
                    policy.drift_hold_threshold, 1 if activate else 0, now,
                ),
            )
        return self.get_policy(policy.policy_revision)

    def get_policy(self, policy_revision: str) -> ConservationPolicy:
        with self._lock:
            row = self._conn.execute("SELECT * FROM conservation_policies WHERE policy_revision = ?", (policy_revision,)).fetchone()
            if row is None:
                raise PolicyMismatchError(f"Unknown conservation policy revision: {policy_revision}")
            return self._row_to_policy(row)

    def get_active_policy(self) -> ConservationPolicy:
        with self._lock:
            row = self._conn.execute("SELECT * FROM conservation_policies WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise PolicyMismatchError("No active conservation policy configured")
            return self._row_to_policy(row)

    def list_policies(self) -> list[ConservationPolicy]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM conservation_policies ORDER BY created_ts ASC, policy_revision ASC").fetchall()
            return [self._row_to_policy(r) for r in rows]

    def get_latest_checkpoint(self) -> RankerCheckpoint:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM ranker_checkpoints WHERE is_retracted = 0 ORDER BY checkpoint_version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("No active ranker checkpoint found")
            return self._row_to_checkpoint(row)

    def get_checkpoint(self, checkpoint_version: int) -> RankerCheckpoint:
        with self._lock:
            row = self._conn.execute("SELECT * FROM ranker_checkpoints WHERE checkpoint_version = ?", (checkpoint_version,)).fetchone()
            if row is None:
                raise CommitNotFoundError(f"Unknown checkpoint version: {checkpoint_version}")
            return self._row_to_checkpoint(row)

    def commit_ranker_update(self, envelope: CommitEnvelope, quarantines: Sequence[QuarantineRecord] = ()) -> CommitReceipt:
        with self._write_tx() as conn:
            existing = conn.execute("SELECT * FROM assay_commit_log WHERE commit_token = ?", (envelope.commit_token,)).fetchone()
            if existing is not None:
                ckpt_row = conn.execute("SELECT * FROM ranker_checkpoints WHERE checkpoint_version = ?", (int(existing["resulting_version"]),)).fetchone()
                return CommitReceipt(envelope.commit_token, self._row_to_checkpoint(ckpt_row), True, str(existing["status"]))

            active_pol = conn.execute("SELECT policy_revision FROM conservation_policies WHERE is_active = 1 LIMIT 1").fetchone()
            if active_pol is None or str(active_pol["policy_revision"]) != envelope.policy_revision:
                raise PolicyMismatchError(f"Pinned policy mismatch: {envelope.policy_revision}")

            latest_ver = int(conn.execute("SELECT checkpoint_version FROM ranker_checkpoints WHERE is_retracted = 0 ORDER BY checkpoint_version DESC LIMIT 1").fetchone()[0])
            if latest_ver != envelope.expected_version:
                raise StoreConflictError(f"Optimistic lock conflict: expected {envelope.expected_version}, actual {latest_ver}")

            next_ver = int(conn.execute("SELECT MAX(checkpoint_version) FROM ranker_checkpoints").fetchone()[0]) + 1
            conn.execute(
                "INSERT INTO ranker_checkpoints VALUES (?,?,?,?,?,?,0,?)",
                (next_ver, envelope.policy_revision, json.dumps(list(envelope.weights)), envelope.bias, envelope.step_count, envelope.commit_token, envelope.committed_ts),
            )
            conn.execute(
                "INSERT INTO assay_commit_log VALUES (?,?,?,?,?,?,?,'ACTIVE',?,?,?)",
                (
                    envelope.commit_token, envelope.storeroom_id, envelope.policy_revision, envelope.expected_version,
                    next_ver, envelope.candidate_count, envelope.effective_weight, envelope.window_cutoff,
                    envelope.payload_json, envelope.committed_ts,
                ),
            )
            for q in quarantines:
                conn.execute(
                    "INSERT INTO quarantined_relics (commit_token,relic_query_id,formula_code,storeroom_id,"
                    "chloride_ppm,rh_exposure_pct,severity_score,reason,recorded_ts) VALUES (?,?,?,?,?,?,?,?,?)",
                    (envelope.commit_token, q.relic_query_id, q.formula_code, q.storeroom_id, q.chloride_ppm, q.rh_exposure_pct, q.severity_score, q.reason, q.recorded_ts),
                )
        return CommitReceipt(envelope.commit_token, self.get_checkpoint(next_ver), False, "ACTIVE")

    def rollback_to_policy_and_version(self, target_policy_revision: str, target_checkpoint_version: int) -> RankerCheckpoint:
        with self._write_tx() as conn:
            if not conn.execute("SELECT 1 FROM conservation_policies WHERE policy_revision = ?", (target_policy_revision,)).fetchone():
                raise PolicyMismatchError(f"Unknown rollback policy: {target_policy_revision}")
            if not conn.execute("SELECT 1 FROM ranker_checkpoints WHERE checkpoint_version = ?", (target_checkpoint_version,)).fetchone():
                raise CommitNotFoundError(f"Unknown checkpoint version: {target_checkpoint_version}")
            conn.execute("UPDATE conservation_policies SET is_active = 0")
            conn.execute("UPDATE conservation_policies SET is_active = 1 WHERE policy_revision = ?", (target_policy_revision,))
            conn.execute("UPDATE ranker_checkpoints SET is_retracted = 1 WHERE checkpoint_version > ?", (target_checkpoint_version,))
            conn.execute("UPDATE ranker_checkpoints SET is_retracted = 0 WHERE checkpoint_version = ?", (target_checkpoint_version,))
            conn.execute("UPDATE assay_commit_log SET status = 'ROLLED_BACK' WHERE resulting_version > ? AND status = 'ACTIVE'", (target_checkpoint_version,))
            conn.execute("DELETE FROM quarantined_relics WHERE commit_token IN (SELECT commit_token FROM assay_commit_log WHERE status = 'ROLLED_BACK')")
        return self.get_latest_checkpoint()

    def mark_commit_retracted(self, commit_token: str) -> list[CommitLogEntry]:
        """Mark a late storeroom commit RETRACTED and return remaining active commits for replay."""
        with self._write_tx() as conn:
            if not conn.execute("SELECT 1 FROM assay_commit_log WHERE commit_token = ?", (commit_token,)).fetchone():
                raise CommitNotFoundError(f"Unknown commit token: {commit_token}")
            conn.execute("UPDATE assay_commit_log SET status = 'RETRACTED' WHERE commit_token = ?", (commit_token,))
            conn.execute("DELETE FROM quarantined_relics WHERE commit_token = ?", (commit_token,))
            conn.execute("UPDATE ranker_checkpoints SET is_retracted = 1 WHERE checkpoint_version > 0")
            rows = conn.execute("SELECT * FROM assay_commit_log WHERE status = 'ACTIVE' ORDER BY resulting_version ASC").fetchall()
            return [self._row_to_commit_log(r) for r in rows]

    def append_recomputed_checkpoint(self, policy_revision: str, weights: tuple[float, ...], bias: float, step_count: int, reason_token: str) -> RankerCheckpoint:
        with self._write_tx() as conn:
            next_ver = int(conn.execute("SELECT MAX(checkpoint_version) FROM ranker_checkpoints").fetchone()[0]) + 1
            conn.execute(
                "INSERT INTO ranker_checkpoints VALUES (?,?,?,?,?,?,0,?)",
                (next_ver, policy_revision, json.dumps(list(weights)), bias, step_count, reason_token, int(time.time())),
            )
        return self.get_checkpoint(next_ver)

    def list_commit_logs(self) -> list[CommitLogEntry]:
        with self._lock:
            return [self._row_to_commit_log(r) for r in self._conn.execute("SELECT * FROM assay_commit_log ORDER BY resulting_version ASC").fetchall()]

    def list_quarantined_relics(self, limit: int = 100) -> list[QuarantineRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM quarantined_relics ORDER BY quarantine_id DESC LIMIT ?", (limit,)).fetchall()
            return [
                QuarantineRecord(
                    str(r["commit_token"]), str(r["relic_query_id"]), str(r["formula_code"]), str(r["storeroom_id"]),
                    float(r["chloride_ppm"]), float(r["rh_exposure_pct"]), float(r["severity_score"]), str(r["reason"]), int(r["recorded_ts"]),
                )
                for r in rows
            ]

    @staticmethod
    def _row_to_policy(r: sqlite3.Row) -> ConservationPolicy:
        return ConservationPolicy(
            str(r["policy_revision"]), float(r["chloride_alarm_ppm"]), float(r["rh_alarm_pct"]),
            float(r["mad_z_limit"]), float(r["max_grad_norm"]), float(r["base_lr"]),
            float(r["lr_decay"]), float(r["drift_hold_threshold"]), bool(r["is_active"]), int(r["created_ts"]),
        )

    @staticmethod
    def _row_to_checkpoint(r: sqlite3.Row) -> RankerCheckpoint:
        weights = tuple(float(v) for v in json.loads(str(r["weights_json"])))
        return RankerCheckpoint(
            int(r["checkpoint_version"]), str(r["policy_revision"]), weights, float(r["bias"]),
            int(r["step_count"]), str(r["commit_token"]), bool(r["is_retracted"]), int(r["updated_ts"]),
        )

    @staticmethod
    def _row_to_commit_log(r: sqlite3.Row) -> CommitLogEntry:
        return CommitLogEntry(
            str(r["commit_token"]), str(r["storeroom_id"]), str(r["policy_revision"]),
            int(r["base_version"]), int(r["resulting_version"]), int(r["candidate_count"]),
            float(r["effective_weight"]), str(r["status"]),
            None if r["window_cutoff"] is None else int(r["window_cutoff"]),
            str(r["payload_json"]), int(r["committed_ts"]),
        )
