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
    ConservationPolicy, DispatchAuditEventRecord, DispatchOrderRecord,
    DispatchPublicationRecord, LabRecordRow, PolicyMismatchError, QuarantineRecord,
    RankerCheckpoint, StoreConflictError,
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
    "CREATE TABLE IF NOT EXISTS dispatch_orders ("
    "order_token TEXT PRIMARY KEY, policy_revision TEXT NOT NULL, request_json TEXT NOT NULL, "
    "fingerprint TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'rank', status TEXT NOT NULL DEFAULT 'OPEN', "
    "created_ts INTEGER NOT NULL, updated_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS assay_lab_records ("
    "record_id INTEGER PRIMARY KEY AUTOINCREMENT, order_token TEXT NOT NULL, batch_id TEXT NOT NULL DEFAULT '', "
    "relic_query_id TEXT NOT NULL, formula_code TEXT NOT NULL, storeroom_id TEXT NOT NULL, assay_ts INTEGER NOT NULL, "
    "record_key TEXT NOT NULL, payload_json TEXT NOT NULL, safety_override TEXT NOT NULL DEFAULT '', "
    "ingest_seq INTEGER NOT NULL, created_ts INTEGER NOT NULL, "
    "UNIQUE(order_token, record_key, assay_ts));"
    "CREATE TABLE IF NOT EXISTS dispatch_publications ("
    "publication_id INTEGER PRIMARY KEY AUTOINCREMENT, order_token TEXT NOT NULL, revision INTEGER NOT NULL, "
    "attempt_no INTEGER NOT NULL DEFAULT 1, policy_revision TEXT NOT NULL, commit_token TEXT NOT NULL, "
    "checkpoint_version INTEGER NOT NULL, status TEXT NOT NULL, board_json TEXT NOT NULL, "
    "fingerprint TEXT NOT NULL, change_json TEXT NOT NULL DEFAULT '{}', created_ts INTEGER NOT NULL, "
    "UNIQUE(order_token, revision));"
    "CREATE TABLE IF NOT EXISTS dispatch_audit_events ("
    "event_id INTEGER PRIMARY KEY AUTOINCREMENT, order_token TEXT NOT NULL, revision INTEGER NOT NULL, "
    "event_type TEXT NOT NULL, policy_revision TEXT NOT NULL, detail_json TEXT NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE INDEX IF NOT EXISTS idx_dispatch_pub_order ON dispatch_publications(order_token, revision);"
    "CREATE INDEX IF NOT EXISTS idx_lab_records_order ON assay_lab_records(order_token);"
    "CREATE INDEX IF NOT EXISTS idx_dispatch_events_order ON dispatch_audit_events(order_token, event_id);"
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

    def append_retry_checkpoint(
        self,
        policy_revision: str,
        weights: Sequence[float],
        bias: float,
        step_count: int,
        reason_token: str,
    ) -> RankerCheckpoint:
        """Persist the fresh evaluation of a same-token retry after withdrawal.

        The historical commit-log row keeps its ROLLED_BACK/RETRACTED status; the retry
        gets a new live checkpoint so callers never observe the withdrawn checkpoint.
        """
        with self._write_tx() as conn:
            next_ver = int(conn.execute("SELECT MAX(checkpoint_version) FROM ranker_checkpoints").fetchone()[0]) + 1
            conn.execute(
                "INSERT INTO ranker_checkpoints VALUES (?,?,?,?,?,?,0,?)",
                (next_ver, policy_revision, json.dumps(list(weights)), float(bias), int(step_count), reason_token, int(time.time())),
            )
        return self.get_checkpoint(next_ver)

    def get_commit_log(self, commit_token: str) -> CommitLogEntry | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM assay_commit_log WHERE commit_token = ?", (commit_token,)
            ).fetchone()
            return self._row_to_commit_log(row) if row is not None else None

    # ------------------------------------------------------------------ dispatch

    def upsert_dispatch_order(
        self,
        order_token: str,
        policy_revision: str,
        request_json: str,
        fingerprint: str,
        *,
        source: str = "rank",
        status: str = "OPEN",
    ) -> DispatchOrderRecord:
        now = int(time.time())
        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT order_token FROM dispatch_orders WHERE order_token = ?", (order_token,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO dispatch_orders VALUES (?,?,?,?,?,?,?,?)",
                    (order_token, policy_revision, request_json, fingerprint, source, status, now, now),
                )
            else:
                conn.execute(
                    "UPDATE dispatch_orders SET policy_revision=?, request_json=?, fingerprint=?, "
                    "source=?, status=?, updated_ts=? WHERE order_token=?",
                    (policy_revision, request_json, fingerprint, source, status, now, order_token),
                )
        return self.get_dispatch_order(order_token)  # type: ignore[return-value]

    def get_dispatch_order(self, order_token: str) -> DispatchOrderRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM dispatch_orders WHERE order_token = ?", (order_token,)
            ).fetchone()
            return self._row_to_dispatch_order(row) if row is not None else None

    def next_dispatch_revision(self, order_token: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(revision), 0) FROM dispatch_publications WHERE order_token = ?",
                (order_token,),
            ).fetchone()
            return int(row[0]) + 1

    def insert_dispatch_publication(
        self,
        *,
        order_token: str,
        revision: int,
        policy_revision: str,
        commit_token: str,
        checkpoint_version: int,
        status: str,
        board_json: str,
        fingerprint: str,
        change_json: str = "{}",
        attempt_no: int = 1,
    ) -> DispatchPublicationRecord:
        now = int(time.time())
        with self._write_tx() as conn:
            cur = conn.execute(
                "INSERT INTO dispatch_publications "
                "(order_token,revision,attempt_no,policy_revision,commit_token,checkpoint_version,"
                "status,board_json,fingerprint,change_json,created_ts) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (order_token, revision, attempt_no, policy_revision, commit_token, checkpoint_version,
                 status, board_json, fingerprint, change_json, now),
            )
            pub_id = int(cur.lastrowid)
        return self.get_dispatch_publication(pub_id)  # type: ignore[return-value]

    def get_dispatch_publication(self, publication_id: int) -> DispatchPublicationRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM dispatch_publications WHERE publication_id = ?", (publication_id,)
            ).fetchone()
            return self._row_to_publication(row) if row is not None else None

    def get_latest_publication(
        self, order_token: str, *, status: str | None = None
    ) -> DispatchPublicationRecord | None:
        sql = "SELECT * FROM dispatch_publications WHERE order_token = ?"
        params: list[object] = [order_token]
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY revision DESC LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return self._row_to_publication(row) if row is not None else None

    def list_publications(self, order_token: str, limit: int = 50) -> list[DispatchPublicationRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM dispatch_publications WHERE order_token = ? ORDER BY revision DESC LIMIT ?",
                (order_token, limit),
            ).fetchall()
            return [self._row_to_publication(r) for r in rows]

    def list_latest_publications(self, limit: int = 20) -> list[DispatchPublicationRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT p.* FROM dispatch_publications p JOIN ("
                "SELECT order_token, MAX(revision) AS max_rev FROM dispatch_publications GROUP BY order_token"
                ") m ON p.order_token = m.order_token AND p.revision = m.max_rev "
                "ORDER BY p.publication_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_publication(r) for r in rows]

    def list_all_publications(self, limit: int = 10000) -> list[DispatchPublicationRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM dispatch_publications ORDER BY publication_id ASC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_publication(r) for r in rows]

    def mark_publications_withdrawn(self, publication_ids: Sequence[int], reason: str) -> int:
        if not publication_ids:
            return 0
        now = int(time.time())
        with self._write_tx() as conn:
            placeholders = ",".join("?" for _ in publication_ids)
            cur = conn.execute(
                f"UPDATE dispatch_publications SET status = 'WITHDRAWN' "
                f"WHERE publication_id IN ({placeholders}) AND status = 'PUBLISHED'",
                list(publication_ids),
            )
            changed = int(cur.rowcount or 0)
            for pub_id in publication_ids:
                row = conn.execute(
                    "SELECT order_token, revision, policy_revision FROM dispatch_publications "
                    "WHERE publication_id = ?", (pub_id,)
                ).fetchone()
                if row is not None:
                    conn.execute(
                        "INSERT INTO dispatch_audit_events "
                        "(order_token,revision,event_type,policy_revision,detail_json,created_ts) "
                        "VALUES (?,?,?,?,?,?)",
                        (str(row["order_token"]), int(row["revision"]), "PUBLICATION_WITHDRAWN",
                         str(row["policy_revision"]),
                         json.dumps({"reason": reason, "publication_id": pub_id}, sort_keys=True), now),
                    )
        return changed

    def withdraw_order_publications(self, order_token: str, reason: str) -> list[int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT publication_id FROM dispatch_publications "
                "WHERE order_token = ? AND status = 'PUBLISHED' ORDER BY revision",
                (order_token,),
            ).fetchall()
            ids = [int(r["publication_id"]) for r in rows]
        self.mark_publications_withdrawn(ids, reason)
        with self._write_tx() as conn:
            conn.execute(
                "UPDATE dispatch_orders SET status = 'WITHDRAWN', updated_ts = ? WHERE order_token = ?",
                (int(time.time()), order_token),
            )
        return ids

    def withdraw_publications_for_rollback(
        self, target_policy_revision: str, target_checkpoint_version: int, reason: str
    ) -> list[int]:
        """Withdraw boards pinned to a rolled-back policy or to checkpoints above the restore point."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT publication_id FROM dispatch_publications WHERE status = 'PUBLISHED' "
                "AND (policy_revision != ? OR checkpoint_version > ?) ORDER BY publication_id",
                (target_policy_revision, int(target_checkpoint_version)),
            ).fetchall()
            ids = [int(r["publication_id"]) for r in rows]
        self.mark_publications_withdrawn(ids, reason)
        return ids

    def insert_lab_record(
        self,
        *,
        order_token: str,
        batch_id: str,
        candidate: "AssayCandidate",
        payload_json: str,
        safety_override: str = "",
        ingest_seq: int | None = None,
    ) -> LabRecordRow:
        now = int(time.time())
        record_key = f"{candidate.relic_query_id}|{candidate.formula_code}|{candidate.storeroom_id}"
        if ingest_seq is None:
            with self._lock:
                row = self._conn.execute(
                    "SELECT COALESCE(MAX(ingest_seq), 0) FROM assay_lab_records WHERE order_token = ?",
                    (order_token,),
                ).fetchone()
                ingest_seq = int(row[0]) + 1
        with self._write_tx() as conn:
            cur = conn.execute(
                "INSERT INTO assay_lab_records "
                "(order_token,batch_id,relic_query_id,formula_code,storeroom_id,assay_ts,record_key,"
                "payload_json,safety_override,ingest_seq,created_ts) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (order_token, batch_id, candidate.relic_query_id, candidate.formula_code,
                 candidate.storeroom_id, int(candidate.assay_ts), record_key, payload_json,
                 safety_override, int(ingest_seq), now),
            )
            record_id = int(cur.lastrowid)
        return self.get_lab_record(record_id)  # type: ignore[return-value]

    def get_lab_record(self, record_id: int) -> LabRecordRow | None:
        with self._lock:
            row = self._conn.execute((
                "SELECT * FROM assay_lab_records WHERE record_id = ?"), (record_id,)
            ).fetchone()
            return self._row_to_lab_record(row) if row is not None else None

    def list_lab_records(self, order_token: str) -> list[LabRecordRow]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM assay_lab_records WHERE order_token = ? ORDER BY ingest_seq ASC, record_id ASC",
                (order_token,),
            ).fetchall()
            return [self._row_to_lab_record(r) for r in rows]

    def insert_dispatch_audit_event(
        self,
        *,
        order_token: str,
        revision: int,
        event_type: str,
        policy_revision: str,
        detail: dict[str, object],
    ) -> DispatchAuditEventRecord:
        now = int(time.time())
        with self._write_tx() as conn:
            cur = conn.execute(
                "INSERT INTO dispatch_audit_events "
                "(order_token,revision,event_type,policy_revision,detail_json,created_ts) "
                "VALUES (?,?,?,?,?,?)",
                (order_token, int(revision), event_type, policy_revision,
                 json.dumps(detail, ensure_ascii=False, sort_keys=True), now),
            )
            event_id = int(cur.lastrowid)
        return self.get_dispatch_audit_event(event_id)  # type: ignore[return-value]

    def get_dispatch_audit_event(self, event_id: int) -> DispatchAuditEventRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM dispatch_audit_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            return self._row_to_audit_event(row) if row is not None else None

    def list_dispatch_audit_events(self, order_token: str | None = None, limit: int = 100) -> list[DispatchAuditEventRecord]:
        if order_token is None:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT * FROM dispatch_audit_events ORDER BY event_id DESC LIMIT ?", (limit,)
                ).fetchall()
        else:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT * FROM dispatch_audit_events WHERE order_token = ? ORDER BY event_id DESC LIMIT ?",
                    (order_token, limit),
                ).fetchall()
        return [self._row_to_audit_event(r) for r in rows]

    @staticmethod
    def _row_to_dispatch_order(r: sqlite3.Row) -> DispatchOrderRecord:
        return DispatchOrderRecord(
            str(r["order_token"]), str(r["policy_revision"]), str(r["request_json"]),
            str(r["fingerprint"]), str(r["source"]), str(r["status"]),
            int(r["created_ts"]), int(r["updated_ts"]),
        )

    @staticmethod
    def _row_to_lab_record(r: sqlite3.Row) -> LabRecordRow:
        return LabRecordRow(
            int(r["record_id"]), str(r["order_token"]), str(r["batch_id"]),
            str(r["relic_query_id"]), str(r["formula_code"]), str(r["storeroom_id"]),
            int(r["assay_ts"]), str(r["record_key"]), str(r["payload_json"]),
            str(r["safety_override"]), int(r["ingest_seq"]), int(r["created_ts"]),
        )

    @staticmethod
    def _row_to_publication(r: sqlite3.Row) -> DispatchPublicationRecord:
        return DispatchPublicationRecord(
            int(r["publication_id"]), str(r["order_token"]), int(r["revision"]), int(r["attempt_no"]),
            str(r["policy_revision"]), str(r["commit_token"]), int(r["checkpoint_version"]),
            str(r["status"]), str(r["board_json"]), str(r["fingerprint"]),
            str(r["change_json"]), int(r["created_ts"]),
        )

    @staticmethod
    def _row_to_audit_event(r: sqlite3.Row) -> DispatchAuditEventRecord:
        return DispatchAuditEventRecord(
            int(r["event_id"]), str(r["order_token"]), int(r["revision"]), str(r["event_type"]),
            str(r["policy_revision"]), str(r["detail_json"]), int(r["created_ts"]),
        )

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
