"""Unit tests for SQLite WAL museum store, optimistic locking, idempotency, and rollback."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest

from bronze_sealant_find.museum_store import (
    CommitEnvelope,
    CommitNotFoundError,
    ConservationPolicy,
    MuseumLedgerStore,
    PolicyMismatchError,
    QuarantineRecord,
    StoreConflictError,
)


def _envelope(token: str, expected_version: int, policy: str = "pol-v1", bias: float = 56.0) -> CommitEnvelope:
    return CommitEnvelope(
        commit_token=token,
        storeroom_id="VAULT-NORTH-A",
        policy_revision=policy,
        expected_version=expected_version,
        weights=(0.2, -0.3, -0.1, 0.35, 0.25, -0.18),
        bias=bias,
        step_count=expected_version + 1,
        candidate_count=12,
        effective_weight=11.5,
        window_cutoff=1735689600,
        payload_json="[]",
        committed_ts=1735685000,
    )


class TestMuseumLedgerStore(unittest.TestCase):
    def test_wal_mode_enabled_on_file_backed_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "museum.sqlite3"
            store = MuseumLedgerStore(db_file)
            try:
                conn = sqlite3.connect(str(db_file))
                try:
                    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                finally:
                    conn.close()
                self.assertEqual(str(mode).lower(), "wal")
            finally:
                store.close()

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        store = MuseumLedgerStore(":memory:")
        try:
            r1 = store.commit_ranker_update(_envelope("tok-1", expected_version=0))
            self.assertEqual(r1.checkpoint.checkpoint_version, 1)
            with self.assertRaises(StoreConflictError):
                store.commit_ranker_update(_envelope("tok-stale", expected_version=0))
        finally:
            store.close()

    def test_idempotent_commit_token_returns_existing_checkpoint(self) -> None:
        store = MuseumLedgerStore(":memory:")
        try:
            env = _envelope("tok-idem", expected_version=0, bias=58.5)
            first = store.commit_ranker_update(env)
            replay = store.commit_ranker_update(env)
            self.assertFalse(first.idempotent_replay)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(first.checkpoint, replay.checkpoint)
            self.assertEqual(len(store.list_commit_logs()), 1)
        finally:
            store.close()

    def test_pinned_policy_mismatch_raises_policy_error(self) -> None:
        store = MuseumLedgerStore(":memory:")
        try:
            with self.assertRaises(PolicyMismatchError):
                store.commit_ranker_update(_envelope("tok-bad-pol", expected_version=0, policy="pol-v2"))
        finally:
            store.close()

    def test_rollback_isolates_rolled_back_checkpoints_and_quarantines(self) -> None:
        store = MuseumLedgerStore(":memory:")
        try:
            r1 = store.commit_ranker_update(_envelope("tok-v1", expected_version=0, bias=56.5))
            store.register_policy(ConservationPolicy(policy_revision="pol-v2"), activate=True)
            q = QuarantineRecord(
                commit_token="tok-v2",
                relic_query_id="REL-BAD-01",
                formula_code="BTA-BAD",
                storeroom_id="VAULT-B",
                chloride_ppm=2100.0,
                rh_exposure_pct=73.0,
                severity_score=3.8,
                reason="quarantine:active_chloride_spike",
                recorded_ts=1735685100,
            )
            store.commit_ranker_update(
                _envelope("tok-v2", expected_version=r1.checkpoint.checkpoint_version, policy="pol-v2", bias=61.0),
                quarantines=[q],
            )
            self.assertEqual(len(store.list_quarantined_relics()), 1)

            restored = store.rollback_to_policy_and_version("pol-v1", r1.checkpoint.checkpoint_version)
            self.assertEqual(restored.checkpoint_version, r1.checkpoint.checkpoint_version)
            self.assertEqual(store.get_active_policy().policy_revision, "pol-v1")
            self.assertEqual(len(store.list_quarantined_relics()), 0)
            logs = {e.commit_token: e.status for e in store.list_commit_logs()}
            self.assertEqual(logs["tok-v1"], "ACTIVE")
            self.assertEqual(logs["tok-v2"], "ROLLED_BACK")
        finally:
            store.close()

    def test_mark_commit_retracted_returns_surviving_commits_and_rejects_unknown(self) -> None:
        store = MuseumLedgerStore(":memory:")
        try:
            r1 = store.commit_ranker_update(_envelope("tok-1", expected_version=0))
            r2 = store.commit_ranker_update(_envelope("tok-late", expected_version=r1.checkpoint.checkpoint_version))
            store.commit_ranker_update(_envelope("tok-3", expected_version=r2.checkpoint.checkpoint_version))

            surviving = store.mark_commit_retracted("tok-late")
            self.assertEqual([e.commit_token for e in surviving], ["tok-1", "tok-3"])
            with self.assertRaises(CommitNotFoundError):
                store.mark_commit_retracted("tok-missing")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
