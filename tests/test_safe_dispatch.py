"""Acceptance tests for safety-first per-relic dispatch and the seven brief requirements.

Covers:
1. multi-relic batches never squeeze a relic that owns a safe formula off the board;
2. heavy-corrosion relics never get a high-risk liquid ordered ahead of a safe liquid;
3. every relic with a safe formula has a SAFE primary recommendation;
4. late lab records that change safety conclusions update board + audit in one revision;
5. same-order retry after strategy rollback never resurrects withdrawn recommendations;
6. staged assay batches match the whole-batch board signature within time/memory caps;
7. the system decides READY / PROVISIONAL / PENDING / BLOCKED release per relic.
"""

from __future__ import annotations

import json
import unittest

from bronze_sealant_find.alloy_scale.contracts import ScaledCandidate
from bronze_sealant_find.chloride_gate.contracts import GatedCandidate
from bronze_sealant_find.cli import run_dispatch_command
from bronze_sealant_find.coat_ranker import SealantRankerEngine
from bronze_sealant_find.formula_audit import FormulaAuditService
from bronze_sealant_find.http_api import BronzeSealantApiApp
from bronze_sealant_find.museum_store import ConservationPolicy, MuseumLedgerStore
from bronze_sealant_find.relic_batch import AssayCandidate
from bronze_sealant_find.relic_fuzz import generate_synthetic_assays
from bronze_sealant_find.safe_dispatch import (
    DispatchPolicy,
    SafetyDispatchService,
)


BASE_TS = 1_735_680_000


def make_candidate(
    relic: str,
    formula: str,
    chloride: float = 150.0,
    rh: float = 44.0,
    score: float = 82.0,
    *,
    cu: float = 5.0,
    patina: float = 40.0,
    bta: float = 3.0,
    resin: float = 8.0,
    ts: int = BASE_TS,
    room: str = "VAULT-A",
    safety_verdict: str = "",
) -> AssayCandidate:
    return AssayCandidate(
        relic_query_id=relic,
        formula_code=formula,
        cu_sn_ratio=cu,
        chloride_ppm=chloride,
        patina_thickness_um=patina,
        inhibitor_bta_pct=bta,
        resin_conc_wt=resin,
        rh_exposure_pct=rh,
        protection_score=score,
        vault_weight=1.0,
        is_blank_formula=False,
        assay_ts=ts,
        storeroom_id=room,
        safety_verdict=safety_verdict,
    )


def multi_relic_batch() -> list[AssayCandidate]:
    return [
        make_candidate("REL-HZ-1", "SAFE-BTA30", 160.0, 44.0, 78.0),
        make_candidate("REL-HZ-1", "RISKY-HIGHCL", 2300.0, 74.0, 99.0),
        make_candidate("REL-QING-2", "SAFE-BTA25", 120.0, 42.0, 80.0),
        make_candidate("REL-QING-2", "LOUD-SCORE", 300.0, 50.0, 95.0),
        make_candidate("REL-HAN-3", "SAFE-PMTA", 150.0, 45.0, 76.0),
        make_candidate("REL-HAN-3", "RISKY2", 2100.0, 70.0, 97.0),
    ]


def bad_strategy_batch() -> list[AssayCandidate]:
    return [
        make_candidate("REL-RB-1", "GOOD-SAFE", 160.0, 44.0, 70.0, cu=4.8, patina=42.0),
        make_candidate("REL-RB-1", "BAD-RISKY", 2300.0, 74.0, 99.0, cu=38.0, patina=200.0, bta=14.0, resin=34.0),
    ]


class TestSafetyFirstOrdering(unittest.TestCase):
    """Requirements 2 & 3 at the ranking/dispatch level."""

    def setUp(self) -> None:
        self.store = MuseumLedgerStore(":memory:")
        self.svc = SafetyDispatchService(store=self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_high_risk_formula_never_precedes_safe_formula_for_relic(self) -> None:
        board = self.svc.submit_order(multi_relic_batch(), order_token="t-order-1", expected_version=0).board
        for relic in board.relics:
            tiers = [rec.tier for rec in relic.recommendations]
            self.assertEqual(tiers, sorted(tiers, key=lambda t: {"SAFE": 0, "CAUTION": 1, "HIGH_RISK": 2, "UNVERIFIED": 3}[t]))
            if relic.safe_formula_codes:
                self.assertEqual(relic.primary.tier, "SAFE")
                self.assertTrue(relic.primary_is_safe)
        hz = next(r for r in board.relics if r.relic_query_id == "REL-HZ-1")
        self.assertEqual(hz.primary.formula_code, "SAFE-BTA30")
        self.assertEqual(hz.recommendations[-1].formula_code, "RISKY-HIGHCL")
        self.assertEqual(hz.recommendations[-1].tier, "HIGH_RISK")
        self.assertTrue(all(board.invariants.values()))

    def test_explicit_safety_annotation_is_respected_but_never_overrides_quarantine(self) -> None:
        cands = [
            make_candidate("REL-ANN-1", "ANNOTATED-RISKY", 150.0, 44.0, 90.0, safety_verdict="HIGH_RISK"),
            make_candidate("REL-ANN-1", "PLAIN-SAFE", 140.0, 43.0, 70.0),
        ]
        board = self.svc.submit_order(cands, order_token="t-ann", expected_version=0).board
        relic = board.relics[0]
        self.assertEqual(relic.primary.formula_code, "PLAIN-SAFE")
        annotated = next(r for r in relic.recommendations if r.formula_code == "ANNOTATED-RISKY")
        self.assertEqual(annotated.tier, "HIGH_RISK")

        # A quarantine arbitration stays HIGH_RISK even if a payload claims SAFE.
        contradictory = [
            make_candidate("REL-ANN-2", "FAKE-SAFE-CLAIM", 2300.0, 74.0, 99.0, safety_verdict="SAFE"),
            make_candidate("REL-ANN-2", "REAL-SAFE", 150.0, 44.0, 70.0),
        ]
        board2 = self.svc.submit_order(contradictory, order_token="t-ann2", expected_version=1).board
        relic2 = next(r for r in board2.relics if r.relic_query_id == "REL-ANN-2")
        fake = next(r for r in relic2.recommendations if r.formula_code == "FAKE-SAFE-CLAIM")
        self.assertEqual(fake.tier, "HIGH_RISK")
        self.assertEqual(relic2.primary.formula_code, "REAL-SAFE")

    def test_legacy_global_score_candidates_is_safety_first(self) -> None:
        engine = SealantRankerEngine(store=self.store)
        safe = make_candidate("REL-LEG-1", "LEG-SAFE")
        # Hand-build gated rows: caution candidate has a much larger raw adjusted score.
        safe_gated = GatedCandidate(
            scaled=ScaledCandidate(candidate=safe, scaled_features=(0.0,) * 6, is_valid=True),
            gate_status="PASS", gate_factor=1.0, effective_weight=1.0,
            chloride_mad_z=0.0, severity_score=0.1, reason="ok",
        )
        risky_cand = make_candidate("REL-LEG-1", "LEG-CAUTION")
        risky_gated = GatedCandidate(
            scaled=ScaledCandidate(candidate=risky_cand, scaled_features=(100.0,) * 6, is_valid=True),
            gate_status="DOWNWEIGHTED", gate_factor=0.85, effective_weight=1.0,
            chloride_mad_z=1.0, severity_score=1.0, reason="downweight:test",
        )
        ranked = engine.score_candidates([risky_gated, safe_gated], (0.2,) * 6, 70.0, top_k=2)
        self.assertEqual(ranked[0].formula_code, "LEG-SAFE")
        self.assertEqual(ranked[0].gate_status, "PASS")
        self.assertEqual(ranked[1].formula_code, "LEG-CAUTION")


class TestPerRelicCoverage(unittest.TestCase):
    """Requirement 1: no relic with a safe formula is squeezed out of the board."""

    def setUp(self) -> None:
        self.store = MuseumLedgerStore(":memory:")
        self.svc = SafetyDispatchService(store=self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_every_relic_gets_its_own_slot_under_small_global_topk(self) -> None:
        # Two relics, one formula each; the second has a far stronger raw score so a
        # global Top-1 would only ever surface one relic.
        cands = [
            make_candidate("REL-A", "A-SAFE", 150.0, 44.0, 70.0),
            make_candidate("REL-B", "B-SAFE-STRONG", 150.0, 44.0, 98.0, bta=14.0, resin=34.0, cu=38.0),
        ]
        board = self.svc.submit_order(cands, order_token="t-cover", expected_version=0).board
        self.assertEqual({r.relic_query_id for r in board.relics}, {"REL-A", "REL-B"})
        self.assertTrue(all(r.primary_is_safe for r in board.relics))
        # The legacy global Top-1 on an isolated ledger covers only the stronger relic,
        # which is exactly the squeeze the per-relic dispatch board prevents.
        fresh_store = MuseumLedgerStore(":memory:")
        try:
            fresh_engine = SealantRankerEngine(store=fresh_store)
            fresh_res = fresh_engine.apply_batch_update(
                cands, commit_token="t-cover-global", expected_version=0
            )
            global_top1 = fresh_engine.score_candidates(
                fresh_res.gate_report.gated_candidates,
                fresh_res.new_checkpoint.weights,
                fresh_res.new_checkpoint.bias,
                top_k=1,
            )
            self.assertEqual(len(global_top1), 1)
            self.assertEqual({global_top1[0].relic_query_id}, {"REL-B"})
        finally:
            fresh_store.close()

    def test_blank_slots_never_create_relic_or_alter_board(self) -> None:
        from bronze_sealant_find.relic_batch import RelicBatchPlanner

        cands = multi_relic_batch() + [RelicBatchPlanner.make_blank_slot(slot_idx=i) for i in range(3)]
        board = self.svc.submit_order(cands, order_token="t-blank", expected_version=0).board
        self.assertEqual({r.relic_query_id for r in board.relics}, {"REL-HZ-1", "REL-QING-2", "REL-HAN-3"})
        self.assertTrue(all(not rec.formula_code.startswith("BLANK-PAD") for r in board.relics for rec in r.recommendations))


class TestLateLabSynchronization(unittest.TestCase):
    """Requirement 4: late records rebuild recommendations and audit together."""

    def setUp(self) -> None:
        self.store = MuseumLedgerStore(":memory:")
        self.audit = FormulaAuditService(self.store)
        self.svc = SafetyDispatchService(store=self.store, audit=self.audit)
        self.board1 = self.svc.submit_order(multi_relic_batch(), order_token="t-late", expected_version=0).board

    def tearDown(self) -> None:
        self.store.close()

    def test_late_record_flip_creates_revision_change_and_audit_entry(self) -> None:
        self.assertEqual(self.board1.revision, 1)
        late = make_candidate("REL-HZ-1", "SAFE-BTA30", 2400.0, 76.0, 78.0, ts=BASE_TS + 999_999)
        board2 = self.svc.ingest_late_records("t-late", [late], note="late chloride re-assay")

        self.assertEqual(board2.revision, 2)
        self.assertTrue(board2.change.has_safety_change)
        hz_change = next(c for c in board2.change.relic_changes if c.relic_query_id == "REL-HZ-1")
        self.assertTrue(any(
            f["formula_code"] == "SAFE-BTA30" and f["from_tier"] == "SAFE" and f["to_tier"] == "HIGH_RISK"
            for f in hz_change.safety_tier_flips
        ))
        hz = next(r for r in board2.relics if r.relic_query_id == "REL-HZ-1")
        self.assertEqual(hz.release_state, "BLOCKED_HIGH_RISK")
        self.assertFalse(hz.deliverable)

        verdicts = [s.verdict for s in self.audit.recent_summaries(50)]
        self.assertIn("DISPATCH_SAFETY_UPDATED", verdicts)
        events = self.store.list_dispatch_audit_events("t-late")
        self.assertTrue(any(e.event_type == "SAFETY_CONCLUSION_CHANGED" and e.revision == 2 for e in events))
        # The persisted latest board is the same revision the caller received.
        persisted = self.svc.get_latest_board("t-late")
        self.assertEqual(persisted.revision, 2)
        self.assertEqual(persisted.fingerprint, board2.fingerprint)
        # Publication history retains both revisions.
        revisions = [p.revision for p in self.store.list_publications("t-late")]
        self.assertEqual(sorted(revisions), [1, 2])

    def test_late_record_for_unknown_order_is_not_found(self) -> None:
        from bronze_sealant_find.safe_dispatch import DispatchNotFoundError

        with self.assertRaises(DispatchNotFoundError):
            self.svc.ingest_late_records("ghost-order", [make_candidate("R", "F")])


class TestRollbackSameTokenRetry(unittest.TestCase):
    """Requirement 5: rollback + same-order retry must not revive withdrawn boards."""

    def test_service_level_full_arc(self) -> None:
        store = MuseumLedgerStore(":memory:")
        try:
            audit = FormulaAuditService(store)
            svc = SafetyDispatchService(store=store, audit=audit)
            store.register_policy(
                ConservationPolicy(
                    "pol-v2-bad", chloride_alarm_ppm=9000.0, rh_alarm_pct=99.0, mad_z_limit=99.0,
                    max_grad_norm=3.0, base_lr=0.2, lr_decay=0.01,
                ),
                activate=True,
            )
            first = svc.submit_order(
                bad_strategy_batch(), order_token="same-order", expected_version=0,
                policy_revision="pol-v2-bad",
            ).board
            first_primary = next(r for r in first.relics if r.relic_query_id == "REL-RB-1").primary
            self.assertEqual((first_primary.formula_code, first_primary.tier), ("BAD-RISKY", "SAFE"))

            restored = svc.engine.rollback_policy("pol-v1", 0)
            withdrawn = svc.withdraw_for_rollback("pol-v1", 0, "test-rollback")
            self.assertTrue(withdrawn)
            withdrawn_pub = store.get_latest_publication("same-order", status="WITHDRAWN")
            self.assertIsNotNone(withdrawn_pub)
            self.assertEqual(withdrawn_pub.status, "WITHDRAWN")

            retry = svc.submit_order(
                bad_strategy_batch(), order_token="same-order", expected_version=restored.checkpoint_version
            )
            self.assertTrue(retry.board.retry_after_withdrawal)
            self.assertTrue(retry.result.replay_after_withdrawal)
            self.assertEqual(retry.result.commit_status, "ROLLED_BACK")
            self.assertEqual(retry.board.revision, 2)
            primary = next(r for r in retry.board.relics if r.relic_query_id == "REL-RB-1").primary
            self.assertEqual((primary.formula_code, primary.tier), ("GOOD-SAFE", "SAFE"))
            risky = next(r for r in retry.board.relics if r.relic_query_id == "REL-RB-1").recommendations[-1]
            self.assertEqual((risky.formula_code, risky.tier), ("BAD-RISKY", "HIGH_RISK"))
            # The retry checkpoint is live and the old withdrawn checkpoint stays retracted.
            self.assertFalse(retry.result.new_checkpoint.is_retracted)
            self.assertGreaterEqual(retry.result.new_checkpoint.checkpoint_version, 2)
        finally:
            store.close()

    def test_http_same_token_retry_after_rollback(self) -> None:
        app = BronzeSealantApiApp(":memory:")
        try:
            app.store.register_policy(
                ConservationPolicy("pol-x", chloride_alarm_ppm=9000.0, rh_alarm_pct=99.0, mad_z_limit=99.0),
                activate=True,
            )
            payload = {"commit_token": "http-rb", "candidates": [c.to_dict() for c in bad_strategy_batch()]}
            code, first = app.dispatch("POST", "/api/bronze/rank", payload)
            self.assertEqual(code, 200, first)
            self.assertEqual(first["safety_dispatch"]["relics"][0]["primary_recommendation"]["formula_code"], "BAD-RISKY")

            code, roll = app.dispatch(
                "POST", "/api/bronze/rollback",
                {"action": "policy", "target_policy_revision": "pol-v1", "target_checkpoint_version": 0},
            )
            self.assertEqual(code, 200, roll)
            self.assertTrue(roll["withdrawn_publications"])

            retry_payload = {"commit_token": "http-rb", "expected_version": 0,
                             "candidates": [c.to_dict() for c in bad_strategy_batch()]}
            code, retry = app.dispatch("POST", "/api/bronze/rank", retry_payload)
            self.assertEqual(code, 200, retry)
            self.assertTrue(retry["replay_after_withdrawal"])
            board = retry["safety_dispatch"]
            self.assertTrue(board["retry_after_withdrawal"])
            primary = board["relics"][0]["primary_recommendation"]
            self.assertEqual(primary["formula_code"], "GOOD-SAFE")
            self.assertEqual(primary["safety_tier"], "SAFE")
        finally:
            app.close()


class TestBatchParityAndResources(unittest.TestCase):
    """Requirement 6: staged batch calculation equals whole-batch board."""

    def setUp(self) -> None:
        self.store = MuseumLedgerStore(":memory:")
        self.svc = SafetyDispatchService(store=self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_five_way_style_split_parity_is_bit_signature_exact(self) -> None:
        candidates = generate_synthetic_assays(item_count=120, seed=2611, blank_slots=6, spike_count=3)
        report = self.svc.run_batch_parity(
            candidates, batch_count=12,
            dispatch_policy=DispatchPolicy(max_parity_peak_kib=131_072.0, max_parity_elapsed_ms=15_000.0),
        )
        self.assertTrue(report.parity_exact)
        self.assertEqual(report.board_signature_whole, report.board_signature_staged)
        self.assertEqual(report.max_quantized_score_diff, 0)
        self.assertTrue(report.memory_bounded)
        self.assertTrue(report.latency_bounded)
        self.assertTrue(report.passed)

    def test_explicit_batch_sizes_and_persisted_ingestion_match_whole(self) -> None:
        batch = generate_synthetic_assays(item_count=60, seed=77, blank_slots=2, spike_count=1)
        report = self.svc.run_batch_parity(batch, batch_sizes=[20, 20, 20])
        self.assertTrue(report.parity_exact)

        for idx, start in enumerate(range(0, len(batch), 20)):
            self.svc.ingest_assay_batch("staged-order", batch[start:start + 20], batch_id=f"B{idx + 1}")
        staged = self.svc.get_latest_board("staged-order")
        ckpt = self.store.get_latest_checkpoint()
        from bronze_sealant_find.safe_dispatch import build_board_from_pipeline

        whole = build_board_from_pipeline(
            batch, order_token="whole", revision=1, policy=self.store.get_active_policy(),
            weights=ckpt.weights, bias=ckpt.bias, dispatch_policy=self.svc.policy,
        )
        self.assertEqual(staged.fingerprint, whole.fingerprint)
        self.assertEqual(
            [(r.relic_query_id, [(x.formula_code, x.tier) for x in r.recommendations]) for r in staged.relics],
            [(r.relic_query_id, [(x.formula_code, x.tier) for x in r.recommendations]) for r in whole.relics],
        )


class TestReleaseDecisions(unittest.TestCase):
    """Requirement 7: the system decides which recommendations can be released early."""

    def test_ready_provisional_pending_and_blocked_are_distinguished(self) -> None:
        store = MuseumLedgerStore(":memory:")
        try:
            svc = SafetyDispatchService(store=store, policy=DispatchPolicy(allow_provisional_release=True))
            batch = [
                make_candidate("REL-READY-A", "A-SAFE", 150.0, 44.0, 80.0),
                make_candidate("REL-PARTIAL-B", "B-SAFE-NOW", 160.0, 45.0, 79.0),
                make_candidate("REL-BLOCK-C", "C-RISKY", 2200.0, 72.0, 82.0),
            ]
            board = svc.submit_order(
                batch, order_token="t-release", expected_version=0,
                pending_assays={"REL-PARTIAL-B": 2},
                expected_relic_ids=["REL-READY-A", "REL-PARTIAL-B", "REL-MISSING-D"],
            ).board
            states = {r.relic_query_id: r for r in board.relics}
            self.assertEqual(states["REL-READY-A"].release_state, "READY")
            self.assertEqual(states["REL-READY-A"].delivery_class, "FINAL")
            self.assertTrue(states["REL-READY-A"].deliverable)
            self.assertEqual(states["REL-PARTIAL-B"].release_state, "PROVISIONAL")
            self.assertEqual(states["REL-PARTIAL-B"].delivery_class, "EARLY_RELEASE")
            self.assertTrue(states["REL-PARTIAL-B"].deliverable)
            self.assertIn(states["REL-BLOCK-C"].release_state, {"BLOCKED_NO_SAFE", "BLOCKED_HIGH_RISK"})
            self.assertFalse(states["REL-BLOCK-C"].deliverable)
            self.assertEqual(states["REL-MISSING-D"].release_state, "PENDING_LAB")
            self.assertFalse(states["REL-MISSING-D"].deliverable)
            self.assertTrue(all(rec.is_safe for rec in board.early_releases))
            self.assertEqual(set(board.withheld_relic_ids), {"REL-BLOCK-C", "REL-MISSING-D"})
        finally:
            store.close()

    def test_disabling_provisional_release_withholds_partial_relic(self) -> None:
        store = MuseumLedgerStore(":memory:")
        try:
            svc = SafetyDispatchService(store=store, policy=DispatchPolicy(allow_provisional_release=False))
            board = svc.submit_order(
                [make_candidate("REL-PARTIAL-B", "B-SAFE-NOW", 160.0, 45.0, 79.0)],
                order_token="t-release-strict", expected_version=0,
                pending_assays={"REL-PARTIAL-B": 1},
            ).board
            relic = board.relics[0]
            self.assertEqual(relic.release_state, "PENDING_LAB")
            self.assertFalse(relic.deliverable)
            self.assertEqual(board.early_releases, ())
        finally:
            store.close()


class TestDispatchHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.app = BronzeSealantApiApp(":memory:")

    def tearDown(self) -> None:
        self.app.close()

    def test_routes_register_dispatch_endpoints(self) -> None:
        code, routes = self.app.dispatch("GET", "/routes")
        self.assertEqual(code, 200)
        paths = {r["path"] for r in routes["routes"]}
        for path in ("/api/bronze/dispatch", "/api/bronze/lab-record",
                     "/api/bronze/assay-batch", "/api/bronze/dispatch-parity"):
            self.assertIn(path, paths)

    def test_dispatch_rank_get_late_batch_parity_audit_flow(self) -> None:
        payload = {"commit_token": "http-dispatch-1", "expected_version": 0, "top_k": 2,
                   "candidates": [c.to_dict() for c in multi_relic_batch()]}
        code, resp = self.app.dispatch("POST", "/api/bronze/dispatch", payload)
        self.assertEqual(code, 200, resp)
        board = resp["safety_dispatch"]
        self.assertTrue(board["invariants"]["all_primary_safe_when_safe_exists"])
        self.assertEqual(board["relic_count"], 3)

        code, got = self.app.dispatch("GET", "/api/bronze/dispatch?order_token=http-dispatch-1")
        self.assertEqual(code, 200)
        self.assertEqual(got["order_token"], "http-dispatch-1")
        self.assertEqual(got["revision"], 1)

        late = make_candidate("REL-HZ-1", "SAFE-BTA30", 2400.0, 76.0, 78.0, ts=BASE_TS + 1)
        code, late_resp = self.app.dispatch(
            "POST", "/api/bronze/lab-record",
            {"order_token": "http-dispatch-1", "record": late.to_dict(), "note": "http late"},
        )
        self.assertEqual(code, 200, late_resp)
        self.assertEqual(late_resp["board"]["revision"], 2)
        self.assertTrue(late_resp["change"]["has_safety_change"])

        batch = generate_synthetic_assays(40, seed=5, blank_slots=1)
        code, batch_resp = self.app.dispatch(
            "POST", "/api/bronze/assay-batch",
            {"order_token": "http-batch-1", "batch_id": "B1",
             "candidates": [c.to_dict() for c in batch[:20]]},
        )
        self.assertEqual(code, 200, batch_resp)
        self.assertEqual(batch_resp["revision"], 1)

        code, parity = self.app.dispatch(
            "POST", "/api/bronze/dispatch-parity",
            {"candidates": [c.to_dict() for c in generate_synthetic_assays(40, seed=6)], "batch_count": 4},
        )
        self.assertEqual(code, 200, parity)
        self.assertTrue(parity["parity_exact"])

        code, audit = self.app.dispatch("GET", "/api/bronze/audit")
        self.assertEqual(code, 200)
        self.assertIn("dispatch", audit)
        self.assertGreaterEqual(audit["dispatch"]["dispatch_revision_count"], 3)

        code, missing = self.app.dispatch("POST", "/api/bronze/lab-record",
                                           {"order_token": "ghost", "record": late.to_dict()})
        self.assertEqual(code, 404)

    def test_dispatch_validation_errors(self) -> None:
        code, err = self.app.dispatch("POST", "/api/bronze/dispatch", {"candidates": []})
        self.assertEqual(code, 400)
        self.assertEqual(err["error"], "invalid_request")
        code, err = self.app.dispatch("POST", "/api/bronze/dispatch-parity", {"candidates": []})
        self.assertEqual(code, 400)
        self.assertEqual(err["error"], "invalid_request")
        code, _ = self.app.dispatch("GET", "/api/bronze/dispatch?order_token=nope")
        self.assertEqual(code, 404)


class TestDispatchCliScenario(unittest.TestCase):
    def test_cli_dispatch_checks_all_pass(self) -> None:
        payload = run_dispatch_command()
        self.assertTrue(payload["all_passed"], json.dumps(payload["checks"], ensure_ascii=False, indent=2))
        self.assertEqual(payload["passed_count"], payload["check_count"])
        self.assertGreaterEqual(payload["check_count"], 10)


if __name__ == "__main__":
    unittest.main()
