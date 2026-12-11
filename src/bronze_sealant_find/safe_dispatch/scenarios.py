"""Deterministic seven-requirement acceptance scenario for the CLI ``dispatch`` command.

The runner constructs small hand-designed batches that reproduce the failure modes in
the task brief (safe formulas squeezed out of a global board, high-risk liquid ordered
before safe liquid, late safety flips, rollback same-token retry, staged/whole parity,
and early-release decisions) and returns machine-checkable results. It is fully
deterministic, standard-library only, and runs in well under a second.
"""

from __future__ import annotations

from typing import Any

from bronze_sealant_find.formula_audit.service import FormulaAuditService
from bronze_sealant_find.museum_store.contracts import ConservationPolicy
from bronze_sealant_find.museum_store.service import MuseumLedgerStore
from bronze_sealant_find.relic_batch.contracts import AssayCandidate

from .contracts import DispatchPolicy
from .service import SafetyDispatchService, build_board_from_pipeline


def _cand(
    relic: str,
    formula: str,
    chloride: float,
    rh: float,
    score: float = 80.0,
    *,
    bta: float = 3.0,
    resin: float = 8.0,
    cu: float = 5.0,
    patina: float = 40.0,
    ts: int = 1_735_680_000,
    room: str = "VAULT-A",
    safety_verdict: str = "",
) -> AssayCandidate:
    return AssayCandidate(
        relic, formula, cu, chloride, patina, bta, resin, rh, score, 1.0,
        False, ts, room, safety_verdict, (), "",
    )


def _multi_relic_batch() -> list[AssayCandidate]:
    return [
        _cand("REL-HZ-1", "SAFE-BTA30", 160.0, 44.0, 78.0),
        _cand("REL-HZ-1", "RISKY-HIGHCL", 2300.0, 74.0, 99.0),
        _cand("REL-QING-2", "SAFE-BTA25", 120.0, 42.0, 80.0),
        _cand("REL-QING-2", "LOUD-SCORE", 300.0, 50.0, 95.0),
        _cand("REL-HAN-3", "SAFE-PMTA", 150.0, 45.0, 76.0),
        _cand("REL-HAN-3", "RISKY2", 2100.0, 70.0, 97.0),
    ]


def _bad_strategy_batch() -> list[AssayCandidate]:
    # Feature vectors tuned so that under the loose experimental policy both formulas
    # pass the gate and the hazardous one wins the score tie-break; under pol-v1 the
    # high-chloride/high-RH row is quarantined and the safe formula is primary.
    return [
        _cand("REL-RB-1", "GOOD-SAFE", 160.0, 44.0, 70.0, cu=4.8, patina=42.0, bta=3.0, resin=8.5),
        _cand("REL-RB-1", "BAD-RISKY", 2300.0, 74.0, 99.0, cu=38.0, patina=200.0, bta=14.0, resin=34.0),
    ]


def _synthetic_parity_batch(item_count: int = 120, seed: int = 2611) -> list[AssayCandidate]:
    """Small deterministic generator independent of relic_fuzz for the CLI scenario."""
    import random

    rng = random.Random(seed)
    rooms = ("VAULT-NORTH-A", "VAULT-SOUTH-B", "VAULT-EAST-C", "VAULT-WEST-D")
    bases = ("BTA25-B72", "BTA30-B72", "BTA35-B44", "AMT20-B72", "PMTA15-WAX", "BTA40-SIL")
    items: list[AssayCandidate] = []
    for idx in range(item_count):
        chloride = round(85.0 + rng.uniform(0.0, 320.0), 4)
        rh = round(36.0 + rng.uniform(0.0, 20.0), 4)
        if idx < 3:
            chloride = round(1850.0 + idx * 240.0, 4)
            rh = round(68.0 + idx * 3.0, 4)
        items.append(
            _cand(
                f"REL-PAR-{(idx // 6) + 1:03d}",
                f"{bases[idx % len(bases)]}-{idx:03d}",
                chloride, rh,
                score=round(62.0 + 2.4 * 3.0 + 0.75 * 8.0 + 0.9 * 5.0, 4),
                bta=round(1.5 + rng.uniform(0.0, 3.8), 4),
                resin=round(5.0 + rng.uniform(0.0, 9.0), 4),
                cu=round(3.8 + rng.uniform(0.0, 5.4), 4),
                patina=round(18.0 + rng.uniform(0.0, 95.0), 4),
                ts=1_735_680_000 + idx * 60,
                room=rooms[idx % len(rooms)],
            )
        )
    return items


def run_requirements_checks() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def record(cid: str, name: str, passed: bool, detail: str = "") -> bool:
        checks.append({"id": cid, "name": name, "passed": bool(passed), "detail": detail})
        return bool(passed)

    # ---- Requirements 1-3: multi-relic coverage + safety-first primary ----
    store = MuseumLedgerStore(":memory:")
    try:
        audit = FormulaAuditService(store)
        svc = SafetyDispatchService(store=store, audit=audit)
        board = svc.submit_order(_multi_relic_batch(), order_token="cli-multi", expected_version=0).board
        relic_ids = {r.relic_query_id for r in board.relics}
        record("req1_coverage", "每件器物都有独立榜单席位，安全配方不被全局 Top-K 挤出",
               relic_ids == {"REL-HZ-1", "REL-QING-2", "REL-HAN-3"}, str(sorted(relic_ids)))
        primaries_safe = all(r.primary_is_safe for r in board.relics if r.safe_formula_codes)
        record("req3_safe_primary", "存在安全配方的器物首选必为安全配方",
               primaries_safe,
               ";".join(f"{r.relic_query_id}={r.primary.formula_code}({r.primary.tier})" for r in board.relics))
        hz = next(r for r in board.relics if r.relic_query_id == "REL-HZ-1")
        order_ok = hz.recommendations[0].formula_code == "SAFE-BTA30" and hz.recommendations[-1].tier == "HIGH_RISK"
        record("req2_safety_order", "重锈器高危液排在安全液之后", order_ok,
               str([(x.formula_code, x.tier) for x in hz.recommendations]))
        record("invariants", "榜单安全不变量全部成立", all(board.invariants.values()), json_safe(board.invariants))
        replay = svc.submit_order(_multi_relic_batch(), order_token="cli-multi", expected_version=0).board
        record("idem_replay", "健康同单重试返回同一修订", replay.revision == 1 and replay.idempotent_replay)

        # ---- Requirement 4: late lab flip updates board + audit together ----
        late = _cand("REL-HZ-1", "SAFE-BTA30", 2400.0, 76.0, 78.0, ts=1_735_699_999)
        board2 = svc.ingest_late_records("cli-multi", [late], note="晚到氯峰化验")
        flip = next(c for c in board2.change.relic_changes if c.relic_query_id == "REL-HZ-1")
        flip_ok = any(
            f["formula_code"] == "SAFE-BTA30" and f["from_tier"] == "SAFE" and f["to_tier"] == "HIGH_RISK"
            for f in flip.safety_tier_flips
        )
        hz2 = next(r for r in board2.relics if r.relic_query_id == "REL-HZ-1")
        audit_verdicts = [s.verdict for s in audit.recent_summaries(50)]
        events = store.list_dispatch_audit_events("cli-multi")
        sync_ok = (
            board2.revision == 2
            and flip_ok
            and hz2.release_state == "BLOCKED_HIGH_RISK"
            and "DISPATCH_SAFETY_UPDATED" in audit_verdicts
            and any(e.event_type == "SAFETY_CONCLUSION_CHANGED" and e.revision == 2 for e in events)
            and svc.get_latest_board("cli-multi").fingerprint == board2.fingerprint
        )
        record("req4_late_sync", "晚到化验改变安全结论时推荐与对账同修订同步更新", sync_ok,
               f"rev={board2.revision}, verdicts={audit_verdicts}, events={[e.event_type for e in events]}")
    finally:
        store.close()

    # ---- Requirement 5: rollback + same-token retry ----
    store_rb = MuseumLedgerStore(":memory:")
    try:
        svc_rb = SafetyDispatchService(store=store_rb, audit=FormulaAuditService(store_rb))
        store_rb.register_policy(
            ConservationPolicy("pol-v2-bad", chloride_alarm_ppm=9000.0, rh_alarm_pct=99.0,
                               mad_z_limit=99.0, max_grad_norm=3.0, base_lr=0.2, lr_decay=0.01),
            activate=True,
        )
        first = svc_rb.submit_order(
            _bad_strategy_batch(), order_token="cli-same-order", expected_version=0,
            policy_revision="pol-v2-bad",
        ).board
        rb_first = next(r for r in first.relics if r.relic_query_id == "REL-RB-1")
        bad_won = rb_first.primary.formula_code == "BAD-RISKY" and rb_first.primary.tier == "SAFE"

        restored = svc_rb.engine.rollback_policy("pol-v1", 0)
        withdrawn = svc_rb.withdraw_for_rollback("pol-v1", 0, "cli_rollback")
        retry_sub = svc_rb.submit_order(
            _bad_strategy_batch(), order_token="cli-same-order", expected_version=restored.checkpoint_version
        )
        retry_board = retry_sub.board
        rb_retry = next(r for r in retry_board.relics if r.relic_query_id == "REL-RB-1")
        retry_ok = (
            bad_won
            and len(withdrawn) >= 1
            and retry_board.retry_after_withdrawal
            and retry_board.revision == 2
            and retry_sub.result.replay_after_withdrawal
            and retry_sub.result.commit_status == "ROLLED_BACK"
            and rb_retry.primary.formula_code == "GOOD-SAFE"
            and rb_retry.primary.tier == "SAFE"
            and rb_retry.recommendations[1].tier == "HIGH_RISK"
            and store_rb.get_latest_publication("cli-same-order", status="WITHDRAWN") is not None
        )
        record("req5_rollback_retry", "策略回滚后同单重试不带回撤下推荐", retry_ok,
               f"bad_primary={rb_first.primary.formula_code}/{rb_first.primary.tier}, "
               f"retry_primary={rb_retry.primary.formula_code}/{rb_retry.primary.tier}, "
               f"withdrawn={withdrawn}")
    finally:
        store_rb.close()

    # ---- Requirement 6: staged batches == whole board + resource caps ----
    store_par = MuseumLedgerStore(":memory:")
    try:
        svc_par = SafetyDispatchService(store=store_par)
        parity = svc_par.run_batch_parity(_synthetic_parity_batch(), batch_count=12)
        record("req6_batch_parity", "化验分批归约与整批出榜逐签名一致", parity.parity_exact,
               f"whole={parity.board_signature_whole} staged={parity.board_signature_staged} "
               f"max_q_diff={parity.max_quantized_score_diff}")
        record("req6_resource_caps", "时延与内存守住上限", parity.passed,
               f"elapsed_ms={parity.elapsed_ms:.2f} peak_kib={parity.peak_kib:.1f} caps={parity.resource_caps}")

        staged_order = "cli-staged"
        batch = _synthetic_parity_batch(item_count=60, seed=77)
        for i, start in enumerate(range(0, len(batch), 20)):
            svc_par.ingest_assay_batch(staged_order, batch[start:start + 20], batch_id=f"B{i + 1:04d}")
        staged_board = svc_par.get_latest_board(staged_order)
        ckpt = store_par.get_latest_checkpoint()
        whole_board = build_board_from_pipeline(
            batch, order_token="cli-whole", revision=1, policy=store_par.get_active_policy(),
            weights=ckpt.weights, bias=ckpt.bias, dispatch_policy=svc_par.policy,
        )
        record("req6_persisted_merge", "分批入库合并榜单与同状态整批构建一致",
               staged_board.fingerprint == whole_board.fingerprint,
               f"{staged_board.fingerprint} vs {whole_board.fingerprint}")
    finally:
        store_par.close()

    # ---- Requirement 7: system decides early release ----
    store_rel = MuseumLedgerStore(":memory:")
    try:
        svc_rel = SafetyDispatchService(store=store_rel, policy=DispatchPolicy(allow_provisional_release=True))
        release_batch = [
            _cand("REL-READY-A", "A-SAFE", 150.0, 44.0, 80.0),
            _cand("REL-PARTIAL-B", "B-SAFE-NOW", 160.0, 45.0, 79.0),
            _cand("REL-BLOCK-C", "C-CAUTION", 720.0, 50.0, 82.0),
        ]
        board_rel = svc_rel.submit_order(
            release_batch, order_token="cli-release", expected_version=0,
            pending_assays={"REL-PARTIAL-B": 2},
            expected_relic_ids=["REL-READY-A", "REL-PARTIAL-B", "REL-MISSING-D"],
        ).board
        states = {r.relic_query_id: r for r in board_rel.relics}
        release_ok = (
            states["REL-READY-A"].release_state == "READY" and states["REL-READY-A"].delivery_class == "FINAL"
            and states["REL-PARTIAL-B"].release_state == "PROVISIONAL" and states["REL-PARTIAL-B"].deliverable
            and states["REL-BLOCK-C"].release_state.startswith("BLOCKED") and not states["REL-BLOCK-C"].deliverable
            and states["REL-MISSING-D"].release_state == "PENDING_LAB" and not states["REL-MISSING-D"].deliverable
            and all(rec.is_safe for rec in board_rel.early_releases)
            and set(board_rel.withheld_relic_ids) == {"REL-BLOCK-C", "REL-MISSING-D"}
        )
        record("req7_release_decision", "系统按证据完备度决定哪些推荐可先交", release_ok,
               json_safe({k: (v.release_state, v.deliverable) for k, v in states.items()}))

        svc_strict = SafetyDispatchService(
            store=MuseumLedgerStore(":memory:"), policy=DispatchPolicy(allow_provisional_release=False)
        )
        strict_board = svc_strict.submit_order(
            release_batch[:2], order_token="cli-release-strict", expected_version=0,
            pending_assays={"REL-PARTIAL-B": 1},
        ).board
        strict_b = next(r for r in strict_board.relics if r.relic_query_id == "REL-PARTIAL-B")
        record("req7_policy_gate", "关闭先行放行时部分证据器物挂起",
               strict_b.release_state == "PENDING_LAB" and not strict_b.deliverable, strict_b.release_state)
    finally:
        store_rel.close()

    all_passed = all(item["passed"] for item in checks)
    return {
        "command": "dispatch",
        "all_passed": all_passed,
        "check_count": len(checks),
        "passed_count": sum(1 for item in checks if item["passed"]),
        "checks": checks,
    }


def json_safe(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
