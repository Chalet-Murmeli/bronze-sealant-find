"""Command-line entry point for bronze sealant ranking demo, benchmarks, replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .coat_ranker import SealantRankerEngine
from .formula_audit import FormulaAuditService
from .http_api import create_http_server
from .museum_store import MuseumLedgerStore
from .relic_fuzz import RelicParityFuzzer, generate_synthetic_assays
from .safe_dispatch.scenarios import run_requirements_checks
from .safe_dispatch.service import SafetyDispatchService


def run_demo_command() -> dict[str, object]:
    """Run end-to-end bronze desalination formulation ranking demo and return JSON summary."""
    store = MuseumLedgerStore(":memory:")
    try:
        engine = SealantRankerEngine(store=store)
        audit = FormulaAuditService(store=store)
        dispatch = SafetyDispatchService(store=store, engine=engine, audit=audit)
        fuzzer = RelicParityFuzzer()

        assays = generate_synthetic_assays(item_count=28, seed=1114, blank_slots=4, spike_count=2)
        parity = fuzzer.run_five_mode_parity(assays, micro_batch_size=5, top_k=5)
        commit_res = engine.apply_batch_update(
            assays,
            commit_token="demo-vault-batch-001",
            expected_version=0,
            policy_revision="pol-v1",
            batch_size=5,
            top_k=5,
        )
        reconciliation = audit.reconcile_commit(commit_res)
        board = dispatch.publish_from_rank_result(commit_res, assays)
        return {
            "command": "demo",
            "five_mode_parity": {
                "all_bit_exact": parity.all_bit_exact,
                "ranking_exact": parity.ranking_exact,
                "max_weight_diff": parity.max_weight_diff,
            },
            "commit": commit_res.to_api_dict(),
            "audit": reconciliation.to_dict(),
            "safety_dispatch": board.to_dict(),
        }
    finally:
        store.close()


def run_bench_command(items: int, batches: int) -> dict[str, object]:
    """Run 5-mode parity check plus linear bounded-memory tracemalloc benchmark."""
    fuzzer = RelicParityFuzzer()
    sample = generate_synthetic_assays(item_count=min(items, 120), seed=1114, blank_slots=6, spike_count=3)
    parity = fuzzer.run_five_mode_parity(sample, micro_batch_size=7, top_k=6)
    bench = fuzzer.run_linear_memory_bench(total_items=items, batches=batches, seed=1114)
    return {
        "command": "bench",
        "parity_exact": parity.all_bit_exact and parity.ranking_exact,
        "max_weight_diff": parity.max_weight_diff,
        "memory_bench": bench.to_dict(),
    }


def run_fault_replay_command() -> dict[str, object]:
    """Replay concurrent optimistic-lock conflict, policy rollback isolation, and late retraction."""
    fuzzer = RelicParityFuzzer()
    report = fuzzer.run_policy_rollback_replay(seed=2026)
    return {
        "command": "fault-replay",
        "replay": report.to_dict(),
    }


def run_dispatch_command() -> dict[str, object]:
    """Run the seven-requirement safety dispatch acceptance scenario (deterministic)."""
    return run_requirements_checks()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bronze_sealant_find",
        description="Bronze relic desalination sealant formulation ranking CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("demo", help="Run end-to-end bronze sealant formulation ranking demo")
    sub.add_parser("run", help="Alias of demo: run the end-to-end ranking pipeline")

    bench_p = sub.add_parser("bench", help="Run 5-mode parity and linear memory benchmark")
    bench_p.add_argument("--items", type=int, default=600, help="Total candidate items to stream")
    bench_p.add_argument("--batches", type=int, default=30, help="Number of micro-batch commits")

    sub.add_parser("fault-replay", help="Replay lock conflict, rollback isolation, and retraction")
    sub.add_parser("fuzz", help="Alias of fault-replay: concurrency/rollback/retraction replay")
    sub.add_parser(
        "dispatch",
        help="Run seven-requirement safety-first dispatch, late-update, rollback-retry, and parity checks",
    )

    serve_p = sub.add_parser("serve", help="Start pure-stdlib HTTP diagnostic and ranking server")
    serve_p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=18493, help="Bind TCP port")
    serve_p.add_argument(
        "--db",
        type=str,
        default=os.environ.get("BRONZE_DB_PATH", ":memory:"),
        help="SQLite database path (default :memory:)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand in ("demo", "run"):
        payload = run_demo_command()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.subcommand == "bench":
        payload = run_bench_command(items=args.items, batches=args.batches)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["parity_exact"] and payload["memory_bench"]["memory_bounded"] else 1

    if args.subcommand in ("fault-replay", "fuzz"):
        payload = run_fault_replay_command()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["replay"]["passed"] else 1

    if args.subcommand == "dispatch":
        payload = run_dispatch_command()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["all_passed"] else 1

    if args.subcommand == "serve":
        server, app = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            print(
                json.dumps(
                    {
                        "status": "listening",
                        "host": args.host,
                        "port": server.server_address[1],
                        "db_path": args.db,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            app.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
