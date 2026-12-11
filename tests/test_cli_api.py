"""Unit tests for CLI subcommands and pure-stdlib ThreadingHTTPServer API endpoints."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from bronze_sealant_find.cli import (
    run_bench_command,
    run_demo_command,
    run_fault_replay_command,
)
from bronze_sealant_find.http_api import BronzeSealantApiApp, create_http_server
from bronze_sealant_find.relic_fuzz import generate_synthetic_assays


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_bench_and_fault_replay_commands_succeed(self) -> None:
        demo = run_demo_command()
        self.assertTrue(demo["five_mode_parity"]["all_bit_exact"])
        self.assertEqual(demo["commit"]["checkpoint_version"], 1)

        bench = run_bench_command(items=60, batches=4)
        self.assertTrue(bench["parity_exact"])
        self.assertTrue(bench["memory_bench"]["memory_bounded"])

        replay = run_fault_replay_command()
        self.assertTrue(replay["replay"]["passed"])

    def test_api_healthz_routes_and_policies_dispatch(self) -> None:
        app = BronzeSealantApiApp(":memory:")
        try:
            code, health = app.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["active_policy_revision"], "pol-v1")

            code, routes = app.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/bronze/rank", paths)
            self.assertIn("/api/bronze/rollback", paths)

            code, policies = app.dispatch("GET", "/api/bronze/policies")
            self.assertEqual(code, 200)
            self.assertEqual(policies["active_policy_revision"], "pol-v1")
            self.assertEqual(len(policies["policies"]), 1)
        finally:
            app.close()

    def test_api_rank_idempotency_conflict_and_audit_flow(self) -> None:
        app = BronzeSealantApiApp(":memory:")
        try:
            assays = [c.to_dict() for c in generate_synthetic_assays(16, seed=900, blank_slots=2, spike_count=1)]
            code, first = app.dispatch(
                "POST",
                "/api/bronze/rank",
                {
                    "commit_token": "api-tok-1",
                    "expected_version": 0,
                    "policy_revision": "pol-v1",
                    "batch_size": 4,
                    "top_k": 4,
                    "candidates": assays,
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(first["checkpoint_version"], 1)
            self.assertEqual(len(first["ranked_formulas"]), 4)
            self.assertFalse(first["idempotent_replay"])

            code, replay = app.dispatch(
                "POST",
                "/api/bronze/rank",
                {
                    "commit_token": "api-tok-1",
                    "expected_version": 0,
                    "policy_revision": "pol-v1",
                    "candidates": assays,
                },
            )
            self.assertEqual(code, 200)
            self.assertTrue(replay["idempotent_replay"])

            code, conflict = app.dispatch(
                "POST",
                "/api/bronze/rank",
                {
                    "commit_token": "api-tok-conflict",
                    "expected_version": 0,
                    "policy_revision": "pol-v1",
                    "candidates": assays,
                },
            )
            self.assertEqual(code, 409)
            self.assertEqual(conflict["error"], "version_conflict")

            code, audit_data = app.dispatch("GET", "/api/bronze/audit")
            self.assertEqual(code, 200)
            self.assertEqual(audit_data["active_commits"], 1)
            self.assertEqual(audit_data["quarantined_total"], 1)
        finally:
            app.close()

    def test_api_rollback_and_retract_endpoints(self) -> None:
        app = BronzeSealantApiApp(":memory:")
        try:
            b1 = [c.to_dict() for c in generate_synthetic_assays(12, seed=910, blank_slots=1, spike_count=0)]
            b2 = [c.to_dict() for c in generate_synthetic_assays(12, seed=911, blank_slots=1, spike_count=0)]
            code, _ = app.dispatch(
                "POST",
                "/api/bronze/rank",
                {"commit_token": "rb-1", "expected_version": 0, "candidates": b1},
            )
            self.assertEqual(code, 200)
            code, _ = app.dispatch(
                "POST",
                "/api/bronze/rank",
                {"commit_token": "rb-2", "expected_version": 1, "candidates": b2},
            )
            self.assertEqual(code, 200)

            code, ret_resp = app.dispatch(
                "POST",
                "/api/bronze/rollback",
                {"action": "retract", "commit_token": "rb-2"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(ret_resp["action"], "retract")

            code, rb_resp = app.dispatch(
                "POST",
                "/api/bronze/rollback",
                {"action": "policy", "target_policy_revision": "pol-v1", "target_checkpoint_version": 0},
            )
            self.assertEqual(code, 200)
            self.assertEqual(rb_resp["checkpoint"]["checkpoint_version"], 0)
        finally:
            app.close()

    def test_api_validation_errors_return_400_and_404(self) -> None:
        app = BronzeSealantApiApp(":memory:")
        try:
            code, err = app.dispatch("POST", "/api/bronze/rank", {"candidates": []})
            self.assertEqual(code, 400)
            self.assertEqual(err["error"], "invalid_request")

            code, not_found = app.dispatch("GET", "/api/bronze/unknown")
            self.assertEqual(code, 404)
            self.assertEqual(not_found["error"], "not_found")
        finally:
            app.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
                self.assertEqual(body["service"], "bronze_sealant_find")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            app.close()


if __name__ == "__main__":
    unittest.main()
