"""Pure-stdlib ThreadingHTTPServer API for bronze sealant formulation ranking and audit."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from .coat_ranker import SealantRankerEngine
from .formula_audit import FormulaAuditService
from .museum_store import (
    CommitNotFoundError, ConservationPolicy, MuseumLedgerStore, PolicyMismatchError, StoreConflictError,
)
from .relic_batch import AssayCandidate

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active policy status"},
    {"method": "GET", "path": "/routes", "summary": "List available bronze sealant API endpoints"},
    {"method": "POST", "path": "/api/bronze/rank", "summary": "Run deterministic micro-batch update and top-K ranking"},
    {"method": "GET", "path": "/api/bronze/policies", "summary": "List conservation policies and active revision"},
    {"method": "POST", "path": "/api/bronze/rollback", "summary": "Roll back policy checkpoint or retract late storeroom commit"},
    {"method": "GET", "path": "/api/bronze/audit", "summary": "Fetch reconciliation telemetry and quarantined relic ledger"},
)


class BronzeSealantApiApp:
    """In-process HTTP request dispatcher decoupled from socket transport for fast testing."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.store = MuseumLedgerStore(db_path=db_path)
        self.engine = SealantRankerEngine(store=self.store)
        self.audit = FormulaAuditService(store=self.store)

    def close(self) -> None:
        self.store.close()

    def dispatch(
        self, method: str, raw_path: str, payload: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        verb = method.upper()
        path = urlparse(raw_path).path
        if verb == "GET" and path == "/healthz":
            pol, ckpt = self.store.get_active_policy(), self.store.get_latest_checkpoint()
            return (200, {
                "status": "ok", "service": "bronze_sealant_find",
                "active_policy_revision": pol.policy_revision, "checkpoint_version": ckpt.checkpoint_version,
            })
        if verb == "GET" and path == "/routes":
            return (200, {"routes": list(REGISTERED_ROUTES)})
        if verb == "GET" and path == "/api/bronze/policies":
            active = self.store.get_active_policy()
            return (200, {
                "active_policy_revision": active.policy_revision,
                "policies": [p.to_dict() for p in self.store.list_policies()],
            })
        if verb == "GET" and path == "/api/bronze/audit":
            body = self.audit.build_ledger_snapshot(recent_limit=15).to_dict()
            body["quarantined_relics"] = [q.to_dict() for q in self.store.list_quarantined_relics(limit=50)]
            return (200, body)
        if verb == "POST" and path == "/api/bronze/rank":
            return self._handle_rank(payload or {})
        if verb == "POST" and path == "/api/bronze/rollback":
            return self._handle_rollback(payload or {})
        return (404, {"error": "not_found", "message": f"No route for {verb} {path}"})

    def _handle_rank(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        token = str(payload.get("commit_token", "")).strip()
        raw_cands = payload.get("candidates")
        if not token:
            return (400, {"error": "invalid_request", "message": "commit_token is required"})
        if not isinstance(raw_cands, list) or not raw_cands:
            return (400, {"error": "invalid_request", "message": "candidates must be a non-empty list"})
        try:
            cands = [AssayCandidate.from_dict(item) for item in raw_cands]
            expected_ver = int(payload.get("expected_version", self.store.get_latest_checkpoint().checkpoint_version))
            batch_size = int(payload.get("batch_size", 4))
            top_k = int(payload.get("top_k", 5))
            sharded = bool(payload.get("shard_by_storeroom", False))
            raw_cutoff = payload.get("window_cutoff")
            cutoff = None if raw_cutoff is None else int(raw_cutoff)
            pol_rev = None if payload.get("policy_revision") is None else str(payload.get("policy_revision"))
        except (TypeError, ValueError) as exc:
            return (400, {"error": "invalid_request", "message": str(exc)})
        try:
            result = self.engine.apply_batch_update(
                cands, commit_token=token, expected_version=expected_ver, policy_revision=pol_rev,
                batch_size=batch_size, shard_by_storeroom=sharded, window_cutoff=cutoff, top_k=top_k,
            )
            reconcile = self.audit.reconcile_commit(result)
        except StoreConflictError as exc:
            return (409, {"error": "version_conflict", "message": str(exc)})
        except (PolicyMismatchError, ValueError) as exc:
            return (400, {"error": "policy_or_input_error", "message": str(exc)})
        resp = result.to_api_dict()
        resp["audit"] = reconcile.to_dict()
        return (200, resp)

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action", "policy")).strip().lower()
        try:
            if action == "register_policy":
                rev = str(payload.get("policy_revision", "")).strip()
                if not rev:
                    return (400, {"error": "invalid_request", "message": "policy_revision is required"})
                pol = ConservationPolicy(
                    rev, float(payload.get("chloride_alarm_ppm", 650.0)), float(payload.get("rh_alarm_pct", 62.0)),
                    float(payload.get("mad_z_limit", 3.5)), float(payload.get("max_grad_norm", 1.5)),
                    float(payload.get("base_lr", 0.08)), float(payload.get("lr_decay", 0.04)),
                    float(payload.get("drift_hold_threshold", 6.5)),
                )
                saved = self.store.register_policy(pol, activate=bool(payload.get("activate", True)))
                self.engine.scaler.invalidate_cache()
                return (200, {"action": "register_policy", "policy": saved.to_dict()})
            if action == "retract":
                token = str(payload.get("commit_token", "")).strip()
                if not token:
                    return (400, {"error": "invalid_request", "message": "commit_token is required"})
                ckpt = self.engine.retract_storeroom_commit(token)
                return (200, {"action": "retract", "retracted_commit_token": token, "checkpoint": ckpt.to_dict()})
            target_rev = str(payload.get("target_policy_revision", "pol-v1")).strip()
            target_ver = int(payload.get("target_checkpoint_version", 0))
            ckpt = self.engine.rollback_policy(target_rev, target_ver)
            return (200, {"action": "policy", "active_policy_revision": target_rev, "checkpoint": ckpt.to_dict()})
        except CommitNotFoundError as exc:
            return (404, {"error": "not_found", "message": str(exc)})
        except (PolicyMismatchError, ValueError, TypeError) as exc:
            return (400, {"error": "rollback_error", "message": str(exc)})


def create_http_server(
    host: str = "127.0.0.1", port: int = 18493, db_path: str = ":memory:"
) -> tuple[ThreadingHTTPServer, BronzeSealantApiApp]:
    """Create a ThreadingHTTPServer bound to host:port backed by BronzeSealantApiApp."""
    app = BronzeSealantApiApp(db_path=db_path)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            code, body = app.dispatch("GET", self.path, None)
            self._send_json(code, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                if not isinstance(parsed, dict):
                    self._send_json(400, {"error": "invalid_json", "message": "JSON object expected"})
                    return
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": "invalid_json", "message": str(exc)})
                return
            code, body = app.dispatch("POST", self.path, parsed)
            self._send_json(code, body)

    return ThreadingHTTPServer((host, port), _Handler), app
