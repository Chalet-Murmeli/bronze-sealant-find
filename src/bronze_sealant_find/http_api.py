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
from .safe_dispatch import DispatchNotFoundError, DispatchPolicy, SafetyDispatchService

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active policy status"},
    {"method": "GET", "path": "/routes", "summary": "List available bronze sealant API endpoints"},
    {"method": "POST", "path": "/api/bronze/rank", "summary": "Run deterministic micro-batch update and top-K ranking"},
    {"method": "POST", "path": "/api/bronze/dispatch", "summary": "Safety-first per-relic board with early-release decisions"},
    {"method": "GET", "path": "/api/bronze/dispatch", "summary": "Fetch latest persisted dispatch board for an order"},
    {"method": "POST", "path": "/api/bronze/lab-record", "summary": "Ingest a late lab record and synchronously rebuild board+audit"},
    {"method": "POST", "path": "/api/bronze/assay-batch", "summary": "Ingest one assay micro-batch into an order accumulator"},
    {"method": "POST", "path": "/api/bronze/dispatch-parity", "summary": "Verify staged-batch vs whole-batch board parity and resource caps"},
    {"method": "GET", "path": "/api/bronze/policies", "summary": "List conservation policies and active revision"},
    {"method": "POST", "path": "/api/bronze/rollback", "summary": "Roll back policy checkpoint or retract late storeroom commit"},
    {"method": "GET", "path": "/api/bronze/audit", "summary": "Fetch reconciliation telemetry, dispatch revisions, and quarantined relic ledger"},
)

# Path aliases accepted for the new dispatch lifecycle (vocabulary robustness).
_DISPATCH_SUBMIT_PATHS = frozenset({"/api/bronze/dispatch", "/api/bronze/recommendations", "/api/bronze/safe-dispatch"})
_DISPATCH_GET_PATHS = frozenset({"/api/bronze/dispatch", "/api/bronze/recommendations"})
_LATE_RECORD_PATHS = frozenset({
    "/api/bronze/lab-record", "/api/bronze/assay-record", "/api/bronze/late-assay",
    "/api/bronze/assay-update", "/api/bronze/late-lab",
})
_ASSAY_BATCH_PATHS = frozenset({"/api/bronze/assay-batch", "/api/bronze/lab-batch", "/api/bronze/assay-batches"})
_PARITY_PATHS = frozenset({"/api/bronze/dispatch-parity", "/api/bronze/dispatch/parity"})
_DISPATCH_EVENTS_PATHS = frozenset({"/api/bronze/dispatch/events", "/api/bronze/dispatch/audit"})


class BronzeSealantApiApp:
    """In-process HTTP request dispatcher decoupled from socket transport for fast testing."""

    def __init__(self, db_path: str = ":memory:", dispatch_policy: DispatchPolicy | None = None) -> None:
        self.store = MuseumLedgerStore(db_path=db_path)
        self.engine = SealantRankerEngine(store=self.store)
        self.audit = FormulaAuditService(store=self.store)
        self.safety_dispatch = SafetyDispatchService(
            store=self.store, engine=self.engine, audit=self.audit, policy=dispatch_policy
        )

    def close(self) -> None:
        self.store.close()

    def dispatch(
        self, method: str, raw_path: str, payload: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        verb = method.upper()
        path = urlparse(raw_path).path
        query = urlparse(raw_path).query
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
            body["dispatch"] = self.safety_dispatch.audit_snapshot_dict()
            return (200, body)
        if verb == "GET" and path in _DISPATCH_GET_PATHS:
            return self._handle_dispatch_get(query)
        if verb == "GET" and path in _DISPATCH_EVENTS_PATHS:
            return (200, {"events": [
                {
                    "event_id": e.event_id, "order_token": e.order_token, "revision": e.revision,
                    "event_type": e.event_type, "policy_revision": e.policy_revision,
                    "detail": json.loads(e.detail_json), "created_ts": e.created_ts,
                }
                for e in self.store.list_dispatch_audit_events(limit=100)
            ]})
        if verb == "POST" and path == "/api/bronze/rank":
            return self._handle_rank(payload or {})
        if verb == "POST" and path in _DISPATCH_SUBMIT_PATHS:
            return self._handle_dispatch_submit(payload or {})
        if verb == "POST" and path in _LATE_RECORD_PATHS:
            return self._handle_late_record(payload or {})
        if verb == "POST" and path in _ASSAY_BATCH_PATHS:
            return self._handle_assay_batch(payload or {})
        if verb == "POST" and path in _PARITY_PATHS:
            return self._handle_parity(payload or {})
        if verb == "POST" and path == "/api/bronze/rollback":
            return self._handle_rollback(payload or {})
        return (404, {"error": "not_found", "message": f"No route for {verb} {path}"})

    def _handle_dispatch_submit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Dispatch-route wrapper: rank response plus the board fields at top level."""
        code, resp = self._handle_rank(payload)
        if code == 200 and isinstance(resp.get("safety_dispatch"), dict):
            board = resp["safety_dispatch"]
            enriched = dict(resp)
            enriched["board"] = board
            for key, value in board.items():
                # Board fields (relics/revision/release lists/invariants/...) are promoted
                # to the top level; rank-specific keys win on any theoretical collision.
                enriched.setdefault(key, value)
            return (code, enriched)
        return (code, resp)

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
            pending_assays = self._parse_pending_assays(payload.get("pending_assays"))
            expected_relic_ids = self._parse_string_list(payload.get("expected_relic_query_ids"))
            per_relic_top_k = int(payload.get("per_relic_top_k", 0))
            if per_relic_top_k < 0:
                raise ValueError("per_relic_top_k must be >= 0")
        except (TypeError, ValueError) as exc:
            return (400, {"error": "invalid_request", "message": str(exc)})
        try:
            result = self.engine.apply_batch_update(
                cands, commit_token=token, expected_version=expected_ver, policy_revision=pol_rev,
                batch_size=batch_size, shard_by_storeroom=sharded, window_cutoff=cutoff, top_k=top_k,
            )
            reconcile = self.audit.reconcile_commit(result)
            board = self.safety_dispatch.publish_from_rank_result(
                result, cands,
                pending_assays=pending_assays, expected_relic_ids=expected_relic_ids,
            )
            if per_relic_top_k > 0:
                # The persisted board keeps every formula; the caller may request a
                # per-relic truncated view without changing the publication revision.
                board = self._truncate_board(board, per_relic_top_k)
        except StoreConflictError as exc:
            return (409, {"error": "version_conflict", "message": str(exc)})
        except (PolicyMismatchError, ValueError) as exc:
            return (400, {"error": "policy_or_input_error", "message": str(exc)})
        resp = result.to_api_dict()
        resp["audit"] = reconcile.to_dict()
        resp["safety_dispatch"] = board.to_dict()
        return (200, resp)

    @staticmethod
    def _parse_pending_assays(raw: Any) -> dict[str, int] | None:
        if not isinstance(raw, dict):
            return None
        return {str(k): int(v) for k, v in raw.items() if int(v) > 0}

    @staticmethod
    def _parse_string_list(raw: Any) -> list[str] | None:
        if isinstance(raw, list):
            return [str(item) for item in raw if str(item).strip()]
        if isinstance(raw, str) and raw.strip():
            return [part.strip() for part in raw.split(",") if part.strip()]
        return None

    @staticmethod
    def _truncate_board(board: Any, per_relic_top_k: int) -> Any:
        from bronze_sealant_find.safe_dispatch import DispatchBoard, RelicDispatch

        relics = []
        for relic in board.relics:
            kept = relic.recommendations[:per_relic_top_k]
            relics.append(
                RelicDispatch(
                    relic_query_id=relic.relic_query_id,
                    release_state=relic.release_state,
                    delivery_class=relic.delivery_class,
                    deliverable=relic.deliverable,
                    primary=kept[0] if kept else None,
                    recommendations=kept,
                    safe_formula_codes=tuple(r.formula_code for r in kept if r.is_safe),
                    pending_assay_count=relic.pending_assay_count,
                    reasons=relic.reasons,
                    fingerprint=relic.fingerprint,
                )
            )
        return DispatchBoard(
            order_token=board.order_token,
            revision=board.revision,
            policy_revision=board.policy_revision,
            checkpoint_version=board.checkpoint_version,
            created_ts=board.created_ts,
            relics=tuple(relics),
            early_releases=board.early_releases,
            final_releases=board.final_releases,
            withheld_relic_ids=board.withheld_relic_ids,
            change=board.change,
            fingerprint=board.fingerprint,
            request_fingerprint=board.request_fingerprint,
            idempotent_replay=board.idempotent_replay,
            retry_after_withdrawal=board.retry_after_withdrawal,
            invariants=board.invariants,
        )

    def _handle_dispatch_get(self, query: str) -> tuple[int, dict[str, Any]]:
        from urllib.parse import parse_qs

        params = parse_qs(query)
        token = str(params.get("order_token", [""])[0]).strip()
        if token:
            board = self.safety_dispatch.get_latest_board(token)
            if board is None:
                return (404, {"error": "not_found", "message": f"No dispatch board for order {token}"})
            return (200, board.to_dict())
        boards = self.safety_dispatch.list_boards(limit=int(params.get("limit", ["20"])[0]))
        return (200, {"boards": [board.to_dict() for board in boards]})

    def _handle_late_record(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        token = str(payload.get("order_token", payload.get("commit_token", ""))).strip()
        if not token:
            return (400, {"error": "invalid_request", "message": "order_token is required"})
        raw_records = payload.get("records")
        raw_single = payload.get("record", payload.get("assay", payload.get("candidate")))
        raw_list: list[dict[str, Any]] = []
        if isinstance(raw_records, list):
            raw_list = [item for item in raw_records if isinstance(item, dict)]
        elif isinstance(raw_single, dict):
            raw_list = [raw_single]
        elif all(key in payload for key in ("relic_query_id", "formula_code")):
            raw_list = [payload]
        if not raw_list:
            return (400, {"error": "invalid_request", "message": "record/records candidate payload required"})
        try:
            records = [AssayCandidate.from_dict(item) for item in raw_list]
            pending = self._parse_pending_assays(payload.get("pending_assays"))
            expected = self._parse_string_list(payload.get("expected_relic_query_ids"))
            board = self.safety_dispatch.ingest_late_records(
                token, records, note=str(payload.get("note", "")),
                pending_assays=pending, expected_relic_ids=expected,
            )
        except DispatchNotFoundError as exc:
            return (404, {"error": "not_found", "message": str(exc)})
        except (TypeError, ValueError) as exc:
            return (400, {"error": "invalid_request", "message": str(exc)})
        return (200, {
            "order_token": token,
            "revision": board.revision,
            "board": board.to_dict(),
            "change": board.change.to_dict() if board.change is not None else None,
            "audit": self.safety_dispatch.audit_snapshot_dict(event_limit=5),
        })

    def _handle_assay_batch(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        token = str(payload.get("order_token", payload.get("commit_token", ""))).strip()
        raw_cands = payload.get("candidates")
        if not token:
            return (400, {"error": "invalid_request", "message": "order_token is required"})
        if not isinstance(raw_cands, list) or not raw_cands:
            return (400, {"error": "invalid_request", "message": "candidates must be a non-empty list"})
        try:
            cands = [AssayCandidate.from_dict(item) for item in raw_cands]
            pending = self._parse_pending_assays(payload.get("pending_assays"))
            expected = self._parse_string_list(payload.get("expected_relic_query_ids"))
            result = self.safety_dispatch.ingest_assay_batch(
                token, cands,
                batch_id=str(payload.get("batch_id", "")) or None,
                rebuild=bool(payload.get("rebuild", True)),
                note=str(payload.get("note", "")),
                pending_assays=pending, expected_relic_ids=expected,
            )
        except (TypeError, ValueError) as exc:
            return (400, {"error": "invalid_request", "message": str(exc)})
        if isinstance(result, dict):
            return (200, result)
        return (200, {"order_token": token, "revision": result.revision, "board": result.to_dict()})

    def _handle_parity(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_cands = payload.get("candidates")
        if not isinstance(raw_cands, list) or not raw_cands:
            return (400, {"error": "invalid_request", "message": "candidates must be a non-empty list"})
        try:
            cands = [AssayCandidate.from_dict(item) for item in raw_cands]
            batch_count = payload.get("batch_count")
            batch_sizes = payload.get("batch_sizes")
            policy_kwargs: dict[str, Any] = {}
            for key in ("max_parity_elapsed_ms", "max_parity_peak_kib", "per_relic_top_k"):
                if key in payload:
                    policy_kwargs[key] = float(payload[key]) if key != "per_relic_top_k" else int(payload[key])
            dp = DispatchPolicy(**policy_kwargs) if policy_kwargs else None
            report = self.safety_dispatch.run_batch_parity(
                cands,
                batch_count=int(batch_count) if batch_count is not None else None,
                batch_sizes=[int(x) for x in batch_sizes] if isinstance(batch_sizes, list) else None,
                dispatch_policy=dp,
            )
        except (TypeError, ValueError) as exc:
            return (400, {"error": "invalid_request", "message": str(exc)})
        return (200, report.to_dict())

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
                withdrawn = self.safety_dispatch.withdraw_order(token, reason="late_storeroom_retraction")
                return (200, {"action": "retract", "retracted_commit_token": token,
                              "checkpoint": ckpt.to_dict(), "withdrawn_publications": withdrawn})
            target_rev = str(payload.get("target_policy_revision", "pol-v1")).strip()
            target_ver = int(payload.get("target_checkpoint_version", 0))
            ckpt = self.engine.rollback_policy(target_rev, target_ver)
            withdrawn = self.safety_dispatch.withdraw_for_rollback(
                target_rev, target_ver, reason="policy_checkpoint_rollback"
            )
            return (200, {"action": "policy", "active_policy_revision": target_rev,
                          "checkpoint": ckpt.to_dict(), "withdrawn_publications": withdrawn})
        except DispatchNotFoundError as exc:
            return (404, {"error": "not_found", "message": str(exc)})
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
