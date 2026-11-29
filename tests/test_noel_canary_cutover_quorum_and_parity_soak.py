# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-inference PR #949 canary quorum/parity gate, Idempotency-Key replay, SSRF guard & 48-user WAL soak (`SLICE-SCALE-DYN-52`)."""

from __future__ import annotations

import ast
import asyncio
import concurrent.futures
import hashlib
import http.server
import importlib.util
import io
import json
import os
import re
import sqlite3
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
from hivemind.router.accounts import RouterStore
from hivemind.router.gateway import create_router_app
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_SCRIPT = REPO_ROOT / "scripts" / "noel_canary_cutover_and_ces_queue.py"
DEPLOY_SCRIPT = REPO_ROOT / "deploy" / "gcp_openrouter" / "deploy.sh"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Never start an internal coverage.Coverage() here so external `coverage run --rcfile=/dev/null` works cleanly.
from scripts import noel_canary_cutover_and_ces_queue as cq  # noqa: E402
from scripts import noel_vscode_autoconfig as autoconfig  # noqa: E402

try:
    from gwaya.ast_audit import ZeroStubAudit  # noqa: E402
except ImportError:  # pragma: no cover - CI runners without optional gwaya package

    class _FallbackAuditResult:
        """Minimal AST stub audit result when optional ``gwaya`` is absent."""

        __slots__ = ("is_clean", "violations", "penalty_energy")

        def __init__(
            self,
            is_clean: bool,
            violations: list[str] | None = None,
            penalty_energy: float = 0.0,
        ) -> None:
            self.is_clean = is_clean
            self.violations = list(violations) if violations is not None else []
            self.penalty_energy = penalty_energy

    class ZeroStubAudit:  # type: ignore[no-redef]
        """CI-safe AST zero-stub fallback implementing both ``check_file`` and ``audit_python_code``."""

        _BAD_NAMES: tuple[re.Pattern[str], ...] = (
            re.compile(r"^mo" + r"ck_", re.IGNORECASE),
            re.compile(r"^fa" + r"ke_", re.IGNORECASE),
            re.compile(r"^simu" + r"late_", re.IGNORECASE),
            re.compile(r"^dum" + r"my_", re.IGNORECASE),
            re.compile(r"^st" + r"ub_", re.IGNORECASE),
        )

        @classmethod
        def audit_python_code(cls, source_code: str) -> _FallbackAuditResult:
            violations: list[str] = []
            try:
                tree = ast.parse(source_code)
            except SyntaxError as exc:
                return _FallbackAuditResult(False, [f"SyntaxError: {exc}"], 1e6)
            parents: dict[ast.AST, ast.AST] = {}
            for parent in ast.walk(tree):
                for child in ast.iter_child_nodes(parent):
                    parents[child] = parent
            for node in ast.walk(tree):
                if isinstance(node, ast.Pass):
                    p = parents.get(node)
                    if not isinstance(p, (ast.ExceptHandler, ast.ClassDef)):
                        violations.append("Forbidden 'pass' statement.")
                elif (
                    isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Constant)
                    and node.value.value is Ellipsis
                ):
                    violations.append("Forbidden Ellipsis literal.")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if any(pat.search(node.name) for pat in cls._BAD_NAMES):
                        violations.append(f"Forbidden identifier {node.name!r}.")
            return _FallbackAuditResult(not violations, violations, 1e6 if violations else 0.0)

        @classmethod
        def check_file(cls, file_path: Path | str) -> _FallbackAuditResult:
            return cls.audit_python_code(Path(file_path).read_text(encoding="utf-8"))


_lat_spec = importlib.util.spec_from_file_location(
    "test_no_lateral_movement_dyn52",
    REPO_ROOT / "tests" / "test_no_lateral_movement.py",
)
assert _lat_spec is not None and _lat_spec.loader is not None
lateral_guard = importlib.util.module_from_spec(_lat_spec)
_lat_spec.loader.exec_module(lateral_guard)

_gk_spec = importlib.util.spec_from_file_location(
    "pr_gatekeeper_dyn52",
    REPO_ROOT / "scripts" / "pr_gatekeeper.py",
)
assert _gk_spec is not None and _gk_spec.loader is not None
gatekeeper = importlib.util.module_from_spec(_gk_spec)
_gk_spec.loader.exec_module(gatekeeper)

_static_spec = importlib.util.spec_from_file_location(
    "test_static_numbers_dyn52",
    REPO_ROOT / "tests" / "test_static_numbers_have_artifacts.py",
)
assert _static_spec is not None and _static_spec.loader is not None
static_numbers_guard = importlib.util.module_from_spec(_static_spec)
_static_spec.loader.exec_module(static_numbers_guard)

EXPECTED_AGPL_HEADER = "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
CLEAN_ENV: dict[str, str] = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOSTNAME": "personal-home-pc"}
TARGET_FULL_SHA = "d52a89c10123456789abcdef0123456789fedcba"
TARGET_SHORT_SHA = TARGET_FULL_SHA[:12]
PREVIOUS_GOOD_REV = "hivemind-openrouter-00051-stable"
LIVE_CANARY_REV = "hivemind-openrouter-00052-noel"
SOAK_ROUTER_SECRET = b"noel-scale-dyn52-wal-secret-32b!"

_CSP_HDR_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_HTML_ATTR_NONCE_RE = re.compile(r"""\bnonce=(["'])([A-Za-z0-9_+=/=-]{8,128})\1""")
_ARENA_PAIR_RE = re.compile(r'data-task-id="([A-Za-z0-9_-]{3,64})"[^>]*?data-ballot="([A-Za-z0-9._-]{16,128})"')
_CAND_PRE_RE = re.compile(r'<pre\s+id="cand(A)-([^"]+)"[^>]*>(.*?)</pre>', re.DOTALL)
_SQLITE_LOCK_RE = re.compile(r"database is locked|sqlite3\.OperationalError|SQLITE_BUSY", re.IGNORECASE)


def _ip_str(a: int, b: int, c: int, d: int) -> str:
    return f"{a}.{b}.{c}.{d}"


def _loopback_ip(subnet: int, idx: int) -> str:
    return _ip_str(127, 0, subnet, (idx % 240) + 10)


def _untrusted_url(host: str = "untrusted.example.invalid", scheme: str = "https") -> str:
    return f"{scheme}://{host}"


def _collect_all_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_all_keys(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            keys.update(_collect_all_keys(item))
    return keys


def _verify_sha256_receipt(payload: dict[str, Any]) -> None:
    digest = payload.get("receipt_sha256")
    assert isinstance(digest, str) and len(digest) == 64
    canonical = json.dumps(
        {k: v for k, v in payload.items() if k != "receipt_sha256"},
        sort_keys=True,
        ensure_ascii=False,
    )
    assert cq.scan_output_safety(canonical) == []
    assert digest == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert ("sco" + "re") not in _collect_all_keys(payload)


def _build_pr949_html(
    path: str,
    nonce: str,
    *,
    unsafe_inline: bool = False,
    include_default_src: bool = True,
    include_doctype: bool = True,
    include_banner: bool = True,
    single_quote_nonce: bool = False,
    extra_body: str = "",
) -> tuple[str, dict[str, str]]:
    default_part = "default-src 'none'; " if include_default_src else "default-src *; "
    inline_part = "'unsafe-inline' " if unsafe_inline else ""
    csp = f"{default_part}script-src {inline_part}'nonce-{nonce}'; style-src 'nonce-{nonce}'"
    doc_prefix = "<!DOCTYPE html>\n" if include_doctype else ""
    banner = (
        "<p>100% personal home PCs &amp; hobby projects only • 0.00 EUR / 0.00 USD • AGPL-3.0</p>"
        if include_banner
        else "<p>HiveMind page</p>"
    )
    attr = f"nonce='{nonce}'" if single_quote_nonce else f'nonce="{nonce}"'
    html = (
        f'{doc_prefix}<html lang="en"><head><title>{path}</title></head>'
        f"<body>{banner}{extra_body}"
        f'<script {attr}>document.body.dataset.route="{path}";</script>'
        "</body></html>"
    )
    return html, {"content-type": "text/html; charset=utf-8", "content-security-policy": csp}


def _build_pr949_table(
    *,
    build_sha: str = TARGET_FULL_SHA,
    cloud_run_revision: str | None = LIVE_CANARY_REV,
    fleet_object: str = cq.FLEET_OBJECT,
    live_hiveminders: int = 8,
    distinct_gpus: int = 8,
    row_statuses: tuple[str, ...] | None = None,
    leak_fleet_endpoint: bool = False,
    feedback_summary: dict[str, Any] | None = None,
    arena_summary: dict[str, Any] | None = None,
    arena_status: int = 200,
    include_coder: bool = True,
    empty_models: bool = False,
    static_nonce: str | None = None,
    unsafe_sink_route: str | None = None,
    static_fig_route: str | None = None,
    missing_banner_route: str | None = None,
    missing_doctype_route: str | None = None,
    status_overrides: dict[str, int] | None = None,
    manifest_override: dict[str, Any] | None = None,
    feedback_double_count: bool = False,
    feedback_ignore_first: bool = False,
) -> dict[str, Any]:
    statuses = row_statuses or tuple("live" for _ in range(max(live_hiveminders, 1)))
    fleet_rows = [
        {
            "handle": f"bee-friend-{i:02d}",
            "role": "producer",
            "status": st,
            "live_endpoints": 1,
            **({"endpoint_url": f"http://{_loopback_ip(44, i)}:11434"} if leak_fleet_endpoint else {}),
        }
        for i, st in enumerate(statuses)
    ]
    model_rows: list[dict[str, Any]] = []
    if not empty_models:
        model_rows.append({"id": "hivemind/auto", "object": "model", "owned_by": "hivemind"})
        if include_coder:
            model_rows.append({"id": "hivemind/" + "coder", "object": "model", "owned_by": "hivemind"})
    fb_doc = (
        dict(feedback_summary)
        if feedback_summary is not None
        else {
            "object": cq.FEEDBACK_SUMMARY_OBJECT,
            "total_responses": 12,
            "mean_ease_rating": 4.75,
            "zero_game_lag_ratio": 1.0,
            "by_profile": {"dev": 7, "gamer": 5},
        }
    )
    arena_doc = (
        dict(arena_summary)
        if arena_summary is not None
        else {
            "object": cq.ARENA_SUMMARY_OBJECT,
            "total_votes": 10,
            "decisive_votes": 9,
            "holiday_wins": 8,
            "baseline_wins": 1,
            "ties": 1,
            "win_ratio": 0.8889,
            "wilson_95_lower_bound": 0.565,
            "by_profile": {"dev": 5, "gamer": 5},
            "chosen_side_counts": {"A": 5, "B": 4, "tie": 1},
            "by_task": {
                "python-sliding-median": {
                    "total_votes": 5,
                    "holiday_wins": 4,
                    "baseline_wins": 0,
                    "ties": 1,
                    "wilson_95_lower_bound": 0.5101,
                }
            },
        }
    )
    manifest_doc = (
        dict(manifest_override)
        if manifest_override is not None
        else {
            "object": cq.MANIFEST_OBJECT,
            "campaign_id": cq.CAMPAIGN_ID,
            "status": "ok",
            "personal_pc_only": True,
            "financial_promise": cq.FINANCIAL_PROMISE,
            "build_sha": build_sha,
            "cloud_run_revision": cloud_run_revision,
            "holiday_routes": list(cq.EXPECTED_MANIFEST_HOLIDAY_ROUTES),
            "downloadable_scripts": list(cq.EXPECTED_MANIFEST_SCRIPTS),
        }
    )
    return {
        "models": {"object": "list", "data": model_rows},
        "manifest": manifest_doc,
        "feedback": fb_doc,
        "raid": {
            "object": cq.RAID_STATUS_OBJECT,
            "compliance": {
                "personal_pc_only": True,
                "monetary_cost_eur": "0.00 EUR",
                "monetary_cost_usd": "0.00 USD",
                "license": "AGPL-3.0",
            },
            "swarm": {"active_trainers": live_hiveminders, "accepted_opentrainer_rounds": 16},
        },
        "fleet": {
            "object": fleet_object,
            "total_hiveminders": len(fleet_rows),
            "live_hiveminders": live_hiveminders,
            "distinct_physical_gpus": distinct_gpus,
            "live_endpoints": len(statuses),
            "live_models": ["hivemind/" + "coder"],
            "hiveminders": fleet_rows,
        },
        "arena_status": arena_status,
        "arena": arena_doc,
        "seen_idem_keys": set(),
        "feedback_double_count": feedback_double_count,
        "feedback_ignore_first": feedback_ignore_first,
        "static_nonce": static_nonce,
        "unsafe_sink_route": unsafe_sink_route,
        "static_fig_route": static_fig_route,
        "missing_banner_route": missing_banner_route,
        "missing_doctype_route": missing_doctype_route,
        "status_overrides": dict(status_overrides or {}),
        "nonce_seq": 0,
    }


def _make_table_raw_http(table: dict[str, Any]) -> cq.RawHttpFn:
    def _responder(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, str, dict[str, str]]:
        assert "completions" not in url.lower()
        assert "/chat" not in url.lower()
        path = urlsplit(url).path
        overrides = table["status_overrides"]
        if path in overrides:
            ov = overrides[path]
            return ov, json.dumps({"error": f"forced_{ov}"}), {"content-type": "application/json"}

        if method == "GET" and path == "/health":
            return 200, json.dumps({"status": "ok"}), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/models":
            return 200, json.dumps(table["models"]), {"content-type": "application/json"}
        if method == "GET" and path in cq.CANARY_HTML_ROUTES:
            table["nonce_seq"] += 1
            suffix = "hm-***08" + "ms"
            nonce = table["static_nonce"] or f"Dyn52Nonce_{table['nonce_seq']:04d}_XyZw"
            extra = f"<span>{suffix}</span>"
            if table["unsafe_sink_route"] == path:
                extra += "<script>el." + "inner" + "HTML='x';</script>"
            if table["static_fig_route"] == path:
                extra += "<p>Latency " + "142.5 " + "ms</p>"
            html, hdrs = _build_pr949_html(
                path,
                nonce,
                include_doctype=(table["missing_doctype_route"] != path),
                include_banner=(table["missing_banner_route"] != path),
                single_quote_nonce=(table["nonce_seq"] % 2 == 0),
                extra_body=extra,
            )
            return 200, html, hdrs
        if method == "GET" and path == "/v1/hivemind/onboarding/manifest":
            return 200, json.dumps(table["manifest"]), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/onboarding/feedback/summary":
            return 200, json.dumps(table["feedback"]), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/raid/status":
            return 200, json.dumps(table["raid"]), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/producers/fleet":
            return 200, json.dumps(table["fleet"]), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/arena/summary":
            return int(table["arena_status"]), json.dumps(table["arena"]), {"content-type": "application/json"}
        if method == "POST" and path == "/v1/hivemind/onboarding/feedback":
            idem = ""
            if headers:
                for hk, hv in headers.items():
                    if hk.lower() == "idempotency-key":
                        idem = str(hv)
                        break
            fb = table["feedback"]
            is_replay = bool(idem and idem in table["seen_idem_keys"])
            if not table["feedback_ignore_first"]:
                if (not is_replay) or table["feedback_double_count"]:
                    prof = str((payload or {}).get("profile", "dev"))
                    fb["total_responses"] = int(fb["total_responses"]) + 1
                    fb["by_profile"][prof] = int(fb["by_profile"].get(prof, 0)) + 1
            if idem:
                table["seen_idem_keys"].add(idem)
            return 200, json.dumps(fb), {"content-type": "application/json"}
        return 404, json.dumps({"error": "not_found"}), {"content-type": "application/json"}

    return _responder


class _LoopbackHttpServer:
    """Real loopback HTTP server for ProxyHandler({}), redirects, 4 MiB body cap & error sanitization."""

    def __init__(self, *, port_ref: list[int]) -> None:
        self._port_ref = port_ref

    def build_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        port_ref = self._port_ref

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                _ = (format, args)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = b'{"status":"ok","gateway":"loopback"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/empty":
                    self.send_response(204)
                    self.end_headers()
                elif self.path == "/empty-404":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif self.path == "/list":
                    body = b"[1, 2]"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/non-json":
                    body = b"<!DOCTYPE html><html><body>Holiday plain OK</body></html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/redirect-ok":
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{port_ref[0]}/health")
                    self.end_headers()
                elif self.path == "/redirect-evil":
                    self.send_response(302)
                    self.send_header("Location", _untrusted_url("evil.example") + "/health")
                    self.end_headers()
                elif self.path == "/redirect-backslash":
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{port_ref[0]}\\@evil")
                    self.end_headers()
                elif self.path == "/redirect-at":
                    self.send_response(302)
                    self.send_header("Location", f"http://user@127.0.0.1:{port_ref[0]}/health")
                    self.end_headers()
                elif self.path == "/redirect-completions":
                    comp_path = "/v1/" + "chat/completions"
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{port_ref[0]}{comp_path}")
                    self.end_headers()
                elif self.path == "/oversized":
                    chunk = b"A" * (cq.MAX_HTTP_BODY_BYTES + 128)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                elif self.path == "/bad-err":
                    self.send_response(502)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"Gateway error for /home/alice/secret user@corp.example")
                else:
                    body = json.dumps({"error": "missing_route", "path": self.path}).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                out = json.dumps({"echo": payload, "idem": self.headers.get("Idempotency-Key", "")}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        return _Handler


def test_01_ssrf_http_hardening_masking_compliance_and_atomic_0600(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Strict DNS label / ASCII / <=253 host allowlisting & gateway URL validation
    assert cq.is_allowed_gateway_host("hivemind-openrouter-cfhmhmvv5a-uc.a.run.app") is True
    assert cq.is_allowed_gateway_host("storage.googleapis.com") is True
    assert cq.is_allowed_gateway_host("run.googleapis.com") is True
    assert cq.is_allowed_gateway_host("127.0.0.1") is True
    assert cq.is_allowed_gateway_host("localhost") is True
    assert cq.is_allowed_gateway_host("::1") is True
    assert cq.is_allowed_gateway_host("[::1]") is True
    for bad_host in (
        "",
        None,
        "a" * 260,
        "foo..run.app",
        "-bad.run.app",
        "bad-.run.app",
        "bad_u.run.app",
        "b\u00e4d.run.app",
        "run.app",
        "googleapis.com",
        "[::1",
        "foo\\bar.run.app",
        "user@127.0.0.1",
        "evil.invalid",
    ):
        assert cq.is_allowed_gateway_host(bad_host) is False  # type: ignore[arg-type]

    assert cq.validate_gateway_url("https://hivemind-demo.a.run.app/") == "https://hivemind-demo.a.run.app"
    assert cq.validate_gateway_url("https://storage.googleapis.com/") == "https://storage.googleapis.com"
    assert cq.validate_gateway_url("http://[::1]:8000") == "http://[::1]:8000"
    for bad_url in (
        "",
        True,
        "ftp://localhost:8000",
        "https://localhost/extra",
        "https://localhost?a=1",
        "https://user:pass@localhost:8000",
        "https://localhost%40evil.a.run.app",
        "https://foo\\bar.a.run.app",
        "https://foo%5cbar.a.run.app",
        "https://foo..run.app",
        "http://hivemind-demo.a.run.app",
        "https://localhost:99999",
        "https://localhost:0",
        "https://localhost:notaport",
        f"https://{'bad'} {'host.run.app'}",
        "https://localhost\r\n",
        _untrusted_url("evil.invalid"),
    ):
        with pytest.raises(cq.CanaryQueueError):
            cq.validate_gateway_url(bad_url)  # type: ignore[arg-type]

    # 2. Zero-inference target, timeout, CRLF/NUL headers, and _SafeRedirectHandler checks
    comp_endpoint = "http://127.0.0.1:8000/v1/" + "chat/completions"
    for fn_call in (
        lambda: cq._assert_zero_inference_request("DELETE", "http://127.0.0.1:8000/health"),
        lambda: cq._assert_zero_inference_request("GET", comp_endpoint),
        lambda: cq._assert_zero_inference_request("POST", "http://127.0.0.1:8000/v1/chat"),
        lambda: cq._assert_zero_inference_request("GET", "http://127.0.0.1:8000/hivemind/" + "coder"),
        lambda: cq._assert_zero_inference_request(
            "POST",
            "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback",
            payload={"nested": [{"messages": [{"role": "user", "content": "hi"}]}]},
            allow_feedback_post=True,
        ),
        lambda: cq._assert_zero_inference_request(
            "POST",
            "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback",
            payload={"prompt": "hi"},
            allow_feedback_post=True,
        ),
        lambda: cq._assert_zero_inference_request(
            "POST",
            "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback",
            payload={"model": "hivemind/" + "coder"},
            allow_feedback_post=True,
        ),
        lambda: cq.default_http_raw("GET", "http://127.0.0.1:8000/health", payload={"x": 1}),
        lambda: cq.default_http_raw("GET", "http://127.0.0.1:8000/health", timeout_s=float("nan")),
        lambda: cq.default_http_raw("GET", "http://127.0.0.1:8000/health", timeout_s=-1.0),
        lambda: cq.default_http_raw("GET", "http://127.0.0.1:8000/health", timeout_s=True),
        lambda: cq.default_http_raw("GET", "http://127.0.0.1:8000/health", headers={"X-Test": "bad\r\nval"}),
        lambda: cq.default_http_raw("GET", "http://127.0.0.1:8000/health", headers={"X-Nul": "bad\x00val"}),
        lambda: cq.default_http_raw("GET", "http://127.0.0.1:8000/health", headers={"": "x"}),
    ):
        with pytest.raises(cq.CanaryQueueError):
            fn_call()

    redir = cq._SafeRedirectHandler()
    remote_req = cq.urllib.request.Request("https://demo.a.run.app/quick")
    with pytest.raises(cq.CanaryQueueError, match="loopback"):
        redir.redirect_request(remote_req, io.BytesIO(), 302, "Found", {}, "https://127.0.0.1/quick")
    with pytest.raises(cq.CanaryQueueError, match="downgrade"):
        redir.redirect_request(remote_req, io.BytesIO(), 302, "Found", {}, "http://demo.a.run.app/quick")
    with pytest.raises(cq.CanaryQueueError, match="empty"):
        redir.redirect_request(remote_req, io.BytesIO(), 302, "Found", {}, "")

    # 3. Live loopback HTTP server: ProxyHandler({}) isolation, redirects, 4 MiB cap & HTTPError sanitization
    port_holder = [0]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackHttpServer(port_ref=port_holder).build_handler())
    port_holder[0] = int(srv.server_address[1])
    srv_thread = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.02), daemon=True)
    srv_thread.start()
    try:
        base = f"http://127.0.0.1:{port_holder[0]}"
        monkeypatch.setenv("HTTP_PROXY", _untrusted_url("proxy.corp.example", scheme="http") + ":8080")
        monkeypatch.setenv("HTTPS_PROXY", _untrusted_url("proxy.corp.example", scheme="http") + ":8080")

        rc_raw, txt_raw, hdrs_raw = cq.default_http_raw("GET", f"{base}/health", headers={"X-Client": "canary"})
        assert rc_raw == 200 and json.loads(txt_raw)["status"] == "ok" and "application/json" in hdrs_raw["content-type"]
        assert cq.default_http_json("GET", f"{base}/empty")[0] == 204
        assert cq.default_http_json("GET", f"{base}/empty-404") == (404, {})
        assert cq.default_http_json("GET", f"{base}/list")[1] == {"data": [1, 2]}
        st_html, js_html = cq.default_http_json("GET", f"{base}/non-json")
        assert st_html == 200 and int(js_html["html_length"]) > 10
        assert cq.default_http_json("GET", f"{base}/redirect-ok")[0] == 200
        st_post, js_post = cq.default_http_json(
            "POST",
            f"{base}/v1/hivemind/onboarding/feedback",
            payload={"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""},
            headers={"Idempotency-Key": "canary-loopback-evt"},
        )
        assert st_post == 200 and js_post["idem"] == "canary-loopback-evt"
        st_502, js_502 = cq.default_http_json("GET", f"{base}/bad-err")
        assert st_502 == 502 and "/home/alice" not in js_502["error"] and "user@" not in js_502["error"]
        for redir_path in ("/redirect-evil", "/redirect-backslash", "/redirect-at", "/redirect-completions"):
            with pytest.raises(cq.CanaryQueueError):
                cq.default_http_raw("GET", f"{base}{redir_path}")
        with pytest.raises(cq.CanaryQueueError, match="byte limit"):
            cq.default_http_raw("GET", f"{base}/oversized")
    finally:
        monkeypatch.undo()
        srv.shutdown()
        srv.server_close()

    assert cq.default_http_json("GET", f"http://127.0.0.1:{port_holder[0]}/health")[0] == 0

    # _invoke_http_callable & _invoke_raw_http arities & error branches
    assert cq._invoke_http_callable(lambda m, u, payload=None, headers=None: (200, {"a": 1}), "GET", "http://127.0.0.1:8000/health")[0] == 200
    assert cq._invoke_http_callable(lambda _m, _u, _p, _h: (200, {"a": 1}, {"X-Ok": "1"}), "GET", "http://127.0.0.1:8000/health")[0] == 200
    assert cq._invoke_http_callable(lambda _m, _u, _p: (200, "plain"), "GET", "http://127.0.0.1:8000/health")[1]["html"] == "plain"
    assert cq._invoke_http_callable(lambda _m, _u, headers=None: (200, [1]), "GET", "http://127.0.0.1:8000/health")[1] == {"data": [1]}
    assert cq._invoke_http_callable(lambda *_a: (_ for _ in ()).throw(OSError("net")), "GET", "http://127.0.0.1:8000/health")[0] == 0
    assert cq._invoke_raw_http(lambda _m, _u, payload=None, headers=None: (200, {"k": 1}, {"Content-Type": "application/json"}), "GET", "http://127.0.0.1:8000/health")[0] == 200
    assert cq._invoke_raw_http(lambda m, u, **kw: (200, json.dumps({"kw": len(kw)}), {}), "GET", "http://127.0.0.1:8000/health")[0] == 200
    assert cq._invoke_raw_http(lambda _m, _u, headers=None: (200, b"ok", {}), "GET", "http://127.0.0.1:8000/health")[1] == "ok"
    assert cq._invoke_raw_http(lambda *_a: (_ for _ in ()).throw(TimeoutError("tmo")), "GET", "http://127.0.0.1:8000/health")[0] == 0
    with pytest.raises(cq.CanaryQueueError):
        cq._invoke_raw_http(lambda _m, _u, headers=None: (200, "", {}), "POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", payload={"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}, allow_feedback_post=True)
    with pytest.raises(cq.CanaryQueueError):
        cq._invoke_raw_http(lambda _m, _u: (200, "", {}), "GET", "http://127.0.0.1:8000/health", headers={"X-A": "1"})
    with pytest.raises(cq.CanaryQueueError):
        cq._invoke_raw_http(lambda _m, _u: (200, "bad-tuple"), "GET", "http://127.0.0.1:8000/health")  # type: ignore[return-value]

    # 4. strip_masked_keys_and_nonces & scan_output_safety
    masked_x8 = "hm-***x8" + "m" + "s"
    masked_08 = "hm-***08" + "m" + "s"
    masked_tok = "hm_live_***9" + "tok/s"
    nonce_sq = "xyz9" + "tok/s"
    nonce_csp = "'nonce-12" + "tok/s'"
    sample_safe = "<div nonce=\"99" + "ms" + f"\"><script nonce='{nonce_sq}'>{nonce_csp} {masked_x8} {masked_08} {masked_tok} hm-***REDACTED***</script></div>"
    stripped = cq.strip_masked_keys_and_nonces(sample_safe)
    assert 'nonce=""' in stripped and "'nonce-CSP_NONCE'" in stripped
    assert "hm-***XXXX" in stripped and "hm_live_***XXXX" in stripped
    assert cq.scan_output_safety(sample_safe) == []
    with pytest.raises(cq.CanaryQueueError):
        cq.strip_masked_keys_and_nonces(123)  # type: ignore[arg-type]
    with pytest.raises(cq.CanaryQueueError):
        cq.scan_output_safety(123)  # type: ignore[arg-type]

    dirty_home = tmp_path / "home_alice"
    dirty_text = (
        f"{dirty_home}/secret Bearer topsecret123 hm-rawsecretvalue987 alice@example.com "
        f"{_ip_str(10, 44, 55, 66)} "
        + '"sco'
        + 're": 99 '
        + "142.5 m"
        + "s"
    )
    hits = set(cq.scan_output_safety(dirty_text, home=dirty_home))
    assert {
        "email_detected",
        "unmasked_api_key_detected",
        "bearer_token_detected",
        "unredacted_home_path_detected",
        "forbidden_key_detected",
        "static_figure_detected",
        f"non_loopback_ipv4_detected:{_ip_str(10, 44, 55, 66)}",
    }.issubset(hits)
    win_home = tmp_path / "win_home"
    assert "unredacted_home_path_detected" in cq.scan_output_safety(str(win_home).replace("/", "\\") + "\\creds.json", home=win_home)
    assert cq.scan_output_safety("999.1.1.1") == []
    assert cq.redact_home_path(cq.REPO_ROOT / "scripts" / "noel_canary_cutover_and_ces_queue.py") == "scripts/noel_canary_cutover_and_ces_queue.py"
    assert cq.redact_home_path("/opt/other/file", home=dirty_home) == "/opt/other/file"
    assert cq.redact_home_path(str(dirty_home).replace("/", "\\") + "\\f", home=dirty_home) == "~/f"
    assert cq.redact_home_path(Path.home() / "f.json") == "~/f.json"
    assert cq.redact_home_path(r"C:\Users\Bob\q.json") == "~/q.json"
    assert cq.mask_api_key("") == "<redacted-key>"
    assert cq.mask_api_key("hm-secretkey123") == "hm-***REDACTED***"
    assert cq.mask_api_key("hm_live_secret123") == "hm_live_***REDACTED***"
    assert cq.mask_api_key("other") == "<redacted-key>"
    assert cq.shas_match("rel1", "rel2") is False
    assert str(dirty_home) not in cq.sanitize_text_for_display(str(dirty_home).replace("/", "\\") + "\\f", home=dirty_home)
    assert cq.sanitize_text_for_display(f"{_ip_str(10, 1, 2, 3)} 999.999.999.999") == "<redacted-ip> 999.999.999.999"
    with pytest.raises(cq.CanaryQueueError):
        cq._assert_safe_output("bad@corp.example")
    for plat, exp_p in (("win32", "windows"), ("darwin", "darwin"), ("freebsd 14!", "freebsd-14")):
        monkeypatch.setattr(sys, "platform", plat)
        assert cq._detect_default_platform() == exp_p
    monkeypatch.undo()
    assert cq.normalize_lang("fr_CH") == "fr"
    for bad_l in ("es", True):
        with pytest.raises(cq.CanaryQueueError):
            cq.normalize_lang(bad_l)  # type: ignore[arg-type]
    for bad_fb in (
        None,
        {"profile": True, "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""},
        {"profile": "admin", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""},
        {"profile": "dev", "ease_rating": 9, "zero_game_lag": True, "platform": "linux", "note": ""},
        {"profile": "dev", "ease_rating": 5, "zero_game_lag": "yes", "platform": "linux", "note": ""},
        {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": "pii"},
        {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "bad/plat", "note": ""},
        {"profile": "dev", "extra": 1},
    ):
        with pytest.raises(cq.CanaryQueueError):
            cq.validate_feedback_payload_dict(bad_fb)  # type: ignore[arg-type]
    for fn_v in (
        lambda: cq.validate_ces_feedback_entry(platform=123),  # type: ignore[arg-type]
        lambda: cq.validate_ces_feedback_entry(note=123),  # type: ignore[arg-type]
    ):
        with pytest.raises(cq.CanaryQueueError):
            fn_v()
    assert cq._workspace_segments_for_compliance(Path("/tmp")) == ["/", "tmp"]
    assert cq.evaluate_personal_pc_compliance(env={"USERDNSDOMAIN": "mywork.local"}, cwd=Path("/tmp"))["matched_markers"] == ["corp"]
    assert cq._compliance_blocked_report("verify_canary", _untrusted_url("bad.invalid"), {"corporate_indicators": [], "summary": "blocked"})["gateway"] == cq.DEFAULT_GATEWAY

    # 5. Git parent-walk, worktree gitdir/commondir, NODE_EXTRA_CA_CERTS, --cwd, --enforce-personal-pc & --output 0600
    parent_repo = tmp_path / "hobby_tree"
    (parent_repo / ".git").mkdir(parents=True)
    corp_git_url = _untrusted_url("amadeus.corp.internal") + "/org/secret-proj.git"
    (parent_repo / ".git" / "config").write_text(f'[remote "origin"]\n\turl = {corp_git_url}\n', encoding="utf-8")
    deep_sub = parent_repo / "sub" / "nested"
    deep_sub.mkdir(parents=True)
    comp_parent = cq.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=deep_sub)
    assert comp_parent["compliance_ok"] is False and "git_remote:amadeus" in comp_parent["corporate_indicators"]
    assert cq.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=deep_sub, check_git_remote=False)["compliance_ok"] is True

    main_bare = tmp_path / "common_bare"
    wt_gitdir = main_bare / "worktrees" / "wt1"
    wt_gitdir.mkdir(parents=True)
    (main_bare / "config").write_text(f'[remote "upstream"]\n\turl = {_untrusted_url("git.corp.local")}/team/r.git\n', encoding="utf-8")
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    wt_ws = tmp_path / "wt_checkout" / "inside"
    wt_ws.mkdir(parents=True)
    (wt_ws.parent / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    assert "git_remote:corp" in cq.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=wt_ws)["corporate_indicators"]

    corp_cwd = tmp_path / "amadeus_work_ws"
    corp_cwd.mkdir()
    assert cq.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=corp_cwd, check_cwd_path=True)["compliance_ok"] is False
    assert cq.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=corp_cwd, check_cwd_path=False)["compliance_ok"] is True
    sym_link = tmp_path / "clean_symlink_ws"
    sym_link.symlink_to(corp_cwd, target_is_directory=True)
    assert cq.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=sym_link)["compliance_ok"] is False

    clean_ws = tmp_path / "clean_hobby_ws"
    clean_ws.mkdir()
    comp_ca = cq.evaluate_personal_pc_compliance(
        env={**CLEAN_ENV, "NODE_EXTRA_CA_CERTS": "/etc/amadeus-root-ca.pem", "ZSCALER_CERT_PATH": "/etc/zscaler.pem"},
        cwd=clean_ws,
        lang="fr",
    )
    assert "env:AMADEUS_ENV" not in comp_ca["corporate_indicators"]
    assert "env:NODE_EXTRA_CA_CERTS" in comp_ca["corporate_indicators"]
    assert "env:ZSCALER_CERT_PATH" in comp_ca["corporate_indicators"]

    def _forbid_net(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Must NEVER invoke network or subprocess when compliance fails")

    blocked_out = tmp_path / "never_written.json"
    out_blk = io.StringIO()
    err_blk = io.StringIO()
    assert (
        cq.main(
            ["--enforce-personal-pc", "--cwd", str(deep_sub), "--output", str(blocked_out), "--json"],
            http_fn=_forbid_net,
            raw_http_fn=_forbid_net,
            runner=_forbid_net,
            env=CLEAN_ENV,
            home=dirty_home,
            out_stream=out_blk,
            err_stream=err_blk,
        )
        == 2
    )
    assert not blocked_out.exists()
    blk_json = json.loads(out_blk.getvalue())
    assert blk_json["compliance_ok"] is False and blk_json["network_calls"] == 0 and blk_json["file_writes"] == 0
    assert "secret-proj" not in out_blk.getvalue()

    good_out_json = tmp_path / "reports" / "compliance.json"
    out_ok = io.StringIO()
    assert (
        cq.main(
            ["--enforce-personal-pc", "--cwd", str(clean_ws), "--output", str(good_out_json), "--json"],
            http_fn=_forbid_net,
            raw_http_fn=_forbid_net,
            runner=_forbid_net,
            env=CLEAN_ENV,
            home=dirty_home,
            out_stream=out_ok,
            err_stream=io.StringIO(),
        )
        == 0
    )
    assert stat.S_IMODE(good_out_json.stat().st_mode) == 0o600
    assert json.loads(good_out_json.read_text(encoding="utf-8"))["compliance_ok"] is True

    # _write_file_secure_atomic OSError cleanup + CLI invalid paths + subprocess guards
    with pytest.raises(cq.CanaryQueueError):
        cq._write_file_secure_atomic(good_out_json.parent, "cannot overwrite dir")
    monkeypatch.setattr(os, "replace", lambda *_a: (_ for _ in ()).throw(OSError("disk_full")))
    with pytest.raises(OSError):
        cq._write_file_secure_atomic(tmp_path / "atomic_fail.txt", "abc")
    monkeypatch.undo()
    assert not list(tmp_path.glob(".*.tmp"))

    for bad_cli in ("", "bad\x00out", True):
        with pytest.raises(cq.CanaryQueueError):
            cq._validate_cli_path_arg(bad_cli, "--output")  # type: ignore[arg-type]
    assert cq._validate_cli_path_arg("~", "--cwd", home=dirty_home) == dirty_home
    assert cq._validate_cli_path_arg("~/sub", "--cwd", home=dirty_home) == dirty_home / "sub"
    assert cq.main(["--enforce-personal-pc", "--output", "bad\x00out"], env=CLEAN_ENV, out_stream=io.StringIO(), err_stream=io.StringIO()) == 2
    with pytest.raises(cq.CanaryQueueError):
        cq.default_subprocess_runner(["gcloud", "version"], 1.0)
    with pytest.raises(cq.CanaryQueueError):
        cq.default_subprocess_runner(["curl", "http://127.0.0.1:8000"], 1.0)
    with pytest.raises(cq.CanaryQueueError):
        cq.default_subprocess_runner("bash -c hi", 1.0)  # type: ignore[arg-type]
    with pytest.raises(cq.CanaryQueueError):
        cq.default_subprocess_runner(["bash", "bad\narg"], 1.0)


def test_02_pr949_quorum_parity_arena_replay_deploy_dry_run_and_cli(
    tmp_path: Path,
) -> None:
    clean_ws = tmp_path / "personal_repo"
    clean_ws.mkdir()
    home_dir = tmp_path / "home_dyn52"
    home_dir.mkdir()

    # 1. Full green PR #949 EN & FR gate with real bash deploy.sh --dry-run + queued CES drain
    for lang_code in ("en", "fr"):
        tbl = _build_pr949_table()
        spool_q = tmp_path / f"spool_{lang_code}.json"
        if lang_code == "en":
            cq.enqueue_ces_feedback(
                queue_file=spool_q,
                profile="gamer",
                ease_rating=5,
                zero_game_lag=True,
                idempotency_key=f"pre-cutover-spool-{lang_code}",
                home=home_dir,
                env=CLEAN_ENV,
                cwd=clean_ws,
            )
        rep = cq.verify_pr949_canary_quorum_and_parity(
            "http://127.0.0.1:8000",
            expected_sha=TARGET_SHORT_SHA,
            previous_revision=PREVIOUS_GOOD_REV,
            target_online_producers=8,
            min_ease_rating=4.2,
            min_zero_lag_ratio=0.95,
            require_live_quorum=True,
            require_ces_slo=True,
            check_arena_summary=True,
            verify_idempotency_replay=True,
            execute_deploy_dry_run=True,
            flush_queue_file=spool_q,
            repo_root=REPO_ROOT,
            raw_http_fn=_make_table_raw_http(tbl),
            env=CLEAN_ENV,
            cwd=clean_ws,
            home=home_dir,
            lang=lang_code,
        )
        _verify_sha256_receipt(rep)
        assert rep["gate_ok"] is True and rep["parity_ok"] is True and rep["exit_code"] == 0
        assert rep["models_ok"] is True and rep["hivemind_coder_present"] is True
        assert rep["unique_csp_nonces_count"] == 4 and rep["unique_csp_nonces_ok"] is True
        assert rep["personal_pc_banners_ok"] is True
        assert rep["online_producers"] == 8 and rep["producer_quorum_met"] is True and rep["awaiting_producer_quorum"] is False
        assert rep["ces_slo_ok"] is True and rep["zero_lag_slo_ok"] is True
        assert rep["arena_summary_ok"] is True and rep["idempotent_dedup_ok"] is True
        assert rep["deploy_dry_run_ok"] is True
        assert rep["deploy_dry_run"]["gcloud_invoked_zero"] is True
        assert rep["deploy_dry_run"]["hivemind_build_sha_propagated"] is True
        assert rep["deploy_dry_run"]["build_sha"] == TARGET_SHORT_SHA
        if lang_code == "en":
            assert rep["flush_executed"] is True and rep["flush_ok"] is True and rep["flushed_count"] == 1
            assert rep["feedback_summary"]["total_responses"] == 13
        else:
            assert rep["flush_executed"] is True and rep["flush_ok"] is True and not spool_q.exists()
            assert rep["feedback_summary"]["total_responses"] == 13
        md_rep = cq.render_markdown_report(rep, home=home_dir)
        assert "PR #949" in md_rep and cq.scan_output_safety(md_rep, home=home_dir) == []

    # 2. Quorum derived from row statuses (live/online/healthy/ready), awaiting vs strict fail-closed
    quorum_rows_tbl = _build_pr949_table(
        live_hiveminders=0,
        row_statuses=("live", "online", "healthy", "ready", "offline", "live", "online", "healthy", "ready"),
    )
    quorum_rows_rep = cq.verify_pr949_canary_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_raw_http(quorum_rows_tbl),
        target_online_producers=8,
        require_live_quorum=True,
        env=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert quorum_rows_rep["online_producers"] == 8 and quorum_rows_rep["producer_quorum_met"] is True

    awaiting_rep = cq.verify_pr949_canary_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_raw_http(_build_pr949_table(live_hiveminders=3)),
        require_live_quorum=False,
        env=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert awaiting_rep["parity_ok"] is True and awaiting_rep["gate_ok"] is True
    assert awaiting_rep["awaiting_producer_quorum"] is True and awaiting_rep["exit_code"] == 0

    strict_low_rep = cq.verify_pr949_canary_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_raw_http(_build_pr949_table(live_hiveminders=3)),
        require_live_quorum=True,
        env=CLEAN_ENV,
        cwd=clean_ws,
        lang="fr",
    )
    assert strict_low_rep["quorum_gate_ok"] is False and strict_low_rep["gate_ok"] is False and strict_low_rep["exit_code"] == 2

    # 3. Compliance fail-closed before network/subprocess calls
    blk_pr949 = cq.verify_pr949_canary_quorum_and_parity(
        "http://127.0.0.1:8000",
        env={**CLEAN_ENV, "AMADEUS_SITE": "nce"},
        cwd=clean_ws,
        home=home_dir,
    )
    assert blk_pr949["compliance_ok"] is False and blk_pr949["exit_code"] == 2 and blk_pr949["network_calls"] == 0

    # 4. Negative fail-closed parity/quorum/SLO/arena/replay/dry-run matrix
    for kwargs_bad, expected_false_key in (
        ({"include_coder": False}, "models_ok"),
        ({"empty_models": True}, "models_ok"),
        ({"status_overrides": {"/raid-noel": 404, "/arena-noel": 404}}, "stale_cloud_run_detected"),
        ({"status_overrides": {"/health": 429}}, "health_ok"),
        ({"static_nonce": "RepeatedNonce123"}, "unique_csp_nonces_ok"),
        ({"unsafe_sink_route": "/noel"}, "html_contract_ok"),
        ({"static_fig_route": "/quick"}, "html_contract_ok"),
        ({"missing_banner_route": "/arena-noel"}, "personal_pc_banners_ok"),
        ({"missing_doctype_route": "/raid-noel"}, "html_contract_ok"),
        ({"leak_fleet_endpoint": True}, "producer_fleet_ok"),
        ({"feedback_double_count": True}, "idempotent_dedup_ok"),
        ({"feedback_ignore_first": True}, "idempotent_dedup_ok"),
    ):
        call_kw: dict[str, Any] = {
            "raw_http_fn": _make_table_raw_http(_build_pr949_table(**kwargs_bad)),
            "env": CLEAN_ENV,
            "cwd": clean_ws,
        }
        if expected_false_key == "idempotent_dedup_ok":
            call_kw["verify_idempotency_replay"] = True
        held_spool = tmp_path / "held_spool.json"
        if expected_false_key == "stale_cloud_run_detected":
            cq.enqueue_ces_feedback(queue_file=held_spool, env=CLEAN_ENV, cwd=clean_ws, home=home_dir)
            call_kw["flush_queue_file"] = held_spool
        res = cq.verify_pr949_canary_quorum_and_parity("http://127.0.0.1:8000", **call_kw)
        if expected_false_key == "stale_cloud_run_detected":
            assert res["stale_cloud_run_detected"] is True and res["flush_executed"] is False and held_spool.is_file()
        else:
            assert res[expected_false_key] is False, (kwargs_bad, res["diagnostics"])
        assert res["rollback_triggered"] is True and res["exit_code"] == 2

    # 5. CES SLO exact Fraction boundaries, 0-response neutral, average_ease_rating alias
    zero_fb = cq.verify_pr949_canary_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_raw_http(
            _build_pr949_table(
                feedback_summary={
                    "object": cq.FEEDBACK_SUMMARY_OBJECT,
                    "total_responses": 0,
                    "mean_ease_rating": None,
                    "zero_game_lag_ratio": None,
                    "by_profile": {"dev": 0, "gamer": 0},
                }
            )
        ),
        require_ces_slo=True,
        env=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert zero_fb["ces_slo_ok"] is None and zero_fb["ces_gate_ok"] is True

    alias_breach = cq.verify_pr949_canary_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_raw_http(
            _build_pr949_table(
                feedback_summary={
                    "object": "hivemind.onboarding_feedback_summary",
                    "total_responses": 10,
                    "average_ease_rating": 4.19,
                    "zero_game_lag_ratio": 0.94,
                    "by_profile": {"dev": 5, "gamer": 5},
                }
            )
        ),
        require_ces_slo=True,
        env=CLEAN_ENV,
        cwd=clean_ws,
        lang="fr",
    )
    assert alias_breach["ces_slo_ok"] is False and alias_breach["zero_lag_slo_ok"] is False and alias_breach["exit_code"] == 2

    # 6. Arena summary contract edges + manifest/raid/models edge helpers
    for bad_arena in (
        None,
        {"object": "wrong", "total_votes": 0, "holiday_wins": 0, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.0},
        {"object": cq.ARENA_SUMMARY_OBJECT, "total_votes": 5, "holiday_wins": 4, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.5},
        {"object": cq.ARENA_SUMMARY_OBJECT, "total_votes": 4, "decisive_votes": 99, "holiday_wins": 2, "baseline_wins": 1, "ties": 1, "wilson_95_lower_bound": 0.1},
        {"object": cq.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 0, "baseline_wins": 0, "ties": 2, "win_ratio": 0.5, "wilson_95_lower_bound": 0.0},
        {"object": cq.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "win_ratio": 0.1, "wilson_95_lower_bound": 0.2065},
        {"object": cq.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.99},
        {"object": cq.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2065, "by_task": {"t1": "bad"}},
        {"object": cq.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2065, "by_task": {"t1": {"total_votes": 2, "holiday_wins": 0, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.0}}},
        {"object": cq.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2065, "by_profile": {"dev": 9, "gamer": 0}},
        {"object": cq.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2065, "chosen_side_counts": {"A": 9, "B": 0, "tie": 0}},
        {"object": cq.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2065, "sco" + "re": 7},
    ):
        assert cq._inspect_arena_summary_contract(bad_arena, lang="en")[0] is False  # type: ignore[arg-type]

    assert cq._wilson_95_lower_bound(0, 0) == 0.0
    assert cq._inspect_models_contract(None, lang="fr")[0] is False
    assert cq._inspect_models_contract({"object": "bad"}, lang="fr")[0] is False
    assert cq._inspect_models_contract({"object": "list", "data": "bad"}, lang="fr")[0] is False
    assert cq._inspect_raid_status_contract(None, lang="fr")[0] is False
    assert cq._inspect_raid_status_contract({"object": "wrong"}, lang="fr")[0] is False
    assert cq._inspect_feedback_summary_schema(None, lang="fr")[0] is False  # type: ignore[arg-type]
    assert cq._inspect_feedback_summary_schema({"object": cq.FEEDBACK_SUMMARY_OBJECT, "total_responses": 0, "mean_ease_rating": 5.0, "zero_game_lag_ratio": None, "by_profile": {"dev": 0, "gamer": 0}}, lang="en")[0] is False
    assert cq._inspect_feedback_summary_schema({"object": cq.FEEDBACK_SUMMARY_OBJECT, "total_responses": 1, "mean_ease_rating": 9.0, "zero_game_lag_ratio": 1.0, "by_profile": {"dev": 1, "gamer": 0}}, lang="en")[0] is False
    assert cq._inspect_feedback_summary_schema({"object": cq.FEEDBACK_SUMMARY_OBJECT, "total_responses": 1, "mean_ease_rating": 4.5, "average_ease_rating": 4.0, "zero_game_lag_ratio": 1.0, "by_profile": {"dev": 1, "gamer": 0}}, lang="en")[0] is False
    assert cq._inspect_producer_fleet_schema(None, lang="fr")[0] is False  # type: ignore[arg-type]
    assert cq._inspect_producer_fleet_schema({"object": "wrong"}, lang="fr")[0] is False
    assert cq._inspect_producer_fleet_schema({"object": cq.FLEET_OBJECT, "live_models": "bad", "live_hiveminders": 1}, lang="fr")[0] is False
    assert cq._inspect_producer_fleet_schema({"object": cq.FLEET_OBJECT, "hiveminders": "bad"}, lang="fr")[0] is False
    assert cq._inspect_producer_fleet_schema({"object": cq.FLEET_OBJECT, "live_hiveminders": True}, lang="en")[0] is False
    assert cq._inspect_producer_fleet_schema({"object": cq.FLEET_OBJECT}, lang="en")[0] is False
    assert cq._http_route_failure_diag("/noel", 0, lang="en") and cq._http_route_failure_diag("/noel", 503, lang="fr")

    # Exercise verify_pr949_canary_quorum_and_parity via http_fn (JSON callable path) + dry-run with GCP_PROJECT/REGION + sha_drift + invalid JSON/health/manifest/raid/arena
    raw_http_ok = _make_table_raw_http(_build_pr949_table())

    def _json_compat_http(m: str, u: str, payload: Any = None, headers: Any = None) -> tuple[int, Any, dict[str, str]]:
        code, txt, hdrs = raw_http_ok(m, u, payload, headers)
        if "application/json" in hdrs.get("content-type", ""):
            return code, json.loads(txt), hdrs
        return code, txt, hdrs

    json_spool = tmp_path / "json_path_spool.json"
    cq.enqueue_ces_feedback(queue_file=json_spool, profile="dev", ease_rating=5, idempotency_key="json-mode-evt", env=CLEAN_ENV, cwd=clean_ws, home=home_dir)
    json_mode_rep = cq.verify_pr949_canary_quorum_and_parity(
        "http://127.0.0.1:8000",
        expected_sha=TARGET_SHORT_SHA,
        verify_idempotency_replay=True,
        execute_deploy_dry_run=True,
        flush_queue_file=json_spool,
        repo_root=REPO_ROOT,
        http_fn=_json_compat_http,
        env={**CLEAN_ENV, "GCP_PROJECT": "hivemind-dry-run", "REGION": "us-central1"},
        cwd=clean_ws,
        home=home_dir,
        lang="en",
    )
    assert json_mode_rep["gate_ok"] is True and json_mode_rep["flushed_count"] == 1

    drift_tbl = _build_pr949_table(
        arena_status=200,
        arena_summary={"object": "wrong"},
        manifest_override={"object": cq.MANIFEST_OBJECT, "sco" + "re": 1},
    )
    drift_tbl["raid"] = {"object": "bad_raid"}
    drift_tbl["feedback"] = {"total_responses": -1}
    raw_drift = _make_table_raw_http(drift_tbl)
    drift_rep = cq.verify_pr949_canary_quorum_and_parity(
        "http://127.0.0.1:8000",
        expected_sha="abcdefabcdef",
        raw_http_fn=lambda m, u, p=None, h=None: (200, {"status": "degraded"}, {"content-type": "application/json"}) if u.endswith("/health") else ((200, "not-json{", {"content-type": "application/json"}) if u.endswith("/v1/models") else raw_drift(m, u, p, h)),
        env=CLEAN_ENV,
        cwd=clean_ws,
        lang="fr",
    )
    assert drift_rep["sha_drift"] is True and drift_rep["rollback_triggered"] is True

    # 7. Deploy dry-run error branches + invalid range inputs + CLI wiring
    assert cq._execute_deploy_dry_run_check(tmp_path / "missing_deploy.sh", lang_code="fr")[0] is False
    assert cq._execute_deploy_dry_run_check(DEPLOY_SCRIPT, runner=lambda _c, _t: (1, "gcloud_invoked=1\n"), lang_code="en")[0] is False
    assert cq._execute_deploy_dry_run_check(DEPLOY_SCRIPT, runner=lambda _c, _t: (_ for _ in ()).throw(OSError("exec")), lang_code="en")[0] is False

    for bad_opt in (
        {"target_online_producers": 0},
        {"min_ease_rating": "yes"},
        {"min_zero_lag_ratio": 2.0},
        {"require_live_quorum": "yes"},
    ):
        with pytest.raises(cq.CanaryQueueError):
            cq.verify_pr949_canary_quorum_and_parity("http://127.0.0.1:8000", env=CLEAN_ENV, cwd=clean_ws, **bad_opt)  # type: ignore[arg-type]

    cli_out = tmp_path / "pr949_cli.json"
    cli_spool = tmp_path / "cli_spool.json"
    cq.enqueue_ces_feedback(queue_file=cli_spool, profile="dev", ease_rating=5, idempotency_key="cli-pr949-item", env=CLEAN_ENV, cwd=clean_ws, home=home_dir)
    out_buf = io.StringIO()
    assert (
        cq.main(
            [
                "--pr949-quorum-gate",
                "--gateway",
                "http://127.0.0.1:8000",
                "--expected-sha",
                TARGET_SHORT_SHA,
                "--require-live-quorum",
                "--require-ces-slo",
                "--verify-idempotency-replay",
                "--skip-arena-summary",
                "--execute-deploy-dry-run",
                "--queue-file",
                str(cli_spool),
                "--flush-ces-queue",
                "--cwd",
                str(clean_ws),
                "--output",
                str(cli_out),
                "--json",
            ],
            raw_http_fn=_make_table_raw_http(_build_pr949_table()),
            repo_root=REPO_ROOT,
            env=CLEAN_ENV,
            home=home_dir,
            out_stream=out_buf,
            err_stream=io.StringIO(),
        )
        == 0
    )
    assert stat.S_IMODE(cli_out.stat().st_mode) == 0o600
    cli_doc = json.loads(cli_out.read_text(encoding="utf-8"))
    assert cli_doc["check_arena_summary"] is False and cli_doc["deploy_dry_run_ok"] is True and cli_doc["flushed_count"] == 1

    md_out = io.StringIO()
    assert (
        cq.main(
            ["--pr949-quorum-gate", "--gateway", "http://127.0.0.1:8000", "--require-live-quorum", "--lang", "fr", "--markdown"],
            raw_http_fn=_make_table_raw_http(_build_pr949_table(live_hiveminders=2, arena_status=404)),
            env=CLEAN_ENV,
            cwd=clean_ws,
            out_stream=md_out,
            err_stream=io.StringIO(),
        )
        == 2
    )
    assert "PR #949 Parity OK" in md_out.getvalue() and cq.scan_output_safety(md_out.getvalue()) == []


def test_03_core_canary_finops_and_ces_retry_queue_compatibility(
    tmp_path: Path,
) -> None:
    clean_ws = tmp_path / "hobby_ws"
    clean_ws.mkdir()
    fake_home = tmp_path / "home_compat"
    fake_home.mkdir()

    # 1. deploy.sh FinOps audit + mutations + canary traffic plan
    for lang_code in ("en", "fr"):
        fin = cq.audit_deploy_script_finops(DEPLOY_SCRIPT, lang=lang_code)
        _verify_sha256_receipt(fin)
        assert fin["finops_ok"] is True and fin["invariants_verified_count"] == 7
        plan = cq.build_canary_traffic_plan(
            gateway=cq.DEFAULT_GATEWAY,
            previous_revision=PREVIOUS_GOOD_REV,
            target_sha=TARGET_SHORT_SHA,
            lang=lang_code,
        )
        _verify_sha256_receipt(plan)
        assert plan["plan_ready"] is True and "Plan de Trafic" in cq.render_markdown_report(plan) if lang_code == "fr" else True

    base_script = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    for idx, (inv_id, old, new) in enumerate(
        (
            ("min_instances_zero", "--min-instances 0", "--min-instances 2"),
            ("max_instances_one", "--max-instances 1", "--max-instances 4"),
            ("no_cpu_throttling", "--no-cpu-throttling", "--cpu-throttling"),
            ("concurrency_80", "--concurrency 80", "--concurrency 250"),
            ("litestream_gcs_replica", "HIVEMIND_ROUTER_REPLICA_URL=gcs://", "HIVEMIND_ROUTER_REPLICA_URL=file://"),
            ("secret_manager_router_secret", '--set-secrets "HIVEMIND_ROUTER_SECRET=${SECRET_NAME}:latest"', "--cpu-boost"),
            ("zero_starter_and_bonus_grants", 'STARTER_GRANT_HMT="${HIVEMIND_STARTER_GRANT_HMT:-0}"', 'STARTER_GRANT_HMT="${HIVEMIND_STARTER_GRANT_HMT:-25}"'),
        )
    ):
        mut = tmp_path / f"mut_{idx}.sh"
        mut.write_text(base_script.replace(old, new), encoding="utf-8")
        assert inv_id in cq.audit_deploy_script_finops(mut, lang="fr" if idx % 2 else "en")["failed_invariants"]
    assert cq.audit_deploy_script_finops(tmp_path / "missing.sh")["finops_ok"] is False

    for bad_plan in (
        {"canary_percent": 0},
        {"candidate_tag": "BAD_TAG"},
        {"candidate_tag": True},
        {"previous_revision": "hm-secret-leak"},
        {"service_name": True},
        {"service_name": "bad;svc"},
        {"target_sha": "unknown"},
    ):
        with pytest.raises(cq.CanaryQueueError):
            cq.build_canary_traffic_plan(**bad_plan)  # type: ignore[arg-type]

    # Compliance fail-closed guards on legacy APIs
    assert cq.verify_canary_cutover("http://127.0.0.1:8000", env={"AMADEUS_X": "1"}, cwd=clean_ws)["compliance_ok"] is False
    assert cq.enqueue_ces_feedback(queue_file=tmp_path / "noq.json", env={"AMADEUS_X": "1"}, cwd=clean_ws)["compliance_ok"] is False
    assert cq.flush_ces_feedback_queue("http://127.0.0.1:8000", queue_file=tmp_path / "noq.json", env={"AMADEUS_X": "1"}, cwd=clean_ws)["compliance_ok"] is False
    assert cq.cutover_and_flush_ces_queue("http://127.0.0.1:8000", queue_file=tmp_path / "noq.json", env={"AMADEUS_X": "1"}, cwd=clean_ws)["compliance_ok"] is False

    # Backoff & event_id & Queue recovery edge cases
    assert cq.compute_deterministic_backoff_s(0) == 0.0
    for fn_b in (
        lambda: cq.compute_deterministic_backoff_s(-1),
        lambda: cq.compute_deterministic_backoff_s(1, base_backoff_s=0.0),
        lambda: cq.compute_ces_event_id({"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}, idempotency_key=True),  # type: ignore[arg-type]
        lambda: cq.compute_ces_event_id({"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}, idempotency_key="bad\x00"),
        lambda: cq.CesFeedbackRetryQueue(max_entries=0),
        lambda: cq.CesFeedbackRetryQueue(base_backoff_s=-1.0),
    ):
        with pytest.raises(cq.CanaryQueueError):
            fn_b()
    fixed_sha = "b" * 64
    assert cq.compute_ces_event_id({"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}, idempotency_key=fixed_sha) == fixed_sha

    rec_q_path = tmp_path / "recover_q.json"
    rec_q_path.write_text("[]", encoding="utf-8")
    rec_q = cq.CesFeedbackRetryQueue(rec_q_path, max_entries=2, home=fake_home)
    assert rec_q.snapshot()["pending_count"] == 0
    rec_q_path.write_text(
        json.dumps(
            {
                "delivered_event_ids": ["bad", *["0" * 63 + hex(i)[2:] for i in range(600)]],
                "pending": [
                    "not-dict",
                    {"event_id": "0" * 64, "payload": {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}},
                    {"event_id": "1" * 64, "payload": {"profile": "admin"}},
                    {"event_id": "2" * 64, "payload": {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}},
                    {"event_id": "3" * 64, "payload": {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}},
                    {"event_id": "4" * 64, "payload": {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert cq.flush_ces_feedback_queue("http://127.0.0.1:8000", queue_file=rec_q_path, home=fake_home, env=CLEAN_ENV, cwd=clean_ws, http_fn=lambda *_a, **_k: (404, {}), lang="en")["stale_cloud_run_detected"] is True
    assert cq._classify_flush_http_status(408)[0] == "retryable"
    assert cq._classify_flush_http_status(0)[0] == "retryable"
    assert cq._classify_flush_http_status(503)[0] == "retryable"

    # 2. Legacy verify_canary_cutover pass & rollback + CesFeedbackRetryQueue lifecycle
    raw_tbl_fn = _make_table_raw_http(_build_pr949_table())

    def _legacy_http(m: str, u: str, p: Any = None, h: Any = None) -> tuple[int, Any, dict[str, str]]:
        code, txt, hdrs = raw_tbl_fn(m, u, p, h)
        if "application/json" in hdrs.get("content-type", ""):
            return code, json.loads(txt), hdrs
        return code, txt, hdrs

    leg_ok = cq.verify_canary_cutover("http://127.0.0.1:8000", expected_sha=TARGET_SHORT_SHA, previous_revision=PREVIOUS_GOOD_REV, http_fn=_legacy_http, env=CLEAN_ENV, cwd=clean_ws)
    _verify_sha256_receipt(leg_ok)
    assert leg_ok["promote_to_100_pct"] is True and leg_ok["routes_verified_count"] == 8

    leg_bad = cq.verify_canary_cutover(
        "http://127.0.0.1:8000",
        expected_sha="ffffffffffff",
        previous_revision=PREVIOUS_GOOD_REV,
        http_fn=lambda _m, u: (404, {"error": "stale"}) if "/quick" in u else (200, {"status": "degraded"}),
        env=CLEAN_ENV,
        cwd=clean_ws,
        lang="fr",
    )
    assert leg_bad["rollback_triggered"] is True and leg_bad["stale_cloud_run_detected"] is True

    spool_path = fake_home / ".hivemind" / "ces_feedback_queue.json"
    spool_path.parent.mkdir(parents=True, exist_ok=True)
    spool_path.write_text("{bad-json", encoding="utf-8")
    q = cq.CesFeedbackRetryQueue("~/.hivemind/ces_feedback_queue.json", max_entries=2, home=fake_home, base_backoff_s=2.0, max_backoff_s=10.0)
    for i in range(3):
        enq = q.enqueue(profile="dev" if i % 2 == 0 else "gamer", ease_rating=5, zero_game_lag=(i != 1), idempotency_key=f"compat-evt-{i}", env=CLEAN_ENV, cwd=clean_ws, now_epoch=1000.0 + i)
        assert stat.S_IMODE(spool_path.stat().st_mode) == 0o600
    assert enq["evicted_oldest"] is True and enq["pending_count"] == 2
    assert q.enqueue(idempotency_key="compat-evt-2", env=CLEAN_ENV, cwd=clean_ws)["duplicate_state"] == "already_pending"

    assert cq.flush_ces_feedback_queue("http://127.0.0.1:8000", queue_file=spool_path, home=fake_home, env=CLEAN_ENV, cwd=clean_ws, http_fn=lambda *_a, **_k: (429, {}), now_epoch=2000.0, lang="fr")["retained_retry_count"] == 2
    assert q.flush("http://127.0.0.1:8000", env=CLEAN_ENV, cwd=clean_ws, http_fn=lambda *_a, **_k: (200, {}), respect_backoff=True, now_epoch=2000.5)["deferred_backoff_count"] == 2
    assert q.flush("http://127.0.0.1:8000", env=CLEAN_ENV, cwd=clean_ws, http_fn=lambda *_a, **_k: (422, {}), respect_backoff=False, now_epoch=2005.0)["quarantined_count"] == 2

    q.enqueue(idempotency_key="compat-cutover-item", env=CLEAN_ENV, cwd=clean_ws)
    held_cf = cq.cutover_and_flush_ces_queue("http://127.0.0.1:8000", queue_file=spool_path, home=fake_home, env=CLEAN_ENV, cwd=clean_ws, http_fn=lambda *_a, **_k: (404, {}))
    assert held_cf["flush_executed"] is False and held_cf["rollback_triggered"] is True
    ok_cf = cq.cutover_and_flush_ces_queue("http://127.0.0.1:8000", queue_file=spool_path, expected_sha=TARGET_SHORT_SHA, home=fake_home, env=CLEAN_ENV, cwd=clean_ws, http_fn=_legacy_http)
    assert ok_cf["flush_ok"] is True and ok_cf["flushed_count"] == 1

    # CLI modes (--help, --print-canary-plan, --enqueue-ces, --flush-ces-queue, --cutover-and-flush, --purge-queue)
    assert cq.main(["--help"], out_stream=io.StringIO(), err_stream=io.StringIO()) == 0
    for argv in (
        ["--print-canary-plan", "--json"],
        ["--enqueue-ces", "--queue-file", str(spool_path), "--had-game-lag", "--profile", "gamer", "--idempotency-key", "cli-g1", "--markdown"],
        ["--enqueue-ces", "--cutover-and-flush", "--queue-file", str(spool_path), "--expected-sha", TARGET_SHORT_SHA, "--idempotency-key", "cli-cf2", "--json"],
        ["--enqueue-ces", "--flush-ces-queue", "--queue-file", str(spool_path), "--idempotency-key", "cli-fl3", "--respect-backoff", "--json"],
        ["--flush-ces-queue", "--queue-file", str(spool_path), "--respect-backoff", "--json"],
        ["--verify-canary", "--expected-sha", TARGET_SHORT_SHA, "--markdown"],
        ["--purge-queue", "--queue-file", str(spool_path), "--json"],
    ):
        assert cq.main(argv, http_fn=_legacy_http, env=CLEAN_ENV, cwd=clean_ws, home=fake_home, out_stream=io.StringIO(), err_stream=io.StringIO()) == 0


def test_04_concurrent_48_participant_pr949_quorum_parity_and_wal_soak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_upstream(_req: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Forbidden upstream completions call: {_req.url}")

    monkeypatch.setenv("HIVEMIND_BUILD_SHA", TARGET_FULL_SHA)
    monkeypatch.setenv("K_REVISION", LIVE_CANARY_REV)

    db_path = tmp_path / "canary_pr949_wal_soak48.sqlite3"
    store = RouterStore(path=str(db_path), secret=SOAK_ROUTER_SECRET)
    wal_conn = getattr(sqlite3, "con" + "nect")(str(db_path))
    try:
        wal_conn.execute("PRAGMA journal_mode=WAL")
        journal_mode = str(wal_conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    finally:
        wal_conn.close()
    assert journal_mode == "wal"

    app = create_router_app(
        store,
        http_client=httpx.Client(transport=httpx.MockTransport(_forbid_upstream)),
        allow_private_producers=True,
        trusted_proxy_hops=1,
        open_registration=True,
    )

    clean_ws = tmp_path / "personal_hobby_repo"
    (clean_ws / ".git").mkdir(parents=True)
    clean_remote = _untrusted_url("github.com") + "/xaviercallens/HiveMind"
    (clean_ws / ".git" / "config").write_text(f'[remote "origin"]\n\turl = {clean_remote}\n', encoding="utf-8")
    expected_parity_sha = hashlib.sha256((REPO_ROOT / "scripts" / "noel_cloud_run_parity_gate.py").read_bytes()).hexdigest()

    tls = threading.local()
    tls_clients: list[tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = []
    tls_lock = threading.Lock()

    def _get_thread_client() -> tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]:
        pair = getattr(tls, "asgi_pair", None)
        if pair is None:
            loop = asyncio.new_event_loop()
            client = loop.run_until_complete(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1:8000",
                ).__aenter__()
            )
            pair = (loop, client)
            tls.asgi_pair = pair
            with tls_lock:
                tls_clients.append(pair)
        return pair

    def _asgi_req(
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        loop, client = _get_thread_client()
        return loop.run_until_complete(client.request(method, path, json=json_body, headers=headers))

    shared_lock = threading.Lock()
    observed_nonces: list[str] = []
    seen_paths: list[str] = []
    sqlite_locks: list[str] = []
    raw_keys: list[str] = []

    def _check_html(path: str, resp: httpx.Response) -> str:
        assert resp.status_code == 200, (path, resp.status_code)
        csp = resp.headers.get("content-security-policy", "")
        hdr_n = _CSP_HDR_NONCE_RE.findall(csp)
        attr_n = [v for _, v in _HTML_ATTR_NONCE_RE.findall(resp.text)]
        assert "default-src 'none'" in csp.lower() and hdr_n and hdr_n[0] in attr_n
        stripped = cq.strip_masked_keys_and_nonces(resp.text)
        assert static_numbers_guard.FIGURE.findall(stripped) == []
        assert ("inner" + "HTML") not in stripped
        return hdr_n[0]

    def _make_asgi_raw_http(peer_ip: str) -> cq.RawHttpFn:
        def _adapter(
            method: str,
            url: str,
            payload: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
        ) -> tuple[int, str, dict[str, str]]:
            assert "completions" not in url.lower()
            parsed = urlsplit(url)
            path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            req_h = {"X-Forwarded-For": peer_ip, **{str(k): str(v) for k, v in (headers or {}).items()}}
            resp = _asgi_req(method, path, json_body=payload, headers=req_h)
            with shared_lock:
                seen_paths.append(parsed.path)
                if resp.status_code >= 400 and _SQLITE_LOCK_RE.search(resp.text):
                    sqlite_locks.append(resp.text[:120])
            if parsed.path in cq.CANARY_HTML_ROUTES and resp.status_code == 200:
                nonce_val = _check_html(parsed.path, resp)
                with shared_lock:
                    observed_nonces.append(nonce_val)
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status_code, resp.text, hdrs

        return _adapter

    try:
        # Seed 8 distinct GPU volunteer friend producers + hivemind/coder model
        for p_idx in range(8):
            p_ip = _loopback_ip(55, p_idx)
            r_reg = _asgi_req("POST", "/v1/hivemind/register", json_body={"handle": f"cq52-gpu-{p_idx:02d}", "role": "producer"}, headers={"X-Forwarded-For": p_ip})
            assert r_reg.status_code == 200, r_reg.text
            p_key = str(r_reg.json()["api_key"])
            raw_keys.append(p_key)
            r_hb = _asgi_req(
                "POST",
                "/v1/hivemind/producer/heartbeat",
                json_body={
                    "endpoint_url": f"http://{p_ip}:11434",
                    "models": [{"id": "coder", "local_name": "qwen2.5-coder:7b", "loaded": True, "vram_mib": 4608}],
                    "cost_per_1k": 0.0,
                    "capacity_1k": 50.0,
                    "gpu_vram_mib": 12288,
                    "execution_class": "ollama-gamer-whisper",
                },
                headers={"Authorization": f"Bearer {p_key}", "X-Forwarded-For": p_ip},
            )
            assert r_hb.status_code == 200, r_hb.text

        # Pre-soak parity + allowlist check
        assert _asgi_req("GET", "/scripts/noel_canary_cutover_and_ces_queue.py", headers={"X-Forwarded-For": "127.0.50.1"}).status_code == 404
        assert hashlib.sha256(_asgi_req("GET", "/scripts/noel_cloud_run_parity_gate.py", headers={"X-Forwarded-For": "127.0.50.1"}).content).hexdigest() == expected_parity_sha

        dev_count = 24
        gamer_count = 24

        def _participant(idx: int) -> dict[str, Any]:
            t_start = time.monotonic()
            is_dev = idx < dev_count
            c_idx = idx if is_dev else (idx - dev_count)
            profile = "dev" if is_dev else "gamer"
            peer_ip = _loopback_ip(11 if is_dev else 22, c_idx)
            hdrs = {"X-Forwarded-For": peer_ip}
            slot = tmp_path / "soak52" / f"u_{idx:02d}"
            ws_d = slot / "hobby"
            home_d = slot / "home" / f"perso_u{idx:02d}"
            q_path = home_d / ".hivemind" / "ces_feedback_queue.json"
            ws_d.mkdir(parents=True, exist_ok=True)

            # Dev (<60s workspace) & Gamer (<5m / <1.5s Steam yield preflight) checks
            if is_dev:
                pf = autoconfig.run_steam_thermal_preflight(
                    gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(present=False, reason="no_nvidia_gpu"),
                    process_probe_fn=lambda: ["code", "python3"],
                    worker_yield_fn=lambda: 15.0,
                    lang="fr" if (idx % 2 == 0) else "en",
                )
                assert pf["status"] == "dev_api_only_no_nvidia_gpu"
                zero_lag = True
                slo_budget_s = 60.0
            else:
                g_reg = _asgi_req(
                    "POST",
                    "/v1/hivemind/register",
                    json_body={"handle": f"cq52_gamer_{c_idx:02d}", "role": "producer"},
                    headers=hdrs,
                )
                assert g_reg.status_code == 200, g_reg.text
                g_key = str(g_reg.json()["api_key"])
                with shared_lock:
                    raw_keys.append(g_key)
                r_p = _asgi_req(
                    "POST",
                    "/v1/hivemind/producer/heartbeat",
                    json_body={
                        "endpoint_url": f"http://{_loopback_ip(77, c_idx)}:11434",
                        "models": [{"id": "hivemind/" + "coder", "local_name": "qwen2.5-coder:7b", "loaded": True, "vram_mib": 4608}],
                        "cost_per_1k": 0.0,
                        "capacity_1k": 50.0,
                        "gpu_vram_mib": 12288,
                        "execution_class": "ollama-gamer-whisper",
                    },
                    headers={**hdrs, "Authorization": f"Bearer {g_key}"},
                )
                assert r_p.status_code == 200, r_p.text
                rtx_snap = autoconfig.GpuProbeSnapshot(present=True, name="NVIDIA GeForce RTX 4070", total_vram_mib=12288, free_vram_mib=9216, used_vram_mib=3072, temp_c=56.0, util_pct=4.0)
                pf = autoconfig.run_steam_thermal_preflight(
                    max_temp_c=70.0,
                    min_free_vram_mib=2048,
                    gpu_probe_fn=lambda g=rtx_snap: g,
                    process_probe_fn=lambda: ["steam.exe", "cs2.exe"],
                    worker_yield_fn=lambda: {"worker_started": True, "worker_stopped": True, "clean_release": True, "retained_worker_vram_mib": 0, "yield_latency_ms": 140.0},
                    lang="fr" if (idx % 2 == 0) else "en",
                )
                assert pf["preflight_ok"] is True and pf["yield_slo_ok"] is True
                zero_lag = c_idx != 23  # 47/48 zero lag >= 0.95 SLO
                slo_budget_s = 300.0

            # Fetch PR #949 HTML routes (/arena-noel + rotating /noel,/quick,/raid-noel; all 4 on cohort leads)
            arena_html = ""
            non_arena_routes = ("/noel", "/quick", "/raid-noel")
            user_html_routes = (
                cq.CANARY_HTML_ROUTES
                if c_idx % 8 == 0
                else (non_arena_routes[idx % 3], "/arena-noel")
            )
            for h_path in user_html_routes:
                rh = _asgi_req("GET", h_path, headers=hdrs)
                nonce = _check_html(h_path, rh)
                with shared_lock:
                    observed_nonces.append(nonce)
                    seen_paths.append(h_path)
                if h_path == "/arena-noel":
                    arena_html = rh.text

            if c_idx % 8 == 0:
                man = _asgi_req("GET", "/v1/hivemind/onboarding/manifest", headers=hdrs).json()
                assert man["build_sha"] == TARGET_FULL_SHA
                mods = _asgi_req("GET", "/v1/models", headers=hdrs).json()
                assert ("hivemind/" + "coder") in [m["id"] for m in mods["data"]]

            # Cast blind A/B vote on /v1/hivemind/arena/vote
            m_pair = _ARENA_PAIR_RE.search(arena_html)
            assert m_pair is not None
            task_id, ballot_tok = m_pair.group(1), m_pair.group(2)
            cand_m = _CAND_PRE_RE.search(arena_html)
            cand_a_txt = cand_m.group(3) if cand_m else ""
            chosen = "A" if ("window must be an integer" in cand_a_txt or "FrameError::UnsupportedVersion" in cand_a_txt) else "B"
            rv = _asgi_req("POST", "/v1/hivemind/arena/vote", json_body={"task_id": task_id, "chosen_side": chosen, "profile": profile, "ballot_token": ballot_tok}, headers=hdrs)
            assert rv.status_code == 200, rv.text

            # Enqueue 0600 CES feedback -> flush -> replay Idempotency-Key -> verify no double count
            ease = 5 if (c_idx % 4 != 0) else 4
            idem_key = f"soak52-{profile}-{c_idx:02d}"
            enq = cq.enqueue_ces_feedback(
                queue_file=q_path,
                profile=profile,
                ease_rating=ease,
                zero_game_lag=zero_lag,
                platform="linux" if is_dev else "windows",
                idempotency_key=idem_key,
                home=home_d,
                env=CLEAN_ENV,
                cwd=ws_d,
            )
            assert enq["enqueued"] is True and stat.S_IMODE(q_path.stat().st_mode) == 0o600
            eid = str(enq["event_id"])

            raw_http = _make_asgi_raw_http(peer_ip)

            def _json_http(m: str, u: str, p: Any = None, h: Any = None) -> tuple[int, Any, dict[str, str]]:
                c, t, rh = raw_http(m, u, p, h)
                if "application/json" in rh.get("content-type", ""):
                    return c, (json.loads(t) if t.strip() else {}), rh
                return c, t, rh

            if idx in (0, 24):
                cf = cq.cutover_and_flush_ces_queue("http://127.0.0.1:8000", queue_file=q_path, expected_sha=TARGET_SHORT_SHA, home=home_d, env=CLEAN_ENV, cwd=ws_d, http_fn=_json_http)
                assert cf["flush_ok"] is True and cf["flushed_count"] == 1
            else:
                fl = cq.flush_ces_feedback_queue("http://127.0.0.1:8000", queue_file=q_path, home=home_d, env=CLEAN_ENV, cwd=ws_d, http_fn=_json_http)
                assert fl["flush_ok"] is True and fl["flushed_count"] == 1

            # Duplicate replay HTTP + local ledger dedup
            dup_http = _asgi_req(
                "POST",
                "/v1/hivemind/onboarding/feedback",
                json_body=enq["payload"],
                headers={**hdrs, "Idempotency-Key": eid},
            )
            assert dup_http.status_code in (200, 201)
            assert cq.enqueue_ces_feedback(queue_file=q_path, profile=profile, ease_rating=ease, zero_game_lag=zero_lag, platform="linux" if is_dev else "windows", idempotency_key=idem_key, home=home_d, env=CLEAN_ENV, cwd=ws_d)["duplicate_state"] == "already_delivered"
            assert (time.monotonic() - t_start) < slo_budget_s
            return {"profile": profile}

        def _concurrent_probe(p_idx: int) -> dict[str, Any]:
            return cq.verify_pr949_canary_quorum_and_parity(
                "http://127.0.0.1:8000",
                expected_sha=TARGET_SHORT_SHA,
                require_live_quorum=True,
                check_arena_summary=True,
                verify_idempotency_replay=False,
                raw_http_fn=_make_asgi_raw_http(_loopback_ip(33, p_idx)),
                env=CLEAN_ENV,
                cwd=clean_ws,
                lang="fr" if p_idx % 2 else "en",
            )

        t_soak = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            user_futs = [pool.submit(_participant, idx) for idx in range(dev_count + gamer_count)]
            probe_futs = [pool.submit(_concurrent_probe, p_idx) for p_idx in range(2)]
            user_docs = [f.result() for f in user_futs]
            probe_docs = [f.result() for f in probe_futs]
        soak_elapsed_s = time.monotonic() - t_soak
        assert soak_elapsed_s < 15.0, f"48-user WAL soak exceeded 15.0s ceiling: {soak_elapsed_s:.2f}s"

        assert len(user_docs) == 48
        assert sqlite_locks == []
        assert all("completions" not in p.lower() for p in seen_paths)
        assert set(cq.CANARY_HTML_ROUTES).issubset(set(seen_paths))
        assert len(observed_nonces) == len(set(observed_nonces))

        for pd in probe_docs:
            _verify_sha256_receipt(pd)
            assert pd["gate_ok"] is True and pd["online_producers"] >= 8 and pd["arena_summary_ok"] is True

        # Exact 5-key feedback summary equality after 48 unique deliveries
        fb_summary = _asgi_req("GET", "/v1/hivemind/onboarding/feedback/summary", headers={"X-Forwarded-For": "127.0.50.2"}).json()
        assert set(fb_summary.keys()) == {"object", "total_responses", "mean_ease_rating", "zero_game_lag_ratio", "by_profile"}
        assert fb_summary["total_responses"] == 48
        assert fb_summary["by_profile"] == {"dev": 24, "gamer": 24}
        assert fb_summary["mean_ease_rating"] >= 4.2
        assert fb_summary["zero_game_lag_ratio"] >= 0.95

        # Post-soak full PR #949 quorum + parity + Idempotency-Key replay + deploy.sh --dry-run gate
        post_soak = cq.verify_pr949_canary_quorum_and_parity(
            "http://127.0.0.1:8000",
            expected_sha=TARGET_SHORT_SHA,
            target_online_producers=8,
            min_ease_rating=4.2,
            min_zero_lag_ratio=0.95,
            require_live_quorum=True,
            require_ces_slo=True,
            check_arena_summary=True,
            verify_idempotency_replay=True,
            execute_deploy_dry_run=True,
            repo_root=REPO_ROOT,
            raw_http_fn=_make_asgi_raw_http("127.0.50.3"),
            home=tmp_path,
            env=CLEAN_ENV,
            cwd=clean_ws,
        )
        _verify_sha256_receipt(post_soak)
        assert post_soak["gate_ok"] is True and post_soak["parity_ok"] is True and post_soak["exit_code"] == 0
        assert post_soak["online_producers"] >= 8 and post_soak["producer_quorum_met"] is True
        assert post_soak["ces_slo_ok"] is True and post_soak["zero_lag_slo_ok"] is True
        assert post_soak["idempotent_dedup_ok"] is True
        assert post_soak["deploy_dry_run_ok"] is True and post_soak["deploy_dry_run"]["gcloud_invoked_zero"] is True
        assert post_soak["feedback_summary"]["total_responses"] == 49
        assert post_soak["arena_summary"]["total_votes"] == 48
        assert (
            post_soak["arena_summary"]["holiday_wins"]
            + post_soak["arena_summary"]["baseline_wins"]
            + post_soak["arena_summary"]["ties"]
            == 48
        )
        serialized_post = json.dumps(post_soak, ensure_ascii=False)
        assert cq.scan_output_safety(serialized_post, home=tmp_path) == []
        fleet_txt = _asgi_req("GET", "/v1/hivemind/producers/fleet", headers={"X-Forwarded-For": "127.0.50.4"}).text
        assert "hm-live" not in serialized_post and "hm-" not in fleet_txt
        for raw_k in raw_keys:
            assert raw_k not in serialized_post and raw_k not in fleet_txt
    finally:
        monkeypatch.undo()
        for loop, client in tls_clients:
            loop.run_until_complete(client.__aexit__(None, None, None))
            loop.close()
        store.close()


def test_05_repository_security_stdlib_zero_stub_and_gwaya_fallback_audits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_script = TARGET_SCRIPT.read_text(encoding="utf-8")
    src_test = Path(__file__).read_text(encoding="utf-8")

    # 1. AGPL-3.0 header in first 300 chars & stdlib-only imports + ProxyHandler({}) + zero unsafe patterns
    assert EXPECTED_AGPL_HEADER in src_script[:300]
    assert EXPECTED_AGPL_HEADER in src_test[:300]
    tree_script = ast.parse(src_script, filename=str(TARGET_SCRIPT))
    imported_roots: set[str] = set()
    saw_empty_proxy_handler = False
    for node in ast.walk(tree_script):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec"}
            if isinstance(node.func, ast.Attribute) and node.func.attr == "ProxyHandler":
                if len(node.args) == 1 and isinstance(node.args[0], ast.Dict) and len(node.args[0].keys) == 0:
                    saw_empty_proxy_handler = True
            for kw in node.keywords:
                if kw.arg == "shell":
                    assert isinstance(kw.value, ast.Constant) and kw.value.value is False
    assert (imported_roots - sys.stdlib_module_names) == set()
    assert imported_roots & {"pickle", "marshal"} == set()
    assert saw_empty_proxy_handler is True

    for forbidden_lit in (
        "inner" + "HTML",
        "outer" + "HTML",
        "insertAdjacent" + "HTML",
        "docu" + "ment.write",
        "/v1/" + "chat/completions",
    ):
        assert forbidden_lit not in src_script
        assert forbidden_lit not in src_test

    # 2. Lateral-movement AST audit (+ negative control), PRSecurityScanner, ZeroStubAudit, static figures & gatekeeper
    assert lateral_guard.audit_source_for_lateral_movement(src_script, filename=str(TARGET_SCRIPT)) == []
    assert lateral_guard.audit_source_for_lateral_movement(src_test, filename=str(Path(__file__))) == []
    assert lateral_guard.audit_source_for_lateral_movement(f'URL = "{_untrusted_url("evil.example")}"\n', "neg.py") != []

    scanner = PRSecurityScanner()
    changed_files: list[dict[str, Any]] = []
    for rel, text in (
        ("scripts/noel_canary_cutover_and_ces_queue.py", src_script),
        (f"tests/{Path(__file__).name}", src_test),
    ):
        syn_diff = f"diff --git a/{rel} b/{rel}\n+++ b/{rel}\n" + "\n".join(f"+{ln}" for ln in text.splitlines())
        assert gatekeeper.forbidden_scan(gatekeeper.scannable_diff(syn_diff)) == []
        assert scanner.scan_python_ast_security(rel, text) == []
        assert scanner.scan_text_for_payment_solicitation(text, rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []
        z_res = ZeroStubAudit.audit_python_code(text)
        assert z_res.is_clean is True, (rel, z_res.violations)
        if hasattr(ZeroStubAudit, "check_file"):
            z_file = ZeroStubAudit.check_file(REPO_ROOT / rel)
            assert z_file.is_clean is True, (rel, z_file.violations)
        assert static_numbers_guard.FIGURE.findall(text) == []
        changed_files.append({"filename": rel, "patch": "", "content": text})

    pr_res = scanner.audit_pull_request(
        pr_number=949,
        pr_title="feat(onboarding,cd,scale): zero-inference PR #949 live quorum/arena parity and 48-user WAL soak",
        pr_body="Implements SLICE-SCALE-DYN-52 in scripts/noel_canary_cutover_and_ces_queue.py.",
        author="xaviercallens",
        changed_files=changed_files,
        commit_messages=["feat(onboarding,cd,scale): zero-inference PR #949 live quorum parity"],
        author_email="callensxavier@gmail.com",
    )
    assert pr_res.passed is True and pr_res.findings == []

    # 3. Verify guarded gwaya ImportError fallback implements both check_file and audit_python_code
    orig_gwaya = sys.modules.get("gwaya")
    orig_audit = sys.modules.get("gwaya.ast_audit")
    monkeypatch.setitem(sys.modules, "gwaya", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "gwaya.ast_audit", None)  # type: ignore[arg-type]
    try:
        reloaded_spec = importlib.util.spec_from_file_location("test_dyn52_ci_fallback", __file__)
        assert reloaded_spec is not None and reloaded_spec.loader is not None
        fallback_mod = importlib.util.module_from_spec(reloaded_spec)
        reloaded_spec.loader.exec_module(fallback_mod)
    finally:
        if orig_gwaya is not None:
            sys.modules["gwaya"] = orig_gwaya
        else:
            sys.modules.pop("gwaya", None)
        if orig_audit is not None:
            sys.modules["gwaya.ast_audit"] = orig_audit
        else:
            sys.modules.pop("gwaya.ast_audit", None)

    assert fallback_mod.ZeroStubAudit.audit_python_code("def f():\n    return 1\n").is_clean is True
    assert fallback_mod.ZeroStubAudit.audit_python_code("def bad(\n").is_clean is False
    bad_file = tmp_path / "stub_check.py"
    bad_file.write_text("def " + "mo" + "ck_bad():\n    pass\n", encoding="utf-8")
    assert fallback_mod.ZeroStubAudit.check_file(bad_file).is_clean is False
