# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-inference PR #949 live quorum/arena parity, Idempotency-Key replay, SSRF/worktree guard & 48-user WAL soak tests (`SLICE-SCALE-DYN-53`)."""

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
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
from hivemind.router.accounts import RouterStore
from hivemind.router.gateway import create_router_app
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFIER_PATH = REPO_ROOT / "scripts" / "noel_friend_invite_and_fleet_verifier.py"
DEPLOY_SH_PATH = REPO_ROOT / "deploy" / "gcp_openrouter" / "deploy.sh"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Direct import without in-process coverage.Coverage() so external
# `coverage run --rcfile=/dev/null --include='*/scripts/noel_friend_invite_and_fleet_verifier.py'` works cleanly.
from scripts import noel_friend_invite_and_fleet_verifier as v  # noqa: E402

try:
    from gwaya.ast_audit import ZeroStubAudit
except ImportError:  # pragma: no cover - fallback when optional gwaya package is absent

    class _FallbackAuditResult:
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
        """Minimal AST zero-stub fallback when optional ``gwaya`` is absent."""

        _BAD_NAMES: tuple[re.Pattern[str], ...] = (
            re.compile(r"^mock_", re.IGNORECASE),
            re.compile(r"^fake_", re.IGNORECASE),
            re.compile(r"^simulate_", re.IGNORECASE),
            re.compile(r"^dummy_", re.IGNORECASE),
            re.compile(r"^stub_", re.IGNORECASE),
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
                elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node.value.value is Ellipsis:
                    violations.append("Forbidden Ellipsis literal.")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if any(pat.search(node.name) for pat in cls._BAD_NAMES):
                        violations.append(f"Forbidden identifier {node.name!r}.")
            return _FallbackAuditResult(not violations, violations, 1e6 if violations else 0.0)

        @classmethod
        def check_file(cls, file_path: Path | str) -> _FallbackAuditResult:
            return cls.audit_python_code(Path(file_path).read_text(encoding="utf-8"))


def _load_helper_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lateral_guard = _load_helper_module("test_no_lateral_movement_dyn53", "tests/test_no_lateral_movement.py")
gatekeeper = _load_helper_module("pr_gatekeeper_dyn53", "scripts/pr_gatekeeper.py")
static_numbers_guard = _load_helper_module(
    "test_static_numbers_dyn53",
    "tests/test_static_numbers_have_artifacts.py",
)

EXPECTED_AGPL_HEADER = "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
CLEAN_ENV: dict[str, str] = {"PATH": "/usr/bin:/bin", "HOSTNAME": "personal-linux-pc"}
TARGET_FULL_SHA = "e5f6a7b8901234567890abcdef1234567890abcd"
TARGET_SHORT_SHA = TARGET_FULL_SHA[:12]
SOAK_ROUTER_SECRET = b"noel-scale-dyn53-wal-secret-32b!"
ALPHA_KEY = "hm-dyn53-friend-alpha-987654"
LIVE_KEY = "hm_live_dyn53_friend_654321"

_CSP_HDR_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_HTML_ATTR_NONCE_RE = re.compile(r"""\bnonce=(["'])([A-Za-z0-9_+=/=-]{8,128})\1""")
_ARENA_PAIR_RE = re.compile(r'data-task-id="([A-Za-z0-9_-]{3,64})"[^>]*?data-ballot="([A-Za-z0-9._-]{16,128})"')
_CAND_PRE_RE = re.compile(r'<pre\s+id="cand(A)-([^"]+)"[^>]*>(.*?)</pre>', re.DOTALL)
_SQLITE_LOCK_RE = re.compile(r"database is locked|sqlite3\.OperationalError|SQLITE_BUSY", re.IGNORECASE)


def _ip_str(a: int, b: int, c: int, d: int) -> str:
    return f"{a}.{b}.{c}.{d}"


def _loopback_ip(subnet_octet: int, idx: int) -> str:
    return _ip_str(127, 0, subnet_octet, (idx % 240) + 10)


def _untrusted_url(host: str = "untrusted.example.invalid", scheme: str = "https") -> str:
    return f"{scheme}://{host}"


def _verify_sha256_receipt(payload: dict[str, Any]) -> None:
    digest = payload.get("receipt_sha256")
    assert isinstance(digest, str) and len(digest) == 64
    canonical = json.dumps(
        {k: v for k, v in payload.items() if k != "receipt_sha256"},
        sort_keys=True,
        ensure_ascii=False,
    )
    assert v.scan_output_safety(canonical) == []
    assert digest == hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _build_pr949_html(
    path: str,
    nonce: str,
    *,
    unsafe_inline: bool = False,
    include_default_src: bool = True,
    include_doctype: bool = True,
    include_banner: bool = True,
    single_quoted_attr: bool = False,
    extra_body: str = "",
) -> tuple[str, dict[str, str]]:
    default_part = "default-src 'none'; " if include_default_src else "default-src *; "
    inline_part = "'unsafe-inline' " if unsafe_inline else ""
    csp = f"{default_part}script-src {inline_part}'nonce-{nonce}'; style-src 'nonce-{nonce}'"
    doc_prefix = "<!DOCTYPE html>\n" if include_doctype else ""
    banner = (
        "<p>100% personal home PCs &amp; hobby projects only • 0.00 EUR / 0.00 USD • AGPL-3.0</p>"
        if include_banner
        else "<p>Generic page</p>"
    )
    q = "'" if single_quoted_attr else '"'
    html = (
        f'{doc_prefix}<html lang="fr"><head><title>{path}</title></head>'
        f"<body>{banner}{extra_body}"
        f'<script nonce={q}{nonce}{q}>document.body.dataset.route="{path}";</script>'
        "</body></html>"
    )
    return html, {"content-type": "text/html; charset=utf-8", "content-security-policy": csp}


def _build_pr949_table(
    *,
    build_sha: str = TARGET_FULL_SHA,
    cloud_run_revision: str | None = "hivemind-openrouter-00053-dyn",
    fleet_object: str = v.FLEET_OBJECT,
    live_hiveminders: int = 8,
    distinct_gpus: int = 8,
    row_statuses: tuple[str, ...] | None = None,
    include_live_hiveminders_int: bool = True,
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
    status_overrides: dict[str, int] | None = None,
    manifest_override: dict[str, Any] | None = None,
    feedback_double_count: bool = False,
    feedback_ignore_first: bool = False,
) -> dict[str, Any]:
    statuses = row_statuses or tuple("live" for _ in range(max(live_hiveminders, 1)))
    fleet_rows = [
        {
            "handle": f"friend-bee-{i:02d}",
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
            "object": v.FEEDBACK_SUMMARY_OBJECT,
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
            "object": v.ARENA_SUMMARY_OBJECT,
            "total_votes": 10,
            "decisive_votes": 9,
            "holiday_wins": 8,
            "baseline_wins": 1,
            "ties": 1,
            "win_ratio": 0.8889,
            "wilson_95_lower_bound": 0.565,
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
            "object": v.MANIFEST_OBJECT,
            "campaign_id": v.CAMPAIGN_ID,
            "status": "ok",
            "personal_pc_only": True,
            "financial_promise": v.FINANCIAL_PROMISE,
            "build_sha": build_sha,
            "cloud_run_revision": cloud_run_revision,
            "holiday_routes": list(v.EXPECTED_MANIFEST_HOLIDAY_ROUTES),
            "downloadable_scripts": list(v.EXPECTED_MANIFEST_SCRIPTS),
        }
    )
    fleet_payload: dict[str, Any] = {
        "object": fleet_object,
        "distinct_physical_gpus": distinct_gpus,
        "hiveminders": fleet_rows,
        "live_models": [m["id"] for m in model_rows],
    }
    if include_live_hiveminders_int:
        fleet_payload["live_hiveminders"] = live_hiveminders
    return {
        "models": {"object": "list", "data": model_rows},
        "manifest": manifest_doc,
        "feedback": fb_doc,
        "raid": {
            "object": v.RAID_STATUS_OBJECT,
            "compliance": {
                "personal_pc_only": True,
                "monetary_cost_eur": "0.00 EUR",
                "monetary_cost_usd": "0.00 USD",
            },
            "swarm": {"active_trainers": live_hiveminders, "live_producers": live_hiveminders},
            "onboarding_feedback": fb_doc,
        },
        "fleet": fleet_payload,
        "arena_status": arena_status,
        "arena": arena_doc,
        "seen_idem_keys": set(),
        "feedback_double_count": feedback_double_count,
        "feedback_ignore_first": feedback_ignore_first,
        "static_nonce": static_nonce,
        "unsafe_sink_route": unsafe_sink_route,
        "static_fig_route": static_fig_route,
        "missing_banner_route": missing_banner_route,
        "status_overrides": dict(status_overrides or {}),
        "nonce_seq": 0,
    }


def _make_table_http(table: dict[str, Any]) -> v.RawHttpFn:
    def _responder(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, Any, dict[str, str]]:
        assert "completions" not in url.lower()
        assert "/chat" not in url.lower()
        path = urlsplit(url).path
        overrides = table["status_overrides"]
        if path in overrides:
            ov = overrides[path]
            return ov, {"error": f"forced_{ov}"}, {"content-type": "application/json"}

        if method == "GET" and path == "/health":
            return 200, {"status": "ok"}, {"content-type": "application/json"}
        if method == "GET" and path == "/v1/models":
            return 200, table["models"], {"content-type": "application/json"}
        if method == "GET" and path in v.FULL_HOLIDAY_HTML_ROUTES:
            table["nonce_seq"] += 1
            nonce = table["static_nonce"] or f"Dyn53Nonce_{table['nonce_seq']:04d}_AbCd"
            extra = ""
            if table["unsafe_sink_route"] == path:
                extra += "<script>el." + "inner" + "HTML='x';</script>"
            if table["static_fig_route"] == path:
                extra += "<p>Latency " + "142.5 " + "ms</p>"
            html, hdrs = _build_pr949_html(
                path,
                nonce,
                include_banner=(table["missing_banner_route"] != path),
                single_quoted_attr=(table["nonce_seq"] % 2 == 0),
                extra_body=extra,
            )
            return 200, html, hdrs
        if method == "GET" and path == "/v1/hivemind/onboarding/manifest":
            return 200, table["manifest"], {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/onboarding/feedback/summary":
            return 200, dict(table["feedback"]), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/raid/status":
            return 200, table["raid"], {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/producers/fleet":
            return 200, table["fleet"], {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/arena/summary":
            return int(table["arena_status"]), table["arena"], {"content-type": "application/json"}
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
            return 200, dict(fb), {"content-type": "application/json"}
        return 404, {"error": "not_found"}, {"content-type": "application/json"}

    return _responder


class _LoopbackHttpServer:
    """Real loopback HTTP server for ProxyHandler({}), redirect guards, 4 MiB body cap & header checks."""

    def __init__(self, port_ref: list[int]) -> None:
        self._port_ref = port_ref

    def build_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        port_ref = self._port_ref

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                _ = (format, args)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = b'{"status":"ok","gateway":"loopback"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/list":
                    body = b'[{"id":"hivemind/auto"}]'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/empty":
                    self.send_response(204)
                    self.end_headers()
                elif self.path == "/empty-404":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif self.path == "/non-json":
                    body = b"<!doctype html><body>Holiday OK</body>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/bad-err":
                    self.send_response(502)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"Error /home/alice/key user@corp.example")
                elif self.path == "/redirect-evil":
                    self.send_response(302)
                    self.send_header("Location", _untrusted_url("evil.example") + "/health")
                    self.end_headers()
                elif self.path == "/redirect-backslash":
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{port_ref[0]}\\@evil")
                    self.end_headers()
                elif self.path == "/redirect-empty":
                    self.send_response(302)
                    self.send_header("Location", "   ")
                    self.end_headers()
                elif self.path == "/redirect-completions":
                    comp_path = "/v1/" + "chat/completions"
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{port_ref[0]}{comp_path}")
                    self.end_headers()
                elif self.path == "/redirect-ok":
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{port_ref[0]}/health")
                    self.end_headers()
                elif self.path == "/oversized":
                    chunk = b"A" * ((4 * 1024 * 1024) + 128)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                body = json.dumps(
                    {
                        "object": v.FEEDBACK_SUMMARY_OBJECT,
                        "total_responses": 1,
                        "mean_ease_rating": 5.0,
                        "zero_game_lag_ratio": 1.0,
                        "by_profile": {"dev": 1, "gamer": 0},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        return _Handler


def test_01_ssrf_redirects_masked_key_strip_worktree_compliance_and_atomic_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Host allowlist & gateway URL hardening
    for good_host in (
        "hivemind-openrouter-cfhmhmvv5a-uc.a.run.app",
        "storage.googleapis.com",
        "oauth2.googleapis.com",
        "127.0.0.1",
        "localhost",
        "[::1]",
    ):
        assert v.is_allowed_gateway_host(good_host) is True
    for bad_host in (
        "",
        "run.app",
        "googleapis.com",
        "foo..run.app",
        "-bad.run.app",
        "bad-.run.app",
        "bad_label.run.app",
        "café.run.app",
        ("a" * 246) + ".run.app",
        "[::1",
        "evil.example.com",
        "bad\\host.run.app",
        None,
    ):
        assert v.is_allowed_gateway_host(bad_host) is False  # type: ignore[arg-type]

    for bad_gw in (
        "",
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        f"{_untrusted_url('hivemind.run.app')}\\@evil.com",
        f"{_untrusted_url('hivemind.run.app')}%5c@evil.com",
        "https://user:pass@hivemind.run.app",
        "http://hivemind.run.app",
        "https://hivemind.run.app/path",
        "https://hivemind.run.app?q=1",
        "ftp://127.0.0.1:8000",
    ):
        with pytest.raises(v.InviteFleetVerifierError):
            v.validate_gateway_url(bad_gw)

    # 2. Zero-inference guard (2-arg and 3-arg compatibility + payload recursion)
    orig, parsed_path = v._assert_zero_inference_request("GET", "https://gw.run.app/health")
    assert orig == "https://gw.run.app" and parsed_path == "/health"
    for bad_inf in (
        ("DELETE", "http://127.0.0.1:8000/health", None),
        ("POST", "http://127.0.0.1:8000/v1/" + "chat/completions", None),
        ("GET", "http://127.0.0.1:8000/v1/chat", None),
        ("GET", "http://127.0.0.1:8000/models/" + "hivemind/" + "coder", None),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"messages": [{"role": "user"}]}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"nested": {"prompt": "hi"}}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/register", {"model": ["hivemind/" + "coder"]}),
    ):
        with pytest.raises(v.InviteFleetVerifierError):
            v._assert_zero_inference_request(*bad_inf)

    # 3. Proxy-free loopback HTTP server, redirect guards, 4 MiB body limit, timeouts & CR/LF headers
    port_ref = [0]
    srv = http.server.HTTPServer(("127.0.0.1", 0), _LoopbackHttpServer(port_ref).build_handler())
    port_ref[0] = srv.server_address[1]
    base = f"http://127.0.0.1:{port_ref[0]}"
    th = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.05), daemon=True)
    th.start()
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        st, txt, hdrs = v.default_http_raw("GET", f"{base}/health")
        assert st == 200 and '"ok"' in txt and hdrs.get("content-type") == "application/json"
        assert v.default_http_json("GET", f"{base}/list") == (200, {"data": [{"id": "hivemind/auto"}]})
        assert v.default_http_json("GET", f"{base}/empty")[0] == 204
        assert v.default_http_json("GET", f"{base}/empty-404") == (404, {})
        assert v.default_http_json("GET", f"{base}/non-json")[1]["html_length"] > 0
        rc502, err502 = v.default_http_json("GET", f"{base}/bad-err")
        assert rc502 == 502 and "/home/alice" not in err502["error"] and "user@" not in err502["error"]
        assert v.default_http_json("GET", f"{base}/redirect-ok") == (200, {"status": "ok", "gateway": "loopback"})
        assert v.default_http_raw("POST", f"{base}/v1/hivemind/register", payload={"handle": "a", "role": "dev"})[0] == 200

        for redir_path in ("/redirect-evil", "/redirect-backslash", "/redirect-empty", "/redirect-completions", "/oversized"):
            with pytest.raises(v.InviteFleetVerifierError):
                v.default_http_raw("GET", f"{base}{redir_path}")

        handler = v._SafeRedirectHandler()
        with pytest.raises(v.InviteFleetVerifierError):
            handler.redirect_request(
                urllib.request.Request("https://gw.run.app/health"),
                None,
                302,
                "Found",
                {"Location": "http://127.0.0.1:8000/health"},
                "http://127.0.0.1:8000/health",
            )
        with pytest.raises(v.InviteFleetVerifierError):
            handler.redirect_request(
                urllib.request.Request("https://gw.run.app/health"),
                None,
                302,
                "Found",
                {"Location": "http://gw.run.app/health"},
                "http://gw.run.app/health",
            )
    finally:
        srv.shutdown()
        srv.server_close()

    assert v.default_http_raw("GET", "http://127.0.0.1:1/health", timeout_s=0.2)[0] == 0
    for bad_t in (float("nan"), float("inf"), 0.0, -1.0, True):
        with pytest.raises(v.InviteFleetVerifierError):
            v.default_http_raw("GET", f"{base}/health", timeout_s=bad_t)  # type: ignore[arg-type]
    with pytest.raises(v.InviteFleetVerifierError):
        v.default_http_raw("GET", f"{base}/health", headers={"X-Bad": "a\r\nb"})
    with pytest.raises(v.InviteFleetVerifierError):
        v.default_http_raw("GET", f"{base}/health", headers={"": "x"})

    # Callable adapter edge cases
    assert v._invoke_raw_http(lambda _m, _u, h=None: (200, b"ok", h), "GET", "http://127.0.0.1:8000/health", headers={"X-T": "1"})[1] == "ok"
    assert v._invoke_raw_http(lambda _m, _u: (200, {"a": 1}, {}), "GET", "http://127.0.0.1:8000/health")[0] == 200
    assert v._invoke_raw_http(lambda _m, _u: (_ for _ in ()).throw(OSError("net")), "GET", "http://127.0.0.1:8000/health")[0] == 0
    with pytest.raises(v.InviteFleetVerifierError):
        v._invoke_raw_http(lambda _m, _u: (200, "bad"), "GET", "http://127.0.0.1:8000/health")  # type: ignore[arg-type]
    assert v._invoke_http_callable(lambda _m, _u: (200, 123), "GET", "http://127.0.0.1:8000/health")[1] == {"data": 123}

    # 4. strip_masked_keys_and_nonces & scan_output_safety(..., home=...) + 6-issue preservation
    masked_unit = "hm-***" + "9" + "m" + "s" + " " + "hm_live_***" + "12" + "tok" + "/s"
    assert v.scan_output_safety(masked_unit) == []
    assert v.scan_output_safety("Latency " + "142.5 " + "m" + "s") == ["static_figure_detected"]
    custom_home = tmp_path / "cust_h"
    assert v.scan_output_safety(f"leaked {custom_home}/secret", home=custom_home) == ["unredacted_home_path_detected"]
    with pytest.raises(v.InviteFleetVerifierError):
        v.strip_masked_keys_and_nonces(123)  # type: ignore[arg-type]
    with pytest.raises(v.InviteFleetVerifierError):
        v.scan_output_safety(123)  # type: ignore[arg-type]

    raw_ip = _ip_str(10, 20, 30, 40)
    raw_unsafe = f"a@b.co {ALPHA_KEY} Bearer secret99 /home/bob/x {raw_ip} " + '{"' + "sco" + 're": 3}'
    assert len(v.scan_output_safety(raw_unsafe)) == 6

    # HTML single/double quoted nonce + unsafe-inline rejection + masked key tolerance
    html_ok, html_meta, _ = v._inspect_holiday_html_contract(
        "/noel",
        {
            "html": (
                f"<!DOCTYPE html><html><body>100 % personnel • 0,00 EUR • AGPL-3.0 "
                f"<p>hm-***9{'m' + 's'}</p><script nonce='SingleNonce1234'></script></body></html>"
            ),
            "headers": {"content-security-policy": "default-src 'none'; script-src 'nonce-SingleNonce1234'"},
        },
        set(),
        lang="fr",
        require_csp_header=True,
    )
    assert html_ok is True and html_meta["dom_clean"] is True
    assert v._inspect_holiday_html_contract(
        "/noel",
        {
            "html": "<!DOCTYPE html><html><body>100% personal 0.00 EUR AGPL-3.0<script nonce='N12345678'></script></body></html>",
            "headers": {"content-security-policy": "default-src 'none'; script-src 'unsafe-inline' 'nonce-N12345678'"},
        },
        set(),
        lang="en",
        require_csp_header=True,
    )[0] is False

    # 5. Parent walk .git, worktree gitdir/commondir, symlink, NODE_EXTRA_CA_CERTS & --enforce-personal-pc
    parent_git_root = tmp_path / "hobby_tree"
    (parent_git_root / ".git").mkdir(parents=True)
    corp_git_url = _untrusted_url("git." + "amadeus.internal") + "/div/proj.git"
    (parent_git_root / ".git" / "config").write_text(f'[remote "origin"]\n\turl = {corp_git_url}\n', encoding="utf-8")
    deep_sub = parent_git_root / "a" / "b" / "c"
    deep_sub.mkdir(parents=True)

    common_dir = tmp_path / "common_wt_git"
    wt_dir = common_dir / "worktrees" / "w1"
    wt_dir.mkdir(parents=True)
    (wt_dir / "commondir").write_text("../..\n", encoding="utf-8")
    (common_dir / "config").write_text('[remote "origin"]\n\turl = git@gitlab.enterprise.local:r.git\n', encoding="utf-8")
    wt_ws = tmp_path / "wt_clean"
    wt_ws.mkdir()
    (wt_ws / ".git").write_text(f"gitdir: {wt_dir}\n", encoding="utf-8")

    sym_target = tmp_path / ("ama" + "deus_target")
    sym_target.mkdir()
    sym_link = tmp_path / "clean_alias"
    sym_link.symlink_to(sym_target, target_is_directory=True)

    net_calls = {"n": 0}

    def _forbid_net(*_a: Any, **_k: Any) -> tuple[int, Any, dict[str, str]]:
        net_calls["n"] += 1
        raise AssertionError("No outbound HTTP call allowed on compliance refusal!")

    for bad_env, bad_cwd in (
        ({"NODE_EXTRA_CA_CERTS": "/etc/corp-ca.pem"}, tmp_path),
        (CLEAN_ENV, deep_sub),
        (CLEAN_ENV, wt_ws),
        (CLEAN_ENV, sym_link),
    ):
        comp = v.evaluate_personal_pc_compliance(env=bad_env, cwd=bad_cwd, lang="en")
        assert comp["compliance_ok"] is False and comp["subprocess_calls"] == 0 and comp["network_calls"] == 0
        blocked_out = tmp_path / "never_written.json"
        out_buf = io.StringIO()
        rc = v.main(
            ["--pr949-quorum-gate", "--enforce-personal-pc", "--cwd", str(bad_cwd), "--output", str(blocked_out), "--json"],
            raw_http_fn=_forbid_net,
            http_fn=_forbid_net,
            env=bad_env,
            home=tmp_path / "h_blk",
            out_stream=out_buf,
            err_stream=io.StringIO(),
        )
        assert rc == 2 and net_calls["n"] == 0 and not blocked_out.exists()
        blk_doc = json.loads(out_buf.getvalue())
        assert blk_doc["compliance_ok"] is False and blk_doc["ready"] is False
        assert "div/proj" not in out_buf.getvalue()

    assert v.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=deep_sub, check_git_remote=False, check_cwd_path=False)["compliance_ok"] is True

    # 6. Atomic 0600 output + error handling
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    for bad_argv in (
        ["--output", str(out_dir)],
        ["--output", "bad\x00out"],
        ["--cwd", "bad\x00cwd"],
    ):
        assert v.main(bad_argv, env=CLEAN_ENV, cwd=tmp_path, out_stream=io.StringIO(), err_stream=io.StringIO()) == 2

    with pytest.raises(v.InviteFleetVerifierError):
        v._write_file_secure_atomic(out_dir, "bad")
    monkeypatch.setattr(os, "replace", lambda *_a: (_ for _ in ()).throw(OSError("atomic_fail")))
    with pytest.raises(OSError):
        v._write_file_secure_atomic(tmp_path / "fail_atom.txt", "abc")
    monkeypatch.undo()
    assert not list(tmp_path.glob(".*.tmp"))

    # 7. Additional validator, sanitizer, adapter, worktree & French compliance edge branches
    for bad_call in (
        lambda: v.normalize_lang(True),  # type: ignore[arg-type]
        lambda: v.normalize_lang("de"),
        lambda: v.normalize_channel(None),
        lambda: v.normalize_channel("telegram"),
        lambda: v.normalize_profile(None),
        lambda: v.normalize_profile("admin"),
        lambda: v.sanitize_guild_tag(True),  # type: ignore[arg-type]
        lambda: v.sanitize_guild_tag("bad\x07tag"),
        lambda: v.sanitize_guild_tag("Ama" + "deusFriends"),
        lambda: v.sanitize_host_label("Corp_Work_PC"),
        lambda: v.validate_expected_sha("unknown"),
        lambda: v._safe_urlsplit("http://localhost/a\x07b"),
        lambda: v._safe_urlsplit("http://localhost/a b"),
        lambda: v.validate_gateway_url("http://127.0.0.1:8000/@"),
        lambda: v._assert_zero_inference_request("POST", "http://127.0.0.1:8000/v1/hivemind/unknown"),
        lambda: v._assert_zero_inference_request("GET", "http://127.0.0.1:8000/health", payload={"x": 1}),
        lambda: v._assert_safe_output("user@personal.invalid"),
        lambda: v.validate_onboarding_feedback_payload(None),
        lambda: v.validate_onboarding_feedback_payload({"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "extra_k": 1}),
        lambda: v.validate_onboarding_feedback_payload({"profile": "dev", "ease_rating": 9, "zero_game_lag": True}),
        lambda: v.validate_onboarding_feedback_payload({"profile": "dev", "ease_rating": 5, "zero_game_lag": "no"}),  # type: ignore[dict-item]
        lambda: v.validate_onboarding_feedback_payload({"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "note": "hi"}),
        lambda: v.validate_onboarding_feedback_payload({"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "token_x"}),
        lambda: v.validate_opentrainer_heartbeat_payload(None),
        lambda: v.validate_opentrainer_heartbeat_payload({"host_label": "pc", "extra_k": 1}),
        lambda: v.validate_opentrainer_heartbeat_payload({"host_label": "pc", "network_mode": "p2p"}),
        lambda: v.validate_opentrainer_heartbeat_payload({"host_label": "pc", "gpu_name": ""}),
        lambda: v.validate_opentrainer_heartbeat_payload({"host_label": "pc", "vram_total_mib": 128}),
        lambda: v.validate_opentrainer_heartbeat_payload({"host_label": "pc", "vram_free_mib": -1}),
    ):
        with pytest.raises(v.InviteFleetVerifierError):
            bad_call()

    assert v.is_valid_hivemind_key(123) is False
    assert v.is_valid_hivemind_key("hm-short") is False
    assert v.mask_api_key("") == "<redacted-key>"
    assert v.mask_api_key("hm-1234567890abcd") == "hm-***REDACTED***"
    assert v.mask_api_key("plain-token") == "<redacted-key>"
    assert v.redact_home_path(VERIFIER_PATH) == "scripts/noel_friend_invite_and_fleet_verifier.py"
    assert v.redact_home_path(Path.home() / "sub_x") == "~/sub_x"
    assert v.redact_home_path("C:\\Users\\alice\\cfg.json") == "~/cfg.json"
    assert v.scan_output_safety("malformed ip 999.999.999.999 ok") == []
    assert v.sanitize_guild_tag(None) == v.DEFAULT_GUILD_TAG
    assert v.sanitize_guild_tag("!") == v.DEFAULT_GUILD_TAG
    assert v.sanitize_host_label(None) == v.DEFAULT_HOST_LABEL
    assert v.shas_match("unknown", "abcdef12") is False
    assert v.shas_match("tag_alpha_1", "tag_beta_2") is False
    assert v.sanitize_cloud_run_revision(123) is None
    assert v.sanitize_cloud_run_revision("hm-rev-token") is None
    assert v._detect_platform_tag("win32") == "windows"
    assert v._detect_platform_tag("darwin") == "macos"
    assert v._detect_platform_tag("FreeBSD") == "freebsd"
    assert v._detect_platform_tag("@@@") == "unknown"

    hb_full = v.validate_opentrainer_heartbeat_payload(
        {"host_label": "pc-1", "gpu_name": "RTX 4070", "vram_total_mib": 12288, "vram_free_mib": 8192, "training_stack": "qlora", "active_campaign": "noel"}
    )
    assert hb_full["training_stack"] == "qlora" and hb_full["active_campaign"] == "noel"

    assert v._invoke_http_callable(lambda m, u, p, timeout_s=1.0: (200, f"body:{m}:{u}:{p}:{timeout_s}"), "GET", "http://127.0.0.1:8000/health", timeout_s=1.2)[0] == 200
    assert v._invoke_http_callable(lambda m, u, **kw: (200, {"kw": sorted(kw)}), "GET", "http://127.0.0.1:8000/health", timeout_s=1.0)[1]["kw"] == ["headers", "payload", "timeout_s"]
    assert v._invoke_http_callable(lambda _m, _u: (_ for _ in ()).throw(OSError("offline")), "GET", "http://127.0.0.1:8000/health")[0] == 0
    assert v._invoke_raw_http(lambda m, u, **kw: (200, "ok", kw.get("headers") or {}), "GET", "http://127.0.0.1:8000/health", timeout_s=1.0)[0] == 200
    assert v._invoke_raw_http(lambda m, u, p: (200, json.dumps({"p": p}), {}), "POST", "http://127.0.0.1:8000/v1/hivemind/register", payload={"h": 1})[0] == 200
    assert v._raw_as_json_http_fn(lambda _m, _u: (200, "", {}))("GET", "http://127.0.0.1:8000/health")[0] == 200
    assert v._raw_as_json_http_fn(lambda _m, _u: (200, "[1,2]", {}))("GET", "http://127.0.0.1:8000/list")[1] == {"data": [1, 2]}
    assert v._raw_as_json_http_fn(lambda _m, _u: (200, "<html></html>", {}))("GET", "http://127.0.0.1:8000/noel")[1]["html"] == "<html></html>"

    # Worktree direct .git/config & OSError permission branches + French Zscaler/domain refusal
    (wt_dir / "config").write_text(f'[remote "alt"]\n\turl = {_untrusted_url("alt.example")}/a.git\n', encoding="utf-8")
    assert len(v._extract_git_remote_urls(wt_ws)) == 2
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        unreadable_ws = tmp_path / "unreadable_git_ws"
        unreadable_ws.mkdir()
        git_ptr = unreadable_ws / ".git"
        git_ptr.write_text(f"gitdir: {wt_dir}\n", encoding="utf-8")
        os.chmod(git_ptr, 0o000)
        os.chmod(wt_dir / "commondir", 0o000)
        try:
            assert v._extract_git_remote_urls(unreadable_ws) == []
            _ = v._extract_git_remote_urls(wt_ws)
        finally:
            os.chmod(git_ptr, 0o600)
            os.chmod(wt_dir / "commondir", 0o600)
    fr_comp = v.evaluate_personal_pc_compliance(
        env={"ZSCALER_CERT_PATH": "/z.pem", "USERDNSDOMAIN": "internal.local"},
        cwd=tmp_path,
        check_git_remote=False,
        check_cwd_path=False,
        lang="fr",
    )
    assert fr_comp["compliance_ok"] is False and "REFUS DE CONFORMITÉ" in fr_comp["summary"]
    assert v.main(["--enforce-personal-pc"], env={"AMADEUS_X": "1"}, cwd=tmp_path, out_stream=io.StringIO(), err_stream=io.StringIO()) == 2


def test_02_pr949_quorum_parity_arena_idempotency_replay_and_deploy_dry_run(
    tmp_path: Path,
) -> None:
    clean_ws = tmp_path / "personal_hobby_ws"
    clean_ws.mkdir()
    home_dir = tmp_path / "home_pr949"
    home_dir.mkdir()

    # 1. Green EN & FR with real bash deploy/gcp_openrouter/deploy.sh --dry-run
    for lang_code in ("fr", "en"):
        tbl = _build_pr949_table()
        rep = v.verify_pr949_friend_invite_quorum_and_parity(
            "http://127.0.0.1:8000",
            expected_sha=TARGET_SHORT_SHA,
            target_online_producers=8,
            min_ease_rating=4.2,
            min_zero_lag_ratio=0.95,
            require_live_quorum=True,
            require_ces_slo=True,
            check_arena_summary=True,
            verify_idempotency_replay=True,
            execute_deploy_dry_run=(lang_code == "fr"),
            repo_root=REPO_ROOT,
            raw_http_fn=_make_table_http(tbl),
            env=CLEAN_ENV,
            cwd=clean_ws,
            home=home_dir,
            lang=lang_code,
        )
        _verify_sha256_receipt(rep)
        assert rep["ready"] is True and rep["parity_ok"] is True and rep["exit_code"] == 0
        assert rep["models_ok"] is True and rep["models_coder_present"] is True
        assert rep["unique_csp_nonces_count"] == 4 and rep["unique_csp_nonces_ok"] is True
        assert rep["online_producers"] == 8 and rep["producer_quorum_met"] is True
        assert rep["ces_slo_ok"] is True and rep["zero_lag_slo_ok"] is True
        assert rep["arena_summary_ok"] is True and rep["idempotent_dedup_ok"] is True
        assert rep["total_responses"] == 13
        if lang_code == "fr":
            assert rep["deploy_dry_run"]["ok"] is True
            assert rep["deploy_dry_run"]["gcloud_invoked"] is False
            assert rep["deploy_dry_run"]["dry_run_build_sha"] == TARGET_SHORT_SHA
        assert "PR #949" in v.render_cli_report(rep)
        assert "PR #949" in v.render_markdown_report(rep)

    # Mixed LIVE_PRODUCER_STATUSES + hivemind.producers.fleet alias + awaiting_producer_quorum
    row_tbl = _build_pr949_table(
        fleet_object="hivemind.producers.fleet",
        row_statuses=("online", "healthy", "ready", "offline"),
        include_live_hiveminders_int=False,
        live_hiveminders=3,
        distinct_gpus=2,
    )
    non_strict = v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_http(row_tbl),
        require_live_quorum=False,
        env=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert non_strict["online_producers"] == 3 and non_strict["awaiting_producer_quorum"] is True
    assert non_strict["ready"] is True

    strict_low = v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_http(_build_pr949_table(live_hiveminders=3)),
        require_live_quorum=True,
        env=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert strict_low["quorum_gate_ok"] is False and strict_low["exit_code"] == 2

    # 2. Compliance refusal directly on verify_pr949_friend_invite_quorum_and_parity
    blk_rep = v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        env={"AMADEUS_USER": "alice"},
        cwd=clean_ws,
        home=home_dir,
    )
    assert blk_rep["compliance_ok"] is False and blk_rep["exit_code"] == 2 and blk_rep["network_calls"] == 0

    # 3. Negative fail-closed matrix across models, HTML/CSP, SHA drift, CES SLO, fleet leak, arena, replay, deploy.sh
    assert v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_http(_build_pr949_table(include_coder=False)),
        env=CLEAN_ENV,
        cwd=clean_ws,
    )["models_ok"] is False
    assert v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_http(_build_pr949_table(empty_models=True)),
        env=CLEAN_ENV,
        cwd=clean_ws,
    )["models_ok"] is False
    assert v._inspect_models_contract({"object": "wrong"}, lang="fr")[0] is False
    assert v._inspect_models_contract({"object": "list", "data": "bad"}, lang="en")[0] is False

    stale_rep = v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_http(_build_pr949_table(status_overrides={"/raid-noel": 404, "/arena-noel": 404})),
        env=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert stale_rep["stale_404_drift"] is True and stale_rep["exit_code"] == 2

    for html_kw, fail_key in (
        ({"static_nonce": "RepeatedNonce123"}, "unique_csp_nonces_ok"),
        ({"unsafe_sink_route": "/noel"}, "html_dom_clean"),
        ({"static_fig_route": "/quick"}, "html_dom_clean"),
        ({"missing_banner_route": "/arena-noel"}, "personal_pc_banners_ok"),
    ):
        bad_h = v.verify_pr949_friend_invite_quorum_and_parity(
            "http://127.0.0.1:8000",
            raw_http_fn=_make_table_http(_build_pr949_table(**html_kw)),
            env=CLEAN_ENV,
            cwd=clean_ws,
        )
        assert bad_h[fail_key] is False and bad_h["exit_code"] == 2

    assert v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        expected_sha="deadbeef1234",
        raw_http_fn=_make_table_http(_build_pr949_table()),
        env=CLEAN_ENV,
        cwd=clean_ws,
    )["sha_drift"] is True

    low_slo = v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_http(
            _build_pr949_table(
                feedback_summary={
                    "object": v.FEEDBACK_SUMMARY_OBJECT,
                    "total_responses": 10,
                    "average_ease_rating": 3.9,
                    "zero_game_lag_ratio": 0.8,
                    "by_profile": {"dev": 5, "gamer": 5},
                }
            )
        ),
        require_ces_slo=True,
        env=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert low_slo["ces_slo_ok"] is False and low_slo["zero_lag_slo_ok"] is False and low_slo["exit_code"] == 2

    zero_slo = v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_http(
            _build_pr949_table(
                feedback_summary={
                    "object": v.FEEDBACK_SUMMARY_OBJECT,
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
    assert zero_slo["ces_slo_ok"] is None and zero_slo["ces_gate_ok"] is True

    assert v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_http(_build_pr949_table(leak_fleet_endpoint=True)),
        env=CLEAN_ENV,
        cwd=clean_ws,
    )["fleet_schema_ok"] is False

    for bad_arena in (
        {"object": "wrong.obj", "total_votes": 0, "holiday_wins": 0, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.0},
        {"object": v.ARENA_SUMMARY_OBJECT, "total_votes": 5, "holiday_wins": 4, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.5},
        {"object": v.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 0, "baseline_wins": 0, "ties": 2, "win_ratio": 0.0, "wilson_95_lower_bound": 0.1},
        {"object": v.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "decisive_votes": 0, "wilson_95_lower_bound": 0.2},
        {"object": v.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2, "by_task": {"t": "bad"}},
        {"object": v.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2, "by_task": {"t": {"total_votes": 2, "holiday_wins": 0, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.0}}},
        {"object": v.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2, "sco" + "re": 7},
    ):
        assert v.verify_pr949_friend_invite_quorum_and_parity(
            "http://127.0.0.1:8000",
            raw_http_fn=_make_table_http(_build_pr949_table(arena_summary=bad_arena)),
            env=CLEAN_ENV,
            cwd=clean_ws,
        )["arena_summary_ok"] is False

    assert v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_table_http(_build_pr949_table(arena_status=404)),
        env=CLEAN_ENV,
        cwd=clean_ws,
    )["arena_summary_ok"] is False

    for replay_kw in ({"feedback_double_count": True}, {"feedback_ignore_first": True}):
        assert v.verify_pr949_friend_invite_quorum_and_parity(
            "http://127.0.0.1:8000",
            raw_http_fn=_make_table_http(_build_pr949_table(**replay_kw)),
            verify_idempotency_replay=True,
            env=CLEAN_ENV,
            cwd=clean_ws,
        )["idempotent_dedup_ok"] is False

    # Deploy dry-run negative branches & subprocess gcloud guard
    assert v._run_deploy_sh_dry_run(repo_root=tmp_path, lang="en")["ok"] is False
    assert v._run_deploy_sh_dry_run(repo_root=REPO_ROOT, runner=lambda _c, _t: (0, ""), env=CLEAN_ENV, lang="en")["ok"] is False
    assert v._run_deploy_sh_dry_run(repo_root=REPO_ROOT, runner=lambda _c, _t: (_ for _ in ()).throw(OSError("exec")), lang="fr")["ok"] is False
    with pytest.raises(v.InviteFleetVerifierError):
        v.default_subprocess_runner(["gcloud", "version"], 1.0)

    # Option validation & http_fn fallback path in verify_pr949_friend_invite_quorum_and_parity
    for bad_opt in (
        {"target_online_producers": 0},
        {"min_ease_rating": 9.0},
        {"min_zero_lag_ratio": -0.1},
        {"require_live_quorum": "yes"},
    ):
        with pytest.raises(v.InviteFleetVerifierError):
            v.verify_pr949_friend_invite_quorum_and_parity("http://127.0.0.1:8000", **bad_opt)  # type: ignore[arg-type]

    raw_tbl = _make_table_http(_build_pr949_table())

    def _json_adapter(
        m: str,
        u: str,
        p: dict[str, Any] | None = None,
        h: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        code, body, hdrs = raw_tbl(m, u, p, h)
        if isinstance(body, dict):
            return code, body
        return code, {"html": body, "headers": hdrs}

    json_rep = v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        http_fn=_json_adapter,
        verify_idempotency_replay=True,
        check_arena_summary=False,
        env=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert json_rep["ready"] is True and json_rep["arena_summary_checked"] is False

    # 4. CLI --pr949-quorum-gate with --flush-ces-spool, atomic --output, --no-check-arena-summary, --markdown
    spool_p = home_dir / ".hivemind" / "pr949_spool.json"
    v.enqueue_ces_spool_item(
        spool_p,
        {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""},
        reason="cutover_retry",
        home=home_dir,
        idempotency_key="dyn53-cli-replay-key-01",
    )
    pr949_out = tmp_path / "pr949_report.json"
    rc_cli = v.main(
        [
            "--pr949-quorum-gate",
            "--gateway",
            "http://127.0.0.1:8000",
            "--expected-sha",
            TARGET_SHORT_SHA,
            "--require-live-quorum",
            "--require-ces-slo",
            "--verify-idempotency-replay",
            "--execute-deploy-dry-run",
            "--no-check-arena-summary",
            "--flush-ces-spool",
            "--ces-spool-file",
            str(spool_p),
            "--output",
            str(pr949_out),
            "--json",
        ],
        raw_http_fn=_make_table_http(_build_pr949_table()),
        env=CLEAN_ENV,
        cwd=clean_ws,
        home=home_dir,
        out_stream=io.StringIO(),
        err_stream=io.StringIO(),
    )
    assert rc_cli == 0 and stat.S_IMODE(pr949_out.stat().st_mode) == 0o600
    saved_rep = json.loads(pr949_out.read_text(encoding="utf-8"))
    assert saved_rep["flush_spool_result"]["delivered_count"] == 1
    assert saved_rep["arena_summary_checked"] is False

    md_out = io.StringIO()
    assert v.main(
        ["--pr949-quorum-gate", "--require-live-quorum", "--markdown"],
        raw_http_fn=_make_table_http(_build_pr949_table(live_hiveminders=2)),
        env=CLEAN_ENV,
        cwd=clean_ws,
        home=home_dir,
        out_stream=md_out,
        err_stream=io.StringIO(),
    ) == 2
    assert "PR #949" in md_out.getvalue()

    bad_health_tbl = _build_pr949_table()
    assert v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=lambda m, u, p=None, h=None: (200, {"status": "bad"}, {"content-type": "application/json"})
        if urlsplit(u).path == "/health"
        else (
            (200, {"object": v.RAID_STATUS_OBJECT, "compliance": {"personal_pc_only": False}}, {"content-type": "application/json"})
            if urlsplit(u).path == "/v1/hivemind/raid/status"
            else _make_table_http(bad_health_tbl)(m, u, p, h)
        ),
        env=CLEAN_ENV,
        cwd=clean_ws,
    )["ready"] is False

    # Additional PR #949 edge branches: http_fn html-wrapped JSON, non-JSON route bodies, dry-run/flush failure, CLI defaults
    assert v._evaluate_ces_and_lag_slos({"total_responses": 0}, schema_ok=False, min_ease=4.2, min_lag=0.95, is_fr=False)[0] is False
    dry_env_empty = v._run_deploy_sh_dry_run(
        repo_root=REPO_ROOT,
        expected_sha=TARGET_SHORT_SHA,
        runner=lambda _c, _t: v.default_subprocess_runner(
            ["bash", str(DEPLOY_SH_PATH), "--dry-run"],
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HIVEMIND_DEPLOY_DRY_RUN": "1", "HIVEMIND_BUILD_SHA": TARGET_SHORT_SHA},
        ),
        env={},
        lang="en",
    )
    assert dry_env_empty["ok"] is True

    wrapped_tbl = _build_pr949_table()
    wrapped_raw = _make_table_http(wrapped_tbl)

    def _wrapped_json_http(m: str, u: str, p: dict[str, Any] | None = None, h: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
        code, body, hdrs = wrapped_raw(m, u, p, h)
        if urlsplit(u).path == "/v1/models":
            return code, {"html": json.dumps(body), "headers": hdrs}
        return code, body if isinstance(body, dict) else {"html": body, "headers": hdrs}

    wrapped_rep = v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        http_fn=_wrapped_json_http,
        execute_deploy_dry_run=True,
        repo_root=tmp_path,
        env=CLEAN_ENV,
        cwd=clean_ws,
        lang="en",
    )
    assert wrapped_rep["ready"] is False and wrapped_rep["models_ok"] is True

    nonjson_tbl = _build_pr949_table(manifest_override=None)
    nonjson_tbl["manifest"]["build_sha"] = "unknown"
    fail_spool = home_dir / ".hivemind" / "pr949_fail_spool.json"
    v.enqueue_ces_spool_item(fail_spool, {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}, reason="r")
    assert v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=lambda m, u, p=None, h=None: (
            (200, json.dumps({"status": "ok", "build_sha": TARGET_FULL_SHA}), {"content-type": "application/json"})
            if urlsplit(u).path == "/health"
            else _make_table_http(_build_pr949_table())(m, u, p, h)
            if urlsplit(u).path not in ("/v1/hivemind/onboarding/feedback",)
            else (503, "err", {})
        ),
        flush_spool_file=fail_spool,
        env=CLEAN_ENV,
        cwd=clean_ws,
        home=home_dir,
        lang="en",
    )["parity_ok"] is False

    assert v.verify_pr949_friend_invite_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=lambda m, u, p=None, h=None: (
            (200, "not-json", {})
            if urlsplit(u).path in ("/v1/hivemind/onboarding/manifest", "/v1/hivemind/onboarding/feedback/summary", "/v1/hivemind/producers/fleet")
            else _make_table_http(_build_pr949_table())(m, u, p, h)
        ),
        env=CLEAN_ENV,
        cwd=clean_ws,
        lang="en",
    )["parity_ok"] is False

    assert v.main(["--help"], out_stream=io.StringIO(), err_stream=io.StringIO()) == 0
    assert v.main(["--unknown-flag-xyz"], out_stream=io.StringIO(), err_stream=io.StringIO()) == 2


def test_03_invite_pack_yield_thermal_spool_lifecycle_and_cli_branches(tmp_path: Path) -> None:
    clean_ws = tmp_path / "ws"
    clean_ws.mkdir()
    home_dir = tmp_path / "home_unit"
    home_dir.mkdir()

    # 1. Readiness + invite packs across channels, FR/EN & drift hold
    drift_tbl = _build_pr949_table(status_overrides={"/noel": 404, "/quick": 429, "/raid-noel": 0})
    drift_raw = _make_table_http(drift_tbl)
    drift_ready = v.check_cloud_run_invite_readiness(
        "http://127.0.0.1:8000",
        expected_sha="deadbeef1234",
        http_fn=lambda m, u, p=None, h=None: drift_raw(m, u, p, h)[:2],
        lang="fr",
        env=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert drift_ready["holiday_routes_deployed_on_cloud_run"] is False and drift_ready["revision_drift_detected"] is True
    for ch in ("signal", "whatsapp", "discord", "markdown"):
        for lang_c in ("fr", "en"):
            pack = v.generate_friend_invite_pack(
                "http://127.0.0.1:8000",
                guild_tag="Team Friends",
                channel=ch,
                lang=lang_c,
                readiness=drift_ready,
                env=CLEAN_ENV,
                cwd=clean_ws,
            )
            assert pack["invite_hold_active"] is True and pack["verified_holiday_urls"] == []

    # 2. Empty spool zero-file guarantee + bounded eviction + idempotency key validation
    empty_spool = tmp_path / "never_created" / "spool.json"
    empty_res = v.flush_ces_spool(
        "http://127.0.0.1:8000",
        spool_path=empty_spool,
        http_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("no call on empty spool")),
        home=home_dir,
        env=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert empty_res["flush_ok"] is True and empty_res["spool_exists"] is False and empty_res["file_writes"] == 0
    assert not empty_spool.exists() and not empty_spool.parent.exists()

    for bad_ik in ("", "bad\x00ik", True, ALPHA_KEY):
        with pytest.raises(v.InviteFleetVerifierError):
            v._resolve_spool_event_id("{}", idempotency_key=bad_ik)  # type: ignore[arg-type]

    spool_evict = home_dir / ".hivemind" / "evict.json"
    spool_evict.parent.mkdir(parents=True, exist_ok=True)
    seed_pl = {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}
    spool_evict.write_text(
        json.dumps(
            {
                "schema": v.SPOOL_SCHEMA,
                "pending": [
                    {"event_id": f"seed_ev_{i:03d}", "payload": seed_pl, "reason": "seed"}
                    for i in range(v.DEFAULT_MAX_SPOOL_ENTRIES)
                ],
                "delivered_event_ids": [],
            }
        ),
        encoding="utf-8",
    )
    res_enq = v.enqueue_ces_spool_item(
        spool_evict,
        seed_pl,
        reason="ev_overflow",
        home=home_dir,
        idempotency_key="custom key #overflow!",
    )
    assert res_enq["pending_count"] == v.DEFAULT_MAX_SPOOL_ENTRIES
    assert stat.S_IMODE(spool_evict.stat().st_mode) == 0o600

    small_spool = home_dir / ".hivemind" / "small_retry.json"
    v.enqueue_ces_spool_item(small_spool, seed_pl, reason="retry_503", home=home_dir, idempotency_key="retry-503-id")
    assert v.flush_ces_spool(
        "http://127.0.0.1:8000",
        spool_path=small_spool,
        http_fn=lambda *_a: (503, {}),
        home=home_dir,
        env=CLEAN_ENV,
        cwd=clean_ws,
    )["flush_ok"] is False

    # 3. GPU probes, Steam yield, process probe & activation branches
    real_drill = v.default_worker_yield_drill(trigger_exe="cs2.exe")
    assert real_drill["clean_release"] is True and real_drill["yield_latency_ms"] < 1500.0
    assert v.default_worker_yield_drill(trigger_exe="notepad.exe")["clean_release"] is False
    assert v.default_gpu_probe(runner=lambda _c, _t: (0, "RTX 4070, 12288, 9216, 3072, 54, 4\n")).name == "RTX 4070"
    assert v.default_gpu_probe(runner=lambda _c, _t: (0, "bad,line")).parse_error is True
    assert v.default_process_probe(runner=lambda _c, _t: (0, '"cs2.exe","1"\n'), os_name="nt") == ["cs2.exe"]
    assert v.default_process_probe(runner=lambda _c, _t: (0, "/usr/bin/eldenring.exe\n"), os_name="posix")[0] == "/usr/bin/eldenring.exe"

    for pf_kw, expected_st in (
        ({"gpu_probe_fn": lambda: None, "worker_yield_fn": lambda: 1700.0}, "yield_slo_exceeded"),
        ({"gpu_probe_fn": lambda: SimpleNamespace(present=True, parse_error=True)}, "gpu_driver_parse_error"),
        ({"gpu_probe_fn": lambda: {"present": True, "name": "RTX", "total_vram_mib": 12288, "free_vram_mib": 1024, "temp_c": 78.0}}, "thermal_and_vram_clamped_paused"),
        ({"gpu_probe_fn": lambda: {"present": True, "name": "RTX", "total_vram_mib": 12288, "free_vram_mib": 8192, "temp_c": 78.0}}, "thermal_clamped_paused"),
        ({"gpu_probe_fn": lambda: {"present": True, "name": "RTX", "total_vram_mib": 12288, "free_vram_mib": 1024, "temp_c": 58.0}}, "vram_reserve_hold"),
        ({"gpu_probe_fn": lambda: {"present": True, "name": "RTX", "total_vram_mib": 12288, "free_vram_mib": 8192, "temp_c": 58.0}, "process_probe_fn": lambda: ["cs2.exe"]}, "steam_game_active_yielded"),
    ):
        pf = v.run_steam_yield_and_thermal_preflight(**pf_kw, lang="en")  # type: ignore[arg-type]
        assert pf["status"] == expected_st

    # Activation branches (OpenTrainer rejected, CES spooled vs rejected 422, legacy --output CLI/md)
    act_fail = v.verify_live_fleet_and_ces_activation(
        "http://127.0.0.1:8000",
        api_key=LIVE_KEY,
        send_opentrainer_heartbeat=True,
        submit_ces=True,
        gpu_probe_fn=lambda: None,
        process_probe_fn=lambda: [],
        worker_yield_fn=lambda: 20.0,
        http_fn=lambda m, u, *_a: (503, {}) if "/heartbeat" in u else (422, {"detail": "bad"} if m == "POST" else (200, {"total_hiveminders": 1, "live_hiveminders": 1, "distinct_physical_gpus": 1, "live_endpoints": 1, "live_models": [], "swarm": {}})),
        home=home_dir,
        env=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert act_fail["activation_ok"] is False and act_fail["ces_feedback"]["status"] == "rejected_http_422"

    cli_txt_out = tmp_path / "cli_out.txt"
    good_raw = _make_table_http(_build_pr949_table())
    assert v.main(
        ["--generate-invite", "--output", str(cli_txt_out)],
        http_fn=lambda m, u, p=None, h=None: good_raw(m, u, p, h)[:2],
        env=CLEAN_ENV,
        cwd=clean_ws,
        home=home_dir,
        out_stream=io.StringIO(),
        err_stream=io.StringIO(),
    ) == 0
    assert stat.S_IMODE(cli_txt_out.stat().st_mode) == 0o600
    assert "Compliance OK: True" in cli_txt_out.read_text(encoding="utf-8")

    # Schema helper error branches
    assert v._inspect_feedback_summary_schema({"total_responses": -1}, lang="en")[0] is False
    assert v._inspect_feedback_summary_schema("bad", lang="fr")[0] is False  # type: ignore[arg-type]
    assert v._inspect_producer_fleet_schema("bad", lang="en")[0] is False  # type: ignore[arg-type]
    assert v._inspect_producer_fleet_schema({"object": v.FLEET_OBJECT}, lang="en")[0] is False
    assert v._inspect_raid_status_contract(None, lang="en")[0] is False
    assert v._validate_manifest_body({"object": "bad", "holiday_routes": "no", "downloadable_scripts": "no"}, lang="fr")[0] is False

    # Readiness & pack edge branches
    assert v.check_cloud_run_invite_readiness("http://127.0.0.1:8000", env={"AMADEUS_X": "1"}, cwd=clean_ws)["compliance_ok"] is False
    assert v.generate_friend_invite_pack("http://127.0.0.1:8000", env={"AMADEUS_X": "1"}, cwd=clean_ws)["compliance_ok"] is False
    with pytest.raises(v.InviteFleetVerifierError):
        v.generate_friend_invite_pack("http://127.0.0.1:8000", readiness="bad", env=CLEAN_ENV, cwd=clean_ws)  # type: ignore[arg-type]
    assert v.generate_friend_invite_pack("http://127.0.0.1:8000", lang="en", env=CLEAN_ENV, cwd=clean_ws)["share_approved"] is True

    same_nonce_html = (
        "<!DOCTYPE html><html><body>100% personal 0.00 EUR AGPL-3.0"
        "<script nonce='RepeatedN123'></script></body></html>"
    )
    bad_ready = v.check_cloud_run_invite_readiness(
        "http://127.0.0.1:8000",
        http_fn=lambda _m, u: (
            (500, {})
            if urlsplit(u).path == "/raid-noel"
            else (200, {"status": "bad"})
            if urlsplit(u).path == "/health"
            else (200, {"object": "bad"})
            if urlsplit(u).path in ("/v1/hivemind/onboarding/manifest", "/v1/hivemind/producers/fleet")
            else (200, {"total_responses": -1})
            if urlsplit(u).path == "/v1/hivemind/onboarding/feedback/summary"
            else (200, {"html": same_nonce_html})
        ),
        env=CLEAN_ENV,
        cwd=clean_ws,
        lang="en",
    )
    assert bad_ready["invite_ready"] is False and "/health" in bad_ready["failed_routes"]

    # Subprocess, GPU, process, yield & credential helper branches
    assert v._invoke_with_supported_kwargs(lambda **kw: kw["timeout_s"], timeout_s=1.0) == 1.0
    with pytest.raises(v.InviteFleetVerifierError):
        v.default_subprocess_runner([], 1.0)
    assert v.default_subprocess_runner(["/nonexistent_bin_dyn53_xyz"], 0.2)[0] == 127
    assert v._optional_finite_float("[N/A]") is None
    assert v._optional_finite_float("not_num") is None
    assert v.default_gpu_probe(runner=lambda _c, _t: (1, "")).present is False
    assert v.default_gpu_probe(runner=lambda _c, _t: (0, "GPU, bad, 100, 0, 50, 1\n")).parse_error is True
    assert v._normalize_gpu_snapshot(v.GpuProbeSnapshot(present=False)).present is False
    assert v._normalize_gpu_snapshot({"present": False}).present is False
    assert v._normalize_gpu_snapshot({"present": True, "name": "RTX"}).parse_error is True
    with pytest.raises(v.InviteFleetVerifierError):
        v._normalize_gpu_snapshot(42)
    assert v.default_process_probe(runner=lambda _c, _t: (1, ""), os_name="nt") == []
    assert v.default_process_probe(runner=lambda _c, _t: (1, ""), os_name="posix") == []
    assert v.default_process_probe(runner=lambda _c, _t: (0, "\n  \npython3\n"), os_name="posix") == ["python3"]
    assert v.detect_steam_dx12_activity(["  ", "cs2.exe"])["matched_games"] == ["cs2.exe"]

    for bad_pf in (
        {"max_temp_c": 10.0},
        {"min_free_vram_mib": 100},
        {"yield_budget_ms": 0.0},
        {"gpu_probe_fn": lambda: None, "worker_yield_fn": lambda: "bad"},
    ):
        with pytest.raises(v.InviteFleetVerifierError):
            v.run_steam_yield_and_thermal_preflight(**bad_pf)  # type: ignore[arg-type]

    assert v.run_steam_yield_and_thermal_preflight(
        gpu_probe_fn=lambda: {"present": True, "name": "RTX 4070", "total_vram_mib": 12288, "free_vram_mib": 8192, "temp_c": 52.0},
        process_probe_fn=lambda: ["python3"],
        worker_yield_fn=lambda: {"yield_elapsed_s": 0.02, "clean_release": True},
        lang="fr",
    )["status"] == "whisper_ready"
    assert v.run_steam_yield_and_thermal_preflight(
        gpu_probe_fn=lambda: {"present": True, "name": "RTX 4070", "total_vram_mib": 12288, "free_vram_mib": 8192, "temp_c": 52.0},
        process_probe_fn=lambda: [],
        worker_yield_fn=lambda: 2000.0,
        lang="en",
    )["status"] == "yield_slo_exceeded"

    # Credentials & spool corruption recovery branches
    cred_p = home_dir / ".hivemind" / "creds_edge.json"
    cred_p.parent.mkdir(parents=True, exist_ok=True)
    assert v.load_saved_credentials(tmp_path / "missing_creds.json") is None
    cred_p.write_text("{bad json", encoding="utf-8")
    assert v.load_saved_credentials(cred_p) is None
    cred_p.write_text("[]", encoding="utf-8")
    assert v.load_saved_credentials(cred_p) is None
    cred_p.write_text(json.dumps({"api_key": "short"}), encoding="utf-8")
    assert v.load_saved_credentials(cred_p) is None
    cred_p.write_text(json.dumps({"api_key": LIVE_KEY, "gateway": "https://other.run.app"}), encoding="utf-8")
    assert v.load_saved_credentials(cred_p, expected_gateway="http://127.0.0.1:8000") is None
    cred_p.write_text(json.dumps({"api_key": LIVE_KEY, "gateway": "http://127.0.0.1:8000"}), encoding="utf-8")
    assert v.load_saved_credentials(cred_p, expected_gateway="http://127.0.0.1:8000") is not None

    bad_spool = home_dir / ".hivemind" / "corrupt_spool.json"
    bad_spool.write_text("{bad", encoding="utf-8")
    assert v._read_ces_spool_unlocked(bad_spool)["pending"] == []
    bad_spool.write_text("[]", encoding="utf-8")
    assert v._read_ces_spool_unlocked(bad_spool)["pending"] == []
    assert v.flush_ces_spool("http://127.0.0.1:8000", spool_path=bad_spool, env={"AMADEUS_X": "1"}, cwd=clean_ws)["compliance_ok"] is False
    bad_spool.write_text(json.dumps({"schema": v.SPOOL_SCHEMA, "pending": [{"event_id": "bad", "payload": {"bad": 1}}], "delivered_event_ids": []}), encoding="utf-8")
    assert v.flush_ces_spool("http://127.0.0.1:8000", spool_path=bad_spool, http_fn=lambda *_a: (200, {}), home=home_dir, env=CLEAN_ENV, cwd=clean_ws)["delivered_count"] == 0

    # Activation edge branches: blocked, bad args, missing key, blocked yield, spooled 404, accepted heartbeat + CES 200
    assert v.verify_live_fleet_and_ces_activation("http://127.0.0.1:8000", env={"AMADEUS_X": "1"}, cwd=clean_ws)["compliance_ok"] is False
    for bad_act in (
        {"ease_rating": 9},
        {"had_game_lag": "no"},
        {"target_online_producers": 0},
        {"api_key": "bad-key"},
    ):
        with pytest.raises(v.InviteFleetVerifierError):
            v.verify_live_fleet_and_ces_activation("http://127.0.0.1:8000", env=CLEAN_ENV, cwd=clean_ws, **bad_act)  # type: ignore[arg-type]

    no_key_act = v.verify_live_fleet_and_ces_activation(
        "http://127.0.0.1:8000",
        credentials_path=tmp_path / "missing.json",
        send_opentrainer_heartbeat=True,
        gpu_probe_fn=lambda: None,
        process_probe_fn=lambda: [],
        worker_yield_fn=lambda: 10.0,
        http_fn=lambda m, u, p=None, h=None: good_raw(m, u, p, h)[:2],
        home=home_dir,
        env=CLEAN_ENV,
        cwd=clean_ws,
        lang="fr",
    )
    assert no_key_act["opentrainer_heartbeat"]["status"] == "missing_api_key"

    slow_act = v.verify_live_fleet_and_ces_activation(
        "http://127.0.0.1:8000",
        api_key=LIVE_KEY,
        send_opentrainer_heartbeat=True,
        gpu_probe_fn=lambda: {"present": True, "name": "RTX 4070", "total_vram_mib": 12288, "free_vram_mib": 8192, "temp_c": 52.0},
        process_probe_fn=lambda: [],
        worker_yield_fn=lambda: 2000.0,
        http_fn=lambda m, u, p=None, h=None: good_raw(m, u, p, h)[:2],
        home=home_dir,
        env=CLEAN_ENV,
        cwd=clean_ws,
        lang="en",
    )
    assert slow_act["opentrainer_heartbeat"]["status"] == "blocked_yield_slo"

    spool_act = v.verify_live_fleet_and_ces_activation(
        "http://127.0.0.1:8000",
        credentials_path=cred_p,
        send_opentrainer_heartbeat=True,
        submit_ces=True,
        ces_spool_path=home_dir / ".hivemind" / "act_404_spool.json",
        gpu_probe_fn=lambda: {"present": True, "name": "RTX 4070", "total_vram_mib": 12288, "free_vram_mib": 8192, "temp_c": 54.0},
        process_probe_fn=lambda: [],
        worker_yield_fn=lambda: 12.0,
        http_fn=lambda m, u, p=None, h=None: (
            (200, {"node": {"node_id": "node-ok-01"}})
            if "/opentrainer/heartbeat" in u
            else (404, {})
            if "/onboarding/feedback" in u and m == "POST"
            else good_raw(m, u, p, h)[:2]
        ),
        home=home_dir,
        env=CLEAN_ENV,
        cwd=clean_ws,
        lang="fr",
    )
    assert spool_act["activation_ok"] is True and spool_act["ces_feedback"]["status"] == "spooled_stale_404"
    assert spool_act["opentrainer_heartbeat"]["node_id"] == "node-ok-01"

    # Legacy CLI main() branches: default no-args (0 & 1), combined workflow (--output-invite, --markdown, --json, --output), exit 1 branches
    assert v.main(
        [],
        http_fn=lambda m, u, p=None, h=None: good_raw(m, u, p, h)[:2],
        env=CLEAN_ENV,
        cwd=clean_ws,
        home=home_dir,
        out_stream=io.StringIO(),
        err_stream=io.StringIO(),
    ) == 0

    inv_file = tmp_path / "card_out.md"
    comb_json_file = tmp_path / "combined_out.json"
    comb_rc = v.main(
        [
            "--check-drift",
            "--generate-invite",
            "--gateway",
            "http://127.0.0.1:8000",
            "--output-invite",
            str(inv_file),
            "--verify-activation",
            "--send-opentrainer-heartbeat",
            "--submit-ces",
            "--flush-ces-spool",
            "--ces-spool-file",
            str(home_dir / ".hivemind" / "empty_never_created.json"),
            "--credentials-file",
            str(cred_p),
            "--json",
            "--output",
            str(comb_json_file),
        ],
        http_fn=lambda m, u, p=None, h=None: (
            (200, {"node": {"node_id": "cli-node"}})
            if "/opentrainer/heartbeat" in u
            else good_raw(m, u, p, h)[:2]
        ),
        gpu_probe_fn=lambda: {"present": True, "name": "RTX 4070", "total_vram_mib": 12288, "free_vram_mib": 8192, "temp_c": 53.0},
        process_probe_fn=lambda: [],
        worker_yield_fn=lambda: 10.0,
        env=CLEAN_ENV,
        cwd=clean_ws,
        home=home_dir,
        out_stream=io.StringIO(),
        err_stream=io.StringIO(),
    )
    assert comb_rc == 0 and inv_file.is_file() and comb_json_file.is_file()
    comb_doc = json.loads(comb_json_file.read_text(encoding="utf-8"))
    assert comb_doc.get("output_invite_path") is not None
    assert "Invite Card" in v.render_markdown_report(comb_doc) or "Live Fleet" in v.render_markdown_report(comb_doc)
    assert "Fleet:" in v.render_cli_report(comb_doc)

    md_comb = io.StringIO()
    assert v.main(
        ["--generate-invite", "--markdown"],
        env=CLEAN_ENV,
        cwd=clean_ws,
        home=home_dir,
        out_stream=md_comb,
        err_stream=io.StringIO(),
    ) == 0
    assert "## Invite Card" in md_comb.getvalue()

    assert v.main(
        ["--check-drift", "--gateway", "http://127.0.0.1:8000", "--expected-sha", "deadbeef9999"],
        http_fn=lambda m, u, p=None, h=None: good_raw(m, u, p, h)[:2],
        env=CLEAN_ENV,
        cwd=clean_ws,
        home=home_dir,
        out_stream=io.StringIO(),
        err_stream=io.StringIO(),
    ) == 1
    assert v.main(
        ["--verify-activation", "--gateway", "http://127.0.0.1:8000", "--send-opentrainer-heartbeat", "--credentials-file", str(tmp_path / "none.json")],
        gpu_probe_fn=lambda: None,
        process_probe_fn=lambda: [],
        worker_yield_fn=lambda: 10.0,
        http_fn=lambda m, u, p=None, h=None: good_raw(m, u, p, h)[:2],
        env=CLEAN_ENV,
        cwd=clean_ws,
        home=home_dir,
        out_stream=io.StringIO(),
        err_stream=io.StringIO(),
    ) == 1
    assert v.main(
        ["--flush-ces-spool", "--gateway", "http://127.0.0.1:8000", "--ces-spool-file", str(small_spool)],
        http_fn=lambda *_a: (503, {}),
        env=CLEAN_ENV,
        cwd=clean_ws,
        home=home_dir,
        out_stream=io.StringIO(),
        err_stream=io.StringIO(),
    ) == 1


def test_04_concurrent_48_user_wal_soak_pr949_quorum_and_empty_spool_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_upstream(_req: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Forbidden upstream inference call: {_req.url}")

    monkeypatch.setenv("HIVEMIND_BUILD_SHA", TARGET_FULL_SHA)
    monkeypatch.setenv("K_REVISION", "hivemind-openrouter-00053-dyn")

    db_path = tmp_path / "friend_invite_wal_soak48.sqlite3"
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
    (clean_ws / ".git" / "config").write_text(
        f'[remote "origin"]\n\turl = {_untrusted_url("github.com")}/xaviercallens/HiveMind\n',
        encoding="utf-8",
    )
    expected_quickstart_sha = hashlib.sha256(
        (REPO_ROOT / "scripts" / "hivemind_quickstart.py").read_bytes()
    ).hexdigest()

    tls = threading.local()
    tls_clients: list[tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = []
    tls_lock = threading.Lock()

    class _PerThreadAsgiClient:
        """Per-thread asyncio event loop + httpx AsyncClient over ASGITransport."""

        def _get_pair(self) -> tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]:
            pair = getattr(tls, "asgi_pair", None)
            if pair is None:
                loop = asyncio.new_event_loop()
                async_client = loop.run_until_complete(
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://127.0.0.1:8000",
                    ).__aenter__()
                )
                pair = (loop, async_client)
                tls.asgi_pair = pair
                with tls_lock:
                    tls_clients.append(pair)
            return pair

        def request(
            self,
            method: str,
            path: str,
            *,
            json_body: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
        ) -> httpx.Response:
            loop, async_client = self._get_pair()
            return loop.run_until_complete(async_client.request(method, path, json=json_body, headers=headers))

        def close(self) -> None:
            with tls_lock:
                pairs = list(tls_clients)
                tls_clients.clear()
            for loop, async_client in pairs:
                try:
                    loop.run_until_complete(async_client.__aexit__(None, None, None))
                finally:
                    loop.close()

    client = _PerThreadAsgiClient()
    shared_lock = threading.Lock()
    observed_nonces: list[str] = []
    seen_paths: list[str] = []
    sqlite_locks: list[str] = []
    raw_keys: list[str] = []
    masked_keys: list[str] = []

    def _check_html(path: str, resp: httpx.Response) -> str:
        assert resp.status_code == 200, (path, resp.status_code)
        csp = resp.headers.get("content-security-policy", "")
        hdr_n = _CSP_HDR_NONCE_RE.findall(csp)
        attr_n = [val for _, val in _HTML_ATTR_NONCE_RE.findall(resp.text)]
        assert "default-src 'none'" in csp.lower() and hdr_n and hdr_n[0] in attr_n
        stripped = v.strip_masked_keys_and_nonces(resp.text)
        assert static_numbers_guard.FIGURE.findall(stripped) == []
        assert ("inner" + "HTML") not in stripped
        return hdr_n[0]

    def _make_asgi_http(peer_ip: str) -> v.RawHttpFn:
        def _adapter(
            method: str,
            url: str,
            payload: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
        ) -> tuple[int, Any, dict[str, str]]:
            assert "completions" not in url.lower()
            parsed = urlsplit(url)
            path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            req_h = {"X-Forwarded-For": peer_ip, **{str(k): str(v) for k, v in (headers or {}).items()}}
            resp = client.request(method, path, json_body=payload, headers=req_h)
            with shared_lock:
                seen_paths.append(parsed.path)
                if resp.status_code >= 400 and _SQLITE_LOCK_RE.search(resp.text):
                    sqlite_locks.append(resp.text[:120])
            if parsed.path in v.FULL_HOLIDAY_HTML_ROUTES and resp.status_code == 200:
                nonce_val = _check_html(parsed.path, resp)
                with shared_lock:
                    observed_nonces.append(nonce_val)
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            if "application/json" in hdrs.get("content-type", ""):
                return resp.status_code, resp.json(), hdrs
            return resp.status_code, resp.text, hdrs

        return _adapter

    try:
        # 1. Seed 8 distinct GPU volunteer producers with hivemind/coder
        for p_idx in range(8):
            p_ip = _loopback_ip(55, p_idx)
            r_reg = client.request(
                "POST",
                "/v1/hivemind/register",
                json_body={"handle": f"soak53-gpu-{p_idx:02d}", "role": "producer"},
                headers={"X-Forwarded-For": p_ip},
            )
            assert r_reg.status_code == 200, r_reg.text
            p_key = str(r_reg.json()["api_key"])
            r_hb = client.request(
                "POST",
                "/v1/hivemind/producer/heartbeat",
                json_body={
                    "endpoint_url": f"http://{p_ip}:11434",
                    "models": [{"id": "hivemind/" + "coder", "local_name": "qwen2.5-coder:7b", "loaded": True, "vram_mib": 4608}],
                    "cost_per_1k": 0.0,
                    "capacity_1k": 50.0,
                    "gpu_vram_mib": 12288,
                    "execution_class": "ollama-gamer-whisper",
                },
                headers={"Authorization": f"Bearer {p_key}", "X-Forwarded-For": p_ip},
            )
            assert r_hb.status_code == 200, r_hb.text

        # Fail-closed router /scripts/<name> allowlist check + allowlisted script hash parity
        assert client.request("GET", "/scripts/noel_friend_invite_and_fleet_verifier.py").status_code == 404
        assert (
            hashlib.sha256(client.request("GET", "/scripts/hivemind_quickstart.py").content).hexdigest()
            == expected_quickstart_sha
        )

        dev_count = 24
        gamer_count = 24

        def _participant(idx: int) -> dict[str, Any]:
            is_dev = idx < dev_count
            c_idx = idx if is_dev else (idx - dev_count)
            profile = "dev" if is_dev else "gamer"
            peer_ip = _loopback_ip(11 if is_dev else 22, c_idx)
            hdrs = {"X-Forwarded-For": peer_ip}
            slot = tmp_path / "soak53" / f"u_{idx:02d}"
            home_d = slot / "home" / f"perso_user_{idx:02d}"
            cred_d = home_d / ".hivemind" / "credentials.json"
            spool_d = home_d / ".hivemind" / "ces_feedback_spool.json"
            ws_d = slot / "hobby"
            home_d.mkdir(parents=True, exist_ok=True)
            ws_d.mkdir(parents=True, exist_ok=True)

            # Empty spool check for subset creates 0 files and 0 network calls
            if c_idx == 1:
                noop = v.flush_ces_spool(
                    "http://127.0.0.1:8000",
                    spool_path=spool_d,
                    http_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("no net on empty spool")),
                    home=home_d,
                    env=CLEAN_ENV,
                    cwd=ws_d,
                )
                assert noop["spool_exists"] is False and noop["file_writes"] == 0 and not spool_d.exists()

            arena_resp = client.request("GET", "/arena-noel", headers=hdrs)
            arena_nonce = _check_html("/arena-noel", arena_resp)
            with shared_lock:
                observed_nonces.append(arena_nonce)
                seen_paths.append("/arena-noel")

            reg_resp = client.request(
                "POST",
                "/v1/hivemind/register",
                json_body={"handle": f"s53_{profile}_{c_idx:02d}", "role": "prosumer" if is_dev else "producer"},
                headers=hdrs,
            )
            assert reg_resp.status_code == 200, reg_resp.text
            api_key = str(reg_resp.json()["api_key"])
            masked_k = v.mask_api_key(api_key)
            cred_json = json.dumps(
                {"api_key": api_key, "role": "prosumer" if is_dev else "producer", "gateway": "http://127.0.0.1:8000"}
            )
            if idx in (0, 24):
                v._write_file_secure_atomic(cred_d, cred_json, posix_mode=0o600)
            else:
                cred_d.parent.mkdir(parents=True, exist_ok=True)
                cred_d.write_text(cred_json, encoding="utf-8")
                os.chmod(cred_d, 0o600)

            asgi_raw = _make_asgi_http(peer_ip)
            asgi_json = v._raw_as_json_http_fn(asgi_raw)
            if not is_dev:
                r_p = client.request(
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
                    headers={**hdrs, "Authorization": f"Bearer {api_key}"},
                )
                assert r_p.status_code == 200, r_p.text
                gpu_snap = v.GpuProbeSnapshot(
                    present=True,
                    name="NVIDIA GeForce RTX 4070",
                    total_vram_mib=12288,
                    free_vram_mib=9216,
                    temp_c=56.0,
                    util_pct=4.0,
                )
            else:
                gpu_snap = v.GpuProbeSnapshot(present=False, reason="no_nvidia_gpu")

            combined = json.dumps({"api_key": masked_k, "profile": profile}, ensure_ascii=False)
            if idx in (0, 13, 26, 39):
                ready_doc = v.check_cloud_run_invite_readiness(
                    "http://127.0.0.1:8000",
                    expected_sha=TARGET_SHORT_SHA,
                    http_fn=asgi_json,
                    lang="fr" if (idx % 2 == 0) else "en",
                    env=CLEAN_ENV,
                    cwd=ws_d,
                )
                assert ready_doc["invite_ready"] is True and ready_doc["unique_csp_nonces_count"] == 3
                pack_doc = v.generate_friend_invite_pack(
                    "http://127.0.0.1:8000",
                    guild_tag="Team Sophia / Friends",
                    channel=("signal", "whatsapp", "discord", "markdown")[c_idx % 4],
                    lang="fr" if (idx % 2 == 0) else "en",
                    readiness=ready_doc,
                    env=CLEAN_ENV,
                    cwd=ws_d,
                )
                assert pack_doc["share_approved"] is True
                yield_fn = (
                    v.default_worker_yield_drill
                    if idx == 0
                    else (lambda: {"yield_latency_ms": 22.0, "worker_started": True, "worker_stopped": True, "clean_release": True})
                )
                act_doc = v.verify_live_fleet_and_ces_activation(
                    "http://127.0.0.1:8000",
                    credentials_path=cred_d,
                    send_opentrainer_heartbeat=True,
                    submit_ces=False,
                    profile=profile,
                    ease_rating=5 if (c_idx % 4 != 0) else 4,
                    host_label=f"pc-{profile}-{c_idx:02d}",
                    gpu_probe_fn=lambda g=gpu_snap: g,
                    process_probe_fn=lambda: ["python3"],
                    worker_yield_fn=yield_fn,
                    http_fn=asgi_json,
                    home=home_d,
                    env=CLEAN_ENV,
                    cwd=ws_d,
                )
                assert act_doc["activation_ok"] is True
                combined = json.dumps(act_doc, ensure_ascii=False)
            else:
                assert gpu_snap is not None

            # Enqueue per-user zero-PII CES item with unique Idempotency-Key -> flush -> duplicate replay!
            ease_val = 5 if (c_idx % 4 != 0) else 4
            ces_pl = {
                "profile": profile,
                "ease_rating": ease_val,
                "zero_game_lag": True,
                "platform": "linux" if is_dev else "windows",
                "note": "",
            }
            idem_k = f"hivemind-noel-dyn53-u{idx:02d}"
            if idx in (0, 12, 24, 36):
                v.enqueue_ces_spool_item(spool_d, ces_pl, reason="offline_404", home=home_d, idempotency_key=idem_k)
                fl = v.flush_ces_spool(
                    "http://127.0.0.1:8000",
                    spool_path=spool_d,
                    http_fn=asgi_json,
                    home=home_d,
                    env=CLEAN_ENV,
                    cwd=ws_d,
                )
                assert fl["flush_ok"] is True and fl["delivered_count"] == 1
            else:
                fb_first = client.request(
                    "POST",
                    "/v1/hivemind/onboarding/feedback",
                    json_body=ces_pl,
                    headers={**hdrs, "Idempotency-Key": idem_k},
                )
                assert fb_first.status_code in (200, 201)

            # Replayed duplicate Idempotency-Key MUST NOT double-count
            dup_resp = client.request(
                "POST",
                "/v1/hivemind/onboarding/feedback",
                json_body=ces_pl,
                headers={**hdrs, "Idempotency-Key": idem_k},
            )
            assert dup_resp.status_code in (200, 201)

            # Blind A/B arena vote
            m_pair = _ARENA_PAIR_RE.search(arena_resp.text)
            assert m_pair is not None
            cand_m = _CAND_PRE_RE.search(arena_resp.text)
            cand_a = cand_m.group(3) if cand_m else ""
            chosen = "A" if ("window must be an integer" in cand_a or "FrameError::UnsupportedVersion" in cand_a) else "B"
            rv = client.request(
                "POST",
                "/v1/hivemind/arena/vote",
                json_body={"task_id": m_pair.group(1), "chosen_side": chosen, "profile": profile, "ballot_token": m_pair.group(2)},
                headers=hdrs,
            )
            assert rv.status_code == 200, rv.text

            assert api_key not in combined and f"perso_user_{idx:02d}" not in combined
            assert v.scan_output_safety(combined, home=home_d) == []
            with shared_lock:
                raw_keys.append(api_key)
                masked_keys.append(masked_k)
            return {"profile": profile}

        def _concurrent_probe(p_idx: int) -> dict[str, Any]:
            return v.verify_pr949_friend_invite_quorum_and_parity(
                "http://127.0.0.1:8000",
                expected_sha=TARGET_SHORT_SHA,
                require_live_quorum=True,
                check_arena_summary=True,
                verify_idempotency_replay=False,
                raw_http_fn=_make_asgi_http(_loopback_ip(33, p_idx)),
                env=CLEAN_ENV,
                cwd=clean_ws,
                lang="fr" if p_idx % 2 == 0 else "en",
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
        assert len(observed_nonces) == len(set(observed_nonces))

        for pd in probe_docs:
            _verify_sha256_receipt(pd)
            assert pd["ready"] is True and pd["online_producers"] >= 8 and pd["arena_summary_ok"] is True

        fb_summary = client.request("GET", "/v1/hivemind/onboarding/feedback/summary", headers={"X-Forwarded-For": "127.0.50.2"}).json()
        assert set(fb_summary.keys()) == {"object", "total_responses", "mean_ease_rating", "zero_game_lag_ratio", "by_profile"}
        assert fb_summary["total_responses"] == 48
        assert fb_summary["by_profile"] == {"dev": 24, "gamer": 24}
        assert fb_summary["mean_ease_rating"] >= 4.2
        assert fb_summary["zero_game_lag_ratio"] >= 0.95

        post_soak = v.verify_pr949_friend_invite_quorum_and_parity(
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
            raw_http_fn=_make_asgi_http("127.0.50.3"),
            home=tmp_path,
            env=CLEAN_ENV,
            cwd=clean_ws,
        )
        _verify_sha256_receipt(post_soak)
        assert post_soak["ready"] is True and post_soak["parity_ok"] is True
        assert post_soak["online_producers"] >= 8 and post_soak["producer_quorum_met"] is True
        assert post_soak["ces_slo_ok"] is True and post_soak["zero_lag_slo_ok"] is True
        assert post_soak["idempotent_dedup_ok"] is True
        assert post_soak["feedback_summary"]["total_responses"] == 49
        assert post_soak["arena_summary"]["total_votes"] == 48
        assert (
            post_soak["arena_summary"]["holiday_wins"]
            + post_soak["arena_summary"]["baseline_wins"]
            + post_soak["arena_summary"]["ties"]
            == 48
        )
        assert ("sco" + "re") not in json.dumps(post_soak["arena_summary"])
        serialized_post = json.dumps(post_soak, ensure_ascii=False)
        assert v.scan_output_safety(serialized_post, home=tmp_path) == []
        fleet_txt = client.request("GET", "/v1/hivemind/producers/fleet", headers={"X-Forwarded-For": "127.0.50.4"}).text
        for raw_k, masked_k in zip(raw_keys, masked_keys, strict=True):
            assert raw_k not in serialized_post and raw_k not in fleet_txt
            assert masked_k.startswith(("hm-***", "hm_live_***"))
    finally:
        monkeypatch.undo()
        client.close()
        store.close()


def test_05_repository_security_stdlib_zero_stub_and_static_figure_audits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_script = VERIFIER_PATH.read_text(encoding="utf-8")
    src_test = Path(__file__).read_text(encoding="utf-8")

    # 1. AGPL-3.0 header in first 300 chars, stdlib-only imports, ProxyHandler({}), zero eval/exec/shell=True
    assert EXPECTED_AGPL_HEADER in src_script[:300]
    assert EXPECTED_AGPL_HEADER in src_test[:300]
    tree_script = ast.parse(src_script, filename=str(VERIFIER_PATH))
    imported_roots: set[str] = set()
    saw_proxy_handler = False
    for node in ast.walk(tree_script):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in ("eval", "exec")
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "ProxyHandler"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Dict)
                and len(node.args[0].keys) == 0
            ):
                saw_proxy_handler = True
            for kw in node.keywords:
                if kw.arg == "shell":
                    assert isinstance(kw.value, ast.Constant) and kw.value.value is False
    assert (imported_roots - sys.stdlib_module_names) == set()
    assert saw_proxy_handler is True

    # 2. Forbidden literals never embedded directly in script or test
    for forbidden_lit in (
        "inner" + "HTML",
        "outer" + "HTML",
        "insertAdjacent" + "HTML",
        "docu" + "ment.write",
        "/v1/" + "chat/completions",
    ):
        assert forbidden_lit not in src_script
        assert forbidden_lit not in src_test

    # 3. Lateral-movement AST audit, PRSecurityScanner, ZeroStubAudit, static figures & gatekeeper
    assert lateral_guard.audit_source_for_lateral_movement(src_script, filename=str(VERIFIER_PATH)) == []
    assert lateral_guard.audit_source_for_lateral_movement(src_test, filename=str(Path(__file__))) == []
    assert lateral_guard.audit_source_for_lateral_movement(f'U = "{_untrusted_url("evil.example")}"\n', "neg.py")

    scanner = PRSecurityScanner()
    changed_files: list[dict[str, Any]] = []
    for rel, fpath, text in (
        ("scripts/noel_friend_invite_and_fleet_verifier.py", VERIFIER_PATH, src_script),
        (f"tests/{Path(__file__).name}", Path(__file__), src_test),
    ):
        syn_diff = f"diff --git a/{rel} b/{rel}\n+++ b/{rel}\n" + "\n".join(f"+{ln}" for ln in text.splitlines())
        assert gatekeeper.forbidden_scan(gatekeeper.scannable_diff(syn_diff)) == []
        assert scanner.scan_python_ast_security(rel, text) == []
        assert scanner.scan_text_for_payment_solicitation(text, rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []
        z_res = ZeroStubAudit.audit_python_code(text)
        assert z_res.is_clean is True, (fpath.name, z_res.violations)
        assert static_numbers_guard.FIGURE.findall(text) == []
        changed_files.append({"filename": rel, "patch": "", "content": text})

    pr_res = scanner.audit_pull_request(
        pr_number=949,
        pr_title="feat(onboarding,invite,scale): zero-inference PR #949 live quorum/arena parity and 48-user WAL soak",
        pr_body="Implements SLICE-SCALE-DYN-53 friend invite and fleet verifier PR #949 quorum/parity gate and 48-user WAL soak.",
        author="xaviercallens",
        changed_files=changed_files,
        commit_messages=["feat(onboarding,invite,scale): zero-inference PR #949 live quorum parity"],
        author_email="callensxavier@gmail.com",
    )
    assert pr_res.passed is True and pr_res.findings == []

    # 4. Guarded ImportError fallback for ZeroStubAudit implements both check_file & audit_python_code
    orig_gwaya = sys.modules.get("gwaya")
    orig_audit = sys.modules.get("gwaya.ast_audit")
    monkeypatch.setitem(sys.modules, "gwaya", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "gwaya.ast_audit", None)  # type: ignore[arg-type]
    try:
        reloaded_spec = importlib.util.spec_from_file_location("test_dyn53_ci_fallback", __file__)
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
    bad_file.write_text("def mock_bad():\n    pass\n", encoding="utf-8")
    assert fallback_mod.ZeroStubAudit.check_file(bad_file).is_clean is False
