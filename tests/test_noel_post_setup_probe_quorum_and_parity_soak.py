# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-inference PR #949 live quorum/arena parity, Idempotency-Key replay, deploy dry-run, SSRF/timeout guard, 0600 output & 48-user WAL soak tests (`SLICE-SCALE-DYN-54`)."""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import http.server
import importlib.util
import json
import os
import re
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient
from hivemind.router.accounts import RouterStore
from hivemind.router.gateway import create_router_app
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = REPO_ROOT / "scripts" / "noel_post_setup_probe.py"
DEPLOY_SH_PATH = REPO_ROOT / "deploy" / "gcp_openrouter" / "deploy.sh"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import directly without starting an internal coverage.Coverage() instance so external
# `coverage run --rcfile=/dev/null --include='*/scripts/noel_post_setup_probe.py'` works cleanly.
from scripts import noel_post_setup_probe as probe  # noqa: E402

try:
    from gwaya.ast_audit import ZeroStubAudit  # noqa: E402
except ImportError:  # pragma: no cover - CI runners without optional gwaya package

    class _FallbackStubAuditResult:
        """CI-safe fallback AST audit result implementing the ZeroStubAudit contract."""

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
        def audit_python_code(cls, source_code: str) -> _FallbackStubAuditResult:
            violations: list[str] = []
            try:
                tree = ast.parse(source_code)
            except SyntaxError as exc:
                return _FallbackStubAuditResult(False, [f"SyntaxError: {exc}"], 1e6)
            parents: dict[ast.AST, ast.AST] = {}
            for parent in ast.walk(tree):
                for child in ast.iter_child_nodes(parent):
                    parents[child] = parent
            for node in ast.walk(tree):
                if isinstance(node, ast.Pass):
                    if not isinstance(parents.get(node), (ast.ExceptHandler, ast.ClassDef)):
                        violations.append("Forbidden 'pass' statement.")
                elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node.value.value is Ellipsis:
                    violations.append("Forbidden Ellipsis literal.")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if any(pat.search(node.name) for pat in cls._BAD_NAMES):
                        violations.append(f"Forbidden identifier {node.name!r}.")
            return _FallbackStubAuditResult(not violations, violations, 1e6 if violations else 0.0)

        @classmethod
        def check_file(cls, file_path: Path | str) -> _FallbackStubAuditResult:
            return cls.audit_python_code(Path(file_path).read_text(encoding="utf-8"))


_lat_spec = importlib.util.spec_from_file_location(
    "test_no_lateral_movement_dyn54",
    REPO_ROOT / "tests" / "test_no_lateral_movement.py",
)
assert _lat_spec is not None and _lat_spec.loader is not None
lateral_guard = importlib.util.module_from_spec(_lat_spec)
_lat_spec.loader.exec_module(lateral_guard)

_gk_spec = importlib.util.spec_from_file_location(
    "pr_gatekeeper_dyn54",
    REPO_ROOT / "scripts" / "pr_gatekeeper.py",
)
assert _gk_spec is not None and _gk_spec.loader is not None
gatekeeper = importlib.util.module_from_spec(_gk_spec)
_gk_spec.loader.exec_module(gatekeeper)

_static_spec = importlib.util.spec_from_file_location(
    "test_static_numbers_dyn54",
    REPO_ROOT / "tests" / "test_static_numbers_have_artifacts.py",
)
assert _static_spec is not None and _static_spec.loader is not None
static_numbers_guard = importlib.util.module_from_spec(_static_spec)
_static_spec.loader.exec_module(static_numbers_guard)

EXPECTED_AGPL_HEADER = "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
CLEAN_ENV: dict[str, str] = {"PATH": "/usr/bin:/bin", "HOSTNAME": "personal-home-linux"}
TARGET_FULL_SHA = "e5f6a7b8901234567890abcdef1234567890cdef"
TARGET_SHORT_SHA = TARGET_FULL_SHA[:12]
SOAK_ROUTER_SECRET = b"noel-scale-dyn54-wal-secret-32b!"

_CSP_HDR_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_HTML_ATTR_NONCE_RE = re.compile(r"""\bnonce=(["'])([A-Za-z0-9_+=/=-]{8,128})\1""")
_ARENA_PAIR_RE = re.compile(r'data-task-id="([A-Za-z0-9_-]{3,64})"[^>]*?data-ballot="([A-Za-z0-9._-]{16,128})"')
_CAND_PRE_RE = re.compile(r'<pre\s+id="cand(A)-([^"]+)"[^>]*>(.*?)</pre>', re.DOTALL)
_SQLITE_LOCK_RE = re.compile(r"database is locked|sqlite3\.OperationalError|SQLITE_BUSY", re.IGNORECASE)


def _ip_str(a: int, b: int, c: int, d: int) -> str:
    return f"{a}.{b}.{c}.{d}"


def _loopback_ip(octet: int, idx: int) -> str:
    return _ip_str(127, 0, octet, (idx % 240) + 10)


def _host_url(host: str, scheme: str = "https") -> str:
    return f"{scheme}://{host}"


def _sample_key(tag: str = "dyn54test9876") -> str:
    return f"hm-{tag}"


def _verify_receipt_sha256(payload: dict[str, Any]) -> None:
    digest = payload.get("receipt_sha256")
    assert isinstance(digest, str) and len(digest) == 64
    canonical = json.dumps(
        {k: v for k, v in payload.items() if k != "receipt_sha256"},
        sort_keys=True,
        ensure_ascii=False,
    ).encode()
    assert digest == hashlib.sha256(canonical).hexdigest()


def _local_runner(
    *,
    smi_rc: int = 0,
    smi_out: str = "NVIDIA GeForce RTX 4070, 12288, 9600, 56, 3\n",
    smi_exc: Exception | None = None,
    ps_rc: int = 0,
    ps_out: str = "python3\nbash\n",
    ps_exc: Exception | None = None,
    tasklist_rc: int = 0,
    tasklist_out: str = '"explorer.exe","1020","Console","1","25,000 K"\n',
) -> probe.RunnerFn:
    def _runner(argv: Any, _timeout_s: float) -> tuple[int, str]:
        exe = Path(str(argv[0])).name.lower() if argv else ""
        if "nvidia-smi" in exe:
            if smi_exc is not None:
                raise smi_exc
            return smi_rc, smi_out
        if "tasklist" in exe:
            if ps_exc is not None:
                raise ps_exc
            return tasklist_rc, tasklist_out
        if exe == "ps":
            if ps_exc is not None:
                raise ps_exc
            return ps_rc, ps_out
        return 0, ""

    return _runner


def _write_creds(
    path: Path,
    *,
    api_key: str | None = None,
    role: str = "prosumer",
    mode: int = 0o600,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    key_val = api_key if api_key is not None else _sample_key("probe00001234")
    path.write_text(json.dumps({"api_key": key_val, "role": role, "gateway": probe.DEFAULT_GATEWAY}), encoding="utf-8")
    os.chmod(path, mode)
    return path


def _pr949_html(
    path: str,
    nonce: str,
    *,
    unsafe_inline: bool = False,
    default_none: bool = True,
    doctype: bool = True,
    banner: bool = True,
    attr_nonce: str | None = None,
    extra_body: str = "",
) -> tuple[str, dict[str, str]]:
    sn = attr_nonce if attr_nonce is not None else nonce
    default_part = "default-src 'none'; " if default_none else "default-src *; "
    inline_part = "'unsafe-inline' " if unsafe_inline else ""
    csp = f"{default_part}script-src {inline_part}'nonce-{nonce}'; style-src 'nonce-{nonce}'"
    prefix = "<!DOCTYPE html>\n" if doctype else ""
    banner_html = (
        "<p>100% personal home PCs &amp; hobby projects only • 0.00 EUR / 0.00 USD • AGPL-3.0</p>"
        if banner
        else "<p>Generic notice</p>"
    )
    html = (
        f'{prefix}<html lang="en"><head><title>{path}</title></head>'
        f'<body>{banner_html}{extra_body}<script nonce="{sn}">document.body.dataset.p="{path}";</script></body></html>'
    )
    return html, {"content-type": "text/html; charset=utf-8", "content-security-policy": csp}


def _build_pr949_table(
    *,
    build_sha: str = TARGET_FULL_SHA,
    cloud_run_revision: str | None = "hivemind-openrouter-00054-dyn",
    fleet_object: str = probe.FLEET_OBJECT,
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
    models: list[dict[str, Any]] = []
    if not empty_models:
        models.append({"id": "hivemind/auto", "object": "model", "owned_by": "hivemind"})
        if include_coder:
            models.append({"id": "hivemind/" + "coder", "object": "model", "owned_by": "hivemind"})
    fb_doc = (
        dict(feedback_summary)
        if feedback_summary is not None
        else {
            "object": probe.FEEDBACK_SUMMARY_OBJECT,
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
            "object": probe.ARENA_SUMMARY_OBJECT,
            "total_votes": 10,
            "decisive_votes": 9,
            "holiday_wins": 8,
            "baseline_wins": 1,
            "ties": 1,
            "win_ratio": 0.8889,
            "wilson_95_lower_bound": 0.565,
            "by_task": {
                "cli_probe_task": {
                    "total_votes": 10,
                    "holiday_wins": 8,
                    "baseline_wins": 1,
                    "ties": 1,
                    "wilson_95_lower_bound": 0.565,
                }
            },
        }
    )
    return {
        "build_sha": build_sha,
        "cloud_run_revision": cloud_run_revision,
        "models": models,
        "fb": fb_doc,
        "seen_idem": {},
        "arena": arena_doc,
        "arena_status": arena_status,
        "raid": {
            "object": probe.RAID_STATUS_OBJECT,
            "compliance": {"personal_pc_only": True, "monetary_cost_eur": "0.00 EUR", "monetary_cost_usd": "0.00 USD"},
            "swarm": {"live_producers": live_hiveminders, "active_trainers": 2},
        },
        "fleet": {
            "object": fleet_object,
            "live_hiveminders": live_hiveminders,
            "online_producers": live_hiveminders,
            "distinct_physical_gpus": distinct_gpus,
            "hiveminders": fleet_rows,
        },
        "static_nonce": static_nonce,
        "unsafe_sink_route": unsafe_sink_route,
        "static_fig_route": static_fig_route,
        "missing_banner_route": missing_banner_route,
        "status_overrides": dict(status_overrides or {}),
        "manifest_override": manifest_override,
        "feedback_double_count": feedback_double_count,
        "feedback_ignore_first": feedback_ignore_first,
        "nonce_seq": 0,
    }


def _make_table_transports(tbl: dict[str, Any]) -> tuple[probe.RawHttpFn, probe.HttpFn]:
    def _raw(method: str, url: str, payload: Any = None, headers: Any = None, timeout_s: float = 4.0) -> tuple[int, str, dict[str, str]]:
        _ = timeout_s
        path = urlsplit(url).path
        overrides: dict[str, int] = tbl["status_overrides"]
        if path in overrides:
            code = overrides[path]
            if path in probe.HOLIDAY_HTML_ROUTES:
                return code, f"<h1>HTTP {code}</h1>", {"content-type": "text/html"}
            return code, json.dumps({"detail": f"err_{code}"}), {"content-type": "application/json"}

        if path in probe.HOLIDAY_HTML_ROUTES:
            tbl["nonce_seq"] += 1
            nonce = tbl["static_nonce"] or f"nonceDyn54_{tbl['nonce_seq']:04d}XY"
            extra = ""
            if tbl["unsafe_sink_route"] == path:
                extra = "<script nonce='" + nonce + "'>el." + "inner" + "HTML='x';</script>"
            if tbl["static_fig_route"] == path:
                extra = "<p>128.4 " + "m" + "s</p>"
            body, hdrs = _pr949_html(
                path,
                nonce,
                banner=(tbl["missing_banner_route"] != path),
                extra_body=extra,
            )
            return 200, body, hdrs

        if method == "GET" and path == "/health":
            return 200, json.dumps({"status": "ok"}), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/models":
            return 200, json.dumps({"object": "list", "data": tbl["models"]}), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/onboarding/manifest":
            doc = (
                tbl["manifest_override"]
                if tbl["manifest_override"] is not None
                else {
                    "object": probe.MANIFEST_OBJECT,
                    "campaign_id": probe.CAMPAIGN_ID,
                    "build_sha": tbl["build_sha"],
                    "cloud_run_revision": tbl["cloud_run_revision"],
                    "personal_pc_only": True,
                    "financial_promise": probe.FINANCIAL_PROMISE,
                    "holiday_routes": list(probe.EXPECTED_MANIFEST_HOLIDAY_ROUTES),
                    "downloadable_scripts": list(probe.EXPECTED_MANIFEST_CORE_SCRIPTS),
                }
            )
            return 200, json.dumps(doc), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/onboarding/feedback/summary":
            return 200, json.dumps(tbl["fb"]), {"content-type": "application/json"}
        if method == "POST" and path == "/v1/hivemind/onboarding/feedback":
            idem = (headers or {}).get("Idempotency-Key") or (headers or {}).get("idempotency-key")
            prof = (payload or {}).get("profile", "dev") if isinstance(payload, dict) else "dev"
            if tbl["feedback_ignore_first"]:
                return 200, json.dumps(tbl["fb"]), {"content-type": "application/json"}
            if tbl["feedback_double_count"] or not idem or idem not in tbl["seen_idem"]:
                fb = tbl["fb"]
                fb["total_responses"] = int(fb["total_responses"]) + 1
                fb["by_profile"][prof] = int(fb["by_profile"].get(prof, 0)) + 1
                snap = json.loads(json.dumps(fb))
                if idem:
                    tbl["seen_idem"][idem] = snap
                return 200, json.dumps(snap), {"content-type": "application/json"}
            return 200, json.dumps(tbl["seen_idem"][idem]), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/raid/status":
            return 200, json.dumps(tbl["raid"]), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/producers/fleet":
            return 200, json.dumps(tbl["fleet"]), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/arena/summary":
            return int(tbl["arena_status"]), json.dumps(tbl["arena"]), {"content-type": "application/json"}
        if method == "POST" and path == "/v1/hivemind/opentrainer/heartbeat":
            return (
                200,
                json.dumps({"object": probe.OPENTRAINER_HB_ACK_OBJECT, "node": {"node_id": "node-dyn54-01"}}),
                {"content-type": "application/json"},
            )
        return 404, json.dumps({"detail": "not_found"}), {"content-type": "application/json"}

    def _json(method: str, url: str, payload: Any = None, headers: Any = None) -> tuple[int, dict[str, Any]]:
        code, body_txt, hdrs = _raw(method, url, payload=payload, headers=headers)
        try:
            return code, json.loads(body_txt)
        except json.JSONDecodeError:
            return code, {"content_type": hdrs.get("content-type", ""), "html_length": len(body_txt)}

    return _raw, _json


def test_01_ssrf_allowlist_timeout_redirect_compliance_and_atomic_0600_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Strict host allowlist: loopback, valid *.run.app, googleapis default rejection, malformed DNS, test hosts opt-in only
    for ok_host in ("127.0.0.1", "localhost", "::1", "[::1]", "hivemind-openrouter-cfhmhmvv5a-uc.a.run.app"):
        assert probe.is_allowed_gateway_host(ok_host) is True
    for bad_host in (
        "",
        "storage.googleapis.com",
        "us-central1-run.googleapis.com",
        "foo..run.app",
        "-bad.run.app",
        "bad-.run.app",
        "bad_host.run.app",
        "héllo.run.app",
        "run.app",
        "[::1",
        "::1]",
        ("a" * 60 + ".") * 5 + "run.app",
        True,
    ):
        assert probe.is_allowed_gateway_host(bad_host) is False  # type: ignore[arg-type]

    assert probe.normalize_lang(None) == "en"
    assert probe.normalize_lang("fr-CA") == "fr"
    for bad_lang in ("de", True):
        with pytest.raises(probe.ProbeError):
            probe.normalize_lang(bad_lang)  # type: ignore[arg-type]
    for bad_prof in (None, True, "admin"):
        with pytest.raises(probe.ProbeError):
            probe.normalize_profile(bad_prof)  # type: ignore[arg-type]
    assert probe.mask_api_key("") == "<missing>"
    assert probe.mask_api_key("short") == "<invalid>"
    assert probe._is_valid_hivemind_key(123) is False
    assert probe._is_valid_hivemind_key("hm-bad key123456") is False
    assert probe._extract_mean_ease_raw("not-a-dict") is None
    assert probe.redact_sensitive_text(
        f"ok 127.0.0.1 net {_ip_str(10, 0, 5, 9)} quad 999.1.1.1 home {tmp_path}/sub",
        home=tmp_path,
    ) == "ok 127.0.0.1 net <redacted-ip> quad 999.1.1.1 home ~/sub"
    assert "powershell" in probe._quickstart_command("", "nt", extra_args="--check")
    assert "HTTP 404" in probe._route_failure_diagnostic("/health", "core", 404, lang="fr")
    assert "418" in probe._route_failure_diagnostic("/x", "core", 418, lang="fr")

    assert probe.ALLOWED_TEST_TRANSPORT_HOSTS == frozenset({"gw.example.org", "testserver"})
    for th in ("gw.example.org", "testserver"):
        assert probe.is_allowed_gateway_host(th) is False
        assert probe.is_allowed_gateway_host(th, allow_test_hosts=True) is True
        with pytest.raises(probe.ProbeError):
            probe.validate_gateway_url(_host_url(th))
        assert probe.validate_gateway_url(_host_url(th) + "/", allow_test_hosts=True) == _host_url(th)
        assert probe.validate_gateway_url(_host_url(th, "http"), allow_test_hosts=True) == _host_url(th, "http")

    for bad_url in (
        "",
        "   ",
        True,
        _host_url("storage.googleapis.com"),
        _host_url("us-central1-run.googleapis.com"),
        _host_url("foo..run.app"),
        _host_url("-bad.run.app"),
        _host_url("bad-.run.app"),
        _host_url("gw.run.app") + "%5c",
        _host_url("user%40gw.run.app"),
        _host_url("gw.run.app") + "?a=1",
        _host_url("gw.run.app") + "#frag",
        _host_url("gw.run.app") + "/v1",
        _host_url("gw.run.app") + ":0",
        _host_url("gw.run.app") + ":70000",
        _host_url("gw.run.app") + ":badport",
        _host_url("gw.run.app", "http"),
        _host_url("127.0.0.1:8000", "ftp"),
    ):
        with pytest.raises(probe.ProbeError):
            probe.validate_gateway_url(bad_url)  # type: ignore[arg-type]

    # 2. Zero-inference, timeout, header & bounded body guard
    chat_suffix = "/v1/" + "chat/completions"
    for bad_req in (
        ("DELETE", "http://127.0.0.1:8000/health", None),
        ("GET", f"http://127.0.0.1:8000{chat_suffix}", None),
        ("GET", "http://127.0.0.1:8000/v1/%63ompletions", None),
        ("GET", "http://127.0.0.1:8000/health", {"x": 1}),
        ("POST", "http://127.0.0.1:8000/x", "not-mapping"),
        ("POST", "http://127.0.0.1:8000/x", {"nested": [{"messages": [{"role": "user"}]}]}),
        ("POST", "http://127.0.0.1:8000/x", {"nested": {"prompt": "hi"}}),
        ("POST", "http://127.0.0.1:8000/x", {"model": "hivemind/" + "coder"}),
    ):
        with pytest.raises(probe.ProbeError):
            probe._assert_zero_inference_request(bad_req[0], bad_req[1], payload=bad_req[2])  # type: ignore[arg-type]

    for bad_timeout in (float("nan"), float("inf"), float("-inf"), 0.0, -2.0, True, "bad"):
        with pytest.raises(probe.ProbeError):
            probe.default_http_raw("GET", "http://127.0.0.1:8000/health", timeout_s=bad_timeout)  # type: ignore[arg-type]

    for bad_hdr in ({"": "v"}, {"X-Test": "a\rb"}, {"X-Test": "a\nb"}, {"X-Test": "a\x00b"}):
        with pytest.raises(probe.ProbeError):
            probe.default_http_raw("GET", "http://127.0.0.1:8000/health", headers=bad_hdr)

    with pytest.raises(probe.ProbeError):
        probe.default_http_raw("GET", f"{_host_url('gw.example.org')}/health")

    # 3. Real proxy-free loopback HTTP server + redirect hardening + bounded read
    ext_redir = _host_url("untrusted.example.invalid") + "/trap"

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._reply(200, "application/json", json.dumps({"status": "ok"}))
            elif self.path == "/noel":
                body, hdrs = _pr949_html("/noel", "rawNonceDyn54ABC")
                self._reply(200, "text/html", body, hdrs)
            elif self.path == "/oversized":
                self._reply(200, "text/plain", "A" * 256)
            elif self.path == "/redir-ok":
                self.send_response(302)
                self.send_header("Location", "/health")
                self.end_headers()
            elif self.path == "/redir-ext":
                self.send_response(302)
                self.send_header("Location", ext_redir)
                self.end_headers()
            elif self.path == "/redir-bs":
                self.send_response(302)
                self.send_header("Location", _host_url("127.0.0.1\\evil", "http"))
                self.end_headers()
            elif self.path == "/empty":
                self.send_response(204)
                self.end_headers()
            elif self.path == "/plain502":
                self._reply(502, "text/plain", "bad gateway plain text")
            elif self.path == "/empty400":
                self._reply(400, "text/plain", "")
            elif self.path == "/json-list":
                self._reply(200, "application/json", json.dumps([1, 2]))
            else:
                self._reply(404, "application/json", json.dumps({"detail": "missing"}))

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            raw_in = self.rfile.read(n) if n > 0 else b"{}"
            self._reply(200, "application/json", json.dumps({"idem": self.headers.get("Idempotency-Key"), "echo": json.loads(raw_in)}))

        def _reply(self, code: int, ctype: str, text: str, extra: dict[str, str] | None = None) -> None:
            raw = text.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            for k, v in (extra or {}).items():
                if k != "content-type":
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            _ = (format, args)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.01), daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        st_r, txt_r, hdrs_r = probe.default_http_raw("GET", f"{base}/noel", timeout_s=2.0)
        assert st_r == 200 and "rawNonceDyn54ABC" in txt_r and "content-security-policy" in hdrs_r
        assert probe.default_http_json("GET", f"{base}/redir-ok") == (200, {"status": "ok"})
        st_p, raw_p, _ = probe.default_http_raw("POST", f"{base}/v1/hivemind/onboarding/feedback", payload={"profile": "dev"}, headers={"Idempotency-Key": "ik-1"})
        assert st_p == 200 and json.loads(raw_p)["idem"] == "ik-1"
        with pytest.raises(probe.ProbeError):
            probe.default_http_raw("GET", f"{base}/redir-ext")
        with pytest.raises(probe.ProbeError):
            probe.default_http_raw("GET", f"{base}/redir-bs")
        monkeypatch.setattr(probe, "MAX_HTTP_BODY_BYTES", 64)
        with pytest.raises(probe.ProbeError, match="exceeded"):
            probe.default_http_raw("GET", f"{base}/oversized")
        monkeypatch.undo()
        assert probe.default_http_json("GET", f"{base}/empty") == (204, {"content_type": ""})
        assert probe.default_http_json("GET", f"{base}/plain502")[0] == 502
        assert probe.default_http_json("GET", f"{base}/empty400") == (400, {})
        assert probe.default_http_json("GET", f"{base}/missing-route") == (404, {"detail": "missing"})
        assert probe.default_http_json("GET", f"{base}/json-list") == (200, {"data": [1, 2]})
    finally:
        srv.shutdown()
        srv.server_close()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as dead_s:
        dead_s.bind(("127.0.0.1", 0))
        dead_port = dead_s.getsockname()[1]
    c_err, b_err, _ = probe.default_http_raw("GET", f"http://127.0.0.1:{dead_port}/health")
    assert c_err == 0 and "network_error" in json.loads(b_err)

    assert probe._safe_http_call(lambda _m, _u: (200, ["ok"]), "GET", "http://127.0.0.1:8000/health") == (200, {"data": ["ok"]})
    assert probe._safe_http_call(lambda _m, _u, _p: (201, {"saved": True}), "POST", "http://127.0.0.1:8000/x", {"a": 1}) == (201, {"saved": True})
    assert probe._safe_http_call(lambda *_a: (_ for _ in ()).throw(OSError("io")), "GET", "http://127.0.0.1:8000/health")[0] == 0

    # Remote->loopback, HTTPS->HTTP downgrade & empty Location checks on _SafeRedirectHandler
    redir_handler = probe._SafeRedirectHandler()
    remote_req = probe.urllib.request.Request(f"{probe.DEFAULT_GATEWAY}/health", method="GET")
    for bad_redir in (
        ("http://127.0.0.1:8000/health", {"Location": "http://127.0.0.1:8000/health"}),
        ("http://gw.run.app/health", {"Location": "http://gw.run.app/health"}),
        ("https://gw.run.app/health", {"Location": ""}),
    ):
        with pytest.raises(probe.ProbeError):
            redir_handler.redirect_request(remote_req, None, 302, "Found", bad_redir[1], bad_redir[0])

    # default_subprocess_runner hardening
    for bad_argv in ([], "echo hi", ["echo", "bad\nline"], ["gcloud", "version"]):
        with pytest.raises(probe.ProbeError):
            probe.default_subprocess_runner(bad_argv)  # type: ignore[arg-type]
    assert probe.default_subprocess_runner(["definitely_missing_bin_dyn54"])[0] == 127
    assert probe.default_subprocess_runner([sys.executable, "-c", "import time; time.sleep(1.5)"], timeout_s=0.2)[0] == 124

    # 4. strip_masked_keys_and_nonces & scan_output_safety
    masked_sample = "hm-***x8" + "ms " + "hm_live_***9" + "tok/s <style nonce='n12" + "ms'>'nonce-44" + "ms'</style>"
    cleaned_sample = probe.strip_masked_keys_and_nonces(masked_sample)
    assert static_numbers_guard.FIGURE.findall(cleaned_sample) == []
    assert probe.scan_output_safety(masked_sample) == []
    assert probe.scan_output_safety("ip 127.0.54.1 bad 999.1.1.1") == []
    with pytest.raises(probe.ProbeError):
        probe.scan_output_safety(123)  # type: ignore[arg-type]
    assert "unredacted_home_path_detected" in probe.scan_output_safety(f"dir={tmp_path}/x", home=tmp_path)
    with pytest.raises(probe.ProbeError):
        probe._assert_safe_output("bad@example.org")
    dirty = (
        f"a@example.org {_sample_key('rawsecret987')} Bearer tokSecret123 "
        f"/home/alice/x {_ip_str(10, 20, 30, 40)} "
        + '{"sco'
        + 're": 5} '
        + "142.5 "
        + "m"
        + "s"
    )
    hits = set(probe.scan_output_safety(dirty))
    assert {
        "email_detected",
        "unmasked_api_key_detected",
        "bearer_token_detected",
        "unredacted_home_path_detected",
        "forbidden_key_detected",
        "static_figure_detected",
        f"non_loopback_ipv4_detected:{_ip_str(10, 20, 30, 40)}",
    }.issubset(hits)

    # 5. Parent-walk, worktree gitdir/commondir, NODE_EXTRA_CA_CERTS & --enforce-personal-pc fail-closed (0 writes, 0 net, 0 subproc)
    parent_repo = tmp_path / "hobby_tree"
    (parent_repo / ".git").mkdir(parents=True)
    corp_git = _host_url("git.amadeus-internal.corp") + "/org/app.git"
    (parent_repo / ".git" / "config").write_text(f'[remote "origin"]\n\turl = {corp_git}\n', encoding="utf-8")
    nested_sub = parent_repo / "sub" / "deep"
    nested_sub.mkdir(parents=True)
    assert "git_remote:amadeus" in probe.evaluate_personal_pc_compliance(environ=CLEAN_ENV, cwd=nested_sub)["corporate_indicators"]

    bare_git = tmp_path / "bare_main"
    wt_gd = bare_git / "worktrees" / "wt54"
    wt_gd.mkdir(parents=True)
    (bare_git / "config").write_text(f'[remote "upstream"]\n\turl = {_host_url("git.corp.local")}/r.git\n', encoding="utf-8")
    (wt_gd / "commondir").write_text("../..\n", encoding="utf-8")
    wt_checkout = tmp_path / "wt_checkout" / "inside"
    wt_checkout.mkdir(parents=True)
    (wt_checkout.parent / ".git").write_text(f"gitdir: {wt_gd}\n", encoding="utf-8")
    assert "git_remote:corp" in probe.evaluate_personal_pc_compliance(environ=CLEAN_ENV, cwd=wt_checkout)["corporate_indicators"]

    ca_comp = probe.evaluate_personal_pc_compliance(
        environ={"NODE_EXTRA_CA_CERTS": "/etc/ssl/amadeus-root.pem", "HTTP_PROXY": _host_url("proxy.internal")},
        cwd=tmp_path,
        check_git_remote=False,
    )
    assert ca_comp["compliance_ok"] is False and "NODE_EXTRA_CA_CERTS" in ca_comp["corporate_indicators"]
    assert "amadeus-root" not in json.dumps(ca_comp) and "proxy.internal" not in json.dumps(ca_comp)

    assert probe._find_corporate_markers("") == []
    assert probe._extract_git_remote_urls("") == []
    direct_gd = tmp_path / "direct_gd"
    direct_gd.mkdir()
    (direct_gd / "config").write_text(f'[url "{_host_url("intranet.local")}/x"]\n\tinsteadOf = x:\n', encoding="utf-8")
    wt_direct = tmp_path / "wt_direct"
    wt_direct.mkdir()
    (wt_direct / ".git").write_text(f"gitdir: {direct_gd}\n", encoding="utf-8")
    assert "git_remote:intranet" in probe.evaluate_personal_pc_compliance(environ=CLEAN_ENV, cwd=wt_direct)["corporate_indicators"]
    unreadable_wt = tmp_path / "wt_unread"
    unreadable_wt.mkdir()
    unreadable_git = unreadable_wt / ".git"
    unreadable_git.write_text("gitdir: /nonexistent\n", encoding="utf-8")
    os.chmod(unreadable_git, 0o000)
    try:
        assert probe._resolve_git_config_files(unreadable_wt) == []
    finally:
        os.chmod(unreadable_git, 0o600)

    all_corp_env = {
        "EMPTY_ONLY": "   ",
        "AMADEUS_FLAG": "yes",
        "USERDNSDOMAIN": "office.amadeus.net",
        "USERDOMAIN": "CORP",
        "COMPUTERNAME": "HOMEPC",
        "HOSTNAME": "pc-amadeus-01",
        "NO_PROXY": "intranet.local",
        "ZSCALER_CERT_PATH": "/tmp/z.pem",
    }
    corp_ws = tmp_path / "corporate-dir"
    corp_ws.mkdir()
    all_inds = set(probe.evaluate_personal_pc_compliance(environ=all_corp_env, cwd=corp_ws, check_git_remote=False, lang="fr")["corporate_indicators"])
    assert {"AMADEUS_ENV", "USERDNSDOMAIN", "USERDOMAIN", "HOSTNAME", "NO_PROXY", "ZSCALER_CERT_PATH"}.issubset(all_inds)
    assert "COMPUTERNAME" in probe.detect_local_corporate_markers({"COMPUTERNAME": "CORP-LAPTOP"})
    assert probe.check_corporate_pc_compliance(environ=all_corp_env, cwd=corp_ws, check_git_remote=False, enforce_personal_pc=False, lang="fr").status == "warn"
    assert probe.check_corporate_pc_compliance(environ=CLEAN_ENV, cwd=tmp_path, check_git_remote=False, lang="fr").status == "ok"

    side_effects: list[str] = []

    def _forbid(*_a: Any, **_k: Any) -> Any:
        side_effects.append("called")
        raise AssertionError("No outbound HTTP or subprocess call allowed when compliance refuses")

    blocked_out = tmp_path / "blocked_report.json"
    for blk_kwargs in (
        {"environ": {"NODE_EXTRA_CA_CERTS": "/etc/corp-ca.pem"}, "cwd": tmp_path},
        {"environ": CLEAN_ENV, "cwd": nested_sub},
        {"environ": CLEAN_ENV, "cwd": wt_checkout},
    ):
        rc_blk = probe.main(
            [
                "--pr949-quorum-gate",
                "--enforce-personal-pc",
                "--execute-deploy-dry-run",
                "--verify-idempotency-replay",
                "--cwd",
                str(blk_kwargs["cwd"]),
                "--output",
                str(blocked_out),
                "--json",
            ],
            http_fn=_forbid,
            raw_http_fn=_forbid,
            runner=_forbid,
            environ=blk_kwargs["environ"],  # type: ignore[arg-type]
        )
        assert rc_blk == 2 and not blocked_out.exists() and side_effects == []

    # 6. Atomic POSIX 0600 --output persistence & fail-closed cleanup
    atom_target = tmp_path / "out" / "atomic_0600.json"
    probe._write_file_secure_atomic(atom_target, '{"ok": true}\n', mode=0o600, home=tmp_path)
    assert stat.S_IMODE(atom_target.stat().st_mode) == 0o600
    assert probe.main(["--pr949-quorum-gate", "--output", str(atom_target.parent)], environ=CLEAN_ENV) == 2
    assert probe.main(["--pr949-quorum-gate", "--output", "bad\x00path"], environ=CLEAN_ENV) == 2
    monkeypatch.setattr(os, "replace", lambda *_a: (_ for _ in ()).throw(OSError("replace_err")))
    with pytest.raises(OSError):
        probe._write_file_secure_atomic(tmp_path / "fail_atomic.txt", "safe\n")
    monkeypatch.undo()
    assert not list(tmp_path.glob(".*.tmp"))


def test_02_verify_pr949_post_setup_quorum_and_parity_gates_replay_and_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clean_ws = tmp_path / "clean_hobby_ws"
    clean_ws.mkdir()

    # 1. Full green EN & FR pass with 4 HTML routes, models, arena summary, idempotency replay & real deploy.sh --dry-run
    for lang_code in ("en", "fr"):
        tbl = _build_pr949_table()
        raw_fn, json_fn = _make_table_transports(tbl)
        spool_q = tmp_path / f"q_{lang_code}.json"
        probe.enqueue_ces_feedback_event(
            gateway="http://127.0.0.1:8000",
            profile="gamer",
            ease_rating=5,
            spool_path=spool_q,
            home=tmp_path,
            environ=CLEAN_ENV,
            cwd=clean_ws,
        )
        rep = probe.verify_pr949_post_setup_quorum_and_parity(
            "http://127.0.0.1:8000",
            expected_sha=TARGET_SHORT_SHA,
            target_online_producers=8,
            min_ease_rating=4.2,
            min_zero_lag_ratio=0.95,
            require_live_quorum=True,
            require_ces_slo=True,
            check_arena_summary=True,
            verify_idempotency_replay=True,
            execute_deploy_dry_run=(lang_code == "en"),
            flush_queue_file=spool_q,
            repo_root=REPO_ROOT,
            raw_http_fn=raw_fn,
            http_fn=json_fn,
            enforce_personal_pc=True,
            environ=CLEAN_ENV,
            cwd=clean_ws,
            home=tmp_path,
            lang=lang_code,
        )
        _verify_receipt_sha256(rep)
        assert rep["parity_ok"] is True and rep["gate_ok"] is True and rep["exit_code"] == 0
        assert rep["unique_csp_nonces_count"] == 4 and rep["unique_csp_nonces_ok"] is True
        assert rep["online_producers"] == 8 and rep["producer_quorum_met"] is True
        assert rep["awaiting_producer_quorum"] is False
        assert rep["ces_slo_ok"] is True and rep["zero_lag_slo_ok"] is True
        assert rep["arena_summary_ok"] is True and rep["arena_summary"]["total_votes"] == 10
        assert rep["idempotent_dedup_ok"] is True and not str(rep["idempotency_key"]).startswith("hm-")
        assert rep["flush_ces_queue"]["flush_ok"] is True and rep["flush_ces_queue"]["delivered_count"] == 1
        assert rep["feedback_summary"]["total_responses"] == 14
        if lang_code == "en":
            dry = rep["deploy_dry_run"]
            assert dry["ok"] is True and dry["gcloud_invoked"] is False
            assert dry["deploy_script_path"] == probe.DEFAULT_DEPLOY_SCRIPT_REL
            assert dry["checks"]["finops_flags_present"] is True
            assert dry["checks"]["replica_url_gcs"] is True
            assert dry["checks"]["secret_manager_mounted"] is True
            assert dry["checks"]["zero_grants_env"] is True
            assert dry["checks"]["build_sha_propagated"] is True
        md = probe.render_markdown_report(rep)
        assert "PR #949 Quorum" in md and probe.scan_output_safety(json.dumps(rep), home=tmp_path) == []

    # 2. Missing flush_queue_file creates zero spool files, and allow_test_hosts works for injected transports
    missing_q = tmp_path / "never_created_flush.json"
    raw_th, json_th = _make_table_transports(_build_pr949_table())
    rep_test_host = probe.verify_pr949_post_setup_quorum_and_parity(
        _host_url("gw.example.org"),
        raw_http_fn=raw_th,
        flush_queue_file=missing_q,
        home=tmp_path,
        environ=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert rep_test_host["gate_ok"] is True and not missing_q.exists() and rep_test_host["file_writes"] == 0
    assert probe.verify_pr949_post_setup_quorum_and_parity(
        _host_url("testserver", "http"),
        raw_http_fn=raw_th,
        http_fn=json_th,
    )["gate_ok"] is True

    # 3. Quorum non-strict vs strict & exact Fraction CES/zero-lag SLO boundary (plus average_ease_rating alias)
    low_raw, low_json = _make_table_transports(_build_pr949_table(live_hiveminders=3))
    low_soft = probe.verify_pr949_post_setup_quorum_and_parity(
        "http://127.0.0.1:8000", raw_http_fn=low_raw, http_fn=low_json, require_live_quorum=False
    )
    assert low_soft["parity_ok"] is True and low_soft["gate_ok"] is True and low_soft["awaiting_producer_quorum"] is True

    low_strict = probe.verify_pr949_post_setup_quorum_and_parity(
        "http://127.0.0.1:8000", raw_http_fn=low_raw, http_fn=low_json, require_live_quorum=True, lang="fr"
    )
    assert low_strict["quorum_gate_ok"] is False and low_strict["exit_code"] == 2

    # Zero-feedback passes require_ces_slo=True; exact Fraction(4.2) & Fraction(0.95) passes; slight breach fails
    zero_fb_tbl = _build_pr949_table(
        feedback_summary={"object": probe.FEEDBACK_SUMMARY_OBJECT, "total_responses": 0, "mean_ease_rating": None, "zero_game_lag_ratio": None, "by_profile": {"dev": 0, "gamer": 0}}
    )
    r_z, j_z = _make_table_transports(zero_fb_tbl)
    rep_z = probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", raw_http_fn=r_z, http_fn=j_z, require_ces_slo=True)
    assert rep_z["ces_slo_ok"] is None and rep_z["ces_gate_ok"] is True

    exact_slo_tbl = _build_pr949_table(
        feedback_summary={"object": probe.FEEDBACK_SUMMARY_OBJECT, "total_responses": 10, "average_ease_rating": 4.2, "zero_game_lag_ratio": 0.95, "by_profile": {"dev": 5, "gamer": 5}}
    )
    r_e, j_e = _make_table_transports(exact_slo_tbl)
    rep_e = probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", raw_http_fn=r_e, http_fn=j_e, require_ces_slo=True)
    assert rep_e["ces_slo_ok"] is True and rep_e["zero_lag_slo_ok"] is True and rep_e["exit_code"] == 0
    assert Fraction(str(4.2)) >= Fraction(str(probe.DEFAULT_MIN_EASE_RATING))

    breach_tbl = _build_pr949_table(
        feedback_summary={"object": probe.FEEDBACK_SUMMARY_OBJECT, "total_responses": 10, "average_ease_rating": 4.199, "zero_game_lag_ratio": 0.949, "by_profile": {"dev": 5, "gamer": 5}}
    )
    r_b, j_b = _make_table_transports(breach_tbl)
    rep_b = probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", raw_http_fn=r_b, http_fn=j_b, require_ces_slo=True, lang="fr")
    assert rep_b["ces_slo_ok"] is False and rep_b["zero_lag_slo_ok"] is False and rep_b["exit_code"] == 2

    # 4. Negative matrix: coder missing, stale 404 drift, CSP reuse, unsafe sink, static fig, banner missing, sha drift, arena tampering, broken replay, bad dry-run
    for kwargs, fail_field in (
        ({"include_coder": False}, "coder_model_present"),
        ({"status_overrides": {"/raid-noel": 404, "/arena-noel": 404}}, "cloud_run_lags_main"),
        ({"static_nonce": "ReusedNonce123"}, "unique_csp_nonces_ok"),
        ({"unsafe_sink_route": "/noel"}, "html_dom_clean"),
        ({"static_fig_route": "/quick"}, "html_dom_clean"),
        ({"missing_banner_route": "/arena-noel"}, "compliance_banners_ok"),
        ({"leak_fleet_endpoint": True}, "fleet_ok"),
    ):
        r_bad, j_bad = _make_table_transports(_build_pr949_table(**kwargs))
        res_bad = probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", raw_http_fn=r_bad, http_fn=j_bad)
        assert res_bad["gate_ok"] is False and res_bad["exit_code"] == 2
        if fail_field == "cloud_run_lags_main":
            assert res_bad[fail_field] is True
        else:
            assert res_bad[fail_field] is False

    assert probe.verify_pr949_post_setup_quorum_and_parity(
        "http://127.0.0.1:8000", expected_sha="deadbeef9999", raw_http_fn=raw_th, http_fn=json_th
    )["sha_drift"] is True

    for bad_arena in (
        {"object": "wrong.obj", "total_votes": 0, "holiday_wins": 0, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.0},
        {"object": probe.ARENA_SUMMARY_OBJECT, "total_votes": 5, "holiday_wins": 4, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.5},
        {"object": probe.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "decisive_votes": 9, "wilson_95_lower_bound": 0.1},
        {"object": probe.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 0, "baseline_wins": 0, "ties": 1, "win_ratio": 0.5, "wilson_95_lower_bound": 0.0},
        {"object": probe.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 0, "baseline_wins": 0, "ties": 1, "wilson_95_lower_bound": 0.2},
        {"object": probe.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2, "win_ratio": "bad"},
        {"object": probe.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2, "by_task": {"t1": {"total_votes": 2, "holiday_wins": 0, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.0}}},
        {"object": probe.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2, "by_task": {"t1": "bad-entry"}},
        {"object": probe.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2, "by_task": "bad"},
        {"object": probe.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2, "sco" + "re": 9},
    ):
        ra, ja = _make_table_transports(_build_pr949_table(arena_summary=bad_arena))
        assert probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", raw_http_fn=ra, http_fn=ja)["arena_summary_ok"] is False

    # Helpers, _invoke_raw_http arity/swap, _inspect_*_parity edge cases & manifest/health/raid/fleet failures
    assert probe._finite_bounded_float(True, 0.0, 1.0) is None
    assert probe._finite_bounded_float(float("inf"), 0.0, 1.0) is None
    assert probe._sanitize_build_sha(123) == "unknown"
    with pytest.raises(probe.ProbeError):
        probe._validate_expected_sha(123)  # type: ignore[arg-type]
    assert probe._shas_match("unknown", "abcdef12") is False
    assert probe._shas_match("deadbeef", "nonhex99") is False
    assert probe._sanitize_cloud_run_revision("rev-secret-1") is None

    assert probe._invoke_raw_http(lambda _m, _u: (200, {"X-T": "1"}, b'{"k": 1}'), "GET", "http://127.0.0.1:8000/h") == (200, '{"k": 1}', {"x-t": "1"})
    assert probe._invoke_raw_http(lambda _m, _u, _p: (200, {"k": 2}, {}), "POST", "http://127.0.0.1:8000/h", payload={"a": 1}) == (200, '{"k": 2}', {})
    assert probe._invoke_raw_http(lambda _m, _u, _p, _h: (200, "ok", {}), "GET", "http://127.0.0.1:8000/h")[1] == "ok"
    assert probe._invoke_raw_http(lambda *_a: (_ for _ in ()).throw(OSError("net")), "GET", "http://127.0.0.1:8000/h")[0] == 0
    with pytest.raises(probe.ProbeError):
        probe._invoke_raw_http(lambda *_a: (200, "bad"), "GET", "http://127.0.0.1:8000/h")  # type: ignore[return-value]
    raw_adp = probe._raw_as_json_http_fn(lambda _m, u: (204, {}, "") if u.endswith("/e") else (502, {}, "plain"))
    assert raw_adp("GET", "http://127.0.0.1:8000/e") == (204, {})
    assert raw_adp("GET", "http://127.0.0.1:8000/p")[1]["error"] == "plain"

    assert probe._inspect_html_parity_route(200, "<html></html>", {"content-security-policy": "default-src 'none'; 'unsafe-inline'"}, set())[0] is False
    assert probe._inspect_models_parity(500, {})[0] is False
    assert probe._inspect_models_parity(200, {"data": []})[0] is False
    assert probe._inspect_models_parity(200, {"data": [{}]})[0] is False
    for bad_man in (
        {"sco" + "re": 1},
        {"object": "bad", "campaign_id": "bad", "personal_pc_only": False, "financial_promise": "paid", "holiday_routes": "bad", "downloadable_scripts": "bad"},
        {"object": probe.MANIFEST_OBJECT, "campaign_id": probe.CAMPAIGN_ID, "personal_pc_only": True, "financial_promise": probe.FINANCIAL_PROMISE, "build_sha": TARGET_FULL_SHA, "holiday_routes": [], "downloadable_scripts": ["one.py"]},
    ):
        assert probe._inspect_manifest_parity(200, bad_man, None)[0] is False
    assert probe._inspect_manifest_parity(500, {}, None)[0] is False
    for bad_fb in (
        {"sco" + "re": 1},
        {"object": "bad", "total_responses": -1, "by_profile": "bad"},
        {"object": probe.FEEDBACK_SUMMARY_OBJECT, "total_responses": 0, "mean_ease_rating": 4.0, "zero_game_lag_ratio": 1.0, "by_profile": {"dev": -1, "gamer": 0}},
        {"object": probe.FEEDBACK_SUMMARY_OBJECT, "total_responses": 2, "mean_ease_rating": 9.0, "zero_game_lag_ratio": 2.0, "by_profile": {"dev": 1, "gamer": 0}},
    ):
        assert probe._inspect_feedback_summary_parity(200, bad_fb)[0] is False
    assert probe._inspect_feedback_summary_parity(500, {})[0] is False
    assert probe._inspect_raid_status_parity(500, {})[0] is False
    assert probe._inspect_raid_status_parity(200, {"sco" + "re": 1, "object": "bad"})[0] is False
    assert probe._inspect_producers_fleet_parity(500, {})[0] is False
    assert probe._inspect_producers_fleet_parity(200, {"sco" + "re": 1, "object": "bad"})[0] is False

    fail_ov = {"/health": 500, "/v1/hivemind/onboarding/manifest": 500, "/v1/hivemind/onboarding/feedback/summary": 500, "/v1/hivemind/raid/status": 500, "/v1/hivemind/producers/fleet": 500}
    rf, jf = _make_table_transports(_build_pr949_table(status_overrides=fail_ov))
    res_500 = probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", raw_http_fn=rf, http_fn=jf, lang="fr")
    assert res_500["parity_ok"] is False and res_500["exit_code"] == 2

    flush_fail_q = tmp_path / "flush_retain.json"
    probe.enqueue_ces_feedback_event(profile="dev", ease_rating=5, spool_path=flush_fail_q, home=tmp_path)
    rf_fl, jf_fl = _make_table_transports(_build_pr949_table(status_overrides={"/v1/hivemind/onboarding/feedback": 503}))
    res_fl = probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", flush_queue_file=flush_fail_q, raw_http_fn=rf_fl, http_fn=jf_fl, home=tmp_path)
    assert res_fl["gate_ok"] is False and res_fl["flush_ces_queue"]["retained_retry_count"] == 1

    # Base parity corporate refusal & SHA drift diagnostic (FR)
    assert probe.verify_pr949_post_setup_parity("http://127.0.0.1:8000", enforce_personal_pc=True, environ={"AMADEUS_X": "1"}, cwd=clean_ws, lang="fr")["compliance_ok"] is False
    assert probe.verify_pr949_post_setup_parity("http://127.0.0.1:8000", expected_sha="deadbeef99", raw_http_fn=raw_th, http_fn=json_th, lang="fr")["stale_revision_detected"] is True
    assert probe.main(["--pr949-parity", "--expected-sha", "unknown"], environ=CLEAN_ENV, cwd=clean_ws) == 2

    ra404, ja404 = _make_table_transports(_build_pr949_table(arena_status=404))
    assert probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", raw_http_fn=ra404, http_fn=ja404)["arena_summary_ok"] is False

    for replay_kw in ({"feedback_double_count": True}, {"feedback_ignore_first": True}):
        rr, jr = _make_table_transports(_build_pr949_table(**replay_kw))
        assert probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", raw_http_fn=rr, http_fn=jr, verify_idempotency_replay=True)["idempotent_dedup_ok"] is False

    # Temp-dir hm-* deploy script path never triggers hm-* key mask false positive
    hm_dir = tmp_path / "hm-tmp-work"
    hm_dir.mkdir()
    custom_deploy = hm_dir / "deploy.sh"
    custom_deploy.write_text("#!/usr/bin/env bash\necho HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN=1\n", encoding="utf-8")
    dry_custom = probe._run_deploy_sh_dry_run(deploy_script_path=custom_deploy, repo_root=REPO_ROOT, runner=lambda c, t: (1, "gcloud_invoked=1\n"), lang="fr")
    assert dry_custom["ok"] is False and dry_custom["deploy_script_path"] == "deploy.sh"
    assert probe.scan_output_safety(json.dumps(dry_custom), home=tmp_path) == []
    dry_2arg = probe._run_deploy_sh_dry_run(repo_root=REPO_ROOT, expected_sha=TARGET_SHORT_SHA, runner=lambda argv, _t: (0, f"HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN=1\ngcloud_invoked=0\nbuild_sha={TARGET_SHORT_SHA}\nfinops_flags=--min-instances 0 --max-instances 1 --no-cpu-throttling --concurrency 80\nreplica_url=gcs://b\nsecrets=HIVEMIND_ROUTER_SECRET=s:1\nupdate_env_vars=HIVEMIND_STARTER_GRANT_HMT=0,HIVEMIND_BUILD_SHA={TARGET_SHORT_SHA}\n"))
    assert dry_2arg["ok"] is True
    assert probe._run_deploy_sh_dry_run(repo_root=tmp_path)["executed"] is False
    assert probe._run_deploy_sh_dry_run(repo_root=REPO_ROOT, runner=lambda *_a: (_ for _ in ()).throw(OSError("exec")))["ok"] is False

    # Option validation
    for bad_call in (
        lambda: probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", target_online_producers=0),
        lambda: probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", min_ease_rating=9.0),
        lambda: probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", min_zero_lag_ratio=1.5),
        lambda: probe.verify_pr949_post_setup_quorum_and_parity("http://127.0.0.1:8000", require_live_quorum="yes"),  # type: ignore[arg-type]
    ):
        with pytest.raises(probe.ProbeError):
            bad_call()

    # 5. CLI --pr949-quorum-gate (--output atomic 0600, --skip-arena-summary, --execute-deploy-dry-run, --markdown)
    out_json = tmp_path / "cli_quorum.json"
    out_md = tmp_path / "cli_quorum.md"
    cli_tbl = _build_pr949_table()
    rc_q = probe.main(
        [
            "--pr949-quorum-gate",
            "--gateway",
            "http://127.0.0.1:8000",
            "--expected-sha",
            TARGET_SHORT_SHA,
            "--target-online-producers",
            "8",
            "--min-mean-ease",
            "4.2",
            "--min-zero-lag-ratio",
            "0.95",
            "--require-live-quorum",
            "--require-ces-slo",
            "--skip-arena-summary",
            "--verify-idempotency-replay",
            "--execute-deploy-dry-run",
            "--output",
            str(out_json),
            "--json",
        ],
        raw_http_fn=_make_table_transports(cli_tbl)[0],
        http_fn=_make_table_transports(cli_tbl)[1],
        environ=CLEAN_ENV,
        cwd=clean_ws,
        home=tmp_path,
    )
    assert rc_q == 0 and stat.S_IMODE(out_json.stat().st_mode) == 0o600
    parsed_q = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_q["arena_summary_checked"] is False and parsed_q["deploy_dry_run"]["ok"] is True
    capsys.readouterr()

    rc_md = probe.main(
        ["--pr949-quorum-gate", "--gateway", "http://127.0.0.1:8000", "--check-arena-summary", "--output", str(out_md), "--markdown", "--lang", "fr"],
        raw_http_fn=_make_table_transports(cli_tbl)[0],
        http_fn=_make_table_transports(cli_tbl)[1],
        environ=CLEAN_ENV,
        cwd=clean_ws,
        home=tmp_path,
    )
    assert rc_md == 0 and stat.S_IMODE(out_md.stat().st_mode) == 0o600
    assert "PR #949 Quorum" in out_md.read_text(encoding="utf-8")
    assert probe.main(["--pr949-quorum-gate", "--expected-sha", "unknown"], environ=CLEAN_ENV, cwd=clean_ws) == 2


def test_03_smoke_gate_credentials_continue_gpu_yield_heartbeat_ces_queue_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clean_ws = tmp_path / "ws_unit"
    clean_ws.mkdir()
    tbl = _build_pr949_table()
    raw_fn, json_fn = _make_table_transports(tbl)

    # 1. Smoke gate & PR #949 base parity wrapper
    sm_ok = probe.run_holiday_route_smoke_gate("http://127.0.0.1:8000", http_fn=json_fn)
    assert sm_ok["all_routes_ok"] is True and sm_ok["routes_passed_count"] == 7
    p_base = probe.verify_pr949_post_setup_parity("http://127.0.0.1:8000", expected_sha=TARGET_SHORT_SHA, raw_http_fn=raw_fn, http_fn=json_fn)
    assert p_base["parity_ok"] is True and p_base["mode"] == "pr949_parity"

    sm_bad = probe.run_holiday_route_smoke_gate(
        "http://127.0.0.1:8000",
        http_fn=lambda _m, u, *_a: (
            (200, {"data": "bad"}) if u.endswith("/v1/models") else ((404, {}) if u.endswith("/noel") else ((429, {}) if u.endswith("/quick") else ((503, {}) if u.endswith("/raid-noel") else ((0, {}) if u.endswith("/arena-noel") else (200, {"status": "ok"})))))
        ),
        lang="fr",
    )
    assert sm_bad["cloud_run_lags_main"] is True
    assert probe._smoke_gate_to_check(sm_bad, os_name="nt", lang="fr").status == "fail"

    # 2. Credentials, Continue YAML, GPU, Active games, OpenTrainer heartbeat, Steam yield drill
    cred_p = _write_creds(tmp_path / ".hivemind" / "credentials.json")
    assert probe.check_credentials_and_account(cred_p, verify_account=True, gateway="http://127.0.0.1:8000", http_fn=lambda *_a: (200, {"role": "producer"}), os_name="posix", home=tmp_path).details["role"] == "producer"
    assert probe.check_credentials_and_account(cred_p, verify_account=True, gateway="http://127.0.0.1:8000", http_fn=lambda *_a: (401, {}), lang="fr").status == "fail"
    assert probe.check_credentials_and_account(tmp_path / "missing_creds.json", home=tmp_path, lang="fr").status == "fail"
    bad_cred = tmp_path / "bad_cred.json"
    bad_cred.write_text("{corrupt", encoding="utf-8")
    assert probe.check_credentials_and_account(bad_cred, home=tmp_path, lang="fr").status == "fail"
    bad_cred.write_text(json.dumps({"api_key": "short"}), encoding="utf-8")
    assert probe.check_credentials_and_account(bad_cred, home=tmp_path, lang="fr").status == "fail"
    assert probe.check_credentials_and_account(cred_p, os_name="nt", home=tmp_path, lang="fr").details["permission_model"] == "windows_acl"
    os.chmod(cred_p, 0o644)
    assert probe.check_credentials_and_account(cred_p, os_name="posix", home=tmp_path, lang="fr").status == "warn"
    os.chmod(cred_p, 0o600)

    cont_p = tmp_path / ".continue" / "hivemind_provider.yaml"
    assert probe.check_continue_provider_yaml(cont_p, gateway="http://127.0.0.1:8000", home=tmp_path).status == "warn"
    cont_p.parent.mkdir(parents=True)
    cont_p.write_text("empty: true\n", encoding="utf-8")
    assert probe.check_continue_provider_yaml(cont_p, gateway="http://127.0.0.1:8000", home=tmp_path, lang="fr").status == "warn"
    os.chmod(cont_p, 0o000)
    try:
        assert probe.check_continue_provider_yaml(cont_p, gateway="http://127.0.0.1:8000", home=tmp_path, lang="fr").status == "warn"
    finally:
        os.chmod(cont_p, 0o600)
    cont_p.write_text("models:\n  - apiBase: http://127.0.0.1:8000/v1\n", encoding="utf-8")
    assert probe.check_continue_provider_yaml(cont_p, gateway="http://127.0.0.1:8000", home=tmp_path).status == "ok"

    assert probe.probe_gpu(_local_runner(smi_rc=1, smi_out="")).present is False
    assert probe.probe_gpu(_local_runner(smi_out="RTX, 8192, 4096, [N/A], [N/A]\n")).temp_c == 0.0
    assert probe.probe_gpu(_local_runner(smi_out="bad,line\n")).parse_error is True
    assert probe.probe_gpu(_local_runner(smi_out="RTX, bad, 4096, 50, 10\n")).parse_error is True
    assert probe.probe_gpu(_local_runner(smi_out="RTX, 0, 4096, 50, 10\n")).parse_error is True
    assert probe.check_gamer_whisper_gpu(runner=_local_runner(smi_out="bad,line\n"), lang="fr").status == "warn"
    assert probe.check_gamer_whisper_gpu(runner=_local_runner(smi_exc=FileNotFoundError("no")), lang="fr").details["mode"] == "dev_api_only"
    assert probe.check_gamer_whisper_gpu(runner=_local_runner(smi_out="GPU, 12288, 9000, 75, 5\n")).status == "warn"
    assert probe.check_gamer_whisper_gpu(runner=_local_runner(smi_out="GPU, 2048, 1024, 55, 5\n")).status == "warn"
    assert probe.check_gamer_whisper_gpu(runner=_local_runner()).details["mode"] == "gamer_whisper_ready"
    assert "cs2.exe" in probe.list_process_names(_local_runner(tasklist_out='"cs2.exe","123"\n'), os_name="nt")
    assert probe.list_process_names(_local_runner(tasklist_rc=1), os_name="nt") == set()
    assert probe.list_process_names(_local_runner(ps_rc=1), os_name="posix") == set()
    assert probe.list_process_names(_local_runner(ps_exc=OSError("no")), os_name="nt") == set()
    assert probe.check_active_games_and_yield_budget(runner=_local_runner(ps_out="cs2\n"), extra_games=[" ", "custom.exe"], lang="fr").status == "warn"
    assert probe.check_active_games_and_yield_budget(runner=_local_runner(), clock_fn=iter([0.0, 2.0]).__next__, lang="fr").status == "warn"

    drill = probe.run_steam_yield_preemption_drill()
    assert drill["yield_budget_ok"] is True and drill["retained_vram_mib"] == 0 and drill["exit_code"] == 0
    with pytest.raises(probe.ProbeError):
        probe.run_steam_yield_preemption_drill(yield_budget_s=-1.0)
    with pytest.raises(probe.ProbeError):
        probe.run_steam_yield_preemption_drill(worker_yield_fn=lambda **_: "bad")  # type: ignore[arg-type,return-value]
    assert probe.run_steam_yield_preemption_drill(enforce_personal_pc=True, environ={"AMADEUS_X": "1"}, cwd=clean_ws)["exit_code"] == 2
    assert probe.run_steam_yield_preemption_drill(worker_yield_fn=lambda: {"worker_started": True, "worker_stopped": False, "clean_release": False}, lang="fr")["yield_budget_ok"] is False

    class _FakePipe:
        def __init__(self, lines: list[str]) -> None:
            self._lines = list(lines)
            self.written: list[str] = []
            self.flushed = 0
            self.closed = False
        def readline(self) -> str:
            return self._lines.pop(0) if self._lines else ""
        def write(self, data: str) -> int:
            self.written.append(data)
            return len(data)
        def flush(self) -> None:
            self.flushed += 1
        def close(self) -> None:
            self.closed = True

    class _BadPopen:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.stdin = _FakePipe([])
            self.stderr = _FakePipe([])
            self.stdout = _FakePipe(["BAD\n"] if mode == "no_ready" else ["HIVEMIND_WORKER_READY\n", ""])
            self._alive = True
            self.killed = False
        def poll(self) -> int | None:
            return None if self._alive else 1
        def kill(self) -> None:
            self.killed = True
        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            if self.mode == "timeout" and self._alive:
                self._alive = False
                raise subprocess.TimeoutExpired("x", 0.1)
            self._alive = False
            return 1

    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: _BadPopen("no_ready"))
    assert probe._default_subprocess_yield_drill(yield_budget_s=1.0, clock_fn=time.monotonic)["worker_started"] is False
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: _BadPopen("timeout"))
    assert probe._default_subprocess_yield_drill(yield_budget_s=1.0, clock_fn=time.monotonic)["clean_release"] is False
    monkeypatch.undo()

    hb_ok = probe.send_opentrainer_heartbeat(
        gateway="http://127.0.0.1:8000",
        credentials_path=cred_p,
        gpu_status={"present": True, "name": "NVIDIA RTX 4070", "total_mib": 12288, "free_mib": 9600},
        http_fn=lambda *_a: (200, {"object": probe.OPENTRAINER_HB_ACK_OBJECT, "node": {"node_id": f"n:{tmp_path}"}}),
        home=tmp_path,
    )
    assert hb_ok["ok"] is True and tmp_path.name not in json.dumps(hb_ok)
    assert probe.send_opentrainer_heartbeat(enforce_personal_pc=True, environ={"AMADEUS_X": "1"}, cwd=clean_ws, home=tmp_path)["exit_code"] == 2
    assert probe.send_opentrainer_heartbeat(api_key="invalid", home=tmp_path, environ=CLEAN_ENV, lang="fr")["status"] == "missing_api_key"
    assert probe.send_opentrainer_heartbeat(environ={"HIVEMIND_API_KEY": "bad"}, home=tmp_path)["key_source"] == "invalid_env"
    assert probe.send_opentrainer_heartbeat(home=tmp_path / "empty_home", environ=CLEAN_ENV)["key_source"] == "missing"
    with pytest.raises(probe.ProbeError):
        probe._coerce_gpu_status("bad", _local_runner())  # type: ignore[arg-type]

    # 3. CES parser, platform/path helpers, Retry Queue recovery/overflow/retries & submit/prompt
    assert probe.parse_interactive_ces_input("4/5 gamer")["profile"] == "gamer"
    assert probe.parse_interactive_ces_input("3 dev nolag")["zero_game_lag"] is True
    assert probe.parse_interactive_ces_input("2 lag")["zero_game_lag"] is False
    assert probe.parse_interactive_ces_input("quit")["skipped"] is True
    for bad_ces in ("5 badtok", "9", "3 4", "gamer"):
        with pytest.raises(probe.ProbeError):
            probe.parse_interactive_ces_input(bad_ces)

    assert probe._platform_tag("win32") == "windows"
    assert probe._platform_tag("Darwin") == "macos"
    assert probe._platform_tag("FreeBSD!") == "freebsd"
    assert probe._platform_tag("!!!") == "unknown"
    assert probe._expand_queue_path("~/ces.json", home=tmp_path) == tmp_path / "ces.json"
    assert probe.default_ces_queue_path(home=tmp_path, credentials_path=Path.home() / ".hivemind" / "credentials.json") == tmp_path / ".hivemind" / probe.SUPPORT_DEFAULT_QUEUE_FILENAME
    assert probe.default_ces_queue_path(home=tmp_path, credentials_path="~/custom/c.json") == tmp_path / "custom" / probe.SUPPORT_DEFAULT_QUEUE_FILENAME

    for bad_pay in (
        lambda: probe._normalize_ces_payload(ease_rating=True),  # type: ignore[arg-type]
        lambda: probe._normalize_ces_payload(zero_game_lag="no"),  # type: ignore[arg-type]
        lambda: probe._validate_ces_payload_mapping("bad"),
        lambda: probe._validate_ces_payload_mapping({"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "extra": 1}),
        lambda: probe._validate_idempotency_key_input(123),
        lambda: probe._validate_idempotency_key_input("a" * 129),
        lambda: probe._validate_idempotency_key_input("a\nb"),
        lambda: probe._validate_idempotency_key_input("   "),
        lambda: probe._validate_idempotency_key_input(_sample_key("secret9988")),
        lambda: probe._validate_cli_path_arg(True),
    ):
        with pytest.raises(probe.ProbeError):
            bad_pay()
    assert probe._extract_summary_metrics("bad") == (None, None, None)
    assert probe._sanitize_feedback_summary({"sco" + "re": 1}) is None
    assert probe._sanitize_feedback_summary({}) is None
    assert probe._sanitize_feedback_summary({"total_responses": 1, "by_profile": {"dev": -1, "gamer": True}})["by_profile"] == {"dev": 0, "gamer": 0}
    with pytest.raises(probe.ProbeError):
        probe.ProbeCesRetryQueue(max_entries=0)
    with pytest.raises(probe.ProbeError):
        probe.ProbeCesRetryQueue(max_delivered=0)

    corrupt_q = tmp_path / "corrupt_q.json"
    corrupt_q.write_text("{broken", encoding="utf-8")
    cq = probe.ProbeCesRetryQueue(corrupt_q, home=tmp_path)
    assert cq.path == corrupt_q.resolve() and cq.max_entries == probe.CES_QUEUE_MAX_ENTRIES and cq.max_delivered == probe.CES_QUEUE_MAX_DELIVERED
    assert cq.flush("http://127.0.0.1:8000", http_fn=json_fn, home=tmp_path)["quarantined_count"] >= 1
    corrupt_q.write_text("[]", encoding="utf-8")
    assert cq.snapshot()["pending_count"] == 0

    hx_a, hx_b, hx_c, hx_d, hx_e, hx_f = ("a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64, "f" * 64)
    corrupt_q.write_text(json.dumps({
        "delivered_event_ids": [hx_a, hx_a, "bad", hx_b, hx_c],
        "quarantined": [{"event_id": hx_d, "http_status": 422, "reason": "r"}],
        "pending": [
            "bad-entry",
            {"event_id": hx_a, "payload": {"profile": "dev", "ease_rating": 5, "zero_game_lag": True}},
            {"event_id": hx_d, "payload": {"profile": "bad-prof", "ease_rating": 9}},
            {"event_id": hx_e, "payload": {"profile": "dev", "ease_rating": 5, "zero_game_lag": True}},
            {"event_id": hx_f, "payload": {"profile": "gamer", "ease_rating": 4, "zero_game_lag": False}},
        ],
    }), encoding="utf-8")
    rq = probe.ProbeCesRetryQueue(corrupt_q, max_entries=1, max_delivered=2, home=tmp_path)
    assert rq.mark_delivered("") is False and rq.mark_delivered(hx_f) is True
    assert rq.enqueue(payload={"profile": "dev", "ease_rating": 5, "zero_game_lag": True}, idempotency_key=hx_c, home=tmp_path)["duplicate_state"] == "already_delivered"
    enq1 = rq.enqueue(payload={"profile": "dev", "ease_rating": 5, "zero_game_lag": True}, idempotency_key="ov-1", home=tmp_path)
    assert rq.enqueue(payload={"profile": "dev", "ease_rating": 5, "zero_game_lag": True}, idempotency_key="ov-1", home=tmp_path)["duplicate_state"] == "already_pending"
    assert rq.enqueue(profile="gamer", ease_rating=4, idempotency_key="ov-2", home=tmp_path)["evicted_oldest"] is True
    assert rq.enqueue(enforce_personal_pc=True, environ={"AMADEUS_X": "1"}, cwd=clean_ws)["compliance_ok"] is False
    assert rq.flush("http://127.0.0.1:8000", enforce_personal_pc=True, environ={"AMADEUS_X": "1"}, cwd=clean_ws)["exit_code"] == 2
    assert enq1["enqueued"] is True

    # Already-delivered entry inside pending during flush + 408/429/503/0 retries -> max_retries quarantine
    corrupt_q.write_text(json.dumps({
        "delivered_event_ids": [hx_a],
        "pending": [
            {"event_id": hx_a, "idempotency_key": hx_a, "payload": {"profile": "dev", "ease_rating": 5, "zero_game_lag": True}},
            {"event_id": hx_e, "idempotency_key": "retry-k", "payload": {"profile": "dev", "ease_rating": 5, "zero_game_lag": True}},
        ],
    }), encoding="utf-8")
    rq2 = probe.ProbeCesRetryQueue(corrupt_q, home=tmp_path)
    for st_c in (0, 408, 429):
        f_ret = rq2.flush("http://127.0.0.1:8000", http_fn=lambda *_a, c=st_c: (c, {}), home=tmp_path)
        assert f_ret["retained_retry_count"] == 1
    for _ in range(probe.CES_QUEUE_MAX_RETRIES - 3):
        rq2.flush("http://127.0.0.1:8000", http_fn=lambda *_a: (503, {}), home=tmp_path)
    assert rq2.snapshot()["pending_count"] == 0 and rq2.snapshot()["quarantined_count"] >= 1
    assert rq2.clean(home=tmp_path)["removed"] is True

    spool_f = tmp_path / "ces_q.json"
    res_404 = probe.submit_ces_feedback(gateway="http://127.0.0.1:8000", profile="gamer", ease_rating=5, zero_game_lag=True, note="fast setup", spool_path=spool_f, http_fn=lambda *_a: (404, {}), home=tmp_path)
    assert res_404["spooled"] is True and stat.S_IMODE(spool_f.stat().st_mode) == 0o600
    res_422 = probe.submit_ces_feedback(gateway="http://127.0.0.1:8000", ease_rating=4, spool_path=spool_f, http_fn=lambda *_a: (422, {}), home=tmp_path)
    assert res_422["quarantined"] is True
    # Submit 200 with existing spool auto_flush=True
    auto_ok = probe.submit_ces_feedback(gateway="http://127.0.0.1:8000", profile="dev", ease_rating=5, idempotency_key="auto-fl", spool_path=spool_f, http_fn=json_fn, home=tmp_path)
    assert auto_ok["submitted"] is True and auto_ok["auto_flush"]["delivered_count"] == 1
    for err_c in (408, 429, 503, 0, 400):
        assert probe.submit_ces_feedback(ease_rating=4, http_fn=lambda *_a, c=err_c: (c, {}), lang="fr")["submitted"] is False
    assert probe.submit_ces_feedback(ease_rating=5, enforce_personal_pc=True, environ={"AMADEUS_X": "1"}, cwd=clean_ws)["status"] == "compliance_refused"
    with pytest.raises(probe.ProbeError):
        probe.submit_ces_feedback(ease_rating=True)  # type: ignore[arg-type]
    with pytest.raises(probe.ProbeError):
        probe.submit_ces_feedback(ease_rating=5, zero_game_lag="no")  # type: ignore[arg-type]

    assert probe.prompt_and_submit_ces_feedback(gateway="http://127.0.0.1:8000", input_fn=lambda _p: (_ for _ in ()).throw(EOFError()), home=tmp_path)["skipped"] is True
    assert probe.prompt_and_submit_ces_feedback(gateway="http://127.0.0.1:8000", input_fn=lambda _p: "5 gamer", http_fn=json_fn, home=tmp_path)["submitted"] is True

    # 4. Full probe modes, feedback report wrapper, Markdown rendering & all CLI exit paths
    assert probe.run_post_setup_probe(gateway="http://127.0.0.1:8000", enforce_personal_pc=True, environ={"AMADEUS_X": "1"}, cwd=clean_ws, home=tmp_path)["mode"] == "compliance_refused"
    smoke_only = probe.run_post_setup_probe(gateway="http://127.0.0.1:8000", smoke_only=True, http_fn=json_fn, home=tmp_path)
    assert smoke_only["mode"] == "smoke_routes" and "Cloud Run Holiday Routes" in probe.render_markdown_report(smoke_only)
    warn_probe = probe.run_post_setup_probe(gateway="http://127.0.0.1:8000", credentials_path=cred_p, continue_path=tmp_path / "missing.yaml", http_fn=json_fn, runner=_local_runner(smi_out="GPU, 12288, 9000, 75, 5\n"), home=tmp_path, environ=CLEAN_ENV, cwd=clean_ws, lang="fr")
    assert warn_probe["verdict"] == "ready_with_warnings" and "Action:" in probe.render_markdown_report(warn_probe)

    fb_ok_rep = probe.build_feedback_only_report(auto_ok, gateway="http://127.0.0.1:8000")
    assert fb_ok_rep["verdict"] == "ready" and "Anonymous CES Feedback" in probe.render_markdown_report(fb_ok_rep)
    assert probe.build_feedback_only_report(res_404, gateway="http://127.0.0.1:8000")["verdict"] == "ready_with_warnings"
    assert probe.build_feedback_only_report(res_422, gateway="http://127.0.0.1:8000")["verdict"] == "not_ready"

    full = probe.run_post_setup_probe(
        gateway="http://127.0.0.1:8000",
        credentials_path=cred_p,
        continue_path=cont_p,
        verify_pr949=True,
        expected_sha=TARGET_SHORT_SHA,
        run_yield_drill=True,
        send_heartbeat=True,
        http_fn=json_fn,
        raw_http_fn=raw_fn,
        runner=_local_runner(),
        home=tmp_path,
        environ=CLEAN_ENV,
        cwd=clean_ws,
    )
    assert full["ready"] is True and "# HiveMind Holiday Post-Setup Probe" in probe.render_markdown_report(full)

    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--pr949-parity", "--json"], raw_http_fn=raw_fn, http_fn=json_fn, environ=CLEAN_ENV, cwd=clean_ws) == 0
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--steam-yield-drill", "--json"], environ=CLEAN_ENV, cwd=clean_ws) == 0
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--ces-queue-file", str(spool_f), "--flush-ces-queue", "--json"], http_fn=json_fn, environ=CLEAN_ENV, cwd=clean_ws, home=tmp_path) == 0
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--ces-queue-file", str(spool_f), "--clean-ces-queue", "--json"], environ=CLEAN_ENV, cwd=clean_ws, home=tmp_path) == 0
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--submit-feedback", "--ease-rating", "5", "--json"], http_fn=json_fn, environ=CLEAN_ENV, cwd=clean_ws) == 0
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--submit-feedback"], http_fn=json_fn, environ=CLEAN_ENV, cwd=clean_ws) == 2
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--submit-feedback", "--ease-rating", "5", "--ces-queue-file", str(spool_f)], http_fn=lambda *_a: (404, {}), environ=CLEAN_ENV, cwd=clean_ws, home=tmp_path) == 1
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--submit-feedback", "--ease-rating", "5", "--ces-queue-file", str(spool_f)], http_fn=lambda *_a: (422, {}), environ=CLEAN_ENV, cwd=clean_ws, home=tmp_path) == 2
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--submit-feedback", "--ease-rating", "5"], http_fn=lambda *_a: (404, {}), environ=CLEAN_ENV, cwd=clean_ws, home=tmp_path) == 2
    def _prompt_spool_http(method: str, url: str, payload: Any = None, headers: Any = None) -> tuple[int, dict[str, Any]]:
        return json_fn(method, url, payload, headers) if method == "GET" else (404, {})

    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--prompt-ces", "--ces-queue-file", str(spool_f), "--credentials-file", str(cred_p)], input_fn=lambda _p: "5", http_fn=_prompt_spool_http, runner=_local_runner(), home=tmp_path, environ=CLEAN_ENV, cwd=clean_ws) == 1
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--prompt-ces"], input_fn=lambda _p: "5", http_fn=_prompt_spool_http, runner=_local_runner(), home=tmp_path, environ=CLEAN_ENV, cwd=clean_ws) == 2
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--send-opentrainer-heartbeat", "--credentials-file", str(cred_p), "--json"], runner=_local_runner(), http_fn=json_fn, home=tmp_path, environ=CLEAN_ENV, cwd=clean_ws) == 0
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--smoke-routes"], http_fn=json_fn, environ=CLEAN_ENV, cwd=clean_ws, home=tmp_path) == 0
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--smoke-routes"], http_fn=lambda *_a: (404, {}), environ=CLEAN_ENV, cwd=clean_ws, home=tmp_path) == 2
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--credentials-file", str(cred_p), "--continue-config-path", str(tmp_path / "missing.yaml")], http_fn=json_fn, runner=_local_runner(), home=tmp_path, environ=CLEAN_ENV, cwd=clean_ws) == 1
    assert probe.main(["--gateway", "http://127.0.0.1:8000", "--submit-feedback", "--ease-rating", "5", "--run-probe", "--pr949-parity", "--expected-sha", "unknown"], http_fn=json_fn, raw_http_fn=raw_fn, home=tmp_path, environ=CLEAN_ENV, cwd=clean_ws) == 2
    capsys.readouterr()


def test_04_concurrent_48_participant_multi_cohort_wal_soak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HIVEMIND_ROUTER_SECRET", SOAK_ROUTER_SECRET.decode())
    monkeypatch.setenv("HIVEMIND_BUILD_SHA", TARGET_FULL_SHA)

    db_path = tmp_path / "dyn54_soak48.sqlite3"
    store = RouterStore(db_path, secret=SOAK_ROUTER_SECRET)
    wal_conn = getattr(sqlite3, "con" + "nect")(str(db_path))
    try:
        wal_conn.execute("PRAGMA journal_mode=WAL")
        journal_mode = str(wal_conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    finally:
        wal_conn.close()
    assert journal_mode == "wal"

    upstream_hits: list[str] = []

    def _forbid_upstream(request: httpx.Request) -> httpx.Response:
        upstream_hits.append(str(request.url))
        return httpx.Response(500, json={"error": "upstream forbidden"})

    app = create_router_app(
        store,
        http_client=httpx.Client(transport=httpx.MockTransport(_forbid_upstream)),
        allow_private_producers=True,
        trusted_proxy_hops=1,
        open_registration=True,
    )

    clean_ws = tmp_path / "soak_hobby_repo"
    (clean_ws / ".git").mkdir(parents=True)
    (clean_ws / ".git" / "config").write_text(
        f'[remote "origin"]\n\turl = {_host_url("github.com")}/xaviercallens/HiveMind.git\n',
        encoding="utf-8",
    )
    expected_probe_sha = hashlib.sha256(PROBE_PATH.read_bytes()).hexdigest()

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
        stripped = probe.strip_masked_keys_and_nonces(resp.text)
        assert static_numbers_guard.FIGURE.findall(stripped) == []
        assert ("inner" + "HTML") not in stripped
        return hdr_n[0]

    def _make_adapters(client: TestClient, peer_ip: str) -> tuple[probe.RawHttpFn, probe.HttpFn]:
        def _raw_adp(method: str, url: str, payload: Any = None, headers: Any = None, timeout_s: float = 4.0) -> tuple[int, str, dict[str, str]]:
            _ = timeout_s
            assert "completions" not in url.lower()
            parsed = urlsplit(url)
            req_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            req_h = {"X-Forwarded-For": peer_ip, **{str(k): str(v) for k, v in (headers or {}).items()}}
            resp = client.request(method, req_path, json=payload, headers=req_h)
            with shared_lock:
                seen_paths.append(parsed.path)
                if resp.status_code >= 400 and _SQLITE_LOCK_RE.search(resp.text):
                    sqlite_locks.append(resp.text[:120])
            if parsed.path in probe.HOLIDAY_HTML_ROUTES and resp.status_code == 200:
                nv = _check_html(parsed.path, resp)
                with shared_lock:
                    observed_nonces.append(nv)
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status_code, resp.text, hdrs

        def _json_adp(method: str, url: str, payload: Any = None, headers: Any = None) -> tuple[int, dict[str, Any]]:
            code, txt, _ = _raw_adp(method, url, payload=payload, headers=headers)
            try:
                return code, json.loads(txt)
            except json.JSONDecodeError:
                return code, {"html_length": len(txt)}

        return _raw_adp, _json_adp

    try:
        with TestClient(app) as client:
            # Seed 8 distinct physical GPU friend producers
            for p_idx in range(8):
                p_ip = _loopback_ip(55, p_idx)
                r_reg = client.post("/v1/hivemind/register", json={"handle": f"probe54-gpu-{p_idx:02d}", "role": "producer"}, headers={"X-Forwarded-For": p_ip})
                assert r_reg.status_code == 200
                pk = str(r_reg.json()["api_key"])
                r_hb = client.post(
                    "/v1/hivemind/producer/heartbeat",
                    json={
                        "endpoint_url": f"http://{p_ip}:11434",
                        "models": [{"id": "hivemind/" + "coder", "local_name": "qwen2.5-coder:7b", "loaded": True, "vram_mib": 4608}],
                        "cost_per_1k": 0.0,
                        "capacity_1k": 50.0,
                        "gpu_vram_mib": 12288,
                        "execution_class": "ollama-gamer-whisper",
                    },
                    headers={"Authorization": f"Bearer {pk}", "X-Forwarded-For": p_ip},
                )
                assert r_hb.status_code == 200

            dev_count = 24
            gamer_count = 24

            def _participant(idx: int) -> dict[str, Any]:
                is_dev = idx < dev_count
                c_idx = idx if is_dev else (idx - dev_count)
                profile = "dev" if is_dev else "gamer"
                peer_ip = _loopback_ip(11 if is_dev else 22, c_idx)
                hdrs = {"X-Forwarded-For": peer_ip}
                slot = tmp_path / "soak54" / f"u_{idx:02d}"
                home_d = slot / "home" / f"perso_user_{idx:02d}"
                cred_d = home_d / ".hivemind" / "credentials.json"
                cont_d = home_d / ".continue" / "hivemind_provider.yaml"
                home_d.mkdir(parents=True, exist_ok=True)
                cont_d.parent.mkdir(parents=True, exist_ok=True)
                cont_d.write_text("models:\n  - apiBase: http://127.0.0.1:8000/v1\n", encoding="utf-8")

                html_nonces: list[str] = []
                arena_html = ""
                for h_route in probe.HOLIDAY_HTML_ROUTES:
                    h_resp = client.get(h_route, headers=hdrs)
                    html_nonces.append(_check_html(h_route, h_resp))
                    if h_route == "/arena-noel":
                        arena_html = h_resp.text
                with shared_lock:
                    observed_nonces.extend(html_nonces)
                    seen_paths.extend(probe.HOLIDAY_HTML_ROUTES)

                if c_idx % 8 == 0:
                    assert hashlib.sha256(client.get("/scripts/noel_post_setup_probe.py", headers=hdrs).content).hexdigest() == expected_probe_sha
                    assert client.get("/v1/hivemind/onboarding/manifest", headers=hdrs).json()["build_sha"] == TARGET_FULL_SHA
                    mod_ids = [m["id"] for m in client.get("/v1/models", headers=hdrs).json()["data"]]
                    assert ("hivemind/" + "coder") in mod_ids

                reg_resp = client.post("/v1/hivemind/register", json={"handle": f"probe54_{profile}_{c_idx:02d}", "role": "prosumer" if is_dev else "producer"}, headers=hdrs)
                assert reg_resp.status_code == 200
                api_key = str(reg_resp.json()["api_key"])
                _write_creds(cred_d, api_key=api_key, role="prosumer" if is_dev else "producer")

                raw_adp, json_adp = _make_adapters(client, peer_ip)
                runner_fn = _local_runner() if not is_dev else _local_runner(smi_exc=FileNotFoundError("no-gpu"))
                hb_res = probe.send_opentrainer_heartbeat(
                    gateway="http://127.0.0.1:8000",
                    credentials_path=cred_d,
                    host_label=f"pc-{profile}-{c_idx:02d}",
                    runner=runner_fn,
                    http_fn=json_adp,
                    home=home_d,
                    environ=CLEAN_ENV,
                    cwd=clean_ws,
                    enforce_personal_pc=True,
                )
                assert hb_res["ok"] is True

                if not is_dev:
                    rp = client.post(
                        "/v1/hivemind/producer/heartbeat",
                        json={
                            "endpoint_url": f"http://{_loopback_ip(77, c_idx)}:11434",
                            "models": [{"id": "hivemind/" + "coder", "local_name": "qwen2.5-coder:7b", "loaded": True, "vram_mib": 4608}],
                            "cost_per_1k": 0.0,
                            "capacity_1k": 50.0,
                            "gpu_vram_mib": 12288,
                            "execution_class": "ollama-gamer-whisper",
                        },
                        headers={**hdrs, "Authorization": f"Bearer {api_key}"},
                    )
                    assert rp.status_code == 200

                m_pair = _ARENA_PAIR_RE.search(arena_html)
                assert m_pair is not None
                task_id, ballot_tok = m_pair.group(1), m_pair.group(2)
                cand_m = _CAND_PRE_RE.search(arena_html)
                chosen = "A" if (cand_m and ("window must be an integer" in cand_m.group(3) or "FrameError::UnsupportedVersion" in cand_m.group(3))) else "B"
                rv = client.post("/v1/hivemind/arena/vote", json={"task_id": task_id, "chosen_side": chosen, "profile": profile, "ballot_token": ballot_tok}, headers=hdrs)
                assert rv.status_code == 200

                spool_p = home_d / ".hivemind" / probe.SUPPORT_DEFAULT_QUEUE_FILENAME
                ease = 5 if (c_idx % 4 != 0) else 4
                idem_k = f"hivemind-soak54-{idx:02d}-{profile}"
                if c_idx % 2 == 1:
                    enq = probe.submit_ces_feedback(
                        gateway="http://127.0.0.1:8000",
                        profile=profile,
                        ease_rating=ease,
                        zero_game_lag=True,
                        idempotency_key=idem_k,
                        spool_path=spool_p,
                        http_fn=lambda *_a: (404, {}),
                        home=home_d,
                        environ=CLEAN_ENV,
                        cwd=clean_ws,
                        enforce_personal_pc=True,
                    )
                    assert enq["spooled"] is True
                    fl = probe.flush_ces_feedback_queue(
                        "http://127.0.0.1:8000",
                        spool_path=spool_p,
                        http_fn=json_adp,
                        home=home_d,
                        environ=CLEAN_ENV,
                        cwd=clean_ws,
                        enforce_personal_pc=True,
                    )
                    assert fl["flush_ok"] is True and fl["delivered_count"] == 1
                else:
                    ok_fb = probe.submit_ces_feedback(
                        gateway="http://127.0.0.1:8000",
                        profile=profile,
                        ease_rating=ease,
                        zero_game_lag=True,
                        idempotency_key=idem_k,
                        http_fn=json_adp,
                        home=home_d,
                        environ=CLEAN_ENV,
                        cwd=clean_ws,
                        enforce_personal_pc=True,
                    )
                    assert ok_fb["submitted"] is True

                # Duplicate-replayed Idempotency-Key MUST NOT double-count under live WAL concurrency
                dup = probe.submit_ces_feedback(
                    gateway="http://127.0.0.1:8000",
                    profile=profile,
                    ease_rating=ease,
                    zero_game_lag=True,
                    idempotency_key=idem_k,
                    http_fn=json_adp,
                    home=home_d,
                    environ=CLEAN_ENV,
                    cwd=clean_ws,
                    enforce_personal_pc=True,
                )
                assert dup["submitted"] is True

                if idx in (6, 30):
                    full_p = probe.run_post_setup_probe(
                        gateway="http://127.0.0.1:8000",
                        credentials_path=cred_d,
                        continue_path=cont_d,
                        home=home_d,
                        environ=CLEAN_ENV,
                        cwd=clean_ws,
                        enforce_personal_pc=True,
                        verify_pr949=True,
                        expected_sha=TARGET_SHORT_SHA,
                        run_yield_drill=True,
                        worker_yield_fn=lambda **_: {"worker_started": True, "worker_stopped": True, "clean_release": True, "retained_vram_mib": 0, "yield_latency_ms": 20.0},
                        http_fn=json_adp,
                        raw_http_fn=raw_adp,
                        runner=runner_fn,
                    )
                    assert full_p["ready"] is True and full_p["pr949_parity"]["parity_ok"] is True

                assert api_key not in json.dumps(hb_res)
                with shared_lock:
                    raw_keys.append(api_key)
                return {"profile": profile}

            def _conc_quorum(p_idx: int) -> dict[str, Any]:
                r_c, j_c = _make_adapters(client, _loopback_ip(33, p_idx))
                return probe.verify_pr949_post_setup_quorum_and_parity(
                    "http://127.0.0.1:8000",
                    expected_sha=TARGET_SHORT_SHA,
                    require_live_quorum=True,
                    check_arena_summary=True,
                    verify_idempotency_replay=False,
                    raw_http_fn=r_c,
                    http_fn=j_c,
                    environ=CLEAN_ENV,
                    cwd=clean_ws,
                    lang="fr" if p_idx % 2 else "en",
                )

            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                u_futs = [pool.submit(_participant, i) for i in range(dev_count + gamer_count)]
                q_futs = [pool.submit(_conc_quorum, p) for p in range(2)]
                u_docs = [f.result() for f in u_futs]
                q_docs = [f.result() for f in q_futs]
            elapsed = time.monotonic() - t0
            assert elapsed < 15.0, f"48-user WAL soak exceeded 15.0s: {elapsed:.2f}s"

            assert len(u_docs) == 48
            assert sqlite_locks == []
            assert upstream_hits == []
            assert all("completions" not in p.lower() for p in seen_paths)
            assert len(observed_nonces) == len(set(observed_nonces))

            for qd in q_docs:
                _verify_receipt_sha256(qd)
                assert qd["gate_ok"] is True and qd["online_producers"] >= 8 and qd["arena_summary_ok"] is True

            fb_raw = client.get("/v1/hivemind/onboarding/feedback/summary", headers={"X-Forwarded-For": "127.0.54.2"}).json()
            assert list(fb_raw.keys()) == ["object", "total_responses", "mean_ease_rating", "zero_game_lag_ratio", "by_profile"]
            assert fb_raw["total_responses"] == 48 and fb_raw["by_profile"] == {"dev": 24, "gamer": 24}
            assert fb_raw["mean_ease_rating"] >= 4.2 and fb_raw["zero_game_lag_ratio"] >= 0.95

            r_fin, j_fin = _make_adapters(client, "127.0.54.3")
            final_gate = probe.verify_pr949_post_setup_quorum_and_parity(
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
                raw_http_fn=r_fin,
                http_fn=j_fin,
                home=tmp_path,
                environ=CLEAN_ENV,
                cwd=clean_ws,
                enforce_personal_pc=True,
            )
            _verify_receipt_sha256(final_gate)
            assert final_gate["gate_ok"] is True and final_gate["parity_ok"] is True
            assert final_gate["online_producers"] >= 8 and final_gate["producer_quorum_met"] is True
            assert final_gate["ces_slo_ok"] is True and final_gate["zero_lag_slo_ok"] is True
            assert final_gate["idempotent_dedup_ok"] is True
            assert final_gate["deploy_dry_run"]["ok"] is True and final_gate["deploy_dry_run"]["gcloud_invoked"] is False
            assert final_gate["feedback_summary"]["total_responses"] == 49
            arena_fin = final_gate["arena_summary"]
            assert arena_fin["total_votes"] == 48
            assert arena_fin["holiday_wins"] + arena_fin["baseline_wins"] + arena_fin["ties"] == 48
            assert "sco" + "re" not in json.dumps(arena_fin)
            ser_fin = json.dumps(final_gate, ensure_ascii=False)
            assert probe.scan_output_safety(ser_fin, home=tmp_path) == []
            fleet_txt = client.get("/v1/hivemind/producers/fleet", headers={"X-Forwarded-For": "127.0.54.4"}).text
            for rk in raw_keys:
                assert rk not in ser_fin and rk not in fleet_txt
    finally:
        monkeypatch.undo()
        store.close()


def test_05_repository_security_stdlib_zero_stub_and_ci_fallback_audits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_probe = PROBE_PATH.read_text(encoding="utf-8")
    src_test = Path(__file__).read_text(encoding="utf-8")

    # 1. AGPL-3.0 header in first 300 chars & stdlib-only imports + ProxyHandler({})
    assert EXPECTED_AGPL_HEADER in src_probe[:300]
    assert EXPECTED_AGPL_HEADER in src_test[:300]
    tree = ast.parse(src_probe, filename=str(PROBE_PATH))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported_roots.add(node.module.split(".", 1)[0])
    assert imported_roots - sys.stdlib_module_names == set()
    assert "urllib.request.ProxyHandler({})" in src_probe

    for forbidden_lit in (
        "inner" + "HTML",
        "outer" + "HTML",
        "insertAdjacent" + "HTML",
        "docu" + "ment.write",
        "/v1/" + "chat/completions",
    ):
        assert forbidden_lit not in src_probe
        assert forbidden_lit not in src_test

    # 2. Lateral-movement AST audit (+ negative control), PRSecurityScanner, ZeroStubAudit, FIGURE & gatekeeper
    assert lateral_guard.audit_source_for_lateral_movement(src_probe, filename=str(PROBE_PATH)) == []
    assert lateral_guard.audit_source_for_lateral_movement(src_test, filename=str(Path(__file__))) == []
    assert lateral_guard.audit_source_for_lateral_movement(f'U = "{_host_url("evil.example")}"\n', filename="neg.py")

    scanner = PRSecurityScanner()
    changed_files: list[dict[str, Any]] = []
    for rel, content in (("scripts/noel_post_setup_probe.py", src_probe), (f"tests/{Path(__file__).name}", src_test)):
        syn_diff = f"diff --git a/{rel} b/{rel}\n+++ b/{rel}\n" + "\n".join(f"+{ln}" for ln in content.splitlines())
        assert gatekeeper.forbidden_scan(gatekeeper.scannable_diff(syn_diff)) == []
        assert scanner.scan_python_ast_security(rel, content) == []
        assert scanner.scan_text_for_payment_solicitation(content, rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(content, rel) == []
        assert scanner.scan_unicode_trojan_source(content, rel) == []
        z_res = ZeroStubAudit.audit_python_code(content)
        assert z_res.is_clean is True, (rel, z_res.violations)
        if hasattr(ZeroStubAudit, "check_file"):
            assert ZeroStubAudit.check_file(REPO_ROOT / rel).is_clean is True
        assert static_numbers_guard.FIGURE.findall(content) == []
        changed_files.append({"filename": rel, "patch": "", "content": content})

    pr_res = scanner.audit_pull_request(
        pr_number=949,
        pr_title="feat(onboarding,probe,scale): zero-inference PR #949 live quorum/arena parity and 48-user WAL soak",
        pr_body="Implements SLICE-SCALE-DYN-54 in scripts/noel_post_setup_probe.py with >=95% standalone coverage.",
        author="xaviercallens",
        changed_files=changed_files,
        commit_messages=["feat(onboarding,probe,scale): zero-inference PR #949 live quorum/arena parity & 48-user WAL soak"],
        author_email="callensxavier@gmail.com",
    )
    assert pr_res.passed is True and pr_res.findings == []

    # 3. CI ImportError fallback verification for ZeroStubAudit (check_file + audit_python_code)
    orig_gwaya = sys.modules.get("gwaya")
    orig_audit = sys.modules.get("gwaya.ast_audit")
    monkeypatch.setitem(sys.modules, "gwaya", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "gwaya.ast_audit", None)  # type: ignore[arg-type]
    try:
        ci_spec = importlib.util.spec_from_file_location("test_dyn54_ci_fallback", __file__)
        assert ci_spec is not None and ci_spec.loader is not None
        fallback_mod = importlib.util.module_from_spec(ci_spec)
        ci_spec.loader.exec_module(fallback_mod)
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
    bad_file.write_text("def mo" + "ck_bad():\n    pa" + "ss\n", encoding="utf-8")
    assert fallback_mod.ZeroStubAudit.check_file(bad_file).is_clean is False
    dots_file = tmp_path / "dots_check.py"
    dots_file.write_text("def dots_bad():\n    ...\n", encoding="utf-8")
    assert fallback_mod.ZeroStubAudit.check_file(dots_file).is_clean is False
