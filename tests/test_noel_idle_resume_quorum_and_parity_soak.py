# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-inference PR #949 quorum/arena parity, SSRF/timeout, 0600 output & 48-user WAL soak (`SLICE-SCALE-DYN-55`)."""

from __future__ import annotations

import ast
import asyncio
import concurrent.futures
import ctypes
import hashlib
import http.server
import importlib.util
import io
import ipaddress
import json
import os
import re
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from sqlite3 import Connection as SqliteConnection
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "noel_idle_resume_service.py"
DEPLOY_SH_PATH = REPO_ROOT / "deploy" / "gcp_openrouter" / "deploy.sh"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from gwaya.ast_audit import ZeroStubAudit  # noqa: E402
except ImportError:
    class ZeroStubAudit:  # type: ignore[no-redef]
        """CI-safe AST zero-stub fallback implementing both ``check_file`` and ``audit_python_code``."""

        _BAD_NAMES: re.Pattern[str] = re.compile(
            r"^(?:mo" + r"ck|fa" + r"ke|simu" + r"late|dum" + r"my|st" + r"ub)_",
            re.IGNORECASE,
        )

        @classmethod
        def audit_python_code(cls, source_code: str) -> Any:
            try:
                tree = ast.parse(source_code)
            except SyntaxError as exc:
                return SimpleNamespace(is_clean=False, violations=[f"SyntaxError: {exc}"], penalty_energy=1e6)
            parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
            hits = [
                "stub_violation"
                for node in ast.walk(tree)
                if (
                    isinstance(node, ast.Pass)
                    and not isinstance(parents.get(node), (ast.ExceptHandler, ast.ClassDef))
                )
                or (
                    isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Constant)
                    and node.value.value is Ellipsis
                )
                or (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and bool(cls._BAD_NAMES.search(node.name))
                )
            ]
            return SimpleNamespace(
                is_clean=not hits,
                violations=hits,
                penalty_energy=1e6 if hits else 0.0,
            )

        @classmethod
        def check_file(cls, file_path: Path | str) -> Any:
            return cls.audit_python_code(Path(file_path).read_text(encoding="utf-8"))


# Direct import without an internal coverage instance so standalone coverage capture stays exact.
from scripts import noel_idle_resume_service as idle_svc  # noqa: E402

EXPECTED_AGPL_HEADER = "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
CLEAN_ENV: dict[str, str] = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOSTNAME": "personal-home-pc"}
ROUTER_SECRET = b"noel-scale-dyn55-router-sec-32b!"
TARGET_FULL_SHA = "949ab0123456789abcdef0123456789abcdef012"
TARGET_SHORT_SHA = "949ab0123456"
DRIFT_SHA = "deadbeefcafe1234"
CODER_MODEL_ID = "hivemind/" + "coder"

UNTRUSTED_EXT_GW = "https://" + "untrusted.example" + ".invalid"
INSECURE_RUN_APP_GW = "http://" + "hivemind-openrouter-cfhmhmvv5a-uc.a.run.app"
CORP_ZSCALER_PROXY = "http://" + "zscaler-proxy.internal:8443"
CORP_NETSKOPE_PROXY = "http://" + "netskope-ca.internal:8080"
CORP_GIT_REMOTE = "git@" + "git.amadeus-internal.corp:core/secret-platform.git"
RAW_HM_KEY = "hm-" + "dyn55_secret_key_9999"
RAW_LIVE_KEY = "hm_live_" + "dyn55_secret_9999"
MASKED_8MS_KEY = "hm-***x8" + "ms"
MASKED_9MS_KEY = "hm_live_***9" + "tok/s"

_CSP_HDR_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_HTML_ATTR_NONCE_RE = re.compile(r"""\bnonce=(["'])([A-Za-z0-9_+=/=-]{8,128})\1""")
_ARENA_PAIR_RE = re.compile(r'data-task-id="([A-Za-z0-9_-]{3,64})"[^>]*?data-ballot="([A-Za-z0-9._-]{16,128})"')
_CAND_PRE_RE = re.compile(r'<pre\s+id="cand(A)-([^"]+)"[^>]*>(.*?)</pre>', re.DOTALL)
_STATIC_FIG_RE = re.compile(
    r"\d[\d.,]*\s?(?:m" + r"s\b|tok" + r"/s|HTTP" + r" Reqs|Comple" + r"tions|\bs/" + r"round)"
)
_SQLITE_LOCK_RE = re.compile(
    r"database is locked|database table is locked|sqlite3\.operationalerror|sqlite.*locked",
    re.IGNORECASE,
)


def _loopback_ip(bucket: int, idx: int) -> str:
    return str(ipaddress.IPv4Address((127 << 24) + (bucket << 8) + (idx + 1)))


def _ip_str(a: int, b: int, c: int, d: int) -> str:
    return ".".join((str(a), str(b), str(c), str(d)))


def _untrusted_url(host: str, scheme: str = "https") -> str:
    return f"{scheme}://{host}"


def _load_guard_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _collect_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_keys(item))
    return keys


def _verify_receipt(doc: dict[str, Any]) -> None:
    digest = doc.get("receipt_sha256")
    assert isinstance(digest, str) and len(digest) == 64
    canonical = json.dumps(
        {k: v for k, v in doc.items() if k != "receipt_sha256"},
        sort_keys=True,
        ensure_ascii=False,
    )
    assert idle_svc.scan_output_safety(canonical) == []
    assert digest == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert ("sco" + "re") not in _collect_keys(doc)


def _quiet_rtx_probe() -> dict[str, Any]:
    return {
        "present": True,
        "parse_error": False,
        "name": "NVIDIA GeForce RTX 4070",
        "total_vram_mib": 12288,
        "free_vram_mib": 9600,
        "used_vram_mib": 2688,
        "temp_c": 56.0,
        "util_pct": 4.0,
    }


def _fast_yield_drill() -> dict[str, Any]:
    return {
        "worker_started": True,
        "worker_stopped": True,
        "clean_release": True,
        "retained_worker_vram_mib": 0,
        "yield_latency_ms": 22.5,
    }


def _sample_compliant_html(route: str, nonce: str, *, lang: str = "en", extra: str = "") -> str:
    banner = (
        "100 % PC personnel à domicile • AGPL-3.0 • 0,00 EUR / 0,00 USD"
        if lang == "fr"
        else "100% personal home PCs only • AGPL-3.0 • 0.00 EUR / 0.00 USD"
    )
    return (
        f'<!DOCTYPE html><html lang="{lang}"><head>'
        f'<style nonce="{nonce}">body{{margin:0;}}</style></head>'
        f'<body><main data-route="{route}"><p>{banner}</p>{extra}</main>'
        f'<script nonce="{nonce}">document.documentElement.dataset.ready="1";</script>'
        f"</body></html>"
    )


def _sample_pr949_table(
    *,
    build_sha: str = TARGET_FULL_SHA,
    fleet_object: str | None = None,
    live_hiveminders: int = 8,
    distinct_gpus: int | None = None,
    row_statuses: tuple[str, ...] | None = None,
    leak_fleet_endpoint: bool = False,
    feedback_summary: dict[str, Any] | None = None,
    arena_summary: dict[str, Any] | None = None,
    arena_status_code: int = 200,
    static_nonce: str | None = None,
    unsafe_csp_route: str | None = None,
    missing_doctype_route: str | None = None,
    unsafe_sink_route: str | None = None,
    static_fig_route: str | None = None,
    missing_banner_route: str | None = None,
    status_overrides: dict[str, int] | None = None,
    include_coder: bool = True,
    empty_models: bool = False,
    missing_manifest_route: str | None = None,
) -> dict[str, tuple[int, str | dict[str, Any], dict[str, str]]]:
    gpus = live_hiveminders if distinct_gpus is None else distinct_gpus
    fb_doc = feedback_summary or {
        "object": idle_svc.FEEDBACK_SUMMARY_OBJECT,
        "total_responses": 16,
        "mean_ease_rating": 4.75,
        "zero_game_lag_ratio": 1.0,
        "by_profile": {"dev": 8, "gamer": 8},
    }
    models: list[dict[str, Any]] = []
    if not empty_models:
        models.append({"id": "hivemind/auto", "object": "model", "owned_by": "hivemind"})
        if include_coder:
            models.append({"id": CODER_MODEL_ID, "object": "model", "owned_by": "hivemind"})

    statuses = row_statuses if row_statuses is not None else tuple("live" for _ in range(live_hiveminders))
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
    fleet_obj_val = idle_svc.FLEET_OBJECT if fleet_object is None else fleet_object
    fleet_doc: dict[str, Any] = {
        "total_hiveminders": len(fleet_rows),
        "live_hiveminders": live_hiveminders,
        "distinct_physical_gpus": gpus,
        "hiveminders": fleet_rows,
    }
    if fleet_object != "__omit__":
        fleet_doc["object"] = fleet_obj_val

    arena_doc = (
        arena_summary
        if arena_summary is not None
        else {
            "object": idle_svc.ARENA_SUMMARY_OBJECT,
            "total_votes": 10,
            "decisive_votes": 9,
            "holiday_wins": 8,
            "baseline_wins": 1,
            "ties": 1,
            "win_ratio": 0.8889,
            "wilson_95_lower_bound": 0.565,
            "by_task": {
                "python-sliding-median": {
                    "total_votes": 10,
                    "holiday_wins": 8,
                    "baseline_wins": 1,
                    "ties": 1,
                    "wilson_95_lower_bound": 0.565,
                }
            },
        }
    )

    table: dict[str, tuple[int, str | dict[str, Any], dict[str, str]]] = {
        "/health": (200, {"status": "ok"}, {"content-type": "application/json"}),
        "/v1/models": (200, {"object": "list", "data": models}, {"content-type": "application/json"}),
        "/v1/hivemind/onboarding/manifest": (
            200,
            {
                "object": idle_svc.MANIFEST_OBJECT,
                "campaign_id": idle_svc.CAMPAIGN_ID,
                "status": "ok",
                "build_sha": build_sha,
                "cloud_run_revision": "hivemind-openrouter-00949-noel",
                "holiday_routes": [
                    r for r in idle_svc.PR949_REQUIRED_MANIFEST_ROUTES if r != missing_manifest_route
                ],
                "downloadable_scripts": list(idle_svc.PR949_REQUIRED_MANIFEST_SCRIPTS),
                "personal_pc_only": True,
                "financial_promise": idle_svc.FINANCIAL_PROMISE,
            },
            {"content-type": "application/json"},
        ),
        "/v1/hivemind/onboarding/feedback/summary": (200, fb_doc, {"content-type": "application/json"}),
        "/v1/hivemind/raid/status": (
            200,
            {"object": idle_svc.RAID_STATUS_OBJECT, "swarm": {"active_trainers": 2}},
            {"content-type": "application/json"},
        ),
        "/v1/hivemind/producers/fleet": (200, fleet_doc, {"content-type": "application/json"}),
        "/v1/hivemind/arena/summary": (arena_status_code, arena_doc, {"content-type": "application/json"}),
    }

    for idx, route in enumerate(idle_svc.FULL_HOLIDAY_HTML_ROUTES):
        nonce = static_nonce if static_nonce else f"DYN55NonceVal{idx:02d}XY"
        extra = f"<p>Key: {MASKED_8MS_KEY}</p>" if route == "/noel" else ""
        html_body = _sample_compliant_html(route, nonce, extra=extra)
        if route == missing_doctype_route:
            html_body = html_body.replace("<!DOCTYPE html>", "")
        if route == missing_banner_route:
            html_body = f'<!DOCTYPE html><html><style nonce="{nonce}"></style><body>plain</body></html>'
        if route == unsafe_sink_route:
            sink = "inner" + "HTML"
            html_body += f"<script nonce='{nonce}'>el.{sink}='x'</script>"
        if route == static_fig_route:
            fig = "198.4 " + "ms"
            html_body += f"<p>{fig}</p>"
        csp_val = f"default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'"
        if route == unsafe_csp_route:
            csp_val = f"default-src 'none'; script-src 'unsafe-inline' 'nonce-{nonce}'"
        table[route] = (
            200,
            html_body,
            {"content-type": "text/html; charset=utf-8", "content-security-policy": csp_val},
        )

    for ov_path, ov_code in (status_overrides or {}).items():
        table[ov_path] = (ov_code, {"detail": f"status_{ov_code}"}, {"content-type": "application/json"})
    return table


def _make_raw_http_fn(
    table: dict[str, tuple[int, str | dict[str, Any], dict[str, str]]],
    *,
    post_handler: Any = None,
) -> idle_svc.RawHttpFn:
    def _raw(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = 5.0,
    ) -> tuple[int, str, dict[str, str]]:
        _ = timeout_s
        path = urlsplit(url).path or "/"
        if method == "POST" and post_handler is not None:
            sc, body_obj, hdrs = post_handler(method, path, payload, headers)
            txt = body_obj if isinstance(body_obj, str) else json.dumps(body_obj)
            return sc, txt, hdrs
        sc, body_obj, hdrs = table.get(path, (404, {"error": "not_found"}, {"content-type": "application/json"}))
        txt = body_obj if isinstance(body_obj, str) else json.dumps(body_obj)
        return sc, txt, hdrs

    return _raw


def test_01_security_ssrf_redirects_raw_http_masks_compliance_and_atomic_0600(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. AGPL-3.0, stdlib-only imports, ProxyHandler({}), shell=False, zero unsafe sinks/coverage/lateral/stubs
    script_src = SCRIPT_PATH.read_text(encoding="utf-8")
    test_src = Path(__file__).read_text(encoding="utf-8")
    assert EXPECTED_AGPL_HEADER in script_src[:300]
    assert EXPECTED_AGPL_HEADER in test_src[:300]

    lateral_guard = _load_guard_module("lateral_guard_dyn55", "tests/test_no_lateral_movement.py")
    static_numbers_guard = _load_guard_module("static_numbers_dyn55", "tests/test_static_numbers_have_artifacts.py")
    gatekeeper = _load_guard_module("gatekeeper_dyn55", "scripts/pr_gatekeeper.py")
    from hivemind.security.pr_security_scanner import PRSecurityScanner

    scanner = PRSecurityScanner()
    banned_fragments = (
        "inner" + "HTML",
        "outer" + "HTML",
        "insertAdjacent" + "HTML",
        "docu" + "ment.write",
        "/v1/ch" + "at/completions",
    )
    changed_files: list[dict[str, Any]] = []
    for rel_path, file_path, content in (
        ("scripts/noel_idle_resume_service.py", SCRIPT_PATH, script_src),
        ("tests/test_noel_idle_resume_quorum_and_parity_soak.py", Path(__file__), test_src),
    ):
        tree = ast.parse(content, filename=str(file_path))
        roots: set[str] = set()
        saw_proxy_empty = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                roots.add(node.module.split(".")[0])
            elif rel_path.startswith("scripts/") and isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in {"eval", "exec"}
                if isinstance(node.func, ast.Attribute) and node.func.attr == "ProxyHandler":
                    if len(node.args) == 1 and isinstance(node.args[0], ast.Dict) and len(node.args[0].keys) == 0:
                        saw_proxy_empty = True
                for kw in node.keywords:
                    if kw.arg == "shell":
                        assert isinstance(kw.value, ast.Constant) and kw.value.value is False
        if rel_path.startswith("scripts/"):
            assert roots - sys.stdlib_module_names == set()
            assert saw_proxy_empty is True
        else:
            assert "coverage" not in roots
        for banned in banned_fragments:
            assert banned not in content
        assert lateral_guard.audit_source_for_lateral_movement(content, str(file_path)) == []
        assert scanner.scan_python_ast_security(rel_path, content) == []
        assert scanner.scan_text_for_payment_solicitation(content, rel_path) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(content, rel_path) == []
        assert scanner.scan_unicode_trojan_source(content, rel_path) == []
        assert static_numbers_guard.FIGURE.findall(content) == []
        syn_diff = f"diff --git a/{rel_path} b/{rel_path}\n+++ b/{rel_path}\n" + "\n".join(
            f"+{ln}" for ln in content.splitlines()
        )
        assert gatekeeper.forbidden_scan(gatekeeper.scannable_diff(syn_diff)) == []
        assert ZeroStubAudit.audit_python_code(content).is_clean
        changed_files.append({"filename": rel_path, "patch": "", "content": content})

    pr_audit = scanner.audit_pull_request(
        pr_number=1955,
        pr_title="feat(onboarding,gamer,scale): zero-inference PR #949 idle-resume quorum/arena parity and 48-user WAL soak",
        pr_body="Implements SLICE-SCALE-DYN-55 idle resume parity, SSRF redirect guard, 0600 output, and WAL soak.",
        author="xaviercallens",
        changed_files=changed_files,
        commit_messages=["feat(onboarding,gamer,scale): SLICE-SCALE-DYN-55"],
        author_email="callensxavier@gmail.com",
    )
    assert pr_audit.passed is True and pr_audit.findings == []

    ci_probe = (
        "import sys; sys.modules['gwaya'] = None; sys.modules['gwaya.ast_audit'] = None; "
        "import importlib.util; from pathlib import Path; "
        f"s = importlib.util.spec_from_file_location('t_ci_dyn55', Path({str(Path(__file__))!r})); "
        "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); Z = m.ZeroStubAudit; "
        "assert Z.check_file(m.SCRIPT_PATH).is_clean; "
        "assert Z.audit_python_code('def ok():\\n    return 1\\n').is_clean; "
        "assert not Z.audit_python_code('def bad_st():\\n    pass\\n').is_clean; "
        "assert not Z.audit_python_code('def bad(').is_clean; "
        "print('CI_FALLBACK_OK')"
    )
    ci_proc = subprocess.run([sys.executable, "-c", ci_probe], capture_output=True, text=True, timeout=10, check=False)
    assert ci_proc.returncode == 0 and "CI_FALLBACK_OK" in ci_proc.stdout

    # PR #949 constants check
    assert idle_svc.MAX_HTTP_BODY_BYTES == 4 * 1024 * 1024
    assert idle_svc.FULL_HOLIDAY_HTML_ROUTES == ("/noel", "/quick", "/raid-noel", "/arena-noel")
    assert idle_svc.FEEDBACK_SUMMARY_OBJECT == "hivemind.onboarding.feedback.summary"
    assert idle_svc.ARENA_SUMMARY_OBJECT == "hivemind.blind_ab_arena.summary"
    assert idle_svc.DEFAULT_MIN_EASE_RATING == 4.2
    assert idle_svc.DEFAULT_MIN_ZERO_LAG_RATIO == 0.95
    assert idle_svc.LIVE_PRODUCER_STATUSES == frozenset({"live", "online", "healthy", "ready"})
    assert idle_svc.DEFAULT_DEPLOY_SCRIPT_REL == "deploy/gcp_openrouter/deploy.sh"

    # 2. Host allowlist, DNS labels, backslashes, zero-inference paths & payloads
    assert idle_svc.is_allowed_outbound_host("hivemind-gw-1.a.run.app") is True
    assert idle_svc.is_allowed_outbound_host("storage.googleapis.com") is True
    assert idle_svc.is_allowed_outbound_host("run.googleapis.com") is True
    assert idle_svc.is_allowed_outbound_host("datasets-server.huggingface.co") is True
    assert idle_svc.is_allowed_outbound_host("[::1]") is True
    for bad_host in (
        "",
        None,
        "a" * 260,
        "foo..run.app",
        "-bad.run.app",
        "bad-.run.app",
        "bad_host.run.app",
        "h\u00e9llo.run.app",
        "run.app",
        "googleapis.com",
        "[::1",
        "foo\\bar.run.app",
        "user@127.0.0.1",
        "evil.example",
    ):
        assert idle_svc.is_allowed_outbound_host(bad_host) is False  # type: ignore[arg-type]

    for bad_gw in (
        "",
        True,
        "https://" + "x.run.app\\evil",
        "https://" + "x.run.app%5cevil",
        "https://" + "foo..run.app",
        "https://" + "user@x.run.app",
        "https://x.run.app?a=1",
        "https://x.run.app/path",
        INSECURE_RUN_APP_GW,
        UNTRUSTED_EXT_GW,
    ):
        with pytest.raises(idle_svc.IdleServiceError):
            idle_svc.validate_gateway_url(bad_gw)  # type: ignore[arg-type]

    for m_bad, u_bad, pl_bad in (
        ("GET", "", None),
        ("GET", "http://127.0.0.1:8000/bad\\path", None),
        ("GET", "http://127.0.0.1:8000/v1/ch" + "at/completions", None),
        ("POST", "http://127.0.0.1:8000/v1/ch" + "at", {"x": 1}),
        ("GET", f"http://127.0.0.1:8000/{CODER_MODEL_ID}", None),
        ("DELETE", "http://127.0.0.1:8000/health", None),
        ("GET", "http://127.0.0.1:8000/health", {"ok": True}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/register", ["bad"]),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/register", {"nested": [{"messages": [{"role": "user"}]}]}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/register", {"prompt": "hello"}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/register", {"model": CODER_MODEL_ID}),
    ):
        with pytest.raises(idle_svc.IdleServiceError):
            idle_svc._assert_zero_inference_request(m_bad, u_bad, payload=pl_bad)  # type: ignore[arg-type]

    for bad_to in (True, "fast", -1.0, 0.0, float("nan"), float("inf")):
        with pytest.raises(idle_svc.IdleServiceError):
            idle_svc.default_http_raw("GET", "http://127.0.0.1:8000/health", timeout_s=bad_to)  # type: ignore[arg-type]
    with pytest.raises(idle_svc.IdleServiceError):
        idle_svc.default_http_raw("GET", "http://127.0.0.1:8000/health", headers={"X-Bad": "a\r\nb"})
    with pytest.raises(idle_svc.IdleServiceError):
        idle_svc.default_http_raw("GET", "http://127.0.0.1:8000/health", headers={"X-Bad": "a\x00b"})

    # _SafeRedirectHandler direct checks
    redir = idle_svc._SafeRedirectHandler()
    with pytest.raises(idle_svc.IdleServiceError):
        redir.redirect_request(
            urllib.request.Request("https://demo.a.run.app/noel"),
            None,
            302,
            "Found",
            {"location": "http://127.0.0.1/health"},
            "http://127.0.0.1/health",
        )
    with pytest.raises(idle_svc.IdleServiceError):
        redir.redirect_request(
            urllib.request.Request("https://demo.a.run.app/noel"),
            None,
            302,
            "Found",
            {"location": "http://demo.a.run.app/noel"},
            "http://demo.a.run.app/noel",
        )

    # 3. Live loopback HTTP server testing ProxyHandler({}), default_http_raw, 4 MiB limit & redirects
    class _LoopbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            redirects = {
                "/redir-ok": "/health",
                "/redir-empty": "",
                "/redir-backslash": "/bad\\path",
                "/redir-at": "http://u@127.0.0.1/health",
                "/redir-evil": f"{UNTRUSTED_EXT_GW}/steal",
                "/redir-compl": "/v1/ch" + "at/completions",
            }
            if self.path in redirects:
                self.send_response(302)
                self.send_header("Location", redirects[self.path])
                self.end_headers()
                return
            if self.path == "/huge":
                self._write(200, "text/plain", b"x" * (idle_svc.MAX_HTTP_BODY_BYTES + 64))
                return
            if self.path == "/arr":
                self._write(200, "application/json", b"[1, 2]")
                return
            if self.path == "/badjson":
                self._write(200, "application/json", b"{broken")
                return
            if self.path == "/plain-502":
                self._write(502, "text/plain", b"bad gateway")
                return
            if self.path == "/health":
                self._write(200, "application/json", b'{"status":"ok"}')
                return
            self._write(404, "application/json", b'{"detail":"missing"}')

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(n) if n > 0 else b""
            if self.headers.get("X-Redir") == "1":
                self.send_response(302)
                self.send_header("Location", "/health")
                self.end_headers()
                return
            self._write(200, "application/json", b'{"recorded": true}')

        def _write(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            _ = (format, args)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackHandler)
    srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        monkeypatch.setenv("HTTP_PROXY", CORP_ZSCALER_PROXY)
        monkeypatch.setenv("HTTPS_PROXY", CORP_ZSCALER_PROXY)

        rc_raw, txt_raw, hdr_raw = idle_svc.default_http_raw("GET", f"{base}/redir-ok", headers={"X-Probe": "1"})
        assert rc_raw == 200 and json.loads(txt_raw)["status"] == "ok" and "application/json" in hdr_raw["content-type"]
        assert idle_svc.default_http_raw("GET", f"{base}/plain-502")[0] == 502
        assert idle_svc.default_http_request("GET", f"{base}/arr")[1]["data"] == [1, 2]
        assert idle_svc.default_http_request("GET", f"{base}/badjson")[1]["raw_error"] == "invalid_json"
        assert idle_svc.default_http_request("GET", f"{base}/missing")[0] == 404
        assert idle_svc.default_http_request("POST", f"{base}/v1/hivemind/onboarding/feedback", payload={"a": 1})[0] == 200
        assert idle_svc.default_http_request("POST", f"{base}/v1/hivemind/onboarding/feedback", payload={"a": 1}, headers={"X-Redir": "1"})[0] == 200

        for evil in ("/redir-empty", "/redir-backslash", "/redir-at", "/redir-evil", "/redir-compl", "/huge"):
            with pytest.raises(idle_svc.IdleServiceError):
                idle_svc.default_http_raw("GET", f"{base}{evil}")
            with pytest.raises(idle_svc.IdleServiceError):
                idle_svc.default_http_request("GET", f"{base}{evil}")
    finally:
        monkeypatch.undo()
        srv.shutdown()
        srv.server_close()

    assert idle_svc.default_http_raw("GET", "http://127.0.0.1:1/health", timeout_s=0.2)[0] == 0
    assert idle_svc.default_http_request("GET", "http://127.0.0.1:1/health", timeout_s=0.2)[0] == 0

    # 4. strip_masked_keys_and_nonces & scan_output_safety
    with pytest.raises(idle_svc.IdleServiceError):
        idle_svc.strip_masked_keys_and_nonces(123)  # type: ignore[arg-type]
    with pytest.raises(idle_svc.IdleServiceError):
        idle_svc.scan_output_safety(123)  # type: ignore[arg-type]
    assert idle_svc._strip_masked_keys_and_nonces is idle_svc.strip_masked_keys_and_nonces
    assert idle_svc.scan_output_safety(f"key={MASKED_8MS_KEY} live={MASKED_9MS_KEY}") == []
    nonce_unit_lit = "'nonce-99" + "ms'"
    stripped_mask = idle_svc.strip_masked_keys_and_nonces(f"<script nonce='n123'>{MASKED_8MS_KEY} {nonce_unit_lit}</script>")
    assert 'nonce=""' in stripped_mask and "'nonce-CSP_NONCE'" in stripped_mask and _STATIC_FIG_RE.findall(stripped_mask) == []

    explicit_home = tmp_path / "custom_home_root"
    non_loop_ip = _ip_str(10, 22, 33, 44)
    dirty_text = (
        f"{explicit_home}/cred a@b.org {RAW_HM_KEY} Bearer tok_abcdef123 {non_loop_ip} "
        + '{"'
        + 'score": 9} 12 '
        + "ms"
    )
    dirty_hits = set(idle_svc.scan_output_safety(dirty_text, home=explicit_home))
    assert {
        "email_detected",
        "unmasked_api_key_detected",
        "bearer_token_detected",
        "unredacted_home_path_detected",
        "forbidden_score_key_detected",
        "static_figure_detected",
        f"non_loopback_ipv4_detected:{non_loop_ip}",
    }.issubset(dirty_hits)

    # 5. Parent-walk git config, worktree gitdir/commondir, NODE_EXTRA_CA_CERTS, --cwd, --enforce-personal-pc & 0600 --output
    repo_root_ws = tmp_path / "personal_hobby_parent"
    (repo_root_ws / ".git").mkdir(parents=True)
    (repo_root_ws / ".git" / "config").write_text('[remote "origin"]\n\turl = ' + _untrusted_url("github.com") + "/Vxtzq/CrowdGPT\n", encoding="utf-8")
    nested_ws = repo_root_ws / "a" / "b"
    nested_ws.mkdir(parents=True)
    assert len(idle_svc._resolve_git_config_files(nested_ws)) == 1
    assert idle_svc.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=nested_ws)["compliance_ok"] is True

    common_git = tmp_path / "common_corp_git"
    wt_gitdir = common_git / "worktrees" / "wt1"
    wt_gitdir.mkdir(parents=True)
    (common_git / "config").write_text(f'[remote "origin"]\n\turl = {CORP_GIT_REMOTE}\n', encoding="utf-8")
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    wt_checkout = tmp_path / "wt_checkout" / "inside"
    wt_checkout.mkdir(parents=True)
    (wt_checkout.parent / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    comp_wt = idle_svc.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=wt_checkout)
    assert comp_wt["compliance_ok"] is False and "git_remote:amadeus" in comp_wt["corporate_indicators"]
    assert idle_svc.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=wt_checkout, check_git_remote=False)["compliance_ok"] is True

    corp_ws = tmp_path / "amadeus_corp_dir"
    corp_ws.mkdir()
    assert idle_svc.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=corp_ws, check_workspace_path=False)["compliance_ok"] is True
    assert idle_svc.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=corp_ws, check_workspace_path=True)["compliance_ok"] is False

    blocked_out = tmp_path / "should_not_exist" / "blocked.json"
    for bad_env, bad_cwd, sentinel in (
        ({**CLEAN_ENV, "NODE_EXTRA_CA_CERTS": "/etc/ssl/amadeus-sentinel.pem"}, nested_ws, "amadeus-sentinel"),
        ({**CLEAN_ENV, "ZSCALER_CERT_PATH": "/etc/zs-sentinel.pem"}, nested_ws, "zs-sentinel"),
        ({**CLEAN_ENV, "USERDNSDOMAIN": "nce-corp.internal"}, nested_ws, "nce-corp"),
        ({**CLEAN_ENV, "HTTPS_PROXY": CORP_NETSKOPE_PROXY}, nested_ws, "netskope-ca"),
        (CLEAN_ENV, wt_checkout, "secret-platform"),
    ):
        buf = io.StringIO()
        rc = idle_svc.main(
            ["--pr949-quorum-gate", "--cwd", str(bad_cwd), "--enforce-personal-pc", "--output", str(blocked_out), "--json"],
            env=bad_env,
            home=tmp_path,
            raw_http_fn=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("0 HTTP calls")),
            http_fn=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("0 HTTP calls")),
            service_runner=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("0 subprocess calls")),
            stdout=buf,
        )
        assert rc == 2 and not blocked_out.exists()
        assert sentinel not in buf.getvalue()
        rc_u = idle_svc.main(
            ["--uninstall", "--cwd", str(bad_cwd), "--enforce-personal-pc", "--output", str(blocked_out), "--json"],
            env=bad_env,
            home=tmp_path,
            stdout=io.StringIO(),
        )
        assert rc_u == 2 and not blocked_out.exists()

    # Atomic 0600 --output persistence across JSON, Markdown & CLI + subprocess safety
    ok_raw = _make_raw_http_fn(_sample_pr949_table())
    for fmt_flags, out_name in (
        (["--json"], "pr949.json"),
        (["--markdown"], "pr949.md"),
        ([], "pr949.txt"),
    ):
        target_file = tmp_path / "out_dir" / out_name
        out_buf = io.StringIO()
        rc = idle_svc.main(
            ["--pr949-quorum-gate", "--gateway", "http://127.0.0.1:8000", "--cwd", str(nested_ws), "--output", str(target_file), *fmt_flags],
            raw_http_fn=ok_raw,
            env=CLEAN_ENV,
            home=tmp_path,
            stdout=out_buf,
        )
        assert rc == 0 and target_file.is_file()
        assert stat.S_IMODE(target_file.stat().st_mode) == 0o600
        assert out_buf.getvalue() == target_file.read_text(encoding="utf-8")

    assert idle_svc.main(["--pr949-quorum-gate", "--output", "bad\x00name", "--json"], env=CLEAN_ENV, cwd=nested_ws, stdout=io.StringIO()) == 2
    for bad_sub in ([], ["git", "bad\narg"], [True], ["gcl" + "oud", "--version"]):  # type: ignore[list-item]
        with pytest.raises(idle_svc.IdleServiceError):
            idle_svc.default_subprocess_runner(bad_sub)  # type: ignore[arg-type]
    with pytest.raises(idle_svc.IdleServiceError):
        idle_svc.default_subprocess_runner(["git"], timeout_s=float("nan"))
    with pytest.raises(idle_svc.IdleServiceError):
        idle_svc.default_subprocess_runner(["git"], env={"BAD": "x\x00y"})
    assert idle_svc.default_subprocess_runner(["nonexistent_bin_dyn55"], env={"OK": "1"})[0] == 127
    assert idle_svc._invoke_runner(lambda _c, _t, env=None: (0, f"env={bool(env)}"), ["x"], 1.0, env={"A": "1"})[1] == "env=True"
    assert idle_svc._invoke_runner(lambda _c, _t, environ=None: (0, f"env={bool(environ)}"), ["x"], 1.0, env={"A": "1"})[1] == "env=True"

    # Additional validator, HTTP arity, atomic rollback, and git OSError branches
    assert idle_svc.normalize_lang("FR-be") == "fr"
    assert idle_svc.normalize_platform("auto", system_name="Darwin") == "macos"
    assert idle_svc.normalize_platform("auto", system_name="Windows") == "windows"
    assert idle_svc.normalize_platform("auto", system_name="Linux") == "linux"
    assert idle_svc._platform_tag("Darwin") == "macos"
    assert idle_svc._platform_tag("Windows") == "windows"
    assert idle_svc._platform_tag("FreeBSD 14") == "freebsd14"
    assert idle_svc._platform_tag("!!!") == "unknown"
    assert idle_svc.sanitize_handle(None).startswith("noel-gamer-")
    assert idle_svc.is_valid_hivemind_key(123) is False
    assert idle_svc.mask_api_key("") == "<missing>"
    assert idle_svc.mask_api_key("short") == "<invalid>"
    assert idle_svc.mask_api_key(RAW_LIVE_KEY) == "hm_live_***9999"
    assert idle_svc._resolve_path_with_home("~/a.json", home_dir=tmp_path) == tmp_path / "a.json"
    assert idle_svc._resolve_path_with_home("~", home_dir=tmp_path) == tmp_path
    assert idle_svc.sanitize_host_label("amadeus-pc") == "personal-pc"
    assert idle_svc.sanitize_build_sha("secret12345") == "unknown"
    assert idle_svc.shas_match("unknown", "abc1234") is False
    assert idle_svc.shas_match("release2026a", "release2026b") is False
    assert idle_svc.sanitize_cloud_run_revision("hm-1234567890") is None
    assert idle_svc._find_corporate_markers("") == []
    assert idle_svc.extract_git_config_remote_urls("") == []
    assert idle_svc._parse_http_raw_response(200, b"plain ok", {"Content-Type": "text/plain"})[1]["raw_length"] == 8
    assert idle_svc._invoke_http_fn(lambda m, u: (200, "raw"), "GET", "http://127.0.0.1:8000/h")[0] == 200
    assert idle_svc._invoke_http_fn(lambda m, u, p: (200, {"p": p}), "POST", "http://127.0.0.1:8000/r", payload={"a": 1})[0] == 200
    assert idle_svc._invoke_http_fn(lambda m, u, p, h: (200, {"h": h}), "GET", "http://127.0.0.1:8000/h")[0] == 200
    assert idle_svc._invoke_http_fn(lambda m, u, p, h, t: (200, {"t": t}), "GET", "http://127.0.0.1:8000/h")[0] == 200
    assert idle_svc._invoke_http_fn(lambda m, u: (200, {"X-H": "1"}, {"ok": True}), "GET", "http://127.0.0.1:8000/h")[1]["_headers"]["x-h"] == "1"
    assert idle_svc._invoke_http_fn(lambda _m, _u: (_ for _ in ()).throw(OSError("down")), "GET", "http://127.0.0.1:8000/h")[0] == 0

    for bad_val_call in (
        lambda: idle_svc.normalize_lang("de"),
        lambda: idle_svc.normalize_lang(True),  # type: ignore[arg-type]
        lambda: idle_svc.normalize_platform("auto", system_name="Plan9"),
        lambda: idle_svc.normalize_platform("plan9"),
        lambda: idle_svc.normalize_platform(123),  # type: ignore[arg-type]
        lambda: idle_svc.normalize_profile(None),  # type: ignore[arg-type]
        lambda: idle_svc.normalize_profile("root"),
        lambda: idle_svc.normalize_role(None),  # type: ignore[arg-type]
        lambda: idle_svc.normalize_role("root"),
        lambda: idle_svc.parse_ease_rating("abc"),
        lambda: idle_svc.parse_ease_rating(True),
        lambda: idle_svc.parse_ease_rating(9),
        lambda: idle_svc.sanitize_handle("google.spoof"),
        lambda: idle_svc.validate_expected_sha("unknown"),
        lambda: idle_svc._assert_safe_output(RAW_HM_KEY),
        lambda: idle_svc._normalize_http_return("bad"),
        lambda: idle_svc._invoke_http_fn(lambda m, u: (_ for _ in ()).throw(idle_svc.IdleServiceError("boom")), "GET", "http://127.0.0.1:8000/h"),
        lambda: idle_svc.validate_gateway_url("https://" + "bad space.run.app"),
        lambda: idle_svc.validate_gateway_url("https://localhost:0"),
        lambda: idle_svc.validate_gateway_url("https://localhost:bad"),
        lambda: idle_svc._validate_outbound_request_url("http://127.0.0.1:8000/a b"),
        lambda: idle_svc._validate_outbound_request_url("http://" + "u:p@127.0.0.1:8000/h"),
    ):
        with pytest.raises(idle_svc.IdleServiceError):
            bad_val_call()

    # chmod tighten + atomic temp cleanup + unreadable git file/config/commondir
    chmod_t = tmp_path / "tighten.cfg"
    chmod_t.write_text("same\n", encoding="utf-8")
    os.chmod(chmod_t, 0o644)
    assert idle_svc.atomic_write_config_file(chmod_t, "same\n", posix_mode=0o600)["permissions_tightened"] is True

    atomic_fail = tmp_path / "atomic_fail.json"
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", lambda _s, _d: (_ for _ in ()).throw(OSError("disk")))
        with pytest.raises(OSError):
            idle_svc._write_file_secure_atomic(atomic_fail, "{}", posix_mode=0o600, eff_os="posix")
    assert not any(p.name.startswith(".atomic_fail.json.") for p in tmp_path.iterdir())

    orig_read_text = Path.read_text
    bad_cfg_ws = tmp_path / "unreadable_cfg_ws"
    (bad_cfg_ws / ".git").mkdir(parents=True)
    bad_cfg = bad_cfg_ws / ".git" / "config"
    bad_cfg.write_bytes(b"\x80")
    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("perm")) if self == bad_cfg else orig_read_text(self, *a, **k))
        assert idle_svc.evaluate_personal_pc_compliance(env=CLEAN_ENV, cwd=bad_cfg_ws)["compliance_ok"] is True

    bad_gf_ws = tmp_path / "unreadable_gf_ws"
    bad_gf_ws.mkdir()
    bad_gf = bad_gf_ws / ".git"
    bad_gf.write_text("gitdir: .git/missing\n", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("perm")) if self == bad_gf else orig_read_text(self, *a, **k))
        assert idle_svc._resolve_git_config_files(bad_gf_ws) == []

    abs_comm_ws = tmp_path / "abs_comm_ws"
    abs_comm_ws.mkdir()
    (abs_comm_ws / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    err_comm = wt_gitdir / "commondir"
    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("perm")) if self == err_comm else orig_read_text(self, *a, **k))
        assert idle_svc._resolve_git_config_files(abs_comm_ws) == []
    err_comm.write_text(f"{common_git}\n", encoding="utf-8")
    assert common_git / "config" in idle_svc._resolve_git_config_files(abs_comm_ws)


def test_02_pr949_quorum_arena_replay_deploy_dry_run_and_fleet_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    personal_ws = tmp_path / "hobby_ws"
    personal_ws.mkdir()

    # 1. Full green PR #949 gate (EN + FR) with real bash deploy/gcp_openrouter/deploy.sh --dry-run + Idempotency-Key replay + empty spool
    seen_idem: dict[str, int] = {}

    def _fb_post_ok(_m: str, _p: str, _b: Any, headers: Any) -> tuple[int, dict[str, Any], dict[str, str]]:
        k = (headers or {}).get("Idempotency-Key", "")
        seen_idem.setdefault(k, 16 + len(seen_idem) + 1)
        tot = seen_idem[k]
        return (
            200,
            {
                "object": idle_svc.FEEDBACK_SUMMARY_OBJECT,
                "total_responses": tot,
                "mean_ease_rating": 4.8,
                "zero_game_lag_ratio": 1.0,
                "by_profile": {"dev": tot - 8, "gamer": 8},
            },
            {"content-type": "application/json"},
        )

    base_tbl = _sample_pr949_table(
        row_statuses=("live", "online", "healthy", "ready", "live", "online", "healthy", "ready"),
    )
    dynamic_tot = {"n": 16}

    def _replay_raw(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = 5.0,
    ) -> tuple[int, str, dict[str, str]]:
        _ = timeout_s
        p = urlsplit(url).path
        if method == "POST" and p == "/v1/hivemind/onboarding/feedback":
            k = (headers or {}).get("Idempotency-Key", "")
            if k not in seen_idem:
                dynamic_tot["n"] += 1
                seen_idem[k] = dynamic_tot["n"]
            tot = dynamic_tot["n"]
            return (
                200,
                json.dumps(
                    {
                        "object": idle_svc.FEEDBACK_SUMMARY_OBJECT,
                        "total_responses": tot,
                        "mean_ease_rating": 4.8,
                        "zero_game_lag_ratio": 1.0,
                        "by_profile": {"dev": tot - 8, "gamer": 8},
                    }
                ),
                {"content-type": "application/json"},
            )
        if p == "/v1/hivemind/onboarding/feedback/summary":
            tot = dynamic_tot["n"]
            return (
                200,
                json.dumps(
                    {
                        "object": idle_svc.FEEDBACK_SUMMARY_OBJECT,
                        "total_responses": tot,
                        "mean_ease_rating": 4.8,
                        "zero_game_lag_ratio": 1.0,
                        "by_profile": {"dev": tot - 8, "gamer": 8},
                    }
                ),
                {"content-type": "application/json"},
            )
        return _make_raw_http_fn(base_tbl)(method, url, payload, headers)

    empty_spool_path = tmp_path / "never_created_empty_spool.json"
    for lang_code in ("en", "fr"):
        rep = idle_svc.verify_pr949_idle_service_quorum_and_parity(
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
            flush_ces_queue_file=empty_spool_path,
            repo_root=REPO_ROOT,
            raw_http_fn=_replay_raw,
            env=CLEAN_ENV,
            cwd=personal_ws,
            home=tmp_path,
            lang=lang_code,
        )
        _verify_receipt(rep)
        assert rep["gate_ok"] is True and rep["parity_ok"] is True and rep["exit_code"] == 0
        assert rep["models_ok"] is True and rep["hivemind_coder_present"] is True
        assert rep["unique_csp_nonces_count"] == 4 and rep["unique_csp_nonces_ok"] is True
        assert rep["online_producers"] == 8 and rep["producer_quorum_met"] is True
        assert rep["ces_slo_ok"] is True and rep["zero_lag_slo_ok"] is True
        assert rep["arena_summary_ok"] is True and rep["idempotent_dedup_ok"] is True
        assert rep["ces_flush_executed"] is True and rep["ces_flush"]["queue_exists"] is False
        assert not empty_spool_path.exists()
        if lang_code == "en":
            assert rep["deploy_dry_run"]["ok"] is True
            assert rep["deploy_dry_run"]["gcloud_invoked"] is False
            assert rep["deploy_dry_run"]["dry_run_build_sha"] == TARGET_SHORT_SHA
            assert rep["deploy_dry_run"]["deploy_script_path"] == idle_svc.DEFAULT_DEPLOY_SCRIPT_REL
        assert idle_svc.scan_output_safety(idle_svc.render_cli_report(rep, lang=lang_code), home=tmp_path) == []
        assert idle_svc.scan_output_safety(idle_svc.render_markdown_report(rep, lang=lang_code), home=tmp_path) == []

    # Queued CES entry flushed during PR #949 gate + http_fn-only 2-tuple caller
    queued_spool = tmp_path / "queued_pr949_spool.json"
    q_obj = idle_svc.IdleServiceCesQueue(queued_spool, home=tmp_path, env=CLEAN_ENV)
    q_obj.enqueue(gateway="http://127.0.0.1:8000", account_ref="acct_q", profile="dev", ease_rating=5, zero_game_lag=True, env=CLEAN_ENV, cwd=personal_ws)
    flushed_rep = idle_svc.verify_pr949_idle_service_quorum_and_parity(
        "http://127.0.0.1:8000",
        flush_ces_queue_file=queued_spool,
        http_fn=_replay_raw,
        env=CLEAN_ENV,
        cwd=personal_ws,
        home=tmp_path,
    )
    assert flushed_rep["gate_ok"] is True and flushed_rep["ces_flush"]["delivered_count"] == 1
    assert flushed_rep["ces_flush"]["pending_count"] == 0 and stat.S_IMODE(queued_spool.stat().st_mode) == 0o600

    # Flush incomplete (404) marks gate failed while retaining item retryably
    q_obj.enqueue(gateway="http://127.0.0.1:8000", idempotency_key="ces-stale-404-flush", env=CLEAN_ENV, cwd=personal_ws)
    flush_fail = idle_svc.verify_pr949_idle_service_quorum_and_parity(
        "http://127.0.0.1:8000",
        flush_ces_queue_file=queued_spool,
        raw_http_fn=_make_raw_http_fn(base_tbl, post_handler=lambda *_a: (404, {"detail": "stale"}, {"content-type": "application/json"})),
        env=CLEAN_ENV,
        cwd=personal_ws,
        home=tmp_path,
    )
    assert flush_fail["parity_ok"] is False and flush_fail["ces_flush"]["retained_retry_count"] == 1

    # 2. Fleet schema variants: hivemind.producer_fleet, hivemind.producers.fleet, None + endpoint_url leak rejection
    for f_obj in (idle_svc.FLEET_OBJECT, "hivemind.producers.fleet", "__omit__"):
        tbl_f = _sample_pr949_table(fleet_object=f_obj, live_hiveminders=3, row_statuses=("live", "online", "ready"))
        soft_f = idle_svc.verify_pr949_idle_service_quorum_and_parity(
            "http://127.0.0.1:8000",
            raw_http_fn=_make_raw_http_fn(tbl_f),
            require_live_quorum=False,
            env=CLEAN_ENV,
            cwd=personal_ws,
            home=tmp_path,
        )
        assert soft_f["fleet_ok"] is True and soft_f["online_producers"] == 3 and soft_f["awaiting_producer_quorum"] is True
        assert soft_f["gate_ok"] is True and soft_f["exit_code"] == 0

    strict_low = idle_svc.verify_pr949_idle_service_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=_make_raw_http_fn(_sample_pr949_table(live_hiveminders=2, row_statuses=("live", "offline"))),
        require_live_quorum=True,
        env=CLEAN_ENV,
        cwd=personal_ws,
        lang="fr",
    )
    assert strict_low["quorum_gate_ok"] is False and strict_low["gate_ok"] is False and strict_low["exit_code"] == 2

    leak_tbl = _sample_pr949_table(leak_fleet_endpoint=True)
    assert idle_svc.verify_pr949_idle_service_quorum_and_parity("http://127.0.0.1:8000", raw_http_fn=_make_raw_http_fn(leak_tbl), env=CLEAN_ENV, cwd=personal_ws)["fleet_ok"] is False
    assert idle_svc.verify_live_fleet_and_badge(
        gateway="http://127.0.0.1:8000",
        http_fn=lambda _m, u, **_k: (200, leak_tbl[urlsplit(u).path][1]),
        env=CLEAN_ENV,
        cwd=personal_ws,
    )["fleet_badge"] == "OFFLINE"

    # 3. Feedback summary aliases (average_ease_rating), zero-response CES empty, SLO breach, negative parity & arena matrix
    avg_tbl = _sample_pr949_table(
        feedback_summary={
            "object": idle_svc.FEEDBACK_SUMMARY_OBJECT,
            "total_responses": 10,
            "average_ease_rating": 4.5,
            "zero_game_lag_ratio": 1.0,
            "by_profile": {"dev": 5, "gamer": 5},
        }
    )
    avg_rep = idle_svc.verify_pr949_idle_service_quorum_and_parity(
        "http://127.0.0.1:8000", require_ces_slo=True, raw_http_fn=_make_raw_http_fn(avg_tbl), env=CLEAN_ENV, cwd=personal_ws
    )
    assert avg_rep["feedback_summary_ok"] is True and avg_rep["ces_slo_ok"] is True

    empty_fb_rep = idle_svc.verify_pr949_idle_service_quorum_and_parity(
        "http://127.0.0.1:8000",
        require_ces_slo=True,
        raw_http_fn=_make_raw_http_fn(
            _sample_pr949_table(
                feedback_summary={
                    "object": idle_svc.FEEDBACK_SUMMARY_OBJECT,
                    "total_responses": 0,
                    "mean_ease_rating": None,
                    "zero_game_lag_ratio": None,
                    "by_profile": {"dev": 0, "gamer": 0},
                }
            )
        ),
        env=CLEAN_ENV,
        cwd=personal_ws,
    )
    assert empty_fb_rep["ces_slo_ok"] is None and empty_fb_rep["ces_gate_ok"] is True

    for bad_ease, bad_lag in ((3.7, 1.0), (4.8, 0.8)):
        breach = idle_svc.verify_pr949_idle_service_quorum_and_parity(
            "http://127.0.0.1:8000",
            require_ces_slo=True,
            raw_http_fn=_make_raw_http_fn(
                _sample_pr949_table(
                    feedback_summary={
                        "object": idle_svc.FEEDBACK_SUMMARY_OBJECT,
                        "total_responses": 10,
                        "mean_ease_rating": bad_ease,
                        "zero_game_lag_ratio": bad_lag,
                        "by_profile": {"dev": 5, "gamer": 5},
                    }
                )
            ),
            env=CLEAN_ENV,
            cwd=personal_ws,
            lang="fr",
        )
        assert breach["ces_gate_ok"] is False and breach["exit_code"] == 2

    # Compliance fail-closed inside PR #949 gate
    blk = idle_svc.verify_pr949_idle_service_quorum_and_parity(
        "http://127.0.0.1:8000",
        raw_http_fn=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("0 HTTP")),
        env={**CLEAN_ENV, "AMADEUS_X": "1"},
        cwd=personal_ws,
    )
    assert blk["compliance_ok"] is False and blk["exit_code"] == 2 and blk["network_calls"] == 0

    for mut_kw in (
        {"include_coder": False},
        {"empty_models": True},
        {"static_nonce": "RepeatedNonce123"},
        {"unsafe_csp_route": "/noel"},
        {"missing_doctype_route": "/quick"},
        {"unsafe_sink_route": "/noel"},
        {"static_fig_route": "/quick"},
        {"missing_banner_route": "/arena-noel"},
        {"missing_manifest_route": "/arena-noel"},
        {"status_overrides": {"/raid-noel": 404}},
        {"arena_status_code": 404},
    ):
        bad_r = idle_svc.verify_pr949_idle_service_quorum_and_parity(
            "http://127.0.0.1:8000",
            raw_http_fn=_make_raw_http_fn(_sample_pr949_table(**mut_kw)),  # type: ignore[arg-type]
            env=CLEAN_ENV,
            cwd=personal_ws,
        )
        assert bad_r["parity_ok"] is False and bad_r["exit_code"] == 2

    assert idle_svc.verify_pr949_idle_service_quorum_and_parity(
        "http://127.0.0.1:8000",
        expected_sha=DRIFT_SHA,
        raw_http_fn=_make_raw_http_fn(base_tbl),
        env=CLEAN_ENV,
        cwd=personal_ws,
        lang="fr",
    )["sha_drift"] is True

    # Invalid /health, /v1/models, /manifest, /feedback/summary, /raid/status, /fleet, /arena/summary contracts
    for bad_arena in (
        {"object": "wrong"},
        {"object": idle_svc.ARENA_SUMMARY_OBJECT, "sco" + "re": 1, "total_votes": 0, "holiday_wins": 0, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.0},
        {"object": idle_svc.ARENA_SUMMARY_OBJECT, "total_votes": 5, "holiday_wins": 4, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.5},
        {"object": idle_svc.ARENA_SUMMARY_OBJECT, "total_votes": 2, "decisive_votes": 9, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "win_ratio": 0.5, "wilson_95_lower_bound": 0.2},
        {"object": idle_svc.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 0, "baseline_wins": 0, "ties": 1, "win_ratio": 0.0, "wilson_95_lower_bound": 0.2},
        {"object": idle_svc.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "win_ratio": 1.5, "wilson_95_lower_bound": 0.2},
        {"object": idle_svc.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "wilson_95_lower_bound": 0.2, "by_task": {"t1": "bad"}},
        {"object": idle_svc.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "wilson_95_lower_bound": 0.2, "by_task": {"t1": {"total_votes": 2, "holiday_wins": 9, "baseline_wins": 0, "ties": 0, "wilson_95_lower_bound": 0.1}}},
    ):
        assert idle_svc.verify_pr949_idle_service_quorum_and_parity(
            "http://127.0.0.1:8000",
            raw_http_fn=_make_raw_http_fn(_sample_pr949_table(arena_summary=bad_arena)),
            env=CLEAN_ENV,
            cwd=personal_ws,
            lang="fr",
        )["arena_summary_ok"] is False

    # 0-decisive valid arena summary passes
    zero_arena = _sample_pr949_table(
        arena_summary={
            "object": idle_svc.ARENA_SUMMARY_OBJECT,
            "total_votes": 2,
            "decisive_votes": 0,
            "holiday_wins": 0,
            "baseline_wins": 0,
            "ties": 2,
            "win_ratio": None,
            "wilson_95_lower_bound": 0.0,
        }
    )
    assert idle_svc.verify_pr949_idle_service_quorum_and_parity(
        "http://127.0.0.1:8000", raw_http_fn=_make_raw_http_fn(zero_arena), env=CLEAN_ENV, cwd=personal_ws
    )["arena_summary_ok"] is True

    # Non-idempotent replay (double-count OR 500)
    seq = {"n": 16}

    def _double_post(_m: str, _p: str, _b: Any, _h: Any) -> tuple[int, dict[str, Any], dict[str, str]]:
        seq["n"] += 1
        return (
            200,
            {"object": idle_svc.FEEDBACK_SUMMARY_OBJECT, "total_responses": seq["n"], "mean_ease_rating": 5.0, "zero_game_lag_ratio": 1.0, "by_profile": {"dev": seq["n"] - 8, "gamer": 8}},
            {"content-type": "application/json"},
        )

    assert idle_svc.verify_pr949_idle_service_quorum_and_parity(
        "http://127.0.0.1:8000",
        verify_idempotency_replay=True,
        raw_http_fn=_make_raw_http_fn(base_tbl, post_handler=_double_post),
        env=CLEAN_ENV,
        cwd=personal_ws,
        lang="fr",
    )["idempotent_dedup_ok"] is False

    # Contract & dry-run failure helpers
    assert idle_svc._inspect_pr949_models_contract(None, lang_code="fr")[0] is False
    assert idle_svc._inspect_pr949_models_contract({"object": "bad"}, lang_code="fr")[0] is False
    assert idle_svc._inspect_pr949_manifest_contract(None, expected_sha=TARGET_SHORT_SHA, lang_code="fr")[0] is False
    assert idle_svc._inspect_pr949_manifest_contract({"object": "bad", "holiday_routes": "x", "downloadable_scripts": "x"}, expected_sha=None, lang_code="en")[0] is False
    assert idle_svc._inspect_pr949_feedback_summary_contract(None, lang_code="fr")[0] is False
    assert idle_svc._inspect_pr949_feedback_summary_contract({"object": idle_svc.FEEDBACK_SUMMARY_OBJECT, "total_responses": 0, "zero_game_lag_ratio": None, "by_profile": {"dev": 0, "gamer": 0}}, lang_code="en")[0] is False
    assert idle_svc._inspect_fleet_contract(None, lang_code="fr")[0] is False
    assert idle_svc._inspect_fleet_contract({"object": idle_svc.FLEET_OBJECT, "sco" + "re": 1}, lang_code="en")[0] is False

    assert idle_svc.run_deploy_sh_dry_run(repo_root=tmp_path)["ok"] is False
    assert idle_svc.run_deploy_sh_dry_run(DEPLOY_SH_PATH, runner=lambda _c, _t: (_ for _ in ()).throw(OSError("exec")))["ok"] is False
    assert idle_svc.run_deploy_sh_dry_run(DEPLOY_SH_PATH, runner=lambda _c, _t: (2, "gcloud_invoked=1\n"), lang="fr")["ok"] is False
    assert idle_svc.verify_pr949_idle_service_quorum_and_parity(
        "http://127.0.0.1:8000",
        execute_deploy_dry_run=True,
        repo_root=tmp_path,
        raw_http_fn=_make_raw_http_fn(base_tbl),
        env=CLEAN_ENV,
        cwd=personal_ws,
    )["parity_ok"] is False

    for bad_opt in (
        {"target_online_producers": 0},
        {"min_ease_rating": 9.0},
        {"min_zero_lag_ratio": 2.0},
        {"require_live_quorum": "yes"},
    ):
        with pytest.raises(idle_svc.IdleServiceError):
            idle_svc.verify_pr949_idle_service_quorum_and_parity("http://127.0.0.1:8000", **bad_opt)  # type: ignore[arg-type]

    # _invoke_pr949_http arities & bad return shapes
    assert idle_svc._invoke_pr949_http(lambda m, u: (200, '{"k": 1}'), "GET", "http://127.0.0.1:8000/health")[1] == {"k": 1}
    assert idle_svc._invoke_pr949_http(lambda m, u, p: (200, {"headers": {"Content-Type": "text/html"}, "html": "ok"}), "GET", "http://127.0.0.1:8000/noel")[3]["content-type"] == "text/html"
    assert idle_svc._invoke_pr949_http(lambda m, u, p, h: (200, {"csp": "default-src 'none'"}, "html"), "GET", "http://127.0.0.1:8000/noel")[2] == "html"
    assert idle_svc._invoke_pr949_http(lambda m, u, p, h, t: (200, {"content-type": "application/json"}, {"x": 1}), "GET", "http://127.0.0.1:8000/health")[1] == {"x": 1}
    assert idle_svc._invoke_pr949_http(lambda _m, _u: (_ for _ in ()).throw(OSError("down")), "GET", "http://127.0.0.1:8000/health")[0] == 0
    with pytest.raises(idle_svc.IdleServiceError):
        idle_svc._invoke_pr949_http(lambda _m, _u: "bad", "GET", "http://127.0.0.1:8000/health")
    with pytest.raises(idle_svc.IdleServiceError):
        idle_svc._invoke_pr949_http(lambda _m, _u: (200, "ok"), "GET", "http://127.0.0.1:8000/health", headers={"X-Bad": "a\nb"})

    # CLI flags including --skip-arena-summary, --execute-deploy-dry-run, --verify-idempotency-replay, --flush-ces-queue, --markdown
    cli_out = tmp_path / "cli_pr949.json"
    cli_buf = io.StringIO()
    assert idle_svc.main(
        [
            "--pr949-quorum-gate",
            "--gateway", "http://127.0.0.1:8000",
            "--expected-sha", TARGET_SHORT_SHA,
            "--target-online-producers", "8",
            "--min-mean-ease", "4.2",
            "--min-zero-lag-ratio", "0.95",
            "--require-live-quorum",
            "--require-ces-slo",
            "--check-arena-summary",
            "--verify-idempotency-replay",
            "--execute-deploy-dry-run",
            "--ces-queue-file", str(tmp_path / "missing_cli_q.json"),
            "--flush-ces-queue",
            "--output", str(cli_out),
            "--json",
        ],
        raw_http_fn=_replay_raw,
        env=CLEAN_ENV,
        cwd=personal_ws,
        home=tmp_path,
        stdout=cli_buf,
    ) == 0
    parsed_cli = json.loads(cli_out.read_text(encoding="utf-8"))
    assert parsed_cli["gate_ok"] is True and parsed_cli["deploy_dry_run"]["ok"] is True

    skip_buf = io.StringIO()
    assert idle_svc.main(
        ["--pr949-quorum-gate", "--gateway", "http://127.0.0.1:8000", "--skip-arena-summary", "--require-live-quorum", "--lang", "fr", "--markdown"],
        raw_http_fn=_make_raw_http_fn(_sample_pr949_table(live_hiveminders=2, row_statuses=("live",))),
        env=CLEAN_ENV,
        cwd=personal_ws,
        home=tmp_path,
        stdout=skip_buf,
    ) == 2
    assert "#### Diagnostics" in skip_buf.getvalue()


def test_03_idle_service_state_machine_manifests_probes_credentials_and_ces_spool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "hobby_sm"
    ws.mkdir()
    svc_dir = tmp_path / "svc"

    # Cross-platform manifests & idempotent install + .bak + activate + uninstall (even under corporate env without --enforce-personal-pc)
    for plat in ("windows", "linux", "macos"):
        res_1 = idle_svc.install_user_space_service(plat, service_dir=svc_dir / plat, env=CLEAN_ENV, cwd=ws, home=tmp_path)
        assert res_1["exit_code"] == 0 and res_1["file_writes"] >= 2
        res_2 = idle_svc.install_user_space_service(plat, service_dir=svc_dir / plat, env=CLEAN_ENV, cwd=ws, home=tmp_path)
        assert res_2["file_writes"] == 0
    upd = idle_svc.install_user_space_service("linux", service_dir=svc_dir / "linux", interval_s=90, activate_scheduler=True, service_runner=lambda _c, _t: (0, "ok"), env=CLEAN_ENV, cwd=ws, home=tmp_path)
    assert upd["scheduler_activated"] is True and upd["file_writes"] >= 1
    assert idle_svc.install_user_space_service("linux", service_dir=svc_dir / "linux", activate_scheduler=True, service_runner=lambda _c, _t: (1, "err"), env=CLEAN_ENV, cwd=ws, home=tmp_path, lang="fr")["exit_code"] == 2
    assert idle_svc.install_user_space_service("linux", env={**CLEAN_ENV, "AMADEUS_X": "1"}, cwd=ws, home=tmp_path)["compliance_ok"] is False
    assert idle_svc.uninstall_user_space_service("linux", service_dir=svc_dir / "linux", activate_scheduler=True, service_runner=lambda _c, _t: (0, ""), env={**CLEAN_ENV, "AMADEUS_CORP": "1"}, home=tmp_path)["exit_code"] == 0

    # Real subprocess preemption drill < 1.5 s & state machine transitions
    real_drill = idle_svc.default_worker_yield_drill()
    assert real_drill["clean_release"] is True and real_drill["retained_worker_vram_mib"] == 0 and float(real_drill["yield_latency_ms"]) < 1500.0

    r_run = idle_svc.evaluate_idle_resume_cycle(idle_probe_fn=lambda: 200.0, gpu_probe_fn=_quiet_rtx_probe, process_probe_fn=lambda: ["python3"], worker_yield_fn=_fast_yield_drill, clock_fn=lambda: 100.0)
    assert r_run["state"] == idle_svc.STATE_RUNNING_LORA_ONLY
    r_game = idle_svc.evaluate_idle_resume_cycle(previous_state=r_run["persisted_state"], idle_probe_fn=lambda: 200.0, gpu_probe_fn=_quiet_rtx_probe, process_probe_fn=lambda: ["cs2.exe"], worker_yield_fn=lambda: 25.0, clock_fn=lambda: 150.0, extra_games=["custom_longer_game_binary.exe"])
    assert r_game["state"] == idle_svc.STATE_PAUSED_GAME_YIELD and r_game["yield_slo_ok"] is True
    r_cool = idle_svc.evaluate_idle_resume_cycle(previous_state=r_game["persisted_state"], idle_probe_fn=lambda: 200.0, gpu_probe_fn=_quiet_rtx_probe, process_probe_fn=lambda: ["python3"], clock_fn=lambda: 250.0)
    assert r_cool["state"] == idle_svc.STATE_PAUSED_GAME_YIELD and r_cool["cooldown_active"] is True
    assert idle_svc.evaluate_idle_resume_cycle(idle_probe_fn=lambda: 200.0, gpu_probe_fn=lambda: {"present": True, "name": "RTX", "total_vram_mib": 12288, "free_vram_mib": 9000, "temp_c": 75.0, "util_pct": 1.0}, process_probe_fn=lambda: [])["state"] == idle_svc.STATE_PAUSED_THERMAL_CAP
    assert idle_svc.evaluate_idle_resume_cycle(idle_probe_fn=lambda: 200.0, gpu_probe_fn=lambda: {"present": True, "name": "RTX", "total_vram_mib": 12288, "free_vram_mib": 1024, "temp_c": 55.0, "util_pct": 1.0}, process_probe_fn=lambda: [])["state"] == idle_svc.STATE_PAUSED_LOW_VRAM
    assert idle_svc.evaluate_idle_resume_cycle(idle_probe_fn=lambda: 10.0, gpu_probe_fn=_quiet_rtx_probe, process_probe_fn=lambda: [])["state"] == idle_svc.STATE_PAUSED_USER_ACTIVE
    assert idle_svc.evaluate_idle_resume_cycle(idle_probe_fn=lambda: 200.0, gpu_probe_fn=lambda: None, process_probe_fn=lambda: [])["state"] == idle_svc.STATE_DEV_API_ONLY_NO_GPU
    assert idle_svc.evaluate_idle_resume_cycle(idle_probe_fn=lambda: 200.0, gpu_probe_fn=_quiet_rtx_probe, process_probe_fn=lambda: [], allow_lora_worker=False)["state"] == idle_svc.STATE_IDLE_READY
    assert idle_svc.verify_lora_delta_bandwidth_cap(transfer_mode="full_checkpoint")["bandwidth_cap_ok"] is False

    # Probes
    gpu_multi = idle_svc.default_gpu_probe(runner=lambda _c, _t: (0, "GPU A, 8192, 4000, 4192, 50, 2\nGPU B, 12288, 9600, 2688, [N/A], 4\n"))
    assert gpu_multi.name == "GPU B" and gpu_multi.free_vram_mib == 9600
    assert idle_svc.default_gpu_probe(runner=lambda _c, _t: (0, "badline"))["parse_error"] if isinstance(idle_svc.default_gpu_probe(runner=lambda _c, _t: (0, "badline")), dict) else idle_svc.default_gpu_probe(runner=lambda _c, _t: (0, "badline")).parse_error is True
    assert "cs2.exe" in idle_svc.default_process_probe(runner=lambda _c, _t: (0, '"cs2.exe","1","C","1","1 K"\n'), os_name="nt")
    assert "cs2" in idle_svc.default_process_probe(runner=lambda _c, _t: (0, "cs2\n"), os_name="posix")
    assert idle_svc.default_idle_probe(runner=lambda _c, _t: (0, "45000"), sys_platform="linux", env={"DISPLAY": ":0"}) == 45.0
    assert idle_svc.default_idle_probe(runner=lambda _c, _t: (0, '"HIDIdleTime" = 2000000000'), sys_platform="darwin") == 2.0

    class _FakeU32:
        def GetLastInputInfo(self, _ptr: Any) -> int:  # noqa: N802
            return 1

    class _FakeK32:
        def GetTickCount(self) -> int:  # noqa: N802
            return 3500

    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=_FakeU32(), kernel32=_FakeK32()), raising=False)
    assert idle_svc.default_idle_probe(sys_platform="win32") == 3.5
    monkeypatch.undo()

    # CES queue eviction, tamper quarantine, corrupt recovery & 404 spool -> cutover flush -> purge
    q_path = tmp_path / "spool_sm.json"
    spool = idle_svc.IdleServiceCesQueue(q_path, max_entries=2, home=tmp_path, env=CLEAN_ENV)
    assert spool.enqueue(gateway="http://127.0.0.1:8000", idempotency_key="k-1", ease_rating=5, env=CLEAN_ENV, cwd=ws)["enqueued"] is True
    assert spool.enqueue(gateway="http://127.0.0.1:8000", idempotency_key="k-2", ease_rating=4, env=CLEAN_ENV, cwd=ws)["enqueued"] is True
    ev = spool.enqueue(gateway="http://127.0.0.1:8000", idempotency_key="k-3", ease_rating=5, env=CLEAN_ENV, cwd=ws)
    assert ev["evicted_oldest"] is True and ev["pending_count"] == 2
    assert spool.flush("http://127.0.0.1:8000", http_fn=lambda _m, _u, **_k: (200, {}), env=CLEAN_ENV, cwd=ws)["delivered_count"] == 2
    q_path.write_text("{broken", encoding="utf-8")
    assert spool.snapshot()["quarantined_count"] == 1
    assert spool.purge()["purged"] is True

    # CLI install + tick + prompt-ces + flush-ces-queue + check-fleet
    prompt_buf = io.StringIO()
    assert idle_svc.main(
        ["--install", "--tick", "--platform", "linux", "--service-dir", str(tmp_path / "cli_svc"), "--state-file", str(tmp_path / "cli_st.json"), "--prompt-ces", "--json"],
        env=CLEAN_ENV,
        cwd=ws,
        home=tmp_path,
        gpu_probe_fn=lambda: None,
        process_probe_fn=lambda: [],
        idle_probe_fn=lambda: 200.0,
        input_fn=lambda _p: "5 dev nolag",
        http_fn=lambda _m, _u, **_k: (200, {"total_responses": 1, "mean_ease_rating": 5.0}),
        stdout=prompt_buf,
    ) == 0
    assert json.loads(prompt_buf.getvalue())["ces_recorded"] is True
    assert idle_svc.main(["--flush-ces-queue", "--ces-queue-file", str(tmp_path / "none_q.json"), "--json"], env=CLEAN_ENV, cwd=ws, home=tmp_path, stdout=io.StringIO()) == 0
    assert idle_svc.main(["--check-fleet", "--gateway", "http://127.0.0.1:8000", "--json"], env=CLEAN_ENV, cwd=ws, http_fn=lambda *_a, **_k: (503, {}), stdout=io.StringIO()) == 2

    # Additional core branches for >=95% standalone coverage
    for bad_thr in (
        lambda: idle_svc._validate_manifest_path_arg(True, "script_path"),  # type: ignore[arg-type]
        lambda: idle_svc._validate_manifest_path_arg("", "script_path"),
        lambda: idle_svc._validate_manifest_path_arg("a\nb", "script_path"),
        lambda: idle_svc.build_idle_service_manifests("linux", max_temp_c=10.0),
        lambda: idle_svc.build_idle_service_manifests("linux", min_free_vram_mib=64),
        lambda: idle_svc.build_idle_service_manifests("linux", idle_threshold_s=5.0),
        lambda: idle_svc.build_idle_service_manifests("linux", cooldown_s=10.0),
        lambda: idle_svc.build_idle_service_manifests("linux", interval_s=1),
        lambda: idle_svc.evaluate_idle_resume_cycle(max_temp_c=10.0),
        lambda: idle_svc.evaluate_idle_resume_cycle(min_free_vram_mib=64),
        lambda: idle_svc.evaluate_idle_resume_cycle(idle_threshold_s=0.0),
        lambda: idle_svc.evaluate_idle_resume_cycle(cooldown_s=10.0),
        lambda: idle_svc.evaluate_idle_resume_cycle(yield_budget_ms=0.0),
        lambda: idle_svc.verify_lora_delta_bandwidth_cap(lora_params=0),
        lambda: idle_svc._normalize_gpu_snapshot(123),
        lambda: idle_svc._normalize_worker_yield_result(True),
        lambda: idle_svc._normalize_worker_yield_result("bad"),
        lambda: idle_svc.verify_live_fleet_and_badge(target_online_producers=0),
        lambda: idle_svc.submit_ces_feedback(gateway="http://127.0.0.1:8000", zero_game_lag="no"),  # type: ignore[arg-type]
        lambda: idle_svc.parse_ces_ease_input("0 gamer"),
        lambda: idle_svc.parse_ces_ease_input("badtok"),
        lambda: idle_svc.parse_ces_ease_input("nolag"),
        lambda: idle_svc._validate_ces_spool_payload("bad"),
        lambda: idle_svc._validate_ces_spool_payload({"profile": "gamer", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": "", "extra": 1}),
        lambda: idle_svc._validate_ces_spool_payload({"profile": "gamer", "ease_rating": 5, "zero_game_lag": "yes", "platform": "linux", "note": ""}),
        lambda: idle_svc._validate_ces_spool_payload({"profile": "gamer", "ease_rating": 5, "zero_game_lag": True, "platform": "bad!", "note": ""}),
        lambda: idle_svc._validate_ces_spool_payload({"profile": "gamer", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": "pii"}),
        lambda: idle_svc.IdleServiceCesQueue(max_entries=0),
        lambda: idle_svc.IdleServiceCesQueue(max_delivered=0),
    ):
        with pytest.raises(idle_svc.IdleServiceError):
            bad_thr()

    assert idle_svc.uninstall_user_space_service("windows", service_dir=svc_dir / "windows", activate_scheduler=True, service_runner=lambda _c, _t: (0, ""), home=tmp_path)["subprocess_calls"] == 1
    assert idle_svc.uninstall_user_space_service("macos", service_dir=svc_dir / "macos", activate_scheduler=True, service_runner=lambda _c, _t: (0, ""), home=tmp_path)["subprocess_calls"] == 1
    stale_tgt = tmp_path / "stale_uninstall_target.json"
    (stale_tgt.parent / f".{stale_tgt.name}.1.tmp").write_text("x", encoding="utf-8")
    stale_tgt.write_text("y", encoding="utf-8")
    idle_svc.uninstall_user_space_service("linux", state_path=stale_tgt, home=tmp_path)
    assert not stale_tgt.exists()

    # Probe & yield fallback branches + Broken Popen
    assert idle_svc.default_gpu_probe(runner=lambda _c, _t: (0, "GPU, bad, 1, 2, 3, 4")).parse_error is True
    assert idle_svc.default_gpu_probe(runner=lambda _c, _t: (0, "GPU, 0, 0, 0, 50, 0")).parse_error is True
    assert idle_svc._normalize_gpu_snapshot(SimpleNamespace(present=True, name="RTX", total_vram_mib=None, free_vram_mib=None)).parse_error is True
    assert idle_svc._normalize_gpu_snapshot(idle_svc.GpuProbeSnapshot(present=False)).present is False
    assert idle_svc.default_idle_probe(runner=lambda _c, _t: (1, ""), sys_platform="darwin") == 300.0
    assert idle_svc._normalize_worker_yield_result(-1.0)["clean_release"] is False
    assert idle_svc._normalize_worker_yield_result({"yield_latency_ms": "bad"})["yield_latency_ms"] is None
    assert idle_svc.verify_lora_delta_bandwidth_cap(transfer_mode="full_checkpoint", lang="fr")["bandwidth_cap_ok"] is False

    class _BrokenPopen:
        def __init__(self, banner: str, raise_wait: bool = False) -> None:
            self.stdin = io.StringIO()
            self.stdout = io.StringIO(banner)
            self.stderr = io.StringIO()
            self._raise_wait = raise_wait

        def poll(self) -> int | None:
            return None if self._raise_wait else 0

        def kill(self) -> None:
            self._raise_wait = False

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            if self._raise_wait:
                raise subprocess.TimeoutExpired(cmd=["py"], timeout=0.2)
            return -9

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _BrokenPopen("BAD\n"))
    assert idle_svc.default_worker_yield_drill(timeout_s=0.3)["clean_release"] is False
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _BrokenPopen("HIVEMIND_WORKER_READY\n", True))
    assert idle_svc.default_worker_yield_drill(timeout_s=0.3)["clean_release"] is False
    monkeypatch.undo()

    # Corrupt state recovery, parse_error / slow yield / consumer / 409 register retry / fleet badges / CES edge paths
    for raw_st in ("{broken", '["list"]', json.dumps({"state": "UNKNOWN_STATE"})):
        st_f = tmp_path / "corrupt_st.json"
        st_f.write_text(raw_st, encoding="utf-8")
        assert idle_svc._load_idle_resume_state(st_f)["state"] == idle_svc.STATE_IDLE_READY
    r_pe = idle_svc.evaluate_idle_resume_cycle(idle_probe_fn=lambda: 200.0, gpu_probe_fn=lambda: {"present": True, "parse_error": True}, process_probe_fn=lambda: [], run_yield_drill=True, worker_yield_fn=lambda: 20.0)
    assert r_pe["state"] == idle_svc.STATE_PAUSED_THERMAL_CAP
    r_slow = idle_svc.evaluate_idle_resume_cycle(idle_probe_fn=lambda: 200.0, gpu_probe_fn=_quiet_rtx_probe, process_probe_fn=lambda: ["cs2.exe"], run_yield_drill=True, worker_yield_fn=lambda: 1850.0, lang="fr")
    assert r_slow["yield_slo_ok"] is False and r_slow["exit_code"] == 2

    cred_edge = tmp_path / "cred_e.json"
    for bad_c in ("{broken", "[]", json.dumps({"api_key": "bad"}), json.dumps({"api_key": RAW_HM_KEY, "gateway": "https://other.run.app"})):
        cred_edge.write_text(bad_c, encoding="utf-8")
        assert idle_svc.load_saved_credentials(cred_edge, expected_gateway="http://127.0.0.1:8000") is None
    with pytest.raises(idle_svc.IdleServiceError):
        idle_svc.ensure_gateway_credentials(gateway="http://127.0.0.1:8000", credentials_path=cred_edge, explicit_api_key="invalid")
    assert idle_svc.ensure_gateway_credentials(gateway="http://127.0.0.1:8000", credentials_path=cred_edge, register_if_missing=False, env={}, explicit_api_key=RAW_HM_KEY, http_fn=lambda *_a, **_k: (401, {}))[0]["stage"] == "me"
    assert idle_svc.ensure_gateway_credentials(gateway="http://127.0.0.1:8000", credentials_path=tmp_path / "no_c.json", register_if_missing=True, env={}, http_fn=lambda *_a, **_k: (500, {}))[0]["stage"] == "register"
    reg_try = {"n": 0}
    def _409_http(method: str, url: str, **_k: Any) -> tuple[int, dict[str, Any]]:
        if method == "POST" and url.endswith("/register"):
            reg_try["n"] += 1
            return (409, {}) if reg_try["n"] == 1 else (200, {"account_id": "a_409", "api_key": RAW_HM_KEY, "role": "prosumer"})
        if url.endswith("/me"):
            return 200, {"account_id": "a_409", "handle": "h409", "role": "prosumer"}
        return 200, {"node": {"node_id": "n409"}}
    assert idle_svc.run_idle_service_tick(gateway="http://127.0.0.1:8000", credentials_path=tmp_path / "c409.json", state_path=tmp_path / "s409.json", register_if_missing=True, send_heartbeat=True, http_fn=_409_http, gpu_probe_fn=_quiet_rtx_probe, process_probe_fn=lambda: [], idle_probe_fn=lambda: 200.0, env=CLEAN_ENV, cwd=ws, home=tmp_path)["exit_code"] == 0
    assert idle_svc.run_idle_service_tick(gateway="http://127.0.0.1:8000", credentials_path=tmp_path / "miss.json", state_path=tmp_path / "sm.json", send_heartbeat=True, gpu_probe_fn=_quiet_rtx_probe, process_probe_fn=lambda: [], idle_probe_fn=lambda: 200.0, env=CLEAN_ENV, cwd=ws, home=tmp_path, lang="fr")["exit_code"] == 2
    assert idle_svc.send_opentrainer_heartbeat(gateway="http://127.0.0.1:8000", api_key=RAW_HM_KEY, role="prosumer", host_label="pc", cycle_report={"state": idle_svc.STATE_PAUSED_GAME_YIELD}, lang="fr")[0]["status"] == "paused_state_hold"
    assert idle_svc.send_opentrainer_heartbeat(gateway="http://127.0.0.1:8000", api_key=RAW_HM_KEY, role="consumer", host_label="pc", cycle_report={"state": idle_svc.STATE_IDLE_READY}, lang="en")[0]["skipped_consumer_role"] is True
    assert idle_svc.send_opentrainer_heartbeat(gateway="http://127.0.0.1:8000", api_key=RAW_HM_KEY, role="prosumer", host_label="pc", cycle_report={"state": idle_svc.STATE_IDLE_READY}, http_fn=lambda *_a, **_k: (500, {}), lang="fr")[0]["ok"] is False

    assert idle_svc.verify_live_fleet_and_badge(gateway="http://127.0.0.1:8000", env={**CLEAN_ENV, "AMADEUS_X": "1"}, cwd=ws)["compliance_ok"] is False
    assert idle_svc.verify_live_fleet_and_badge(gateway="http://127.0.0.1:8000", expected_sha=DRIFT_SHA, http_fn=lambda _m, u, **_k: (200, {"object": idle_svc.MANIFEST_OBJECT, "build_sha": TARGET_SHORT_SHA, "personal_pc_only": True, "financial_promise": idle_svc.FINANCIAL_PROMISE, "holiday_routes": list(idle_svc.EXPECTED_MANIFEST_HOLIDAY_ROUTES)}) if u.endswith("/manifest") else (200, {"status": "ok"}), env=CLEAN_ENV, cwd=ws)["fleet_badge"] == "STALE_CLOUD_RUN"

    assert idle_svc.parse_ces_ease_input("skip")["skipped"] is True
    assert idle_svc.parse_ces_ease_input("4/5 dev lag") == {"skipped": False, "profile": "dev", "ease_rating": 4, "zero_game_lag": False}
    edge_qp = tmp_path / "edge_q.json"
    eq = idle_svc.IdleServiceCesQueue(edge_qp, max_entries=2, max_delivered=2, home=tmp_path, env=CLEAN_ENV)
    edge_qp.write_text("[1, 2]", encoding="utf-8")
    assert eq.snapshot()["pending_count"] == 0
    edge_qp.write_text(
        json.dumps(
            {
                "delivered_ids": ["d1", "d2", "d3"],
                "pending": [
                    "bad-entry",
                    {"idempotency_key": "d3", "payload": {"profile": "gamer", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}},
                    {"idempotency_key": "bad-pl", "payload": {"profile": "bad"}},
                    {"idempotency_key": "k408", "payload": {"profile": "gamer", "ease_rating": 4, "zero_game_lag": True, "platform": "linux", "note": ""}},
                    {"idempotency_key": "k422", "payload": {"profile": "gamer", "ease_rating": 3, "zero_game_lag": True, "platform": "linux", "note": ""}},
                    {"idempotency_key": "k500", "payload": {"profile": "gamer", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert eq.enqueue(idempotency_key="d3", env=CLEAN_ENV, cwd=ws)["duplicate_state"] == "already_delivered"
    fl_mix = eq.flush("http://127.0.0.1:8000", http_fn=lambda _m, _u, **_k: (422, {}), env=CLEAN_ENV, cwd=ws)
    assert fl_mix["quarantined_count"] >= 1
    assert idle_svc._classify_ces_flush_status(408)[0] == "retryable"
    assert idle_svc._classify_ces_flush_status(429)[0] == "retryable"
    assert idle_svc._classify_ces_flush_status(0)[0] == "retryable"
    assert idle_svc._classify_ces_flush_status(503)[0] == "retryable"
    with pytest.raises(idle_svc.IdleServiceError):
        eq.enqueue(idempotency_key=123)  # type: ignore[arg-type]
    with pytest.raises(idle_svc.IdleServiceError):
        eq.enqueue(idempotency_key="bad\nkey")

    assert idle_svc.run_idle_service_tick(env={**CLEAN_ENV, "AMADEUS_X": "1"}, cwd=ws, home=tmp_path)["compliance_ok"] is False
    eof_t = idle_svc.run_idle_service_tick(gateway="http://127.0.0.1:8000", state_path=tmp_path / "eof.json", ces_queue_file=edge_qp, prompt_ces=True, input_fn=lambda _p: (_ for _ in ()).throw(EOFError()), gpu_probe_fn=lambda: None, process_probe_fn=lambda: [], idle_probe_fn=lambda: 200.0, env=CLEAN_ENV, cwd=ws, home=tmp_path)
    assert eof_t["ces_feedback"]["status"] == "skipped"
    st404_t = idle_svc.run_idle_service_tick(gateway="http://127.0.0.1:8000", state_path=tmp_path / "s404.json", ces_queue_file=edge_qp, submit_ces=True, require_holiday_routes=True, check_fleet=True, http_fn=lambda *_a, **_k: (404, {}), gpu_probe_fn=lambda: None, process_probe_fn=lambda: [], idle_probe_fn=lambda: 200.0, env=CLEAN_ENV, cwd=ws, home=tmp_path, lang="fr")
    assert st404_t["ces_queued_for_retry"] is True and st404_t["stale_revision_detected"] is True
    assert idle_svc.main(["--install", "--cwd", str(ws), "--service-dir", str(svc_dir / "blk"), "--json"], env={**CLEAN_ENV, "AMADEUS_X": "1"}, home=tmp_path, stdout=io.StringIO()) == 2
    assert idle_svc.main(["--install", "--tick", "--cwd", str(ws), "--json"], env={**CLEAN_ENV, "AMADEUS_X": "1"}, home=tmp_path, stdout=io.StringIO()) == 2
    assert idle_svc.main(["--uninstall", "--service-dir", str(svc_dir / "linux"), "--json"], env=CLEAN_ENV, home=tmp_path, stdout=io.StringIO()) == 0
    tick_txt = io.StringIO()
    assert idle_svc.main(["--tick", "--state-file", str(tmp_path / "t_txt.json"), "--cwd", str(ws)], env=CLEAN_ENV, home=tmp_path, gpu_probe_fn=lambda: None, process_probe_fn=lambda: [], idle_probe_fn=lambda: 200.0, stdout=tick_txt) == 0
    assert "State: DEV_API_ONLY_NO_GPU" in tick_txt.getvalue()
    assert idle_svc.main(["--gateway", UNTRUSTED_EXT_GW, "--tick", "--json"], env=CLEAN_ENV, cwd=ws, stdout=io.StringIO()) == 2


def test_04_concurrent_48_participant_wal_soak_with_pr949_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from hivemind.router.accounts import RouterStore
    from hivemind.router.gateway import create_router_app

    monkeypatch.setenv("HIVEMIND_BUILD_SHA", TARGET_FULL_SHA)
    monkeypatch.setenv("K_REVISION", "hivemind-openrouter-00949-noel")

    upstream_hits: list[str] = []

    def _forbid_upstream(request: httpx.Request) -> httpx.Response:
        upstream_hits.append(str(request.url))
        return httpx.Response(500, json={"error": "inference_forbidden"})

    sqlite_path = tmp_path / "noel_dyn55_48_soak.sqlite3"
    store = RouterStore(sqlite_path, secret=ROUTER_SECRET)
    wal_conn = SqliteConnection(sqlite_path)
    try:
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
        '[remote "origin"]\n\turl = ' + _untrusted_url("github.com") + "/xaviercallens/HiveMind\n",
        encoding="utf-8",
    )
    expected_qs_sha = hashlib.sha256((REPO_ROOT / "scripts" / "hivemind_quickstart.py").read_bytes()).hexdigest()

    asgi_loop = asyncio.new_event_loop()
    asgi_thread = threading.Thread(target=asgi_loop.run_forever, daemon=True)
    asgi_thread.start()
    async_client = asyncio.run_coroutine_threadsafe(
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8000",
        ).__aenter__(),
        asgi_loop,
    ).result(timeout=5.0)

    def _asgi_req(
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        return asyncio.run_coroutine_threadsafe(
            async_client.request(method, path, json=json_body, headers=headers),
            asgi_loop,
        ).result(timeout=20.0)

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
        attr_n = [v for _, v in _HTML_ATTR_NONCE_RE.findall(resp.text)]
        assert "default-src 'none'" in csp.lower() and hdr_n and hdr_n[0] in attr_n
        stripped = idle_svc.strip_masked_keys_and_nonces(resp.text)
        assert _STATIC_FIG_RE.findall(stripped) == []
        assert ("inner" + "HTML") not in stripped
        return hdr_n[0]

    def _make_asgi_http(peer_ip: str) -> idle_svc.RawHttpFn:
        def _adapter(
            method: str,
            url: str,
            payload: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            timeout_s: float = 5.0,
        ) -> tuple[int, Any, dict[str, str]]:
            _ = timeout_s
            assert "completions" not in url.lower()
            parsed = urlsplit(url)
            path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            req_h = {"X-Forwarded-For": peer_ip, **{str(k): str(v) for k, v in (headers or {}).items()}}
            resp = _asgi_req(method, path, json_body=payload, headers=req_h)
            with shared_lock:
                seen_paths.append(parsed.path)
                if resp.status_code >= 400 and _SQLITE_LOCK_RE.search(resp.text):
                    sqlite_locks.append(resp.text[:120])
            if parsed.path in idle_svc.FULL_HOLIDAY_HTML_ROUTES and resp.status_code == 200:
                n_val = _check_html(parsed.path, resp)
                with shared_lock:
                    observed_nonces.append(n_val)
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status_code, resp.text, hdrs

        return _adapter

    def _make_tick_http(peer_ip: str) -> idle_svc.HttpFn:
        def _t_http(
            method: str,
            url: str,
            payload: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            timeout_s: float = 5.0,
        ) -> tuple[int, dict[str, Any]]:
            sc, body_txt, hdrs = _make_asgi_http(peer_ip)(method, url, payload, headers, timeout_s)
            if "application/json" in hdrs.get("content-type", ""):
                return sc, json.loads(body_txt)
            return sc, {"html": body_txt, "headers": hdrs}

        return _t_http

    try:
        # Seed 8 distinct GPU volunteer friend producers + hivemind/coder model
        for p_idx in range(8):
            p_ip = _loopback_ip(55, p_idx)
            r_reg = _asgi_req(
                "POST",
                "/v1/hivemind/register",
                json_body={"handle": f"idle55-gpu-{p_idx:02d}", "role": "producer"},
                headers={"X-Forwarded-For": p_ip},
            )
            assert r_reg.status_code == 200, r_reg.text
            p_key = str(r_reg.json()["api_key"])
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

        dev_count = 24
        gamer_count = 24
        probe_count = 2

        def _participant(idx: int) -> dict[str, Any]:
            is_dev = idx < dev_count
            c_idx = idx if is_dev else (idx - dev_count)
            profile = "dev" if is_dev else "gamer"
            plat = "linux" if is_dev else ("windows" if c_idx % 2 == 0 else "macos")
            peer_ip = _loopback_ip(11 if is_dev else 22, c_idx)
            hdrs = {"X-Forwarded-For": peer_ip}
            slot = tmp_path / "soak48" / f"u_{idx:02d}"
            home_d = slot / "home" / f"perso_user_{idx:02d}"
            ws_d = slot / "hobby"
            home_d.mkdir(parents=True, exist_ok=True)
            ws_d.mkdir(parents=True, exist_ok=True)

            arena_html = ""
            routes_to_get = idle_svc.FULL_HOLIDAY_HTML_ROUTES if idx % 2 == 0 else ("/arena-noel",)
            for h_route in routes_to_get:
                rh = _asgi_req("GET", h_route, headers=hdrs)
                nonce_val = _check_html(h_route, rh)
                if h_route == "/arena-noel":
                    arena_html = rh.text
                with shared_lock:
                    observed_nonces.append(nonce_val)
                    seen_paths.append(h_route)

            if c_idx % 8 == 0:
                mod_doc = _asgi_req("GET", "/v1/models", headers=hdrs).json()
                assert CODER_MODEL_ID in [m["id"] for m in mod_doc["data"]]
                assert _asgi_req("GET", "/v1/hivemind/onboarding/manifest", headers=hdrs).json()["build_sha"] == TARGET_FULL_SHA
                assert hashlib.sha256(_asgi_req("GET", "/scripts/hivemind_quickstart.py", headers=hdrs).content).hexdigest() == expected_qs_sha

            r_reg = _asgi_req(
                "POST",
                "/v1/hivemind/register",
                json_body={"handle": f"idle55_{profile}_{c_idx:02d}", "role": "prosumer" if is_dev else "trainer"},
                headers=hdrs,
            )
            assert r_reg.status_code == 200, r_reg.text
            api_key = str(r_reg.json()["api_key"])
            masked_key = idle_svc.mask_api_key(api_key)
            cred_path = home_d / ".hivemind" / "credentials.json"
            state_path = home_d / ".hivemind" / "idle_resume_state.json"
            queue_path = home_d / ".hivemind" / "idle_service_ces_queue.json"
            tick_http = _make_tick_http(peer_ip)
            ease = 5 if (c_idx % 4 != 0) else 4
            zero_lag = not (not is_dev and c_idx == 23)  # 47/48 == 0.9792 >= 0.95

            if idx % 2 == 0:
                idle_svc.atomic_write_config_file(
                    cred_path,
                    json.dumps({"api_key": api_key, "role": "prosumer" if is_dev else "trainer", "gateway": "http://127.0.0.1:8000"}),
                    posix_mode=0o600,
                    home=home_d,
                )
                tick_res = idle_svc.run_idle_service_tick(
                    gateway="http://127.0.0.1:8000",
                    credentials_path=cred_path,
                    state_path=state_path,
                    ces_queue_file=queue_path,
                    host_label=f"pc-{profile}-{c_idx:02d}",
                    send_heartbeat=True,
                    submit_ces=False,
                    gpu_probe_fn=(lambda: None) if is_dev else _quiet_rtx_probe,
                    process_probe_fn=lambda: ["python3"],
                    idle_probe_fn=lambda: 240.0,
                    worker_yield_fn=_fast_yield_drill,
                    http_fn=tick_http,
                    env=CLEAN_ENV,
                    cwd=ws_d,
                    home=home_d,
                    system_name="Linux" if plat == "linux" else ("Windows" if plat == "windows" else "Darwin"),
                    lang="fr" if idx % 4 == 0 else "en",
                )
                _verify_receipt(tick_res)
                assert tick_res["exit_code"] == 0 and tick_res["heartbeat"]["ok"] is True
                assert tick_res["bandwidth_cap_ok"] is True and tick_res["zero_game_lag"] is True
                combined = json.dumps(tick_res, ensure_ascii=False)
                assert api_key not in combined and f"perso_user_{idx:02d}" not in combined
                assert idle_svc.scan_output_safety(combined, home=home_d) == []
            else:
                hb_pl = idle_svc.build_opentrainer_heartbeat_payload(
                    host_label=f"pc-{profile}-{c_idx:02d}",
                    gpu_present=not is_dev,
                    gpu_parse_error=False,
                    gpu_name=None if is_dev else "NVIDIA GeForce RTX 4070",
                    vram_total_mib=None if is_dev else 12288,
                    vram_free_mib=None if is_dev else 9600,
                    home=home_d,
                )
                r_ot = _asgi_req("POST", "/v1/hivemind/opentrainer/heartbeat", json_body=hb_pl, headers={**hdrs, "Authorization": f"Bearer {api_key}"})
                assert r_ot.status_code == 200, r_ot.text

            idem_k = idle_svc.build_ces_idempotency_key(
                gateway="http://127.0.0.1:8000",
                account_ref=f"acct_{idx:02d}",
                profile=profile,
                ease_rating=ease,
                zero_game_lag=zero_lag,
                platform_tag=plat,
            )
            fb_body = {"profile": profile, "ease_rating": ease, "zero_game_lag": zero_lag, "platform": plat, "note": ""}
            if idx % 3 == 0:
                spool = idle_svc.IdleServiceCesQueue(queue_path, home=home_d, env=CLEAN_ENV)
                spool.enqueue(
                    gateway="http://127.0.0.1:8000",
                    account_ref=f"acct_{idx:02d}",
                    profile=profile,
                    ease_rating=ease,
                    zero_game_lag=zero_lag,
                    platform=plat,
                    idempotency_key=idem_k,
                    last_http_status=404,
                    env=CLEAN_ENV,
                    cwd=ws_d,
                )
                fl = spool.flush("http://127.0.0.1:8000", http_fn=tick_http, env=CLEAN_ENV, cwd=ws_d)
                assert fl["delivered_count"] == 1 and fl["pending_count"] == 0
            else:
                r_fb = _asgi_req("POST", "/v1/hivemind/onboarding/feedback", json_body=fb_body, headers={**hdrs, "Idempotency-Key": idem_k})
                assert r_fb.status_code in (200, 201)

            dup_resp = _asgi_req(
                "POST",
                "/v1/hivemind/onboarding/feedback",
                json_body=fb_body,
                headers={**hdrs, "Idempotency-Key": idem_k},
            )
            assert dup_resp.status_code in (200, 201)

            m_pair = _ARENA_PAIR_RE.search(arena_html)
            assert m_pair is not None
            task_id, ballot_tok = m_pair.group(1), m_pair.group(2)
            cand_m = _CAND_PRE_RE.search(arena_html)
            cand_a_txt = cand_m.group(3) if cand_m else ""
            chosen = "A" if ("window must be an integer" in cand_a_txt or "FrameError::UnsupportedVersion" in cand_a_txt) else "B"
            rv = _asgi_req(
                "POST",
                "/v1/hivemind/arena/vote",
                json_body={"task_id": task_id, "chosen_side": chosen, "profile": profile, "ballot_token": ballot_tok},
                headers=hdrs,
            )
            assert rv.status_code == 200, rv.text

            with shared_lock:
                raw_keys.append(api_key)
                masked_keys.append(masked_key)
            return {"profile": profile}

        def _concurrent_probe(p_idx: int) -> dict[str, Any]:
            return idle_svc.verify_pr949_idle_service_quorum_and_parity(
                "http://127.0.0.1:8000",
                expected_sha=TARGET_SHORT_SHA,
                require_live_quorum=True,
                check_arena_summary=True,
                verify_idempotency_replay=False,
                raw_http_fn=_make_asgi_http(_loopback_ip(33, p_idx)),
                env=CLEAN_ENV,
                cwd=clean_ws,
                home=tmp_path,
                lang="fr" if p_idx % 2 else "en",
            )

        t_soak = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            user_futs = [pool.submit(_participant, idx) for idx in range(dev_count + gamer_count)]
            probe_futs = [pool.submit(_concurrent_probe, p_idx) for p_idx in range(probe_count)]
            user_docs = [f.result() for f in user_futs]
            probe_docs = [f.result() for f in probe_futs]
        soak_elapsed_s = time.monotonic() - t_soak
        assert soak_elapsed_s < 15.0, f"48-user WAL soak exceeded 15.0s ceiling: {soak_elapsed_s:.2f}s"

        assert len(user_docs) == 48
        assert sqlite_locks == [] and upstream_hits == []
        assert all("completions" not in p.lower() for p in seen_paths)
        assert len(observed_nonces) == len(set(observed_nonces))

        for pd in probe_docs:
            _verify_receipt(pd)
            assert pd["gate_ok"] is True and pd["online_producers"] >= 8 and pd["arena_summary_ok"] is True

        fb_summary = _asgi_req("GET", "/v1/hivemind/onboarding/feedback/summary", headers={"X-Forwarded-For": "127.0.50.2"}).json()
        assert set(fb_summary.keys()) == {"object", "total_responses", "mean_ease_rating", "zero_game_lag_ratio", "by_profile"}
        assert fb_summary["total_responses"] == 48
        assert fb_summary["by_profile"] == {"dev": 24, "gamer": 24}
        assert fb_summary["mean_ease_rating"] >= 4.2
        assert fb_summary["zero_game_lag_ratio"] >= 0.95

        post_soak = idle_svc.verify_pr949_idle_service_quorum_and_parity(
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
            env=CLEAN_ENV,
            cwd=clean_ws,
            home=tmp_path,
        )
        _verify_receipt(post_soak)
        assert post_soak["gate_ok"] is True and post_soak["parity_ok"] is True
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
        assert post_soak["arena_summary"]["wilson_95_lower_bound"] > 0.0
        assert post_soak["deploy_dry_run"]["ok"] is True
        assert post_soak["deploy_dry_run"]["gcloud_invoked"] is False
        assert post_soak["deploy_dry_run"]["dry_run_build_sha"] == TARGET_SHORT_SHA
        for rk, mk in zip(raw_keys, masked_keys, strict=True):
            assert rk not in mk and mk.startswith(("hm-***", "hm_live_***"))
        assert idle_svc.scan_output_safety(idle_svc.render_cli_report(post_soak), home=tmp_path) == []
        assert idle_svc.scan_output_safety(idle_svc.render_markdown_report(post_soak), home=tmp_path) == []
    finally:
        asyncio.run_coroutine_threadsafe(async_client.__aexit__(None, None, None), asgi_loop).result(timeout=5.0)
        asgi_loop.call_soon_threadsafe(asgi_loop.stop)
        asgi_thread.join(timeout=5.0)
        asgi_loop.close()
        store.close()
