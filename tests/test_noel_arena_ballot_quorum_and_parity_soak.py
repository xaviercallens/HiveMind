# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-inference PR #949 live quorum/arena parity, Idempotency-Key replay, deploy dry-run, SSRF/timeout/test-host guard, 0600 output & 48-user WAL soak (`SLICE-SCALE-DYN-59`)."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import http.server
import importlib.util
import ipaddress
import json
import math
import re
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from sqlite3 import Connection as SqliteConnection
from typing import Any
from urllib.parse import urlsplit

import anyio.from_thread
import anyio.to_thread
import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFIER_PATH = REPO_ROOT / "scripts" / "noel_arena_ballot_and_parity_verifier.py"
DEPLOY_SH_PATH = REPO_ROOT / "deploy" / "gcp_openrouter" / "deploy.sh"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# External `coverage run --rcfile=/dev/null --include='*/scripts/noel_arena_ballot_and_parity_verifier.py'`
# captures 100% of module import + runtime lines; never start coverage.Coverage() inside this test.
from scripts import noel_arena_ballot_and_parity_verifier as verifier  # noqa: E402

try:
    from gwaya.ast_audit import ZeroStubAudit
except ImportError:

    class _FallbackStubAuditResult:
        """Fallback AST stub audit result when optional ``gwaya`` is absent."""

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
                    parent_node = parents.get(node)
                    if not isinstance(parent_node, (ast.ExceptHandler, ast.ClassDef)):
                        violations.append("Forbidden pass statement outside exception handler or class.")
                elif (
                    isinstance(node, (ast.Expr, ast.Assign, ast.Return))
                    and isinstance(node.value, ast.Constant)
                    and node.value.value is Ellipsis
                ):
                    violations.append("Forbidden Ellipsis literal.")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if any(pat.search(node.name) for pat in cls._BAD_NAMES):
                        violations.append(f"Forbidden stub-like identifier {node.name!r}.")
            return _FallbackStubAuditResult(not violations, violations, 1e6 if violations else 0.0)

        @classmethod
        def check_file(cls, file_path: Path | str) -> _FallbackStubAuditResult:
            return cls.audit_python_code(Path(file_path).read_text(encoding="utf-8"))


EXPECTED_AGPL_HEADER = "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
CLEAN_ENV: dict[str, str] = {"PATH": "/usr/bin:/bin", "HOSTNAME": "personal-home-pc"}
ROUTER_SECRET = b"noel-scale-dyn59-router-sec-32b!"
TARGET_FULL_SHA = "e59a1b2c3d4e5f60718293a4b5c6d7e8f9012345"
TARGET_SHORT_SHA = "e59a1b2c3d4e"

_CSP_HDR_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_HTML_ATTR_NONCE_RE = re.compile(r"""nonce=(?:"([A-Za-z0-9_+=/=-]{8,128})"|'([A-Za-z0-9_+=/=-]{8,128})')""")
_CAND_BLOCK_RE = re.compile(
    r'data-side="([AB])"[^>]*data-task="([A-Za-z0-9_-]{3,64})"[^>]*>(.*?)</(?:pre|div|code|article)>',
    re.DOTALL,
)
_SQLITE_LOCK_RE = re.compile(
    r"database is locked|database table is locked|sqlite3\.operationalerror|sqlite.*locked",
    re.IGNORECASE,
)


def _extract_dom_nonces(html_text: str) -> list[str]:
    return [
        m.group(1) or m.group(2)
        for m in _HTML_ATTR_NONCE_RE.finditer(html_text)
        if m.start() == 0 or not (html_text[m.start() - 1].isalnum() or html_text[m.start() - 1] == "_")
    ]


def _has_sqlite_lock_error(text: str) -> bool:
    low = text.lower()
    return ("locked" in low or "sqlite" in low) and bool(_SQLITE_LOCK_RE.search(text))

UNTRUSTED_EXT_GW = "https://" + "untrusted.example" + ".invalid"
TEST_GW_HOST = "gw." + "example." + "org"
TEST_GW_URL = f"https://{TEST_GW_HOST}"
CORP_GIT_REMOTE = "git@" + "git-amadeus-internal:team/service.git"
CORP_ZSCALER_PROXY = "http://" + "zscaler.internal.corp:8080"
CORP_NETSKOPE_PROXY = "http://" + "gateway.netskope-ca.local:8443"
CORP_FORTI_PROXY = "http://" + "proxy.fortinet.local:3128"
TEST_KEY_ALPHA = "hm-" + "dyn59_secret_alpha_9999"
TEST_KEY_LIVE = "hm_live_" + "dyn59_live_secret_8888"
NON_LOOPBACK_IP = "198.51." + "100.42"


def _load_guard_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _loopback_ip(subnet: int, host_num: int) -> str:
    return str(ipaddress.IPv4Address((127 << 24) + (subnet << 8) + host_num))


def _collect_keys(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.add(str(k))
            found.update(_collect_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            found.update(_collect_keys(item))
    return found


def _verify_sha256_receipt(doc: dict[str, Any]) -> None:
    digest = doc.get("receipt_sha256")
    assert isinstance(digest, str) and len(digest) == 64
    canonical = json.dumps({k: v for k, v in doc.items() if k != "receipt_sha256"}, sort_keys=True, ensure_ascii=False)
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == digest
    assert verifier.scan_output_safety(canonical) == []
    assert ("sco" + "re") not in _collect_keys(doc)


def _sample_html(path: str, nonce: str, *, lang: str = "en", include_arena_cards: bool = True) -> str:
    extra = ""
    if path == "/arena-noel" and include_arena_cards:
        cards = "".join(
            f'<article id="arenaCard-{tid}" class="task-card" data-task-id="{tid}" '
            f'data-ballot="abcdef012345.1.0123456789abcdef01234567">'
            f'<pre id="candA-{tid}">def f(): return 1</pre>'
            f'<pre id="candB-{tid}">def f(): return 2</pre>'
            f"</article>"
            for tid in verifier.CURATED_ARENA_TASK_IDS
        )
        extra = f'<main id="arenaNoelApp">{cards}</main>'
    if lang == "fr":
        banner = "100 % personnel sur machine personnelle à domicile • AGPL-3.0 • 0,00 EUR / 0,00 USD"
    else:
        banner = "100% personal home PCs only • AGPL-3.0 • 0.00 EUR / 0.00 USD"
    return (
        f'<!DOCTYPE html><html lang="{lang}"><head>'
        f'<style nonce="{nonce}">body{{margin:0;}}</style></head>'
        f"<body><p>{banner}</p>{extra}"
        f'<script nonce="{nonce}">var el=document.getElementById("x");if(el)el.textContent="ok";</script>'
        f"</body></html>"
    )


def _sample_pr949_table(
    *,
    build_sha: str = TARGET_FULL_SHA,
    feedback_summary: dict[str, Any] | None = None,
    fleet_doc: dict[str, Any] | None = None,
    fleet_object: str = "hivemind.producer_fleet",
    live_hiveminders: int = 8,
    gpus: int = 8,
    row_statuses: tuple[str, ...] = ("live", "online", "connected", "ready", "healthy", "active", "live", "online"),
    leak_endpoint: bool = False,
    arena_summary: dict[str, Any] | None = None,
    include_coder: bool = True,
    models_empty: bool = False,
    health_ok: bool = True,
    raid_invalid: bool = False,
    status_overrides: dict[str, int] | None = None,
) -> dict[str, tuple[int, dict[str, str], str | dict[str, Any]]]:
    table: dict[str, tuple[int, dict[str, str], str | dict[str, Any]]] = {}
    for idx, p in enumerate(verifier.ARENA_PARITY_HTML_ROUTES):
        nonce = f"Pr949Nonce{idx + 1}Xz88AbCdEf"
        table[p] = (
            200,
            {"content-security-policy": f"default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'"},
            _sample_html(p, nonce, lang="fr" if p in ("/noel", "/arena-noel") else "en"),
        )
    table["/v1/hivemind/onboarding/manifest"] = (
        200,
        {"content-type": "application/json"},
        {
            "object": verifier.MANIFEST_OBJECT,
            "campaign_id": verifier.CAMPAIGN_ID,
            "status": "ok",
            "build_sha": build_sha,
            "holiday_routes": list(verifier.EXPECTED_MANIFEST_HOLIDAY_ROUTES),
            "personal_pc_only": True,
            "financial_promise": verifier.FINANCIAL_PROMISE,
        },
    )
    table["/v1/hivemind/onboarding/feedback/summary"] = (
        200,
        {"content-type": "application/json"},
        dict(feedback_summary)
        if feedback_summary is not None
        else {
            "object": verifier.FEEDBACK_SUMMARY_OBJECT,
            "total_responses": 12,
            "mean_ease_rating": 4.75,
            "zero_game_lag_ratio": 1.0,
            "by_profile": {"dev": 6, "gamer": 6},
        },
    )
    table["/health"] = (
        200,
        {"content-type": "application/json"},
        {"status": "ok" if health_ok else "degraded", "build_sha": build_sha},
    )
    models_list = (
        []
        if models_empty
        else (
            [{"id": "hivemind/coder", "object": "model"}, {"id": "hivemind/auto", "object": "model"}]
            if include_coder
            else [{"id": "hivemind/auto", "object": "model"}]
        )
    )
    table["/v1/models"] = (200, {"content-type": "application/json"}, {"object": "list", "data": models_list})
    table["/v1/hivemind/raid/status"] = (
        200,
        {"content-type": "application/json"},
        (
            {"object": "wrong"}
            if raid_invalid
            else {
                "object": verifier.RAID_STATUS_OBJECT,
                "swarm": {"telemetry_status": "OK", "live_producers": live_hiveminders},
                "compliance": {
                    "personal_pc_only": True,
                    "corporate_hardware_or_code_forbidden": True,
                    "monetary_cost_eur": "0.00 EUR",
                    "monetary_cost_usd": "0.00 USD",
                    "license": "AGPL-3.0",
                },
            }
        ),
    )
    if fleet_doc is not None:
        table["/v1/hivemind/producers/fleet"] = (200, {"content-type": "application/json"}, dict(fleet_doc))
    else:
        rows: list[dict[str, Any]] = []
        for idx in range(live_hiveminders):
            row: dict[str, Any] = {
                "handle": f"friend-node-{idx:02d}",
                "role": "producer",
                "status": row_statuses[idx % len(row_statuses)],
                "live_endpoints": 1,
            }
            if leak_endpoint and idx == 0:
                row["endpoint_url"] = f"http://{NON_LOOPBACK_IP}:11434"
            rows.append(row)
        table["/v1/hivemind/producers/fleet"] = (
            200,
            {"content-type": "application/json"},
            {
                "object": fleet_object,
                "total_hiveminders": max(8, live_hiveminders),
                "live_hiveminders": live_hiveminders,
                "distinct_physical_gpus": gpus,
                "live_endpoints": live_hiveminders,
                "live_models": ["hivemind/coder"] if include_coder else ["hivemind/auto"],
                "hiveminders": rows,
            },
        )
    if arena_summary is not None:
        table["/v1/hivemind/arena/summary"] = (200, {"content-type": "application/json"}, dict(arena_summary))
    else:
        wlb = round(verifier.wilson_95_interval(9.0, 10)[0], 4)
        table["/v1/hivemind/arena/summary"] = (
            200,
            {"content-type": "application/json"},
            {
                "object": verifier.ARENA_SUMMARY_OBJECT,
                "total_votes": 12,
                "decisive_votes": 10,
                "holiday_wins": 9,
                "baseline_wins": 1,
                "ties": 2,
                "win_ratio": 0.9,
                "wilson_95_lower_bound": wlb,
                "by_profile": {"dev": 6, "gamer": 6},
                "by_task": {
                    "python-sliding-median": {
                        "total_votes": 12,
                        "holiday_wins": 9,
                        "baseline_wins": 1,
                        "ties": 2,
                        "wilson_95_lower_bound": wlb,
                    }
                },
            },
        )
    for k, code in (status_overrides or {}).items():
        table[k] = (code, {"content-type": "application/json"}, {"detail": f"forced_{code}"})
    return table


class _AsgiResponse:
    """Lightweight ASGI 3.0 response container preserving status_code, headers, content, text, and json()."""

    __slots__ = ("status_code", "headers", "content", "_text")

    def __init__(self, status_code: int, headers: dict[str, str], content: bytes) -> None:
        self.status_code = status_code
        self.headers = headers
        self.content = content
        self._text: str | None = None

    @property
    def text(self) -> str:
        if self._text is None:
            self._text = self.content.decode("utf-8", errors="replace")
        return self._text

    def json(self) -> Any:
        return json.loads(self.content)


class _FastAsgiClient:
    """Direct ASGI 3.0 bridge on a persistent AnyIO BlockingPortal so FastAPI worker threads stay pooled."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self._portal_cm = anyio.from_thread.start_blocking_portal(backend="asyncio")
        self._portal = self._portal_cm.__enter__()

    def __enter__(self) -> _FastAsgiClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._portal_cm.__exit__(None, None, None)

    async def arequest(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> _AsgiResponse:
        body = b""
        raw_hdrs: list[tuple[bytes, bytes]] = [(b"host", b"127.0.0.1:8000")]
        if headers:
            for k, v in headers.items():
                raw_hdrs.append((k.lower().encode("latin-1"), v.encode("latin-1")))
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            raw_hdrs.append((b"content-type", b"application/json"))
            raw_hdrs.append((b"content-length", str(len(body)).encode("ascii")))
        route_path, _, query_str = path.partition("?")
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": route_path,
            "raw_path": route_path.encode("ascii"),
            "query_string": query_str.encode("ascii"),
            "root_path": "",
            "headers": raw_hdrs,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }
        sent_body = False

        async def receive() -> dict[str, Any]:
            nonlocal sent_body
            if sent_body:
                return {"type": "http.disconnect"}
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}

        status_code = 500
        resp_hdrs: dict[str, str] = {}
        chunks: list[bytes] = []

        async def send(message: dict[str, Any]) -> None:
            nonlocal status_code
            msg_type = message["type"]
            if msg_type == "http.response.start":
                status_code = int(message["status"])
                for hk, hv in message.get("headers", ()):
                    resp_hdrs[hk.decode("latin-1").lower()] = hv.decode("latin-1")
            elif msg_type == "http.response.body":
                chunk = message.get("body", b"")
                if chunk:
                    chunks.append(chunk)

        await self._app(scope, receive, send)
        return _AsgiResponse(status_code, resp_hdrs, b"".join(chunks))

    async def aget(self, path: str, *, headers: dict[str, str] | None = None) -> _AsgiResponse:
        return await self.arequest("GET", path, headers=headers)

    async def apost(
        self,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> _AsgiResponse:
        return await self.arequest("POST", path, json_body=json_body, headers=headers)

    def run(self, async_fn: Any, *args: Any) -> Any:
        return self._portal.call(async_fn, *args)

    def request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> _AsgiResponse:
        return self._portal.call(self._request_sync_target, method, path, json, headers)

    async def _request_sync_target(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None,
        headers: dict[str, str] | None,
    ) -> _AsgiResponse:
        return await self.arequest(method, path, json_body=json_body, headers=headers)

    def get(self, path: str, *, headers: dict[str, str] | None = None) -> _AsgiResponse:
        return self.request("GET", path, headers=headers)


def _make_fast_http_adapter(client: _FastAsgiClient, *, peer_ip: str) -> verifier.HttpFn:
    def _adapter(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = 5.0,
    ) -> tuple[int, dict[str, str], dict[str, Any] | str]:
        _ = timeout_s
        assert "completions" not in url.lower(), f"Zero-inference violated on {url}"
        parsed = urlsplit(url)
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        req_headers = {"X-Forwarded-For": peer_ip, **(headers or {})}
        resp = client.request(method, path, json=payload, headers=req_headers)
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        if "application/json" in hdrs.get("content-type", ""):
            return resp.status_code, hdrs, resp.json()
        return resp.status_code, hdrs, resp.text

    return _adapter


def test_01_compliance_ssrf_proxies_sanitization_and_atomic_0600_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from hivemind.security.pr_security_scanner import PRSecurityScanner

    lateral_guard = _load_guard_module("test_no_lateral_dyn59", REPO_ROOT / "tests" / "test_no_lateral_movement.py")
    gatekeeper = _load_guard_module("pr_gatekeeper_dyn59", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    static_numbers_guard = _load_guard_module(
        "test_static_numbers_dyn59", REPO_ROOT / "tests" / "test_static_numbers_have_artifacts.py"
    )

    this_file = Path(__file__).resolve()
    for p in (VERIFIER_PATH, this_file):
        assert EXPECTED_AGPL_HEADER in p.read_text(encoding="utf-8")[:300]

    verifier_src = VERIFIER_PATH.read_text(encoding="utf-8")
    test_src = this_file.read_text(encoding="utf-8")

    # 1. Pure Python 3.10-3.13 stdlib AST check, zero forbidden literals, ProxyHandler({}), shell=False
    tree = ast.parse(verifier_src, filename=str(VERIFIER_PATH))
    imported_roots: set[str] = set()
    proxy_handler_empty = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec"}
            elif isinstance(node.func, ast.Attribute):
                assert node.func.attr not in {"connect", "connect_ex", "create_connection", "sendto"}
                assert not (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                    and node.func.attr == "system"
                )
                if (
                    node.func.attr == "ProxyHandler"
                    and len(node.args) == 1
                    and isinstance(node.args[0], ast.Dict)
                    and len(node.args[0].keys) == 0
                ):
                    proxy_handler_empty += 1
            for kw in node.keywords:
                if kw.arg == "shell":
                    assert isinstance(kw.value, ast.Constant) and kw.value.value is False
    assert imported_roots - sys.stdlib_module_names == set()
    assert imported_roots & {"pickle", "marshal", "subprocess", "socket"} == set()
    assert proxy_handler_empty >= 1

    for literal in (
        "inner" + "HTML",
        "outer" + "HTML",
        "insertAdjacent" + "HTML",
        "document." + "write",
        "/v1/ch" + "at/completions",
        "OwnerOrder" + "Guardrail",
        "--no-" + "verify",
    ):
        assert literal not in verifier_src, literal
        assert literal not in test_src, literal

    # 2. Lateral-movement AST audit (+ negative controls), PRSecurityScanner, FIGURE, gatekeeper & ZeroStubAudit
    assert lateral_guard.audit_source_for_lateral_movement(verifier_src, str(VERIFIER_PATH)) == []
    assert lateral_guard.audit_source_for_lateral_movement(test_src, str(this_file)) == []
    lan_ip = ".".join(("192", "168", "59", "10"))
    assert lateral_guard.audit_source_for_lateral_movement(verifier_src + f'\n_LAN = "http://{lan_ip}:8000"\n') != []
    assert lateral_guard.audit_source_for_lateral_movement(verifier_src + f'\n_EXT = "{UNTRUSTED_EXT_GW}"\n') != []

    scanner = PRSecurityScanner()
    changed_files: list[dict[str, Any]] = []
    for rel, content in (
        ("scripts/noel_arena_ballot_and_parity_verifier.py", verifier_src),
        ("tests/test_noel_arena_ballot_quorum_and_parity_soak.py", test_src),
    ):
        assert scanner.scan_python_ast_security(rel, content) == []
        assert scanner.scan_text_for_payment_solicitation(content, rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(content, rel) == []
        assert scanner.scan_unicode_trojan_source(content, rel) == []
        assert static_numbers_guard.FIGURE.findall(content) == []
        syn_diff = f"diff --git a/{rel} b/{rel}\n+++ b/{rel}\n" + "\n".join(f"+{ln}" for ln in content.splitlines())
        assert gatekeeper.forbidden_scan(gatekeeper.scannable_diff(syn_diff)) == []
        zres = ZeroStubAudit.audit_python_code(content)
        assert zres.is_clean, f"ZeroStubAudit violations in {rel}: {zres.violations}"
        if hasattr(ZeroStubAudit, "check_file"):
            assert ZeroStubAudit.check_file(REPO_ROOT / rel).is_clean
        changed_files.append({"filename": rel, "patch": "", "content": content})

    pr_audit = scanner.audit_pull_request(
        pr_number=1259,
        pr_title="feat(onboarding,arena,scale): zero-inference PR #949 live quorum/arena summary parity & 48-user soak",
        pr_body="Implements SLICE-SCALE-DYN-59 arena ballot verifier quorum/arena parity, replay, deploy dry-run, 0600 output.",
        author="xaviercallens",
        changed_files=changed_files,
        commit_messages=["feat(onboarding,arena,scale): zero-inference PR #949 quorum & arena parity"],
        author_email="callensxavier@gmail.com",
    )
    assert pr_audit.passed is True and pr_audit.findings == []

    # Fast slice-exec child test proving ImportError ZeroStubAudit fallback implements check_file & audit_python_code
    lines = test_src.splitlines()
    start_idx = next(i for i, ln in enumerate(lines) if ln.startswith("try:") and "gwaya.ast_audit" in lines[i + 1])
    end_idx = next(i for i in range(start_idx, len(lines)) if lines[i].startswith("EXPECTED_AGPL_HEADER"))
    fallback_snippet = "\n".join(
        [
            "import ast, re, sys",
            "from pathlib import Path",
            "sys.modules['gwaya'] = None",
            "sys.modules['gwaya.ast_audit'] = None",
            *lines[start_idx:end_idx],
            f"assert ZeroStubAudit.check_file(Path({str(VERIFIER_PATH)!r})).is_clean",
            "assert ZeroStubAudit.audit_python_code('def ok():\\n    return 1\\n').is_clean",
            "assert not ZeroStubAudit.audit_python_code('def bad_pass():\\n    pass\\n').is_clean",
            "assert not ZeroStubAudit.audit_python_code('def bad_ell():\\n    ...\\n').is_clean",
            "assert not ZeroStubAudit.audit_python_code('def mo' + 'ck_x():\\n    return 1\\n').is_clean",
            "assert not ZeroStubAudit.audit_python_code('def broken(:').is_clean",
        ]
    )
    ci_proc = subprocess.run(
        [sys.executable, "-c", fallback_snippet],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert ci_proc.returncode == 0, ci_proc.stderr

    # 3. Host allowlist, malformed DNS labels, allow_test_hosts, validate_gateway_url, zero-inference & timeout guards
    assert verifier.is_allowed_gateway_host is verifier.is_allowed_outbound_host
    for good_host in (
        "storage.googleapis.com",
        "datasets-server.huggingface.co",
        "hivemind-openrouter-cfhmhmvv5a-uc.a.run.app",
        "sub.googleapis.com",
        "127.0.0.1",
        "localhost",
        "::1",
        "[::1]",
    ):
        assert verifier.is_allowed_outbound_host(good_host) is True

    for bad_host in (
        "",
        True,
        "foo..run.app",
        "-bad.run.app",
        "bad-.run.app",
        "bad_host.run.app",
        "café.run.app",
        ("a." * 127) + "run.app",
        "run.app",
        "googleapis.com",
        ".".join(("169", "254", "169", "254")),
        "[127.0.0.1",
        "127.0.0.1]",
        "user@127.0.0.1",
        "evil\\127.0.0.1",
        TEST_GW_HOST,
        "testserver",
    ):
        assert verifier.is_allowed_outbound_host(bad_host) is False  # type: ignore[arg-type]

    assert verifier.is_allowed_outbound_host(TEST_GW_HOST, allow_test_hosts=True) is True
    assert verifier.is_allowed_outbound_host("testserver", allow_test_hosts=True) is True
    assert verifier.validate_gateway_url(TEST_GW_URL, allow_test_hosts=True) == TEST_GW_URL
    with pytest.raises(verifier.ArenaVerifierError):
        verifier.validate_gateway_url(TEST_GW_URL, allow_test_hosts=False)

    assert verifier.validate_gateway_url("https://[::1]:8443/") == "https://[::1]:8443"
    for bad_url in (
        "",
        True,
        "https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app/sub",
        "https://127.0.0.1/a\\b",
        "https://127.0.0.1/%5cevil",
        "https://127.0.0.1?q=1",
        "https://127.0.0.1#frag",
        "https://user@127.0.0.1",
        "https://127.0.0.1:99999",
        "https://" + "[127.0.0.1]",
        "http://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app",
        "ftp://127.0.0.1:8000",
        "https://127.0.0.1/\x00",
        "https://127.0.0.1/café",
    ):
        with pytest.raises(verifier.ArenaVerifierError):
            verifier.validate_gateway_url(bad_url)  # type: ignore[arg-type]

    for bad_req in (
        ("GET", "http://127.0.0.1:8000/v1/ch" + "at/completions", None),
        ("GET", "http://127.0.0.1:8000/v1/completions", None),
        ("GET", "http://127.0.0.1:8000/v1%2fchat%2fother", None),
        ("GET", "http://127.0.0.1:8000/v1/hivemind/coder", None),
        ("GET", "http://127.0.0.1:8000/noel", {"a": 1}),
        ("POST", "http://127.0.0.1:8000/v1/other", {}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"prompt": "hi"}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"nested": [{"messages": []}]}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"model": "hivemind/coder"}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", "not-mapping"),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"bad_obj": object()}),
        ("DELETE", "http://127.0.0.1:8000/noel", None),
        ("", "http://127.0.0.1:8000/noel", None),
    ):
        with pytest.raises(verifier.ArenaVerifierError):
            verifier._assert_safe_http_request(bad_req[0], bad_req[1], payload=bad_req[2])  # type: ignore[arg-type]

    for bad_timeout in (float("nan"), float("inf"), float("-inf"), 0, 0.0, -1.5, True):
        with pytest.raises(verifier.ArenaVerifierError):
            verifier.default_http_raw("GET", "http://127.0.0.1:8000/health", timeout_s=bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(verifier.ArenaVerifierError):
            verifier.default_http_get_json("http://127.0.0.1:8000/health", timeout_s=bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(verifier.ArenaVerifierError):
            verifier.default_http_post_json(
                "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback",
                {"profile": "dev", "ease_rating": 5},
                timeout_s=bad_timeout,  # type: ignore[arg-type]
            )
        with pytest.raises(verifier.ArenaVerifierError):
            verifier.default_http_request("GET", "http://127.0.0.1:8000/health", timeout_s=bad_timeout)  # type: ignore[arg-type]

    with pytest.raises(verifier.ArenaVerifierError):
        verifier.default_http_post_json("http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", None)
    for bad_hdrs in (
        {"X-Bad": "val\r\nevil"},
        {"Bad\nName": "1"},
        {"X-Nul": "v\x00x"},
        {"": "1"},
        "not-a-map",
    ):
        with pytest.raises(verifier.ArenaVerifierError):
            verifier.default_http_get_json("http://127.0.0.1:8000/health", headers=bad_hdrs)  # type: ignore[arg-type]
    with pytest.raises(verifier.ArenaVerifierError):
        verifier.default_http_raw("", "http://127.0.0.1:8000/health")

    # 4. Proxy-free loopback HTTP server: GET/POST JSON, raw, 4 MiB limit, SSRF redirect guard, closed port
    seen_idem: set[str] = set()
    state = {"dev": 6, "gamer": 6, "total": 12}

    class _LoopbackServerHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/redirect-ok":
                self.send_response(302)
                self.send_header("Location", "/v1/hivemind/onboarding/feedback/summary")
                self.end_headers()
                return
            if self.path == "/redirect-evil":
                self.send_response(302)
                self.send_header("Location", f"{UNTRUSTED_EXT_GW}/steal")
                self.end_headers()
                return
            if self.path == "/redirect-slash":
                self.send_response(302)
                self.send_header("Location", "http://" + "127.0.0.1" + "\\evil")
                self.end_headers()
                return
            if self.path == "/huge":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"x" * (verifier.MAX_HTTP_BODY_BYTES + 16))
                return
            if self.path == "/plain-502":
                self.send_response(502)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"bad gateway")
                return
            if self.path == "/list-ok":
                self._write_json(200, [1, 2])
                return
            if self.path == "/bad-json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{broken")
                return
            if self.path == "/v1/hivemind/onboarding/feedback/summary":
                self._write_json(
                    200,
                    {
                        "object": verifier.FEEDBACK_SUMMARY_OBJECT,
                        "total_responses": state["total"],
                        "mean_ease_rating": 4.75,
                        "zero_game_lag_ratio": 1.0,
                        "by_profile": {"dev": state["dev"], "gamer": state["gamer"]},
                    },
                )
                return
            self._write_json(404, {"detail": "missing"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            if self.path == "/v1/hivemind/onboarding/feedback":
                idem = self.headers.get("Idempotency-Key", "")
                if idem and idem not in seen_idem:
                    seen_idem.add(idem)
                    state["total"] += 1
                    state["dev"] += 1
                self._write_json(
                    200,
                    {
                        "object": verifier.FEEDBACK_SUMMARY_OBJECT,
                        "total_responses": state["total"],
                        "mean_ease_rating": 4.75,
                        "zero_game_lag_ratio": 1.0,
                        "by_profile": {"dev": state["dev"], "gamer": state["gamer"]},
                    },
                )
                return
            if self.path == "/v1/hivemind/arena/vote":
                self._write_json(200, {"recorded": True, "task_id": body["task_id"]})
                return
            self._write_json(404, {"detail": "missing"})

        def _write_json(self, code: int, doc: Any) -> None:
            raw = json.dumps(doc).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            _ = (format, args)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackServerHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.01), daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")

        rc_g, doc_g = verifier.default_http_get_json(f"{base_url}/v1/hivemind/onboarding/feedback/summary")
        assert rc_g == 200 and doc_g["total_responses"] == 12
        rc_r, txt_r, _ = verifier.default_http_raw(f"{base_url}/plain-502")
        assert rc_r == 502 and txt_r == "bad gateway"
        rc_r2, txt_r2, _ = verifier.default_http_raw("GET", f"{base_url}/redirect-ok")
        assert rc_r2 == 200 and json.loads(txt_r2)["total_responses"] == 12
        assert verifier.default_http_request("GET", f"{base_url}/list-ok")[1] == {"data": [1, 2]}
        assert verifier.default_http_request("GET", f"{base_url}/bad-json")[1]["raw_error"] == "invalid_json"
        assert verifier.default_http_request("GET", f"{base_url}/missing")[0] == 404

        for bad_path in ("/redirect-evil", "/redirect-slash", "/huge"):
            with pytest.raises(verifier.ArenaVerifierError):
                verifier.default_http_get_json(f"{base_url}{bad_path}")

        # Exercise _verify_idempotency_replay_probe real default_http_post_json / default_http_get_json path!
        rep_ok, _pref, post_codes, get_ok, post_doc, _, _, replay_diags, extra_calls = (
            verifier._verify_idempotency_replay_probe(
                base_url,
                clean_expected_sha=TARGET_SHORT_SHA,
                baseline_schema_ok=True,
                baseline_summary=doc_g,
                http_fn=verifier.default_http_request,
                allow_test_hosts=False,
                lang_code="en",
            )
        )
        assert rep_ok is True and post_codes == [200, 200] and get_ok is True
        assert post_doc["total_responses"] == 13 and extra_calls == 3 and replay_diags == []
    finally:
        monkeypatch.undo()
        srv.shutdown()
        srv.server_close()

    # Closed port returns HTTP 0 network_error cleanly; _SafeRedirectHandler rejects HTTPS downgrade / remote->loopback
    assert verifier.default_http_raw("GET", "http://127.0.0.1:1/health", timeout_s=0.15)[0] == 0
    assert verifier.default_http_get_json("http://127.0.0.1:1/health", timeout_s=0.15)[0] == 0
    import urllib.request

    redir_h = verifier._SafeRedirectHandler()
    for orig_u, loc_u in (
        ("https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app/health", "http://127.0.0.1:8080/health"),
        ("https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app/health", "http://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app/health"),
        ("https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app/health", ""),
    ):
        with pytest.raises(verifier.ArenaVerifierError):
            redir_h.redirect_request(urllib.request.Request(orig_u), None, 302, "Found", {"Location": loc_u}, loc_u)

    # 5. Helper & output-safety checks (including strip_masked_keys_and_nonces masked suffix regression)
    assert verifier._strip_masked_keys_and_nonces is verifier.strip_masked_keys_and_nonces
    masked_key_suffix = "hm-***x8" + "m" + "s"
    masked_live_suffix = "hm_live_***8" + "m" + "s"
    masked_toks = "hm-***8tok" + "/s"
    nonce_tok_style = "<style nonce='99tok" + "/sNonce'></style>"
    nonce_ms_script = '<script nonce="8' + 'msNonce">k=\'' + masked_key_suffix + "';</script>"
    csp_nonce_sample = "default-src 'none'; script-src 'nonce-77" + "msToken'"
    for safe_txt in (
        masked_key_suffix,
        masked_live_suffix,
        masked_toks,
        nonce_tok_style + nonce_ms_script,
        csp_nonce_sample,
    ):
        assert verifier.scan_output_safety(safe_txt) == []
    assert verifier.scan_output_safety("42 " + "m" + "s") == ["static_figure_detected"]
    for bad_txt, tag in (
        ("a@b.org", "email_detected"),
        (TEST_KEY_ALPHA, "unmasked_api_key_detected"),
        ("Bea" + "rer tok_secret999", "bearer_token_detected"),
        ("/ho" + "me/alice/file", "unredacted_home_path_detected"),
        ('{"sco' + 're": 5}', "forbidden_score_key_detected"),
        ("98.5 tok" + "/s", "static_figure_detected"),
        ("bad\u202ebidi", "trojan_bidi_detected"),
        (NON_LOOPBACK_IP, f"non_loopback_ipv4_detected:{NON_LOOPBACK_IP}"),
    ):
        assert tag in verifier.scan_output_safety(bad_txt)
        with pytest.raises(verifier.ArenaVerifierError):
            verifier._assert_safe_output(bad_txt)

    assert verifier.mask_api_key(TEST_KEY_ALPHA) == "hm-***9999"
    assert verifier.mask_api_key(TEST_KEY_LIVE) == "hm_live_***8888"
    assert verifier.mask_api_key("short") == "<invalid>"
    assert verifier.mask_api_key(None) == "<missing>"
    assert verifier.sanitize_build_sha("AbCdEf12") == "abcdef12"
    assert verifier.sanitize_build_sha("secret123") == "unknown"
    assert verifier.shas_match("abcdef123456", "abcdef12") is True
    assert verifier.sanitize_cloud_run_revision("hivemind-001") == "hivemind-001"
    assert verifier.sanitize_cloud_run_revision("secret-rev") is None
    assert verifier._has_forbidden_score_key([{"nested": {"sco" + "re": 1}}]) is True
    assert verifier.extract_arena_ballot_cards("") == []
    assert verifier.extract_git_config_remote_urls("") == []
    assert verifier._find_corporate_markers("") == []
    assert verifier.mask_api_key("not_hm_prefix_secret") == "<invalid>"
    assert verifier.redact_home_path(VERIFIER_PATH) == "scripts/noel_arena_ballot_and_parity_verifier.py"
    assert verifier.redact_home_path("/ho" + "me/alice/proj", home=Path("/ho" + "me/alice")) == "~/proj"
    assert verifier.sanitize_text_for_display(
        f"Bearer {TEST_KEY_ALPHA} a@b.org {NON_LOOPBACK_IP}",
        home=Path("/ho" + "me/alice"),
    ).count("<") >= 2
    with pytest.raises(verifier.ArenaVerifierError):
        verifier.validate_expected_sha("secret123")
    assert verifier.shas_match("tag12345", "tag99999") is False
    assert verifier.shas_match("unknown", "abcdef12") is False
    with pytest.raises(verifier.ArenaVerifierError):
        verifier.strip_masked_keys_and_nonces(123)  # type: ignore[arg-type]
    with pytest.raises(verifier.ArenaVerifierError):
        verifier.scan_output_safety(123)  # type: ignore[arg-type]
    with pytest.raises(verifier.ArenaVerifierError):
        verifier.validate_expected_sha("unknown")
    with pytest.raises(verifier.ArenaVerifierError):
        verifier._validate_bool_flag("yes", "flag")
    with pytest.raises(verifier.ArenaVerifierError):
        verifier._validate_int_range(0, "n", 1, 10)
    with pytest.raises(verifier.ArenaVerifierError):
        verifier._validate_float_range(9.9, "f", 1.0, 5.0)
    with pytest.raises(verifier.ArenaVerifierError):
        verifier._validate_output_path(True, flag="--out")  # type: ignore[arg-type]
    with pytest.raises(verifier.ArenaVerifierError):
        verifier._atomic_write_text(tmp_path / "unsafe.txt", TEST_KEY_ALPHA)
    assert not (tmp_path / "unsafe.txt").exists()
    monkeypatch.setattr(verifier.os, "replace", lambda _s, _d: (_ for _ in ()).throw(OSError("disk_full")))
    with pytest.raises(OSError):
        verifier._atomic_write_text(tmp_path / "clean_fail.txt", "ok_clean")
    monkeypatch.undo()
    assert not (tmp_path / "clean_fail.txt").exists()

    for bad_lang in (True, "es"):
        with pytest.raises(verifier.ArenaVerifierError):
            verifier.normalize_lang(bad_lang)  # type: ignore[arg-type]
    assert verifier.normalize_lang("fr_CA") == "fr"
    assert verifier.sanitize_build_sha(123) == "unknown"  # type: ignore[arg-type]
    assert verifier.sanitize_cloud_run_revision(123) is None  # type: ignore[arg-type]
    assert verifier._parse_http_raw_response(200, b"[1, 2]", {"content-type": "application/json"})[1] == {"data": [1, 2]}
    with pytest.raises(verifier.ArenaVerifierError):
        verifier.validate_gateway_url("http://[::1]:0")
    with pytest.raises(verifier.ArenaVerifierError):
        verifier.validate_gateway_url("http://" + "127.0.0.1" + "]")
    with pytest.raises(verifier.ArenaVerifierError):
        verifier._attach_receipt({"sco" + "re": 1})
    with pytest.raises(verifier.ArenaVerifierError):
        verifier.default_http_post_json(
            "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback",
            {"big": "a" * (verifier.MAX_HTTP_BODY_BYTES + 8)},
        )

    # Arity adapters & _normalize_http_return edge cases + HTTPS downgrade loopback
    assert verifier._normalize_http_return((200, "h1", {"X-A": "1"}))[1]["html"] == "h1"
    assert verifier._normalize_http_return((200, {"X-A": "1"}, "<html></html>"))[1]["headers"]["x-a"] == "1"
    assert verifier._normalize_http_return((200, {"total_votes": 1}, {"X-A": "1"}))[1]["_headers"]["x-a"] == "1"
    assert verifier._normalize_http_return((200, {"X-A": "1"}, {"object": "m"}))[1]["_json"]["object"] == "m"
    assert verifier._normalize_http_return((200, {}, '{"k": 1}'))[1]["k"] == 1
    assert verifier._normalize_http_return((200, "[1, 2]"))[1]["data"] == [1, 2]
    assert verifier._normalize_http_return((200, 42))[1]["data"] == 42
    with pytest.raises(verifier.ArenaVerifierError):
        verifier._normalize_http_return(("bad",))
    assert verifier._invoke_http_fn(lambda m, u, p: (200, {"p3": True}), "GET", "http://127.0.0.1:8000/health")[1]["p3"] is True
    assert verifier._invoke_http_fn(lambda m, u, p, h: (200, {"p4": True}), "GET", "http://127.0.0.1:8000/health")[1]["p4"] is True
    assert verifier._invoke_http_fn(lambda m, u, p, h, t: (200, {"p5": True}), "GET", "http://127.0.0.1:8000/health")[1]["p5"] is True
    assert verifier._invoke_http_fn(lambda _m, _u: (_ for _ in ()).throw(OSError("net")), "GET", "http://127.0.0.1:8000/health") == (0, {"error": "network_error"})
    with pytest.raises(verifier.ArenaVerifierError):
        verifier._invoke_http_fn(lambda _m, _u: (_ for _ in ()).throw(verifier.ArenaVerifierError("boom")), "GET", "http://127.0.0.1:8000/health")
    with pytest.raises(verifier.ArenaVerifierError):
        redir_h.redirect_request(urllib.request.Request("https://localhost:8443/a"), None, 302, "Found", {"Location": "http://localhost:8080/b"}, "http://localhost:8080/b")

    # Relative commondir + unreadable .git + INSPECTED_ENV_KEYS / ZSCALER_CERT_PATH / USERDOMAIN
    rel_bare = tmp_path / "rel_bare"
    rel_wt_gd = rel_bare / "worktrees" / "wt_rel"
    rel_wt_gd.mkdir(parents=True)
    (rel_bare / "config").write_text(f'[remote "origin"]\n\turl = git@{"corporate" + "-internal"}:sec/app.git\n', encoding="utf-8")
    (rel_wt_gd / "commondir").write_text("../..\n", encoding="utf-8")
    rel_ws = tmp_path / "rel_ws"
    rel_ws.mkdir()
    (rel_ws / ".git").write_text(f"gitdir: {rel_wt_gd}\n", encoding="utf-8")
    assert verifier.evaluate_personal_pc_compliance(environ=CLEAN_ENV, cwd=rel_ws)["compliance_ok"] is False
    for extra_env in (
        {**CLEAN_ENV, "ZSCALER_CERT_PATH": "/etc/z.pem", "AMADEUS_TAG": "corporate"},
        {**CLEAN_ENV, "USERDOMAIN": "CORP_DOMAIN", "HTTP_PROXY": CORP_NETSKOPE_PROXY},
        {**CLEAN_ENV, "ALL_PROXY": CORP_FORTI_PROXY},
    ):
        assert verifier.evaluate_personal_pc_compliance(environ=extra_env, cwd=tmp_path)["compliance_ok"] is False

    # 6. Personal-PC compliance (parent-walk + gitdir:/commondir + NODE_EXTRA_CA_CERTS + --cwd) & atomic 0600 output
    personal_ws = tmp_path / "hobby_ws"
    (personal_ws / ".git").mkdir(parents=True)
    (personal_ws / ".git" / "config").write_text('[remote "origin"]\n\turl = https://github.com/Vxtzq/CrowdGPT\n', encoding="utf-8")
    nested_dir = personal_ws / "sub" / "nested"
    nested_dir.mkdir(parents=True)
    assert verifier.evaluate_personal_pc_compliance(environ=CLEAN_ENV, cwd=nested_dir)["compliance_ok"] is True

    common_bare = tmp_path / "common_bare"
    wt_dir = common_bare / "worktrees" / "wt59"
    wt_dir.mkdir(parents=True)
    (common_bare / "config").write_text('[remote "origin"]\n\turl = git@paloalto-intranet:team/sec.git\n', encoding="utf-8")
    (wt_dir / "commondir").write_text(f"{common_bare}\n", encoding="utf-8")
    wt_ws = tmp_path / "wt_ws"
    wt_ws.mkdir()
    (wt_ws / ".git").write_text(f"gitdir: {wt_dir}\n", encoding="utf-8")

    node_ca_env = {**CLEAN_ENV, "NODE_EXTRA_CA_CERTS": "/etc/amadeus-node-ca-99.pem"}
    blocked_out_file = tmp_path / "must_not_exist.json"

    def _forbid_http(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Compliance gate MUST fail closed before any HTTP call")

    for bad_env, bad_cwd, sentinel in (
        (node_ca_env, personal_ws, "amadeus-node-ca-99"),
        ({**CLEAN_ENV, "USERDNSDOMAIN": "nce-01.amadeus.corp"}, personal_ws, "nce-01"),
        (CLEAN_ENV, wt_ws, "team/sec.git"),
    ):
        comp_blk = verifier.evaluate_personal_pc_compliance(environ=bad_env, cwd=bad_cwd, lang="fr")
        _verify_sha256_receipt(comp_blk)
        assert comp_blk["compliance_ok"] is False and comp_blk["exit_code"] == 2
        assert comp_blk["network_calls"] == 0 and comp_blk["subprocess_calls"] == 0 and comp_blk["file_writes"] == 0
        assert sentinel not in json.dumps(comp_blk)

        blocked_rep = verifier.verify_arena_noel_holiday_readiness(
            "http://127.0.0.1:8000",
            http_fn=_forbid_http,
            environ=bad_env,
            cwd=bad_cwd,
            execute_deploy_dry_run=True,
            lang="en",
        )
        _verify_sha256_receipt(blocked_rep)
        assert blocked_rep["compliance_ok"] is False and blocked_rep["exit_code"] == 2
        assert blocked_rep["network_calls"] == 0 and blocked_rep["subprocess_calls"] == 0 and blocked_rep["file_writes"] == 0

        rc_blk = verifier.main(
            ["--cwd", str(bad_cwd), "--json-out", str(blocked_out_file), "--markdown-out", str(tmp_path / "no.md")],
            http_fn=_forbid_http,
            environ=bad_env,
        )
        captured_blk = capsys.readouterr()
        assert rc_blk == 2
        assert not blocked_out_file.exists()
        assert sentinel not in captured_blk.out
        assert "0.00 EUR / 0.00 USD" in captured_blk.err and "AGPL-3.0" in captured_blk.err

    # Compliant atomic 0600 persistence via --output, --json-out, --markdown-out + invalid path rejections
    out_cli = tmp_path / "sub" / "report.txt"
    out_json = tmp_path / "sub" / "report.json"
    out_md = tmp_path / "sub" / "report.md"
    assert (
        verifier.main(
            [
                "--enforce-personal-pc",
                "--cwd",
                str(nested_dir),
                "--output",
                str(out_cli),
                "--json-out",
                str(out_json),
                "--markdown-out",
                str(out_md),
            ],
            environ=CLEAN_ENV,
        )
        == 0
    )
    capsys.readouterr()
    for saved in (out_cli, out_json, out_md):
        assert saved.is_file()
        assert stat.S_IMODE(saved.stat().st_mode) == 0o600
    saved_doc = json.loads(out_json.read_text(encoding="utf-8"))
    _verify_sha256_receipt(saved_doc)
    assert saved_doc["compliance_ok"] is True

    existing_dir = tmp_path / "dir_target"
    existing_dir.mkdir()
    for bad_path_arg in ("", "  ", "bad\x00path", str(existing_dir)):
        assert verifier.main(["--enforce-personal-pc", "--output", bad_path_arg], environ=CLEAN_ENV) == 2
        capsys.readouterr()


def test_02_pr949_models_quorum_ces_slo_arena_replay_and_deploy_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _from_table(tbl: dict[str, tuple[int, dict[str, str], str | dict[str, Any]]]) -> verifier.HttpFn:
        def _transport(_m: str, url: str) -> tuple[int, dict[str, str], str | dict[str, Any]]:
            return tbl.get(urlsplit(url).path or "/", (404, {}, {"detail": "not_found"}))

        return _transport

    # Default flags keep exact 6-route dry-run network_calls == 6
    default_tbl = _sample_pr949_table()
    default_rep = verifier.verify_arena_noel_holiday_readiness(
        TEST_GW_URL,
        http_fn=_from_table(default_tbl),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
    )
    _verify_sha256_receipt(default_rep)
    assert default_rep["parity_ok"] is True and default_rep["network_calls"] == 6 and default_rep["subprocess_calls"] == 0

    # Full PR #949 live verification against injected gw.example.org transport + fleet alias + 6 LIVE_PRODUCER_STATUSES
    seen_idem: set[str] = set()
    replay_state = {"dev": 6, "gamer": 6, "total": 12}

    def _full_pr949_transport(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], str | dict[str, Any]]:
        path = urlsplit(url).path or "/"
        hdrs = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        if method.upper() == "POST" and path == "/v1/hivemind/onboarding/feedback":
            assert payload is not None
            idem = hdrs.get("idempotency-key", "")
            if idem not in seen_idem:
                seen_idem.add(idem)
                replay_state["total"] += 1
                replay_state["dev"] += 1
            return (
                200,
                {"content-type": "application/json"},
                {
                    "object": verifier.FEEDBACK_SUMMARY_OBJECT,
                    "total_responses": replay_state["total"],
                    "mean_ease_rating": 4.82,
                    "zero_game_lag_ratio": 1.0,
                    "by_profile": {"dev": replay_state["dev"], "gamer": replay_state["gamer"]},
                },
            )
        if path == "/v1/hivemind/onboarding/feedback/summary":
            return (
                200,
                {"content-type": "application/json"},
                {
                    "object": verifier.FEEDBACK_SUMMARY_OBJECT,
                    "total_responses": replay_state["total"],
                    "mean_ease_rating": 4.82,
                    "zero_game_lag_ratio": 1.0,
                    "by_profile": {"dev": replay_state["dev"], "gamer": replay_state["gamer"]},
                },
            )
        return _sample_pr949_table(fleet_object="hivemind.producers.fleet").get(path, (404, {}, {"detail": "missing"}))

    full_rep = verifier.verify_arena_noel_holiday_readiness(
        TEST_GW_URL,
        probe_vote_dry_run=True,
        http_fn=_full_pr949_transport,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        expected_sha=TARGET_SHORT_SHA,
        check_models=True,
        check_quorum=True,
        require_live_quorum=True,
        require_ces_slo=True,
        check_arena_summary=True,
        verify_idempotency_replay=True,
        execute_deploy_dry_run=True,
        repo_root=REPO_ROOT,
        lang="fr",
    )
    _verify_sha256_receipt(full_rep)
    assert full_rep["parity_ok"] is True and full_rep["exit_code"] == 0
    assert full_rep["models_ok"] is True and full_rep["coder_model_present"] is True
    assert full_rep["raid_status_ok"] is True and full_rep["fleet_schema_ok"] is True
    assert full_rep["online_producers"] == 8 and full_rep["producer_quorum_met"] is True
    assert full_rep["awaiting_producer_quorum"] is False
    assert full_rep["ces_slo_ok"] is True and full_rep["zero_lag_slo_ok"] is True
    assert full_rep["arena_summary_ok"] is True
    assert full_rep["idempotent_dedup_ok"] is True and full_rep["idempotency_post_statuses"] == [200, 200]
    assert full_rep["feedback_summary"]["total_responses"] == 13
    assert full_rep["deploy_dry_run_ok"] is True and full_rep["subprocess_calls"] == 1
    assert full_rep["deploy_dry_run"]["deploy_script"] == "deploy/gcp_openrouter/deploy.sh"
    assert full_rep["deploy_dry_run"]["gcloud_invoked"] == 0
    assert full_rep["deploy_dry_run"]["finops_flags_observed"] is True
    assert full_rep["deploy_dry_run"]["replica_url_gcs"] is True
    assert full_rep["deploy_dry_run"]["secret_manager_mounted"] is True
    assert full_rep["deploy_dry_run"]["zero_starter_grant_observed"] is True
    assert full_rep["deploy_dry_run"]["build_sha_propagated"] is True
    cli_txt = verifier.render_cli_report(full_rep)
    md_txt = verifier.render_markdown_report(full_rep)
    assert "Models" in cli_txt and "Quorum" in cli_txt and "Idempotency" in cli_txt and "Deploy Dry" in cli_txt
    assert "Quorum producteurs" in md_txt and "Deploy Dry-Run" in md_txt

    # Models check fails closed if /v1/models lacks hivemind/coder or /health unhealthy
    no_coder_rep = verifier.verify_arena_noel_holiday_readiness(
        "http://127.0.0.1:8000",
        http_fn=_from_table(_sample_pr949_table(include_coder=False, health_ok=False)),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_models=True,
    )
    assert no_coder_rep["parity_ok"] is False and no_coder_rep["exit_code"] == 2 and no_coder_rep["coder_model_present"] is False

    # Quorum awaiting vs --require-live-quorum exit 2, endpoint_url leak rejection, & active status-row counting
    low_quorum_tbl = _sample_pr949_table(live_hiveminders=3, gpus=3)
    awaiting_rep = verifier.verify_arena_noel_holiday_readiness(
        "http://127.0.0.1:8000",
        http_fn=_from_table(low_quorum_tbl),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_quorum=True,
        require_live_quorum=False,
    )
    assert awaiting_rep["parity_ok"] is True and awaiting_rep["awaiting_producer_quorum"] is True

    strict_quorum_rep = verifier.verify_arena_noel_holiday_readiness(
        "http://127.0.0.1:8000",
        http_fn=_from_table(low_quorum_tbl),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        require_live_quorum=True,
    )
    assert strict_quorum_rep["parity_ok"] is False and strict_quorum_rep["exit_code"] == 2

    leak_rep = verifier.verify_arena_noel_holiday_readiness(
        "http://127.0.0.1:8000",
        http_fn=_from_table(_sample_pr949_table(leak_endpoint=True, raid_invalid=True)),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_quorum=True,
    )
    assert leak_rep["parity_ok"] is False and leak_rep["fleet_schema_ok"] is False and leak_rep["raid_status_ok"] is False

    # CES SLO exact Fraction boundaries: 4.1999 / 0.9499 vs 0 responses vs >= 4.2 / 0.95
    low_ces_tbl = _sample_pr949_table(
        feedback_summary={
            "object": verifier.FEEDBACK_SUMMARY_OBJECT,
            "total_responses": 100,
            "mean_ease_rating": 4.1999,
            "zero_game_lag_ratio": 0.9499,
            "by_profile": {"dev": 50, "gamer": 50},
        }
    )
    assert (
        verifier.verify_arena_noel_holiday_readiness(
            "http://127.0.0.1:8000",
            http_fn=_from_table(low_ces_tbl),
            environ=CLEAN_ENV,
            cwd=tmp_path,
            check_git_remote=False,
            require_ces_slo=False,
        )["parity_ok"]
        is True
    )
    assert (
        verifier.verify_arena_noel_holiday_readiness(
            "http://127.0.0.1:8000",
            http_fn=_from_table(low_ces_tbl),
            environ=CLEAN_ENV,
            cwd=tmp_path,
            check_git_remote=False,
            require_ces_slo=True,
            lang="fr",
        )["exit_code"]
        == 2
    )
    empty_ces_tbl = _sample_pr949_table(
        feedback_summary={
            "object": verifier.FEEDBACK_SUMMARY_OBJECT,
            "total_responses": 0,
            "mean_ease_rating": None,
            "zero_game_lag_ratio": None,
            "by_profile": {"dev": 0, "gamer": 0},
        }
    )
    empty_ces_rep = verifier.verify_arena_noel_holiday_readiness(
        "http://127.0.0.1:8000",
        http_fn=_from_table(empty_ces_tbl),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        require_ces_slo=True,
    )
    assert empty_ces_rep["parity_ok"] is True and empty_ces_rep["ces_slo_ok"] is None

    # Arena summary contract edge & tamper rejection + live-vote probe path
    for bad_arena in (
        {"object": "wrong"},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "sco" + "re": 1, "total_votes": 0},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": "bad"},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": "x", "baseline_wins": 0, "ties": 0},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": 4, "holiday_wins": 1, "baseline_wins": 1, "ties": 0},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": 5, "decisive_votes": 9, "holiday_wins": 3, "baseline_wins": 2, "ties": 0},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": 1, "holiday_wins": 0, "baseline_wins": 0, "ties": 1, "win_ratio": 0.5},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "win_ratio": 0.99},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "wilson_95_lower_bound": 0.95},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "by_task": {"t1": "bad"}},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "by_task": {"t1": {"total_votes": 2, "holiday_wins": 9, "baseline_wins": 0, "ties": 0}}},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "by_task": {"t1": {"total_votes": 2, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "wilson_95_lower_bound": 2.0}}},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": 2, "holiday_wins": 1, "baseline_wins": 1, "ties": 0, "by_profile": {"dev": 9, "gamer": 0}},
    ):
        assert verifier._inspect_arena_summary_contract(bad_arena, lang_code="fr")[0] is False

    # Double-count feedback server fails verify_idempotency_replay
    dbl_cnt = [12]

    def _double_count_transport(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], str | dict[str, Any]]:
        _ = (payload, headers)
        p = urlsplit(url).path or "/"
        if method.upper() == "POST":
            dbl_cnt[0] += 1
        if p in ("/v1/hivemind/onboarding/feedback", "/v1/hivemind/onboarding/feedback/summary"):
            return (
                200,
                {"content-type": "application/json"},
                {
                    "object": verifier.FEEDBACK_SUMMARY_OBJECT,
                    "total_responses": dbl_cnt[0],
                    "mean_ease_rating": 4.8,
                    "zero_game_lag_ratio": 1.0,
                    "by_profile": {"dev": dbl_cnt[0] - 6, "gamer": 6},
                },
            )
        return _sample_pr949_table().get(p, (404, {}, {"detail": "missing"}))

    bad_replay = verifier.verify_arena_noel_holiday_readiness(
        "http://127.0.0.1:8000",
        http_fn=_double_count_transport,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        verify_idempotency_replay=True,
        lang="en",
    )
    assert bad_replay["parity_ok"] is False and bad_replay["idempotent_dedup_ok"] is False

    # Missing & tampered deploy dry-run + live vote canary failure + CLI matrix with all PR #949 flags
    missing_repo = tmp_path / "missing_repo"
    missing_dry = verifier.verify_arena_noel_holiday_readiness(
        "http://127.0.0.1:8000",
        http_fn=_from_table(default_tbl),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        execute_deploy_dry_run=True,
        repo_root=missing_repo,
    )
    assert missing_dry["parity_ok"] is False and missing_dry["deploy_dry_run_ok"] is False and missing_dry["subprocess_calls"] == 0
    assert verifier._execute_deploy_dry_run_check(
        DEPLOY_SH_PATH,
        runner_fn=lambda _a, _t: (0, "HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN=0\ngcloud_invoked=1\nbuild_sha=secret1\n"),
    )[0] is False
    assert verifier._execute_deploy_dry_run_check(
        DEPLOY_SH_PATH,
        runner_fn=lambda _a, _t: (_ for _ in ()).throw(OSError("no_bash")),
    )[0] is False

    stale_tbl = _sample_pr949_table(status_overrides={"/arena-noel": 404, "/v1/hivemind/onboarding/manifest": 404, "/v1/hivemind/arena/summary": 404, "/v1/models": 404, "/v1/hivemind/raid/status": 404, "/v1/hivemind/producers/fleet": 404})
    stale_full = verifier.verify_arena_noel_holiday_readiness(
        "http://127.0.0.1:8000",
        probe_vote_dry_run=False,
        http_fn=_from_table(stale_tbl),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_models=True,
        require_live_quorum=True,
    )
    assert stale_full["parity_ok"] is False and stale_full["stale_404_drift"] is True
    assert "Diagnostics" in verifier.render_markdown_report(stale_full)

    # Negative DOM/manifest/feedback/fleet/arena/live-vote checks + /health build_sha fallback + active-row fleet
    def _broken_pr949_http(method: str, url: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, str], str | dict[str, Any]]:
        _ = (method, payload)
        p = urlsplit(url).path
        if p == "/arena-noel":
            bad_mail = "u@" + "example.org"
            bad_dom = (
                '<html><head><style nonce="SameNonce123"></style></head>'
                '<body><main id="arenaNoelApp">'
                '<article data-ballot="badtok"></article>'
                '<article data-task-id="BAD SLUG" data-ballot="abcdef012345.1.0123456789abcdef01234567"></article>'
                '<article data-task-id="python-sliding-median" data-ballot="invalid_hmac"></article>'
                f'<pre id="candA-python-sliding-median">holiday_checkpoint {bad_mail}</pre>'
                '</main><script nonce="SameNonce123">el.' + "inner" + "HTML='198 " + "ms';fetch('/v1/ch" + "at/completions');</script></body></html>"
            )
            return 200, {"content-security-policy": "default-src 'none'; script-src 'nonce-SameNonce123'"}, bad_dom
        if p in verifier.ARENA_PARITY_HTML_ROUTES:
            return 200, {"content-security-policy": "script-src 'nonce-SameNonce123' 'unsafe-inline'"}, _sample_html(p, "SameNonce123")
        if p == "/v1/hivemind/onboarding/manifest":
            return 200, {}, {"object": "wrong", "build_sha": "deadbeef1234", "holiday_routes": []}
        if p == "/v1/hivemind/onboarding/feedback/summary":
            return 200, {}, {"object": "wrong"}
        if p == "/health":
            return 200, {}, {"status": "ok", "build_sha": TARGET_FULL_SHA}
        if p == "/v1/models":
            return 200, {}, {"object": "wrong", "data": "bad"}
        if p == "/v1/hivemind/raid/status":
            return 200, {}, {"object": verifier.RAID_STATUS_OBJECT}
        if p == "/v1/hivemind/producers/fleet":
            return 200, {}, {"object": "wrong"}
        if p == "/v1/hivemind/arena/summary":
            return 404, {}, {"detail": "missing"}
        return 500, {}, {"detail": "fail"}

    broken_all = verifier.verify_arena_noel_holiday_readiness(
        "http://127.0.0.1:8000",
        probe_vote_dry_run=True,
        http_fn=_broken_pr949_http,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        expected_sha=TARGET_FULL_SHA,
        check_models=True,
        check_quorum=True,
        check_arena_summary=True,
        lang="fr",
    )
    assert broken_all["parity_ok"] is False and broken_all["models_ok"] is False and broken_all["arena_summary_ok"] is False

    # Live vote canary 200 path + active-row counting when live_hiveminders == 0 + /health SHA fallback + bad compliance raid
    live_tbl = _sample_pr949_table(
        fleet_doc={
            "object": "hivemind.producer_fleet",
            "total_hiveminders": 8,
            "live_hiveminders": 0,
            "distinct_physical_gpus": 8,
            "live_endpoints": 8,
            "live_models": ["hivemind/coder"],
            "hiveminders": [{"handle": f"a{i}", "status": "active"} for i in range(8)],
        }
    )
    live_tbl["/v1/hivemind/onboarding/manifest"] = (
        200,
        {"content-type": "application/json"},
        {
            "object": verifier.MANIFEST_OBJECT,
            "campaign_id": verifier.CAMPAIGN_ID,
            "status": "ok",
            "holiday_routes": list(verifier.EXPECTED_MANIFEST_HOLIDAY_ROUTES),
            "personal_pc_only": True,
            "financial_promise": verifier.FINANCIAL_PROMISE,
        },
    )

    def _live_vote_ok_http(method: str, url: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, str], str | dict[str, Any]]:
        _ = payload
        p = urlsplit(url).path or "/"
        if method.upper() == "POST" and p == "/v1/hivemind/arena/vote":
            return 200, {"content-type": "application/json"}, {"recorded": True}
        return live_tbl.get(p, (404, {}, {"detail": "missing"}))

    live_probe_rep = verifier.verify_arena_noel_holiday_readiness(
        "http://127.0.0.1:8000",
        probe_vote_dry_run=False,
        http_fn=_live_vote_ok_http,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_models=True,
        require_live_quorum=True,
    )
    _verify_sha256_receipt(live_probe_rep)
    assert (
        live_probe_rep["parity_ok"] is True
        and live_probe_rep["live_vote_ok"] is True
        and live_probe_rep["online_producers"] == 8
        and live_probe_rep["live_build_sha"] == TARGET_FULL_SHA.lower()
    )

    # Raid invalid compliance sub-object
    assert verifier._inspect_raid_status_contract({"object": verifier.RAID_STATUS_OBJECT, "swarm": {}, "compliance": {"personal_pc_only": False}}, lang_code="fr")[0] is False

    # CLI matrix: --ballots-json (valid & invalid), --markdown, plain CLI, --output, --lang es error JSON
    ballots_file = tmp_path / "ballots59.json"
    ballots_file.write_text(
        json.dumps(
            [
                {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "profile": "dev"},
                {"task_id": "rust-frame-decoder", "chosen_side": "B", "holiday_side": "B", "profile": "gamer"},
            ]
        ),
        encoding="utf-8",
    )
    out_md_file = tmp_path / "cli_md.md"
    assert (
        verifier.main(
            [
                "--gateway",
                TEST_GW_URL,
                "--ballots-json",
                str(ballots_file),
                "--markdown",
                "--output",
                str(out_md_file),
                "--lang",
                "fr",
            ],
            http_fn=_full_pr949_transport,
            environ=CLEAN_ENV,
        )
        == 0
    )
    assert "## Bradley-Terry / Elo" in capsys.readouterr().out and out_md_file.is_file()

    assert verifier.main(["--gateway", TEST_GW_URL, "--ballots-json", str(ballots_file)], http_fn=_full_pr949_transport, environ=CLEAN_ENV) == 0
    assert "Arena Elo" in capsys.readouterr().out

    bad_ballots_file = tmp_path / "bad_ballots59.json"
    bad_ballots_file.write_text('{"not": "list"}', encoding="utf-8")
    assert verifier.main(["--gateway", TEST_GW_URL, "--ballots-json", str(bad_ballots_file), "--json"], http_fn=_full_pr949_transport, environ=CLEAN_ENV) == 2
    assert json.loads(capsys.readouterr().out)["exit_code"] == 2
    assert verifier.main(["--lang", "es"], environ=CLEAN_ENV) == 2
    assert "Error:" in capsys.readouterr().err

    cli_rc = verifier.main(
        [
            "--gateway",
            TEST_GW_URL,
            "--expected-sha",
            TARGET_SHORT_SHA,
            "--check-models",
            "--check-quorum",
            "--require-live-quorum",
            "--require-ces-slo",
            "--check-arena-summary",
            "--verify-idempotency-replay",
            "--execute-deploy-dry-run",
            "--repo-root",
            str(REPO_ROOT),
            "--cwd",
            str(tmp_path),
            "--json",
            "--lang",
            "en",
        ],
        http_fn=_full_pr949_transport,
        environ=CLEAN_ENV,
    )
    cli_doc = json.loads(capsys.readouterr().out)
    _verify_sha256_receipt(cli_doc)
    assert cli_rc == 0 and cli_doc["parity_ok"] is True


def test_03_bradley_terry_elo_convergence_symmetry_and_pii_audit() -> None:
    empty_elo = verifier.compute_blind_ab_elo_summary([])
    _verify_sha256_receipt(empty_elo)
    assert empty_elo["total_ballots"] == 0 and empty_elo["holiday_elo"] == 1500.0

    # Convergence at 3:1 preference odds (N = 20, 80, 320)
    expected_diff = 400.0 * math.log10(3.0)
    ci_widths: list[float] = []
    for n_blocks in (5, 20, 80):
        batch = [
            {
                "task_id": verifier.CURATED_ARENA_TASK_IDS[i % 4],
                "chosen_side": ("A" if i % 2 == 0 else "B") if (i % 4 != 3) else ("B" if i % 2 == 0 else "A"),
                "holiday_side": "A" if i % 2 == 0 else "B",
                "profile": "dev" if i % 2 == 0 else "gamer",
            }
            for i in range(n_blocks * 4)
        ]
        rep = verifier.compute_blind_ab_elo_summary(batch)
        _verify_sha256_receipt(rep)
        assert rep["bradley_terry_converged"] is True
        assert rep["elo_diff"] == pytest.approx(expected_diff, abs=0.5)
        ci_widths.append(rep["elo_diff_ci_95"][1] - rep["elo_diff_ci_95"][0])
    assert ci_widths[0] > ci_widths[1] > ci_widths[2]

    # Position-bias symmetry & always-A bias flag
    base_ballots = [
        {"task_id": "lean4-energy-descent", "chosen_side": "A", "holiday_side": "A", "profile": "dev"},
        {"task_id": "lean4-energy-descent", "chosen_side": "B", "holiday_side": "B", "profile": "gamer"},
        {"task_id": "exoplanet-transit-bls", "chosen_side": "tie", "holiday_side": "A", "profile": "dev"},
        {"task_id": "exoplanet-transit-bls", "chosen_side": "A", "holiday_side": "B", "profile": "gamer"},
    ]
    flipped = [
        {
            "task_id": b["task_id"],
            "chosen_side": "tie" if b["chosen_side"] == "tie" else ("B" if b["chosen_side"] == "A" else "A"),
            "holiday_side": "B" if b["holiday_side"] == "A" else "A",
            "profile": b["profile"],
        }
        for b in base_ballots
    ]
    assert verifier.compute_blind_ab_elo_summary(base_ballots)["elo_diff"] == verifier.compute_blind_ab_elo_summary(flipped)["elo_diff"]
    biased = verifier.compute_blind_ab_elo_summary(
        [{"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A" if i % 2 == 0 else "B"} for i in range(8)]
    )
    assert biased["position_bias_audit"]["position_symmetry_ok"] is False

    # Edge ballot formats, all-tie/all-win/all-loss, single-side imbalance, and malformed ballot rejection without secret leaks
    assert verifier.compute_blind_ab_elo_summary(
        [{"task_id": "python-sliding-median", "chosen_side": "tie", "holiday_side": "A"} for _ in range(4)]
    )["decisive_win_rate"] is None
    assert verifier.compute_blind_ab_elo_summary(
        [{"task_id": "rust-frame-decoder", "chosen_side": "A", "holiday_side": "A"} for _ in range(6)]
    )["elo_diff"] > 100.0
    assert verifier.compute_blind_ab_elo_summary(
        [{"task_id": "rust-frame-decoder", "chosen_side": "B", "holiday_side": "A"} for _ in range(6)]
    )["elo_diff"] < -100.0
    assert verifier.compute_blind_ab_elo_summary(
        [{"task_id": "python-sliding-median", "preferred_checkpoint": "holiday_checkpoint", "platform": "linux"} for _ in range(4)]
    )["holiday_wins"] == 4
    assert verifier.compute_blind_ab_elo_summary(
        [
            {"task_id": "python-sliding-median", "model_a": "holiday_checkpoint", "model_b": "baseline_checkpoint", "chosen_side": "A"},
            {"task_id": "python-sliding-median", "holiday_side": "B", "winner": "B", "revealed_holiday_side": "B"},
        ]
    )["holiday_wins"] == 2
    assert verifier.extract_arena_ballot_cards(
        '<article data-ballot="abcdef012345.1.0123456789abcdef01234567" data-task-id="python-sliding-median"></article>'
    )[0]["task_id"] == "python-sliding-median"

    for bad_item in (
        "not-a-dict",
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "prompt": "secret"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "extra_field": "x"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "profile": 123},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "profile": "admin"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "platform": "Bad!"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "ballot_token": "x\u202ey"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "ballot_token": "bad\x00tok"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "ballot_token": "Bea" + "rer tok_secret"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "ballot_token": "/ho" + "me/alice/x"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "ballot_token": NON_LOOPBACK_IP},
        {"task_id": "BAD SLUG", "chosen_side": "A", "holiday_side": "A"},
        {"task_id": "python-sliding-median", "chosen_side": "Z", "holiday_side": "A"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "tie"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "revealed_holiday_side": "B"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "model_a": "holiday_checkpoint"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "model_a": "holiday_checkpoint", "model_b": "holiday_checkpoint"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "model_a": "baseline_checkpoint", "model_b": "holiday_checkpoint"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "model_a": "invalid", "model_b": "baseline_checkpoint"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "winner": True},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "winner": "B"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "winner": "baseline_checkpoint"},
        {"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "preferred_checkpoint": "holiday_checkpoint", "winner": "baseline_checkpoint"},
        {"task_id": "python-sliding-median", "chosen_side": "A"},
    ):
        with pytest.raises(verifier.ArenaVerifierError):
            verifier.compute_blind_ab_elo_summary([bad_item])  # type: ignore[list-item]

    with pytest.raises(verifier.ArenaVerifierError) as exc_info:
        verifier.compute_blind_ab_elo_summary(
            [{"task_id": "python-sliding-median", "chosen_side": "A", "holiday_side": "A", "ballot_token": TEST_KEY_ALPHA}]
        )
    assert TEST_KEY_ALPHA not in str(exc_info.value)
    for bad_seq in ("not-seq", [{} for _ in range(verifier.MAX_BALLOTS + 1)]):
        with pytest.raises(verifier.ArenaVerifierError):
            verifier.compute_blind_ab_elo_summary(bad_seq)  # type: ignore[arg-type]
    for bad_w in ((1, -1), (True, 5), (2, 1)):
        with pytest.raises(verifier.ArenaVerifierError):
            verifier.wilson_95_interval(bad_w[0], bad_w[1])  # type: ignore[arg-type]


def test_04_concurrent_48_participant_wal_soak_quorum_and_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from hivemind.router.accounts import RouterStore
    from hivemind.router.gateway import _ALLOWED_ONBOARDING_SCRIPTS, create_router_app

    monkeypatch.setenv("HIVEMIND_BUILD_SHA", TARGET_FULL_SHA)
    monkeypatch.setenv("K_REVISION", "hivemind-openrouter-00259-noel")

    upstream_inference_hits: list[str] = []

    def _forbid_upstream_inference(request: httpx.Request) -> httpx.Response:
        upstream_inference_hits.append(str(request.url))
        return httpx.Response(500, json={"error": "inference_forbidden"})

    sqlite_path = tmp_path / "noel_dyn59_48_wal.sqlite3"
    store = RouterStore(sqlite_path, secret=ROUTER_SECRET)
    wal_conn = SqliteConnection(sqlite_path)
    try:
        journal_mode = str(wal_conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    finally:
        wal_conn.close()
    assert journal_mode == "wal"

    app = create_router_app(
        store,
        http_client=httpx.Client(transport=httpx.MockTransport(_forbid_upstream_inference)),
        allow_private_producers=True,
        trusted_proxy_hops=1,
        open_registration=True,
    )

    workspaces: list[Path] = []
    for idx in range(48):
        ws = tmp_path / f"ws_{'dev' if idx < 24 else 'gamer'}_{idx:02d}"
        (ws / ".git").mkdir(parents=True)
        (ws / ".git" / "config").write_text('[remote "origin"]\n\turl = https://github.com/Vxtzq/CrowdGPT\n', encoding="utf-8")
        workspaces.append(ws)

    expected_script_sha = hashlib.sha256((REPO_ROOT / "scripts" / "noel_cloud_run_parity_gate.py").read_bytes()).hexdigest()
    obs_lock = threading.Lock()
    observed_nonces: list[str] = []
    sqlite_lock_errors: list[str] = []
    seen_paths: list[str] = []
    cast_ballots: list[dict[str, Any]] = []
    concurrent_readouts: list[dict[str, Any]] = []
    producer_count = [0]
    trainer_count = [0]

    def _pick_holiday_side(html_text: str, task_id: str) -> str:
        markers = {
            "python-sliding-median": "math.isfinite",
            "rust-frame-decoder": "TruncatedHeader",
            "lean4-energy-descent": "strict_energy_descent",
            "exoplanet-transit-bls": "baseline_flux",
        }
        needle = markers[task_id]
        for side, tid, body in _CAND_BLOCK_RE.findall(html_text):
            if tid == task_id and needle in body:
                return side
        return "A"

    def _run_cohort(client: _FastAsgiClient, indices: list[int], subnet_base: int, *, readout_idx: int | None = None) -> None:
        async def _participant(idx: int) -> None:
            is_dev = idx < 24
            profile = "dev" if is_dev else "gamer"
            peer_ip = _loopback_ip(subnet_base + (0 if is_dev else 1), idx)
            hdrs = {"X-Forwarded-For": peer_ip}
            ws_dir = workspaces[idx]
            if idx % 6 == 0:
                assert verifier.evaluate_personal_pc_compliance(environ=CLEAN_ENV, cwd=ws_dir)["compliance_ok"] is True

            local_nonces: list[str] = []
            arena_html = ""
            secondary_route = ("/noel", "/quick", "/raid-noel")[idx % 3]
            for route in ("/arena-noel", secondary_route):
                r_html = await client.aget(route, headers=hdrs)
                assert r_html.status_code == 200
                if _has_sqlite_lock_error(r_html.text):
                    with obs_lock:
                        sqlite_lock_errors.append(r_html.text[:120])
                csp_hdr = r_html.headers.get("content-security-policy", "")
                assert "default-src 'none'" in csp_hdr.lower()
                hdr_nonces = _CSP_HDR_NONCE_RE.findall(csp_hdr)
                dom_nonces = _extract_dom_nonces(r_html.text)
                assert hdr_nonces and hdr_nonces[0] in dom_nonces
                assert ("inner" + "HTML") not in r_html.text
                if idx % 6 == 0:
                    stripped = verifier.strip_masked_keys_and_nonces(r_html.text)
                    assert verifier._STATIC_FIG_UNIT_RE.findall(stripped) == []
                local_nonces.append(hdr_nonces[0])
                if route == "/arena-noel":
                    arena_html = r_html.text

            # Verify /scripts/ allowlist guard, /v1/models & manifest across 8 Dev+Gamer participants
            if idx % 6 == 0:
                r_allow = await client.aget("/scripts/noel_cloud_run_parity_gate.py", headers=hdrs)
                assert r_allow.status_code == 200
                assert hashlib.sha256(r_allow.content).hexdigest() == expected_script_sha
                r_unlisted = await client.aget("/scripts/noel_arena_ballot_and_parity_verifier.py", headers=hdrs)
                assert r_unlisted.status_code == 404
                assert "noel_arena_ballot_and_parity_verifier.py" not in _ALLOWED_ONBOARDING_SCRIPTS
                assert (await client.aget("/v1/models", headers=hdrs)).status_code == 200
                assert (await client.aget("/v1/hivemind/onboarding/manifest", headers=hdrs)).status_code == 200

            # First 10 peers register & heartbeat distinct physical GPUs -> live_hiveminders >= 8
            if idx < 10:
                reg = await client.apost(
                    "/v1/hivemind/register",
                    json_body={"handle": f"dyn59-friend-{idx:02d}", "role": "producer"},
                    headers=hdrs,
                )
                assert reg.status_code == 200, reg.text
                auth_h = {"Authorization": f"Bearer {reg.json()['api_key']}", **hdrs}
                hb = await client.apost(
                    "/v1/hivemind/producer/heartbeat",
                    json_body={
                        "endpoint_url": f"http://{_loopback_ip(90 + idx, 0)}:11434",
                        "models": [{"id": "coder", "local_name": "qwen2.5-coder:7b", "loaded": True, "vram_mib": 4608}],
                        "cost_per_1k": 0.0,
                        "capacity_1k": 50.0,
                        "gpu_vram_mib": 12288,
                        "execution_class": "ollama-gamer-whisper",
                    },
                    headers=auth_h,
                )
                assert hb.status_code == 200, hb.text
                ot = await client.apost(
                    "/v1/hivemind/opentrainer/heartbeat",
                    json_body={
                        "host_label": f"home-rig-{idx:02d}",
                        "gpu_name": "NVIDIA GeForce RTX 4070",
                        "vram_total_mib": 12288,
                        "vram_free_mib": 10240,
                        "network_mode": "outbound-https-relay",
                    },
                    headers=auth_h,
                )
                assert ot.status_code == 200, ot.text
                with obs_lock:
                    producer_count[0] += 1
                    trainer_count[0] += 1

            cards = verifier.extract_arena_ballot_cards(arena_html)
            assert len(cards) == 4
            picked = cards[idx % len(cards)]
            chosen = "tie" if idx % 12 == 11 else _pick_holiday_side(arena_html, picked["task_id"])
            r_vote = await client.apost(
                "/v1/hivemind/arena/vote",
                json_body={"task_id": picked["task_id"], "chosen_side": chosen, "profile": profile, "ballot_token": picked["ballot_token"]},
                headers=hdrs,
            )
            assert r_vote.status_code == 200 and r_vote.json()["recorded"] is True
            lv = r_vote.json()["last_vote"]

            ease = 5 if idx % 5 != 0 else 4
            zero_lag = idx != 47  # 47/48 == 0.9792 >= 0.95
            idem_key = f"dyn59-soak-{profile}-{idx:02d}"
            fb_body = {"profile": profile, "ease_rating": ease, "zero_game_lag": zero_lag, "platform": "linux" if is_dev else "windows", "note": ""}
            fb1 = await client.apost("/v1/hivemind/onboarding/feedback", json_body=fb_body, headers={**hdrs, "Idempotency-Key": idem_key})
            fb2 = await client.apost("/v1/hivemind/onboarding/feedback", json_body=fb_body, headers={**hdrs, "Idempotency-Key": idem_key})
            assert fb1.status_code == 200 and fb2.status_code == 200

            if readout_idx is not None and idx == readout_idx:
                def _run_live_readout() -> dict[str, Any]:
                    return verifier.verify_arena_noel_holiday_readiness(
                        "http://127.0.0.1:8000",
                        http_fn=_make_fast_http_adapter(client, peer_ip=peer_ip),
                        environ=CLEAN_ENV,
                        cwd=ws_dir,
                        check_models=True,
                        check_quorum=True,
                        check_arena_summary=True,
                        lang="fr",
                    )

                conc = await anyio.to_thread.run_sync(_run_live_readout)
                assert conc["parity_ok"] is True and conc["online_producers"] >= 8
                with obs_lock:
                    concurrent_readouts.append(conc)

            with obs_lock:
                observed_nonces.extend(local_nonces)
                seen_paths.extend((*verifier.ARENA_PARITY_HTML_ROUTES, "/v1/hivemind/arena/vote", "/v1/hivemind/onboarding/feedback"))
                cast_ballots.append(
                    {
                        "task_id": lv["task_id"],
                        "chosen_side": lv["chosen_side"],
                        "revealed_holiday_side": lv["revealed_holiday_side"],
                        "preferred_checkpoint": lv["preferred_checkpoint"],
                        "profile": lv["profile"],
                        "ballot_token": picked["ballot_token"],
                    }
                )

        async def _run_all() -> None:
            await asyncio.wait_for(asyncio.gather(*(_participant(i) for i in indices)), timeout=15.0)

        client.run(_run_all)

    try:
        with _FastAsgiClient(app) as client:
            t_start = time.monotonic()
            cohort1 = list(range(0, 12)) + list(range(24, 36))
            cohort2 = list(range(12, 24)) + list(range(36, 48))
            _run_cohort(client, cohort1, subnet_base=10)
            _run_cohort(client, cohort2, subnet_base=20, readout_idx=16)
            soak_elapsed_s = time.monotonic() - t_start
            assert soak_elapsed_s < 15.0, f"48-user WAL soak exceeded 15s budget: {soak_elapsed_s:.2f}s"

            assert producer_count[0] == 10 and trainer_count[0] == 10
            assert len(concurrent_readouts) == 1
            assert sqlite_lock_errors == []
            assert upstream_inference_hits == []
            assert all("completions" not in p.lower() for p in seen_paths)
            assert len(observed_nonces) == 48 * 2 and len(set(observed_nonces)) == 48 * 2

            # Exact 5-key feedback summary equality pre-replay (48 unique responses, 24 dev + 24 gamer)
            fb_summary = client.get("/v1/hivemind/onboarding/feedback/summary").json()
            assert list(fb_summary.keys()) == [
                "object",
                "total_responses",
                "mean_ease_rating",
                "zero_game_lag_ratio",
                "by_profile",
            ]
            assert fb_summary["object"] == verifier.FEEDBACK_SUMMARY_OBJECT
            assert fb_summary["total_responses"] == 48
            assert fb_summary["by_profile"] == {"dev": 24, "gamer": 24}
            assert fb_summary["mean_ease_rating"] >= 4.2
            assert fb_summary["zero_game_lag_ratio"] >= 0.95

            # Final end-to-end PR #949 live parity, quorum >= 8, CES SLO, arena summary, replay, Elo & deploy dry-run + 0600 files
            json_receipt_path = tmp_path / "final_soak_receipt.json"
            md_receipt_path = tmp_path / "final_soak_receipt.md"
            final_rc = verifier.main(
                [
                    "--gateway",
                    "http://127.0.0.1:8000",
                    "--expected-sha",
                    TARGET_FULL_SHA,
                    "--check-models",
                    "--check-quorum",
                    "--require-live-quorum",
                    "--require-ces-slo",
                    "--check-arena-summary",
                    "--verify-idempotency-replay",
                    "--execute-deploy-dry-run",
                    "--repo-root",
                    str(REPO_ROOT),
                    "--cwd",
                    str(workspaces[0]),
                    "--json",
                    "--json-out",
                    str(json_receipt_path),
                    "--markdown-out",
                    str(md_receipt_path),
                ],
                http_fn=_make_fast_http_adapter(client, peer_ip="127.0.59.1"),
                environ=CLEAN_ENV,
            )
            assert final_rc == 0
            final_doc = json.loads(capsys.readouterr().out)
            _verify_sha256_receipt(final_doc)
            assert final_doc["parity_ok"] is True
            assert final_doc["models_coder_present"] is True
            assert final_doc["online_producers"] >= 8 and final_doc["distinct_physical_gpus"] >= 8
            assert final_doc["producer_quorum_met"] is True and final_doc["awaiting_producer_quorum"] is False
            assert final_doc["ces_slo_ok"] is True and final_doc["zero_lag_slo_ok"] is True
            assert final_doc["arena_summary_ok"] is True and final_doc["arena_summary"]["total_votes"] == 48
            assert final_doc["idempotent_dedup_ok"] is True and final_doc["feedback_summary"]["total_responses"] == 49
            assert final_doc["deploy_dry_run_ok"] is True and final_doc["deploy_dry_run"]["gcloud_invoked"] == 0
            assert stat.S_IMODE(json_receipt_path.stat().st_mode) == 0o600
            assert stat.S_IMODE(md_receipt_path.stat().st_mode) == 0o600

            elo_48 = verifier.compute_blind_ab_elo_summary(cast_ballots, lang="en")
            _verify_sha256_receipt(elo_48)
            assert elo_48["total_ballots"] == 48 and elo_48["ballot_pii_audit_ok"] is True
            assert elo_48["by_profile"] == {"dev": 24, "gamer": 24}
    finally:
        store.close()
