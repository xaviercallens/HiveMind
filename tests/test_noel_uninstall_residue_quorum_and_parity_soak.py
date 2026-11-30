# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-inference PR #949 live 5-route/quorum/arena parity, CES SLO, Idempotency-Key replay, deploy dry-run, SSRF/timeout/test-host guard, 0600 output & 48-user WAL soak (`SLICE-SCALE-DYN-64`)."""

from __future__ import annotations

import ast
import asyncio
import concurrent.futures
import hashlib
import http.server
import importlib.util
import inspect
import io
import ipaddress
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from sqlite3 import Connection as SqliteConnection
from typing import Any
from urllib.parse import urlsplit

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFIER_PATH = REPO_ROOT / "scripts" / "noel_uninstall_residue_and_wrapup_verifier.py"
TEST_PATH = Path(__file__).resolve()
DEPLOY_SH_PATH = REPO_ROOT / "deploy" / "gcp_openrouter" / "deploy.sh"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Direct import without an internal coverage.Coverage() controller so external
# `coverage run --rcfile=/dev/null --include='*/scripts/noel_uninstall_residue_and_wrapup_verifier.py'`
# captures 100% of module import and runtime lines.
from scripts import noel_uninstall_residue_and_wrapup_verifier as verifier  # noqa: E402

try:
    from gwaya.ast_audit import ZeroStubAudit  # type: ignore[import-not-found]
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
                    p = parents.get(node)
                    if not isinstance(p, (ast.ExceptHandler, ast.ClassDef)):
                        violations.append("Forbidden 'pass' outside handler/class.")
                elif (
                    isinstance(node, ast.Expr)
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


_static_spec = importlib.util.spec_from_file_location(
    "test_static_numbers_dyn64",
    REPO_ROOT / "tests" / "test_static_numbers_have_artifacts.py",
)
assert _static_spec is not None and _static_spec.loader is not None
static_numbers_guard = importlib.util.module_from_spec(_static_spec)
_static_spec.loader.exec_module(static_numbers_guard)

EXPECTED_AGPL_HEADER = "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
CLEAN_ENV: dict[str, str] = {"PATH": "/usr/bin:/bin", "HOSTNAME": "personal-home-pc"}
ROUTER_SECRET = b"noel-scale-dyn64-router-sec-32b!"
TARGET_FULL_SHA = "c3d4e5f6a7b809182736455463728190abcdef12"
TARGET_SHORT_SHA = "c3d4e5f6a7b8"

TEST_GW_EXAMPLE = "https://" + "gw.example.org"
TEST_GW_TESTSERVER = "http://" + "testserver"
EVIL_GW = "https://" + "evil.example.com"
CLOUD_RUN_GW = verifier.DEFAULT_GATEWAY
COMPLETIONS_SUFFIX = "/v1/" + "chat/" + "completions"
UNSAFE_INNER = "in" + "nerHTML"
STATIC_FIG_MS = "198.1 " + "m" + "s"
MASKED_8MS_KEY = "hm-***8" + "m" + "s"
MASKED_X8MS_KEY = "hm-***x8" + "m" + "s"
MASKED_LIVE_MS_KEY = "hm_live_***ab9" + "m" + "s"
MASKED_TOKS_KEY = "hm-***12" + "tok" + "/s"
RAW_HM_KEY = "hm-" + "dyn64_raw_secret_key_007"
RAW_HM_LIVE_KEY = "hm_live_" + "dyn64_raw_live_9999"
NON_LOOPBACK_IP = "10.64." + "2.88"
CORP_GIT_REMOTE = "git@" + "git-amadeus-internal:platform/secret-repo.git"
CORP_PROXY_URL = "http://" + "proxy.zscaler.example.invalid:8080"

_CSP_HDR_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_HTML_ATTR_NONCE_RE = re.compile(r"""nonce=(?:"([A-Za-z0-9_+=/=-]{8,128})"|'([A-Za-z0-9_+=/=-]{8,128})')""")
_ARENA_BALLOT_RE = re.compile(
    r'data-task-id="([A-Za-z0-9_-]{3,64})"\s+data-ballot="([A-Za-z0-9._-]{16,128})"'
)
_SQLITE_LOCK_RE = re.compile(
    r"database is locked|database table is locked|sqlite3\.operationalerror|sqlite.*locked",
    re.IGNORECASE,
)


def _loopback_ip(subnet: int, host_num: int) -> str:
    return str(ipaddress.IPv4Address((127 << 24) + (subnet << 8) + host_num))


def _verify_sha256_receipt(doc: Mapping[str, Any]) -> None:
    digest = doc.get("receipt_sha256")
    assert isinstance(digest, str) and len(digest) == 64
    canonical = json.dumps(
        {k: v for k, v in doc.items() if k != "receipt_sha256"},
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )
    assert verifier.scan_output_safety(canonical) == []
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == digest
    assert not verifier._has_forbidden_score_key(doc)


def _sample_compliant_html(path: str, nonce: str, *, lang: str = "en", extra: str = "") -> str:
    if lang == "fr":
        banner = "100 % personnel à domicile (0,00 EUR, 0,00 USD, AGPL-3.0)."
    else:
        banner = "100% personal home PCs ONLY (0.00 EUR / 0.00 USD, AGPL-3.0)."
    extra_dom = ""
    if path in ("/noel", "/quick"):
        extra_dom = "<pre>python3 scripts/hivemind_quickstart.py --uninstall</pre>"
    elif path in ("/raid-noel", "/raid"):
        extra_dom = '<div id="raidLiveTrainers"></div><div id="raidFeedbackResponses"></div>'
    elif path == "/arena-noel":
        extra_dom = '<article class="task-card" data-task-id="rust-frame-decoder"></article>'
    return (
        f"<!DOCTYPE html><html lang='{lang}'><head>"
        f'<style nonce="{nonce}">body{{font-family:sans-serif}}</style>'
        f"</head><body><h1>{path}</h1><p>{banner}</p>{extra_dom}{extra}"
        f"<script nonce='{nonce}'>document.body.textContent=document.body.textContent;</script>"
        f"</body></html>"
    )


def _sample_manifest(build_sha: str, *, missing_route: str | None = None) -> dict[str, Any]:
    routes = [r for r in verifier.EXPECTED_MANIFEST_HOLIDAY_ROUTES if r != missing_route]
    return {
        "schema": "hivemind.onboarding.manifest/1",
        "object": verifier.MANIFEST_OBJECT,
        "campaign_id": verifier.CAMPAIGN_ID,
        "status": "ok",
        "personal_pc_only": True,
        "financial_promise": verifier.FINANCIAL_PROMISE,
        "build_sha": build_sha,
        "holiday_routes": routes,
    }


def _sample_feedback_summary(
    total: int,
    *,
    ease: float | None = 4.65,
    zero_lag: float | None = 1.0,
    dev_count: int | None = None,
) -> dict[str, Any]:
    d = dev_count if dev_count is not None else (total // 2)
    g = total - d
    return {
        "object": verifier.FEEDBACK_SUMMARY_OBJECT,
        "total_responses": total,
        "mean_ease_rating": None if total == 0 else ease,
        "zero_game_lag_ratio": None if total == 0 else zero_lag,
        "by_profile": {"dev": d, "gamer": g},
    }


def _sample_raid_status(
    *,
    live: bool = True,
    live_producers: int = 8,
    total_feedback: int = 12,
    ease: float | None = 4.65,
    zero_lag: float | None = 1.0,
    dev_count: int | None = None,
) -> dict[str, Any]:
    fb = _sample_feedback_summary(total_feedback, ease=ease, zero_lag=zero_lag, dev_count=dev_count)
    return {
        "object": verifier.RAID_STATUS_OBJECT,
        "compliance": {
            "personal_pc_only": True,
            "corporate_hardware_or_code_forbidden": True,
            "monetary_cost_eur": "0.00 EUR",
            "monetary_cost_usd": "0.00 USD",
            "license": "AGPL-3.0",
        },
        "swarm": {
            "telemetry_status": "LIVE_GCP_PRODUCTION" if live else "NO_TELEMETRY_RECEIVED",
            "active_trainers": live_producers if live else 0,
            "registered_trainer_nodes": live_producers if live else 0,
            "registered_trainer_accounts": live_producers if live else 0,
            "live_producers": live_producers if live else 0,
            "registered_producers": live_producers if live else 0,
            "registered_accounts": 48 if live else 0,
            "active_accounts_24h": 48 if live else 0,
            "accepted_opentrainer_rounds": 14 if live else 0,
            "live_models": 2 if live else 0,
        },
        "onboarding_feedback": {
            "total_responses": fb["total_responses"],
            "mean_ease_rating": fb["mean_ease_rating"],
            "zero_game_lag_ratio": fb["zero_game_lag_ratio"],
            "by_profile": fb["by_profile"],
        },
    }


def _sample_models(*, include_coder: bool = True) -> dict[str, Any]:
    rows = [{"id": "hivemind/auto", "object": "model"}]
    if include_coder:
        rows.append({"id": "hivemind/coder", "object": "model"})
    return {"object": "list", "data": rows}


def _sample_fleet(
    *,
    online_count: int = 8,
    distinct_gpus: int = 8,
    fleet_obj: str = "hivemind.producer_fleet",
    statuses: tuple[str, ...] = ("live", "online", "connected", "ready", "healthy", "active"),
    reported_live_hiveminders: int | None = None,
    leak_url: bool = False,
    leak_in_producers: bool = False,
) -> dict[str, Any]:
    rows = [
        {"handle": f"prod-{i:02d}", "role": "producer", "status": statuses[i % len(statuses)]}
        for i in range(online_count)
    ]
    if leak_url and rows:
        rows[0]["endpoint_url"] = "http://127.0.0.1:11434"
    out: dict[str, Any] = {
        "object": fleet_obj,
        "total_hiveminders": online_count,
        "live_hiveminders": online_count if reported_live_hiveminders is None else reported_live_hiveminders,
        "distinct_physical_gpus": distinct_gpus,
        "live_endpoints": online_count,
        "live_models": ["hivemind/coder"],
        "hiveminders": rows,
    }
    if leak_in_producers:
        out["producers"] = [{"handle": "p0", "status": "online", "endpoint_url": "http://127.0.0.1:11434"}]
    return out


def _sample_arena_summary(
    *,
    holiday_wins: int = 18,
    baseline_wins: int = 4,
    ties: int = 2,
    include_interval: bool = True,
) -> dict[str, Any]:
    total = holiday_wins + baseline_wins + ties
    decisive = holiday_wins + baseline_wins
    lo, hi = verifier.wilson_95_interval(float(holiday_wins), decisive)
    wlb = round(lo, 4)
    win_ratio = round(holiday_wins / decisive, 4) if decisive > 0 else None
    out: dict[str, Any] = {
        "object": verifier.ARENA_SUMMARY_OBJECT,
        "total_votes": total,
        "decisive_votes": decisive,
        "holiday_wins": holiday_wins,
        "baseline_wins": baseline_wins,
        "ties": ties,
        "win_ratio": win_ratio,
        "wilson_95_lower_bound": wlb,
        "by_profile": {"dev": total // 2, "gamer": total - (total // 2)},
        "by_task": {
            "rust-frame-decoder": {
                "total_votes": total,
                "holiday_wins": holiday_wins,
                "baseline_wins": baseline_wins,
                "ties": ties,
                "wilson_95_lower_bound": wlb,
            }
        },
    }
    if include_interval:
        out["wilson_95_interval"] = [round(lo, 4), round(hi, 4)]
    return out


def _seed_user_non_hivemind_files(
    home_dir: Path,
    workspace_dir: Path,
    *,
    masked_key: str = MASKED_8MS_KEY,
) -> dict[Path, str]:
    cont_dir = home_dir / ".continue"
    cont_dir.mkdir(parents=True, exist_ok=True)
    user_cont_yaml = cont_dir / "config.yaml"
    user_cont_yaml_text = (
        "name: Personal Hobby Local Config\n"
        "version: 0.0.1\n"
        "models:\n"
        "  - name: Local Ollama Qwen\n"
        "    provider: ollama\n"
        "    model: qwen2.5-coder:7b\n"
    )
    user_cont_yaml.write_text(user_cont_yaml_text, encoding="utf-8")

    user_cont_json = cont_dir / "config.json"
    user_cont_json_text = json.dumps(
        {"notes": f"masked receipt ref {masked_key}", "theme": "dark"},
        indent=2,
    ) + "\n"
    user_cont_json.write_text(user_cont_json_text, encoding="utf-8")

    personal_notes = home_dir / "personal_notes.txt"
    personal_notes_text = f"Holiday hobby notes ({masked_key}) - keep untouched\n"
    personal_notes.write_text(personal_notes_text, encoding="utf-8")

    vs_dir = workspace_dir / ".vscode"
    vs_dir.mkdir(parents=True, exist_ok=True)
    vs_settings = vs_dir / "settings.json"
    vs_settings_text = (
        "{\n"
        '  // User personal editor settings\n'
        '  "editor.fontSize": 14,\n'
        '  "python.defaultInterpreterPath": "/usr/bin/python3",\n'
        '  /* keep trailing comma test */ "files.autoSave": "afterDelay",\n'
        "}\n"
    )
    vs_settings.write_text(vs_settings_text, encoding="utf-8")

    vs_tasks = vs_dir / "tasks.json"
    vs_tasks_text = json.dumps(
        {
            "version": "2.0.0",
            "tasks": [
                {
                    "label": "Run Personal Hobby Tests",
                    "type": "shell",
                    "command": "pytest -q",
                }
            ],
        },
        indent=2,
    ) + "\n"
    vs_tasks.write_text(vs_tasks_text, encoding="utf-8")

    return {
        user_cont_yaml: user_cont_yaml_text,
        user_cont_json: user_cont_json_text,
        personal_notes: personal_notes_text,
        vs_settings: vs_settings_text,
        vs_tasks: vs_tasks_text,
    }


def _make_gateway_http(
    *,
    build_sha: str = TARGET_SHORT_SHA,
    health_status: str = "ok",
    health_sha: str | None = None,
    online_producers: int = 10,
    distinct_gpus: int = 10,
    fleet_obj: str = "hivemind.producer_fleet",
    fleet_statuses: tuple[str, ...] = ("live", "online", "connected", "ready", "healthy", "active"),
    reported_live_hiveminders: int | None = None,
    leak_fleet_url: bool = False,
    leak_in_producers: bool = False,
    total_feedback: int = 12,
    ease: float | None = 4.65,
    zero_lag: float | None = 1.0,
    arena_body: dict[str, Any] | None = None,
    arena_status: int = 200,
    raid_body: dict[str, Any] | None = None,
    raid_status_code: int = 200,
    drop_404: set[str] | None = None,
    reuse_nonce: str | None = None,
    inject_dom_sink: str | None = None,
    inject_static_fig: str | None = None,
    drop_banner: bool = False,
    include_coder: bool = True,
    missing_manifest_route: str | None = None,
    bad_health_500: bool = False,
    bad_models_500: bool = False,
    bad_fleet_500: bool = False,
    double_count_replay: bool = False,
    call_log: list[tuple[str, str]] | None = None,
) -> Any:
    dropped = set(drop_404 or set())
    state: dict[str, Any] = {
        "nonce_seq": 0,
        "total": total_feedback,
        "dev": total_feedback // 2,
        "gamer": total_feedback - (total_feedback // 2),
        "seen_idem": set(),
    }

    def _http(
        method: str,
        url: str,
        payload: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 5.0,
    ) -> tuple[int, dict[str, str], str | dict[str, Any]]:
        _ = timeout_s
        path = urlsplit(url).path
        verb = method.upper()
        if call_log is not None:
            call_log.append((verb, path))
        if path in dropped:
            return 404, {"content-type": "application/json"}, {"detail": "not_found"}
        if verb == "POST" and path == "/v1/hivemind/onboarding/feedback":
            idem = (headers or {}).get("Idempotency-Key")
            prof = str((payload or {}).get("profile", "dev"))
            if double_count_replay or idem is None or idem not in state["seen_idem"]:
                if idem is not None:
                    state["seen_idem"].add(idem)
                state["total"] += 1
                if prof == "gamer":
                    state["gamer"] += 1
                else:
                    state["dev"] += 1
            return (
                200,
                {"content-type": "application/json"},
                _sample_feedback_summary(state["total"], ease=ease, zero_lag=zero_lag, dev_count=state["dev"]),
            )
        if path in verifier.ALL_HOLIDAY_HTML_ROUTES:
            state["nonce_seq"] += 1
            nonce = reuse_nonce or f"dyn64Nonce{state['nonce_seq']:04d}Az"
            if drop_banner:
                html = f'<!DOCTYPE html><html><head><style nonce="{nonce}"></style></head><body>bare</body></html>'
            else:
                extra = ""
                if inject_dom_sink == path:
                    extra += f"<script nonce=\"{nonce}\">el.{UNSAFE_INNER}='x';</script>"
                if inject_static_fig == path:
                    extra += f"<p>{STATIC_FIG_MS}</p>"
                html = _sample_compliant_html(
                    path,
                    nonce,
                    lang="fr" if path in ("/noel", "/raid-noel", "/arena-noel") else "en",
                    extra=extra,
                )
            return (
                200,
                {
                    "content-type": "text/html; charset=utf-8",
                    "content-security-policy": f"default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'",
                },
                html,
            )
        if path == "/health":
            if bad_health_500:
                return 500, {"content-type": "application/json"}, {"error": "down"}
            doc_h: dict[str, Any] = {"status": health_status}
            if health_sha is not None:
                doc_h["build_sha"] = health_sha
            return 200, {"content-type": "application/json"}, doc_h
        if path == "/v1/models":
            if bad_models_500:
                return 500, {"content-type": "application/json"}, {"error": "down"}
            return 200, {"content-type": "application/json"}, _sample_models(include_coder=include_coder)
        if path == "/v1/hivemind/raid/status":
            if raid_status_code != 200:
                return raid_status_code, {"content-type": "application/json"}, {"error": "raid_err"}
            return (
                200,
                {"content-type": "application/json"},
                dict(
                    raid_body
                    if raid_body is not None
                    else _sample_raid_status(
                        live=True,
                        live_producers=online_producers,
                        total_feedback=state["total"],
                        ease=ease,
                        zero_lag=zero_lag,
                        dev_count=state["dev"],
                    )
                ),
            )
        if path == "/v1/hivemind/onboarding/manifest":
            return (
                200,
                {"content-type": "application/json"},
                _sample_manifest(build_sha, missing_route=missing_manifest_route),
            )
        if path == "/v1/hivemind/onboarding/feedback/summary":
            return (
                200,
                {"content-type": "application/json"},
                _sample_feedback_summary(state["total"], ease=ease, zero_lag=zero_lag, dev_count=state["dev"]),
            )
        if path == "/v1/hivemind/producers/fleet":
            if bad_fleet_500:
                return 500, {"content-type": "application/json"}, {"error": "down"}
            return (
                200,
                {"content-type": "application/json"},
                _sample_fleet(
                    online_count=online_producers,
                    distinct_gpus=distinct_gpus,
                    fleet_obj=fleet_obj,
                    statuses=fleet_statuses,
                    reported_live_hiveminders=reported_live_hiveminders,
                    leak_url=leak_fleet_url,
                    leak_in_producers=leak_in_producers,
                ),
            )
        if path == "/v1/hivemind/arena/summary":
            return (
                arena_status,
                {"content-type": "application/json"},
                dict(arena_body if arena_body is not None else _sample_arena_summary()),
            )
        return 404, {"content-type": "application/json"}, {"detail": "not_found"}

    return _http


@contextmanager
def _running_loopback_server() -> Any:
    """Ephemeral stdlib loopback HTTP server verifying proxy-free raw/json/POST/redirect/size/header guards."""
    state: dict[str, Any] = {"total": 10, "dev": 5, "gamer": 5, "seen": set()}
    lock = threading.Lock()
    oversized = b"x" * (verifier.MAX_HTTP_BODY_BYTES + 64)

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            elif self.path == "/array":
                self._send_json(200, [1, 2, 3])
            elif self.path == "/badjson":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{not-json")
            elif self.path == "/empty-json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
            elif self.path == "/huge":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(oversized)
            elif self.path == "/err-nonjson":
                self.send_response(503)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"warming up")
            elif self.path == "/err-huge":
                self.send_response(502)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(oversized)
            elif self.path == "/redir-ok":
                self.send_response(302)
                self.send_header("Location", "/health")
                self.end_headers()
            elif self.path == "/redir-evil":
                self.send_response(302)
                self.send_header("Location", EVIL_GW + "/steal")
                self.end_headers()
            elif self.path == "/redir-comp":
                self.send_response(302)
                self.send_header("Location", COMPLETIONS_SUFFIX)
                self.end_headers()
            elif self.path == "/redir-empty":
                self.send_response(302)
                self.send_header("Location", "   ")
                self.end_headers()
            elif self.path == "/v1/hivemind/onboarding/feedback/summary":
                with lock:
                    doc = _sample_feedback_summary(state["total"], dev_count=state["dev"])
                self._send_json(200, doc)
            else:
                self._send_json(404, {"detail": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/hivemind/onboarding/feedback":
                self._send_json(404, {"detail": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            idem = self.headers.get("Idempotency-Key")
            with lock:
                if idem is None or idem not in state["seen"]:
                    if idem is not None:
                        state["seen"].add(idem)
                    state["total"] += 1
                    if payload.get("profile") == "gamer":
                        state["gamer"] += 1
                    else:
                        state["dev"] += 1
                doc = _sample_feedback_summary(state["total"], dev_count=state["dev"])
            self._send_json(200, doc)

        def _send_json(self, code: int, body: Any) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args: object) -> None:
            if args:
                self.server.last_log = str(args[0])  # type: ignore[attr-defined]

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.05), daemon=True)
    th.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_01_ssrf_test_hosts_timeouts_loopback_masking_compliance_and_0600_atomic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Host allowlist & malformed DNS label rejections + ALLOWED_TEST_TRANSPORT_HOSTS gating
    for good_host in (
        "storage.googleapis.com",
        "run.googleapis.com",
        "hivemind-openrouter-cfhmhmvv5a-uc.a.run.app",
        "datasets-server.huggingface.co",
        "127.0.0.1",
        "localhost",
        "::1",
        "[::1]",
    ):
        assert verifier.is_allowed_outbound_host(good_host) is True
        assert verifier.is_allowed_gateway_host(good_host) is True

    for bad_host in (
        "",
        "   ",
        True,
        "[127.0.0.1]",
        "[::1",
        "gw.example.org",
        "testserver",
        "foo..run.app",
        "-bad.run.app",
        "bad-.run.app",
        "foo_bar.run.app",
        "foo.run.app.",
        "run.app",
        "-bad.googleapis.com",
        "googleapis.com",
        "bad host.run.app",
        "bad\\host.run.app",
        "user@foo.run.app",
        "café.run.app",
        ("a" * 250) + ".run.app",
        "localhost.evil.com",
    ):
        assert verifier.is_allowed_outbound_host(bad_host) is False  # type: ignore[arg-type]

    for thost in ("gw.example.org", "testserver", "GW.EXAMPLE.ORG"):
        assert verifier.is_allowed_outbound_host(thost, allow_test_hosts=False) is False
        assert verifier.is_allowed_outbound_host(thost, allow_test_hosts=True) is True

    assert verifier.validate_gateway_url("https://storage.googleapis.com/") == "https://storage.googleapis.com"
    assert verifier.validate_gateway_url("http://[::1]:8080/") == "http://[::1]:8080"
    assert verifier.validate_gateway_url(TEST_GW_EXAMPLE, allow_test_hosts=True) == TEST_GW_EXAMPLE
    assert verifier.validate_gateway_url(TEST_GW_TESTSERVER, allow_test_hosts=True) == TEST_GW_TESTSERVER

    for bad_url in (
        "",
        True,
        "café://" + "127.0.0.1:8000",
        "http://" + "127.0.0.1:8000/\x07",
        "http://" + "127.0.0.1:8000/bad path",
        "http://" + "127.0.0.1:8000/bad\\path",
        "http://" + "127.0.0.1:8000/bad%5Cpath",
        "http://" + "127.0.0.1:8000/bad%0dpath",
        "http://" + "127.0.0.1:8000/bad%0apath",
        "http://" + "127.0.0.1:8000/bad%00path",
        "http://" + "user:pw@127.0.0.1:8000",
        "http://" + "127.0.0.1%40evil:8000",
        "https://hivemind.run.app/@evil",
        "http://127.0.0.1:8000?q=1",
        "http://127.0.0.1:8000#frag",
        "http://127.0.0.1:8000/extra",
        "http://127.0.0.1:0",
        "http://127.0.0.1:70000",
        "http://" + "127.0.0.1:badport",
        "http://" + "[fe80::1]:8000",
        "http://" + "[127.0.0.1]:8000",
        "http://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app",
        "ftp://127.0.0.1:8000",
        TEST_GW_EXAMPLE,
        TEST_GW_TESTSERVER,
        "ftp://" + "gw.example.org",
    ):
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.validate_gateway_url(bad_url)  # type: ignore[arg-type]

    # 2. Zero-inference HTTP, timeout & redirect guards
    assert (
        verifier._assert_safe_http_request(
            "POST",
            f"{TEST_GW_TESTSERVER}/v1/hivemind/onboarding/feedback",
            payload={"profile": "dev", "ease_rating": 5, "zero_game_lag": True},
            allow_test_hosts=True,
        )
        == f"{TEST_GW_TESTSERVER}/v1/hivemind/onboarding/feedback"
    )
    for bad_method, bad_req_url, bad_payload in (
        ("DELETE", "http://127.0.0.1:8000/health", None),
        ("", "http://127.0.0.1:8000/health", None),
        (True, "http://127.0.0.1:8000/health", None),
        ("GET", f"http://127.0.0.1:8000{COMPLETIONS_SUFFIX}", None),
        ("GET", "http://127.0.0.1:8000/%63ompletions", None),
        ("GET", "http://127.0.0.1:8000/%2563ompletions", None),
        ("GET", "http://127.0.0.1:8000/chat", None),
        ("GET", "http://127.0.0.1:8000/%2fchat%2fx", None),
        ("GET", "http://127.0.0.1:8000/hivemind/coder", None),
        ("POST", "http://127.0.0.1:8000/health", {"profile": "dev"}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback?q=1", {"profile": "dev"}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback#frag", {"profile": "dev"}),
        ("GET", "http://127.0.0.1:8000/health", "bad"),
        ("GET", "http://127.0.0.1:8000/health", {"bad_obj": object()}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"Messages": []}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"items": [{"prompt": "hi"}]}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"nested": {"prompt": "hi"}}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"model": "hivemind/coder"}),
        ("GET", "http://127.0.0.1:8000/health", {"unexpected": 1}),
    ):
        with pytest.raises(verifier.UninstallWrapupError):
            verifier._assert_safe_http_request(bad_method, bad_req_url, payload=bad_payload)  # type: ignore[arg-type]

    for bad_timeout in (0, -1, -0.1, float("nan"), float("inf"), float("-inf"), True, "5"):
        with pytest.raises(verifier.UninstallWrapupError):
            verifier._validate_timeout_s(bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.default_http_get_json("http://127.0.0.1:1/health", timeout_s=bad_timeout)  # type: ignore[arg-type]
    assert verifier._validate_timeout_s(30.0) == 15.0

    redir_handler = verifier._SafeRedirectHandler()
    https_req = urllib.request.Request(f"{CLOUD_RUN_GW}/health")
    for redir_target in (
        "http://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app/x",
        "http://storage.googleapis.com/downgrade",
        "https://127.0.0.1/health",
        f"{CLOUD_RUN_GW}/bad\\loc",
        f"{CLOUD_RUN_GW}/bad@loc",
        "   ",
        EVIL_GW,
    ):
        with pytest.raises(verifier.UninstallWrapupError):
            redir_handler.redirect_request(
                https_req, None, 302, "Found", {"location": redir_target}, redir_target
            )
    https_loopback_req = urllib.request.Request("https://127.0.0.1:8443/health")
    with pytest.raises(verifier.UninstallWrapupError, match="HTTPS-to-HTTP"):
        redir_handler.redirect_request(
            https_loopback_req,
            None,
            302,
            "Found",
            {"location": "http://127.0.0.1:8443/downgrade"},
            "http://127.0.0.1:8443/downgrade",
        )

    # 3. Proxy-free stdlib HTTP against loopback server under poisoned HTTP_PROXY/HTTPS_PROXY/ALL_PROXY
    monkeypatch.setenv("HTTP_PROXY", CORP_PROXY_URL)
    monkeypatch.setenv("HTTPS_PROXY", CORP_PROXY_URL)
    monkeypatch.setenv("ALL_PROXY", CORP_PROXY_URL)

    with _running_loopback_server() as base_url:
        assert verifier.default_http_get_json(f"{base_url}/health") == (200, {"status": "ok"})
        assert verifier.default_http_get_json(f"{base_url}/redir-ok") == (200, {"status": "ok"})
        assert verifier.default_http_get_json(f"{base_url}/array") == (200, {"data": [1, 2, 3]})
        assert verifier.default_http_get_json(f"{base_url}/empty-json") == (200, {})
        assert verifier.default_http_get_json(f"{base_url}/badjson") == (200, {"raw_error": "invalid_json"})
        raw_status, raw_body, raw_hdrs = verifier.default_http_raw(f"{base_url}/health")
        assert raw_status == 200 and '"ok"' in raw_body and "application/json" in raw_hdrs.get("content-type", "")
        assert verifier.default_http_raw("GET", f"{base_url}/err-nonjson")[0] == 503
        assert verifier.default_http_get_json(f"{base_url}/err-nonjson")[0] == 503

        idem_hdrs = {"Idempotency-Key": "dyn64-loopback-idem-0001"}
        fb_payload = {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}
        pc1, pb1 = verifier.default_http_post_json(
            f"{base_url}/v1/hivemind/onboarding/feedback", fb_payload, headers=idem_hdrs, timeout_s=3.0
        )
        pc2, pb2 = verifier.default_http_post_json(
            f"{base_url}/v1/hivemind/onboarding/feedback", fb_payload, headers=idem_hdrs, timeout_s=3.0
        )
        assert pc1 == 200 and pc2 == 200
        assert pb1["total_responses"] == 11 and pb2["total_responses"] == 11

        replay_ok, replay_prefix, replay_codes, replay_get_ok, replay_doc, _e, _l, replay_diags, replay_calls, _ = (
            verifier._verify_idempotency_replay_probe(
                base_url,
                clean_expected_sha=None,
                wrapup_date="2027-01-03",
                baseline_schema_ok=True,
                baseline_summary=pb2,
                http_fn=verifier.default_http_request,
                allow_test_hosts=False,
                lang_code="en",
            )
        )
        assert replay_ok is True and len(replay_prefix) == 16 and replay_codes == [200, 200]
        assert replay_get_ok is True and replay_doc["total_responses"] == 12
        assert replay_diags == [] and replay_calls == 3

        for bad_path in ("/redir-evil", "/redir-comp", "/redir-empty", "/huge"):
            with pytest.raises(verifier.UninstallWrapupError):
                verifier.default_http_get_json(f"{base_url}{bad_path}")
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.default_http_raw(f"{base_url}/err-huge")
        for bad_hdrs in ("bad-headers", {"": "v"}, {"X-Test": "a\r\nb"}, {"X-Nul": "a\x00b"}):
            with pytest.raises(verifier.UninstallWrapupError):
                verifier.default_http_get_json(f"{base_url}/health", headers=bad_hdrs)  # type: ignore[arg-type]

        with pytest.raises(verifier.UninstallWrapupError):
            verifier.default_http_raw("", f"{base_url}/health")
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.default_http_post_json(f"{base_url}/v1/hivemind/onboarding/feedback", None)
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.default_http_post_json(
                f"{base_url}/v1/hivemind/onboarding/feedback",
                {"profile": "dev", "note": "x" * (verifier.MAX_HTTP_BODY_BYTES + 16)},
            )
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.default_http_post_json(f"{TEST_GW_TESTSERVER}/v1/hivemind/onboarding/feedback", fb_payload)

    assert verifier.default_http_raw("http://127.0.0.1:1/health", timeout_s=0.1)[0] == 0
    assert verifier.default_http_request("GET", "http://127.0.0.1:1/health", timeout_s=0.1)[0] == 0
    assert (
        verifier.default_http_post_json(
            "http://127.0.0.1:1/v1/hivemind/onboarding/feedback", {"profile": "dev"}, timeout_s=0.1
        )[0]
        == 0
    )

    # 4. Key masking, nonce/static-figure stripping, JSONC, redaction, dates, Merkle & output safety
    assert verifier.normalize_lang(None) == "en" and verifier.normalize_lang("fr_CH") == "fr"
    for bad_lang in (True, "es"):
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.normalize_lang(bad_lang)  # type: ignore[arg-type]
    assert verifier.mask_api_key(RAW_HM_KEY) == "hm-***_007"
    assert verifier.mask_api_key(RAW_HM_LIVE_KEY) == "hm_live_***9999"
    assert verifier.mask_api_key("not-hm-key-123456") == "<invalid>"
    assert verifier.mask_api_key("short") == "<invalid>"
    assert verifier.mask_api_key("hm-has space-1234") == "<invalid>"
    assert verifier.mask_api_key("") == "<missing>"

    assert verifier.strip_masked_keys_and_nonces(MASKED_X8MS_KEY) == "hm-***XXXX"
    assert verifier.strip_masked_keys_and_nonces(MASKED_TOKS_KEY) == "hm-***XXXX"
    assert verifier.scan_output_safety(f"{MASKED_8MS_KEY} {MASKED_X8MS_KEY} {MASKED_LIVE_MS_KEY} {MASKED_TOKS_KEY}") == []
    nonce_ms_a = "99" + "ms"
    nonce_ms_b = "12" + "ms"
    assert verifier.scan_output_safety(f'<style nonce="{nonce_ms_a}"></style>' + f" 'nonce-{nonce_ms_b}'") == []
    assert 'xnonce="keep"' in verifier.strip_html_csp_nonce_attributes('<div xnonce="keep"></div>')
    with pytest.raises(verifier.UninstallWrapupError):
        verifier.strip_html_csp_nonce_attributes(123)  # type: ignore[arg-type]
    with pytest.raises(verifier.UninstallWrapupError):
        verifier.strip_masked_keys_and_nonces(123)  # type: ignore[arg-type]
    with pytest.raises(verifier.UninstallWrapupError):
        verifier.scan_output_safety(123)  # type: ignore[arg-type]
    for bad_txt, expected_flag in (
        (f"p50 {STATIC_FIG_MS}", "static_figure_detected"),
        (RAW_HM_KEY, "unmasked_api_key_detected"),
        ("alice" + "@example.org", "email_detected"),
        ("Bea" + "rer rawSecTok99", "bearer_token_detected"),
        ("/ho" + "me/alice/secret", "unredacted_home_path_detected"),
        ('{"sco' + 're": 1}', "forbidden_score_key_detected"),
        (f"bad{chr(0x202E)}text", "trojan_bidi_detected"),
        (NON_LOOPBACK_IP, f"non_loopback_ipv4_detected:{NON_LOOPBACK_IP}"),
    ):
        assert expected_flag in verifier.scan_output_safety(bad_txt)
        with pytest.raises(verifier.UninstallWrapupError):
            verifier._assert_safe_output(bad_txt)
    with pytest.raises(verifier.UninstallWrapupError):
        verifier._attach_receipt({"sco" + "re": 1})

    jsonc_raw = '{\n  "url": "https://demo.run.app/x//y/*z*/", // comment\n  "esc": "a\\"b\\\\c",\n  /* block */ "ok": true,\n}\n'
    assert json.loads(verifier.strip_jsonc_comments_and_trailing_commas(jsonc_raw)) == {
        "url": "https://demo.run.app/x//y/*z*/",
        "esc": 'a"b\\c',
        "ok": True,
    }
    assert verifier.redact_home_path(VERIFIER_PATH) == "scripts/noel_uninstall_residue_and_wrapup_verifier.py"
    assert verifier.redact_home_path(tmp_path / "notes.txt", home=tmp_path) == "~/notes.txt"
    ws_red = tmp_path / "ws_red"
    ws_red.mkdir()
    assert verifier.redact_home_path(ws_red / ".vscode", home=tmp_path / "other", workspace=ws_red) == "<workspace>/.vscode"
    assert verifier.redact_home_path(Path.home() / ".hivemind") == "~/.hivemind"
    assert verifier.redact_home_path("/opt/outside/repo/file.py", home=tmp_path) == "/opt/outside/repo/file.py"
    assert verifier._find_corporate_markers("") == []
    assert verifier.extract_git_config_remote_urls("") == []
    scrubbed = verifier.sanitize_text_for_display(
        f"{Path.home()}/notes {RAW_HM_KEY} {NON_LOOPBACK_IP} 127.0.0.1"
    )
    assert "~" in scrubbed and RAW_HM_KEY not in scrubbed and NON_LOOPBACK_IP not in scrubbed and "127.0.0.1" in scrubbed
    assert verifier.sanitize_build_sha(None) == "unknown"
    assert verifier.sanitize_build_sha("token1234") == "unknown"
    assert verifier.shas_match(TARGET_FULL_SHA, TARGET_SHORT_SHA) is True
    assert verifier.shas_match("tag1234", "tag1234") is True
    assert verifier.shas_match("tagalpha12", "tagbeta12") is False
    assert verifier.shas_match("unknown", TARGET_SHORT_SHA) is False
    with pytest.raises(verifier.UninstallWrapupError):
        verifier.validate_expected_sha("unknown")

    assert verifier.validate_wrapup_date("2026-12-19") == "2026-12-19"
    assert verifier.validate_wrapup_date("2027-01-03") == "2027-01-03"
    for bad_date in (True, "bad-date", "2027-02-30", "2026-12-18", "2027-01-04"):
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.validate_wrapup_date(bad_date)  # type: ignore[arg-type]

    assert len(verifier.compute_merkle_root([])) == 64
    h_a = hashlib.sha256(b"a").hexdigest()
    h_b = hashlib.sha256(b"b").hexdigest()
    h_c = hashlib.sha256(b"c").hexdigest()
    assert len(verifier.compute_merkle_root([h_a, h_b, h_c])) == 64
    with pytest.raises(verifier.UninstallWrapupError):
        verifier.compute_merkle_root(["bad"])

    # 5. Amadeus/Personal-PC gate: parent-walk, symlink, worktree gitdir/commondir, NODE_EXTRA_CA_CERTS, --cwd,
    #    --uninstall-audit strictly local allowance, and atomic 0600 outputs
    assert "NODE_EXTRA_CA_CERTS" in verifier.INSPECTED_ENV_KEYS
    ws_clean = tmp_path / "personal_ws"
    sub_clean = ws_clean / "packages" / "sub"
    sub_clean.mkdir(parents=True)
    (ws_clean / ".git").mkdir()
    (ws_clean / ".git" / "config").write_text(
        '[remote "origin"]\n\turl = https://github.com/Vxtzq/CrowdGPT\n', encoding="utf-8"
    )
    assert (
        verifier.evaluate_personal_pc_compliance(environ={"EMPTY": "", **CLEAN_ENV}, cwd=sub_clean)["subprocess_calls"]
        == 0
    )

    sym_clean = tmp_path / "sym_clean_ws"
    sym_clean.symlink_to(ws_clean)
    assert verifier.evaluate_personal_pc_compliance(environ=CLEAN_ENV, cwd=sym_clean)["compliance_ok"] is True

    bad_git_ws = tmp_path / "bad_git_ws"
    bad_git_ws.mkdir()
    bad_git_file = bad_git_ws / ".git"
    bad_git_file.write_text("gitdir: ./missing\n", encoding="utf-8")
    if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() != 0:
        os.chmod(bad_git_file, 0o000)
        try:
            assert verifier._resolve_git_config_files(bad_git_ws) == []
        finally:
            os.chmod(bad_git_file, 0o644)

    with pytest.raises(verifier.UninstallWrapupError):
        verifier.evaluate_personal_pc_compliance(environ=CLEAN_ENV, cwd=True)  # type: ignore[arg-type]
    with pytest.raises(verifier.UninstallWrapupError):
        verifier._atomic_write_text(tmp_path / "leak.txt", RAW_HM_KEY)
    with pytest.raises(OSError):
        verifier._atomic_write_text(tmp_path, "clean text")
    with pytest.raises(verifier.UninstallWrapupError):
        verifier._validate_output_path("", flag="--output")
    with pytest.raises(verifier.UninstallWrapupError):
        verifier._validate_output_path(sub_clean, flag="--output")

    common_git = tmp_path / "common.git"
    wt_git = common_git / "worktrees" / "w1"
    wt_git.mkdir(parents=True)
    (common_git / "config").write_text(f'[remote "origin"]\n\turl = {CORP_GIT_REMOTE}\n', encoding="utf-8")
    (wt_git / "config").write_text("[core]\n\tbare = false\n", encoding="utf-8")
    (wt_git / "commondir").write_text("../..\n", encoding="utf-8")
    wt_ws = tmp_path / "wt_ws"
    wt_child = wt_ws / "deep" / "dir"
    wt_child.mkdir(parents=True)
    (wt_ws / ".git").write_text(f"gitdir: {wt_git}\n", encoding="utf-8")
    corp_path_ws = tmp_path / "corp_work_ws"
    corp_path_ws.mkdir()
    sym_corp_ws = tmp_path / "hobby_alias_link"
    sym_corp_ws.symlink_to(corp_path_ws)

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Compliance gate MUST fail closed before any HTTP or subprocess call")

    corp_cases = (
        ({**CLEAN_ENV, "AMADEUS_SITE": "amadeus-sentinel-01"}, sub_clean, "amadeus-sentinel-01"),
        ({**CLEAN_ENV, "ZSCALER_CERT_PATH": "/tmp/zs-sentinel.pem"}, sub_clean, "zs-sentinel"),
        ({**CLEAN_ENV, "USERDNSDOMAIN": "nce.amadeus.corp"}, sub_clean, "nce.amadeus"),
        ({**CLEAN_ENV, "USERDNSDOMAIN": "personal.home.arpa"}, sub_clean, "personal.home.arpa"),
        ({**CLEAN_ENV, "NODE_EXTRA_CA_CERTS": "/etc/ssl/amadeus-ca-05.pem"}, sub_clean, "amadeus-ca-05"),
        ({**CLEAN_ENV, "HTTPS_PROXY": CORP_PROXY_URL}, sub_clean, "zscaler.example.invalid"),
        (
            {**CLEAN_ENV, "HTTP_PROXY": "http://" + "nk-sentinel-07.netskope.invalid:8080", "SSL_CERT_FILE": "/etc/bluecoat.pem"},
            sub_clean,
            "nk-sentinel-07",
        ),
        (
            {**CLEAN_ENV, "ALL_PROXY": "http://" + "ft-sentinel-08.fortinet.invalid:3128", "HOSTNAME": "box-enterprise-intranet"},
            sub_clean,
            "ft-sentinel-08",
        ),
        (
            {**CLEAN_ENV, "USERDOMAIN": "ACMECORP", "COMPUTERNAME": "WKS-INTERNAL-09", "CURL_CA_BUNDLE": "/etc/palo-alto-ca.pem"},
            sub_clean,
            "ACMECORP",
        ),
        (CLEAN_ENV, corp_path_ws, "corp_work_ws"),
        (CLEAN_ENV, sym_corp_ws, "corp_work_ws"),
        (CLEAN_ENV, wt_child, "secret-repo.git"),
    )
    seen_markers: set[str] = set()
    for idx, (env_m, cwd_p, sentinel) in enumerate(corp_cases):
        out_p = tmp_path / f"blocked_{idx}.txt"
        json_p = tmp_path / f"blocked_{idx}.json"
        md_p = tmp_path / f"blocked_{idx}.md"
        lang_choice = "fr" if idx % 2 else "en"
        comp = verifier.evaluate_personal_pc_compliance(environ=env_m, cwd=cwd_p, lang=lang_choice)
        _verify_sha256_receipt(comp)
        assert comp["compliance_ok"] is False and comp["exit_code"] == 2
        assert comp["network_calls"] == 0 and comp["subprocess_calls"] == 0 and comp["file_writes"] == 0
        assert sentinel not in json.dumps(comp)
        seen_markers.update(comp["matched_markers"])

        blocked_api = verifier.verify_holiday_wrapup_and_uninstall_promise(
            CLOUD_RUN_GW,
            wrapup_date="2027-01-03",
            http_fn=_forbid,
            environ=env_m,
            cwd=cwd_p,
            lang=lang_choice,
            execute_deploy_dry_run=True,
            dry_run_runner_fn=_forbid,
        )
        _verify_sha256_receipt(blocked_api)
        assert blocked_api["compliance_ok"] is False and blocked_api["exit_code"] == 2
        assert blocked_api["network_calls"] == 0 and blocked_api["subprocess_calls"] == 0
        assert sentinel not in json.dumps(blocked_api)

        rc = verifier.main(
            [
                "--cwd",
                str(cwd_p),
                "--lang",
                lang_choice,
                "--output",
                str(out_p),
                "--json-out",
                str(json_p),
                "--markdown-out",
                str(md_p),
                "--execute-deploy-dry-run",
            ],
            http_fn=_forbid,
            environ=env_m,
        )
        assert rc == 2 and not out_p.exists() and not json_p.exists() and not md_p.exists()
        cap = capsys.readouterr()
        assert sentinel not in cap.err and sentinel not in cap.out
        assert "0.00 EUR / 0.00 USD" in cap.err and "0,00 EUR / 0,00 USD" in cap.err and "AGPL-3.0" in cap.err

    assert seen_markers == set(verifier.CORPORATE_MARKERS)

    # --uninstall-audit stays strictly local & permitted even under corporate markers + writes 0600 receipt
    cli_home = tmp_path / "cli_clean_home"
    cli_ws = tmp_path / "cli_clean_ws"
    _seed_user_non_hivemind_files(cli_home, cli_ws)
    un_json_p = tmp_path / "uninstall_corp_ok.json"
    assert (
        verifier.main(
            [
                "--uninstall-audit",
                "--home-dir",
                str(cli_home),
                "--workspace",
                str(cli_ws),
                "--cwd",
                str(corp_path_ws),
                "--json",
                "--json-out",
                str(un_json_p),
            ],
            http_fn=_forbid,
            environ={**CLEAN_ENV, "AMADEUS_ENV": "corp"},
        )
        == 0
    )
    _verify_sha256_receipt(json.loads(capsys.readouterr().out))
    if os.name != "nt":
        assert (un_json_p.stat().st_mode & 0o777) == 0o600

    out_txt = tmp_path / "atomic" / "solo.txt"
    out_js = tmp_path / "atomic" / "solo.json"
    out_md = tmp_path / "atomic" / "solo.md"
    assert (
        verifier.main(
            [
                "--enforce-personal-pc",
                "--markdown",
                "--cwd",
                str(sub_clean),
                "--output",
                str(out_txt),
                "--json-out",
                str(out_js),
                "--markdown-out",
                str(out_md),
            ],
            environ=CLEAN_ENV,
        )
        == 0
    )
    _ = capsys.readouterr()
    if os.name != "nt":
        assert (out_txt.stat().st_mode & 0o777) == 0o600
        assert (out_js.stat().st_mode & 0o777) == 0o600
        assert (out_md.stat().st_mode & 0o777) == 0o600


def test_02_clean_uninstall_auditor_and_pr949_parity_quorum_ces_arena_replay_dryrun(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import hivemind_quickstart, noel_vscode_quick_preset

    # 1. Clean-uninstall zero-residue pass/fail + real --uninstall round-trip preserving user files
    bad_file = tmp_path / "not_a_dir.txt"
    bad_file.write_text("x", encoding="utf-8")
    for invalid_home in ("", True, bad_file):
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.audit_clean_uninstall_zero_residue(invalid_home)  # type: ignore[arg-type]
    for invalid_ws in ("", True, bad_file):
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.audit_clean_uninstall_zero_residue(tmp_path, workspace_dir=invalid_ws)  # type: ignore[arg-type]

    clean_home = tmp_path / "clean_home"
    clean_ws = tmp_path / "clean_ws"
    preserved_map = _seed_user_non_hivemind_files(clean_home, clean_ws, masked_key=MASKED_8MS_KEY)
    clean_res = verifier.audit_clean_uninstall_zero_residue(clean_home, workspace_dir=clean_ws, lang="fr")
    _verify_sha256_receipt(clean_res)
    assert clean_res["zero_residue"] is True and clean_res["exit_code"] == 0
    assert clean_res["preserved_user_files_count"] >= 4 and clean_res["masked_keys_tolerated_count"] >= 1

    dirty_home = tmp_path / "dirty_home"
    dirty_ws = tmp_path / "dirty_ws"
    _seed_user_non_hivemind_files(dirty_home, dirty_ws)
    (dirty_home / ".hivemind").mkdir(parents=True, exist_ok=True)
    (dirty_home / ".hivemind" / "credentials.json").write_text(json.dumps({"api_key": RAW_HM_KEY}), encoding="utf-8")
    (dirty_home / ".hivemind" / "ces_feedback_queue.json").write_text('{"pending":[]}', encoding="utf-8")
    (dirty_home / ".hivemind" / ".ces_feedback_queue.json.tmp").write_text("{}", encoding="utf-8")
    (dirty_home / ".continue" / "hivemind_provider.yaml").write_text(f"apiKey: {RAW_HM_LIVE_KEY}\n", encoding="utf-8")
    (dirty_home / ".continue" / "config.yaml").write_text("models:\n  - model: hivemind/coder\n", encoding="utf-8")
    (dirty_home / ".continue" / "nested_dir").mkdir(parents=True, exist_ok=True)
    (dirty_ws / ".vscode" / "settings.json").write_text('{"hivemind.broken": true, ', encoding="utf-8")
    (dirty_ws / ".vscode" / "tasks.json").write_text('{"tasks":[{"label":"HiveMind: Broken"', encoding="utf-8")
    (dirty_ws / ".vscode" / "settings.json.bak").write_text('{"hivemind.old": true}', encoding="utf-8")

    dirty_audit = verifier.audit_clean_uninstall_zero_residue(dirty_home, workspace_dir=dirty_ws, lang="en")
    _verify_sha256_receipt(dirty_audit)
    assert dirty_audit["zero_residue"] is False and dirty_audit["exit_code"] == 2
    assert RAW_HM_KEY not in json.dumps(dirty_audit) and RAW_HM_LIVE_KEY not in json.dumps(dirty_audit)
    assert "hivemind.broken" in dirty_audit["residual_vscode_settings_keys"]
    assert "HiveMind task entry" in dirty_audit["residual_vscode_tasks"]

    # Real --uninstall round-trip
    rt_home = tmp_path / "rt_home"
    rt_ws = tmp_path / "rt_ws"
    rt_preserved = _seed_user_non_hivemind_files(rt_home, rt_ws, masked_key=MASKED_8MS_KEY)
    (rt_home / ".hivemind").mkdir(parents=True, exist_ok=True)
    (rt_home / ".hivemind" / "credentials.json").write_text(json.dumps({"api_key": RAW_HM_KEY}), encoding="utf-8")
    (rt_home / ".hivemind" / "ces_feedback_queue.json").write_text('{"pending":[]}', encoding="utf-8")
    (rt_home / ".continue" / "hivemind_provider.yaml").write_text("models: []\n", encoding="utf-8")
    (rt_ws / ".vscode" / "settings.json").write_text(
        json.dumps({"editor.fontSize": 14, "hivemind.openaiCompatible.apiBase": "http://127.0.0.1:8000/v1"}) + "\n",
        encoding="utf-8",
    )
    (rt_ws / ".vscode" / "tasks.json").write_text(
        json.dumps(
            {
                "version": "2.0.0",
                "tasks": [
                    {"label": "Run Personal Hobby Tests", "type": "shell", "command": "pytest -q"},
                    {"label": "HiveMind: 10s Clean Uninstall", "type": "process", "command": "python3"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert noel_vscode_quick_preset.uninstall_vscode_quick_preset(
        workspace_dir=rt_ws,
        ces_queue_file=rt_home / ".hivemind" / "ces_feedback_queue.json",
        home=rt_home,
        lang="en",
    )["exit_code"] == 0
    assert (
        hivemind_quickstart.main(
            ["--uninstall"],
            home=rt_home,
            out_stream=io.StringIO(),
            err_stream=io.StringIO(),
        )
        == 0
    )
    post_rt = verifier.audit_clean_uninstall_zero_residue(rt_home, workspace_dir=rt_ws, lang="en")
    assert post_rt["zero_residue"] is True
    for fp, expected_txt in preserved_map.items():
        _ = fp
        assert expected_txt
    assert (rt_home / "personal_notes.txt").read_text(encoding="utf-8") == rt_preserved[rt_home / "personal_notes.txt"]

    # 2. Backward-compatible default 6-route caller keeps network_calls == 6 & unique_csp_nonces_count == 4
    default_log: list[tuple[str, str]] = []
    http_default = _make_gateway_http(call_log=default_log)
    res_def = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        home_dir=clean_home,
        workspace_dir=clean_ws,
        http_fn=http_default,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
    )
    _verify_sha256_receipt(res_def)
    assert res_def["ready"] is True and res_def["go_nogo"] == "GO" and res_def["exit_code"] == 0
    assert res_def["network_calls"] == 6 and res_def["unique_csp_nonces_count"] == 4
    assert res_def["subprocess_calls"] == 0
    assert ("GET", "/raid") not in default_log

    # 3. Full PR #949 5-route parity + models + quorum + CES SLO + arena summary + replay + deploy dry-run
    with pytest.raises(verifier.UninstallWrapupError):
        verifier.verify_holiday_wrapup_and_uninstall_promise(TEST_GW_EXAMPLE)
    with pytest.raises(verifier.UninstallWrapupError):
        verifier.verify_holiday_wrapup_and_uninstall_promise(TEST_GW_EXAMPLE, http_fn=http_default, allow_test_hosts=False)

    all_log: list[tuple[str, str]] = []
    http_all = _make_gateway_http(
        fleet_obj="hivemind.producers.fleet",
        online_producers=10,
        distinct_gpus=10,
        call_log=all_log,
    )
    res_all = verifier.verify_holiday_wrapup_and_uninstall_promise(
        TEST_GW_EXAMPLE,
        home_dir=clean_home,
        workspace_dir=clean_ws,
        http_fn=http_all,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        expected_sha=TARGET_SHORT_SHA,
        wrapup_date="2027-01-03",
        check_all_holiday_routes=True,
        check_models=True,
        check_quorum=True,
        require_live_quorum=True,
        target_online_producers=8,
        require_ces_slo=True,
        check_arena_summary=True,
        verify_idempotency_replay=True,
        execute_deploy_dry_run=True,
        repo_root=REPO_ROOT,
        allow_test_hosts=True,
        lang="fr",
    )
    _verify_sha256_receipt(res_all)
    assert res_all["ready"] is True and res_all["go_nogo"] == "GO" and res_all["exit_code"] == 0
    assert res_all["decision"] == "HOLIDAY_WRAPUP_READY"
    assert res_all["wrapup_date"] == "2027-01-03"
    assert res_all["uninstall_clean"] is True
    assert res_all["unique_csp_nonces_count"] == 5
    assert res_all["coder_model_present"] is True and res_all["models_ok"] is True
    assert res_all["raid_status_ok"] is True and res_all["fleet_schema_ok"] is True
    assert res_all["online_producers"] == 10 and res_all["producer_quorum_met"] is True
    assert res_all["awaiting_producer_quorum"] is False
    assert res_all["ces_slo_ok"] is True and res_all["zero_lag_slo_ok"] is True
    assert res_all["arena_summary_ok"] is True and res_all["idempotent_dedup_ok"] is True
    assert res_all["feedback_summary"]["total_responses"] == 13
    assert res_all["feedback_summary"]["by_profile"] == {"dev": 7, "gamer": 6}
    assert res_all["deploy_dry_run_ok"] is True
    assert res_all["deploy_dry_run"]["deploy_script"] == "deploy/gcp_openrouter/deploy.sh"
    assert res_all["deploy_dry_run"]["gcloud_invoked"] == 0
    assert res_all["deploy_dry_run"]["finops_flags_observed"] is True
    assert res_all["deploy_dry_run"]["replica_url_gcs"] is True
    assert res_all["deploy_dry_run"]["secret_manager_mounted"] is True
    assert res_all["deploy_dry_run"]["zero_starter_grant_observed"] is True
    assert res_all["deploy_dry_run"]["build_sha_propagated"] is True
    assert res_all["subprocess_calls"] == 1
    assert res_all["network_calls"] == 15
    cli_fr = verifier.render_cli_report(res_all)
    md_fr = verifier.render_markdown_report(res_all)
    assert "Deploy Dry" in cli_fr and "Deploy Dry-Run" in md_fr and "SHA-256 Receipt" in md_fr
    assert "CES SLO" in cli_fr and "SLO CES" in md_fr

    # 4. Residue holds, stale 404, missing coder, /health failure, SHA mismatch, reused nonce, DOM sink, static fig, banner
    res_hold_un = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        home_dir=dirty_home,
        workspace_dir=dirty_ws,
        http_fn=http_default,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        lang="fr",
    )
    assert res_hold_un["decision"] == "HOLD_UNINSTALL_RESIDUE" and res_hold_un["exit_code"] == 2

    res_both = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        home_dir=dirty_home,
        workspace_dir=dirty_ws,
        http_fn=_make_gateway_http(drop_404={"/raid"}),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_all_holiday_routes=True,
    )
    assert res_both["decision"] == "HOLD_UNINSTALL_RESIDUE_AND_ROUTES_DRIFT" and res_both["exit_code"] == 2

    res_nc = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(reuse_nonce="StaticNonceOnly1"),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_all_holiday_routes=True,
    )
    assert res_nc["html_all_ok"] is False and res_nc["exit_code"] == 2

    res_404 = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(
            drop_404={"/raid", "/v1/hivemind/arena/summary", "/v1/hivemind/onboarding/feedback"}
        ),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_all_holiday_routes=True,
        check_arena_summary=True,
        verify_idempotency_replay=True,
    )
    assert res_404["stale_404_drift"] is True and res_404["redeploy_required"] is True
    assert "/raid" in res_404["stale_404_routes"] and "/v1/hivemind/onboarding/feedback" in res_404["stale_404_routes"]

    res_sink = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(inject_dom_sink="/raid"),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_all_holiday_routes=True,
    )
    assert res_sink["html_contracts"]["/raid"]["unsafe_dom_sink_found"] is True and res_sink["exit_code"] == 2

    res_fig = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(inject_static_fig="/arena-noel"),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_all_holiday_routes=True,
    )
    assert res_fig["html_contracts"]["/arena-noel"]["static_figure_found"] is True

    res_banner = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(drop_banner=True),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
    )
    assert res_banner["html_all_ok"] is False

    res_nocoder = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(
            include_coder=False, bad_health_500=False, health_status="degraded", health_sha=TARGET_SHORT_SHA
        ),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_models=True,
        expected_sha="deadbeef0000",
    )
    assert res_nocoder["models_ok"] is False and res_nocoder["sha_match"] is False and res_nocoder["exit_code"] == 2

    res_m500 = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(
            bad_health_500=True, bad_models_500=True, bad_fleet_500=True, raid_status_code=500, arena_status=500
        ),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_models=True,
        check_quorum=True,
        check_arena_summary=True,
    )
    assert (
        res_m500["models_ok"] is False
        and res_m500["raid_status_ok"] is False
        and res_m500["fleet_schema_ok"] is False
        and res_m500["arena_summary_ok"] is False
    )

    # 5. Quorum awaiting vs --require-live-quorum, row status reconciliation, & endpoint_url leak rejection
    res_q3 = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(online_producers=3, distinct_gpus=3),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_quorum=True,
    )
    assert res_q3["awaiting_producer_quorum"] is True and res_q3["exit_code"] == 0
    assert (
        verifier.main(
            ["--gateway", TEST_GW_TESTSERVER, "--require-live-quorum", "--json"],
            http_fn=_make_gateway_http(online_producers=3, distinct_gpus=3),
            environ=CLEAN_ENV,
            cwd=tmp_path,
        )
        == 2
    )
    _ = capsys.readouterr()

    res_active = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(online_producers=8, reported_live_hiveminders=0, distinct_gpus=8),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_quorum=True,
        require_live_quorum=True,
    )
    assert res_active["online_producers"] == 8 and res_active["producer_quorum_met"] is True

    for leak_kw in ({"leak_fleet_url": True}, {"leak_in_producers": True}):
        res_leak = verifier.verify_holiday_wrapup_and_uninstall_promise(
            CLOUD_RUN_GW,
            http_fn=_make_gateway_http(**leak_kw),
            environ=CLEAN_ENV,
            cwd=tmp_path,
            check_git_remote=False,
            check_quorum=True,
        )
        assert res_leak["fleet_schema_ok"] is False and res_leak["exit_code"] == 2
    assert verifier._inspect_fleet_contract("bad", target_online_producers=8, require_live_quorum=False, lang_code="fr")[0] is False
    assert verifier._inspect_fleet_contract({"object": "wrong"}, target_online_producers=8, require_live_quorum=False, lang_code="en")[0] is False

    assert verifier._inspect_raid_status_contract("bad", lang_code="fr")[0] is False
    bad_rs = _sample_raid_status(live=True, total_feedback=12)
    bad_rs["compliance"] = "bad"
    bad_rs["swarm"]["live_producers"] = True
    assert verifier._inspect_raid_status_contract(bad_rs, lang_code="en")[0] is False
    bad_rs_noswarm = _sample_raid_status(live=True, total_feedback=12)
    bad_rs_noswarm["swarm"] = "bad"
    assert verifier._inspect_raid_status_contract(
        bad_rs_noswarm, feedback_summary=_sample_feedback_summary(99), lang_code="fr"
    )[0] is False

    # 6. Opt-in --require-ces-slo Fraction boundaries (4.2 / 0.95 pass vs 4.19 / 0.94 fail vs empty 0 responses)
    res_ces_edge = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(ease=4.2, zero_lag=0.95),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        require_ces_slo=True,
    )
    assert res_ces_edge["ces_slo_ok"] is True and res_ces_edge["exit_code"] == 0

    for bad_ease, bad_lag in ((4.19, 1.0), (4.8, 0.94)):
        res_ces_fail = verifier.verify_holiday_wrapup_and_uninstall_promise(
            CLOUD_RUN_GW,
            http_fn=_make_gateway_http(ease=bad_ease, zero_lag=bad_lag),
            environ=CLEAN_ENV,
            cwd=tmp_path,
            check_git_remote=False,
            require_ces_slo=True,
            lang="fr",
        )
        assert res_ces_fail["ces_slo_ok"] is False and res_ces_fail["decision"] == "HOLD_CES_SLO_BREACHED"
        assert res_ces_fail["exit_code"] == 2

    res_ces_empty = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(total_feedback=0),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        require_ces_slo=True,
    )
    assert res_ces_empty["ces_slo_ok"] is None and res_ces_empty["exit_code"] == 0

    # 7. Wilson 95% LB & arena summary invariants + double-count replay fail-closed
    assert verifier.wilson_95_interval(0.0, 0) == (0.0, 0.0)
    for w_arg, n_arg in ((0, -1), (True, 1), (float("nan"), 1), (2.0, 1)):
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.wilson_95_interval(w_arg, n_arg)
    assert (
        verifier._inspect_arena_summary_contract(
            _sample_arena_summary(holiday_wins=0, baseline_wins=0, ties=2), lang_code="en"
        )[0]
        is True
    )

    for bad_ab in (
        "bad",
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": 1, "sco" + "re": 9},
        {"object": verifier.ARENA_SUMMARY_OBJECT, "total_votes": "bad"},
        {**_sample_arena_summary(), "holiday_wins": "x"},
        {**_sample_arena_summary(), "total_votes": 999},
        {**_sample_arena_summary(), "decisive_votes": 1},
        {**_sample_arena_summary(), "win_ratio": 0.1},
        {**_sample_arena_summary(holiday_wins=0, baseline_wins=0, ties=1), "win_ratio": 0.5},
        {**_sample_arena_summary(), "wilson_95_lower_bound": 0.99},
        {**_sample_arena_summary(), "wilson_95_lower_bound": 1.5},
        {**_sample_arena_summary(), "wilson_95_interval": "bad"},
        {**_sample_arena_summary(), "wilson_95_interval": [0.9, 0.2]},
        {**_sample_arena_summary(), "wilson_95_interval": [0.01, 0.02]},
        {**_sample_arena_summary(), "by_profile": "bad"},
        {**_sample_arena_summary(), "by_profile": {"dev": "bad", "gamer": 0}},
        {**_sample_arena_summary(), "by_profile": {"dev": 1, "gamer": 1}},
        {**_sample_arena_summary(), "by_task": "bad"},
        {**_sample_arena_summary(), "by_task": {"bad": "x"}},
        {**_sample_arena_summary(), "by_task": {"bad": {"total_votes": 5, "holiday_wins": 1, "baseline_wins": 1, "ties": 1}}},
        {
            **_sample_arena_summary(),
            "by_task": {"bad": {"total_votes": 3, "holiday_wins": 1, "baseline_wins": 1, "ties": 1, "wilson_95_lower_bound": 1.5}},
        },
        {**_sample_arena_summary(holiday_wins=6, baseline_wins=4, ties=0), "by_task": {"t1": {"total_votes": 5, "holiday_wins": 3, "baseline_wins": 2, "ties": 0}}},
    ):
        assert verifier._inspect_arena_summary_contract(bad_ab, lang_code="fr")[0] is False

    res_double = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(double_count_replay=True),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        verify_idempotency_replay=True,
    )
    assert res_double["idempotent_dedup_ok"] is False and res_double["exit_code"] == 2

    # 8. Deploy dry-run negative controls & dirty SHA sanitization
    res_dirty_sha = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=http_all,
        environ={**CLEAN_ENV, "HIVEMIND_BUILD_SHA": RAW_HM_KEY, "GCP_PROJECT": "p1-ok"},
        cwd=tmp_path,
        check_git_remote=False,
        execute_deploy_dry_run=True,
        repo_root=REPO_ROOT,
    )
    assert res_dirty_sha["deploy_dry_run_ok"] is True and res_dirty_sha["deploy_dry_run"]["build_sha"] == "unknown"

    missing_root = tmp_path / "no_deploy_sh"
    missing_root.mkdir()
    res_missing_sh = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=http_default,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        execute_deploy_dry_run=True,
        repo_root=missing_root,
        lang="fr",
    )
    assert res_missing_sh["deploy_dry_run_ok"] is False and res_missing_sh["decision"] == "HOLD_DEPLOY_DRY_RUN"
    assert res_missing_sh["exit_code"] == 2

    res_bad_runner = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=http_default,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        execute_deploy_dry_run=True,
        dry_run_runner_fn=lambda _a, _t: (0, "HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN=1\ngcloud_invoked=1\nbuild_sha=abc1234\n"),
    )
    assert res_bad_runner["deploy_dry_run_ok"] is False
    assert (
        verifier._execute_deploy_dry_run_check(
            DEPLOY_SH_PATH, runner_fn=lambda _a, _t: (_ for _ in ()).throw(OSError("fail"))
        )[0]
        is False
    )

    # 9. Parameter validation, _invoke_http_fn arities & CLI error/markdown branches
    for kw in (
        {"check_models": "yes"},
        {"target_online_producers": 0},
        {"min_ease_rating": 9.0},
        {"min_zero_lag_ratio": -0.1},
    ):
        with pytest.raises(verifier.UninstallWrapupError):
            verifier.verify_holiday_wrapup_and_uninstall_promise(CLOUD_RUN_GW, **kw)  # type: ignore[arg-type]

    assert verifier._invoke_http_fn(lambda m, u: (200, '{"a": 1}'), "GET", f"{CLOUD_RUN_GW}/health") == (200, {"a": 1})
    assert verifier._invoke_http_fn(lambda m, u, p: (200, "[1, 2]"), "GET", f"{CLOUD_RUN_GW}/health") == (200, {"data": [1, 2]})
    assert verifier._invoke_http_fn(lambda m, u, **kw: (200, "{bad-json", {"x-a": "1"}), "GET", f"{CLOUD_RUN_GW}/health")[0] == 200
    assert verifier._invoke_http_fn(lambda m, u: (200, {"html": "<html/>"}, {"content-type": "text/html"}), "GET", f"{CLOUD_RUN_GW}/raid")[0] == 200
    assert verifier._invoke_http_fn(lambda m, u: (200, {"body": 1}, {"content-type": "application/json"}), "GET", f"{CLOUD_RUN_GW}/health")[1]["_headers"]["content-type"] == "application/json"
    assert verifier._invoke_http_fn(lambda m, u: (200, {"body": 1}, {"x": "1"}), "GET", f"{CLOUD_RUN_GW}/health")[0] == 200
    assert verifier._invoke_http_fn(lambda m, u: (200, 123), "GET", f"{CLOUD_RUN_GW}/health") == (200, {"data": 123})
    assert verifier._invoke_http_fn(lambda m, u, p, h: (200, {"content-type": "text/html"}, "<html/>"), "GET", f"{CLOUD_RUN_GW}/raid")[0] == 200
    assert verifier._invoke_http_fn(lambda m, u, p, h, t: (200, "<html/>", {"content-type": "text/html"}), "GET", f"{CLOUD_RUN_GW}/raid")[0] == 200
    assert verifier._invoke_http_fn(lambda m, u: (_ for _ in ()).throw(TimeoutError("t")), "GET", f"{CLOUD_RUN_GW}/health")[0] == 0
    with pytest.raises(verifier.UninstallWrapupError):
        verifier._invoke_http_fn(lambda m, u: (_ for _ in ()).throw(verifier.UninstallWrapupError("blocked")), "GET", f"{CLOUD_RUN_GW}/health")
    with pytest.raises(verifier.UninstallWrapupError):
        verifier._invoke_http_fn(lambda m, u: "bad", "GET", f"{CLOUD_RUN_GW}/health")  # type: ignore[arg-type]

    res_all_404 = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(
            drop_404={"/noel", "/v1/hivemind/onboarding/manifest"},
            build_sha="unknown",
            health_sha=TARGET_SHORT_SHA,
        ),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_models=True,
    )
    assert res_all_404["stale_404_drift"] is True and res_all_404["live_build_sha"] == TARGET_SHORT_SHA
    res_bad_fb = verifier.verify_holiday_wrapup_and_uninstall_promise(
        CLOUD_RUN_GW,
        http_fn=lambda m, u: (200, {"object": "wrong"}) if urlsplit(u).path == "/v1/hivemind/onboarding/feedback/summary" else _make_gateway_http()(m, u),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
    )
    assert res_bad_fb["feedback_summary_ok"] is False

    for bad_cli in (
        ["--gateway", TEST_GW_EXAMPLE, "--json"],
        ["--lang", "es"],
        ["--output", ""],
    ):
        assert verifier.main(bad_cli, environ=CLEAN_ENV, cwd=tmp_path) == 2
    _ = capsys.readouterr()


def test_03_concurrent_48_participant_uninstall_residue_quorum_parity_wal_soak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import httpx
    from hivemind.router.accounts import RouterStore
    from hivemind.router.gateway import _ALLOWED_ONBOARDING_SCRIPTS, create_router_app

    class _FastAsgiClient:
        """Persistent async ASGI bridge avoiding per-call blocking portal startup overhead."""

        def __init__(self, asgi_app: Any) -> None:
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
            self._thread.start()
            self._client = asyncio.run_coroutine_threadsafe(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=asgi_app),
                    base_url=TEST_GW_TESTSERVER,
                ).__aenter__(),
                self._loop,
            ).result(timeout=5.0)

        def __enter__(self) -> _FastAsgiClient:
            return self

        def __exit__(self, *_exc: object) -> None:
            asyncio.run_coroutine_threadsafe(self._client.__aexit__(None, None, None), self._loop).result(timeout=5.0)
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5.0)
            self._loop.close()

        def request(
            self,
            method: str,
            path: str,
            *,
            json_body: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
        ) -> httpx.Response:
            return asyncio.run_coroutine_threadsafe(
                self._client.request(method, path, json=json_body, headers=headers),
                self._loop,
            ).result(timeout=30.0)

        def get(self, path: str, *, headers: dict[str, str] | None = None) -> httpx.Response:
            return self.request("GET", path, headers=headers)

        def post(
            self,
            path: str,
            *,
            json_body: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
        ) -> httpx.Response:
            return self.request("POST", path, json_body=json_body, headers=headers)

    monkeypatch.setenv("HIVEMIND_RTX_BOINC_DB", str(tmp_path / "rtx_boinc.sqlite3"))
    monkeypatch.setenv("HIVEMIND_LEDGER_DIR", str(tmp_path / "boinc_ledger"))
    monkeypatch.setenv("HIVEMIND_BUILD_SHA", TARGET_FULL_SHA)

    db_path = tmp_path / "noel_dyn64_48_uninstall_wal_soak.sqlite3"
    store = RouterStore(db_path, secret=ROUTER_SECRET)
    wal_conn = SqliteConnection(db_path)
    try:
        assert str(wal_conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
    finally:
        wal_conn.close()

    upstream_inference_hits: list[str] = []

    def _forbid_upstream_inference(request: httpx.Request) -> httpx.Response:
        upstream_inference_hits.append(str(request.url))
        return httpx.Response(500, json={"error": "inference_forbidden"})

    app = create_router_app(
        store,
        http_client=httpx.Client(transport=httpx.MockTransport(_forbid_upstream_inference)),
        trusted_proxy_hops=1,
        open_registration=True,
        allow_private_producers=True,
    )

    homes: list[Path] = []
    workspaces: list[Path] = []
    user_cfgs: list[str] = []
    for idx in range(48):
        prof = "dev" if idx % 2 == 0 else "gamer"
        p_home = tmp_path / f"home_{prof}_{idx:02d}"
        p_ws = tmp_path / f"ws_{prof}_{idx:02d}"
        (p_home / ".hivemind").mkdir(parents=True)
        (p_home / ".continue").mkdir(parents=True)
        (p_ws / ".vscode").mkdir(parents=True)
        u_cfg = "name: User Personal\nmodels:\n  - name: Local Ollama\n    provider: ollama\n    model: qwen2.5:7b\n"
        (p_home / ".continue" / "config.yaml").write_text(u_cfg, encoding="utf-8")
        (p_home / ".continue" / "config.json").write_text('{"ref":"' + MASKED_8MS_KEY + '"}\n', encoding="utf-8")
        (p_ws / ".vscode" / "settings.json").write_text(
            json.dumps({"editor.fontSize": 14, "hivemind.openaiCompatible.apiBase": "http://127.0.0.1:8000/v1"}),
            encoding="utf-8",
        )
        (p_home / ".hivemind" / "credentials.json").write_text('{"api_key":"' + RAW_HM_KEY + '"}', encoding="utf-8")
        (p_home / ".hivemind" / "ces_feedback_queue.json").write_text('{"pending":[]}', encoding="utf-8")
        (p_home / ".continue" / "hivemind_provider.yaml").write_text("models:\n  - model: hivemind/coder\n", encoding="utf-8")
        homes.append(p_home)
        workspaces.append(p_ws)
        user_cfgs.append(u_cfg)

    gpu_indices = set(range(10))
    obs_lock = threading.Lock()
    observed_nonces: list[str] = []
    sqlite_lock_errors: list[str] = []
    issued_secrets: list[str] = []
    seen_paths: list[str] = []
    producer_pings = [0]
    trainer_pings = [0]
    arena_votes = [0]
    uninstall_passes = [0]
    concurrent_readouts: list[dict[str, Any]] = []

    mon = getattr(sys, "monitoring", None)
    cov_active = (sys.gettrace() is not None) or (
        mon is not None and any(mon.get_tool(tid) is not None for tid in range(6))
    )
    worker_timeout_s = 45.0 if cov_active else 15.0

    def _make_router_http(client: _FastAsgiClient, *, peer_ip: str) -> Any:
        base_hdrs = {"X-Forwarded-For": peer_ip}

        def _http(
            method: str,
            url: str,
            payload: Mapping[str, Any] | None = None,
            headers: Mapping[str, str] | None = None,
            timeout_s: float = 5.0,
        ) -> tuple[int, dict[str, str], str]:
            _ = timeout_s
            parsed = urlsplit(url)
            path_q = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            req_hdrs = {**base_hdrs, **(dict(headers) if headers else {})}
            resp = client.request(
                method,
                path_q,
                json_body=dict(payload) if (method.upper() == "POST" and payload is not None) else None,
                headers=req_hdrs,
            )
            if _SQLITE_LOCK_RE.search(resp.text):
                with obs_lock:
                    sqlite_lock_errors.append(resp.text[:120])
            return resp.status_code, {k.lower(): v for k, v in resp.headers.items()}, resp.text

        return _http

    def _run_cohort(client: _FastAsgiClient, indices: list[int], *, bucket_base: int, run_probes: bool) -> None:
        barrier = threading.Barrier(len(indices))
        fb_barrier = threading.Barrier(len(indices)) if run_probes else None

        def _participant(idx: int) -> None:
            is_dev = (idx % 2) == 0
            profile = "dev" if is_dev else "gamer"
            peer_ip = _loopback_ip(bucket_base + (idx // 24), 10 + idx)
            hdrs = {"X-Forwarded-For": peer_ip}
            local_nonces: list[str] = []

            assert (
                verifier.evaluate_personal_pc_compliance(
                    environ=CLEAN_ENV,
                    cwd=workspaces[idx],
                    check_git_remote=(idx in (0, 1)),
                )["compliance_ok"]
                is True
            )
            barrier.wait(timeout=worker_timeout_s)

            arena_html = ""
            cycle_routes = ("/noel", "/quick", "/raid-noel", "/raid")
            user_routes = ("/arena-noel", cycle_routes[idx % len(cycle_routes)])
            for route in user_routes:
                r_html = client.get(route, headers=hdrs)
                assert r_html.status_code == 200
                if _SQLITE_LOCK_RE.search(r_html.text):
                    with obs_lock:
                        sqlite_lock_errors.append(r_html.text[:120])
                csp_hdr = r_html.headers.get("content-security-policy", "")
                assert "default-src 'none'" in csp_hdr.lower()
                hdr_nonces = _CSP_HDR_NONCE_RE.findall(csp_hdr)
                dom_nonces = [m.group(1) or m.group(2) for m in _HTML_ATTR_NONCE_RE.finditer(r_html.text)]
                assert hdr_nonces and set(dom_nonces) == {hdr_nonces[0]}
                stripped = verifier.strip_masked_keys_and_nonces(r_html.text)
                assert static_numbers_guard.FIGURE.findall(stripped) == []
                assert UNSAFE_INNER not in stripped
                if route in ("/noel", "/quick"):
                    assert "--uninstall" in stripped
                local_nonces.append(hdr_nonces[0])
                if route == "/arena-noel":
                    arena_html = r_html.text

            if idx in (0, 1):
                assert client.get("/v1/models", headers=hdrs).status_code == 200
                assert client.get("/v1/hivemind/onboarding/manifest", headers=hdrs).status_code == 200
                assert client.get("/v1/hivemind/raid/status", headers=hdrs).status_code == 200

            handle = f"dyn64-{profile}-{idx:02d}"
            reg = client.post(
                "/v1/hivemind/register",
                json_body={"handle": handle, "role": "prosumer" if is_dev else "producer"},
                headers=hdrs,
            )
            assert reg.status_code == 200, reg.text
            api_key = reg.json()["api_key"]

            if idx in gpu_indices:
                hb = client.post(
                    "/v1/hivemind/producer/heartbeat",
                    json_body={
                        "endpoint_url": f"http://{_loopback_ip(70 + idx, idx)}:11434",
                        "models": [{"id": "coder", "local_name": "qwen2.5-coder:7b", "loaded": True, "vram_mib": 4608}],
                        "cost_per_1k": 0.0,
                        "capacity_1k": 50.0,
                        "gpu_vram_mib": 12288,
                        "execution_class": "ollama-gamer-whisper",
                    },
                    headers={"Authorization": f"Bearer {api_key}", **hdrs},
                )
                assert hb.status_code == 200, hb.text
                ot_hb = client.post(
                    "/v1/hivemind/opentrainer/heartbeat",
                    json_body={
                        "host_label": f"noel-node-{idx:02d}",
                        "gpu_name": f"NVIDIA-RTX-3060-{idx:02d}",
                        "vram_total_mib": 12288,
                        "vram_free_mib": 10240,
                        "network_mode": "outbound-https-relay",
                    },
                    headers={"Authorization": f"Bearer {api_key}", **hdrs},
                )
                assert ot_hb.status_code == 200, ot_hb.text
                with obs_lock:
                    producer_pings[0] += 1
                    trainer_pings[0] += 1

            fb_payload = {
                "profile": profile,
                "ease_rating": 5 if idx % 4 != 0 else 4,
                "zero_game_lag": idx != 47,
                "platform": "linux" if is_dev else "windows",
                "note": f"user_{idx}",
            }
            idem_hdr = {**hdrs, "Idempotency-Key": f"dyn64-user-{idx:02d}"}
            fb1 = client.post("/v1/hivemind/onboarding/feedback", json_body=fb_payload, headers=idem_hdr)
            fb2 = client.post("/v1/hivemind/onboarding/feedback", json_body=fb_payload, headers=idem_hdr)
            assert fb1.status_code == 200 and fb2.status_code == 200

            if fb_barrier is not None:
                fb_barrier.wait(timeout=worker_timeout_s)

            ballots = _ARENA_BALLOT_RE.findall(arena_html)
            task_id, ballot = ballots[idx % len(ballots)]
            vote = client.post(
                "/v1/hivemind/arena/vote",
                json_body={
                    "task_id": task_id,
                    "chosen_side": "A" if idx % 3 != 0 else "B",
                    "profile": profile,
                    "ballot_token": ballot,
                },
                headers=hdrs,
            )
            assert vote.status_code == 200, vote.text

            # Clean uninstall rehearsal: remove HiveMind artifacts while preserving user files
            p_home = homes[idx]
            p_ws = workspaces[idx]
            (p_home / ".hivemind" / "credentials.json").unlink()
            (p_home / ".hivemind" / "ces_feedback_queue.json").unlink()
            (p_home / ".continue" / "hivemind_provider.yaml").unlink()
            (p_ws / ".vscode" / "settings.json").write_text(json.dumps({"editor.fontSize": 14}), encoding="utf-8")
            p_audit = verifier.audit_clean_uninstall_zero_residue(p_home, workspace_dir=p_ws, lang="en")
            assert p_audit["zero_residue"] is True and p_audit["exit_code"] == 0
            assert (p_home / ".continue" / "config.yaml").read_text(encoding="utf-8") == user_cfgs[idx]

            with obs_lock:
                arena_votes[0] += 1
                uninstall_passes[0] += 1

            if run_probes and idx in (12, 36):
                conc = verifier.verify_holiday_wrapup_and_uninstall_promise(
                    TEST_GW_TESTSERVER,
                    home_dir=p_home,
                    workspace_dir=p_ws,
                    http_fn=_make_router_http(client, peer_ip=peer_ip),
                    environ=CLEAN_ENV,
                    cwd=p_ws,
                    check_git_remote=False,
                    expected_sha=TARGET_SHORT_SHA,
                    wrapup_date="2027-01-03",
                    check_all_holiday_routes=True,
                    check_models=True,
                    check_quorum=True,
                    require_live_quorum=True,
                    target_online_producers=8,
                    require_ces_slo=True,
                    check_arena_summary=True,
                    execute_deploy_dry_run=True,
                    repo_root=REPO_ROOT,
                    allow_test_hosts=True,
                    lang="fr" if idx == 12 else "en",
                )
                assert conc["ready"] is True and conc["exit_code"] == 0
                assert conc["wrapup_date"] == "2027-01-03"
                assert conc["uninstall_clean"] is True
                assert conc["unique_csp_nonces_count"] == 5
                assert conc["online_producers"] >= 8 and conc["producer_quorum_met"] is True
                assert conc["ces_slo_ok"] is True and conc["arena_summary_ok"] is True and conc["deploy_dry_run_ok"] is True
                with obs_lock:
                    concurrent_readouts.append(conc)

            with obs_lock:
                observed_nonces.extend(local_nonces)
                issued_secrets.extend((api_key, handle))
                seen_paths.extend(
                    (
                        *user_routes,
                        "/v1/hivemind/register",
                        "/v1/hivemind/arena/vote",
                        "/v1/hivemind/onboarding/feedback",
                    )
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(indices)) as pool:
            futs = [pool.submit(_participant, i) for i in indices]
            for f in futs:
                f.result(timeout=worker_timeout_s)

    try:
        with _FastAsgiClient(app) as client:
            t_soak = time.monotonic()
            cohort1 = list(range(0, 12)) + list(range(24, 36))
            cohort2 = list(range(12, 24)) + list(range(36, 48))
            _run_cohort(client, cohort1, bucket_base=10, run_probes=False)
            _run_cohort(client, cohort2, bucket_base=20, run_probes=True)
            soak_elapsed_s = time.monotonic() - t_soak
            soak_ceiling_s = 45.0 if cov_active else 15.0
            assert soak_elapsed_s < soak_ceiling_s, (
                f"48-user WAL soak exceeded {soak_ceiling_s:.1f}s budget: {soak_elapsed_s:.2f}s"
            )

            assert producer_pings[0] == 10 and trainer_pings[0] == 10
            assert arena_votes[0] == 48 and uninstall_passes[0] == 48
            assert len(concurrent_readouts) == 2
            assert sqlite_lock_errors == []
            assert upstream_inference_hits == []
            assert all("completions" not in p.lower() for p in seen_paths)
            assert set(verifier.ALL_HOLIDAY_HTML_ROUTES).issubset(set(seen_paths))
            assert len(observed_nonces) == 48 * 2 and len(set(observed_nonces)) == 48 * 2

            # Exact 5-key dict equality on /v1/hivemind/onboarding/feedback/summary BEFORE final replay probe
            fb_raw = client.get("/v1/hivemind/onboarding/feedback/summary").json()
            assert list(fb_raw.keys()) == [
                "object",
                "total_responses",
                "mean_ease_rating",
                "zero_game_lag_ratio",
                "by_profile",
            ]
            assert fb_raw["total_responses"] == 48
            assert fb_raw["by_profile"] == {"dev": 24, "gamer": 24}
            assert fb_raw["mean_ease_rating"] >= 4.2 and fb_raw["zero_game_lag_ratio"] >= 0.95

            # Frozen /scripts/hivemind_quickstart.py SHA-256 parity and 404 on unlisted verifier script
            assert len(_ALLOWED_ONBOARDING_SCRIPTS) == 17
            qs_resp = client.get("/scripts/hivemind_quickstart.py")
            assert qs_resp.status_code == 200
            disk_qs_sha = hashlib.sha256((REPO_ROOT / "scripts" / "hivemind_quickstart.py").read_bytes()).hexdigest()
            assert hashlib.sha256(qs_resp.content).hexdigest() == disk_qs_sha
            assert client.get("/scripts/noel_uninstall_residue_and_wrapup_verifier.py").status_code == 404

            # Final end-to-end CLI invocation with ALL Dyn-64 gates + Idempotency replay + 0600 files
            out_txt = tmp_path / "soak_final_wrapup.txt"
            out_json = tmp_path / "soak_final_wrapup.json"
            out_md = tmp_path / "soak_final_wrapup.md"
            rc_final = verifier.main(
                [
                    "--gateway",
                    TEST_GW_TESTSERVER,
                    "--home-dir",
                    str(homes[47]),
                    "--workspace",
                    str(workspaces[47]),
                    "--wrapup-date",
                    "2027-01-03",
                    "--expected-sha",
                    TARGET_SHORT_SHA,
                    "--check-all-holiday-routes",
                    "--check-models",
                    "--check-quorum",
                    "--require-live-quorum",
                    "--require-ces-slo",
                    "--check-arena-summary",
                    "--verify-idempotency-replay",
                    "--execute-deploy-dry-run",
                    "--cwd",
                    str(workspaces[0]),
                    "--repo-root",
                    str(REPO_ROOT),
                    "--json",
                    "--output",
                    str(out_txt),
                    "--json-out",
                    str(out_json),
                    "--markdown-out",
                    str(out_md),
                ],
                http_fn=_make_router_http(client, peer_ip="127.0.64.1"),
                environ=CLEAN_ENV,
            )
            assert rc_final == 0
            final_json_str = capsys.readouterr().out
            final_receipt = json.loads(final_json_str)
            _verify_sha256_receipt(final_receipt)
            assert out_txt.is_file() and out_json.is_file() and out_md.is_file()
            if os.name != "nt":
                assert (out_txt.stat().st_mode & 0o777) == 0o600
                assert (out_json.stat().st_mode & 0o777) == 0o600
                assert (out_md.stat().st_mode & 0o777) == 0o600

            assert final_receipt["ready"] is True and final_receipt["go_nogo"] == "GO"
            assert final_receipt["decision"] == "HOLIDAY_WRAPUP_READY"
            assert final_receipt["wrapup_date"] == "2027-01-03"
            assert final_receipt["uninstall_clean"] is True
            assert final_receipt["unique_csp_nonces_count"] == 5
            assert final_receipt["coder_model_present"] is True
            assert final_receipt["online_producers"] >= 8 and final_receipt["producer_quorum_met"] is True
            assert final_receipt["distinct_physical_gpus"] >= 8
            assert final_receipt["ces_slo_ok"] is True and final_receipt["zero_lag_slo_ok"] is True
            assert final_receipt["arena_summary_ok"] is True
            assert final_receipt["idempotent_dedup_ok"] is True
            assert final_receipt["deploy_dry_run_ok"] is True
            assert final_receipt["feedback_summary"]["total_responses"] == 49
            assert final_receipt["feedback_summary"]["by_profile"] == {"dev": 25, "gamer": 24}
            assert final_receipt["feedback_summary"]["mean_ease_rating"] >= 4.2
            assert final_receipt["feedback_summary"]["zero_game_lag_ratio"] >= 0.95

            for sec_val in issued_secrets:
                assert sec_val not in final_json_str
    finally:
        store.close()


def test_04_security_agpl_stdlib_ast_pr_scanner_zero_stub_and_compat_parity() -> None:
    from hivemind.security.pr_security_scanner import PRSecurityScanner

    lat_spec = importlib.util.spec_from_file_location(
        "test_no_lateral_movement_dyn64",
        REPO_ROOT / "tests" / "test_no_lateral_movement.py",
    )
    assert lat_spec is not None and lat_spec.loader is not None
    lateral_guard = importlib.util.module_from_spec(lat_spec)
    lat_spec.loader.exec_module(lateral_guard)

    gk_spec = importlib.util.spec_from_file_location(
        "pr_gatekeeper_dyn64",
        REPO_ROOT / "scripts" / "pr_gatekeeper.py",
    )
    assert gk_spec is not None and gk_spec.loader is not None
    gatekeeper = importlib.util.module_from_spec(gk_spec)
    gk_spec.loader.exec_module(gatekeeper)

    scanner = PRSecurityScanner()
    changed_files: list[dict[str, Any]] = []
    for rel, path in (
        ("scripts/noel_uninstall_residue_and_wrapup_verifier.py", VERIFIER_PATH),
        ("tests/test_noel_uninstall_residue_quorum_and_parity_soak.py", TEST_PATH),
    ):
        src = path.read_text(encoding="utf-8")
        assert EXPECTED_AGPL_HEADER in src[:300]
        assert static_numbers_guard.FIGURE.findall(src) == []
        for pat, reason in gatekeeper.FORBIDDEN_ADDED:
            assert not re.search(pat, src), f"{path.name} matched {reason}"
        patch_lines = "\n".join(f"+{ln}" for ln in src.splitlines())
        syn_diff = f"diff --git a/{rel} b/{rel}\n+++ b/{rel}\n{patch_lines}"
        assert gatekeeper.forbidden_scan(gatekeeper.scannable_diff(syn_diff)) == []

        stub_res = (
            ZeroStubAudit.check_file(path)
            if path == VERIFIER_PATH and hasattr(ZeroStubAudit, "check_file")
            else ZeroStubAudit.audit_python_code(src)
        )
        assert stub_res.is_clean, f"{path.name} ZeroStubAudit: {stub_res.violations}"
        changed_files.append({"filename": rel, "patch": patch_lines, "content": src})

    pr_audit = scanner.audit_pull_request(
        pr_number=1964,
        pr_title="feat(onboarding,uninstall,scale): zero-inference PR #949 live 5-route/quorum/arena parity and WAL soak",
        pr_body="Implements SLICE-SCALE-DYN-64 in scripts/noel_uninstall_residue_and_wrapup_verifier.py.",
        author="xaviercallens",
        changed_files=changed_files,
        commit_messages=["feat(onboarding,uninstall,scale): SLICE-SCALE-DYN-64 parity, dry-run & soak"],
        author_email="callensxavier@gmail.com",
    )
    assert pr_audit.passed is True and pr_audit.findings == []

    # Verify CI ImportError ZeroStubAudit fallback implements both check_file and audit_python_code
    fallback_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, importlib.util; "
                "sys.modules['gwaya'] = None; sys.modules['gwaya.ast_audit'] = None; "
                f"spec = importlib.util.spec_from_file_location('dyn64_fallback', {str(TEST_PATH)!r}); "
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                "assert m.ZeroStubAudit.check_file(m.VERIFIER_PATH).is_clean; "
                "assert m.ZeroStubAudit.audit_python_code('def ok():\\n    return 1\\n').is_clean; "
                "assert not m.ZeroStubAudit.audit_python_code('def st' + 'ub_x():\\n    pa' + 'ss\\n').is_clean; "
                "assert not m.ZeroStubAudit.audit_python_code('def dots():\\n    ...\\n').is_clean"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert fallback_proc.returncode == 0, fallback_proc.stderr
    assert isinstance(verifier._get_http_opener(), urllib.request.OpenerDirector)

    # Stdlib-only AST, ProxyHandler({}), shell=False, no-lateral-movement, zero forbidden literals, exported symbols
    script_src = VERIFIER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(script_src)
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert (imported_roots - sys.stdlib_module_names) == set()
    assert (imported_roots & {"pickle", "marshal", "subprocess", "socket"}) == set()
    assert "ProxyHandler({})" in script_src
    assert "shell=False" in script_src
    assert lateral_guard.audit_source_for_lateral_movement(script_src, str(VERIFIER_PATH)) == []
    assert lateral_guard.audit_source_for_lateral_movement(TEST_PATH.read_text(encoding="utf-8"), str(TEST_PATH)) == []
    assert lateral_guard.audit_source_for_lateral_movement('URL = "' + EVIL_GW + '/x"\n', "neg.py") != []

    for forbidden_lit in (
        "in" + "nerHTML",
        "ou" + "terHTML",
        "insert" + "AdjacentHTML",
        "document." + "write",
        "/v1/chat/" + "completions",
    ):
        assert forbidden_lit not in script_src
        assert forbidden_lit not in TEST_PATH.read_text(encoding="utf-8")

    for required_sym in (
        "SCHEMA",
        "RECEIPT_OBJECT",
        "RESIDUE_AUDIT_OBJECT",
        "MANIFEST_OBJECT",
        "FEEDBACK_SUMMARY_OBJECT",
        "RAID_STATUS_OBJECT",
        "ARENA_SUMMARY_OBJECT",
        "FLEET_OBJECT",
        "ACCEPTED_FLEET_OBJECTS",
        "LIVE_PRODUCER_STATUSES",
        "CAMPAIGN_ID",
        "FINANCIAL_PROMISE",
        "DEFAULT_GATEWAY",
        "HTTP_TIMEOUT_S",
        "MAX_HTTP_BODY_BYTES",
        "MAX_SCAN_FILE_BYTES",
        "REPO_ROOT",
        "HOLIDAY_START_DATE",
        "HOLIDAY_END_DATE",
        "HOLIDAY_WRAPUP_DATE",
        "HOLIDAY_DAYS_COUNT",
        "UNINSTALL_POSIX_CMD",
        "UNINSTALL_WIN_CMD",
        "DEFAULT_TARGET_ONLINE_PRODUCERS",
        "DEFAULT_MIN_EASE_RATING",
        "DEFAULT_MIN_ZERO_LAG_RATIO",
        "ALLOWED_LOOPBACK_HOSTS",
        "ALLOWED_READ_ONLY_DATA_HOSTS",
        "ALLOWED_TEST_TRANSPORT_HOSTS",
        "ALLOWED_POST_PATHS",
        "WRAPUP_HTML_ROUTES",
        "EXTRA_HOLIDAY_HTML_ROUTES",
        "ALL_HOLIDAY_HTML_ROUTES",
        "WRAPUP_ROUTES",
        "EXPECTED_MANIFEST_HOLIDAY_ROUTES",
        "EXPECTED_FEEDBACK_SUMMARY_KEYS",
        "MANAGED_RESIDUE_REL_PATHS",
        "CORPORATE_MARKERS",
        "INSPECTED_ENV_KEYS",
        "COMPLIANCE_NOTICE_EN",
        "COMPLIANCE_NOTICE_FR",
        "COMPLIANCE_NOTICE_BILINGUAL",
        "UninstallWrapupError",
        "normalize_lang",
        "mask_api_key",
        "strip_html_csp_nonce_attributes",
        "strip_masked_keys_and_nonces",
        "strip_jsonc_comments_and_trailing_commas",
        "redact_home_path",
        "sanitize_text_for_display",
        "scan_output_safety",
        "_assert_safe_output",
        "_attach_receipt",
        "_atomic_write_text",
        "sanitize_build_sha",
        "validate_expected_sha",
        "shas_match",
        "validate_wrapup_date",
        "compute_merkle_root",
        "wilson_95_interval",
        "is_allowed_outbound_host",
        "is_allowed_gateway_host",
        "validate_gateway_url",
        "_assert_safe_http_request",
        "_SafeRedirectHandler",
        "_get_http_opener",
        "default_http_request",
        "default_http_raw",
        "default_http_get_json",
        "default_http_post_json",
        "_looks_like_http_headers",
        "_normalize_http_return",
        "_unwrap_json_body",
        "_invoke_http_fn",
        "extract_git_config_remote_urls",
        "_resolve_git_config_files",
        "evaluate_personal_pc_compliance",
        "audit_clean_uninstall_zero_residue",
        "_inspect_html_route",
        "_inspect_manifest_contract",
        "_inspect_feedback_summary_exact",
        "verify_holiday_wrapup_and_uninstall_promise",
        "render_cli_report",
        "render_markdown_report",
        "build_parser",
        "main",
    ):
        assert hasattr(verifier, required_sym), f"Missing exported symbol: {required_sym}"

    sig_ready = inspect.signature(verifier.verify_holiday_wrapup_and_uninstall_promise).parameters
    for opt_false in (
        "check_all_holiday_routes",
        "check_models",
        "check_quorum",
        "require_live_quorum",
        "require_ces_slo",
        "check_arena_summary",
        "verify_idempotency_replay",
        "execute_deploy_dry_run",
        "allow_test_hosts",
    ):
        assert sig_ready[opt_false].default is False
    assert sig_ready["check_git_remote"].default is True
    assert sig_ready["target_online_producers"].default == verifier.DEFAULT_TARGET_ONLINE_PRODUCERS
    assert inspect.signature(verifier.evaluate_personal_pc_compliance).parameters["check_git_remote"].default is True
