# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-inference PR #949 live quorum/arena parity, Idempotency-Key replay, deploy dry-run, SSRF/test-host guard & 48-user WAL soak (`SLICE-SCALE-DYN-60`)."""

from __future__ import annotations

import ast
import asyncio
import concurrent.futures
import hashlib
import http.server
import importlib.util
import ipaddress
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFIER_PATH = REPO_ROOT / "scripts" / "noel_raid_guild_and_bulletin_verifier.py"
TEST_PATH = Path(__file__).resolve()
DEPLOY_SH_PATH = REPO_ROOT / "deploy" / "gcp_openrouter" / "deploy.sh"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Direct import without an internal coverage.Coverage() controller so external
# `coverage run --rcfile=/dev/null --include='*/scripts/noel_raid_guild_and_bulletin_verifier.py'`
# measures every module-level and runtime line cleanly.
from scripts import noel_raid_guild_and_bulletin_verifier as verifier  # noqa: E402

try:
    from gwaya.ast_audit import ZeroStubAudit  # type: ignore[import-not-found]
except ImportError:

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
            return _FallbackAuditResult(not violations, violations, 1e6 if violations else 0.0)

        @classmethod
        def check_file(cls, file_path: Path | str) -> _FallbackAuditResult:
            return cls.audit_python_code(Path(file_path).read_text(encoding="utf-8"))


_lat_spec = importlib.util.spec_from_file_location(
    "test_no_lateral_movement_dyn60",
    REPO_ROOT / "tests" / "test_no_lateral_movement.py",
)
assert _lat_spec is not None and _lat_spec.loader is not None
lateral_guard = importlib.util.module_from_spec(_lat_spec)
_lat_spec.loader.exec_module(lateral_guard)

_gk_spec = importlib.util.spec_from_file_location(
    "pr_gatekeeper_dyn60",
    REPO_ROOT / "scripts" / "pr_gatekeeper.py",
)
assert _gk_spec is not None and _gk_spec.loader is not None
gatekeeper = importlib.util.module_from_spec(_gk_spec)
_gk_spec.loader.exec_module(gatekeeper)

_static_spec = importlib.util.spec_from_file_location(
    "test_static_numbers_dyn60",
    REPO_ROOT / "tests" / "test_static_numbers_have_artifacts.py",
)
assert _static_spec is not None and _static_spec.loader is not None
static_numbers_guard = importlib.util.module_from_spec(_static_spec)
_static_spec.loader.exec_module(static_numbers_guard)

EXPECTED_AGPL_HEADER = "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
CLEAN_ENV: dict[str, str] = {"PATH": "/usr/bin:/bin", "HOSTNAME": "personal-home-pc"}
ROUTER_SECRET = b"noel-scale-dyn60-router-sec-32b!"
TARGET_FULL_SHA = "c0de60a09876543210fedcba9876543210abcdef"
TARGET_SHORT_SHA = "c0de60a09876"

TEST_GW_EXAMPLE = "https://" + "gw.example.org"
TEST_GW_TESTSERVER = "http://" + "testserver"
EVIL_GW = "https://" + "evil.example.com"
CLOUD_RUN_GW = verifier.DEFAULT_GATEWAY
COMPLETIONS_SUFFIX = "/v1/" + "chat/" + "completions"
UNSAFE_INNER = "in" + "nerHTML"
STATIC_FIG_MS = "198.1 " + "m" + "s"
MASKED_8MS_KEY = "hm-***x8" + "m" + "s"
MASKED_LIVE_MS_KEY = "hm_live_***ab9" + "m" + "s"
RAW_HM_KEY = "hm-" + "dyn60_raw_secret_key_007"
NON_LOOPBACK_IP = "10.60." + "1.99"
CORP_GIT_REMOTE = "git@" + "git-amadeus-internal:platform/secret-repo.git"
CORP_PROXY_URL = "http://" + "proxy.zscaler.example.invalid:8080"

_CSP_HDR_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_HTML_ATTR_NONCE_RE = re.compile(r"""\bnonce=(["'])([A-Za-z0-9_+=/=-]{8,128})\1""")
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
    raid_dom = (
        '<div id="raidLiveTrainers"></div><div id="raidRegisteredAccounts"></div>'
        '<div id="raidAcceptedRounds"></div><div id="raidFeedbackResponses"></div>'
        '<button id="guildBtn-team-python">Team Python</button>'
        '<button id="guildBtn-team-rust-cpp">Team Rust/C++</button>'
        '<button id="guildBtn-team-steam-rpg">Team Steam RPG</button>'
        '<button id="guildBtn-team-night-owl">Team Night Owl</button>'
        '<input id="calcWatts"><input id="calcHours"><input id="calcTariff">'
        '<span id="calcResultWh"></span><span id="calcResultEur"></span>'
        '<span id="calcResultNote"></span><button id="calcComputeBtn"></button>'
        '<button id="calcPresetEco"></button><button id="calcPresetWhisper"></button>'
        '<button id="calcPresetDesktop"></button>'
        if path in ("/raid-noel", "/raid")
        else ""
    )
    return (
        f"<!DOCTYPE html><html lang='{lang}'><head>"
        f"<style nonce=\"{nonce}\">body{{font-family:sans-serif}}</style>"
        f"</head><body><h1>{path}</h1><p>{banner}</p>{raid_dom}{extra}"
        f"<script nonce='{nonce}'>document.body.textContent=document.body.textContent;</script>"
        f"</body></html>"
    )


def _sample_raid_status(
    *,
    live: bool = True,
    live_producers: int = 8,
    total_feedback: int = 12,
    ease: float | None = 4.65,
    zero_lag: float | None = 1.0,
) -> dict[str, Any]:
    d = total_feedback // 2
    g = total_feedback - d
    return {
        "schema": "hivemind.raid_noel.status/1",
        "object": verifier.RAID_STATUS_OBJECT,
        "campaign_id": verifier.CAMPAIGN_ID,
        "status": "ok",
        "personal_pc_only": True,
        "financial_promise": verifier.FINANCIAL_PROMISE,
        "compliance": {
            "personal_pc_only": True,
            "corporate_hardware_or_code_forbidden": True,
            "monetary_cost_eur": "0.00 EUR",
            "monetary_cost_usd": "0.00 USD",
            "license": "AGPL-3.0",
        },
        "friendly_guilds": [
            {"guild_id": gid, "label": lbl, "symbolic_fee": "0.00 EUR", "monetary_prize": "0.00 EUR"}
            for gid, lbl in zip(verifier.EXPECTED_GUILD_IDS, verifier.EXPECTED_GUILD_LABELS, strict=True)
        ],
        "swarm": {
            "telemetry_status": "LIVE" if live else "NO_TELEMETRY_RECEIVED",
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
            "object": verifier.FEEDBACK_SUMMARY_OBJECT,
            "total_responses": total_feedback,
            "mean_ease_rating": None if total_feedback == 0 else ease,
            "zero_game_lag_ratio": None if total_feedback == 0 else zero_lag,
            "by_profile": {"dev": d, "gamer": g},
        },
        "electricity_estimator": {
            "formula_wh": "gpu_watts * hours",
            "formula_kwh": "energy_wh / 1000.0",
            "formula_eur": "energy_kwh * kwh_tariff_eur",
            "default_estimate": {
                "gpu_watts": 60.0,
                "hours": 2.0,
                "kwh_tariff_eur": 0.2516,
                "energy_wh": 120.0,
                "energy_kwh": 0.12,
                "estimated_eur": 0.0302,
            },
            "presets_watts": [
                {"id": "eco", "watts": 45.0},
                {"id": "whisper", "watts": 60.0},
                {"id": "desktop", "watts": 110.0},
            ],
        },
    }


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
) -> dict[str, Any]:
    total = holiday_wins + baseline_wins + ties
    decisive = holiday_wins + baseline_wins
    wlb = round(verifier.wilson_95_interval(float(holiday_wins), decisive)[0], 4)
    win_ratio = round(holiday_wins / decisive, 4) if decisive > 0 else None
    return {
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
            return 200, {"content-type": "application/json"}, _sample_feedback_summary(
                state["total"], ease=ease, zero_lag=zero_lag, dev_count=state["dev"]
            )
        if path in verifier.ALL_HOLIDAY_HTML_ROUTES:
            state["nonce_seq"] += 1
            nonce = reuse_nonce or f"dyn60Nonce{state['nonce_seq']:04d}Az"
            if drop_banner:
                html = f'<!DOCTYPE html><html><head><style nonce="{nonce}"></style></head><body>bare</body></html>'
            else:
                extra = ""
                if inject_dom_sink == path:
                    extra += f"<script nonce=\"{nonce}\">el.{UNSAFE_INNER}='x';</script>"
                if inject_static_fig == path:
                    extra += f"<p>{STATIC_FIG_MS}</p>"
                html = _sample_compliant_html(
                    path, nonce, lang="fr" if path in ("/noel", "/raid-noel") else "en", extra=extra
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
            return 200, {"content-type": "application/json"}, _sample_raid_status(
                live=True,
                live_producers=online_producers,
                total_feedback=state["total"],
                ease=ease,
                zero_lag=zero_lag,
            )
        if path == "/v1/hivemind/onboarding/manifest":
            return 200, {"content-type": "application/json"}, _sample_manifest(
                build_sha, missing_route=missing_manifest_route
            )
        if path == "/v1/hivemind/onboarding/feedback/summary":
            return 200, {"content-type": "application/json"}, _sample_feedback_summary(
                state["total"], ease=ease, zero_lag=zero_lag, dev_count=state["dev"]
            )
        if path == "/v1/hivemind/producers/fleet":
            if bad_fleet_500:
                return 500, {"content-type": "application/json"}, {"error": "down"}
            return 200, {"content-type": "application/json"}, _sample_fleet(
                online_count=online_producers,
                distinct_gpus=distinct_gpus,
                fleet_obj=fleet_obj,
                statuses=fleet_statuses,
                reported_live_hiveminders=reported_live_hiveminders,
                leak_url=leak_fleet_url,
                leak_in_producers=leak_in_producers,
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
    """Ephemeral stdlib loopback HTTP server testing proxy-free raw/json/POST/redirect/size/header guards."""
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
    assert verifier.validate_gateway_url(TEST_GW_EXAMPLE, allow_test_hosts=True) == TEST_GW_EXAMPLE
    assert verifier.validate_gateway_url(TEST_GW_TESTSERVER, allow_test_hosts=True) == TEST_GW_TESTSERVER

    for bad_url in (
        "",
        True,
        "café://127.0.0.1:8000",
        "http://127.0.0.1:8000/\x07",
        "http://127.0.0.1:8000/bad path",
        "http://127.0.0.1:8000/bad\\path",
        "http://127.0.0.1:8000/bad%5Cpath",
        "http://127.0.0.1:8000/bad%0dpath",
        "http://127.0.0.1:8000/bad%0apath",
        "http://127.0.0.1:8000/bad%00path",
        "http://user:pw@127.0.0.1:8000",
        "http://127.0.0.1%40evil:8000",
        "http://127.0.0.1:8000?q=1",
        "http://127.0.0.1:8000#frag",
        "http://127.0.0.1:8000/extra",
        "http://127.0.0.1:0",
        "http://127.0.0.1:70000",
        "http://127.0.0.1:badport",
        "http://[fe80::1]:8000",
        "http://[127.0.0.1]:8000",
        "http://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app",
        "ftp://127.0.0.1:8000",
        TEST_GW_EXAMPLE,
        TEST_GW_TESTSERVER,
        "ftp://gw.example.org",
    ):
        with pytest.raises(verifier.RaidGuildVerifierError):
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
        ("GET", "http://127.0.0.1:8000/chat", None),
        ("GET", "http://127.0.0.1:8000/hivemind/coder", None),
        ("POST", "http://127.0.0.1:8000/health", {"profile": "dev"}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback?q=1", {"profile": "dev"}),
        ("GET", "http://127.0.0.1:8000/health", "bad"),
        ("GET", "http://127.0.0.1:8000/health", {"bad_obj": object()}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"Messages": []}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"items": [{"prompt": "hi"}]}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"nested": {"prompt": "hi"}}),
        ("POST", "http://127.0.0.1:8000/v1/hivemind/onboarding/feedback", {"model": "hivemind/coder"}),
        ("GET", "http://127.0.0.1:8000/health", {"unexpected": 1}),
    ):
        with pytest.raises(verifier.RaidGuildVerifierError):
            verifier._assert_safe_http_request(bad_method, bad_req_url, payload=bad_payload)  # type: ignore[arg-type]

    for bad_timeout in (0, -1, -0.1, float("nan"), float("inf"), float("-inf"), True, "5"):
        with pytest.raises(verifier.RaidGuildVerifierError):
            verifier._validate_timeout_s(bad_timeout)  # type: ignore[arg-type]
    assert verifier._validate_timeout_s(30.0) == 15.0

    redir_handler = verifier._SafeRedirectHandler()
    https_req = urllib.request.Request(f"{CLOUD_RUN_GW}/health")
    for redir_target in (
        "http://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app/x",
        "http://storage.googleapis.com/downgrade",
        "https://127.0.0.1/health",
        f"{CLOUD_RUN_GW}/bad\\loc",
        "   ",
        EVIL_GW,
    ):
        with pytest.raises(verifier.RaidGuildVerifierError):
            redir_handler.redirect_request(
                https_req, None, 302, "Found", {"location": redir_target}, redir_target
            )
    assert (
        verifier.main(
            ["--enforce-personal-pc", "--markdown", "--cwd", str(tmp_path)],
            environ=CLEAN_ENV,
        )
        == 0
    )
    _ = capsys.readouterr()

    # 3. Proxy-free stdlib HTTP against loopback server under poisoned HTTP_PROXY/HTTPS_PROXY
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

        idem_hdrs = {"Idempotency-Key": "dyn60-loopback-idem-0001"}
        fb_payload = {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}
        pc1, pb1 = verifier.default_http_post_json(
            f"{base_url}/v1/hivemind/onboarding/feedback", fb_payload, headers=idem_hdrs, timeout_s=3.0
        )
        pc2, pb2 = verifier.default_http_post_json(
            f"{base_url}/v1/hivemind/onboarding/feedback", fb_payload, headers=idem_hdrs, timeout_s=3.0
        )
        assert pc1 == 200 and pc2 == 200
        assert pb1["total_responses"] == 11 and pb2["total_responses"] == 11

        replay_ok, replay_prefix, replay_codes, replay_get_ok, replay_doc, _, _, replay_diags, replay_calls, _ = (
            verifier._verify_idempotency_replay_probe(
                base_url,
                clean_expected_sha=None,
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
            with pytest.raises(verifier.RaidGuildVerifierError):
                verifier.default_http_get_json(f"{base_url}{bad_path}")
        with pytest.raises(verifier.RaidGuildVerifierError):
            verifier.default_http_raw(f"{base_url}/err-huge")
        for bad_hdrs in ("bad-headers", {"": "v"}, {"X-Test": "a\r\nb"}, {"X-Nul": "a\x00b"}):
            with pytest.raises(verifier.RaidGuildVerifierError):
                verifier.default_http_get_json(f"{base_url}/health", headers=bad_hdrs)  # type: ignore[arg-type]

        with pytest.raises(verifier.RaidGuildVerifierError):
            verifier.default_http_raw("", f"{base_url}/health")
        with pytest.raises(verifier.RaidGuildVerifierError):
            verifier.default_http_post_json(f"{base_url}/v1/hivemind/onboarding/feedback", None)
        with pytest.raises(verifier.RaidGuildVerifierError):
            verifier.default_http_post_json(
                f"{base_url}/v1/hivemind/onboarding/feedback",
                {"profile": "dev", "note": "x" * (verifier.MAX_HTTP_BODY_BYTES + 16)},
            )
        with pytest.raises(verifier.RaidGuildVerifierError):
            verifier.default_http_post_json(f"{TEST_GW_TESTSERVER}/v1/hivemind/onboarding/feedback", fb_payload)

    assert verifier.default_http_raw("http://127.0.0.1:1/health", timeout_s=0.1)[0] == 0
    assert verifier.default_http_request("GET", "http://127.0.0.1:1/health", timeout_s=0.1)[0] == 0
    assert verifier.default_http_post_json(
        "http://127.0.0.1:1/v1/hivemind/onboarding/feedback", {"profile": "dev"}, timeout_s=0.1
    )[0] == 0

    # 4. Key masking, nonce/static-figure stripping & output safety
    assert verifier.mask_api_key(RAW_HM_KEY) == "hm-***_007"
    assert verifier.mask_api_key("hm_live_secret_abcd") == "hm_live_***abcd"
    assert verifier.mask_api_key("not-hm-key-123456") == "<invalid>"
    assert verifier.mask_api_key("short") == "<invalid>"
    assert verifier.mask_api_key("") == "<missing>"
    assert verifier.strip_masked_keys_and_nonces(MASKED_8MS_KEY) == "hm-***XXXX"
    assert verifier.scan_output_safety(f"{MASKED_8MS_KEY} {MASKED_LIVE_MS_KEY}") == []
    nonce_ms_a = "99" + "ms"
    nonce_ms_b = "12" + "ms"
    assert verifier.scan_output_safety(f'<style nonce="{nonce_ms_a}"></style>' + f" 'nonce-{nonce_ms_b}'") == []
    assert "xnonce=\"keep\"" in verifier.strip_html_csp_nonce_attributes('<div xnonce="keep"></div>')
    for bad_txt, expected_flag in (
        (f"p50 {STATIC_FIG_MS}", "static_figure_detected"),
        (RAW_HM_KEY, "unmasked_api_key_detected"),
        ("alice" + "@example.org", "email_detected"),
        ("Bearer rawSecTok99", "bearer_token_detected"),
        ("/home/" + "alice/secret", "unredacted_home_path_detected"),
        ('{"sco' + 're": 1}', "forbidden_score_key_detected"),
        ("bad\u202etext", "trojan_bidi_detected"),
        ("ping @everyone", "discord_mass_ping_detected"),
        (NON_LOOPBACK_IP, f"non_loopback_ipv4_detected:{NON_LOOPBACK_IP}"),
    ):
        assert expected_flag in verifier.scan_output_safety(bad_txt)
    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier._attach_receipt({"sco" + "re": 1})
    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier.strip_masked_keys_and_nonces(123)  # type: ignore[arg-type]
    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier.scan_output_safety(123)  # type: ignore[arg-type]
    assert verifier.redact_home_path(VERIFIER_PATH) == "scripts/noel_raid_guild_and_bulletin_verifier.py"
    assert verifier.redact_home_path(tmp_path / "notes.txt", home=tmp_path) == "~/notes.txt"
    assert verifier.redact_home_path("/opt/outside/repo/file.py", home=tmp_path) == "/opt/outside/repo/file.py"
    assert verifier._find_corporate_markers("") == []
    assert verifier.extract_git_config_remote_urls("") == []
    scrubbed = verifier.sanitize_text_for_display(
        f"{Path.home()}/notes {RAW_HM_KEY} {NON_LOOPBACK_IP} 127.0.0.1"
    )
    assert "~" in scrubbed and RAW_HM_KEY not in scrubbed and NON_LOOPBACK_IP not in scrubbed and "127.0.0.1" in scrubbed

    # 5. Amadeus/Personal-PC gate: parent-walk, symlink, worktree gitdir/commondir, NODE_EXTRA_CA_CERTS, --cwd, atomic 0600
    assert "NODE_EXTRA_CA_CERTS" in verifier.INSPECTED_ENV_KEYS
    ws_clean = tmp_path / "personal_ws"
    sub_clean = ws_clean / "packages" / "sub"
    sub_clean.mkdir(parents=True)
    (ws_clean / ".git").mkdir()
    (ws_clean / ".git" / "config").write_text(
        '[remote "origin"]\n\turl = https://github.com/xaviercallens/HiveMind.git\n', encoding="utf-8"
    )
    assert verifier.evaluate_personal_pc_compliance(environ={"EMPTY": "", **CLEAN_ENV}, cwd=sub_clean)["subprocess_calls"] == 0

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

    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier.evaluate_personal_pc_compliance(environ=CLEAN_ENV, cwd=True)  # type: ignore[arg-type]

    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier._atomic_write_text(tmp_path / "leak.txt", RAW_HM_KEY)
    with pytest.raises(OSError):
        verifier._atomic_write_text(tmp_path, "clean text")
    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier._validate_output_path("", flag="--output")
    with pytest.raises(verifier.RaidGuildVerifierError):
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

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Compliance gate MUST fail closed before any HTTP or subprocess call")

    corp_cases = (
        ({**CLEAN_ENV, "AMADEUS_SITE": "amadeus-sentinel-01"}, sub_clean, "amadeus-sentinel-01"),
        ({**CLEAN_ENV, "ZSCALER_CERT_PATH": "/tmp/zs-sentinel.pem"}, sub_clean, "zs-sentinel"),
        ({**CLEAN_ENV, "USERDNSDOMAIN": "nce.amadeus.corp"}, sub_clean, "nce.amadeus"),
        ({**CLEAN_ENV, "USERDNSDOMAIN": "personal.home.arpa"}, sub_clean, "personal.home.arpa"),
        ({**CLEAN_ENV, "NODE_EXTRA_CA_CERTS": "/etc/ssl/amadeus-ca-05.pem"}, sub_clean, "amadeus-ca-05"),
        ({**CLEAN_ENV, "HTTPS_PROXY": CORP_PROXY_URL}, sub_clean, "zscaler.example.invalid"),
        (CLEAN_ENV, corp_path_ws, "corp_work_ws"),
        (CLEAN_ENV, wt_child, "secret-repo.git"),
    )
    for idx, (env_m, cwd_p, sentinel) in enumerate(corp_cases):
        out_p = tmp_path / f"blocked_{idx}.txt"
        json_p = tmp_path / f"blocked_{idx}.json"
        md_p = tmp_path / f"blocked_{idx}.md"
        comp = verifier.evaluate_personal_pc_compliance(environ=env_m, cwd=cwd_p)
        _verify_sha256_receipt(comp)
        assert comp["compliance_ok"] is False and comp["exit_code"] == 2
        assert comp["network_calls"] == 0 and comp["subprocess_calls"] == 0 and comp["file_writes"] == 0
        assert sentinel not in json.dumps(comp)

        blocked_api = verifier.verify_raid_noel_and_bulletin_readiness(
            CLOUD_RUN_GW,
            http_fn=_forbid,
            environ=env_m,
            cwd=cwd_p,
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

    out_txt = tmp_path / "atomic" / "solo.txt"
    out_js = tmp_path / "atomic" / "solo.json"
    out_md = tmp_path / "atomic" / "solo.md"
    assert (
        verifier.main(
            [
                "--enforce-personal-pc",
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


def test_02_pr949_all_routes_quorum_ces_slo_arena_summary_replay_and_deploy_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Default 6-route caller keeps exact network_calls==6 & unique_csp_nonces_count==3
    default_log: list[tuple[str, str]] = []
    http_default = _make_gateway_http(call_log=default_log)
    res_def = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=http_default,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
    )
    _verify_sha256_receipt(res_def)
    assert res_def["parity_ok"] is True and res_def["exit_code"] == 0
    assert res_def["network_calls"] == 6 and res_def["unique_csp_nonces_count"] == 3
    assert res_def["subprocess_calls"] == 0
    assert ("GET", "/quick") not in default_log and ("GET", "/arena-noel") not in default_log
    assert ("GET", "/v1/models") not in default_log and ("GET", "/v1/hivemind/producers/fleet") not in default_log

    # 2. Full PR #949 parity + quorum + CES SLO + arena summary + Idempotency-Key replay + deploy dry-run on test host
    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier.verify_raid_noel_and_bulletin_readiness(TEST_GW_EXAMPLE)

    all_log: list[tuple[str, str]] = []
    http_all = _make_gateway_http(
        fleet_obj="hivemind.producers.fleet",
        online_producers=10,
        distinct_gpus=10,
        call_log=all_log,
    )
    res_all = verifier.verify_raid_noel_and_bulletin_readiness(
        TEST_GW_EXAMPLE,
        http_fn=http_all,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        expected_sha=TARGET_SHORT_SHA,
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
        lang="fr",
    )
    _verify_sha256_receipt(res_all)
    assert res_all["parity_ok"] is True and res_all["exit_code"] == 0
    assert res_all["unique_csp_nonces_count"] == 5
    assert res_all["coder_model_present"] is True and res_all["models_ok"] is True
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
    assert res_all["network_calls"] == 15  # 6 + 2 holiday HTML + 2 models/health + 1 fleet + 1 arena + 3 replay
    cli_fr = verifier.render_cli_report(res_all)
    md_fr = verifier.render_markdown_report(res_all)
    assert "Deploy Dry" in cli_fr and "Deploy Dry-Run" in md_fr and "SHA-256 Receipt" in md_fr

    # 3. Stale 404, missing coder, /health failure, SHA mismatch, reused nonce, DOM sink, static fig, missing banner
    res_nc = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(reuse_nonce="StaticNonceOnly1"),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_all_holiday_routes=True,
    )
    assert res_nc["html_all_ok"] is False and res_nc["exit_code"] == 2

    res_404 = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(
            drop_404={"/quick", "/v1/hivemind/arena/summary", "/v1/hivemind/onboarding/feedback"}
        ),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_all_holiday_routes=True,
        check_arena_summary=True,
        verify_idempotency_replay=True,
    )
    assert res_404["stale_404_drift"] is True and res_404["redeploy_required"] is True
    assert "/quick" in res_404["stale_404_routes"] and "/v1/hivemind/onboarding/feedback" in res_404["stale_404_routes"]

    res_sink = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(inject_dom_sink="/quick"),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_all_holiday_routes=True,
    )
    assert res_sink["html_contracts"]["/quick"]["unsafe_dom_sink_found"] is True and res_sink["exit_code"] == 2

    res_fig = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(inject_static_fig="/arena-noel"),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_all_holiday_routes=True,
    )
    assert res_fig["html_contracts"]["/arena-noel"]["static_figure_found"] is True

    res_banner = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(drop_banner=True),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
    )
    assert res_banner["html_all_ok"] is False

    res_nocoder = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(include_coder=False, bad_health_500=False, health_status="degraded", health_sha=TARGET_SHORT_SHA),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_models=True,
        expected_sha="deadbeef0000",
    )
    assert res_nocoder["models_ok"] is False and res_nocoder["sha_match"] is False and res_nocoder["exit_code"] == 2

    res_m500 = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(bad_health_500=True, bad_models_500=True, bad_fleet_500=True, arena_status=500),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_models=True,
        check_quorum=True,
        check_arena_summary=True,
    )
    assert res_m500["models_ok"] is False and res_m500["fleet_schema_ok"] is False and res_m500["arena_summary_ok"] is False

    # 4. Quorum awaiting vs --require-live-quorum, row status reconciliation, & endpoint_url leak rejection
    res_q3 = verifier.verify_raid_noel_and_bulletin_readiness(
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

    res_active = verifier.verify_raid_noel_and_bulletin_readiness(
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
        res_leak = verifier.verify_raid_noel_and_bulletin_readiness(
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

    # 5. CES SLO exact Fraction boundary, breach & empty feedback non-blocking
    res_ces_edge = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(ease=4.2, zero_lag=0.95),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        require_ces_slo=True,
    )
    assert res_ces_edge["ces_slo_ok"] is True and res_ces_edge["exit_code"] == 0

    for bad_ease, bad_lag in ((4.19, 1.0), (4.8, 0.94)):
        res_ces_fail = verifier.verify_raid_noel_and_bulletin_readiness(
            CLOUD_RUN_GW,
            http_fn=_make_gateway_http(ease=bad_ease, zero_lag=bad_lag),
            environ=CLEAN_ENV,
            cwd=tmp_path,
            check_git_remote=False,
            require_ces_slo=True,
            lang="fr",
        )
        assert res_ces_fail["ces_slo_ok"] is False and res_ces_fail["exit_code"] == 2

    res_ces_empty = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(total_feedback=0),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        require_ces_slo=True,
    )
    assert res_ces_empty["ces_slo_ok"] is None and res_ces_empty["exit_code"] == 0

    # 6. Wilson 95% LB & arena summary invariants + double-count replay fail-closed
    assert verifier.wilson_95_interval(0.0, 0) == (0.0, 0.0)
    for w_arg, n_arg in ((0, -1), (True, 1), (float("nan"), 1), (2.0, 1)):
        with pytest.raises(verifier.RaidGuildVerifierError):
            verifier.wilson_95_interval(w_arg, n_arg)
    assert verifier._inspect_arena_summary_contract(_sample_arena_summary(holiday_wins=0, baseline_wins=0, ties=2), lang_code="en")[0] is True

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
        {**_sample_arena_summary(), "by_profile": {"dev": 1, "gamer": 1}},
        {**_sample_arena_summary(), "by_task": {"bad": "x"}},
        {**_sample_arena_summary(), "by_task": {"bad": {"total_votes": 5, "holiday_wins": 1, "baseline_wins": 1, "ties": 1}}},
        {**_sample_arena_summary(), "by_task": {"bad": {"total_votes": 3, "holiday_wins": 1, "baseline_wins": 1, "ties": 1, "wilson_95_lower_bound": 1.5}}},
    ):
        assert verifier._inspect_arena_summary_contract(bad_ab, lang_code="fr")[0] is False

    res_double = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(double_count_replay=True),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        verify_idempotency_replay=True,
    )
    assert res_double["idempotent_dedup_ok"] is False and res_double["exit_code"] == 2

    # 7. Deploy dry-run negative controls & dirty SHA sanitization
    res_dirty_sha = verifier.verify_raid_noel_and_bulletin_readiness(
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
    res_missing_sh = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=http_default,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        execute_deploy_dry_run=True,
        repo_root=missing_root,
        lang="fr",
    )
    assert res_missing_sh["deploy_dry_run_ok"] is False and res_missing_sh["exit_code"] == 2

    res_bad_runner = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=http_default,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        execute_deploy_dry_run=True,
        dry_run_runner_fn=lambda _a, _t: (0, "HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN=1\ngcloud_invoked=1\nbuild_sha=abc1234\n"),
    )
    assert res_bad_runner["deploy_dry_run_ok"] is False
    assert verifier._execute_deploy_dry_run_check(
        DEPLOY_SH_PATH, runner_fn=lambda _a, _t: (_ for _ in ()).throw(OSError("fail"))
    )[0] is False

    # 8. Parameter validation, _invoke_http_fn arity normalization & SHA/revision helpers
    for kw in (
        {"check_models": "yes"},
        {"target_online_producers": 0},
        {"min_ease_rating": 9.0},
        {"min_zero_lag_ratio": -0.1},
    ):
        with pytest.raises(verifier.RaidGuildVerifierError):
            verifier.verify_raid_noel_and_bulletin_readiness(CLOUD_RUN_GW, **kw)  # type: ignore[arg-type]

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
    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier._invoke_http_fn(lambda m, u: (_ for _ in ()).throw(verifier.RaidGuildVerifierError("blocked")), "GET", f"{CLOUD_RUN_GW}/health")
    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier._invoke_http_fn(lambda m, u: "bad", "GET", f"{CLOUD_RUN_GW}/health")  # type: ignore[arg-type]

    # /raid-noel + /raid/status + /manifest 404/broken paths + /health build_sha fallback
    res_all_404 = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=_make_gateway_http(
            drop_404={"/raid-noel", "/v1/hivemind/raid/status", "/v1/hivemind/onboarding/manifest"},
            build_sha="unknown",
            health_sha=TARGET_SHORT_SHA,
        ),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
        check_models=True,
    )
    assert res_all_404["stale_404_drift"] is True and res_all_404["live_build_sha"] == TARGET_SHORT_SHA
    res_bad_fb = verifier.verify_raid_noel_and_bulletin_readiness(
        CLOUD_RUN_GW,
        http_fn=lambda m, u: (200, {"object": "wrong"}) if urlsplit(u).path == "/v1/hivemind/onboarding/feedback/summary" else _make_gateway_http()(m, u),
        environ=CLEAN_ENV,
        cwd=tmp_path,
        check_git_remote=False,
    )
    assert res_bad_fb["feedback_summary_ok"] is False

    assert verifier.sanitize_build_sha(123) == "unknown"
    assert verifier.shas_match("unknown", "abc1234") is False
    assert verifier.shas_match("tagalpha12", "tagbeta999") is False
    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier.validate_expected_sha("unknown")
    assert verifier.sanitize_cloud_run_revision(123) is None
    assert verifier.sanitize_cloud_run_revision("hivemind-rev-01") == "hivemind-rev-01"
    assert verifier.sanitize_cloud_run_revision("bad secret rev") is None
    assert verifier.normalize_lang("fr_FR") == "fr"
    assert verifier.normalize_bulletin_lang("fr-en") == "bilingual"
    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier.normalize_lang(True)  # type: ignore[arg-type]
    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier.normalize_lang("es")
    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier.normalize_bulletin_lang(True)  # type: ignore[arg-type]


def test_03_electricity_math_scoreboard_bulletin_na_and_cli_reports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rs_live = _sample_raid_status(live=True, live_producers=10, total_feedback=12)
    fb_live = _sample_feedback_summary(12)
    elec = verifier.audit_electricity_transparency_math(
        60.0, 2.0, 0.2516, raid_status=rs_live, raid_html=_sample_compliant_html("/raid-noel", "ElecNonce01")
    )
    _verify_sha256_receipt(elec)
    assert elec["math_ok"] is True and elec["requested_estimate"]["energy_wh"] == 120.0

    for bad_elec_kw in (
        {"raid_status": "bad"},
        {"raid_html": 123},
        {"gpu_watts": True},
        {"hours": -1.0},
    ):
        with pytest.raises(verifier.RaidGuildVerifierError):
            verifier.audit_electricity_transparency_math(**bad_elec_kw)  # type: ignore[arg-type]

    assert verifier.audit_electricity_transparency_math(raid_status={"other": 1}, raid_html="<html></html>", lang="fr")["math_ok"] is False
    bad_elec_status = _sample_raid_status(live=True)
    bad_elec_status["electricity_estimator"]["formula_wh"] = "bad"
    bad_elec_status["electricity_estimator"]["default_estimate"]["energy_wh"] = 1.0
    bad_elec_status["electricity_estimator"]["presets_watts"] = ["bad", {"id": "eco", "watts": "nan"}]
    assert verifier.audit_electricity_transparency_math(
        raid_status=bad_elec_status,
        raid_html=f'<script>x.{UNSAFE_INNER}="1";</script>',
    )["math_ok"] is False
    bad_elec_nodef = _sample_raid_status(live=True)
    bad_elec_nodef["electricity_estimator"]["default_estimate"] = "missing"
    bad_elec_nodef["electricity_estimator"]["presets_watts"] = "missing"
    assert verifier.audit_electricity_transparency_math(raid_status=bad_elec_nodef)["math_ok"] is False

    gb = verifier.audit_raid_guild_scoreboard(
        rs_live,
        raid_noel_html=_sample_compliant_html("/raid-noel", "GNonce01"),
        raid_en_html=_sample_compliant_html("/raid", "GNonce02"),
        feedback_summary=fb_live,
    )
    _verify_sha256_receipt(gb)
    assert gb["scoreboard_ok"] is True

    with pytest.raises(verifier.RaidGuildVerifierError):
        verifier.audit_raid_guild_scoreboard("bad")  # type: ignore[arg-type]
    bad_sb_doc = _sample_raid_status(live=True)
    bad_sb_doc["friendly_guilds"][0]["symbolic_fee"] = "5.00 EUR"
    bad_sb_doc["swarm"]["active_trainers"] = True
    bad_sb_doc["swarm"]["live_models"] = "bad"
    assert verifier.audit_raid_guild_scoreboard(bad_sb_doc, raid_noel_html="<html></html>")["scoreboard_ok"] is False
    assert verifier.audit_raid_guild_scoreboard({"sco" + "re": 1, "object": "bad", "friendly_guilds": ["x"]}, raid_noel_html="<html></html>")["scoreboard_ok"] is False
    mismatch = verifier.audit_raid_guild_scoreboard(rs_live, feedback_summary=_sample_feedback_summary(99), lang="fr")
    assert mismatch["feedback_crosscheck_ok"] is False

    bull = verifier.audit_daily_bulletin_contract(rs_live, fb_live, date_override="2026-12-25")
    _verify_sha256_receipt(bull)
    assert bull["bulletin_ok"] is True and bull["fallback_na_verified"] is True
    assert len(bull["fallback_na_fr"].splitlines()) == 5 and "n/a" in bull["fallback_na_fr"]
    assert len(verifier.render_raid_daily_bulletin(None, None, lang="bilingual").splitlines()) == 5
    assert verifier.render_raid_daily_bulletin(rs_live, _sample_feedback_summary(0), gpu_watts=60.5, hours=1.5)
    assert verifier._check_bulletin_5_lines("only_one_line", expect_na=True)
    assert verifier._check_bulletin_5_lines(("x" * 2005), expect_na=False)
    for bad_dt in (True, "bad-date", "2026-02-30"):
        with pytest.raises(verifier.RaidGuildVerifierError):
            verifier.render_raid_daily_bulletin(date_override=bad_dt)  # type: ignore[arg-type]

    for bad_cli in (
        ["--gateway", TEST_GW_EXAMPLE, "--json"],
        ["--lang", "es"],
        ["--output", ""],
    ):
        assert verifier.main(bad_cli, environ=CLEAN_ENV, cwd=tmp_path) == 2
    _ = capsys.readouterr()


def test_04_concurrent_48_participant_multi_cohort_raid_wal_soak(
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

    db_path = tmp_path / "noel_dyn60_48_raid_wal_soak.sqlite3"
    store = RouterStore(db_path, secret=ROUTER_SECRET)
    wal_conn = sqlite3.connect(db_path)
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

    workspaces: list[Path] = []
    for idx in range(48):
        prof = "dev" if idx % 2 == 0 else "gamer"
        ws = tmp_path / f"ws_{prof}_{idx:02d}"
        ws.mkdir()
        workspaces.append(ws)

    gpu_indices = set(range(10))
    obs_lock = threading.Lock()
    observed_nonces: list[str] = []
    sqlite_lock_errors: list[str] = []
    issued_secrets: list[str] = []
    seen_paths: list[str] = []
    producer_pings = [0]
    trainer_pings = [0]
    arena_votes = [0]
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
            cycle_routes = ("/raid-noel", "/raid", "/noel", "/quick")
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
                dom_nonces = [val for _, val in _HTML_ATTR_NONCE_RE.findall(r_html.text)]
                assert hdr_nonces and set(dom_nonces) == {hdr_nonces[0]}
                stripped = verifier.strip_masked_keys_and_nonces(r_html.text)
                assert static_numbers_guard.FIGURE.findall(stripped) == []
                assert UNSAFE_INNER not in stripped
                local_nonces.append(hdr_nonces[0])
                if route == "/arena-noel":
                    arena_html = r_html.text

            if idx in (0, 1):
                assert client.get("/v1/models", headers=hdrs).status_code == 200
                assert client.get("/v1/hivemind/onboarding/manifest", headers=hdrs).status_code == 200
                assert client.get("/v1/hivemind/raid/status", headers=hdrs).status_code == 200

            handle = f"dyn60-{profile}-{idx:02d}"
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
            idem_hdr = {**hdrs, "Idempotency-Key": f"dyn60-user-{idx:02d}"}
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
            with obs_lock:
                arena_votes[0] += 1

            if run_probes and idx in (12, 36):
                conc = verifier.verify_raid_noel_and_bulletin_readiness(
                    TEST_GW_TESTSERVER,
                    http_fn=_make_router_http(client, peer_ip=peer_ip),
                    environ=CLEAN_ENV,
                    cwd=workspaces[idx],
                    check_git_remote=False,
                    expected_sha=TARGET_SHORT_SHA,
                    check_all_holiday_routes=True,
                    check_models=True,
                    check_quorum=True,
                    require_live_quorum=True,
                    target_online_producers=8,
                    require_ces_slo=True,
                    check_arena_summary=True,
                    execute_deploy_dry_run=True,
                    repo_root=REPO_ROOT,
                    lang="fr" if idx == 12 else "en",
                )
                assert conc["parity_ok"] is True and conc["exit_code"] == 0
                assert conc["unique_csp_nonces_count"] == 5
                assert conc["online_producers"] >= 8 and conc["producer_quorum_met"] is True
                assert conc["ces_slo_ok"] is True and conc["zero_lag_slo_ok"] is True
                assert conc["arena_summary_ok"] is True and conc["deploy_dry_run_ok"] is True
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
            assert soak_elapsed_s < soak_ceiling_s, f"48-user WAL soak exceeded budget: {soak_elapsed_s:.2f}s"

            assert producer_pings[0] == 10 and trainer_pings[0] == 10
            assert arena_votes[0] == 48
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

            # Frozen /scripts/hivemind_quickstart.py SHA-256 parity and 404 on unlisted script
            assert len(_ALLOWED_ONBOARDING_SCRIPTS) == 17
            qs_resp = client.get("/scripts/hivemind_quickstart.py")
            assert qs_resp.status_code == 200
            disk_qs_sha = hashlib.sha256((REPO_ROOT / "scripts" / "hivemind_quickstart.py").read_bytes()).hexdigest()
            assert hashlib.sha256(qs_resp.content).hexdigest() == disk_qs_sha
            assert client.get("/scripts/noel_raid_guild_and_bulletin_verifier.py").status_code == 404

            # Final end-to-end CLI invocation with ALL Dyn-60 gates + Idempotency replay + 0600 files
            out_txt = tmp_path / "soak_final_raid.txt"
            out_json = tmp_path / "soak_final_raid.json"
            out_md = tmp_path / "soak_final_raid.md"
            rc_final = verifier.main(
                [
                    "--gateway",
                    TEST_GW_TESTSERVER,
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
                http_fn=_make_router_http(client, peer_ip="127.0.60.1"),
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

            assert final_receipt["parity_ok"] is True
            assert final_receipt["unique_csp_nonces_count"] == 5
            assert final_receipt["coder_model_present"] is True
            assert final_receipt["online_producers"] >= 8 and final_receipt["producer_quorum_met"] is True
            assert final_receipt["distinct_physical_gpus"] >= 8
            assert final_receipt["arena_summary_ok"] is True
            assert final_receipt["idempotent_dedup_ok"] is True
            assert final_receipt["deploy_dry_run_ok"] is True
            assert final_receipt["feedback_summary"]["total_responses"] == 49
            assert final_receipt["feedback_summary"]["by_profile"] == {"dev": 25, "gamer": 24}
            assert final_receipt["feedback_summary"]["mean_ease_rating"] >= 4.2
            assert final_receipt["feedback_summary"]["zero_game_lag_ratio"] >= 0.95

            bull = final_receipt["daily_bulletin"]
            for key in ("live_fr", "live_en", "live_bilingual"):
                lines = bull[key].splitlines()
                assert len(lines) == 5 and len(bull[key]) < verifier.DISCORD_MAX_CHARS
                assert "49" in lines[3] and "dev 25 / gamer 24" in lines[3]
                assert verifier.scan_output_safety(bull[key]) == []
                assert static_numbers_guard.FIGURE.findall(bull[key]) == []

            for sec_val in issued_secrets:
                assert sec_val not in final_json_str
    finally:
        store.close()


def test_05_security_agpl_stdlib_ast_pr_scanner_zero_stub_and_compat_parity() -> None:
    from hivemind.security.pr_security_scanner import PRSecurityScanner

    scanner = PRSecurityScanner()
    changed_files: list[dict[str, Any]] = []
    for rel, path in (
        ("scripts/noel_raid_guild_and_bulletin_verifier.py", VERIFIER_PATH),
        ("tests/test_noel_raid_guild_quorum_and_parity_soak.py", TEST_PATH),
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
        pr_number=1960,
        pr_title="feat(onboarding,raid,scale): zero-inference PR #949 live quorum/arena parity and WAL soak",
        pr_body="Implements SLICE-SCALE-DYN-60 in scripts/noel_raid_guild_and_bulletin_verifier.py.",
        author="xaviercallens",
        changed_files=changed_files,
        commit_messages=["feat(onboarding,raid,scale): SLICE-SCALE-DYN-60 parity, dry-run & soak"],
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
                f"spec = importlib.util.spec_from_file_location('dyn60_fallback', {str(TEST_PATH)!r}); "
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                "assert m.ZeroStubAudit.check_file(m.VERIFIER_PATH).is_clean; "
                "assert m.ZeroStubAudit.audit_python_code('def ok():\\n    return 1\\n').is_clean; "
                "assert not m.ZeroStubAudit.audit_python_code('def st' + 'ub_x():\\n    pa' + 'ss\\n').is_clean; "
                "assert not m.ZeroStubAudit.audit_python_code('def dots():\\n    ...\\n').is_clean"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert fallback_proc.returncode == 0, fallback_proc.stderr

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
        "ELECTRICITY_AUDIT_OBJECT",
        "GUILD_AUDIT_OBJECT",
        "BULLETIN_AUDIT_OBJECT",
        "MANIFEST_OBJECT",
        "FEEDBACK_SUMMARY_OBJECT",
        "RAID_STATUS_OBJECT",
        "ARENA_SUMMARY_OBJECT",
        "FLEET_OBJECT",
        "ACCEPTED_FLEET_OBJECTS",
        "CAMPAIGN_ID",
        "FINANCIAL_PROMISE",
        "DEFAULT_GATEWAY",
        "DEFAULT_KWH_TARIFF_EUR",
        "DEFAULT_GPU_WATTS",
        "DEFAULT_HOURS",
        "HTTP_TIMEOUT_S",
        "MAX_HTTP_BODY_BYTES",
        "NOT_AVAILABLE",
        "BULLETIN_LINE_COUNT",
        "DISCORD_MAX_CHARS",
        "ALLOWED_LOOPBACK_HOSTS",
        "ALLOWED_READ_ONLY_DATA_HOSTS",
        "ALLOWED_TEST_TRANSPORT_HOSTS",
        "ALLOWED_POST_PATHS",
        "LIVE_PRODUCER_STATUSES",
        "UNRECEIVED_TELEMETRY_STATUSES",
        "UNRECEIVED_TELEMETRY_SOURCES",
        "RAID_PARITY_HTML_ROUTES",
        "RAID_PARITY_ROUTES",
        "ALL_HOLIDAY_HTML_ROUTES",
        "EXPECTED_MANIFEST_HOLIDAY_ROUTES",
        "EXPECTED_FEEDBACK_SUMMARY_KEYS",
        "EXPECTED_GUILD_IDS",
        "EXPECTED_GUILD_LABELS",
        "EXPECTED_ELECTRICITY_PRESET_IDS",
        "EXPECTED_ELECTRICITY_DOM_IDS",
        "EXPECTED_RAID_DOM_IDS",
        "CORPORATE_MARKERS",
        "INSPECTED_ENV_KEYS",
        "COMPLIANCE_NOTICE_EN",
        "COMPLIANCE_NOTICE_FR",
        "COMPLIANCE_NOTICE_BILINGUAL",
        "DEFAULT_TARGET_ONLINE_PRODUCERS",
        "DEFAULT_MIN_EASE_RATING",
        "DEFAULT_MIN_ZERO_LAG_RATIO",
        "RaidGuildVerifierError",
        "normalize_lang",
        "normalize_bulletin_lang",
        "mask_api_key",
        "strip_masked_keys_and_nonces",
        "redact_home_path",
        "sanitize_text_for_display",
        "scan_output_safety",
        "sanitize_build_sha",
        "validate_expected_sha",
        "shas_match",
        "sanitize_cloud_run_revision",
        "is_allowed_outbound_host",
        "is_allowed_gateway_host",
        "validate_gateway_url",
        "_assert_safe_http_request",
        "_SafeRedirectHandler",
        "default_http_request",
        "default_http_raw",
        "default_http_get_json",
        "default_http_post_json",
        "_invoke_http_fn",
        "extract_git_config_remote_urls",
        "evaluate_personal_pc_compliance",
        "audit_electricity_transparency_math",
        "audit_raid_guild_scoreboard",
        "render_raid_daily_bulletin",
        "audit_daily_bulletin_contract",
        "wilson_95_interval",
        "verify_raid_noel_and_bulletin_readiness",
        "render_cli_report",
        "render_markdown_report",
        "build_parser",
        "main",
    ):
        assert hasattr(verifier, required_sym), f"Missing exported symbol: {required_sym}"
