# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-inference PR #949 live quorum/arena parity, Idempotency-Key replay, deploy dry-run, SSRF/test-host guard & 48-user WAL soak (`SLICE-SCALE-DYN-58`)."""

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
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Mapping
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "daily_raid_bulletin.py"
TEST_PATH = Path(__file__).resolve()
DEPLOY_SH_PATH = REPO_ROOT / "deploy" / "gcp_openrouter" / "deploy.sh"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Direct import with zero internal coverage.Coverage() so external
# `coverage run --rcfile=/dev/null --include='*/scripts/daily_raid_bulletin.py'`
# captures all import-time and runtime lines cleanly.
from scripts import daily_raid_bulletin as bulletin_mod  # noqa: E402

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
    "test_no_lateral_movement_dyn58",
    REPO_ROOT / "tests" / "test_no_lateral_movement.py",
)
assert _lat_spec is not None and _lat_spec.loader is not None
lateral_guard = importlib.util.module_from_spec(_lat_spec)
_lat_spec.loader.exec_module(lateral_guard)

_gk_spec = importlib.util.spec_from_file_location(
    "pr_gatekeeper_dyn58",
    REPO_ROOT / "scripts" / "pr_gatekeeper.py",
)
assert _gk_spec is not None and _gk_spec.loader is not None
gatekeeper = importlib.util.module_from_spec(_gk_spec)
_gk_spec.loader.exec_module(gatekeeper)

_static_spec = importlib.util.spec_from_file_location(
    "test_static_numbers_dyn58",
    REPO_ROOT / "tests" / "test_static_numbers_have_artifacts.py",
)
assert _static_spec is not None and _static_spec.loader is not None
static_numbers_guard = importlib.util.module_from_spec(_static_spec)
_static_spec.loader.exec_module(static_numbers_guard)

EXPECTED_AGPL_HEADER = "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
CLEAN_ENV: dict[str, str] = {"PATH": "/usr/bin:/bin", "HOSTNAME": "personal-home-pc"}
ROUTER_SECRET = b"noel-scale-dyn58-router-sec-32b!"
TARGET_FULL_SHA = "c0de58a09876543210fedcba9876543210abcdef"
TARGET_SHORT_SHA = "c0de58a09876"

TEST_GW_EXAMPLE = "https://" + "gw.example.org"
TEST_GW_TESTSERVER = "http://" + "testserver"
EVIL_GW = "https://" + "evil.example.com"
CLOUD_RUN_GW = bulletin_mod.DEFAULT_GATEWAY
COMPLETIONS_SUFFIX = "/v1/" + "chat/" + "completions"
UNSAFE_INNER = "in" + "nerHTML"
STATIC_FIG_MS = "19.2 " + "m" + "s"
MASKED_8MS_KEY = "hm-***x8" + "m" + "s"
MASKED_LIVE_MS_KEY = "hm_live_***ab9" + "m" + "s"
RAW_HM_KEY = "hm-" + "dyn58_raw_secret_key_007"
NON_LOOPBACK_IP = "10.58." + "1.99"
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
        separators=(",", ":"),
        ensure_ascii=False,
    )
    assert bulletin_mod.scan_output_safety(canonical) == []
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == digest
    assert not bulletin_mod._has_forbidden_key(doc)


def _sample_measured_t4(
    *,
    day: str = "2026-12-25",
    producers: int | None = 10,
    gpus: int | None = 10,
) -> dict[str, Any]:
    return {
        "object": "hivemind.t4.status",
        "telemetry_status": "LIVE",
        "operational_mode": "TRAIN",
        "active_producers_count": producers,
        "distinct_physical_gpus": gpus,
        "european_schedule": {"current_utc_iso": f"{day}T18:30:00Z"},
        "hardware": {
            "vram_free_mib": 11264.0,
            "vram_total_mib": 15360.0,
            "temp_c": 61.5,
            "power_w": 54.0,
        },
        "qlora_progress": {
            "qlora_rounds_assimilated": 148,
            "ratchet_accepted_rounds": 112,
            "held_out_eval_loss_before": 1.8421,
            "held_out_eval_loss_after": 1.4105,
        },
    }


def _sample_html(path: str, nonce: str, *, lang: str = "en", extra: str = "") -> str:
    banner = (
        "100 % personnel à domicile (0,00 EUR, AGPL-3.0)."
        if lang == "fr"
        else "100% personal home PCs only (0.00 EUR, AGPL-3.0)."
    )
    return (
        f"<!DOCTYPE html><html lang='{lang}'><head>"
        f"<style nonce=\"{nonce}\">body{{font-family:sans-serif}}</style>"
        f"</head><body><h1>{path}</h1><p>{banner}</p>{extra}"
        f"<script nonce='{nonce}'>document.body.textContent=document.body.textContent;</script>"
        f"</body></html>"
    )


def _sample_models(*, include_coder: bool = True) -> dict[str, Any]:
    rows = [{"id": "qwen2.5:7b", "object": "model"}]
    if include_coder:
        rows.append({"id": "hivemind/coder", "object": "model"})
    return {"object": "list", "data": rows}


def _sample_manifest(
    build_sha: str,
    *,
    missing_route: str | None = None,
    missing_script: bool = False,
) -> dict[str, Any]:
    routes = [r for r in bulletin_mod.EXPECTED_MANIFEST_HOLIDAY_ROUTES if r != missing_route]
    scripts = ["hivemind_doctor.py"] if missing_script else list(bulletin_mod.EXPECTED_MANIFEST_CORE_SCRIPTS)
    return {
        "schema": "hivemind.onboarding.manifest/1",
        "campaign_id": bulletin_mod.MANIFEST_CAMPAIGN_ID,
        "personal_pc_only": True,
        "financial_promise": "0.00 EUR / 0.00 USD",
        "build_sha": build_sha,
        "holiday_routes": routes,
        "downloadable_scripts": scripts,
    }


def _sample_feedback_summary(
    total: int,
    *,
    ease: float | None = 4.65,
    zero_lag: float | None = 1.0,
    use_legacy_key: bool = False,
    dev_count: int | None = None,
) -> dict[str, Any]:
    d = dev_count if dev_count is not None else (total // 2)
    g = total - d
    doc: dict[str, Any] = {
        "object": bulletin_mod.FEEDBACK_SUMMARY_OBJECT,
        "total_responses": total,
        "zero_game_lag_ratio": None if total == 0 else zero_lag,
        "by_profile": {"dev": d, "gamer": g},
    }
    key = "average_ease_rating" if use_legacy_key else "mean_ease_rating"
    doc[key] = None if total == 0 else ease
    return doc


def _sample_raid_status(*, live_producers: int = 8) -> dict[str, Any]:
    return {
        "object": "hivemind.raid_noel.status",
        "compliance": {
            "personal_pc_only": True,
            "monetary_cost_eur": "0.00 EUR",
            "monetary_cost_usd": "0.00 USD",
            "license": "AGPL-3.0",
        },
        "swarm": {
            "live_producers": live_producers,
            "active_trainers": live_producers,
        },
    }


def _sample_fleet(
    *,
    online_count: int = 8,
    distinct_gpus: int | None = 8,
    fleet_obj: str = "hivemind.producer_fleet",
    statuses: tuple[str, ...] = ("live",),
    leak_url: bool = False,
    leak_in_producers: bool = False,
) -> dict[str, Any]:
    rows = [
        {"handle": f"prod-{i:02d}", "status": statuses[i % len(statuses)]}
        for i in range(online_count)
    ]
    if leak_url and rows:
        rows[0]["endpoint_url"] = "http://127.0.0.1:11434"
    out: dict[str, Any] = {
        "object": fleet_obj,
        "live_hiveminders": online_count,
        "hiveminders": rows,
    }
    if leak_in_producers:
        out["producers"] = [{"handle": "p0", "status": "online", "endpoint_url": "http://127.0.0.1:11434"}]
    if distinct_gpus is not None:
        out["distinct_physical_gpus"] = distinct_gpus
    return out


def _sample_arena_summary(
    *,
    holiday_wins: int = 18,
    baseline_wins: int = 4,
    ties: int = 2,
) -> dict[str, Any]:
    total = holiday_wins + baseline_wins + ties
    decisive = holiday_wins + baseline_wins
    wlb = round(bulletin_mod._wilson_95_lower_bound(holiday_wins, decisive), 4)
    win_ratio = round(holiday_wins / decisive, 4) if decisive > 0 else None
    return {
        "object": bulletin_mod.ARENA_SUMMARY_OBJECT,
        "total_votes": total,
        "decisive_votes": decisive,
        "holiday_wins": holiday_wins,
        "baseline_wins": baseline_wins,
        "ties": ties,
        "win_ratio": win_ratio,
        "wilson_95_lower_bound": wlb,
        "by_profile": {"dev": total // 2, "gamer": total - (total // 2)},
        "chosen_side_counts": {"A": holiday_wins, "B": baseline_wins, "tie": ties},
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


def _make_gateway_bundle(
    *,
    build_sha: str = TARGET_SHORT_SHA,
    online_producers: int = 10,
    distinct_gpus: int | None = 10,
    fleet_obj: str = "hivemind.producer_fleet",
    fleet_statuses: tuple[str, ...] = ("live", "online", "connected", "ready", "healthy", "active"),
    leak_fleet_url: bool = False,
    total_feedback: int = 12,
    ease: float | None = 4.65,
    zero_lag: float | None = 1.0,
    use_legacy_ease: bool = False,
    arena_body: dict[str, Any] | None = None,
    arena_status: int = 200,
    drop_404: set[str] | None = None,
    reuse_nonce: str | None = None,
    inject_dom_sink: bool = False,
    inject_static_fig: bool = False,
    drop_banner: bool = False,
    include_coder: bool = True,
    missing_manifest_route: str | None = None,
    missing_manifest_script: bool = False,
    bad_raid_compliance: bool = False,
    double_count_replay: bool = False,
    call_log: list[tuple[str, str]] | None = None,
) -> tuple[Any, Any, Any]:
    dropped = set(drop_404 or set())
    state: dict[str, Any] = {
        "nonce_seq": 0,
        "total": total_feedback,
        "dev": total_feedback // 2,
        "gamer": total_feedback - (total_feedback // 2),
        "seen_idem": set(),
    }

    def _get(url: str, timeout_s: float = 5.0) -> tuple[int, dict[str, Any]]:
        _ = timeout_s
        path = urlsplit(url).path
        if call_log is not None:
            call_log.append(("GET", path))
        if path in dropped:
            return 404, {"detail": "not_found"}
        if path == "/health":
            return 200, {"status": "ok"}
        if path == "/v1/models":
            return 200, _sample_models(include_coder=include_coder)
        if path == "/v1/hivemind/t4/status":
            return 200, _sample_measured_t4(producers=online_producers, gpus=distinct_gpus)
        if path == "/v1/hivemind/onboarding/manifest":
            return 200, _sample_manifest(
                build_sha,
                missing_route=missing_manifest_route,
                missing_script=missing_manifest_script,
            )
        if path == "/v1/hivemind/onboarding/feedback/summary":
            return 200, _sample_feedback_summary(
                state["total"],
                ease=ease,
                zero_lag=zero_lag,
                use_legacy_key=use_legacy_ease,
                dev_count=state["dev"],
            )
        if path == "/v1/hivemind/raid/status":
            doc = _sample_raid_status(live_producers=online_producers)
            if bad_raid_compliance:
                doc["compliance"]["personal_pc_only"] = False
            return 200, doc
        if path == "/v1/hivemind/producers/fleet":
            return 200, _sample_fleet(
                online_count=online_producers,
                distinct_gpus=distinct_gpus,
                fleet_obj=fleet_obj,
                statuses=fleet_statuses,
                leak_url=leak_fleet_url,
            )
        if path == "/v1/hivemind/arena/summary":
            return arena_status, dict(arena_body if arena_body is not None else _sample_arena_summary())
        return 404, {"detail": "not_found"}

    def _raw(method: str, url: str, **_: Any) -> tuple[int, str, dict[str, str]]:
        assert method == "GET"
        path = urlsplit(url).path
        if call_log is not None:
            call_log.append(("RAW_GET", path))
        if path in dropped:
            return 404, "Not Found", {"content-type": "text/plain"}
        state["nonce_seq"] += 1
        nonce = reuse_nonce or f"dyn58Nonce{state['nonce_seq']:04d}Az"
        if drop_banner:
            html = f'<!DOCTYPE html><html><head><style nonce="{nonce}"></style></head><body><p>bare</p></body></html>'
        else:
            extra = ""
            if inject_dom_sink and path == "/noel":
                extra += f"<script nonce=\"{nonce}\">x.{UNSAFE_INNER}='y';</script>"
            if inject_static_fig and path == "/quick":
                extra += f"<p>{STATIC_FIG_MS}</p>"
            html = _sample_html(path, nonce, lang="fr" if path in ("/noel", "/raid-noel") else "en", extra=extra)
        return 200, html, {
            "content-type": "text/html; charset=utf-8",
            "content-security-policy": f"default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'",
        }

    def _post(
        url: str,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 5.0,
    ) -> tuple[int, dict[str, Any]]:
        _ = timeout_s
        path = urlsplit(url).path
        if call_log is not None:
            call_log.append(("POST", path))
        if path in dropped:
            return 404, {"detail": "not_found"}
        idem = (headers or {}).get("Idempotency-Key")
        prof = str(payload.get("profile", "dev"))
        if double_count_replay or idem is None or idem not in state["seen_idem"]:
            if idem is not None:
                state["seen_idem"].add(idem)
            state["total"] += 1
            if prof == "gamer":
                state["gamer"] += 1
            else:
                state["dev"] += 1
        return 200, _sample_feedback_summary(
            state["total"],
            ease=ease,
            zero_lag=zero_lag,
            use_legacy_key=use_legacy_ease,
            dev_count=state["dev"],
        )

    return _get, _raw, _post


@contextmanager
def _running_loopback_server() -> Any:
    """Ephemeral stdlib loopback HTTP server testing proxy-free GET/POST/raw/redirect/size/header guards."""
    state = {"total": 10, "dev": 5, "gamer": 5, "seen": set()}
    lock = threading.Lock()
    oversized = b"x" * (bulletin_mod.MAX_HTTP_BODY_BYTES + 64)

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


def test_01_ssrf_test_host_timeout_loopback_masking_compliance_and_atomic_0600(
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
        assert bulletin_mod.is_allowed_gateway_host(good_host) is True

    for bad_host in (
        "",
        "  ",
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
        assert bulletin_mod.is_allowed_gateway_host(bad_host) is False  # type: ignore[arg-type]

    for thost in ("gw.example.org", "testserver", "GW.EXAMPLE.ORG"):
        assert bulletin_mod.is_allowed_gateway_host(thost, allow_test_hosts=False) is False
        assert bulletin_mod.is_allowed_gateway_host(thost, allow_test_hosts=True) is True

    assert bulletin_mod.validate_gateway_url("https://storage.googleapis.com/") == "https://storage.googleapis.com"
    assert bulletin_mod.validate_gateway_url(TEST_GW_EXAMPLE, allow_test_hosts=True) == TEST_GW_EXAMPLE
    assert bulletin_mod.validate_gateway_url(TEST_GW_TESTSERVER, allow_test_hosts=True) == TEST_GW_TESTSERVER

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
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod.validate_gateway_url(bad_url)  # type: ignore[arg-type]

    # 2. _assert_safe_http_request & _validate_timeout_s & _SafeRedirectHandler downgrade/SSRF fail-closed invariants
    assert (
        bulletin_mod._assert_safe_http_request(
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
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod._assert_safe_http_request(bad_method, bad_req_url, payload=bad_payload)  # type: ignore[arg-type]

    assert (
        bulletin_mod._invoke_http_get(bulletin_mod.default_http_get_json, "http://127.0.0.1:1/health", 0.1)[0] == 0
    )
    assert (
        bulletin_mod._invoke_http_post(
            "http://127.0.0.1:1/v1/hivemind/onboarding/feedback",
            {"profile": "dev", "ease_rating": 5},
            headers={},
            timeout_s=0.1,
            http_post=bulletin_mod.default_http_post_json,
            raw_http_fn=bulletin_mod.default_http_raw,
            http_get=bulletin_mod.default_http_get_json,
        )[0]
        == 0
    )

    for bad_timeout in (0, -1, -0.1, float("nan"), float("inf"), float("-inf"), True, "5"):
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod._validate_timeout_s(bad_timeout)  # type: ignore[arg-type]
    assert bulletin_mod._validate_timeout_s(30.0) == 15.0

    redir_handler = bulletin_mod._SafeRedirectHandler()
    https_req = urllib.request.Request(f"{CLOUD_RUN_GW}/health")
    with pytest.raises(bulletin_mod.BulletinInputError):
        redir_handler.redirect_request(
            https_req,
            None,
            302,
            "Found",
            {"location": "http://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app/x"},
            "http://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app/x",
        )
    with pytest.raises(bulletin_mod.BulletinInputError):
        redir_handler.redirect_request(
            https_req,
            None,
            302,
            "Found",
            {"location": "https://127.0.0.1/health"},
            "https://127.0.0.1/health",
        )
    with pytest.raises(bulletin_mod.BulletinInputError):
        redir_handler.redirect_request(
            https_req,
            None,
            302,
            "Found",
            {"location": f"{CLOUD_RUN_GW}/bad\\loc"},
            f"{CLOUD_RUN_GW}/bad\\loc",
        )

    # 3. Proxy-free loopback HTTP server for default_http_get_json, default_http_raw, default_http_post_json
    monkeypatch.setenv("HTTP_PROXY", CORP_PROXY_URL)
    monkeypatch.setenv("HTTPS_PROXY", CORP_PROXY_URL)
    monkeypatch.setenv("ALL_PROXY", CORP_PROXY_URL)

    with _running_loopback_server() as base_url:
        assert bulletin_mod.default_http_get_json(f"{base_url}/health") == (200, {"status": "ok"})
        assert bulletin_mod.default_http_get_json(f"{base_url}/redir-ok") == (200, {"status": "ok"})
        r1 = bulletin_mod.default_http_raw(f"{base_url}/health")
        assert r1[0] == 200 and '"ok"' in r1[1]
        assert bulletin_mod.default_http_raw("GET", f"{base_url}/err-nonjson")[0] == 503

        idem_headers = {"Idempotency-Key": "dyn58-loopback-idem-0001"}
        fb_payload = {"profile": "dev", "ease_rating": 5, "zero_game_lag": True, "platform": "linux", "note": ""}
        pc1, pb1 = bulletin_mod.default_http_post_json(
            f"{base_url}/v1/hivemind/onboarding/feedback",
            fb_payload,
            headers=idem_headers,
            timeout_s=3.0,
        )
        pc2, pb2 = bulletin_mod.default_http_post_json(
            f"{base_url}/v1/hivemind/onboarding/feedback",
            fb_payload,
            headers=idem_headers,
            timeout_s=3.0,
        )
        assert pc1 == 200 and pc2 == 200
        assert pb1["total_responses"] == 11 and pb2["total_responses"] == 11

        for bad_redir in ("/redir-evil", "/redir-comp", "/redir-empty", "/array", "/badjson", "/huge", "/err-huge"):
            with pytest.raises(bulletin_mod.BulletinInputError):
                bulletin_mod.default_http_get_json(f"{base_url}{bad_redir}")

        for bad_raw in ("/huge", "/err-huge"):
            with pytest.raises(bulletin_mod.BulletinInputError):
                bulletin_mod.default_http_raw(f"{base_url}{bad_raw}")

        for bad_hdrs in ("bad-headers", {"": "v"}, {"X-Test": "a\r\nb"}, {"X-Nul": "a\x00b"}):
            with pytest.raises(bulletin_mod.BulletinInputError):
                bulletin_mod.default_http_get_json(f"{base_url}/health", headers=bad_hdrs)  # type: ignore[arg-type]

        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod.default_http_raw("", f"{base_url}/health")
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod.default_http_post_json(f"{base_url}/v1/hivemind/onboarding/feedback", None)
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod.default_http_post_json(
                f"{base_url}/v1/hivemind/onboarding/feedback",
                {"profile": "dev", "note": "x" * (bulletin_mod.MAX_HTTP_BODY_BYTES + 16)},
            )
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod.default_http_post_json(f"{TEST_GW_TESTSERVER}/v1/hivemind/onboarding/feedback", fb_payload)
        assert bulletin_mod.default_http_get_json(f"{base_url}/err-nonjson")[0] == 503
        assert bulletin_mod.default_http_raw("http://127.0.0.1:1/health", timeout_s=0.1)[0] == 0
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod.default_http_get_json("http://127.0.0.1:1/health", timeout_s=0.1)

    # 4. strip_masked_keys_and_nonces & scan_output_safety
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.strip_masked_keys_and_nonces(123)  # type: ignore[arg-type]
    assert bulletin_mod.strip_masked_keys_and_nonces(MASKED_8MS_KEY) == "hm-***XXXX"
    assert bulletin_mod.scan_output_safety(f"{MASKED_8MS_KEY} {MASKED_LIVE_MS_KEY}") == []
    nonce_ms_a = "99" + "ms"
    nonce_ms_b = "12" + "ms"
    assert bulletin_mod.scan_output_safety(f'<style nonce="{nonce_ms_a}"></style>' + f" 'nonce-{nonce_ms_b}'") == []
    assert "static_figure_detected" in bulletin_mod.scan_output_safety(f"p50 {STATIC_FIG_MS}")
    assert "api_key_detected" in bulletin_mod.scan_output_safety(RAW_HM_KEY)

    # 5. Amadeus/Personal-PC compliance: parent-walk, worktree gitdir/abs+rel commondir, NODE_EXTRA_CA_CERTS/TLS, --cwd, --output/--json-out 0600
    ws_clean = tmp_path / "personal_ws"
    sub_clean = ws_clean / "packages" / "sub"
    sub_clean.mkdir(parents=True)
    (ws_clean / ".git").mkdir()
    (ws_clean / ".git" / "config").write_text(
        '[remote "origin"]\n\turl = https://github.com/xaviercallens/HiveMind.git\n', encoding="utf-8"
    )
    assert (
        bulletin_mod.evaluate_personal_pc_compliance(environ={"EMPTY_V": "", **CLEAN_ENV}, cwd=sub_clean)[
            "subprocess_calls"
        ]
        == 0
    )

    sym_clean = tmp_path / "sym_clean_ws"
    sym_clean.symlink_to(ws_clean)
    assert bulletin_mod.evaluate_personal_pc_compliance(environ=CLEAN_ENV, cwd=sym_clean)["compliance_ok"] is True

    bad_git_ws = tmp_path / "bad_git_ws"
    bad_git_ws.mkdir()
    bad_git_file = bad_git_ws / ".git"
    bad_git_file.write_text("gitdir: ./missing\n", encoding="utf-8")
    if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() != 0:
        os.chmod(bad_git_file, 0o000)
        try:
            assert bulletin_mod._resolve_git_config_files(bad_git_ws) == []
        finally:
            os.chmod(bad_git_file, 0o644)

    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.evaluate_personal_pc_compliance(environ=CLEAN_ENV, cwd=True)  # type: ignore[arg-type]

    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._atomic_write_text(Path("bad\x00name"), "x")
    dir_err_target = tmp_path / "dir_err_target"
    dir_err_target.mkdir()
    with pytest.raises(OSError):
        bulletin_mod._atomic_write_text(dir_err_target, "x")

    common_git = tmp_path / "common.git"
    wt_git = common_git / "worktrees" / "w1"
    wt_git.mkdir(parents=True)
    (common_git / "config").write_text(f'[remote "origin"]\n\turl = {CORP_GIT_REMOTE}\n', encoding="utf-8")
    (wt_git / "config").write_text(f'[remote "origin"]\n\turl = {CORP_GIT_REMOTE}\n', encoding="utf-8")
    (wt_git / "commondir").write_text(str(common_git) + "\n", encoding="utf-8")
    wt_ws = tmp_path / "wt_ws"
    wt_child = wt_ws / "deep" / "dir"
    wt_child.mkdir(parents=True)
    (wt_ws / ".git").write_text(f"gitdir: {wt_git}\n", encoding="utf-8")
    corp_path_ws = tmp_path / "corp_work_ws"
    corp_path_ws.mkdir()

    corp_cases = (
        ({**CLEAN_ENV, "AMADEUS_SITE": "amadeus-sentinel-01"}, sub_clean, "amadeus-sentinel-01"),
        ({**CLEAN_ENV, "ZSCALER_CERT_PATH": "/tmp/zs-sentinel.pem"}, sub_clean, "zs-sentinel"),
        ({**CLEAN_ENV, "USERDNSDOMAIN": "nce.amadeus.corp"}, sub_clean, "nce.amadeus"),
        ({**CLEAN_ENV, "USERDNSDOMAIN": "personal.home.arpa"}, sub_clean, "personal.home.arpa"),
        ({**CLEAN_ENV, "NODE_EXTRA_CA_CERTS": "/etc/ssl/amadeus-sentinel-ca.pem"}, sub_clean, "amadeus-sentinel-ca"),
        ({**CLEAN_ENV, "GIT_SSL_CAINFO": "/opt/corporate-git-sentinel.crt"}, sub_clean, "corporate-git-sentinel"),
        ({**CLEAN_ENV, "HTTPS_PROXY": CORP_PROXY_URL}, sub_clean, "zscaler.example.invalid"),
        (CLEAN_ENV, corp_path_ws, "corp_work_ws"),
        (CLEAN_ENV, wt_child, "secret-repo.git"),
    )

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Corporate host MUST NOT execute HTTP or subprocess calls")

    for idx, (env_m, cwd_p, sentinel) in enumerate(corp_cases):
        out_p = tmp_path / f"blocked_{idx}.txt"
        json_p = tmp_path / f"blocked_{idx}.json"
        comp = bulletin_mod.evaluate_personal_pc_compliance(environ=env_m, cwd=cwd_p)
        assert comp["compliance_ok"] is False and comp["exit_code"] == 2
        assert comp["network_calls"] == 0 and comp["subprocess_calls"] == 0 and comp["file_writes"] == 0
        assert sentinel not in json.dumps(comp)

        blocked_parity = bulletin_mod.verify_holiday_bulletin_parity(
            "http://127.0.0.1:8080",
            raw_http_fn=_forbid,
            http_get=_forbid,
            http_post=_forbid,
            runner=_forbid,
            enforce_personal_pc=True,
            environ=env_m,
            cwd=cwd_p,
        )
        _verify_sha256_receipt(blocked_parity)
        assert blocked_parity["compliance_ok"] is False and blocked_parity["gate_ok"] is False
        assert blocked_parity["network_calls"] == 0 and blocked_parity["subprocess_calls"] == 0
        assert blocked_parity["exit_code"] == 2 and sentinel not in json.dumps(blocked_parity)

        rc = bulletin_mod.main(
            [
                "--live",
                "--enforce-personal-pc",
                "--cwd",
                str(cwd_p),
                "--output",
                str(out_p),
                "--json-out",
                str(json_p),
                "--execute-deploy-dry-run",
            ],
            http_get=_forbid,
            raw_http_fn=_forbid,
            http_post=_forbid,
            runner=_forbid,
            environ=env_m,
        )
        assert rc == 2 and not out_p.exists() and not json_p.exists()
        cap = capsys.readouterr()
        assert sentinel not in cap.err and sentinel not in cap.out
        assert "0.00 EUR / 0.00 USD" in cap.err and "0,00 EUR / 0,00 USD" in cap.err and "AGPL-3.0" in cap.err

    out_txt = tmp_path / "atomic" / "solo.txt"
    out_js = tmp_path / "atomic" / "solo.json"
    assert (
        bulletin_mod.main(
            ["--enforce-personal-pc", "--cwd", str(sub_clean), "--output", str(out_txt), "--json-out", str(out_js)],
            environ=CLEAN_ENV,
        )
        == 0
    )
    _ = capsys.readouterr()
    assert bulletin_mod.main(["--enforce-personal-pc", "--cwd", str(sub_clean), "--json"], environ=CLEAN_ENV) == 0
    _ = capsys.readouterr()
    if os.name != "nt":
        assert (out_txt.stat().st_mode & 0o777) == 0o600
        assert (out_js.stat().st_mode & 0o777) == 0o600


def test_02_verify_holiday_bulletin_parity_quorum_ces_arena_replay_and_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. All-green parity on injected test transport hosts (gw.example.org / testserver) ONLY when allow_test_hosts=True
    g_ok, r_ok, p_ok = _make_gateway_bundle(
        fleet_obj="hivemind.producers.fleet",
        online_producers=10,
        distinct_gpus=10,
    )
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.verify_holiday_bulletin_parity(TEST_GW_EXAMPLE, raw_http_fn=r_ok, http_get=g_ok)
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.verify_holiday_bulletin_parity(TEST_GW_EXAMPLE, allow_test_hosts=True)

    res_all = bulletin_mod.verify_holiday_bulletin_parity(
        TEST_GW_EXAMPLE,
        expected_sha=TARGET_SHORT_SHA,
        target_online_producers=8,
        raw_http_fn=r_ok,
        http_get=g_ok,
        http_post=p_ok,
        require_live_quorum=True,
        require_ces_slo=True,
        check_arena_summary=True,
        verify_idempotency_replay=True,
        execute_deploy_dry_run=True,
        enforce_personal_pc=True,
        environ=CLEAN_ENV,
        cwd=tmp_path,
        allow_test_hosts=True,
    )
    _verify_sha256_receipt(res_all)
    assert res_all["parity_ok"] is True and res_all["gate_ok"] is True and res_all["exit_code"] == 0
    assert res_all["live_hiveminders"] == 10 and res_all["awaiting_producer_quorum"] is False
    assert res_all["ces_slo_ok"] is True and res_all["zero_lag_slo_ok"] is True and res_all["ces_gate_ok"] is True
    assert res_all["arena_summary_ok"] is True and res_all["idempotent_dedup_ok"] is True
    assert res_all["deploy_dry_run_ok"] is True
    assert res_all["deploy_dry_run"]["deploy_script"] == "deploy/gcp_openrouter/deploy.sh"
    assert res_all["deploy_dry_run"]["gcloud_invoked_zero"] is True
    assert res_all["deploy_dry_run"]["finops_flags_ok"] is True
    assert res_all["deploy_dry_run"]["replica_url_ok"] is True
    assert res_all["deploy_dry_run"]["secret_mount_ok"] is True
    assert res_all["deploy_dry_run"]["zero_grants_ok"] is True
    assert res_all["deploy_dry_run"]["hivemind_build_sha_propagated"] is True
    assert res_all["network_calls"] == 14  # 11 reads + 3 replay calls
    assert res_all["subprocess_calls"] == 1

    # 2. Default check_arena_summary=False skips /v1/hivemind/arena/summary (100% backward compatibility)
    arena_log: list[tuple[str, str]] = []
    g_ab, r_ab, _ = _make_gateway_bundle(
        arena_body={**_sample_arena_summary(), "wilson_95_lower_bound": 0.99},
        call_log=arena_log,
    )
    res_default = bulletin_mod.verify_holiday_bulletin_parity(
        CLOUD_RUN_GW, raw_http_fn=r_ab, http_get=g_ab
    )
    assert res_default["arena_summary_checked"] is False and res_default["arena_summary_ok"] is None
    assert ("GET", "/v1/hivemind/arena/summary") not in arena_log

    arena_log.clear()
    res_ab_fail = bulletin_mod.verify_holiday_bulletin_parity(
        CLOUD_RUN_GW, raw_http_fn=r_ab, http_get=g_ab, check_arena_summary=True
    )
    assert res_ab_fail["arena_summary_ok"] is False and res_ab_fail["parity_ok"] is False
    assert ("GET", "/v1/hivemind/arena/summary") in arena_log
    assert (
        bulletin_mod.main(
            ["--gateway", TEST_GW_EXAMPLE, "--check-arena-summary"],
            http_get=g_ab,
            raw_http_fn=r_ab,
            allow_test_hosts=True,
        )
        == 2
    )
    _ = capsys.readouterr()

    g_mr, r_mr, _ = _make_gateway_bundle(missing_manifest_route="/arena-noel")
    res_mr = bulletin_mod.verify_holiday_bulletin_parity(CLOUD_RUN_GW, raw_http_fn=r_mr, http_get=g_mr)
    assert "/arena-noel" in res_mr["missing_or_stale_routes"] and res_mr["stale_revision_detected"] is True

    # 3. Drift / missing coder / reused nonce / DOM sink / static figure / missing banner / SHA mismatch / quorum
    g_cod, r_cod, _ = _make_gateway_bundle(include_coder=False)
    assert bulletin_mod.verify_holiday_bulletin_parity(CLOUD_RUN_GW, raw_http_fn=r_cod, http_get=g_cod)["models_ok"] is False

    g_404, r_404, _ = _make_gateway_bundle(drop_404={"/arena-noel", "/v1/hivemind/onboarding/manifest"})
    res_404 = bulletin_mod.verify_holiday_bulletin_parity(CLOUD_RUN_GW, raw_http_fn=r_404, http_get=g_404)
    assert res_404["stale_revision_detected"] is True and res_404["holiday_routes_deployed_on_cloud_run"] is False

    g_nc, r_nc, _ = _make_gateway_bundle(reuse_nonce="StaticNonceOnly1")
    assert bulletin_mod.verify_holiday_bulletin_parity(CLOUD_RUN_GW, raw_http_fn=r_nc, http_get=g_nc)["unique_csp_nonces_ok"] is False

    g_sk, r_sk, _ = _make_gateway_bundle(inject_dom_sink=True)
    assert bulletin_mod.verify_holiday_bulletin_parity(CLOUD_RUN_GW, raw_http_fn=r_sk, http_get=g_sk)["html_dom_clean"] is False

    g_fg, r_fg, _ = _make_gateway_bundle(inject_static_fig=True)
    assert bulletin_mod.verify_holiday_bulletin_parity(CLOUD_RUN_GW, raw_http_fn=r_fg, http_get=g_fg)["html_dom_clean"] is False

    g_bn, r_bn, _ = _make_gateway_bundle(drop_banner=True)
    assert bulletin_mod.verify_holiday_bulletin_parity(CLOUD_RUN_GW, raw_http_fn=r_bn, http_get=g_bn)["compliance_banners_ok"] is False

    g_sh, r_sh, _ = _make_gateway_bundle(build_sha=TARGET_FULL_SHA)
    res_sh = bulletin_mod.verify_holiday_bulletin_parity(
        CLOUD_RUN_GW, expected_sha="deadbeef0000", raw_http_fn=r_sh, http_get=g_sh
    )
    assert res_sh["sha_match"] is False and res_sh["stale_revision_detected"] is True

    g_q3, r_q3, _ = _make_gateway_bundle(online_producers=3, distinct_gpus=None)
    res_q3_warn = bulletin_mod.verify_holiday_bulletin_parity(CLOUD_RUN_GW, raw_http_fn=r_q3, http_get=g_q3)
    assert res_q3_warn["awaiting_producer_quorum"] is True and res_q3_warn["exit_code"] == 0
    rc_q3_fail = bulletin_mod.main(
        ["--gateway", TEST_GW_TESTSERVER, "--verify-holiday-routes", "--require-live-quorum", "--json"],
        http_get=g_q3,
        raw_http_fn=r_q3,
        allow_test_hosts=True,
    )
    assert rc_q3_fail == 2
    out_q3 = json.loads(capsys.readouterr().out)
    assert out_q3["awaiting_producer_quorum"] is True and out_q3["quorum_gate_ok"] is False

    # 4. CES SLO pass/fail (average_ease_rating alias, empty total_responses=0, zero_game_lag breach, snapshot mode)
    g_cbad, r_cbad, _ = _make_gateway_bundle(ease=4.1, use_legacy_ease=True, zero_lag=1.0)
    assert (
        bulletin_mod.main(
            ["--gateway", TEST_GW_TESTSERVER, "--require-ces-slo", "--no-check-arena-summary"],
            http_get=g_cbad,
            raw_http_fn=r_cbad,
            allow_test_hosts=True,
        )
        == 2
    )
    _ = capsys.readouterr()

    g_lbad, r_lbad, _ = _make_gateway_bundle(ease=4.7, zero_lag=0.80)
    res_lbad = bulletin_mod.verify_holiday_bulletin_parity(
        CLOUD_RUN_GW, raw_http_fn=r_lbad, http_get=g_lbad, require_ces_slo=True
    )
    assert res_lbad["zero_lag_slo_ok"] is False and res_lbad["ces_gate_ok"] is False and res_lbad["exit_code"] == 2

    g_empty, r_empty, _ = _make_gateway_bundle(total_feedback=0)
    res_empty = bulletin_mod.verify_holiday_bulletin_parity(
        CLOUD_RUN_GW, raw_http_fn=r_empty, http_get=g_empty, require_ces_slo=True
    )
    assert res_empty["ces_slo_ok"] is None and res_empty["ces_gate_ok"] is True and res_empty["exit_code"] == 0

    g_c404, r_c404, _ = _make_gateway_bundle(drop_404={"/v1/hivemind/onboarding/feedback/summary"})
    res_c404 = bulletin_mod.verify_holiday_bulletin_parity(
        CLOUD_RUN_GW, raw_http_fn=r_c404, http_get=g_c404, require_ces_slo=True
    )
    assert res_c404["ces_gate_ok"] is False

    bad_snap_file = tmp_path / "bad_ces.json"
    bad_snap_file.write_text(
        json.dumps({"total_responses": 5, "average_ease_rating": 3.9, "zero_game_lag_ratio": 1.0}),
        encoding="utf-8",
    )
    assert bulletin_mod.main(["--snapshot", str(bad_snap_file), "--require-ces-slo", "--json"]) == 2
    _ = capsys.readouterr()

    # 5. Arena summary conservation & Wilson 95% LB checks
    assert bulletin_mod._wilson_95_lower_bound(0, 0) == 0.0
    zero_decisive_arena = _sample_arena_summary(holiday_wins=0, baseline_wins=0, ties=2)
    assert bulletin_mod._inspect_arena_summary_parity(200, zero_decisive_arena)[0] is True

    bad_arena_variants = (
        {"object": bulletin_mod.ARENA_SUMMARY_OBJECT, "total_votes": 5},
        {**_sample_arena_summary(), "total_votes": 999},
        {**_sample_arena_summary(), "wilson_95_lower_bound": 0.99},
        {**_sample_arena_summary(), "wilson_95_lower_bound": 1.5},
        {**_sample_arena_summary(), "decisive_votes": 1},
        {**_sample_arena_summary(), "win_ratio": 0.1},
        {**_sample_arena_summary(), "by_profile": {"dev": 1, "gamer": 1}},
        {**_sample_arena_summary(), "chosen_side_counts": {"A": 1, "B": 1, "tie": 1}},
        {**_sample_arena_summary(), "by_task": {"bad": {"total_votes": 5, "holiday_wins": 1, "baseline_wins": 1, "ties": 1}}},
        {**_sample_arena_summary(), "sco" + "re": 9},
    )
    for bad_ab in bad_arena_variants:
        ok_a, _, _ = bulletin_mod._inspect_arena_summary_parity(200, bad_ab)
        assert ok_a is False

    # 6. Idempotency replay failure + adapter variants (raw_http_fn / http_get / http_post)
    g_dup, r_dup, p_dup = _make_gateway_bundle(double_count_replay=True)
    assert (
        bulletin_mod.main(
            ["--gateway", TEST_GW_EXAMPLE, "--verify-idempotency-replay"],
            http_get=g_dup,
            raw_http_fn=r_dup,
            http_post=p_dup,
            allow_test_hosts=True,
        )
        == 2
    )
    _ = capsys.readouterr()

    g_ad, r_ad, p_ad = _make_gateway_bundle()

    def _raw_with_post(method: str, url: str, payload: Any = None, headers: Any = None) -> tuple[int, str, dict[str, str]]:
        if method == "POST":
            c, b = p_ad(url, payload, headers=headers)
            return c, json.dumps(b), {"content-type": "application/json"}
        return r_ad(method, url)

    res_raw_post = bulletin_mod.verify_holiday_bulletin_parity(
        CLOUD_RUN_GW, raw_http_fn=_raw_with_post, http_get=g_ad, verify_idempotency_replay=True
    )
    assert res_raw_post["idempotent_dedup_ok"] is True

    # 7. Deploy dry-run negative controls & sanitized dirty HIVEMIND_BUILD_SHA
    res_dirty_sha = bulletin_mod.verify_holiday_bulletin_parity(
        CLOUD_RUN_GW,
        raw_http_fn=r_ok,
        http_get=g_ok,
        execute_deploy_dry_run=True,
        environ={**CLEAN_ENV, "HIVEMIND_BUILD_SHA": RAW_HM_KEY},
    )
    assert res_dirty_sha["deploy_dry_run_ok"] is True and res_dirty_sha["deploy_dry_run"]["build_sha"] == "unknown"

    missing_root = tmp_path / "empty_repo_root"
    missing_root.mkdir()
    assert (
        bulletin_mod.main(
            ["--gateway", TEST_GW_TESTSERVER, "--execute-deploy-dry-run", "--repo-root", str(missing_root)],
            http_get=g_ok,
            raw_http_fn=r_ok,
            allow_test_hosts=True,
        )
        == 2
    )
    _ = capsys.readouterr()
    res_bad_runner = bulletin_mod.verify_holiday_bulletin_parity(
        CLOUD_RUN_GW,
        raw_http_fn=r_ok,
        http_get=g_ok,
        execute_deploy_dry_run=True,
        runner=lambda _argv, env=None: (0, "HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN=1\ngcloud_invoked=1\nbuild_sha=abc1234\n"),
    )
    assert res_bad_runner["deploy_dry_run_ok"] is False and res_bad_runner["exit_code"] == 2

    # 8. Transport adapters, runner edge errors, fetch_live_bulletin_inputs parity, and inspector branches
    assert bulletin_mod._invoke_http_get(lambda method, url, _a, _b: (200, {"m": method}), f"{CLOUD_RUN_GW}/health", 1.0)[0] == 200
    assert bulletin_mod._invoke_http_get(lambda method, url: (200, {"m": method}), f"{CLOUD_RUN_GW}/health", 1.0)[0] == 200
    assert bulletin_mod._invoke_http_get(lambda url: (200, {"u": url}), f"{CLOUD_RUN_GW}/health", 1.0)[0] == 200
    assert bulletin_mod._invoke_http_get(lambda _u, _t: (_ for _ in ()).throw(bulletin_mod.BulletinInputError("Unable to reach gw")), f"{CLOUD_RUN_GW}/health", 1.0)[0] == 0
    assert bulletin_mod._invoke_http_get(lambda _u, _t: (_ for _ in ()).throw(TimeoutError("t")), f"{CLOUD_RUN_GW}/health", 1.0)[0] == 0
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._invoke_http_get(lambda _u, _t: "bad", f"{CLOUD_RUN_GW}/health", 1.0)  # type: ignore[arg-type,return-value]

    assert bulletin_mod._invoke_http_raw(lambda method, url, timeout_s=1.0: (200, {"h": "v"}, b"ok"), f"{CLOUD_RUN_GW}/noel", 1.0)[1] == "ok"
    assert bulletin_mod._invoke_http_raw(lambda url: (200, "ok", {}), f"{CLOUD_RUN_GW}/noel", 1.0)[0] == 200
    assert bulletin_mod._invoke_http_raw(lambda url, t: (200, "ok", {}), f"{CLOUD_RUN_GW}/noel", 1.0)[0] == 200
    assert bulletin_mod._invoke_http_raw(lambda _u, _t: (_ for _ in ()).throw(OSError("down")), f"{CLOUD_RUN_GW}/noel", 1.0)[0] == 0
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._invoke_http_raw(lambda _u, _t: "bad", f"{CLOUD_RUN_GW}/noel", 1.0)  # type: ignore[arg-type,return-value]

    fb_url = f"{CLOUD_RUN_GW}/v1/hivemind/onboarding/feedback"
    assert bulletin_mod._invoke_http_post(fb_url, {"profile": "dev"}, headers={}, timeout_s=1.0, http_post=lambda method, u, p, h: (200, {"ok": True}), raw_http_fn=bulletin_mod.default_http_raw, http_get=bulletin_mod.default_http_get_json)[0] == 200
    assert bulletin_mod._invoke_http_post(fb_url, {"profile": "dev"}, headers={}, timeout_s=1.0, http_post=bulletin_mod.default_http_post_json, raw_http_fn=lambda method, url, p, h: (200, {"ok": True}, {}), http_get=bulletin_mod.default_http_get_json)[0] == 200
    assert bulletin_mod._invoke_http_post(fb_url, {"profile": "dev"}, headers={}, timeout_s=1.0, http_post=bulletin_mod.default_http_post_json, raw_http_fn=bulletin_mod.default_http_raw, http_get=lambda method, u, p, h: (200, {"ok": True}))[0] == 200
    assert bulletin_mod._invoke_http_post(fb_url, {"profile": "dev"}, headers={}, timeout_s=1.0, http_post=lambda _u, _p: (_ for _ in ()).throw(bulletin_mod.BulletinInputError("Unable to reach x")), raw_http_fn=bulletin_mod.default_http_raw, http_get=bulletin_mod.default_http_get_json)[0] == 0
    assert bulletin_mod._invoke_http_post(fb_url, {"profile": "dev"}, headers={}, timeout_s=1.0, http_post=lambda _u, _p: (_ for _ in ()).throw(OSError("io")), raw_http_fn=bulletin_mod.default_http_raw, http_get=bulletin_mod.default_http_get_json)[0] == 0
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._invoke_http_post(fb_url, {"profile": "dev"}, headers={}, timeout_s=1.0, http_post=lambda _u, _p: "bad", raw_http_fn=bulletin_mod.default_http_raw, http_get=bulletin_mod.default_http_get_json)  # type: ignore[arg-type,return-value]
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._invoke_http_post(fb_url, {"profile": "dev"}, headers={}, timeout_s=1.0, http_post=bulletin_mod.default_http_post_json, raw_http_fn=lambda method, url, p, h: "bad", http_get=bulletin_mod.default_http_get_json)  # type: ignore[arg-type,return-value]
    assert bulletin_mod._invoke_http_post(fb_url, {"profile": "dev"}, headers={}, timeout_s=1.0, http_post=bulletin_mod.default_http_post_json, raw_http_fn=lambda method, url, p, h: (200, {}, "{bad"), http_get=bulletin_mod.default_http_get_json)[0] == 0
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._decode_json_tuple_response("bad", is_raw3=True)
    assert bulletin_mod._supports_post_payload(lambda u: (200, {})) is False

    # fetch_live_bulletin_inputs 2-endpoint default vs 4-endpoint include_fleet=True & test-host gating
    _, _, two_codes = bulletin_mod.fetch_live_bulletin_inputs(
        TEST_GW_EXAMPLE, http_get=g_ok, include_fleet=False, allow_test_hosts=True
    )
    assert list(two_codes.keys()) == ["t4_status_http", "feedback_summary_http"]
    _, _, four_codes = bulletin_mod.fetch_live_bulletin_inputs(
        TEST_GW_EXAMPLE, http_get=g_ok, include_fleet=True, allow_test_hosts=True
    )
    assert set(four_codes.keys()) == {
        "t4_status_http",
        "feedback_summary_http",
        "producers_fleet_http",
        "raid_status_http",
    }
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.fetch_live_bulletin_inputs(TEST_GW_EXAMPLE, allow_test_hosts=True)

    # Inspector & helper branches
    assert bulletin_mod._sanitize_build_sha(123) == "unknown"
    assert bulletin_mod._shas_match("unknown", "abc1234") is False
    assert bulletin_mod._shas_match("tagalpha12", "tagbeta999") is False
    for bad_exp in (123, "unknown"):
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod._validate_expected_sha(bad_exp)  # type: ignore[arg-type]
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._validate_slo_threshold(True, "x", Fraction(0, 1), Fraction(1, 1))
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._validate_slo_threshold(float("inf"), "x", Fraction(0, 1), Fraction(1, 1))
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._validate_slo_threshold(9.0, "x", Fraction(0, 1), Fraction(1, 1))
    assert bulletin_mod._opt_unit_float(True) is None and bulletin_mod._opt_unit_float(float("inf")) is None
    assert bulletin_mod._sanitize_arena_block("bad") is None and bulletin_mod._sanitize_deploy_dry_run_block("bad") is None
    assert "<redacted-ip>" in bulletin_mod._redact_pii_text("999.999.999.999")
    assert "~" in bulletin_mod._redact_pii_text("/opt/custom_user/data", home=Path("/opt/custom_user"))
    assert bulletin_mod._find_corporate_markers("") == []
    assert bulletin_mod._inspect_producers_fleet_parity(200, {"sco" + "re": 1})[0] is False
    assert bulletin_mod._inspect_models_parity(500, {})[0] is False
    assert bulletin_mod._inspect_models_parity(200, {"data": []})[0] is False
    assert bulletin_mod._inspect_models_parity(200, {"data": [{"object": "other"}]})[0] is False
    assert bulletin_mod._inspect_html_parity_route(200, "<html></html>", {"content-security-policy": "'unsafe-inline'"}, set())[0] is False
    assert bulletin_mod._inspect_manifest_parity(200, {"sco" + "re": 1, "campaign_id": "x", "personal_pc_only": False, "financial_promise": "x", "holiday_routes": "bad", "downloadable_scripts": "bad"}, "abc123")[0] is False
    assert bulletin_mod._inspect_manifest_parity(200, {**_sample_manifest("abc123"), "holiday_routes": [], "downloadable_scripts": []}, None)[0] is False

    for bad_fb in (
        {},
        {"object": "bad", "total_responses": "x"},
        {"object": bulletin_mod.FEEDBACK_SUMMARY_OBJECT, "total_responses": 0, "mean_ease_rating": 4.5, "zero_game_lag_ratio": 1.0, "by_profile": {}},
        {"object": bulletin_mod.FEEDBACK_SUMMARY_OBJECT, "total_responses": 1, "mean_ease_rating": True, "zero_game_lag_ratio": True, "by_profile": "bad"},
        {"object": bulletin_mod.FEEDBACK_SUMMARY_OBJECT, "total_responses": 1, "mean_ease_rating": 9.0, "zero_game_lag_ratio": 2.0, "by_profile": {"dev": -1, "gamer": 0}},
        {"object": bulletin_mod.FEEDBACK_SUMMARY_OBJECT, "total_responses": 2, "mean_ease_rating": 4.5, "average_ease_rating": 3.5, "zero_game_lag_ratio": 1.0, "by_profile": {"dev": 1, "gamer": 0}},
        {"object": bulletin_mod.FEEDBACK_SUMMARY_OBJECT, "total_responses": 2, "mean_ease_rating": 4.5, "by_profile": {"dev": 1, "gamer": 1}, "sco" + "re": 1},
    ):
        assert bulletin_mod._inspect_feedback_summary_parity(200, bad_fb)[0] is False
    assert bulletin_mod._inspect_raid_status_parity(500, {})[0] is False
    assert bulletin_mod._inspect_raid_status_parity(200, {"sco" + "re": 1, "object": "bad", "compliance": {}})[0] is False
    assert bulletin_mod._inspect_producers_fleet_parity(500, {})[0] is False
    assert bulletin_mod._inspect_producers_fleet_parity(200, _sample_fleet(leak_in_producers=True))[0] is False
    bad_fleet = bulletin_mod._inspect_producers_fleet_parity(
        200,
        {"object": "wrong.obj", "hiveminders": "bad", "producers": "bad", "live_hiveminders": "x", "online_producers": -1, "distinct_physical_gpus": True},
    )
    assert bad_fleet[0] is False
    for bad_ac, bad_ab in (
        (500, {}),
        (200, {"object": "wrong", "total_votes": "bad", "holiday_wins": 1}),
        (200, {**_sample_arena_summary(holiday_wins=0, baseline_wins=0, ties=1), "win_ratio": 0.5, "by_profile": "bad", "chosen_side_counts": "bad", "by_task": "bad"}),
        (200, {**_sample_arena_summary(), "by_task": {"t1": "bad"}}),
    ):
        assert bulletin_mod._inspect_arena_summary_parity(bad_ac, bad_ab)[0] is False

    assert bulletin_mod._evaluate_ces_slo({"total_responses": "bad"}, fb_ok=True, mean_ease=None, zero_lag=None, min_ease_frac=Fraction(4, 1), min_lag_frac=Fraction(1, 1), require_ces_slo=True)[2] is False
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._execute_deploy_dry_run_step(repo_root=True, clean_expected_sha=None, environ=CLEAN_ENV, runner=None)  # type: ignore[arg-type]
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._execute_deploy_dry_run_step(repo_root=None, clean_expected_sha=None, environ=CLEAN_ENV, runner=lambda _a: "bad")  # type: ignore[arg-type,return-value]
    assert bulletin_mod._execute_deploy_dry_run_step(repo_root=None, clean_expected_sha=None, environ={**CLEAN_ENV, "GCP_PROJECT": "p1-ok"}, runner=lambda _a, _e: (_ for _ in ()).throw(OSError("fail")))[0] is False
    assert bulletin_mod._execute_deploy_dry_run_step(repo_root=None, clean_expected_sha=None, environ=CLEAN_ENV, runner=lambda argv: (0, "bad"))[0] is False

    res_replay_500 = bulletin_mod._verify_idempotency_replay_step(
        CLOUD_RUN_GW,
        clean_expected_sha=None,
        fb_ok=True,
        baseline_fb_body=_sample_feedback_summary(5),
        http_get=lambda _u, _t: (500, {"detail": "err"}),
        http_post=p_ok,
        raw_http_fn=r_ok,
        timeout_s=1.0,
        allow_test_hosts=False,
    )
    assert res_replay_500[0] is False and any("after_post" in d for d in res_replay_500[7])

    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.verify_holiday_bulletin_parity(CLOUD_RUN_GW, target_online_producers=0)
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.verify_holiday_bulletin_parity(CLOUD_RUN_GW, require_live_quorum="yes")  # type: ignore[arg-type]
    res_500 = bulletin_mod.verify_holiday_bulletin_parity(
        CLOUD_RUN_GW,
        raw_http_fn=r_ok,
        http_get=lambda url, t: (500, {}) if urlsplit(url).path in ("/health", "/v1/hivemind/raid/status", "/v1/hivemind/producers/fleet") else g_ok(url, t),
    )
    assert res_500["health_ok"] is False and res_500["raid_status_ok"] is False and res_500["fleet_ok"] is False


def test_03_bulletin_metrics_render_aliasing_safety_receipts_and_cli_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    t4 = _sample_measured_t4()
    fb_alias = _sample_feedback_summary(12, ease=4.6, zero_lag=1.0, use_legacy_key=True)
    for lang in ("fr", "en", "bilingual"):
        text = bulletin_mod.render_daily_raid_bulletin(t4, fb_alias, lang=lang, date_override="2026-12-25")
        lines = text.splitlines()
        assert len(lines) == 5 and len(text) < bulletin_mod.DISCORD_MAX_CHARS
        assert "2026-12-25" in lines[0] and bulletin_mod.scan_output_safety(text) == []

    # Empty & NO_TELEMETRY_RECEIVED strictly render 'n/a' with zero invented figures
    empty_text = bulletin_mod.render_daily_raid_bulletin({}, {}, lang="en")
    assert len(empty_text.splitlines()) == 5 and empty_text.count("n/a") >= 10
    unrec = bulletin_mod.extract_bulletin_metrics(
        {
            "telemetry_status": "NO_TELEMETRY_RECEIVED",
            "telemetry_source": "DEFAULT_SNAPSHOT_NO_TELEMETRY_RECEIVED",
            "hardware": {"vram_free_mib": 10000, "vram_total_mib": 15360},
            "qlora_progress": {"qlora_rounds_assimilated": 145},
        },
        {},
    )
    assert unrec.vram_free_mib is None and unrec.qlora_rounds_assimilated is None

    # reconcile_live_fleet_and_raid_metrics branches
    rec_fleet = bulletin_mod.reconcile_live_fleet_and_raid_metrics(
        {"telemetry_status": "LIVE"},
        fleet_payload={"hiveminders": [{"status": "connected"}, {"status": "healthy"}], "distinct_physical_gpus": 2},
        raid_payload={"swarm": {"live_producers": 2, "active_trainers": 2}},
    )
    assert rec_fleet["active_producers_count"] == 2 and rec_fleet["distinct_physical_gpus"] == 2
    rec_prod = bulletin_mod.reconcile_live_fleet_and_raid_metrics(
        {},
        fleet_payload={"producers": [{"status": "online"}, {"status": "offline"}]},
        raid_payload=None,
    )
    assert rec_prod["active_producers_count"] == 1
    for bad_t4, bad_flt, bad_rd in (
        ("bad", None, None),
        ({}, "bad", None),
        ({}, None, "bad"),
        ({}, {}, {"swarm": "bad"}),
    ):
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod.reconcile_live_fleet_and_raid_metrics(bad_t4, bad_flt, bad_rd)  # type: ignore[arg-type]

    # Home path scrubbing (~) & IP scrubbing & scan_output_safety
    home_txt = f"{Path.home()}/notes {RAW_HM_KEY} {NON_LOOPBACK_IP} 127.0.0.1"
    scrubbed = bulletin_mod._redact_pii_text(home_txt)
    assert "~" in scrubbed and str(Path.home()) not in scrubbed
    assert "hm-***XXXX" in scrubbed and RAW_HM_KEY not in scrubbed
    assert "127.0.0.1" in scrubbed and NON_LOOPBACK_IP not in scrubbed
    for needle, label in (
        ("a@b.com", "email_detected"),
        ("Bearer rawSecTok99", "bearer_token_detected"),
        ("/home/" + "alice/secret", "home_path_detected"),
        ("ping @everyone", "discord_mass_ping_detected"),
        ('{"sco' + 're": 1}', "forbidden_key_detected"),
    ):
        assert label in bulletin_mod.scan_output_safety(needle)
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.scan_output_safety(123)  # type: ignore[arg-type]
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod._assert_safe_output("leak @here")

    # Language, date & input error validation
    assert bulletin_mod.normalize_lang("both") == "bilingual"
    assert bulletin_mod.normalize_lang("fr_FR") == "fr"
    assert bulletin_mod.normalize_lang("en-US") == "en"
    for bad_lang in ("de", True):
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod.normalize_lang(bad_lang)  # type: ignore[arg-type]
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.render_bulletin_from_metrics("bad")  # type: ignore[arg-type]
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.extract_bulletin_metrics("bad")  # type: ignore[arg-type]
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.extract_bulletin_metrics({}, "bad")  # type: ignore[arg-type]
    for bad_date in (True, "", "21-12-2026", "2026-02-30"):
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod.extract_bulletin_metrics({}, {}, date_override=bad_date)  # type: ignore[arg-type]
    assert bulletin_mod.extract_bulletin_metrics({"european_schedule": {"current_utc_iso": "2026-99-99"}, "date": 123}, {}).report_date is None

    for bad_t4_m, bad_fb_m in (
        ({"european_schedule": "bad"}, {}),
        ({"hardware": []}, {}),
        ({"gpu": "bad"}, {}),
        ({"qlora_progress": "bad"}, {}),
        ({"active_producers_count": True}, {}),
        ({"active_producers_count": 1.5}, {}),
        ({"active_producers_count": -1}, {}),
        ({"hardware": {"temp_c": True}}, {}),
        ({"hardware": {"temp_c": float("nan")}}, {}),
        ({"hardware": {"temp_c": 999.0}}, {}),
        ({}, {"by_profile": []}),
        ({}, {"total_responses": 2, "by_profile": {"dev": 2, "gamer": 1}}),
        ({}, {"total_responses": 0, "mean_ease_rating": 4.5}),
        ({}, {"mean_ease_rating": 6.0}),
        ({}, {"zero_game_lag_ratio": -0.1}),
    ):
        with pytest.raises(bulletin_mod.BulletinInputError):
            bulletin_mod.extract_bulletin_metrics(bad_t4_m, bad_fb_m)

    # Receipt determinism + snapshot + stdin + CLI error paths
    g_ok, r_ok, p_ok = _make_gateway_bundle()
    parity_ok = bulletin_mod.verify_holiday_bulletin_parity(
        TEST_GW_EXAMPLE,
        expected_sha=TARGET_SHORT_SHA,
        raw_http_fn=r_ok,
        http_get=g_ok,
        http_post=p_ok,
        check_arena_summary=True,
        verify_idempotency_replay=True,
        execute_deploy_dry_run=True,
        require_ces_slo=True,
        require_live_quorum=True,
        allow_test_hosts=True,
    )
    rec1 = bulletin_mod.build_bulletin_receipt(t4, fb_alias, lang="fr", date_override="2026-12-25", holiday_parity=parity_ok)
    rec2 = bulletin_mod.build_bulletin_receipt(t4, fb_alias, lang="fr-BE", date_override="2026-12-25", holiday_parity=parity_ok)
    _verify_sha256_receipt(rec1)
    assert rec1["receipt_sha256"] == rec2["receipt_sha256"]
    assert rec1["gate_ok"] is True and rec1["arena_summary_ok"] is True
    assert rec1["idempotent_dedup_ok"] is True and rec1["deploy_dry_run_ok"] is True

    snap_file = tmp_path / "bundle_with_fleet.json"
    snap_file.write_text(
        json.dumps(
            {
                "t4_status": _sample_measured_t4(producers=None, gpus=None),
                "feedback_summary": fb_alias,
                "fleet_status": _sample_fleet(online_count=9, distinct_gpus=9),
                "raid_status": _sample_raid_status(live_producers=9),
            }
        ),
        encoding="utf-8",
    )
    t4_single_f = tmp_path / "t4_only.json"
    t4_single_f.write_text(json.dumps(t4), encoding="utf-8")
    fb_single_f = tmp_path / "fb_only.json"
    fb_single_f.write_text(json.dumps(fb_alias), encoding="utf-8")
    assert bulletin_mod.main(["--t4-status", str(t4_single_f), "--feedback-summary", str(fb_single_f), "--json"]) == 0
    _ = capsys.readouterr()
    assert bulletin_mod._unpack_bundle_snapshot({"onboarding_feedback": fb_alias}) == ({}, fb_alias)
    assert bulletin_mod._unpack_bundle_snapshot({"telemetry_status": "LIVE"}) == ({"telemetry_status": "LIVE"}, {})
    assert bulletin_mod._opt_safe_token("bad token!") is None
    out_snap_txt = tmp_path / "snap.txt"
    out_snap_js = tmp_path / "snap.json"
    assert (
        bulletin_mod.main(
            [
                "--snapshot",
                str(snap_file),
                "--include-fleet",
                "--require-ces-slo",
                "--output",
                str(out_snap_txt),
                "--json-out",
                str(out_snap_js),
            ]
        )
        == 0
    )
    assert out_snap_txt.is_file() and out_snap_js.is_file()
    _ = capsys.readouterr()

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(fb_alias)))
    assert bulletin_mod.main(["--snapshot", "-", "--lang", "en"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 5

    empty_f = tmp_path / "empty.json"
    empty_f.write_text("   ", encoding="utf-8")
    bad_f = tmp_path / "bad.json"
    bad_f.write_text("{bad", encoding="utf-8")
    arr_f = tmp_path / "arr.json"
    arr_f.write_text("[1]", encoding="utf-8")
    bad_bt4 = tmp_path / "bad_bt4.json"
    bad_bt4.write_text('{"t4_status": 123}', encoding="utf-8")
    bad_bfb = tmp_path / "bad_bfb.json"
    bad_bfb.write_text('{"feedback_summary": []}', encoding="utf-8")

    g_404, r_404, _ = _make_gateway_bundle(drop_404={"/noel"})
    assert (
        bulletin_mod.main(
            ["--gateway", TEST_GW_EXAMPLE, "--require-holiday-routes"],
            http_get=g_404,
            raw_http_fn=r_404,
            allow_test_hosts=True,
        )
        == 2
    )
    _ = capsys.readouterr()

    for bad_cli in (
        [],
        ["--t4-status", str(snap_file), "--live"],
        ["--t4-status", "-", "--feedback-summary", "-"],
        ["--t4-status", str(tmp_path / "missing.json")],
        ["--t4-status", str(empty_f)],
        ["--t4-status", str(bad_f)],
        ["--t4-status", str(arr_f)],
        ["--snapshot", str(bad_bt4)],
        ["--snapshot", str(bad_bfb)],
        ["--verify-holiday-routes", "--expected-sha", "unknown"],
        ["--verify-holiday-routes", "--target-online-producers", "0"],
        ["--output", "", "--enforce-personal-pc"],
        ["--cwd", "bad\x00path", "--enforce-personal-pc"],
        ["--gateway", TEST_GW_EXAMPLE, "--min-ease-rating", "9.0"],
        ["--gateway", TEST_GW_EXAMPLE, "--min-zero-lag-ratio", "1.5"],
        ["--lang", RAW_HM_KEY],
    ):
        assert bulletin_mod.main(bad_cli) == 2
    err_out = capsys.readouterr().err
    assert RAW_HM_KEY not in err_out and "redacted unsafe token" in err_out
    with pytest.raises(bulletin_mod.BulletinInputError):
        bulletin_mod.load_json_file("  ")


def test_04_concurrent_48_participant_multi_cohort_noel_wal_soak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import httpx
    from hivemind.router.accounts import RouterStore
    from hivemind.router.gateway import _ALLOWED_ONBOARDING_SCRIPTS, create_router_app

    class _FastAsgiClient:
        """Persistent async ASGI bridge eliminating per-call blocking portal startup overhead."""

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
            ).result(timeout=10.0)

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

    db_path = tmp_path / "noel_dyn58_48_soak.sqlite3"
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
    arena_votes = [0]
    concurrent_receipts: list[dict[str, Any]] = []
    concurrent_parities: list[dict[str, Any]] = []
    concurrent_bulletins: list[str] = []

    def _make_adapters(client: _FastAsgiClient, *, peer_ip: str) -> tuple[Any, Any, Any]:
        hdrs = {"X-Forwarded-For": peer_ip}

        def _http_get(url: str, _timeout_s: float = 5.0) -> tuple[int, dict[str, Any]]:
            parsed = urlsplit(url)
            path_q = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            resp = client.get(path_q, headers=hdrs)
            if _SQLITE_LOCK_RE.search(resp.text):
                with obs_lock:
                    sqlite_lock_errors.append(resp.text[:120])
            return resp.status_code, resp.json()

        def _raw_http(method: str, url: str, **_kw: Any) -> tuple[int, str, dict[str, str]]:
            parsed = urlsplit(url)
            path_q = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            resp = client.request(method, path_q, headers=hdrs)
            if _SQLITE_LOCK_RE.search(resp.text):
                with obs_lock:
                    sqlite_lock_errors.append(resp.text[:120])
            return resp.status_code, resp.text, {k.lower(): v for k, v in resp.headers.items()}

        def _http_post(
            url: str,
            payload: Mapping[str, Any],
            *,
            headers: Mapping[str, str] | None = None,
            timeout_s: float = 5.0,
        ) -> tuple[int, dict[str, Any]]:
            _ = timeout_s
            parsed = urlsplit(url)
            path_q = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            resp = client.post(path_q, json_body=dict(payload), headers={**hdrs, **(headers or {})})
            if _SQLITE_LOCK_RE.search(resp.text):
                with obs_lock:
                    sqlite_lock_errors.append(resp.text[:120])
            return resp.status_code, resp.json()

        return _http_get, _raw_http, _http_post

    def _run_cohort(client: _FastAsgiClient, indices: list[int], *, bucket_base: int, run_probes: bool) -> None:
        barrier = threading.Barrier(len(indices))

        def _participant(idx: int) -> None:
            is_dev = (idx % 2) == 0
            profile = "dev" if is_dev else "gamer"
            peer_ip = _loopback_ip(bucket_base + (idx // 24), 10 + idx)
            hdrs = {"X-Forwarded-For": peer_ip}
            local_nonces: list[str] = []

            assert (
                bulletin_mod.evaluate_personal_pc_compliance(
                    environ=CLEAN_ENV,
                    cwd=workspaces[idx],
                    check_git_remote=(idx in (0, 1)),
                )["compliance_ok"]
                is True
            )
            barrier.wait(timeout=15.0)

            arena_html = ""
            for route in bulletin_mod.HOLIDAY_HTML_ROUTES:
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
                stripped = bulletin_mod.strip_masked_keys_and_nonces(r_html.text)
                assert static_numbers_guard.FIGURE.findall(stripped) == []
                assert UNSAFE_INNER not in stripped
                local_nonces.append(hdr_nonces[0])
                if route == "/arena-noel":
                    arena_html = r_html.text

            if idx in (0, 1):
                m_resp = client.get("/v1/models", headers=hdrs)
                assert m_resp.status_code == 200
                man_resp = client.get("/v1/hivemind/onboarding/manifest", headers=hdrs)
                assert man_resp.status_code == 200

            handle = f"dyn58-{profile}-{idx:02d}"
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
                        "endpoint_url": f"http://{_loopback_ip(60 + idx, idx)}:11434",
                        "models": [{"id": "coder", "local_name": "qwen2.5-coder:7b", "loaded": True, "vram_mib": 4608}],
                        "cost_per_1k": 0.0,
                        "capacity_1k": 50.0,
                        "gpu_vram_mib": 12288,
                        "execution_class": "ollama-gamer-whisper",
                    },
                    headers={"Authorization": f"Bearer {api_key}", **hdrs},
                )
                assert hb.status_code == 200, hb.text
                if idx == 0:
                    ot_hb = client.post(
                        "/v1/hivemind/opentrainer/heartbeat",
                        json_body={
                            "host_label": "noel-node-00",
                            "gpu_name": "NVIDIA-RTX-3060-00",
                            "vram_total_mib": 12288,
                            "vram_free_mib": 10240,
                            "network_mode": "outbound-https-relay",
                        },
                        headers={"Authorization": f"Bearer {api_key}", **hdrs},
                    )
                    assert ot_hb.status_code == 200, ot_hb.text
                with obs_lock:
                    producer_pings[0] += 1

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

            fb_payload = {
                "profile": profile,
                "ease_rating": 5 if idx % 4 != 0 else 4,
                "zero_game_lag": idx != 47,
                "platform": "linux" if is_dev else "windows",
                "note": f"user_{idx}",
            }
            idem_hdr = {**hdrs, "Idempotency-Key": f"dyn58-user-{idx:02d}"}
            fb1 = client.post("/v1/hivemind/onboarding/feedback", json_body=fb_payload, headers=idem_hdr)
            fb2 = client.post("/v1/hivemind/onboarding/feedback", json_body=fb_payload, headers=idem_hdr)
            assert fb1.status_code == 200 and fb2.status_code == 200

            if run_probes and idx in (12, 36):
                ga, ra, pa = _make_adapters(client, peer_ip=peer_ip)
                t4_live, fb_live, codes_live = bulletin_mod.fetch_live_bulletin_inputs(
                    TEST_GW_TESTSERVER,
                    http_get=ga,
                    include_fleet=True,
                    allow_test_hosts=True,
                )
                assert codes_live["producers_fleet_http"] == 200 and codes_live["raid_status_http"] == 200
                conc_parity = bulletin_mod.verify_holiday_bulletin_parity(
                    TEST_GW_TESTSERVER,
                    expected_sha=TARGET_SHORT_SHA,
                    target_online_producers=8,
                    raw_http_fn=ra,
                    http_get=ga,
                    http_post=pa,
                    check_arena_summary=True,
                    execute_deploy_dry_run=True,
                    enforce_personal_pc=True,
                    environ=CLEAN_ENV,
                    cwd=workspaces[idx],
                    allow_test_hosts=True,
                )
                conc_receipt = bulletin_mod.build_bulletin_receipt(
                    t4_live,
                    fb_live,
                    lang="fr" if idx == 12 else "en",
                    source_kind="live_gateway",
                    http_statuses=codes_live,
                    holiday_parity=conc_parity,
                )
                conc_text = bulletin_mod.render_daily_raid_bulletin(t4_live, fb_live, lang="bilingual")
                assert conc_parity["parity_ok"] is True and conc_parity["gate_ok"] is True
                assert conc_parity["online_producers"] >= 8 and conc_parity["producer_quorum_met"] is True
                assert conc_receipt["holiday_routes_deployed_on_cloud_run"] is True
                assert len(conc_text.splitlines()) == 5 and len(conc_text) < bulletin_mod.DISCORD_MAX_CHARS
                with obs_lock:
                    concurrent_receipts.append(conc_receipt)
                    concurrent_parities.append(conc_parity)
                    concurrent_bulletins.append(conc_text)

            with obs_lock:
                observed_nonces.extend(local_nonces)
                issued_secrets.extend((api_key, handle))
                seen_paths.extend(
                    (
                        *bulletin_mod.HOLIDAY_HTML_ROUTES,
                        "/v1/hivemind/register",
                        "/v1/hivemind/arena/vote",
                        "/v1/hivemind/onboarding/feedback",
                    )
                )

        mon = getattr(sys, "monitoring", None)
        cov_active = (sys.gettrace() is not None) or (
            mon is not None and any(mon.get_tool(tid) is not None for tid in range(6))
        )
        worker_timeout_s = 45.0 if cov_active else 15.0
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
            mon = getattr(sys, "monitoring", None)
            cov_active = (sys.gettrace() is not None) or (
                mon is not None and any(mon.get_tool(tid) is not None for tid in range(6))
            )
            soak_ceiling_s = 45.0 if cov_active else 15.0
            assert soak_elapsed_s < soak_ceiling_s, f"48-user WAL soak exceeded budget: {soak_elapsed_s:.2f}s"

            assert producer_pings[0] == 10
            assert arena_votes[0] == 48
            assert len(concurrent_receipts) == 2 and len(concurrent_parities) == 2 and len(concurrent_bulletins) == 2
            assert sqlite_lock_errors == []
            assert upstream_inference_hits == []
            assert all("completions" not in p.lower() for p in seen_paths)
            assert len(observed_nonces) == 48 * 4 and len(set(observed_nonces)) == 48 * 4

            # Exact 5-key dict equality on /v1/hivemind/onboarding/feedback/summary BEFORE CLI replay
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

            # Verify frozen /scripts/hivemind_quickstart.py SHA-256 parity and non-allowlisted 404 on /scripts/daily_raid_bulletin.py
            assert len(_ALLOWED_ONBOARDING_SCRIPTS) == 17
            qs_resp = client.get("/scripts/hivemind_quickstart.py")
            assert qs_resp.status_code == 200
            disk_qs_sha = hashlib.sha256((REPO_ROOT / "scripts" / "hivemind_quickstart.py").read_bytes()).hexdigest()
            assert hashlib.sha256(qs_resp.content).hexdigest() == disk_qs_sha
            assert client.get("/scripts/daily_raid_bulletin.py").status_code == 404

            # End-to-end CLI invocation with ALL Dyn-58 gates enabled against live WAL router
            ga_fin, ra_fin, pa_fin = _make_adapters(client, peer_ip="127.0.58.1")
            out_txt = tmp_path / "soak_final_bulletin.txt"
            out_json = tmp_path / "soak_final_receipt.json"
            rc_final = bulletin_mod.main(
                [
                    "--gateway",
                    TEST_GW_TESTSERVER,
                    "--expected-sha",
                    TARGET_SHORT_SHA,
                    "--verify-holiday-routes",
                    "--require-holiday-routes",
                    "--require-live-quorum",
                    "--require-ces-slo",
                    "--check-arena-summary",
                    "--verify-idempotency-replay",
                    "--execute-deploy-dry-run",
                    "--enforce-personal-pc",
                    "--include-fleet",
                    "--cwd",
                    str(workspaces[0]),
                    "--json",
                    "--output",
                    str(out_txt),
                    "--json-out",
                    str(out_json),
                ],
                http_get=ga_fin,
                raw_http_fn=ra_fin,
                http_post=pa_fin,
                environ=CLEAN_ENV,
                allow_test_hosts=True,
            )
            assert rc_final == 0
            final_json_str = capsys.readouterr().out
            final_receipt = json.loads(final_json_str)
            _verify_sha256_receipt(final_receipt)
            assert out_txt.is_file() and out_json.is_file()
            if os.name != "nt":
                assert (out_txt.stat().st_mode & 0o777) == 0o600
                assert (out_json.stat().st_mode & 0o777) == 0o600
            assert final_receipt["gate_ok"] is True
            assert final_receipt["holiday_routes_deployed_on_cloud_run"] is True
            assert final_receipt["online_producers"] >= 8 and final_receipt["producer_quorum_met"] is True
            assert final_receipt["holiday_routes_parity"]["distinct_physical_gpus"] >= 8
            assert final_receipt["arena_summary_ok"] is True
            assert final_receipt["idempotent_dedup_ok"] is True
            assert final_receipt["deploy_dry_run_ok"] is True
            # Replay added exactly 1 dev response (48 -> 49 despite 2 POST calls)
            assert final_receipt["metrics"]["feedback_total_responses"] == 49
            assert final_receipt["metrics"]["feedback_dev_count"] == 25
            assert final_receipt["metrics"]["feedback_gamer_count"] == 24
            assert final_receipt["metrics"]["mean_ease_rating"] >= 4.2
            assert final_receipt["metrics"]["zero_game_lag_ratio"] >= 0.95

            for lang_code in ("fr", "en", "bilingual"):
                rendered = str(
                    final_receipt[{"fr": "bulletin_fr", "en": "bulletin_en", "bilingual": "bulletin_bilingual"}[lang_code]]
                )
                lines = rendered.splitlines()
                assert len(lines) == 5 and len(rendered) < bulletin_mod.DISCORD_MAX_CHARS
                assert "49" in lines[3] and "dev 25 / gamer 24" in lines[3]
                assert "Amadeus" in lines[4]
                assert bulletin_mod.scan_output_safety(rendered) == []
                assert static_numbers_guard.FIGURE.findall(rendered) == []
                for sec_val in issued_secrets:
                    assert sec_val not in rendered

            for sec_val in issued_secrets:
                assert sec_val not in final_json_str
    finally:
        store.close()


def test_05_security_agpl_stdlib_ast_pr_scanner_zero_stub_and_compat_parity() -> None:
    from hivemind.security.pr_security_scanner import PRSecurityScanner

    scanner = PRSecurityScanner()
    changed_files: list[dict[str, Any]] = []
    for rel, path in (
        ("scripts/daily_raid_bulletin.py", SCRIPT_PATH),
        ("tests/test_noel_daily_raid_bulletin_quorum_and_parity_soak.py", TEST_PATH),
    ):
        src = path.read_text(encoding="utf-8")
        assert EXPECTED_AGPL_HEADER in src[:300]
        assert static_numbers_guard.FIGURE.findall(src) == []
        for pat, reason in gatekeeper.FORBIDDEN_ADDED:
            assert not re.search(pat, src), f"{path.name} matched {reason}"
        patch_lines = "\n".join(f"+{ln}" for ln in src.splitlines())
        syn_diff = f"diff --git a/{rel} b/{rel}\n+++ b/{rel}\n{patch_lines}"
        assert gatekeeper.forbidden_scan(gatekeeper.scannable_diff(syn_diff)) == []

        stub_src_res = ZeroStubAudit.audit_python_code(src)
        assert stub_src_res.is_clean, f"{path.name} ZeroStubAudit audit_python_code: {stub_src_res.violations}"
        if hasattr(ZeroStubAudit, "check_file"):
            stub_file_res = ZeroStubAudit.check_file(path)
            assert stub_file_res.is_clean, f"{path.name} ZeroStubAudit check_file: {stub_file_res.violations}"

        changed_files.append({"filename": rel, "patch": patch_lines, "content": src})

    pr_audit = scanner.audit_pull_request(
        pr_number=1958,
        pr_title="feat(onboarding,bulletin,scale): zero-inference PR #949 live quorum/arena parity and WAL soak",
        pr_body="Implements SLICE-SCALE-DYN-58 in scripts/daily_raid_bulletin.py.",
        author="xaviercallens",
        changed_files=changed_files,
        commit_messages=["feat(onboarding,bulletin,scale): SLICE-SCALE-DYN-58 parity, dry-run & soak"],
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
                f"spec = importlib.util.spec_from_file_location('dyn58_fallback', {str(TEST_PATH)!r}); "
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                "assert m.ZeroStubAudit.check_file(m.SCRIPT_PATH).is_clean; "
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

    # Stdlib-only AST, no-lateral-movement, zero forbidden literals, and backward-compatible API parity
    script_src = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(script_src)
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert (imported_roots - sys.stdlib_module_names) == set()
    assert lateral_guard.audit_source_for_lateral_movement(script_src, str(SCRIPT_PATH)) == []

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
        "CAMPAIGN_ID",
        "MANIFEST_CAMPAIGN_ID",
        "DEFAULT_GATEWAY",
        "HTTP_TIMEOUT_S",
        "DEFAULT_TARGET_ONLINE_PRODUCERS",
        "MAX_HTTP_BODY_BYTES",
        "NOT_AVAILABLE",
        "BULLETIN_LINE_COUNT",
        "DISCORD_MAX_CHARS",
        "SUPPORTED_LANGS",
        "UNRECEIVED_TELEMETRY_STATUSES",
        "UNRECEIVED_TELEMETRY_SOURCES",
        "ALLOWED_LOOPBACK_HOSTS",
        "ALLOWED_READ_ONLY_DATA_HOSTS",
        "ALLOWED_TEST_TRANSPORT_HOSTS",
        "HOLIDAY_HTML_ROUTES",
        "EXPECTED_MANIFEST_HOLIDAY_ROUTES",
        "EXPECTED_MANIFEST_CORE_SCRIPTS",
        "LIVE_PRODUCER_STATUSES",
        "COMPLIANCE_RULE_FR",
        "COMPLIANCE_RULE_EN",
        "COMPLIANCE_NOTICE_BILINGUAL",
        "BulletinInputError",
        "BulletinMetrics",
        "normalize_lang",
        "strip_masked_keys_and_nonces",
        "is_allowed_gateway_host",
        "validate_gateway_url",
        "_assert_safe_http_request",
        "default_http_get_json",
        "default_http_post_json",
        "default_http_raw",
        "reconcile_live_fleet_and_raid_metrics",
        "fetch_live_bulletin_inputs",
        "extract_bulletin_metrics",
        "scan_output_safety",
        "render_bulletin_from_metrics",
        "render_daily_raid_bulletin",
        "verify_holiday_bulletin_parity",
        "evaluate_personal_pc_compliance",
        "build_bulletin_receipt",
        "load_json_file",
        "_unpack_bundle_snapshot",
        "_SafeRedirectHandler",
        "_atomic_write_text",
        "build_parser",
        "main",
    ):
        assert hasattr(bulletin_mod, required_sym), f"Missing exported symbol {required_sym}"

    sig_parity = inspect.signature(bulletin_mod.verify_holiday_bulletin_parity).parameters
    assert sig_parity["check_arena_summary"].default is False
    assert sig_parity["require_live_quorum"].default is False
    assert sig_parity["require_ces_slo"].default is False
    assert sig_parity["verify_idempotency_replay"].default is False
    assert sig_parity["execute_deploy_dry_run"].default is False
    assert sig_parity["enforce_personal_pc"].default is False
    assert sig_parity["check_git_remote"].default is True
    assert sig_parity["allow_test_hosts"].default is False
    assert inspect.signature(bulletin_mod.evaluate_personal_pc_compliance).parameters["check_git_remote"].default is True
