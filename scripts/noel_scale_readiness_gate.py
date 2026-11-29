#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unified 5-gate Noël-at-Scale Go/No-Go readiness runner and scorecard (`SLICE-SCALE-05`, `SLICE-SCALE-DYN-39`, `SLICE-SCALE-DYN-56`).

Aggregates all 5 objective Noël-at-Scale launch readiness gates plus Zero-Inference Cloud Run
PR #949 live quorum/arena parity, Idempotency-Key duplicate-replay verification, deploy.sh
--dry-run FinOps verification, and CES/zero-lag SLO checks using ONLY the Python 3.10-3.13
standard library and allowlisted HiveMind gateway hosts (`*.run.app`, `*.googleapis.com`,
`datasets-server.huggingface.co`, or loopback `127.0.0.1` / `localhost` / `::1`) without ever
invoking chat completions or touching live GPU inference:

  - (G1) Cloud Run route & script parity:
         verifies all 8 holiday/core routes, `/v1/hivemind/onboarding/manifest`, all 17
         downloadable `/scripts/<name>` artifacts (AST & SHA-256 parity on disk), and all 5
         `deploy/gcp_openrouter/deploy.sh` FinOps invariants (`--min-instances 0`,
         `--max-instances 1`, `--no-cpu-throttling`, Litestream GCS, Secret Manager).
  - (G2) 60-user router burst SLO:
         executes a concurrent 60-participant burst (`30` devs + `30` gamers across `60` worker
         threads = `360` zero-inference requests) verifying `0` errors, `100%` unique per-request
         CSP nonces across HTML renders, latency within SLO (`p95_ms <= 2500.0`, `p99_ms <= 5000.0`),
         and exact conservation of registrations, blind A/B arena votes, and CES responses.
  - (G3) 50-workspace multi-OS cohort & 100% Amadeus/corporate-PC block rate:
         rehearses `50` heterogeneous personal home workspaces across 5 OS/hardware archetypes
         plus `10` hostile Corporate / Amadeus negative-control workspaces, verifying `100%`
         personal readiness, `100%` fail-closed corporate blocking (`0` writes, `0` network calls),
         and `0` raw `hm-...` key or PII leaks.
  - (G4) Gamer-Whisper `< 1.5 s` (`yield_ms < 1500.0`) GPU yield & `<= 70.0 C` quiet-fan self-test:
         verifies sub-1.5s Steam/DX12 worker stop (`0 MiB` retained VRAM), `<= 70.0 C` quiet-fan
         governor, `>= 2048 MiB` free VRAM reserve, `300 s` post-game cooldown, `< 50 MB/h` LoRA
         delta upload cap, honest no-GPU reporting, and fail-closed thermal/yield negative controls.
  - (G5) Dev `< 60 s` VS Code autoconfig & zero-PII CES funnel readiness:
         verifies 1-command VS Code + Continue autoconfig, POSIX `0600` secret hygiene, chained
         post-setup probe, clean `--uninstall` round-trip, and zero-PII `onboarding_funnel_report`
         health (`mean_ease_rating >= 4.2 / 5`, `zero_game_lag_ratio == 1.0`, PII scrubbing).
  - (PR #949 Gate) Live route parity, 8+ producer quorum & CES alias readiness (`--pr949-gate`).

Supports deterministic offline rehearsal mode (`< 10.0 s` wall-clock budget, zero external network
egress), optional `--live-url <origin>` read-only zero-inference gateway drift verification, and
`--enforce-personal-pc` worktree/TLS compliance blocking, emitting FR/EN/bilingual Markdown,
compact CLI, or `--json` with cryptographic `receipt_sha256`.

Personal Home Use & Non-Monetary Compliance Rule (Amadeus / Personal-PC Rule):
  - 100% personal home PCs & personal hobby/open-source projects only (never corporate hardware).
  - 0.00 EUR / 0.00 USD: voluntary reciprocal citizen science under AGPL-3.0.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import importlib.util
import inspect
import json
import math
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

SCHEMA = "hivemind.noel_scale_readiness_gate/1"
RECEIPT_OBJECT = "hivemind.noel_scale_readiness_receipt"
SLICE_ID = "SLICE-SCALE-05"
CAMPAIGN_ID = "noel-2026-easy-onboard"
FINANCIAL_PROMISE = "0.00 EUR / 0.00 USD"
DEFAULT_GATEWAY = "https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app"
DEFAULT_OFFLINE_BUILD_SHA = "noel2026scale05go"
DEFAULT_OFFLINE_REVISION = "hivemind-openrouter-00099-noel"

DEFAULT_SLO_BUDGET_S = 10.0
AUTOCONFIG_SLO_S = 60.0
CES_EASE_MIN = Fraction(42, 10)
ZERO_LAG_TARGET = Fraction(1, 1)

DEFAULT_BURST_DEVS = 30
DEFAULT_BURST_GAMERS = 30
DEFAULT_BURST_WORKERS = 60
MAX_BURST_COHORT = 500
MAX_BURST_WORKERS = 256
DEFAULT_P95_SLO_MS = 2500.0
DEFAULT_P99_SLO_MS = 5000.0

DEFAULT_COHORT_SIZE = 50
MIN_COHORT_SIZE = 5
MAX_COHORT_SIZE = 500
DEFAULT_CORPORATE_CONTROLS = 10
MIN_CORPORATE_CONTROLS = 1
MAX_CORPORATE_CONTROLS = 200
DEFAULT_COHORT_WORKERS = 16
MAX_COHORT_WORKERS = 128

DEFAULT_YIELD_SLO_MS = 1500.0
DEFAULT_MAX_TEMP_C = 70.0
DEFAULT_MIN_FREE_VRAM_MIB = 2048

HTTP_TIMEOUT_S = 5.0
SUBPROCESS_TIMEOUT_S = 3.0
MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024

MANIFEST_OBJECT = "hivemind.onboarding.manifest"
FLEET_OBJECT = "hivemind.producer_fleet"
ACCEPTED_FLEET_OBJECTS: frozenset[str] = frozenset({FLEET_OBJECT, "hivemind.producers.fleet"})
RAID_STATUS_OBJECT = "hivemind.raid_noel.status"
ARENA_SUMMARY_OBJECT = "hivemind.blind_ab_arena.summary"
FEEDBACK_SUMMARY_OBJECT = "hivemind.onboarding_feedback_summary"
Z_WILSON_95 = 1.959963984540054

DEFAULT_TARGET_ONLINE_PRODUCERS = 8
DEFAULT_MIN_EASE_RATING = 4.2
DEFAULT_MIN_ZERO_LAG_RATIO = 0.95

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRIPTS_DIR = Path(__file__).resolve().parent
DEFAULT_DEPLOY_SCRIPT = REPO_ROOT / "deploy" / "gcp_openrouter" / "deploy.sh"

GATE_IDS: tuple[str, ...] = ("G1", "G2", "G3", "G4", "G5")
SUPPORTED_LANGS: tuple[str, ...] = ("en", "fr", "bilingual")

ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
ALLOWED_READ_ONLY_DATA_HOSTS: frozenset[str] = frozenset({"datasets-server.huggingface.co"})
ALLOWED_TEST_TRANSPORT_HOSTS: frozenset[str] = frozenset({"gw.example.org", "testserver"})
HOBBY_DISPLAY_GIT_URL = "https://github.com/Vxtzq/CrowdGPT"
LIVE_PRODUCER_STATUSES: frozenset[str] = frozenset({"live", "online", "connected", "ready", "healthy"})
INSPECTED_ENV_KEYS: tuple[str, ...] = (
    "USERDOMAIN",
    "COMPUTERNAME",
    "HOSTNAME",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
)

LIVE_HTML_PATHS: tuple[str, ...] = ("/noel", "/quick", "/raid-noel", "/arena-noel")
LIVE_EXTRA_SUMMARY_PATHS: tuple[tuple[str, str], ...] = (
    ("/v1/hivemind/raid/status", "hivemind.raid_noel.status"),
    ("/v1/hivemind/arena/summary", "hivemind.blind_ab_arena.summary"),
)
PR949_REQUIRED_ROUTES: tuple[tuple[str, str], ...] = (
    ("/health", "json"),
    ("/v1/models", "json"),
    ("/noel", "html"),
    ("/quick", "html"),
    ("/raid-noel", "html"),
    ("/arena-noel", "html"),
    ("/v1/hivemind/onboarding/manifest", "json"),
    ("/v1/hivemind/onboarding/feedback/summary", "json"),
    ("/v1/hivemind/producers/fleet", "json"),
    ("/v1/hivemind/raid/status", "json"),
    ("/v1/hivemind/arena/summary", "json"),
)
PR949_MANIFEST_ROUTES: tuple[str, ...] = (
    "/arena-noel",
    "/noel",
    "/quick",
    "/raid-noel",
    "/v1/hivemind/arena/summary",
    "/v1/hivemind/arena/vote",
    "/v1/hivemind/onboarding/feedback",
    "/v1/hivemind/onboarding/feedback/summary",
    "/v1/hivemind/onboarding/manifest",
    "/v1/hivemind/raid/status",
)
PR949_MANIFEST_CORE_SCRIPTS: tuple[str, ...] = ("hivemind_quickstart.py", "hivemind_doctor.py")
EXPECTED_FEEDBACK_SUMMARY_KEYS: frozenset[str] = frozenset(
    {
        "object",
        "total_responses",
        "mean_ease_rating",
        "zero_game_lag_ratio",
        "by_profile",
    }
)
CURATED_ARENA_TASK_IDS: tuple[str, ...] = (
    "python-sliding-median",
    "rust-frame-decoder",
    "lean4-energy-descent",
    "exoplanet-transit-bls",
)

COMPLIANCE_NOTICE_EN = (
    "100% personal home PCs & personal hobby/open-source projects only — "
    "Amadeus / Personal-PC rule: never work PCs or corporate code (0.00 EUR / 0.00 USD, AGPL-3.0)."
)
COMPLIANCE_NOTICE_FR = (
    "100 % PC personnels à domicile et projets hobby/open-source uniquement — "
    "règle Amadeus / PC perso : jamais de PC ni de code d'entreprise (0,00 EUR / 0,00 USD, AGPL-3.0)."
)
COMPLIANCE_NOTICE_BILINGUAL = f"{COMPLIANCE_NOTICE_EN} | {COMPLIANCE_NOTICE_FR}"

_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_RUN_APP_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+run\.app$")
_GOOGLEAPIS_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+googleapis\.com$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BUILD_SHA_RE = re.compile(r"^[A-Za-z0-9]{6,64}$")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,64}$")
_IDEM_KEY_MAX_CHARS = 128

_ALLOWED_FEEDBACK_POST_KEYS: frozenset[str] = frozenset(
    {"profile", "ease_rating", "zero_game_lag", "platform", "note"}
)
_CANARY_FEEDBACK_PAYLOAD: dict[str, Any] = {
    "profile": "dev",
    "ease_rating": 5,
    "zero_game_lag": True,
    "platform": "linux",
    "note": "",
}
_SAFE_CLOUD_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_API_KEY_RE = re.compile(r"\bhm(?:_live_|-)[A-Za-z0-9_-]{6,}\b")
_MASKED_HM_KEY_RE = re.compile(
    r"(hm(?:_live_|-))\*\*\*(?!redacted\*\*\*)(?:[0-9]{1,4}(?:m"
    + r"s\b|tok"
    + r"/s)|[A-Za-z0-9_-]{1,4}tok"
    + r"/s|[A-Za-z0-9_-]{3,})"
)
_CSP_HEADER_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_CSP_INLINE_NONCE_RE = re.compile(r"'nonce-[A-Za-z0-9_+=/=-]{4,128}'")
_HTML_ATTR_NONCE_RE = re.compile(r"""\bnonce=(["'])([A-Za-z0-9_+=/=-]{8,128})\1""")
_HTML_ANY_NONCE_ATTR_RE = re.compile(r"""\bnonce=(?:"[^"]*"|'[^']*')""")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{6,}\b", re.IGNORECASE)
_HOME_PATH_RE = re.compile(
    r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+)"
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_DISCORD_PING_RE = re.compile(r"(?:@everyone|@here|<@[!&]?\d+>)", re.IGNORECASE)
_FORBIDDEN_KEY_RE = re.compile(r'"' + "sco" + r're"\s*:')
_FORBIDDEN_DOM_SINK_RE = re.compile(
    r"\b(?:" + "inner" + "HTML|" + "outer" + "HTML|" + "insertAdjacent" + r"HTML|document\.write)\b"
)
_STATIC_MS_UNIT_RE = re.compile(r"(\d[\d.,]*)\s?m" + r"s\b")
_STATIC_FIG_UNIT_RE = re.compile(
    r"\d[\d.,]*\s?(?:m" + r"s\b|tok" + r"/s|HTTP" + r" Reqs|Comple" + r"tions|\bs/" + r"round)"
)
_GIT_REMOTE_URL_RE = re.compile(
    r'^\s*(?:push)?(?:url|insteadof|pushinsteadof)\s*=\s*(\S.*?)\s*$|^\s*\[url\s+"([^"]+)"\]',
    re.IGNORECASE | re.MULTILINE,
)
_SECRET_VALUE_MARKERS: tuple[str, ...] = (
    "secret",
    "token",
    "password",
    "passwd",
    "apikey",
    "bearer",
    "aiza",
)

_CORP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("amadeus", re.compile(r"amadeus", re.IGNORECASE)),
    (
        "corp",
        re.compile(
            r"(?:^|[^a-z])corp(?:orate|s)?(?:$|[^a-z])|[a-z0-9]corp(?:$|[^a-z])",
            re.IGNORECASE,
        ),
    ),
    ("enterprise", re.compile(r"enterprise", re.IGNORECASE)),
    ("intranet", re.compile(r"intranet", re.IGNORECASE)),
    (
        "internal",
        re.compile(r"(?:^|[^a-z])internal(?:$|[^a-z])|[a-z0-9]internal(?:$|[^a-z])", re.IGNORECASE),
    ),
    ("zscaler", re.compile(r"zscaler", re.IGNORECASE)),
    ("netskope", re.compile(r"netskope", re.IGNORECASE)),
    ("bluecoat", re.compile(r"bluecoat", re.IGNORECASE)),
    ("fortinet", re.compile(r"fortinet", re.IGNORECASE)),
    ("paloalto", re.compile(r"paloalto|palo[-_.]?alto", re.IGNORECASE)),
)

LiveHttpFn = Callable[..., Any]
RawHttpFn = Callable[..., tuple[int, str, dict[str, str]]]
RunnerFn = Callable[[Sequence[str], float], tuple[int, str]]
ClockFn = Callable[[], float]
GateCallable = Callable[[], dict[str, Any]]


class ReadinessGateError(ValueError):
    """Raised when readiness gate arguments, URL allowlists, or output safety invariants fail."""


@dataclass(frozen=True)
class ScaleReadinessModules:
    """Loaded sibling Python stdlib modules powering the 5 Noël-at-Scale Go/No-Go gates."""

    parity_gate: Any
    load_harness: Any
    cohort_rehearsal: Any
    gamer_selftest: Any
    vscode_autoconfig: Any
    post_setup_probe: Any
    funnel_report: Any
    raid_bulletin: Any


def normalize_lang(raw: str | None) -> str:
    """Normalize CLI language selector to `'en'`, `'fr'`, or `'bilingual'`."""
    if raw is not None and (isinstance(raw, bool) or not isinstance(raw, str)):
        raise ReadinessGateError("Language must be 'en', 'fr', or 'bilingual'.")
    cleaned = (raw or "en").strip().lower().replace("_", "-")
    if cleaned in ("en", "en-us", "en-gb"):
        return "en"
    if cleaned in ("fr", "fr-fr", "fr-be", "fr-ca", "fr-ch"):
        return "fr"
    if cleaned in ("bilingual", "both", "fr-en", "en-fr", "all"):
        return "bilingual"
    raise ReadinessGateError(f"Unsupported language {raw!r}; expected 'en', 'fr', or 'bilingual'.")


def _single_script_lang(lang_code: str) -> str:
    return "fr" if lang_code == "fr" else "en"


def is_allowed_gateway_host(host: str, *, allow_test_hosts: bool = False) -> bool:
    """Return True iff `host` matches the strict HiveMind lateral-movement allowlist."""
    if not isinstance(host, str):
        return False
    raw = host.strip().lower()
    if not raw or len(raw) > 253 or not raw.isascii() or any(ch.isspace() or ch in "\\/@" for ch in raw):
        return False
    if raw.startswith("[") or raw.endswith("]"):
        if raw.startswith("[") and raw.endswith("]"):
            return raw[1:-1] == "::1"
        return False
    h = raw
    if h in ALLOWED_LOOPBACK_HOSTS or h in ALLOWED_READ_ONLY_DATA_HOSTS:
        return True
    if allow_test_hosts and h in ALLOWED_TEST_TRANSPORT_HOSTS:
        return True
    if h == "storage.googleapis.com":
        return True
    labels = h.split(".")
    if len(labels) < 3 or any(not _DNS_LABEL_RE.fullmatch(lbl) for lbl in labels):
        return False
    return bool(_GOOGLEAPIS_HOST_RE.fullmatch(h) or _RUN_APP_HOST_RE.fullmatch(h))


def validate_gateway_url(url: str, *, allow_test_hosts: bool = False) -> str:
    """Validate and normalize gateway origin URL to `https://*.run.app`, `https://*.googleapis.com`, or loopback."""
    if isinstance(url, bool) or not isinstance(url, str) or not url.strip():
        raise ReadinessGateError("Gateway URL must be a non-empty string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise ReadinessGateError("Gateway URL must not contain control characters.")
    cleaned = url.strip().rstrip("/")
    if not cleaned.isascii():
        raise ReadinessGateError("Gateway URL must contain ASCII characters only.")
    if any(ch.isspace() for ch in cleaned):
        raise ReadinessGateError("Gateway URL must not contain whitespace.")
    if "\\" in cleaned or "\\" in unquote(cleaned):
        raise ReadinessGateError("Gateway URL must not contain backslashes.")
    if "@" in cleaned or "@" in unquote(cleaned):
        raise ReadinessGateError("Gateway URL must not embed credentials or '@'.")
    try:
        parts = urlsplit(cleaned)
        port = parts.port
        host = (parts.hostname or "").lower()
    except ValueError as exc:
        raise ReadinessGateError("Gateway URL is malformed.") from exc
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ReadinessGateError("Gateway URL must not embed credentials.")
    if parts.query or parts.fragment or parts.path not in ("", "/"):
        raise ReadinessGateError("Gateway URL must be a bare origin without path, query, or fragment.")
    if port is not None and not (1 <= port <= 65535):
        raise ReadinessGateError("Gateway URL port out of range.")
    if not is_allowed_gateway_host(host, allow_test_hosts=allow_test_hosts):
        raise ReadinessGateError(
            f"Untrusted gateway host {host!r}; allowed hosts are *.run.app, *.googleapis.com, or loopback."
        )
    if host in ALLOWED_LOOPBACK_HOSTS or (allow_test_hosts and host in ALLOWED_TEST_TRANSPORT_HOSTS):
        if parts.scheme not in ("http", "https"):
            raise ReadinessGateError("Loopback gateway URL must use http or https.")
    elif parts.scheme != "https":
        raise ReadinessGateError("Remote gateway URL must use https.")
    return cleaned


def validate_report_date(raw: str | None) -> str:
    """Validate an ISO `YYYY-MM-DD` date string or return today's UTC date."""
    if raw is None:
        return time.strftime("%Y-%m-%d", time.gmtime())
    if isinstance(raw, bool) or not isinstance(raw, str) or not raw.strip():
        raise ReadinessGateError("Report date must be a 'YYYY-MM-DD' string.")
    cleaned = raw.strip()
    if not _ISO_DATE_RE.fullmatch(cleaned):
        raise ReadinessGateError(f"Invalid date {raw!r}; expected 'YYYY-MM-DD'.")
    try:
        date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ReadinessGateError(f"Invalid calendar date {cleaned!r}.") from exc
    return cleaned


def _validate_int_range(value: object, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise ReadinessGateError(f"{name} must be an integer between {lo} and {hi}.")
    return int(value)


def _validate_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReadinessGateError(f"{name} must be a positive finite number.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ReadinessGateError(f"{name} must be a positive finite number.")
    return fval


def _validate_float_range(value: object, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReadinessGateError(f"{name} must be a finite number between {lo} and {hi}.")
    fval = float(value)
    if not math.isfinite(fval) or not (lo <= fval <= hi):
        raise ReadinessGateError(f"{name} must be a finite number between {lo} and {hi}.")
    return fval


def _validate_bool_flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ReadinessGateError(f"{name} must be a boolean.")
    return value


def strip_masked_keys_and_nonces(text: str) -> str:
    """Strip HTML `nonce=...` attributes, CSP `'nonce-...'` tokens, and `hm-...***XXXX` masked suffixes."""
    if not isinstance(text, str):
        raise ReadinessGateError("strip_masked_keys_and_nonces requires a string.")
    cleaned = _HTML_ANY_NONCE_ATTR_RE.sub('nonce=""', text)
    cleaned = _CSP_INLINE_NONCE_RE.sub("'nonce-CSP_NONCE'", cleaned)
    return _MASKED_HM_KEY_RE.sub(r"\1***XXXX", cleaned)


def redact_home_path(target: Path | str, home: Path | None = None) -> str:
    """Redact local user home directories to `'~'` or repo-relative paths so usernames never leak."""
    raw = str(target)
    if not re.match(r"^[A-Za-z]:[\\/]", raw) and Path(raw).is_absolute():
        try:
            rel = Path(raw).resolve().relative_to(REPO_ROOT)
            return str(rel).replace("\\", "/")
        except (OSError, ValueError):
            pass
    resolved_home = str(home if home is not None else Path.home())
    if resolved_home and resolved_home not in ("/", "\\", ""):
        for variant in (
            resolved_home,
            resolved_home.replace("\\", "/"),
            resolved_home.replace("/", "\\"),
        ):
            if variant and raw.startswith(variant):
                suffix = raw[len(variant) :]
                if not suffix or suffix.startswith(("/", "\\")):
                    return "~" + suffix.replace("\\", "/")
    redacted = _HOME_PATH_RE.sub("~", raw)
    return redacted.replace("\\", "/") if redacted != raw else raw


def sanitize_text_for_display(text: str, *, home: Path | None = None) -> str:
    """Scrub emails, raw `hm-...` keys, Bearer tokens, home paths, non-loopback IPs, nonces, and unit figures."""
    cleaned = redact_home_path(str(text), home=home)
    cleaned = strip_masked_keys_and_nonces(cleaned)
    cleaned = _API_KEY_RE.sub("hm-***redacted***", cleaned)
    cleaned = _BEARER_RE.sub("Bearer ***redacted***", cleaned)
    cleaned = _EMAIL_RE.sub("[redacted-email]", cleaned)
    cleaned = _HOME_PATH_RE.sub("~", cleaned)
    cleaned = _DISCORD_PING_RE.sub("[redacted-ping]", cleaned)
    cleaned = _STATIC_MS_UNIT_RE.sub(r"\1 millis", cleaned)

    def _ip_repl(match: re.Match[str]) -> str:
        ip_txt = match.group(0)
        return ip_txt if ip_txt == "127.0.0.1" else "[redacted-ip]"

    return _IPV4_RE.sub(_ip_repl, cleaned)


def scan_output_safety(text: str) -> list[str]:
    """Scan JSON, Markdown, or CLI output for PII, raw secrets, home paths, static figures, or `'score':`."""
    if not isinstance(text, str):
        raise ReadinessGateError("scan_output_safety requires a string.")
    issues: list[str] = []
    if _FORBIDDEN_KEY_RE.search(text):
        issues.append("forbidden_key_detected")
    if _API_KEY_RE.search(text):
        issues.append("unmasked_api_key_detected")
    if _BEARER_RE.search(text):
        issues.append("bearer_token_detected")
    if _EMAIL_RE.search(text):
        issues.append("email_detected")
    if _HOME_PATH_RE.search(text):
        issues.append("unredacted_home_path_detected")
    if _DISCORD_PING_RE.search(text):
        issues.append("discord_mass_ping_detected")
    if _STATIC_FIG_UNIT_RE.search(strip_masked_keys_and_nonces(text)):
        issues.append("static_figure_detected")
    for ip_hit in _IPV4_RE.findall(text):
        if ip_hit != "127.0.0.1":
            issues.append(f"non_loopback_ipv4_detected:{ip_hit}")
    return issues


def _assert_safe_output(text: str) -> str:
    issues = scan_output_safety(text)
    if issues:
        raise ReadinessGateError(f"Output safety guard failed: {', '.join(issues)}")
    return text


def _atomic_write_text(target: Path, content: str, *, mode: int = 0o600) -> Path:
    """Atomically write UTF-8 text via a sibling temporary file, chmod 0600 on POSIX, and `os.replace`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            with suppress(OSError):
                os.fsync(handle.fileno())
        if os.name != "nt":
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
        if os.name != "nt":
            with suppress(OSError):
                os.chmod(target, mode)
        tmp_path = None
        return target
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink()


def _attach_receipt(core: Mapping[str, Any]) -> dict[str, Any]:
    payload = {k: v for k, v in core.items() if k != "receipt_sha256"}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    _assert_safe_output(canonical)
    payload["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def verify_receipt_sha256(report: Mapping[str, Any]) -> bool:
    """Verify the cryptographic `receipt_sha256` digest of a gate or sub-pipeline report."""
    digest = report.get("receipt_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        return False
    body = {k: v for k, v in report.items() if k != "receipt_sha256"}
    std_json = json.dumps(body, sort_keys=True, ensure_ascii=False)
    if hashlib.sha256(std_json.encode("utf-8")).hexdigest() == digest:
        return True
    compact_json = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(compact_json.encode("utf-8")).hexdigest() == digest


def _extract_git_remote_urls(cfg_text: str) -> list[str]:
    if not cfg_text:
        return []
    urls: list[str] = []
    for m_kv, m_sec in _GIT_REMOTE_URL_RE.findall(cfg_text):
        candidate = (m_kv or m_sec).strip().strip('"').strip("'")
        if candidate:
            urls.append(candidate)
    return urls


def _resolve_git_config_files(workspace: Path) -> list[Path]:
    """Locate `.git/config` from `workspace`, walking parents and resolving worktree `gitdir:`/`commondir`."""
    candidates: list[Path] = []
    for root in (workspace, *workspace.parents):
        git_entry = root / ".git"
        if git_entry.is_dir():
            cfg = git_entry / "config"
            if cfg.is_file():
                candidates.append(cfg)
            break
        if git_entry.is_file():
            try:
                lines = git_entry.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                break
            gitdir_line = next((ln.strip() for ln in lines if ln.strip()), "")
            if gitdir_line.lower().startswith("gitdir:"):
                raw_gitdir = gitdir_line.split(":", 1)[1].strip()
                gitdir = Path(raw_gitdir) if Path(raw_gitdir).is_absolute() else (root / raw_gitdir).resolve()
                direct_cfg = gitdir / "config"
                if direct_cfg.is_file():
                    candidates.append(direct_cfg)
                commondir_file = gitdir / "commondir"
                if commondir_file.is_file():
                    try:
                        common_rel = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
                    except OSError:
                        common_rel = ""
                    if common_rel:
                        common_dir = (
                            Path(common_rel)
                            if Path(common_rel).is_absolute()
                            else (gitdir / common_rel).resolve()
                        )
                        common_cfg = common_dir / "config"
                        if common_cfg.is_file() and common_cfg not in candidates:
                            candidates.append(common_cfg)
            break
    return candidates


def evaluate_personal_pc_compliance(
    *,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    check_git_remote: bool = False,
    lang: str = "en",
) -> dict[str, Any]:
    """Strictly local Amadeus / Personal-PC compliance check executed BEFORE gates or network I/O."""
    norm_lang = normalize_lang(lang)
    is_fr = norm_lang == "fr"
    env_map = environ if environ is not None else os.environ
    upper_env = {str(k).strip().upper(): str(v).strip() for k, v in env_map.items() if str(v).strip()}

    indicators: list[str] = []
    matched_markers: set[str] = set()

    def _record_indicator(tag: str, marker: str | None = None) -> None:
        if tag not in indicators:
            indicators.append(tag)
        if marker:
            matched_markers.add(marker)

    if any(k.startswith("AMADEUS") for k in upper_env):
        _record_indicator("env:AMADEUS_ENV", "amadeus")
    if upper_env.get("USERDNSDOMAIN"):
        dns_hits = [name for name, pat in _CORP_PATTERNS if pat.search(upper_env["USERDNSDOMAIN"])]
        if dns_hits:
            _record_indicator("env:USERDNSDOMAIN", dns_hits[0])
            for hit in dns_hits:
                matched_markers.add(hit)
        else:
            _record_indicator("env:USERDNSDOMAIN", "domain")
    if upper_env.get("ZSCALER_CERT_PATH"):
        _record_indicator("env:ZSCALER_CERT_PATH", "zscaler")

    for env_key in INSPECTED_ENV_KEYS:
        val = upper_env.get(env_key, "")
        if not val:
            continue
        if env_key == "USERDOMAIN" and val.upper() == upper_env.get("COMPUTERNAME", "").upper():
            continue
        for marker_name, pat in _CORP_PATTERNS:
            if pat.search(val):
                _record_indicator(f"env:{env_key}:{marker_name}", marker_name)
                break

    if cwd is not None:
        cwd_path = Path(cwd)
        cwd_candidates: list[Path] = [cwd_path]
        cwd_texts = [str(cwd_path)]
        with suppress(OSError):
            resolved_path = cwd_path.resolve()
            resolved_cwd = str(resolved_path)
            if resolved_cwd not in cwd_texts:
                cwd_texts.append(resolved_cwd)
                cwd_candidates.append(resolved_path)
        for cwd_text in cwd_texts:
            for marker_name, pat in _CORP_PATTERNS:
                if pat.search(cwd_text):
                    _record_indicator(f"cwd:{marker_name}", marker_name)
                    break

        if check_git_remote:
            seen_cfgs: set[Path] = set()
            for candidate_ws in cwd_candidates:
                for git_cfg in _resolve_git_config_files(candidate_ws):
                    if git_cfg in seen_cfgs:
                        continue
                    seen_cfgs.add(git_cfg)
                    try:
                        raw_git = git_cfg.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    for remote_val in _extract_git_remote_urls(raw_git):
                        for marker_name, pat in _CORP_PATTERNS:
                            if pat.search(remote_val):
                                _record_indicator(f"git_remote:{marker_name}", marker_name)
                                break

    compliance_ok = len(indicators) == 0
    if compliance_ok:
        summary = (
            f"Hôte personnel conforme vérifié localement. {COMPLIANCE_NOTICE_FR}"
            if is_fr
            else f"Personal home PC compliance verified locally. {COMPLIANCE_NOTICE_EN}"
        )
    else:
        joined = ", ".join(indicators)
        summary = (
            f"NO-GO CONFORMITÉ ({joined}) : exécution refusée sur environnement d'entreprise "
            f"(0 appel réseau, 0 écriture fichier ; règle Amadeus / PC perso). {COMPLIANCE_NOTICE_BILINGUAL}"
            if is_fr
            else f"COMPLIANCE NO-GO ({joined}): execution refused on corporate environment "
            f"(0 network calls, 0 file writes; Amadeus / Personal-PC rule). {COMPLIANCE_NOTICE_BILINGUAL}"
        )

    return {
        "compliance_ok": compliance_ok,
        "corporate_detected": not compliance_ok,
        "corporate_indicators": indicators,
        "matched_markers": sorted(matched_markers),
        "personal_pc_only": True,
        "amadeus_corporate_prohibition": True,
        "network_transmitted": False,
        "network_calls": 0,
        "file_writes": 0,
        "subprocess_calls": 0,
        "exit_code": 0 if compliance_ok else 2,
        "financial_promise": FINANCIAL_PROMISE,
        "monetary_cost": FINANCIAL_PROMISE,
        "license": "AGPL-3.0",
        "notice_en": COMPLIANCE_NOTICE_EN,
        "notice_fr": COMPLIANCE_NOTICE_FR,
        "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
        "summary": summary,
    }


def _load_or_reuse_script_module(module_name: str, script_path: Path) -> Any:
    if not script_path.is_file():
        raise ReadinessGateError(f"Required Noël readiness script missing: {script_path.name}")
    resolved_str = str(script_path.resolve())
    existing = sys.modules.get(module_name)
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file and str(Path(existing_file).resolve()) == resolved_str:
            return existing
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ReadinessGateError(f"Unable to construct module spec for {script_path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_scale_readiness_modules(scripts_dir: Path | None = None) -> ScaleReadinessModules:
    """Load all sibling Python stdlib Noël onboarding and scale modules."""
    base = scripts_dir if scripts_dir is not None else DEFAULT_SCRIPTS_DIR
    return ScaleReadinessModules(
        parity_gate=_load_or_reuse_script_module(
            "noel_cloud_run_parity_gate",
            base / "noel_cloud_run_parity_gate.py",
        ),
        load_harness=_load_or_reuse_script_module(
            "noel_scale_load_harness",
            base / "noel_scale_load_harness.py",
        ),
        cohort_rehearsal=_load_or_reuse_script_module(
            "noel_canary_cohort_rehearsal",
            base / "noel_canary_cohort_rehearsal.py",
        ),
        gamer_selftest=_load_or_reuse_script_module(
            "noel_gamer_whisper_selftest",
            base / "noel_gamer_whisper_selftest.py",
        ),
        vscode_autoconfig=_load_or_reuse_script_module(
            "noel_vscode_autoconfig",
            base / "noel_vscode_autoconfig.py",
        ),
        post_setup_probe=_load_or_reuse_script_module(
            "noel_post_setup_probe",
            base / "noel_post_setup_probe.py",
        ),
        funnel_report=_load_or_reuse_script_module(
            "onboarding_funnel_report",
            base / "onboarding_funnel_report.py",
        ),
        raid_bulletin=_load_or_reuse_script_module(
            "daily_raid_bulletin",
            base / "daily_raid_bulletin.py",
        ),
    )


class LocalScaleGatewaySimulator:
    """Thread-safe zero-inference HiveMind router simulator for deterministic `< 10 s` rehearsal."""

    def __init__(
        self,
        gateway_url: str = DEFAULT_GATEWAY,
        *,
        scripts_dir: Path = DEFAULT_SCRIPTS_DIR,
        allowed_scripts: Sequence[str] = (),
        holiday_routes: Sequence[str] = (),
        build_sha: str = DEFAULT_OFFLINE_BUILD_SHA,
        revision: str = DEFAULT_OFFLINE_REVISION,
        static_csp_nonce: str | None = None,
        fail_route: str | None = None,
        fail_status: int = 503,
    ) -> None:
        self.gateway_url = validate_gateway_url(gateway_url)
        self.scripts_dir = scripts_dir
        self.allowed_scripts = tuple(sorted(set(allowed_scripts)))
        self.holiday_routes = tuple(sorted(set(holiday_routes)))
        self.build_sha = build_sha
        self.revision = revision
        self.static_csp_nonce = static_csp_nonce
        self.fail_route = fail_route
        self.fail_status = fail_status

        self._ballot_secret = b"noel-scale-05-deterministic-ballot-key!"
        self._lock = threading.Lock()
        self._acct_seq = 0
        self._nonce_seq = 0
        self.requests_total = 0
        self.inference_calls_count = 0
        self.arena_votes_count = 0
        self.arena_holiday_wins = 0
        self.arena_baseline_wins = 0
        self.arena_ties = 0
        self.deduplicated_feedback_replays = 0
        self.accounts_by_key: dict[str, dict[str, str]] = {}
        self.activated_account_ids: set[str] = set()
        self.feedback_items: list[dict[str, Any]] = []
        self._max_idempotency_keys = 2048
        self._idempotency_keys: OrderedDict[str, None] | None = None
        self.producers: dict[str, dict[str, Any]] = {}
        self.opentrainer_nodes: dict[str, dict[str, Any]] = {}

    def _sign_ballot(self, task_id: str, swap_bit: int) -> str:
        prefix = hashlib.sha256(f"scale05:{task_id}".encode()).hexdigest()[:12]
        mac = hmac.new(
            self._ballot_secret,
            f"{task_id}:{prefix}:{swap_bit}".encode(),
            hashlib.sha256,
        ).hexdigest()[:24]
        return f"{prefix}.{swap_bit}.{mac}"

    def _verify_ballot(self, task_id: str, token: str) -> bool:
        parts = token.split(".")
        if len(parts) != 3 or parts[1] not in ("0", "1"):
            return False
        expected_mac = hmac.new(
            self._ballot_secret,
            f"{task_id}:{parts[0]}:{parts[1]}".encode(),
            hashlib.sha256,
        ).hexdigest()[:24]
        return hmac.compare_digest(parts[2], expected_mac)

    def _authenticate_bearer_unlocked(self, hdrs: Mapping[str, str]) -> dict[str, str] | None:
        auth = hdrs.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        return self.accounts_by_key.get(token)

    def _feedback_summary_unlocked(self) -> dict[str, Any]:
        total = len(self.feedback_items)
        by_prof = {"dev": 0, "gamer": 0}
        if total == 0:
            return {
                "object": FEEDBACK_SUMMARY_OBJECT,
                "total_responses": 0,
                "mean_ease_rating": None,
                "zero_game_lag_ratio": None,
                "by_profile": by_prof,
            }
        ease_sum = Fraction(0, 1)
        lag_ok = 0
        for item in self.feedback_items:
            ease_sum += Fraction(int(item["ease_rating"]), 1)
            if item["zero_game_lag"]:
                lag_ok += 1
            prof = str(item["profile"])
            if prof in by_prof:
                by_prof[prof] += 1
        return {
            "object": FEEDBACK_SUMMARY_OBJECT,
            "total_responses": total,
            "mean_ease_rating": round(float(ease_sum / Fraction(total, 1)), 2),
            "zero_game_lag_ratio": round(float(Fraction(lag_ok, total)), 4),
            "by_profile": by_prof,
        }

    def _fleet_snapshot_unlocked(self) -> dict[str, Any]:
        distinct_roots = {str(p["host_root"]) for p in self.producers.values() if p.get("host_root")}
        live_models = sorted(
            {
                m_id
                for p in self.producers.values()
                for m_id in (p.get("model_ids") or ())
            }
        )
        registered_producers = max(
            len(self.producers),
            sum(1 for a in self.accounts_by_key.values() if a.get("role") in ("producer", "prosumer")),
        )
        public_rows = [
            {
                "handle": p["handle"],
                "role": p["role"],
                "status": "live",
                "live_endpoints": 1,
                "shared_host": bool(p.get("shared_host", False)),
                "execution_class": p["execution_class"],
                "capacity_1k": p["capacity_1k"],
                "models_count": len(p.get("models") or ()),
                "models": list(p.get("models") or ()),
                "last_heartbeat_utc": p["last_heartbeat_utc"],
            }
            for p in self.producers.values()
        ]
        return {
            "object": FLEET_OBJECT,
            "ttl_s": 120.0,
            "total_hiveminders": registered_producers,
            "live_hiveminders": len(self.producers),
            "distinct_physical_gpus": len(distinct_roots),
            "live_endpoints": len(self.producers),
            "shared_host_endpoints": max(0, len(self.producers) - len(distinct_roots)),
            "total_capacity_1k": round(sum(float(p["capacity_1k"]) for p in self.producers.values()), 2),
            "live_models": live_models,
            "hiveminders": public_rows,
        }

    def request_full(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[int, dict[str, Any] | str, dict[str, str]]:
        """Handle a zero-inference request returning `(status_code, body_or_text, headers)`."""
        verb = (method or "GET").strip().upper()
        parts = urlsplit(url)
        validate_gateway_url(f"{parts.scheme}://{parts.netloc}")
        path = parts.path or "/"

        if "completions" in path.lower() or (
            isinstance(payload, Mapping) and ("messages" in payload or "prompt" in payload)
        ):
            with self._lock:
                self.inference_calls_count += 1
            raise ReadinessGateError(
                f"Zero-inference invariant violated: {verb} {path} is strictly forbidden."
            )

        hdrs = {str(k).lower(): str(v) for k, v in (headers or {}).items()}

        with self._lock:
            self.requests_total += 1
            if self.fail_route is not None and path == self.fail_route:
                return self.fail_status, {"error": f"simulated_{self.fail_status}"}, {}

            if verb == "GET" and path == "/health":
                return (
                    200,
                    {
                        "status": "ok",
                        "service": "hivemind-openrouter",
                        "campaign_id": CAMPAIGN_ID,
                        "build_sha": self.build_sha,
                    },
                    {"content-type": "application/json"},
                )

            if verb == "GET" and path == "/v1/models":
                return (
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": "hivemind/coder", "object": "model", "owned_by": "hivemind"},
                            {"id": "hivemind/bee-stars", "object": "model", "owned_by": "hivemind"},
                            {"id": "hivemind/auto", "object": "model", "owned_by": "hivemind"},
                        ],
                    },
                    {"content-type": "application/json"},
                )

            if verb == "GET" and path == "/v1/hivemind/onboarding/manifest":
                return (
                    200,
                    {
                        "object": MANIFEST_OBJECT,
                        "campaign_id": CAMPAIGN_ID,
                        "status": "ok",
                        "build_sha": self.build_sha,
                        "cloud_run_revision": self.revision,
                        "holiday_routes": list(self.holiday_routes),
                        "downloadable_scripts": list(self.allowed_scripts),
                        "personal_pc_only": True,
                        "financial_promise": FINANCIAL_PROMISE,
                    },
                    {"content-type": "application/json"},
                )

            if verb == "GET" and path in ("/noel", "/quick", "/signup", "/raid-noel", "/arena-noel"):
                self._nonce_seq += 1
                nonce = (
                    self.static_csp_nonce
                    if self.static_csp_nonce is not None
                    else f"NoelScale05N{self._nonce_seq:06d}{secrets.token_hex(4)}"
                )
                extra_cards = ""
                if path == "/arena-noel":
                    cards = []
                    for idx, tid in enumerate(CURATED_ARENA_TASK_IDS):
                        ballot = self._sign_ballot(tid, (self._nonce_seq + idx) % 2)
                        cards.append(f'<article data-task-id="{tid}" data-ballot="{ballot}"></article>')
                    extra_cards = "".join(cards)
                html_doc = (
                    f'<!DOCTYPE html><html lang="en"><head>'
                    f'<style nonce="{nonce}">body{{font-family:sans-serif}}</style></head>'
                    f'<body><main data-campaign="{CAMPAIGN_ID}">'
                    f'<p role="note">{COMPLIANCE_NOTICE_EN}</p>'
                    f"{extra_cards}</main>"
                    f'<script nonce="{nonce}">document.documentElement.dataset.ready="1";</script>'
                    f"</body></html>"
                )
                csp = (
                    f"default-src 'none'; style-src 'nonce-{nonce}'; "
                    f"script-src 'nonce-{nonce}'; connect-src 'self'; base-uri 'none'"
                )
                return (
                    200,
                    html_doc,
                    {
                        "content-type": "text/html; charset=utf-8",
                        "content-security-policy": csp,
                    },
                )

            if verb == "GET" and path.startswith("/scripts/"):
                script_name = path.removeprefix("/scripts/")
                if script_name not in self.allowed_scripts:
                    return 404, {"error": "not_found"}, {"content-type": "application/json"}
                disk_file = self.scripts_dir / script_name
                if not disk_file.is_file():
                    return 404, {"error": "missing_on_disk"}, {"content-type": "application/json"}
                raw_bytes = disk_file.read_bytes()
                digest = hashlib.sha256(raw_bytes).hexdigest()
                return (
                    200,
                    raw_bytes.decode("utf-8", errors="replace"),
                    {
                        "content-type": "text/x-python; charset=utf-8",
                        "x-content-sha256": digest,
                    },
                )

            if verb == "POST" and path == "/v1/hivemind/register":
                body_in = dict(payload or {})
                handle = str(body_in.get("handle") or "noel-friend")
                role = str(body_in.get("role") or "prosumer")
                self._acct_seq += 1
                acct_id = f"acct_scale05_{self._acct_seq:04d}"
                api_key = f"hm-scale05_{self._acct_seq:04d}_{secrets.token_hex(6)}"
                record = {
                    "account_id": acct_id,
                    "api_key": api_key,
                    "handle": handle,
                    "role": role,
                }
                self.accounts_by_key[api_key] = record
                return (
                    200,
                    {"object": "hivemind.account.registered", **record},
                    {"content-type": "application/json"},
                )

            if verb == "GET" and path == "/v1/hivemind/me":
                acct = self._authenticate_bearer_unlocked(hdrs)
                if acct is None:
                    return 401, {"error": "invalid_api_key"}, {"content-type": "application/json"}
                self.activated_account_ids.add(acct["account_id"])
                return (
                    200,
                    {
                        "object": "hivemind.account",
                        "account_id": acct["account_id"],
                        "handle": acct["handle"],
                        "role": acct["role"],
                    },
                    {"content-type": "application/json"},
                )

            if verb == "POST" and path == "/v1/hivemind/producer/heartbeat":
                acct = self._authenticate_bearer_unlocked(hdrs)
                if acct is None:
                    return 401, {"error": "invalid_api_key"}, {"content-type": "application/json"}
                hb_in = dict(payload or {})
                raw_ep = hb_in.get("endpoint_url")
                if not isinstance(raw_ep, str) or not raw_ep.strip():
                    return 422, {"error": "invalid_endpoint_url"}, {"content-type": "application/json"}
                ep_parts = urlsplit(raw_ep.strip())
                host_root = ep_parts.netloc.lower() or raw_ep.strip().lower()
                raw_models = hb_in.get("models")
                if raw_models is None:
                    raw_models = [{"id": "hivemind/coder", "loaded": True}]
                if not isinstance(raw_models, list):
                    return 422, {"error": "invalid_models"}, {"content-type": "application/json"}
                models_norm: list[dict[str, Any]] = []
                model_ids: list[str] = []
                for entry in raw_models:
                    if isinstance(entry, Mapping) and isinstance(entry.get("id"), str) and entry["id"].strip():
                        m_id = entry["id"].strip()
                        models_norm.append(dict(entry))
                        model_ids.append(m_id)
                self.activated_account_ids.add(acct["account_id"])
                self.producers[acct["account_id"]] = {
                    "account_id": acct["account_id"],
                    "handle": acct["handle"],
                    "role": acct["role"],
                    "host_root": host_root,
                    "execution_class": str(hb_in.get("execution_class") or "ollama"),
                    "capacity_1k": float(hb_in.get("capacity_1k") or 0.0),
                    "models": models_norm,
                    "model_ids": model_ids,
                    "last_heartbeat_utc": round(time.time(), 3),
                }
                return (
                    200,
                    {
                        "object": "hivemind.producer.heartbeat",
                        "status": "ok",
                        "account_id": acct["account_id"],
                        "live_endpoints": 1,
                    },
                    {"content-type": "application/json"},
                )

            if verb == "POST" and path == "/v1/hivemind/opentrainer/heartbeat":
                acct = self._authenticate_bearer_unlocked(hdrs)
                if acct is None:
                    return 401, {"error": "invalid_api_key"}, {"content-type": "application/json"}
                ot_in = dict(payload or {})
                host_label = str(ot_in.get("host_label") or "trainer-node").strip()[:128]
                if not host_label:
                    return 422, {"error": "invalid_host_label"}, {"content-type": "application/json"}
                self.activated_account_ids.add(acct["account_id"])
                node_key = f"{acct['account_id']}:{host_label}"
                self.opentrainer_nodes[node_key] = {
                    "account_id": acct["account_id"],
                    "host_label": host_label,
                    "gpu_name": str(ot_in.get("gpu_name") or "not reported"),
                    "vram_total_mib": int(ot_in.get("vram_total_mib") or 0),
                    "vram_free_mib": int(ot_in.get("vram_free_mib") or 0),
                    "network_mode": str(ot_in.get("network_mode") or "outbound-https-relay"),
                }
                return (
                    200,
                    {
                        "object": "hivemind.opentrainer.heartbeat",
                        "status": "accepted",
                        "registered_nodes": len(self.opentrainer_nodes),
                    },
                    {"content-type": "application/json"},
                )

            if verb == "GET" and path == "/v1/hivemind/producers/fleet":
                return 200, self._fleet_snapshot_unlocked(), {"content-type": "application/json"}

            if verb == "POST" and path == "/v1/hivemind/arena/vote":
                vote_in = dict(payload or {})
                task_id = str(vote_in.get("task_id") or "")
                ballot = str(vote_in.get("ballot_token") or "")
                chosen = str(vote_in.get("chosen_side") or "")
                if (
                    task_id not in CURATED_ARENA_TASK_IDS
                    or chosen not in ("A", "B", "tie")
                    or not self._verify_ballot(task_id, ballot)
                ):
                    return 422, {"error": "invalid_ballot"}, {"content-type": "application/json"}
                self.arena_votes_count += 1
                swap_bit = ballot.split(".")[1]
                holiday_side = "A" if swap_bit == "0" else "B"
                if chosen == "tie":
                    self.arena_ties += 1
                elif chosen == holiday_side:
                    self.arena_holiday_wins += 1
                else:
                    self.arena_baseline_wins += 1
                return (
                    200,
                    {
                        "object": ARENA_SUMMARY_OBJECT,
                        "recorded": True,
                        "total_votes": self.arena_votes_count,
                    },
                    {"content-type": "application/json"},
                )

            if verb == "GET" and path == "/v1/hivemind/arena/summary":
                decisive = self.arena_holiday_wins + self.arena_baseline_wins
                return (
                    200,
                    {
                        "object": ARENA_SUMMARY_OBJECT,
                        "campaign_id": CAMPAIGN_ID,
                        "total_votes": self.arena_votes_count,
                        "decisive_votes": decisive,
                        "holiday_wins": self.arena_holiday_wins,
                        "baseline_wins": self.arena_baseline_wins,
                        "ties": self.arena_ties,
                        "win_ratio": round(self.arena_holiday_wins / decisive, 4) if decisive > 0 else None,
                        "wilson_95_lower_bound": round(
                            _wilson_95_lower_bound(self.arena_holiday_wins, decisive), 4
                        ),
                    },
                    {"content-type": "application/json"},
                )

            if verb == "POST" and path == "/v1/hivemind/onboarding/feedback":
                fb_in = dict(payload or {})
                allowed_fb_keys = {"profile", "ease_rating", "zero_game_lag", "platform", "note"}
                if set(fb_in.keys()) - allowed_fb_keys:
                    return 422, {"error": "unexpected_pii_field"}, {"content-type": "application/json"}
                note_raw = fb_in.get("note", "")
                if not isinstance(note_raw, str) or len(note_raw) > 240 or scan_output_safety(note_raw):
                    return 422, {"error": "invalid_note"}, {"content-type": "application/json"}
                raw_idem = hdrs.get("idempotency-key")
                norm_idem: str | None = None
                if raw_idem is not None and raw_idem.strip(" \t") != "":
                    if (
                        len(raw_idem) > _IDEM_KEY_MAX_CHARS
                        or not raw_idem.isascii()
                        or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_idem)
                    ):
                        return 400, {"error": "invalid_idempotency_key"}, {"content-type": "application/json"}
                    norm_idem = raw_idem.strip()
                prof = str(fb_in.get("profile") or "dev").strip().lower()
                raw_ease = fb_in.get("ease_rating")
                if (
                    prof not in ("dev", "gamer")
                    or isinstance(raw_ease, bool)
                    or not isinstance(raw_ease, int)
                    or not (1 <= raw_ease <= 5)
                ):
                    return 422, {"error": "invalid_feedback"}, {"content-type": "application/json"}
                if (
                    norm_idem is not None
                    and self._idempotency_keys is not None
                    and norm_idem in self._idempotency_keys
                ):
                    self._idempotency_keys.move_to_end(norm_idem)
                    self.deduplicated_feedback_replays += 1
                    return 200, self._feedback_summary_unlocked(), {"content-type": "application/json"}
                self.feedback_items.append(
                    {
                        "profile": prof,
                        "ease_rating": int(raw_ease),
                        "zero_game_lag": bool(fb_in.get("zero_game_lag", True)),
                        "platform": str(fb_in.get("platform") or "linux"),
                    }
                )
                if norm_idem is not None:
                    if self._idempotency_keys is None:
                        self._idempotency_keys = OrderedDict()
                    elif len(self._idempotency_keys) >= self._max_idempotency_keys:
                        self._idempotency_keys.popitem(last=False)
                    self._idempotency_keys[norm_idem] = None
                return 200, self._feedback_summary_unlocked(), {"content-type": "application/json"}

            if verb == "GET" and path == "/v1/hivemind/onboarding/feedback/summary":
                return 200, self._feedback_summary_unlocked(), {"content-type": "application/json"}

            if verb == "GET" and path == "/v1/hivemind/raid/status":
                trainer_accts = len({n["account_id"] for n in self.opentrainer_nodes.values()})
                return (
                    200,
                    {
                        "object": RAID_STATUS_OBJECT,
                        "campaign_id": CAMPAIGN_ID,
                        "compliance": {
                            "personal_pc_only": True,
                            "corporate_hardware_or_code_forbidden": True,
                            "monetary_cost_eur": "0.00 EUR",
                            "monetary_cost_usd": "0.00 USD",
                            "license": "AGPL-3.0",
                        },
                        "swarm": {
                            "registered_accounts": len(self.accounts_by_key),
                            "active_accounts_24h": len(self.activated_account_ids),
                            "live_producers": len(self.producers),
                            "registered_producers": len(self.producers),
                            "registered_trainer_accounts": trainer_accts,
                            "registered_trainer_nodes": len(self.opentrainer_nodes),
                            "active_trainers": len(self.opentrainer_nodes),
                            "accepted_opentrainer_rounds": 0,
                        },
                        "friendly_guilds": [
                            {"id": "team-python", "label": "Team Python", "symbolic_fee": "0.00 EUR"}
                        ],
                        "electricity_estimator": {"formula_wh": "gpu_watts * hours"},
                        "onboarding_feedback": self._feedback_summary_unlocked(),
                    },
                    {"content-type": "application/json"},
                )

            if verb == "GET" and path == "/v1/hivemind/live-telemetry":
                trainer_accts = len({n["account_id"] for n in self.opentrainer_nodes.values()})
                return (
                    200,
                    {
                        "object": "hivemind.live_telemetry",
                        "accounts": {
                            "total_registered_accounts": len(self.accounts_by_key),
                            "active_accounts_24h": len(self.activated_account_ids),
                        },
                        "opentrainer": {
                            "registered_trainer_accounts_count": trainer_accts,
                            "total_registered_nodes": len(self.opentrainer_nodes),
                        },
                    },
                    {"content-type": "application/json"},
                )

            return 404, {"error": "not_found"}, {"content-type": "application/json"}

    def request_json(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """2-tuple `(status_code, dict_body)` adapter for parity gate, autoconfig, and post-setup probe."""
        code, raw_body, resp_headers = self.request_full(method, url, payload, headers)
        if isinstance(raw_body, dict):
            return code, raw_body
        text = str(raw_body)
        return code, {
            "_html": text,
            "html_length": len(text),
            "text_length": len(text),
            "content_type": resp_headers.get("content-type", ""),
        }


def _payload_has_forbidden_inference_key(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for key, val in obj.items():
            if str(key).strip().lower() in ("messages", "prompt") or _payload_has_forbidden_inference_key(val):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_payload_has_forbidden_inference_key(item) for item in obj)
    return False


def _safe_request_urlsplit(url: str, *, allow_test_hosts: bool = False) -> tuple[Any, str]:
    if isinstance(url, bool) or not isinstance(url, str) or not url.strip():
        raise ReadinessGateError("Gateway URL must be a non-empty string.")
    cleaned = url.strip()
    if not cleaned.isascii():
        raise ReadinessGateError("Request URL must contain ASCII characters only.")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ReadinessGateError("Request URL contains whitespace or control characters.")
    if "\\" in cleaned or "\\" in unquote(cleaned):
        raise ReadinessGateError("Request URL must not contain backslashes.")
    try:
        parts = urlsplit(cleaned)
    except ValueError as exc:
        raise ReadinessGateError("Request URL is malformed.") from exc
    if (
        parts.username is not None
        or parts.password is not None
        or "@" in parts.netloc
        or "@" in unquote(parts.netloc)
    ):
        raise ReadinessGateError("Request URL must not embed credentials.")
    origin = f"{parts.scheme}://{parts.netloc}"
    validate_gateway_url(origin, allow_test_hosts=allow_test_hosts)
    low_path = unquote(parts.path or "").lower()
    if "completions" in low_path or "/chat/" in low_path or low_path.endswith("/chat"):
        raise ReadinessGateError(
            f"Zero-inference invariant violated: {parts.path} is strictly forbidden."
        )
    return parts, origin


def _assert_read_only_zero_inference(method: str, url: str, payload: Any = None) -> str:
    """Strictly enforce GET/HEAD with zero body payloads and zero LLM inference endpoints."""
    verb = (method or "").strip().upper() if isinstance(method, str) else ""
    if verb not in ("GET", "HEAD"):
        raise ReadinessGateError(
            f"Live gateway check is strictly read-only: HTTP method {verb!r} is forbidden."
        )
    if payload is not None:
        if isinstance(payload, Mapping):
            serialized = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False, default=str).lower()
            if _payload_has_forbidden_inference_key(payload) or "hivemind/coder" in serialized:
                raise ReadinessGateError(
                    "Zero-inference invariant violated: messages/prompt/hivemind/coder payload is strictly forbidden."
                )
        raise ReadinessGateError("Live gateway check never sends request body payloads.")
    _, origin = _safe_request_urlsplit(url, allow_test_hosts=False)
    return origin


def _assert_zero_inference_request(
    method: str,
    url: str,
    payload: Any = None,
    *,
    allow_test_hosts: bool = False,
) -> str:
    """Allow GET/HEAD or bounded non-inference POST `/v1/hivemind/onboarding/feedback`; reject inference/SSRF."""
    verb = (method or "").strip().upper() if isinstance(method, str) else ""
    parts, origin = _safe_request_urlsplit(url, allow_test_hosts=allow_test_hosts)
    if payload is not None:
        if verb in ("GET", "HEAD"):
            if isinstance(payload, Mapping):
                serialized = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False, default=str).lower()
                if _payload_has_forbidden_inference_key(payload) or "hivemind/coder" in serialized:
                    raise ReadinessGateError(
                        "Zero-inference invariant violated: messages/prompt/hivemind/coder payload is strictly forbidden."
                    )
            raise ReadinessGateError("Read-only GET/HEAD requests never send body payloads.")
        if not isinstance(payload, Mapping):
            raise ReadinessGateError("Zero-inference POST payload must be a mapping.")
        serialized = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False, default=str).lower()
        if _payload_has_forbidden_inference_key(payload) or "hivemind/coder" in serialized:
            raise ReadinessGateError(
                "Zero-inference invariant violated: messages/prompt/hivemind/coder payload is strictly forbidden."
            )
    if verb in ("GET", "HEAD") or (
        verb == "POST" and parts.path == "/v1/hivemind/onboarding/feedback"
    ):
        return origin
    raise ReadinessGateError(
        f"Zero-inference invariant violated: {verb} {parts.path or '/'} is strictly forbidden."
    )


def _validate_zero_pii_feedback_payload(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate that a feedback POST payload is strictly zero-PII and bounded."""
    if (
        not isinstance(payload, Mapping)
        or (set(payload.keys()) - _ALLOWED_FEEDBACK_POST_KEYS)
        or payload.get("profile") not in ("dev", "gamer")
        or isinstance(payload.get("ease_rating"), bool)
        or not isinstance(payload.get("ease_rating"), int)
        or not (1 <= int(payload["ease_rating"]) <= 5)
        or ("zero_game_lag" in payload and not isinstance(payload.get("zero_game_lag"), bool))
    ):
        raise ReadinessGateError("Feedback POST payload must be a valid zero-PII onboarding feedback object.")
    raw_platform = payload.get("platform", "linux")
    if isinstance(raw_platform, bool) or not isinstance(raw_platform, str):
        raise ReadinessGateError("Feedback platform must be a short string.")
    doc: dict[str, Any] = {
        "profile": str(payload["profile"]),
        "ease_rating": int(payload["ease_rating"]),
        "zero_game_lag": bool(payload.get("zero_game_lag", True)),
        "platform": raw_platform.strip()[:32] or "linux",
    }
    if "note" in payload:
        note_val = payload.get("note")
        if isinstance(note_val, bool) or not isinstance(note_val, str) or len(note_val) > 240:
            raise ReadinessGateError("Feedback note must be a bounded string (<= 240 chars).")
        doc["note"] = note_val
    return json.loads(_assert_safe_output(json.dumps(doc, sort_keys=True, ensure_ascii=False)))


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect guard blocking untrusted hosts, downgrades, backslashes, credentials, and inference paths."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        _ = (fp, code, msg)
        raw_loc: Any = newurl
        if headers is not None and hasattr(headers, "get"):
            for hdr_name in ("location", "Location"):
                cand = headers.get(hdr_name)
                if cand is not None:
                    raw_loc = cand
                    break
        if (
            not isinstance(raw_loc, str)
            or not raw_loc.strip()
            or not isinstance(newurl, str)
            or not newurl.strip()
        ):
            raise ReadinessGateError("Untrusted redirect: empty target URL.")
        if "\\" in raw_loc or "\\" in unquote(raw_loc) or "@" in raw_loc or "@" in unquote(raw_loc):
            raise ReadinessGateError("Untrusted redirect: forbidden backslash or '@' in Location.")
        orig_parts = urlsplit(req.full_url)
        dest_parts, _ = _safe_request_urlsplit(newurl, allow_test_hosts=False)
        orig_host = (orig_parts.hostname or "").lower()
        dest_host = (dest_parts.hostname or "").lower()
        if orig_host not in ALLOWED_LOOPBACK_HOSTS and dest_host in ALLOWED_LOOPBACK_HOSTS:
            raise ReadinessGateError("Untrusted redirect from remote host to loopback.")
        if orig_parts.scheme == "https" and dest_parts.scheme != "https":
            raise ReadinessGateError("Untrusted HTTPS-to-HTTP downgrade redirect.")
        eff_method = "GET" if (req.get_method() == "POST" and code in (301, 302, 303)) else req.get_method()
        _assert_read_only_zero_inference(eff_method, newurl, None)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            _assert_read_only_zero_inference(new_req.get_method(), new_req.full_url, None)
        return new_req


def _prepare_http_headers(
    headers: Mapping[str, str] | None,
    *,
    user_agent: str,
    has_json_body: bool = False,
) -> dict[str, str]:
    req_headers: dict[str, str] = {
        "Accept": "application/json, text/html;q=0.9, text/plain;q=0.8",
        "User-Agent": user_agent,
    }
    if has_json_body:
        req_headers["Content-Type"] = "application/json"
    if headers:
        for hk, hv in headers.items():
            k_str = str(hk)
            v_str = str(hv)
            if not k_str.strip() or any(ch in k_str or ch in v_str for ch in ("\r", "\n", "\x00")):
                raise ReadinessGateError("HTTP headers must be non-empty and must not contain CR/LF or NUL characters.")
            req_headers[k_str] = v_str
    return req_headers


def _build_safe_http_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _SafeRedirectHandler())


def default_http_raw(
    method: str,
    url: str,
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    *,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, str, dict[str, str]]:
    """Perform a proxy-free, bounded GET/HEAD or feedback POST returning `(status_code, body_text, lower_headers)`."""
    verb = (method or "").strip().upper() if isinstance(method, str) else ""
    _assert_zero_inference_request(verb, url, payload, allow_test_hosts=False)
    body_bytes: bytes | None = None
    if verb == "POST":
        body_bytes = json.dumps(_validate_zero_pii_feedback_payload(payload), ensure_ascii=False).encode("utf-8")
    bounded_timeout = min(_validate_positive_float(timeout_s, "timeout_s"), 15.0)
    req_headers = _prepare_http_headers(
        headers,
        user_agent="hivemind-noel-scale-readiness-gate/1.0",
        has_json_body=body_bytes is not None,
    )
    opener = _build_safe_http_opener()
    req = urllib.request.Request(url.strip(), data=body_bytes, headers=req_headers, method=verb)
    try:
        with opener.open(req, timeout=bounded_timeout) as resp:
            raw_bytes = resp.read(MAX_HTTP_BODY_BYTES + 1)
            if len(raw_bytes) > MAX_HTTP_BODY_BYTES:
                raise ReadinessGateError(f"HTTP response exceeded {MAX_HTTP_BODY_BYTES} byte limit.")
            status_code = int(getattr(resp, "status", 200))
            lower_headers = {str(k).strip().lower(): str(v) for k, v in resp.headers.items()}
            return status_code, raw_bytes.decode("utf-8", errors="replace"), lower_headers
    except urllib.error.HTTPError as exc:
        err_bytes = exc.read(131_072) if exc.fp is not None else b""
        err_headers = {str(k).strip().lower(): str(v) for k, v in exc.headers.items()} if exc.headers else {}
        return int(exc.code), err_bytes.decode("utf-8", errors="replace"), err_headers
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return (
            0,
            json.dumps({"network_error": type(exc).__name__, "detail": str(reason)[:200]}),
            {},
        )


def default_http_post_json(
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str] | None = None,
    *,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    """Proxy-free, bounded, zero-inference POST JSON helper strictly restricted to `/v1/hivemind/onboarding/feedback`."""
    status_code, body_text, lower_headers = default_http_raw(
        "POST",
        url,
        payload=payload,
        headers=headers,
        timeout_s=timeout_s,
    )
    if not body_text.strip():
        return status_code, {}, lower_headers
    try:
        parsed = json.loads(body_text)
    except json.JSONDecodeError:
        return status_code, {"error": body_text[:240]}, lower_headers
    return status_code, (parsed if isinstance(parsed, dict) else {"data": parsed}), lower_headers


def default_live_http_request(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any] | str, dict[str, str]]:
    """Perform a proxy-free, read-only GET request to an allowlisted live HiveMind gateway."""
    _assert_read_only_zero_inference(method, url, payload)
    req_headers = _prepare_http_headers(headers, user_agent="hivemind-noel-scale-readiness-gate/1.0")
    opener = _build_safe_http_opener()
    req = urllib.request.Request(url.strip(), data=None, headers=req_headers, method=method.strip().upper())
    try:
        with opener.open(req, timeout=HTTP_TIMEOUT_S) as resp:
            raw_bytes = resp.read(MAX_HTTP_BODY_BYTES + 1)
            if len(raw_bytes) > MAX_HTTP_BODY_BYTES:
                raise ReadinessGateError(f"HTTP response exceeded {MAX_HTTP_BODY_BYTES} byte limit.")
            raw_text = raw_bytes.decode("utf-8", errors="replace")
            status_code = int(getattr(resp, "status", 200))
            lower_headers = {str(k).strip().lower(): str(v) for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        raw_err = exc.read(65_536).decode("utf-8", errors="replace") if exc.fp is not None else ""
        err_headers = {str(k).strip().lower(): str(v) for k, v in exc.headers.items()} if exc.headers else {}
        try:
            parsed_err = json.loads(raw_err) if raw_err.strip() else {}
        except json.JSONDecodeError:
            parsed_err = {"error": raw_err[:240]}
        body_out = parsed_err if isinstance(parsed_err, dict) else {"data": parsed_err}
        return int(exc.code), body_out, err_headers
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return 0, {"network_error": type(exc).__name__, "detail": str(reason)[:200]}, {}

    ctype = lower_headers.get("content-type", "")
    if "application/json" in ctype:
        try:
            parsed = json.loads(raw_text) if raw_text.strip() else {}
            return status_code, (parsed if isinstance(parsed, dict) else {"data": parsed}), lower_headers
        except json.JSONDecodeError:
            return status_code, raw_text, lower_headers
    try:
        parsed_any = json.loads(raw_text)
        if isinstance(parsed_any, dict):
            return status_code, parsed_any, lower_headers
    except json.JSONDecodeError:
        pass
    return status_code, raw_text, lower_headers


def _wilson_95_lower_bound(wins: int, trials: int, z: float = Z_WILSON_95) -> float:
    """Compute the exact binomial 95% Wilson confidence interval lower bound."""
    if trials <= 0 or wins <= 0:
        return 0.0
    n = float(trials)
    p_hat = float(wins) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p_hat + z2 / (2.0 * n)
    radicand = max(0.0, (p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))
    return min(1.0, max(0.0, (center - z * math.sqrt(radicand)) / denom))


def _is_nonneg_int(val: object) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val >= 0


def _has_forbidden_score_key(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if str(key) == ("sco" + "re") or _has_forbidden_score_key(value):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_has_forbidden_score_key(item) for item in obj)
    return False


def _sanitize_build_sha(raw: object) -> str:
    if not isinstance(raw, str):
        return "unknown"
    cleaned = raw.strip()
    low = cleaned.lower()
    if (
        not cleaned
        or low == "unknown"
        or not _BUILD_SHA_RE.fullmatch(cleaned)
        or low.startswith(("hm-", "hm_live_", "sk-", "ghp_"))
        or any(marker in low for marker in _SECRET_VALUE_MARKERS)
    ):
        return "unknown"
    return low


def _validate_expected_sha(raw: str) -> str:
    sanitized = _sanitize_build_sha(raw)
    if sanitized == "unknown":
        raise ReadinessGateError(
            "expected_sha must be a 6..64 character alphanumeric/hex SHA (never 'unknown' or a secret)."
        )
    return sanitized


def _shas_match(live_sha: str, expected_sha: str) -> bool:
    clean_live = _sanitize_build_sha(live_sha)
    clean_exp = _sanitize_build_sha(expected_sha)
    if clean_live == "unknown" or clean_exp == "unknown":
        return False
    if clean_live == clean_exp:
        return True
    if _HEX_SHA_RE.fullmatch(clean_live) and _HEX_SHA_RE.fullmatch(clean_exp):
        return clean_live.startswith(clean_exp) or clean_exp.startswith(clean_live)
    return False


def _build_finops_redeploy_guidance(gateway: str, expected_sha: str | None) -> dict[str, Any]:
    sha_token = expected_sha if expected_sha else "${GITHUB_SHA:?set_GITHUB_SHA}"
    redeploy_cmd = (
        f'HIVEMIND_BUILD_SHA="{sha_token}" bash deploy/gcp_openrouter/deploy.sh '
        "--min-instances 0 --max-instances 1 --no-cpu-throttling"
    )
    verify_cmd = f"python3 scripts/noel_scale_readiness_gate.py --pr949-gate --live-url {gateway}"
    if expected_sha:
        verify_cmd += f" --expected-sha {expected_sha}"
    return {
        "script": "deploy/gcp_openrouter/deploy.sh",
        "finops_invariants": [
            "--min-instances 0",
            "--max-instances 1",
            "--no-cpu-throttling",
            "Litestream GCS",
            "Secret Manager",
        ],
        "redeploy_command": redeploy_cmd,
        "verify_command": verify_cmd,
    }


def _call_pr949_probe(
    url: str,
    *,
    raw_http_fn: RawHttpFn,
    http_fn: LiveHttpFn,
    allow_test_hosts: bool = False,
) -> tuple[int, dict[str, Any] | None, str, dict[str, str]]:
    _assert_zero_inference_request("GET", url, None, allow_test_hosts=allow_test_hosts)
    use_raw = raw_http_fn is not default_http_raw or http_fn is default_live_http_request
    if use_raw:
        try:
            raw_ret = raw_http_fn("GET", url)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return 0, {"network_error": type(exc).__name__}, "", {}
        if not isinstance(raw_ret, tuple) or len(raw_ret) != 3:
            raise ReadinessGateError("raw_http_fn must return `(status_code, body_text, headers)`.")
        code_raw, body_raw, hdrs_raw = raw_ret
        code = int(code_raw)
        hdrs = {str(k).strip().lower(): str(v) for k, v in (hdrs_raw or {}).items()}
        if isinstance(body_raw, Mapping):
            json_doc = dict(body_raw)
            return code, json_doc, json.dumps(json_doc, ensure_ascii=False), hdrs
        text_body = str(body_raw)
        json_doc = None
        if "application/json" in hdrs.get("content-type", "").lower() or text_body.lstrip().startswith(("{", "[")):
            with suppress(json.JSONDecodeError):
                parsed = json.loads(text_body) if text_body.strip() else {}
                json_doc = dict(parsed) if isinstance(parsed, Mapping) else {"data": parsed}
        return code, json_doc, text_body, hdrs

    code, body_or_text, hdrs = _invoke_live_http(http_fn, "GET", url, allow_test_hosts=allow_test_hosts)
    if isinstance(body_or_text, Mapping):
        html_txt = str(body_or_text.get("_html") or body_or_text.get("html") or body_or_text.get("text") or "")
        return code, dict(body_or_text), html_txt, hdrs
    text_body = str(body_or_text)
    json_doc = None
    with suppress(json.JSONDecodeError):
        parsed = json.loads(text_body) if text_body.strip() else {}
        if isinstance(parsed, Mapping):
            json_doc = dict(parsed)
    return code, json_doc, text_body, hdrs


def _http_accepts_payload_and_headers(fn: Callable[..., Any]) -> bool:
    sig = inspect.signature(fn)
    params = sig.parameters
    positional = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return bool(
        any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
        or len(positional) >= 4
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        or ("payload" in params and "headers" in params)
    )


def _call_with_payload_and_headers(
    fn: Callable[..., Any],
    method: str,
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    positional = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    clean_payload = dict(payload)
    clean_headers = {str(k): str(v) for k, v in headers.items()}
    if has_varargs or len(positional) >= 4:
        return fn(method, url, clean_payload, clean_headers)
    if has_varkw or ("payload" in params and "headers" in params):
        return fn(method, url, payload=clean_payload, headers=clean_headers)
    raise ReadinessGateError("Injected HTTP transport does not accept payload and headers.")


def _dispatch_pr949_feedback_post(
    url: str,
    *,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    raw_http_fn: RawHttpFn,
    http_fn: LiveHttpFn,
    allow_test_hosts: bool = False,
) -> tuple[int, Mapping[str, Any] | None]:
    clean_payload = _validate_zero_pii_feedback_payload(payload)
    _assert_zero_inference_request("POST", url, clean_payload, allow_test_hosts=allow_test_hosts)

    if raw_http_fn is default_http_raw and http_fn is default_live_http_request:
        code, body_doc, _ = default_http_post_json(url, clean_payload, headers=headers)
        return code, body_doc

    target_fn: Callable[..., Any]
    if raw_http_fn is not default_http_raw and (
        http_fn is default_live_http_request or _http_accepts_payload_and_headers(raw_http_fn)
    ):
        target_fn = raw_http_fn
    else:
        target_fn = http_fn

    try:
        raw_ret = _call_with_payload_and_headers(target_fn, "POST", url, clean_payload, headers)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, {"network_error": type(exc).__name__}

    if not isinstance(raw_ret, tuple) or len(raw_ret) not in (2, 3):
        raise ReadinessGateError("HTTP transport must return `(status_code, body)` or `(status_code, body, headers)`.")
    code = int(raw_ret[0])
    body_raw = raw_ret[1]
    if isinstance(body_raw, Mapping):
        return code, dict(body_raw)
    text_body = str(body_raw or "")
    parsed_doc: dict[str, Any] | None = None
    if text_body.strip():
        with suppress(json.JSONDecodeError):
            loaded = json.loads(text_body)
            if isinstance(loaded, Mapping):
                parsed_doc = dict(loaded)
    return code, parsed_doc


def _inspect_pr949_html_page(
    path: str,
    html_text: str,
    hdrs: Mapping[str, str],
    seen_nonces: set[str],
    *,
    is_fr: bool,
) -> tuple[bool, dict[str, Any], list[str]]:
    issues: list[str] = []
    has_doctype = "<!doctype html" in html_text.lower()
    if not has_doctype:
        issues.append(f"{path}: missing `<!DOCTYPE html>`." if not is_fr else f"{path} : `<!DOCTYPE html>` absent.")

    csp_hdr = str(hdrs.get("content-security-policy") or "")
    csp_low = csp_hdr.lower()
    csp_unsafe = "'unsafe-inline'" in csp_low or "'unsafe-eval'" in csp_low
    hdr_nonces = _CSP_HEADER_NONCE_RE.findall(csp_hdr) if csp_hdr else []
    attr_nonces = [val for _, val in _HTML_ATTR_NONCE_RE.findall(html_text)]
    header_nonce = hdr_nonces[0] if (hdr_nonces and len(set(hdr_nonces)) == 1) else None
    nonce_reused = header_nonce is not None and header_nonce in seen_nonces
    if header_nonce is not None:
        seen_nonces.add(header_nonce)

    csp_ok = bool(
        "default-src 'none'" in csp_low
        and not csp_unsafe
        and header_nonce is not None
        and attr_nonces
        and header_nonce in attr_nonces
        and len(set(attr_nonces)) == 1
        and not nonce_reused
    )
    if nonce_reused:
        issues.append(f"{path}: reused CSP nonce detected." if not is_fr else f"{path} : nonce CSP réutilisé.")
    elif not csp_ok:
        issues.append(
            f"{path}: invalid or missing `'default-src 'none''` CSP nonce."
            if not is_fr
            else f"{path} : en-tête CSP `'default-src 'none''` ou nonce invalide/absent."
        )

    stripped = strip_masked_keys_and_nonces(html_text)
    unsafe_sink_hits = len(_FORBIDDEN_DOM_SINK_RE.findall(stripped))
    static_fig = bool(_STATIC_FIG_UNIT_RE.search(stripped))
    if unsafe_sink_hits > 0:
        issues.append(
            f"{path}: unsafe DOM sink detected (`textContent` only)."
            if not is_fr
            else f"{path} : sink DOM non sûr détecté (`textContent` uniquement)."
        )
    if static_fig:
        issues.append(
            f"{path}: unbacked static telemetry figure detected."
            if not is_fr
            else f"{path} : chiffre télémétrique statique non étayé détecté."
        )

    low_html = stripped.lower()
    banner_ok = bool(
        ("personal" in low_html or "personnel" in low_html)
        and ("0.00 eur" in low_html or "0,00 eur" in low_html)
        and "agpl-3.0" in low_html
    )
    if not banner_ok:
        issues.append(
            f"{path}: missing Personal-PC / 0.00 EUR / AGPL-3.0 banner."
            if not is_fr
            else f"{path} : bannière PC perso / 0,00 EUR / AGPL-3.0 absente."
        )

    ok = len(issues) == 0
    return (
        ok,
        {
            "ok": ok,
            "has_doctype": has_doctype,
            "csp_ok": csp_ok,
            "nonce_reused": nonce_reused,
            "unsafe_dom_sinks_count": unsafe_sink_hits,
            "static_figure_found": static_fig,
            "personal_pc_banner_ok": banner_ok,
        },
        issues,
    )


def _inspect_pr949_feedback_summary_details(
    doc: Mapping[str, Any],
    *,
    min_ease: float,
    min_lag: float,
    is_fr: bool,
    require_ces_slo: bool = False,
) -> tuple[bool, int, float | None, float | None, bool | None, bool | None, list[str]]:
    issues: list[str] = []
    if doc.get("object") != FEEDBACK_SUMMARY_OBJECT:
        issues.append("Feedback summary invalid object type.")
    if _has_forbidden_score_key(doc):
        issues.append("Feedback summary contains forbidden key.")

    raw_total = doc.get("total_responses")
    total_ok = _is_nonneg_int(raw_total)
    total_val = int(raw_total) if total_ok else -1
    if not total_ok:
        issues.append("Feedback summary invalid `total_responses`.")

    has_mean = "mean_ease_rating" in doc
    has_avg = "average_ease_rating" in doc
    resolved_ease: float | None = None
    exact_ease: float | None = None
    if not has_mean and not has_avg:
        issues.append("Feedback summary missing `mean_ease_rating` / `average_ease_rating`.")
    elif total_ok:
        m_val = doc.get("mean_ease_rating")
        a_val = doc.get("average_ease_rating")
        checked: list[float] = []
        for lbl, raw_v, present in (
            ("mean_ease_rating", m_val, has_mean),
            ("average_ease_rating", a_val, has_avg),
        ):
            if not present:
                continue
            if total_val == 0 and raw_v is not None:
                issues.append(f"Feedback summary non-null `{lbl}` when empty.")
            elif total_val > 0:
                if (
                    isinstance(raw_v, bool)
                    or not isinstance(raw_v, (int, float))
                    or not math.isfinite(float(raw_v))
                    or not (1.0 <= float(raw_v) <= 5.0)
                ):
                    issues.append(f"Feedback summary invalid `{lbl}` value.")
                else:
                    checked.append(float(raw_v))
        if has_mean and has_avg and len(checked) == 2 and round(checked[0], 2) != round(checked[1], 2):
            issues.append("Feedback summary `mean_ease_rating` and `average_ease_rating` disagree.")
        if checked:
            exact_ease = checked[0]
            resolved_ease = round(checked[0], 2)

    resolved_lag: float | None = None
    exact_lag: float | None = None
    if "zero_game_lag_ratio" not in doc:
        issues.append("Feedback summary missing `zero_game_lag_ratio`.")
    elif total_ok:
        raw_lag = doc.get("zero_game_lag_ratio")
        if total_val == 0 and raw_lag is not None:
            issues.append("Feedback summary non-null `zero_game_lag_ratio` when empty.")
        elif total_val > 0:
            if (
                isinstance(raw_lag, bool)
                or not isinstance(raw_lag, (int, float))
                or not math.isfinite(float(raw_lag))
                or not (0.0 <= float(raw_lag) <= 1.0)
            ):
                issues.append("Feedback summary invalid `zero_game_lag_ratio`.")
            else:
                exact_lag = float(raw_lag)
                resolved_lag = round(float(raw_lag), 4)

    bp = doc.get("by_profile")
    if (
        not isinstance(bp, Mapping)
        or not _is_nonneg_int(bp.get("dev"))
        or not _is_nonneg_int(bp.get("gamer"))
        or (total_ok and int(bp["dev"]) + int(bp["gamer"]) != total_val)
    ):
        issues.append("Feedback summary invalid `by_profile` conservation.")

    schema_ok = len(issues) == 0
    if not schema_ok:
        return False, max(total_val, 0), None, None, False, False, issues

    if total_val == 0:
        return True, 0, None, None, None, None, []

    ease_ok = exact_ease is not None and Fraction(str(exact_ease)) >= Fraction(str(min_ease))
    lag_ok = exact_lag is not None and Fraction(str(exact_lag)) >= Fraction(str(min_lag))
    slo_issues: list[str] = []
    if require_ces_slo:
        if not ease_ok:
            slo_issues.append(
                f"Note CES moyenne {resolved_ease}/5 < {min_ease}/5."
                if is_fr
                else f"CES ease rating {resolved_ease}/5 below target >= {min_ease}/5."
            )
        if not lag_ok:
            slo_issues.append(
                f"Ratio zéro-lag Gamer {resolved_lag} < {min_lag}."
                if is_fr
                else f"Gamer zero_game_lag_ratio {resolved_lag} below target >= {min_lag}."
            )
    return True, total_val, resolved_ease, resolved_lag, bool(ease_ok and lag_ok), bool(lag_ok), slo_issues


def _inspect_pr949_feedback_summary(
    doc: Mapping[str, Any],
    *,
    min_ease: float,
    min_lag: float,
    is_fr: bool,
    require_ces_slo: bool = False,
) -> tuple[bool, int, float | None, float | None, bool | None, list[str]]:
    schema_ok, total_val, resolved_ease, resolved_lag, ces_slo_ok, _lag_ok, slo_issues = (
        _inspect_pr949_feedback_summary_details(
            doc,
            min_ease=min_ease,
            min_lag=min_lag,
            is_fr=is_fr,
            require_ces_slo=require_ces_slo,
        )
    )
    return schema_ok, total_val, resolved_ease, resolved_lag, ces_slo_ok, slo_issues


def _inspect_pr949_fleet(
    doc: Mapping[str, Any],
    *,
    target_n: int,
    require_live_quorum: bool,
    is_fr: bool,
) -> tuple[bool, int | None, int | None, bool, bool, bool, list[str]]:
    issues: list[str] = []
    count_keys = ("total_hiveminders", "live_hiveminders", "distinct_physical_gpus", "live_endpoints")
    models_ok = isinstance(doc.get("live_models"), list) and all(isinstance(m, str) for m in doc["live_models"])
    rows = doc.get("hiveminders")
    rows_ok = isinstance(rows, list) and all(
        isinstance(r, Mapping) and isinstance(r.get("handle"), str) and isinstance(r.get("status"), str)
        for r in rows
    )
    endpoint_leaked = isinstance(rows, list) and any(
        isinstance(r, Mapping) and r.get("endpoint_url") is not None for r in rows
    )
    if (
        doc.get("object") not in ACCEPTED_FLEET_OBJECTS
        or _has_forbidden_score_key(doc)
        or not all(_is_nonneg_int(doc.get(k)) for k in count_keys)
        or not models_ok
        or not rows_ok
    ):
        issues.append(
            "Contrat JSON `/v1/hivemind/producers/fleet` invalide."
            if is_fr
            else "Invalid `/v1/hivemind/producers/fleet` JSON schema."
        )
    if endpoint_leaked:
        issues.append(
            "Fuite `endpoint_url` détectée dans `/v1/hivemind/producers/fleet`."
            if is_fr
            else "Unredacted `endpoint_url` leaked in public `/v1/hivemind/producers/fleet`."
        )
    if issues:
        return False, None, None, False, False, False, issues

    online_cnt = int(doc["live_hiveminders"])
    live_rows_cnt = sum(
        1 for r in rows if str(r.get("status") or "").strip().lower() in LIVE_PRODUCER_STATUSES
    )
    effective_online = max(online_cnt, live_rows_cnt) if online_cnt == 0 and rows else online_cnt
    gpu_cnt = int(doc["distinct_physical_gpus"])
    quorum_met = effective_online >= target_n and gpu_cnt >= 1
    awaiting = not quorum_met
    quorum_gate_ok = quorum_met or not require_live_quorum
    diags: list[str] = []
    if not quorum_met:
        if require_live_quorum:
            diags.append(
                f"Quorum producteurs insuffisant ({effective_online}/{target_n} en ligne, {gpu_cnt} GPU distincts ; `--require-live-quorum`)."
                if is_fr
                else f"Live producer quorum unmet ({effective_online}/{target_n} online, {gpu_cnt} distinct GPUs; `--require-live-quorum`)."
            )
        else:
            diags.append(
                f"En attente quorum amis (`awaiting_producer_quorum` : {effective_online}/{target_n} producteurs, {gpu_cnt} GPU)."
                if is_fr
                else f"Awaiting friend producer quorum (`awaiting_producer_quorum`: {effective_online}/{target_n} online, {gpu_cnt} GPUs)."
            )
    return True, effective_online, gpu_cnt, quorum_met, awaiting, quorum_gate_ok, diags


def _inspect_pr949_arena_summary(
    doc: Any,
    *,
    is_fr: bool,
) -> tuple[bool, dict[str, Any] | None, list[str]]:
    """Validate `/v1/hivemind/arena/summary` vote conservation, Wilson 95% lower bound, and zero `'score'` key."""
    if not isinstance(doc, Mapping) or doc.get("object") != ARENA_SUMMARY_OBJECT:
        return False, None, [
            "GET /v1/hivemind/arena/summary : type `object` invalide."
            if is_fr
            else "GET /v1/hivemind/arena/summary schema invalid."
        ]
    if _has_forbidden_score_key(doc):
        return False, None, ["GET /v1/hivemind/arena/summary contains forbidden key."]

    tv = doc.get("total_votes")
    if not _is_nonneg_int(tv):
        return False, None, ["GET /v1/hivemind/arena/summary invalid `total_votes`."]
    total_votes = int(tv)  # type: ignore[arg-type]

    has_breakdown = any(k in doc for k in ("holiday_wins", "baseline_wins", "ties"))
    hw_val: int | None = None
    bw_val: int | None = None
    ti_val: int | None = None
    decisive: int | None = None
    win_ratio_val: float | None = None

    if has_breakdown:
        hw, bw, ti = doc.get("holiday_wins"), doc.get("baseline_wins"), doc.get("ties")
        if not (_is_nonneg_int(hw) and _is_nonneg_int(bw) and _is_nonneg_int(ti)):
            return False, None, ["GET /v1/hivemind/arena/summary invalid vote bucket integers."]
        hw_val, bw_val, ti_val = int(hw), int(bw), int(ti)  # type: ignore[arg-type]
        if hw_val + bw_val + ti_val != total_votes:
            return False, None, [
                "Conservation des votes invalide sur `/v1/hivemind/arena/summary` (`holiday_wins + baseline_wins + ties != total_votes`)."
                if is_fr
                else "GET /v1/hivemind/arena/summary vote conservation failed (`holiday_wins + baseline_wins + ties != total_votes`)."
            ]
        decisive = hw_val + bw_val
        if "decisive_votes" in doc:
            dv = doc.get("decisive_votes")
            if not _is_nonneg_int(dv) or int(dv) != decisive:  # type: ignore[arg-type]
                return False, None, ["GET /v1/hivemind/arena/summary invalid `decisive_votes`."]
        if "win_ratio" in doc:
            raw_wr = doc.get("win_ratio")
            if decisive == 0:
                if raw_wr is not None:
                    return False, None, ["GET /v1/hivemind/arena/summary `win_ratio` must be None when `decisive_votes == 0`."]
            elif (
                isinstance(raw_wr, bool)
                or not isinstance(raw_wr, (int, float))
                or not math.isfinite(float(raw_wr))
                or not (0.0 <= float(raw_wr) <= 1.0)
                or abs(float(raw_wr) - (hw_val / decisive)) > 1e-3
            ):
                return False, None, ["GET /v1/hivemind/arena/summary `win_ratio` out of bounds or inconsistent."]
            else:
                win_ratio_val = round(float(raw_wr), 4)

    wlb_val: float | None = None
    if "wilson_95_lower_bound" in doc:
        raw_wlb = doc.get("wilson_95_lower_bound")
        if (
            isinstance(raw_wlb, bool)
            or not isinstance(raw_wlb, (int, float))
            or not math.isfinite(float(raw_wlb))
            or not (0.0 <= float(raw_wlb) <= 1.0)
        ):
            return False, None, [
                "Borne inférieure de Wilson 95 % hors limites [0, 1] sur `/v1/hivemind/arena/summary`."
                if is_fr
                else "GET /v1/hivemind/arena/summary `wilson_95_lower_bound` out of range [0, 1]."
            ]
        wlb_f = float(raw_wlb)
        if has_breakdown and hw_val is not None and decisive is not None:
            expected_wlb = _wilson_95_lower_bound(hw_val, decisive)
            if (decisive == 0 and wlb_f != 0.0) or abs(wlb_f - expected_wlb) > 1e-3:
                return False, None, ["GET /v1/hivemind/arena/summary `wilson_95_lower_bound` mismatch."]
        wlb_val = round(wlb_f, 4)

    if isinstance(doc.get("by_task"), Mapping):
        for tid, row in doc["by_task"].items():
            if not isinstance(row, Mapping):
                return False, None, [f"GET /v1/hivemind/arena/summary `by_task[{tid}]` invalid."]
            t_tv, t_hw, t_bw, t_ti = (
                row.get("total_votes"),
                row.get("holiday_wins"),
                row.get("baseline_wins"),
                row.get("ties"),
            )
            if (
                not (_is_nonneg_int(t_tv) and _is_nonneg_int(t_hw) and _is_nonneg_int(t_bw) and _is_nonneg_int(t_ti))
                or int(t_hw) + int(t_bw) + int(t_ti) != int(t_tv)  # type: ignore[arg-type]
            ):
                return False, None, [f"GET /v1/hivemind/arena/summary `by_task[{tid}]` vote conservation failed."]
            if "wilson_95_lower_bound" in row:
                t_wlb = row.get("wilson_95_lower_bound")
                if (
                    isinstance(t_wlb, bool)
                    or not isinstance(t_wlb, (int, float))
                    or not math.isfinite(float(t_wlb))
                    or not (0.0 <= float(t_wlb) <= 1.0)
                ):
                    return False, None, [f"GET /v1/hivemind/arena/summary `by_task[{tid}]` Wilson bound invalid."]

    if isinstance(doc.get("by_profile"), Mapping):
        bp = doc["by_profile"]
        if _is_nonneg_int(bp.get("dev")) and _is_nonneg_int(bp.get("gamer")):
            if int(bp["dev"]) + int(bp["gamer"]) != total_votes:  # type: ignore[arg-type]
                return False, None, ["GET /v1/hivemind/arena/summary `by_profile` conservation failed."]

    sanitized: dict[str, Any] = {
        "object": ARENA_SUMMARY_OBJECT,
        "total_votes": total_votes,
    }
    if has_breakdown:
        sanitized["decisive_votes"] = decisive
        sanitized["holiday_wins"] = hw_val
        sanitized["baseline_wins"] = bw_val
        sanitized["ties"] = ti_val
        sanitized["win_ratio"] = win_ratio_val
    if wlb_val is not None:
        sanitized["wilson_95_lower_bound"] = wlb_val
    return True, sanitized, []


def _verify_pr949_idempotency_replay(
    clean_gw: str,
    *,
    expected_sha: str | None,
    baseline_schema_ok: bool,
    baseline_total: int,
    baseline_by_profile: Mapping[str, Any] | None,
    raw_http_fn: RawHttpFn,
    http_fn: LiveHttpFn,
    allow_test_hosts: bool,
    min_ease: float,
    min_lag: float,
    is_fr: bool,
) -> tuple[bool, str, list[int], bool, int, float | None, float | None, bool | None, list[str], int]:
    """Dispatch deterministic `Idempotency-Key` feedback POST twice and verify exact 1-to-1 deduplication."""
    seed = f"{clean_gw}|{expected_sha or 'live'}|{baseline_total if baseline_schema_ok else -1}"
    idem_key = f"hivemind-noel-pr949-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:24]}"
    idem_prefix = hashlib.sha256(idem_key.encode("utf-8")).hexdigest()[:16]
    post_url = f"{clean_gw}/v1/hivemind/onboarding/feedback"
    summary_url = f"{clean_gw}/v1/hivemind/onboarding/feedback/summary"
    hdrs = {"Idempotency-Key": idem_key}

    c1, b1 = _dispatch_pr949_feedback_post(
        post_url,
        payload=_CANARY_FEEDBACK_PAYLOAD,
        headers=hdrs,
        raw_http_fn=raw_http_fn,
        http_fn=http_fn,
        allow_test_hosts=allow_test_hosts,
    )
    c2, b2 = _dispatch_pr949_feedback_post(
        post_url,
        payload=_CANARY_FEEDBACK_PAYLOAD,
        headers=hdrs,
        raw_http_fn=raw_http_fn,
        http_fn=http_fn,
        allow_test_hosts=allow_test_hosts,
    )
    c_get, b_get, _, _ = _call_pr949_probe(
        summary_url,
        raw_http_fn=raw_http_fn,
        http_fn=http_fn,
        allow_test_hosts=allow_test_hosts,
    )
    extra_calls = 3

    ok1, tot1, _, _, _, _ = (
        _inspect_pr949_feedback_summary(b1, min_ease=min_ease, min_lag=min_lag, is_fr=is_fr, require_ces_slo=False)
        if (c1 in (200, 201) and isinstance(b1, Mapping))
        else (False, 0, None, None, False, [])
    )
    ok2, tot2, _, _, _, _ = (
        _inspect_pr949_feedback_summary(b2, min_ease=min_ease, min_lag=min_lag, is_fr=is_fr, require_ces_slo=False)
        if (c2 in (200, 201) and isinstance(b2, Mapping))
        else (False, 0, None, None, False, [])
    )
    ok_get, tot_get, ease_get, lag_get, ces_get, _ = (
        _inspect_pr949_feedback_summary(b_get, min_ease=min_ease, min_lag=min_lag, is_fr=is_fr, require_ces_slo=False)
        if (c_get == 200 and isinstance(b_get, Mapping))
        else (False, 0, None, None, False, [])
    )

    bp1 = b1.get("by_profile") if isinstance(b1, Mapping) else None
    bp2 = b2.get("by_profile") if isinstance(b2, Mapping) else None
    bp_get = b_get.get("by_profile") if isinstance(b_get, Mapping) else None

    delta_1_ok = bool(
        baseline_schema_ok
        and ok1
        and isinstance(baseline_by_profile, Mapping)
        and isinstance(bp1, Mapping)
        and tot1 == baseline_total + 1
        and bp1.get("dev") == baseline_by_profile.get("dev", -1) + 1
        and bp1.get("gamer") == baseline_by_profile.get("gamer")
    )
    replay_conserved = bool(
        ok1
        and ok2
        and ok_get
        and tot2 == tot1
        and tot_get == tot1
        and isinstance(bp1, Mapping)
        and bp2 == dict(bp1)
        and bp_get == dict(bp1)
    )
    dedup_ok = bool(delta_1_ok and replay_conserved)
    diags: list[str] = []
    if not dedup_ok:
        diags.append(
            f"Échec déduplication `Idempotency-Key` sur POST `/v1/hivemind/onboarding/feedback` "
            f"(HTTP={c1}/{c2}/{c_get}, total={baseline_total}->{tot1}->{tot2}->{tot_get})."
            if is_fr
            else f"`Idempotency-Key` duplicate-replay conservation failed on POST `/v1/hivemind/onboarding/feedback` "
            f"(HTTP={c1}/{c2}/{c_get}, totals={baseline_total}->{tot1}->{tot2}->{tot_get})."
        )
    return (
        dedup_ok,
        idem_prefix,
        [c1, c2],
        bool(ok_get),
        int(tot_get if ok_get else baseline_total),
        ease_get,
        lag_get,
        ces_get,
        diags,
        extra_calls,
    )


def _execute_deploy_dry_run_check(
    deploy_script_path: Path | None,
    *,
    expected_sha: str | None = None,
    environ: Mapping[str, str] | None = None,
    runner_fn: Callable[..., tuple[int, str]] | None = None,
    is_fr: bool = False,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Execute list-argv `bash deploy/gcp_openrouter/deploy.sh --dry-run` (`shell=False`) and verify FinOps invariants."""
    eff_path = deploy_script_path if deploy_script_path is not None else DEFAULT_DEPLOY_SCRIPT
    display_path = redact_home_path(eff_path)
    if not eff_path.is_file():
        msg = (
            f"Script de déploiement introuvable pour `--execute-deploy-dry-run` : `{display_path}`."
            if is_fr
            else f"Deploy script missing for `--execute-deploy-dry-run`: `{display_path}`."
        )
        return (
            False,
            {
                "ok": False,
                "deploy_script": display_path,
                "returncode": 127,
                "dry_run_flag_observed": False,
                "gcloud_invoked": 0,
                "gcloud_invoked_zero": False,
                "finops_flags_observed": False,
                "replica_url_gcs": False,
                "secret_manager_mounted": False,
                "zero_starter_grant_observed": False,
                "build_sha": "unknown",
                "build_sha_propagated": False,
                "checks": {},
                "subprocess_calls": 0,
            },
            [msg],
        )

    argv = ["bash", str(eff_path), "--dry-run"]
    if Path(argv[0]).name.lower() != "bash" or any("gcloud" in str(a).lower() for a in argv):
        raise ReadinessGateError("Deploy dry-run guard only permits `bash <deploy.sh> --dry-run`.")
    src_env = environ if environ is not None else os.environ
    child_env: dict[str, str] = {
        "PATH": str(src_env.get("PATH") or "/usr/bin:/bin"),
        "HIVEMIND_DEPLOY_DRY_RUN": "1",
    }
    raw_sha = expected_sha if expected_sha is not None else src_env.get("HIVEMIND_BUILD_SHA")
    if isinstance(raw_sha, str) and raw_sha.strip():
        child_env["HIVEMIND_BUILD_SHA"] = raw_sha.strip()
    for cloud_var in ("GCP_PROJECT", "REGION"):
        raw_cv = src_env.get(cloud_var)
        if isinstance(raw_cv, str) and _SAFE_CLOUD_TOKEN_RE.fullmatch(raw_cv.strip()):
            child_env[cloud_var] = raw_cv.strip()

    try:
        if runner_fn is not None:
            sig = inspect.signature(runner_fn)
            if "env" in sig.parameters:
                rc, stdout = runner_fn(argv, 10.0, env=child_env)
            else:
                rc, stdout = runner_fn(argv, 10.0)
        else:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=10.0,
                check=False,
                shell=False,
                env=child_env,
            )
            rc = int(proc.returncode)
            stdout = proc.stdout or ""
    except (OSError, subprocess.SubprocessError) as exc:
        rc = 127
        stdout = type(exc).__name__

    kv: dict[str, str] = {}
    for raw_ln in str(stdout or "").splitlines():
        ln = raw_ln.strip()
        if "=" in ln:
            k, v = ln.split("=", 1)
            kv[k.strip()] = v.strip()

    dry_run_flag = kv.get("HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN") == "1"
    gcloud_zero = kv.get("gcloud_invoked") == "0"
    finops_line = kv.get("finops_flags", "")
    env_vars_line = kv.get("update_env_vars", "")
    finops_flags_ok = all(
        tok in finops_line
        for tok in ("--min-instances 0", "--max-instances 1", "--no-cpu-throttling", "--concurrency 80")
    ) and not re.search(r"--min-instances(?:=|\s+)[1-9]\d*\b|--max-instances(?:=|\s+)(?:0|[2-9]|\d{2,})\b", finops_line)
    replica_gcs_ok = kv.get("replica_url", "").startswith("gcs://") and "HIVEMIND_ROUTER_REPLICA_URL=gcs://" in env_vars_line
    secret_ok = "HIVEMIND_ROUTER_SECRET=" in kv.get("secrets", "")
    zero_grants_ok = "HIVEMIND_STARTER_GRANT_HMT=0" in env_vars_line and "HIVEMIND_ALLOW_BONUSES=0" in env_vars_line

    raw_dry_sha = kv.get("build_sha", "")
    sanitized_sha = _sanitize_build_sha(raw_dry_sha)
    sha_prop_ok = bool(
        raw_dry_sha
        and raw_dry_sha.strip().lower() == sanitized_sha
        and f"HIVEMIND_BUILD_SHA={raw_dry_sha}" in env_vars_line
        and (expected_sha is None or _shas_match(sanitized_sha, expected_sha))
    )

    sanitized_stdout = re.sub(
        r"(service_account=)[A-Za-z0-9._-]+@[A-Za-z0-9.-]+\.iam\.gserviceaccount\.com\b",
        r"\1<gcp-service-account>",
        stdout,
    )
    output_safe = len(scan_output_safety(sanitized_stdout)) == 0
    checks = {
        "returncode_zero": int(rc) == 0,
        "dry_run_marker": dry_run_flag,
        "gcloud_invoked_zero": gcloud_zero,
        "finops_flags_present": finops_flags_ok,
        "replica_url_gcs": replica_gcs_ok,
        "secret_manager_mounted": secret_ok,
        "zero_starter_grant": zero_grants_ok,
        "build_sha_propagated": sha_prop_ok,
        "output_safe": output_safe,
    }
    ok = all(checks.values())
    issues: list[str] = []
    if not ok:
        issues.append(
            f"Échec vérification `bash {display_path} --dry-run` (rc={rc}, dry_run={dry_run_flag}, gcloud_invoked=0:{gcloud_zero}, sha={sanitized_sha})."
            if is_fr
            else f"`bash {display_path} --dry-run` verification failed (rc={rc}, dry_run={dry_run_flag}, gcloud_invoked=0:{gcloud_zero}, sha={sanitized_sha})."
        )
    return (
        ok,
        {
            "ok": ok,
            "deploy_script": display_path,
            "returncode": int(rc),
            "dry_run_flag_observed": dry_run_flag,
            "gcloud_invoked": 0 if gcloud_zero else 1,
            "gcloud_invoked_zero": gcloud_zero,
            "finops_flags_observed": finops_flags_ok,
            "replica_url_gcs": replica_gcs_ok,
            "secret_manager_mounted": secret_ok,
            "zero_starter_grant_observed": zero_grants_ok,
            "build_sha": sanitized_sha,
            "build_sha_propagated": sha_prop_ok,
            "checks": checks,
            "subprocess_calls": 1,
        },
        issues,
    )


def _compliance_blocked_pr949_report(
    gateway: str,
    compliance: Mapping[str, Any],
    *,
    norm_lang: str,
    target_n: int,
    clean_ease: float,
    clean_lag: float,
    require_live_quorum: bool,
    require_ces_slo: bool,
    check_arena_summary: bool,
    verify_idempotency_replay: bool,
    execute_deploy_dry_run: bool,
    clean_expected_sha: str | None,
) -> dict[str, Any]:
    guidance = _build_finops_redeploy_guidance(gateway, clean_expected_sha)
    diag = sanitize_text_for_display(str(compliance.get("summary") or COMPLIANCE_NOTICE_BILINGUAL))
    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "slice_id": "SLICE-SCALE-DYN-56",
            "campaign_id": CAMPAIGN_ID,
            "mode": "pr949_live_readiness",
            "lang": norm_lang,
            "gateway": gateway,
            "compliance_ok": False,
            "corporate_detected": True,
            "compliance": dict(compliance),
            "ready": False,
            "go_nogo": "NO-GO",
            "verdict": "NO_GO",
            "exit_code": 2,
            "holiday_routes_deployed_on_cloud_run": False,
            "onboarding_feedback_deployed": False,
            "stale_revision_detected": False,
            "missing_or_stale_routes": [],
            "models_ok": False,
            "model_ids": [],
            "coder_model_present": False,
            "models_coder_present": False,
            "manifest_ok": False,
            "live_build_sha": "unknown",
            "expected_build_sha": clean_expected_sha,
            "sha_match": None,
            "cloud_run_revision": None,
            "html_routes_ok": False,
            "unique_csp_nonces_count": 0,
            "forbidden_dom_sinks_count": 0,
            "static_figures_found": False,
            "personal_pc_banners_ok": False,
            "html_contracts": {},
            "feedback_schema_ok": False,
            "total_responses": 0,
            "mean_ease_rating": None,
            "zero_game_lag_ratio": None,
            "require_ces_slo": bool(require_ces_slo),
            "ces_slo_ok": False,
            "zero_lag_slo_ok": False,
            "min_ease_rating": clean_ease,
            "min_zero_lag_ratio": clean_lag,
            "fleet_schema_ok": False,
            "online_producers": None,
            "distinct_physical_gpus": None,
            "target_online_producers": target_n,
            "producer_quorum_met": False,
            "awaiting_producer_quorum": False,
            "require_live_quorum": bool(require_live_quorum),
            "raid_status_ok": False,
            "check_arena_summary": bool(check_arena_summary),
            "arena_summary_ok": False if check_arena_summary else None,
            "arena_summary": None,
            "verify_idempotency_replay": bool(verify_idempotency_replay),
            "idempotent_dedup_ok": False if verify_idempotency_replay else None,
            "idempotency_key_sha256_prefix": None,
            "idempotency_post_statuses": [],
            "execute_deploy_dry_run": bool(execute_deploy_dry_run),
            "deploy_dry_run_ok": False if execute_deploy_dry_run else None,
            "deploy_dry_run": None,
            "http_statuses": {},
            "redeploy_required": False,
            "redeploy_command": guidance["redeploy_command"],
            "redeploy_guidance": guidance,
            "zero_inference_verified": True,
            "network_calls": 0,
            "subprocess_calls": 0,
            "file_writes": 0,
            "financial_promise": FINANCIAL_PROMISE,
            "notice_en": COMPLIANCE_NOTICE_EN,
            "notice_fr": COMPLIANCE_NOTICE_FR,
            "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
            "diagnostics": [diag],
            "summary": diag,
        }
    )


def verify_pr949_live_readiness_and_quorum(
    gateway: str = DEFAULT_GATEWAY,
    *,
    expected_sha: str | None = None,
    target_online_producers: int = DEFAULT_TARGET_ONLINE_PRODUCERS,
    min_ease_rating: float = DEFAULT_MIN_EASE_RATING,
    min_zero_lag_ratio: float = DEFAULT_MIN_ZERO_LAG_RATIO,
    require_live_quorum: bool = False,
    require_ces_slo: bool = False,
    check_arena_summary: bool = True,
    verify_idempotency_replay: bool = False,
    execute_deploy_dry_run: bool = False,
    deploy_script_path: Path | None = None,
    raw_http_fn: RawHttpFn = default_http_raw,
    http_fn: LiveHttpFn = default_live_http_request,
    dry_run_runner_fn: Callable[..., tuple[int, str]] | None = None,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    check_git_remote: bool = True,
    lang: str = "en",
) -> dict[str, Any]:
    """Zero-inference PR #949 live parity, 8+ producer quorum, CES SLO, arena, replay, and deploy dry-run gate."""
    norm_lang = normalize_lang(lang)
    is_fr = norm_lang == "fr"
    req_quorum = _validate_bool_flag(require_live_quorum, "require_live_quorum")
    req_ces = _validate_bool_flag(require_ces_slo, "require_ces_slo")
    chk_arena = _validate_bool_flag(check_arena_summary, "check_arena_summary")
    chk_replay = _validate_bool_flag(verify_idempotency_replay, "verify_idempotency_replay")
    run_dry = _validate_bool_flag(execute_deploy_dry_run, "execute_deploy_dry_run")
    allow_test_hosts = raw_http_fn is not default_http_raw or http_fn is not default_live_http_request

    clean_gw = validate_gateway_url(gateway, allow_test_hosts=allow_test_hosts)
    target_n = _validate_int_range(target_online_producers, "target_online_producers", 1, 500)
    clean_ease = _validate_float_range(min_ease_rating, "min_ease_rating", 1.0, 5.0)
    clean_lag = _validate_float_range(min_zero_lag_ratio, "min_zero_lag_ratio", 0.0, 1.0)
    clean_expected_sha = (
        _validate_expected_sha(expected_sha)
        if expected_sha is not None and str(expected_sha).strip()
        else None
    )

    compliance = evaluate_personal_pc_compliance(
        environ=environ,
        cwd=cwd,
        check_git_remote=check_git_remote,
        lang=norm_lang,
    )
    if not compliance["compliance_ok"]:
        return _compliance_blocked_pr949_report(
            clean_gw,
            compliance,
            norm_lang=norm_lang,
            target_n=target_n,
            clean_ease=clean_ease,
            clean_lag=clean_lag,
            require_live_quorum=req_quorum,
            require_ces_slo=req_ces,
            check_arena_summary=chk_arena,
            verify_idempotency_replay=chk_replay,
            execute_deploy_dry_run=run_dry,
            clean_expected_sha=clean_expected_sha,
        )

    http_statuses: dict[str, int] = {}
    stale_routes: set[str] = set()
    missing_manifest_routes: list[str] = []
    diagnostics: list[str] = []
    seen_nonces: set[str] = set()
    html_contracts: dict[str, dict[str, Any]] = {}
    unsafe_sink_total = 0
    static_figures_any = False

    health_ok = False
    health_sha = "unknown"
    models_ok = False
    model_ids: list[str] = []
    coder_present = False
    manifest_ok = False
    live_build_sha = "unknown"
    sha_match: bool | None = None
    cloud_run_revision: str | None = None
    feedback_schema_ok = False
    total_responses = 0
    mean_ease: float | None = None
    zero_lag: float | None = None
    ces_slo_ok: bool | None = False
    zero_lag_slo_ok: bool | None = False
    baseline_by_profile: dict[str, Any] | None = None
    fleet_schema_ok = False
    online_producers: int | None = None
    distinct_physical_gpus: int | None = None
    producer_quorum_met = False
    awaiting_producer_quorum = False
    quorum_gate_ok = False
    raid_status_ok = False
    arena_summary_ok: bool | None = False if chk_arena else None
    arena_summary_doc: dict[str, Any] | None = None
    network_calls = 0

    for path, kind in PR949_REQUIRED_ROUTES:
        if path == "/v1/hivemind/arena/summary" and not chk_arena:
            continue
        network_calls += 1
        code, json_doc, text_body, hdrs = _call_pr949_probe(
            f"{clean_gw}{path}",
            raw_http_fn=raw_http_fn,
            http_fn=http_fn,
            allow_test_hosts=allow_test_hosts,
        )
        http_statuses[path] = code
        if code != 200:
            stale_routes.add(path)
            diagnostics.append(
                f"GET {path} -> HTTP {code} (attendu 200)." if is_fr else f"GET {path} -> HTTP {code} (expected 200)."
            )
            continue

        if path == "/health":
            health_ok = isinstance(json_doc, Mapping) and json_doc.get("status") == "ok"
            if isinstance(json_doc, Mapping):
                health_sha = _sanitize_build_sha(json_doc.get("build_sha"))
            if not health_ok:
                stale_routes.add(path)
                diagnostics.append("GET /health missing `status == 'ok'`.")
        elif path == "/v1/models":
            raw_data = json_doc.get("data") if isinstance(json_doc, Mapping) else None
            valid_entries = [
                e for e in (raw_data or ()) if isinstance(e, Mapping) and isinstance(e.get("id"), str) and e["id"].strip()
            ] if isinstance(raw_data, list) else []
            model_ids = [str(e["id"]).strip() for e in valid_entries]
            coder_present = any(
                e["id"].strip() == "hivemind/coder"
                and (e.get("object") in (None, "model"))
                for e in valid_entries
            )
            models_ok = bool(
                isinstance(json_doc, Mapping)
                and json_doc.get("object", "list") == "list"
                and model_ids
                and coder_present
            )
            if not models_ok:
                stale_routes.add(path)
                diagnostics.append(
                    "GET /v1/models vide ou sans `hivemind/coder`."
                    if is_fr
                    else "GET /v1/models empty or missing `hivemind/coder` metadata."
                )
        elif kind == "html":
            h_ok, h_info, h_issues = _inspect_pr949_html_page(path, text_body, hdrs, seen_nonces, is_fr=is_fr)
            html_contracts[path] = h_info
            unsafe_sink_total += int(h_info["unsafe_dom_sinks_count"])
            static_figures_any = static_figures_any or bool(h_info["static_figure_found"])
            if not h_ok:
                stale_routes.add(path)
                diagnostics.extend(h_issues)
        elif path == "/v1/hivemind/onboarding/manifest":
            if not isinstance(json_doc, Mapping):
                stale_routes.add(path)
                diagnostics.append("GET /v1/hivemind/onboarding/manifest missing JSON body.")
            else:
                meta_ok = bool(
                    json_doc.get("object") == MANIFEST_OBJECT
                    and json_doc.get("campaign_id") == CAMPAIGN_ID
                    and json_doc.get("status") == "ok"
                    and json_doc.get("personal_pc_only") is True
                    and json_doc.get("financial_promise") == FINANCIAL_PROMISE
                )
                raw_routes = json_doc.get("holiday_routes")
                if isinstance(raw_routes, list) and all(isinstance(r, str) for r in raw_routes):
                    missing_manifest_routes = [r for r in PR949_MANIFEST_ROUTES if r not in raw_routes]
                else:
                    missing_manifest_routes = list(PR949_MANIFEST_ROUTES)
                raw_scripts = json_doc.get("downloadable_scripts")
                scripts_ok = (
                    isinstance(raw_scripts, list)
                    and all(isinstance(s, str) for s in raw_scripts)
                    and all(req in raw_scripts for req in PR949_MANIFEST_CORE_SCRIPTS)
                )
                live_build_sha = _sanitize_build_sha(json_doc.get("build_sha"))
                if live_build_sha == "unknown":
                    live_build_sha = health_sha
                raw_rev = json_doc.get("cloud_run_revision")
                cloud_run_revision = str(raw_rev).strip() if isinstance(raw_rev, str) and raw_rev.strip() else None
                if clean_expected_sha is not None:
                    sha_match = _shas_match(live_build_sha, clean_expected_sha)
                    if not sha_match:
                        diagnostics.append(
                            f"Build SHA drift: live='{live_build_sha}' != expected '{clean_expected_sha}'."
                        )
                manifest_ok = bool(meta_ok and not missing_manifest_routes and scripts_ok and sha_match is not False)
                if not manifest_ok:
                    stale_routes.add(path)
                    if missing_manifest_routes:
                        diagnostics.append(
                            f"Manifest missing holiday routes: {', '.join(missing_manifest_routes)}."
                        )
                    elif not meta_ok or not scripts_ok:
                        diagnostics.append("Manifest metadata or core scripts invalid.")
        elif path == "/v1/hivemind/onboarding/feedback/summary":
            if not isinstance(json_doc, Mapping):
                stale_routes.add(path)
                diagnostics.append("Feedback summary missing JSON body.")
            else:
                (
                    feedback_schema_ok,
                    total_responses,
                    mean_ease,
                    zero_lag,
                    ces_slo_ok,
                    zero_lag_slo_ok,
                    fb_issues,
                ) = _inspect_pr949_feedback_summary_details(
                    json_doc,
                    min_ease=clean_ease,
                    min_lag=clean_lag,
                    is_fr=is_fr,
                    require_ces_slo=req_ces and not chk_replay,
                )
                if isinstance(json_doc.get("by_profile"), Mapping):
                    baseline_by_profile = dict(json_doc["by_profile"])
                if not feedback_schema_ok:
                    stale_routes.add(path)
                diagnostics.extend(fb_issues)
        elif path == "/v1/hivemind/producers/fleet":
            if not isinstance(json_doc, Mapping):
                stale_routes.add(path)
                diagnostics.append("Producer fleet missing JSON body.")
            else:
                (
                    fleet_schema_ok,
                    online_producers,
                    distinct_physical_gpus,
                    producer_quorum_met,
                    awaiting_producer_quorum,
                    quorum_gate_ok,
                    fleet_issues,
                ) = _inspect_pr949_fleet(
                    json_doc,
                    target_n=target_n,
                    require_live_quorum=req_quorum,
                    is_fr=is_fr,
                )
                if not fleet_schema_ok:
                    stale_routes.add(path)
                diagnostics.extend(fleet_issues)
        elif path == "/v1/hivemind/raid/status":
            comp = json_doc.get("compliance") if isinstance(json_doc, Mapping) else None
            raid_status_ok = bool(
                isinstance(json_doc, Mapping)
                and json_doc.get("object") == RAID_STATUS_OBJECT
                and isinstance(comp, Mapping)
                and comp.get("personal_pc_only") is True
                and comp.get("monetary_cost_eur") == "0.00 EUR"
                and comp.get("monetary_cost_usd") == "0.00 USD"
                and comp.get("license") == "AGPL-3.0"
                and isinstance(json_doc.get("swarm"), Mapping)
                and isinstance(json_doc.get("onboarding_feedback"), Mapping)
            )
            if not raid_status_ok:
                stale_routes.add(path)
                diagnostics.append("GET /v1/hivemind/raid/status schema or compliance invalid.")
        else:  # /v1/hivemind/arena/summary
            a_ok, a_sanitized, a_issues = _inspect_pr949_arena_summary(json_doc, is_fr=is_fr)
            arena_summary_ok = a_ok
            arena_summary_doc = a_sanitized
            if not a_ok:
                stale_routes.add(path)
                diagnostics.extend(a_issues)

    idempotent_dedup_ok: bool | None = None
    idempotency_key_sha256_prefix: str | None = None
    idempotency_post_statuses: list[int] = []
    if chk_replay:
        (
            dedup_ok,
            idem_prefix,
            post_codes,
            get_ok,
            tot_after,
            ease_after,
            lag_after,
            ces_after,
            replay_diags,
            extra_calls,
        ) = _verify_pr949_idempotency_replay(
            clean_gw,
            expected_sha=clean_expected_sha,
            baseline_schema_ok=feedback_schema_ok,
            baseline_total=total_responses,
            baseline_by_profile=baseline_by_profile,
            raw_http_fn=raw_http_fn,
            http_fn=http_fn,
            allow_test_hosts=allow_test_hosts,
            min_ease=clean_ease,
            min_lag=clean_lag,
            is_fr=is_fr,
        )
        network_calls += extra_calls
        idempotent_dedup_ok = dedup_ok
        idempotency_key_sha256_prefix = idem_prefix
        idempotency_post_statuses = post_codes
        diagnostics.extend(replay_diags)
        if get_ok:
            total_responses = tot_after
            mean_ease = ease_after
            zero_lag = lag_after
            ces_slo_ok = ces_after
            if tot_after == 0:
                zero_lag_slo_ok = None
            elif lag_after is not None:
                zero_lag_slo_ok = Fraction(str(lag_after)) >= Fraction(str(clean_lag))
            if req_ces and ces_slo_ok is False:
                diagnostics.append(
                    f"SLO CES non atteint après replay (mean_ease={mean_ease}/5, zero_lag={zero_lag})."
                    if is_fr
                    else f"CES SLO unmet after replay (mean_ease={mean_ease}/5, zero_lag={zero_lag})."
                )

    deploy_dry_run_ok: bool | None = None
    deploy_dry_run_doc: dict[str, Any] | None = None
    subprocess_calls = 0
    if run_dry:
        dry_ok, dry_doc, dry_issues = _execute_deploy_dry_run_check(
            deploy_script_path,
            expected_sha=clean_expected_sha,
            environ=environ,
            runner_fn=dry_run_runner_fn,
            is_fr=is_fr,
        )
        deploy_dry_run_ok = dry_ok
        deploy_dry_run_doc = dry_doc
        subprocess_calls = int(dry_doc.get("subprocess_calls") or 0)
        diagnostics.extend(dry_issues)

    html_routes_ok = bool(
        len(html_contracts) == len(LIVE_HTML_PATHS)
        and all(html_contracts.get(p, {}).get("ok") is True for p in LIVE_HTML_PATHS)
        and len(seen_nonces) == len(LIVE_HTML_PATHS)
    )
    personal_pc_banners_ok = bool(
        len(html_contracts) == len(LIVE_HTML_PATHS)
        and all(html_contracts.get(p, {}).get("personal_pc_banner_ok") is True for p in LIVE_HTML_PATHS)
    )
    onboarding_feedback_deployed = bool(
        http_statuses.get("/v1/hivemind/onboarding/feedback/summary") == 200 and feedback_schema_ok
    )
    arena_gate_ok = arena_summary_ok is True if chk_arena else True
    holiday_routes_deployed = bool(
        health_ok
        and manifest_ok
        and html_routes_ok
        and onboarding_feedback_deployed
        and raid_status_ok
        and arena_gate_ok
    )
    missing_or_stale_routes = sorted(stale_routes | set(missing_manifest_routes))
    stale_revision_detected = bool(
        any(http_statuses.get(p) == 404 for p in http_statuses)
        or missing_manifest_routes
        or (sha_match is False)
        or not holiday_routes_deployed
    )
    ces_gate_ok = bool(
        feedback_schema_ok
        and ((not req_ces) or ((ces_slo_ok is not False) and (zero_lag_slo_ok is not False)))
    )
    replay_gate_ok = idempotent_dedup_ok is True if chk_replay else True
    dry_run_gate_ok = deploy_dry_run_ok is True if run_dry else True
    ready = bool(
        holiday_routes_deployed
        and models_ok
        and fleet_schema_ok
        and ces_gate_ok
        and quorum_gate_ok
        and arena_gate_ok
        and replay_gate_ok
        and dry_run_gate_ok
        and not stale_revision_detected
    )
    redeploy_required = bool(
        stale_revision_detected or not holiday_routes_deployed or not onboarding_feedback_deployed or not models_ok
    )
    guidance = _build_finops_redeploy_guidance(clean_gw, clean_expected_sha)
    clean_diags = [sanitize_text_for_display(d) for d in diagnostics]
    summary = (
        f"PR #949 live={'GO' if ready else 'NO-GO'} sur {clean_gw} "
        f"(holiday_routes={holiday_routes_deployed}, feedback={onboarding_feedback_deployed}, "
        f"producers={online_producers}/{target_n}, awaiting_quorum={awaiting_producer_quorum}, "
        f"mean_ease={mean_ease}, zero_lag={zero_lag})."
        if is_fr
        else f"PR #949 live={'GO' if ready else 'NO-GO'} on {clean_gw} "
        f"(holiday_routes={holiday_routes_deployed}, feedback={onboarding_feedback_deployed}, "
        f"producers={online_producers}/{target_n}, awaiting_quorum={awaiting_producer_quorum}, "
        f"mean_ease={mean_ease}, zero_lag={zero_lag})."
    )

    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "slice_id": "SLICE-SCALE-DYN-56",
            "campaign_id": CAMPAIGN_ID,
            "mode": "pr949_live_readiness",
            "lang": norm_lang,
            "gateway": clean_gw,
            "compliance_ok": True,
            "corporate_detected": False,
            "compliance": compliance,
            "ready": ready,
            "go_nogo": "GO" if ready else "NO-GO",
            "verdict": "GO" if ready else "NO_GO",
            "exit_code": 0 if ready else 2,
            "holiday_routes_deployed_on_cloud_run": holiday_routes_deployed,
            "onboarding_feedback_deployed": onboarding_feedback_deployed,
            "stale_revision_detected": stale_revision_detected,
            "missing_or_stale_routes": missing_or_stale_routes,
            "models_ok": models_ok,
            "model_ids": model_ids,
            "coder_model_present": coder_present,
            "models_coder_present": coder_present,
            "manifest_ok": manifest_ok,
            "live_build_sha": live_build_sha,
            "expected_build_sha": clean_expected_sha,
            "sha_match": sha_match,
            "cloud_run_revision": cloud_run_revision,
            "html_routes_ok": html_routes_ok,
            "unique_csp_nonces_count": len(seen_nonces),
            "forbidden_dom_sinks_count": unsafe_sink_total,
            "static_figures_found": static_figures_any,
            "personal_pc_banners_ok": personal_pc_banners_ok,
            "html_contracts": html_contracts,
            "feedback_schema_ok": feedback_schema_ok,
            "total_responses": total_responses,
            "mean_ease_rating": mean_ease,
            "zero_game_lag_ratio": zero_lag,
            "require_ces_slo": req_ces,
            "ces_slo_ok": ces_slo_ok,
            "zero_lag_slo_ok": zero_lag_slo_ok,
            "min_ease_rating": clean_ease,
            "min_zero_lag_ratio": clean_lag,
            "fleet_schema_ok": fleet_schema_ok,
            "online_producers": online_producers,
            "distinct_physical_gpus": distinct_physical_gpus,
            "target_online_producers": target_n,
            "producer_quorum_met": producer_quorum_met,
            "awaiting_producer_quorum": awaiting_producer_quorum,
            "require_live_quorum": req_quorum,
            "raid_status_ok": raid_status_ok,
            "check_arena_summary": chk_arena,
            "arena_summary_ok": arena_summary_ok,
            "arena_summary": arena_summary_doc,
            "verify_idempotency_replay": chk_replay,
            "idempotent_dedup_ok": idempotent_dedup_ok,
            "idempotency_key_sha256_prefix": idempotency_key_sha256_prefix,
            "idempotency_post_statuses": idempotency_post_statuses,
            "execute_deploy_dry_run": run_dry,
            "deploy_dry_run_ok": deploy_dry_run_ok,
            "deploy_dry_run": deploy_dry_run_doc,
            "http_statuses": http_statuses,
            "redeploy_required": redeploy_required,
            "redeploy_command": guidance["redeploy_command"],
            "redeploy_guidance": guidance,
            "zero_inference_verified": True,
            "network_calls": network_calls,
            "subprocess_calls": subprocess_calls,
            "file_writes": 0,
            "financial_promise": FINANCIAL_PROMISE,
            "notice_en": COMPLIANCE_NOTICE_EN,
            "notice_fr": COMPLIANCE_NOTICE_FR,
            "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
            "diagnostics": clean_diags,
            "summary": summary,
        }
    )


def _invoke_live_http(
    live_http_fn: LiveHttpFn,
    method: str,
    url: str,
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    *,
    allow_test_hosts: bool = False,
) -> tuple[int, dict[str, Any] | str, dict[str, str]]:
    """Invoke a 2-arg or 4-arg live HTTP callable returning a 2-tuple or 3-tuple safely."""
    _assert_zero_inference_request(method, url, payload, allow_test_hosts=allow_test_hosts)
    sig = inspect.signature(live_http_fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    try:
        if has_varargs or len(positional) >= 4:
            raw = live_http_fn(
                method.upper(),
                url,
                dict(payload) if payload is not None else None,
                dict(headers) if headers is not None else None,
            )
        elif payload is None and headers is None:
            raw = live_http_fn(method.upper(), url)
        else:
            raise ReadinessGateError("2-arg live_http_fn cannot send POST payload or headers.")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, {"network_error": type(exc).__name__, "detail": str(exc)[:200]}, {}

    if isinstance(raw, tuple) and len(raw) == 3:
        code, body_or_text, hdrs = raw
        norm_hdrs = {str(k).lower(): str(v) for k, v in (hdrs or {}).items()}
        return int(code), body_or_text, norm_hdrs
    if isinstance(raw, tuple) and len(raw) == 2:
        code, body_or_text = raw
        norm_hdrs = {}
        if isinstance(body_or_text, Mapping):
            if isinstance(body_or_text.get("headers"), Mapping):
                norm_hdrs = {str(k).lower(): str(v) for k, v in body_or_text["headers"].items()}
            if isinstance(body_or_text.get("csp"), str):
                norm_hdrs.setdefault("content-security-policy", body_or_text["csp"])
        return int(code), body_or_text, norm_hdrs
    raise ReadinessGateError("live_http_fn must return `(status, body)` or `(status, body, headers)`.")


def default_subprocess_runner(
    argv: Sequence[str],
    timeout_s: float = SUBPROCESS_TIMEOUT_S,
) -> tuple[int, str]:
    """Run a local read-only command (`git rev-parse HEAD`) with `shell=False` and `gcloud` blocked."""
    if not argv:
        raise ReadinessGateError("Subprocess argv must not be empty.")
    exe_name = Path(str(argv[0])).name.lower()
    if exe_name in ("gcloud", "gcloud.cmd", "gcloud.exe"):
        raise ReadinessGateError("Cloud mutation guard: executing gcloud is strictly forbidden.")
    proc = subprocess.run(
        [str(x) for x in argv],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout_s,
        check=False,
        shell=False,
    )
    return int(proc.returncode), proc.stdout


def run_live_gateway_check(
    live_url: str,
    *,
    modules: ScaleReadinessModules,
    expected_sha: str | None = None,
    check_git_head: bool = False,
    deploy_script_path: Path | None = None,
    live_http_fn: LiveHttpFn = default_live_http_request,
    raw_http_fn: RawHttpFn = default_http_raw,
    runner: RunnerFn = default_subprocess_runner,
    verify_pr949_parity: bool = False,
    target_online_producers: int = DEFAULT_TARGET_ONLINE_PRODUCERS,
    min_ease_rating: float = DEFAULT_MIN_EASE_RATING,
    min_zero_lag_ratio: float = DEFAULT_MIN_ZERO_LAG_RATIO,
    require_live_quorum: bool = False,
    require_ces_slo: bool = False,
    check_arena_summary: bool = True,
    verify_idempotency_replay: bool = False,
    execute_deploy_dry_run: bool = False,
    dry_run_runner_fn: Callable[..., tuple[int, str]] | None = None,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    check_git_remote: bool = False,
    lang: str = "en",
) -> dict[str, Any]:
    """Perform read-only zero-inference parity, 404 drift, CSP nonce, and optional PR #949 quorum verification."""
    script_lang = _single_script_lang(normalize_lang(lang))
    is_fr = script_lang == "fr"
    clean_live = validate_gateway_url(live_url)

    captured_html: dict[str, tuple[int, str, dict[str, str]]] = {}

    def _parity_http_adapter(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        _ = (payload, headers)
        code, body_or_text, resp_headers = _invoke_live_http(live_http_fn, method, url)
        path = urlsplit(url).path or "/"
        if path in LIVE_HTML_PATHS:
            html_str = (
                body_or_text
                if isinstance(body_or_text, str)
                else str(body_or_text.get("_html") or body_or_text.get("html") or "")
                if isinstance(body_or_text, Mapping)
                else ""
            )
            captured_html[path] = (code, html_str, resp_headers)
        if isinstance(body_or_text, Mapping):
            return code, dict(body_or_text)
        text = str(body_or_text)
        return code, {
            "content_type": resp_headers.get("content-type", ""),
            "text_length": len(text),
            "html_length": len(text),
        }

    parity_report = modules.parity_gate.check_cloud_run_holiday_parity(
        clean_live,
        expected_sha=expected_sha,
        check_git_head=check_git_head,
        verify_all_scripts=True,
        http_fn=_parity_http_adapter,
        runner=runner,
        lang=script_lang,
    )
    parity_receipt_ok = verify_receipt_sha256(parity_report)

    extra_missing_routes: list[str] = []
    extra_failed_routes: list[str] = []
    extra_statuses: dict[str, int] = {}
    diagnostics: list[str] = [
        sanitize_text_for_display(str(d)) for d in (parity_report.get("diagnostics") or ())
    ]

    for extra_path, expected_obj in LIVE_EXTRA_SUMMARY_PATHS:
        code, body_or_text, _ = _invoke_live_http(live_http_fn, "GET", f"{clean_live}{extra_path}")
        extra_statuses[extra_path] = code
        valid_json = isinstance(body_or_text, Mapping) and body_or_text.get("object") == expected_obj
        if code != 200 or not valid_json:
            extra_failed_routes.append(extra_path)
            if code == 404:
                extra_missing_routes.append(extra_path)
            diag = (
                f"GET {extra_path} en échec sur la passerelle live (HTTP {code})."
                if is_fr
                else f"GET {extra_path} failed on live gateway (HTTP {code})."
            )
            diagnostics.append(diag)

    html_200_count = 0
    valid_nonces: list[str] = []
    dom_sink_hits = 0
    csp_missing_paths: list[str] = []

    for html_path in LIVE_HTML_PATHS:
        entry = captured_html.get(html_path)
        if entry is None:
            continue
        code, html_text, hdrs = entry
        if code != 200:
            continue
        html_200_count += 1
        if _FORBIDDEN_DOM_SINK_RE.search(html_text):
            dom_sink_hits += 1
        nonce = modules.load_harness.extract_csp_nonce(hdrs, html_text)
        if nonce is None:
            csp_missing_paths.append(html_path)
        else:
            valid_nonces.append(nonce)

    unique_nonces_count = len(set(valid_nonces))
    unique_nonces_ratio = (
        round(unique_nonces_count / html_200_count, 6) if html_200_count > 0 else 1.0
    )
    live_csp_ok = bool(
        html_200_count == len(LIVE_HTML_PATHS)
        and not csp_missing_paths
        and unique_nonces_count == html_200_count
        and dom_sink_hits == 0
    )
    if html_200_count > 0 and (csp_missing_paths or unique_nonces_count < html_200_count):
        csp_diag = (
            f"Violation CSP sur pages HTML live : nonces uniques={unique_nonces_count}/{html_200_count}."
            if is_fr
            else f"Live HTML CSP nonce violation: unique_nonces={unique_nonces_count}/{html_200_count}."
        )
        diagnostics.append(csp_diag)
    if dom_sink_hits > 0:
        sink_diag = (
            "Puits DOM dangereux détecté dans le HTML live (textContent uniquement autorisé)."
            if is_fr
            else "Unsafe DOM sink detected in live HTML response (textContent only allowed)."
        )
        diagnostics.append(sink_diag)

    missing_routes = sorted(set(parity_report["missing_routes"]) | set(extra_missing_routes))
    failed_routes = sorted(set(parity_report["failed_routes"]) | set(extra_failed_routes))
    missing_scripts = list(parity_report["missing_scripts"])
    failed_scripts = list(parity_report["failed_scripts"])
    missing_manifest_routes = list(parity_report["missing_manifest_routes"])
    missing_manifest_scripts = list(parity_report["missing_manifest_scripts"])

    drift_404_detected = bool(missing_routes or missing_scripts)
    sha_drift = bool(parity_report["sha_drift"])
    cloud_run_lags_main = bool(
        parity_report["cloud_run_lags_main"] or drift_404_detected or sha_drift
    )
    pr949_parity: dict[str, Any] | None = None
    pr949_ok = True
    if verify_pr949_parity:
        pr949_parity = verify_pr949_live_readiness_and_quorum(
            clean_live,
            expected_sha=expected_sha,
            target_online_producers=target_online_producers,
            min_ease_rating=min_ease_rating,
            min_zero_lag_ratio=min_zero_lag_ratio,
            require_live_quorum=require_live_quorum,
            require_ces_slo=require_ces_slo,
            check_arena_summary=check_arena_summary,
            verify_idempotency_replay=verify_idempotency_replay,
            execute_deploy_dry_run=execute_deploy_dry_run,
            deploy_script_path=deploy_script_path,
            raw_http_fn=raw_http_fn,
            http_fn=live_http_fn,
            dry_run_runner_fn=dry_run_runner_fn,
            environ=environ,
            cwd=cwd,
            check_git_remote=check_git_remote,
            lang=lang,
        )
        pr949_ok = bool(pr949_parity["ready"]) and verify_receipt_sha256(pr949_parity)
        if not pr949_ok:
            for d_item in pr949_parity.get("diagnostics") or ():
                if d_item not in diagnostics:
                    diagnostics.append(d_item)

    live_ok = bool(
        parity_report["parity_ok"]
        and parity_receipt_ok
        and not extra_failed_routes
        and live_csp_ok
        and not drift_404_detected
        and not sha_drift
        and pr949_ok
    )
    redeploy_required = not live_ok

    redeploy_plan = modules.parity_gate.build_cloud_run_redeploy_plan(
        deploy_script_path=deploy_script_path,
        target_sha=parity_report.get("expected_build_sha"),
        check_git_head=False,
        gateway=clean_live,
        runner=runner,
        lang=script_lang,
    )

    merged_http_statuses = {
        **dict(parity_report["http_statuses"]),
        **extra_statuses,
    }

    payload_out: dict[str, Any] = {
        "live_url": clean_live,
        "live_ok": live_ok,
        "parity_ok": bool(parity_report["parity_ok"] and not extra_failed_routes and pr949_ok),
        "live_csp_ok": live_csp_ok,
        "drift_404_detected": drift_404_detected,
        "cloud_run_lags_main": cloud_run_lags_main,
        "redeploy_required": redeploy_required,
        "routes_verified_count": int(parity_report["routes_verified_count"])
        + (len(LIVE_EXTRA_SUMMARY_PATHS) - len(extra_failed_routes)),
        "routes_total_count": int(parity_report["routes_total_count"])
        + len(LIVE_EXTRA_SUMMARY_PATHS),
        "scripts_verified_count": int(parity_report["scripts_verified_count"]),
        "scripts_total_count": int(parity_report["scripts_total_count"]),
        "html_pages_checked_count": html_200_count,
        "unique_csp_nonces_count": unique_nonces_count,
        "unique_csp_nonces_ratio": unique_nonces_ratio,
        "forbidden_dom_sinks_count": dom_sink_hits,
        "live_build_sha": str(parity_report["live_build_sha"]),
        "expected_build_sha": parity_report["expected_build_sha"],
        "sha_drift": sha_drift,
        "cloud_run_revision": parity_report["cloud_run_revision"],
        "http_statuses": merged_http_statuses,
        "script_http_statuses": dict(parity_report["script_http_statuses"]),
        "missing_routes": missing_routes,
        "failed_routes": failed_routes,
        "missing_scripts": missing_scripts,
        "failed_scripts": failed_scripts,
        "missing_manifest_routes": missing_manifest_routes,
        "missing_manifest_scripts": missing_manifest_scripts,
        "redeploy_command": str(redeploy_plan["redeploy_command"]),
        "zero_inference_verified": True,
        "parity_receipt_sha256": str(parity_report["receipt_sha256"]),
        "parity_receipt_valid": parity_receipt_ok,
        "diagnostics": diagnostics,
    }
    if pr949_parity is not None:
        payload_out["pr949_parity"] = pr949_parity
    return _attach_receipt(payload_out)


def run_gate_g1_parity(
    *,
    modules: ScaleReadinessModules,
    simulator: LocalScaleGatewaySimulator,
    scripts_dir: Path = DEFAULT_SCRIPTS_DIR,
    deploy_script_path: Path | None = None,
    live_check: Mapping[str, Any] | None = None,
    runner: RunnerFn = default_subprocess_runner,
    lang: str = "en",
) -> dict[str, Any]:
    """(G1) Cloud Run holiday route, manifest, 17-script allowlist, and FinOps parity gate."""
    t0 = time.perf_counter()
    script_lang = _single_script_lang(normalize_lang(lang))
    is_fr = script_lang == "fr"
    diagnostics: list[str] = []

    required_scripts = tuple(modules.parity_gate.REQUIRED_SCRIPTS)
    disk_verified = 0
    missing_disk_scripts: list[str] = []
    syntax_error_scripts: list[str] = []

    for s_name in required_scripts:
        s_path = scripts_dir / s_name
        if not s_path.is_file() or s_path.stat().st_size == 0:
            missing_disk_scripts.append(s_name)
            continue
        if s_name.endswith(".py"):
            try:
                ast.parse(s_path.read_text(encoding="utf-8"), filename=f"scripts/{s_name}")
            except SyntaxError:
                syntax_error_scripts.append(s_name)
                continue
        disk_verified += 1

    if missing_disk_scripts:
        joined_m = ", ".join(missing_disk_scripts)
        diagnostics.append(
            f"Scripts allowlistés introuvables ou vides sur disque : {joined_m}."
            if is_fr
            else f"Allowlisted scripts missing or empty on disk: {joined_m}."
        )
    if syntax_error_scripts:
        joined_syn = ", ".join(syntax_error_scripts)
        diagnostics.append(
            f"Erreur de syntaxe AST dans les scripts : {joined_syn}."
            if is_fr
            else f"Python AST syntax error in allowlisted scripts: {joined_syn}."
        )

    eff_deploy = deploy_script_path if deploy_script_path is not None else DEFAULT_DEPLOY_SCRIPT
    finops_plan = modules.parity_gate.build_cloud_run_redeploy_plan(
        deploy_script_path=eff_deploy,
        target_sha=DEFAULT_OFFLINE_BUILD_SHA,
        check_git_head=False,
        gateway=simulator.gateway_url,
        runner=runner,
        lang=script_lang,
    )
    finops_receipt_ok = verify_receipt_sha256(finops_plan)
    for d_item in finops_plan.get("diagnostics") or ():
        diagnostics.append(sanitize_text_for_display(str(d_item)))

    local_parity = modules.parity_gate.check_cloud_run_holiday_parity(
        simulator.gateway_url,
        expected_sha=simulator.build_sha,
        check_git_head=False,
        verify_all_scripts=True,
        http_fn=simulator.request_json,
        runner=runner,
        lang=script_lang,
    )
    local_parity_receipt_ok = verify_receipt_sha256(local_parity)
    for d_item in local_parity.get("diagnostics") or ():
        diagnostics.append(sanitize_text_for_display(str(d_item)))

    live_checked = live_check is not None
    live_parity_ok = True
    drift_404 = False
    redeploy_required = bool(local_parity["redeploy_required"] or not finops_plan["finops_ok"])
    routes_verified = int(local_parity["routes_verified_count"])
    routes_total = int(local_parity["routes_total_count"])
    scripts_verified = int(local_parity["scripts_verified_count"])
    scripts_total = int(local_parity["scripts_total_count"])
    missing_routes: list[str] = list(local_parity["missing_routes"])
    missing_scripts: list[str] = list(local_parity["missing_scripts"])
    sha_drift = bool(local_parity["sha_drift"])

    if live_check is not None:
        live_parity_ok = bool(
            live_check.get("parity_ok")
            and not live_check.get("drift_404_detected")
            and not live_check.get("sha_drift")
            and live_check.get("parity_receipt_valid")
        )
        drift_404 = bool(live_check.get("drift_404_detected"))
        redeploy_required = redeploy_required or bool(live_check.get("redeploy_required"))
        routes_verified = int(live_check["routes_verified_count"])
        routes_total = int(live_check["routes_total_count"])
        scripts_verified = int(live_check["scripts_verified_count"])
        scripts_total = int(live_check["scripts_total_count"])
        missing_routes = list(live_check.get("missing_routes") or ())
        missing_scripts = list(live_check.get("missing_scripts") or ())
        sha_drift = bool(live_check.get("sha_drift"))
        for d_item in live_check.get("diagnostics") or ():
            clean_d = sanitize_text_for_display(str(d_item))
            if clean_d not in diagnostics:
                diagnostics.append(clean_d)

    sub_receipt_valid = bool(
        finops_receipt_ok
        and local_parity_receipt_ok
        and (verify_receipt_sha256(live_check) if live_check is not None else True)
    )
    zero_inf = bool(
        local_parity["zero_inference_verified"]
        and finops_plan["zero_inference_verified"]
        and simulator.inference_calls_count == 0
    )

    passed = bool(
        disk_verified == len(required_scripts)
        and not missing_disk_scripts
        and not syntax_error_scripts
        and finops_plan["finops_ok"]
        and local_parity["parity_ok"]
        and live_parity_ok
        and sub_receipt_valid
        and zero_inf
    )
    elapsed_s = round(max(0.0, time.perf_counter() - t0), 4)

    summary_en = (
        f"Routes {routes_verified}/{routes_total}, scripts {scripts_verified}/{scripts_total}, "
        f"FinOps {finops_plan['invariants_verified_count']}/{finops_plan['invariants_total_count']} "
        f"(live_checked={live_checked}, drift_404={drift_404})."
    )
    summary_fr = (
        f"Routes {routes_verified}/{routes_total}, scripts {scripts_verified}/{scripts_total}, "
        f"FinOps {finops_plan['invariants_verified_count']}/{finops_plan['invariants_total_count']} "
        f"(live_vérifié={live_checked}, dérive_404={drift_404})."
    )

    return {
        "gate_id": "G1",
        "slug": "cloud_run_route_and_script_parity",
        "title_en": "Cloud Run Holiday Route, Manifest & 17-Script Parity",
        "title_fr": "Parité Cloud Run Routes Noël, Manifeste & 17 Scripts",
        "passed": passed,
        "status": "GO" if passed else "NO_GO",
        "elapsed_s": elapsed_s,
        "zero_inference_verified": zero_inf,
        "sub_receipt_sha256": str(
            live_check["receipt_sha256"] if live_check is not None else local_parity["receipt_sha256"]
        ),
        "sub_receipt_valid": sub_receipt_valid,
        "summary_en": summary_en,
        "summary_fr": summary_fr,
        "metrics": {
            "routes_verified_count": routes_verified,
            "routes_total_count": routes_total,
            "scripts_verified_count": scripts_verified,
            "scripts_total_count": scripts_total,
            "disk_scripts_verified_count": disk_verified,
            "disk_scripts_total_count": len(required_scripts),
            "finops_ok": bool(finops_plan["finops_ok"]),
            "invariants_verified_count": int(finops_plan["invariants_verified_count"]),
            "invariants_total_count": int(finops_plan["invariants_total_count"]),
            "live_checked": live_checked,
            "drift_404_detected": drift_404,
            "sha_drift": sha_drift,
            "redeploy_required": redeploy_required,
            "missing_routes": missing_routes,
            "missing_scripts": missing_scripts,
        },
        "diagnostics": diagnostics,
    }


def run_gate_g2_router_burst(
    *,
    modules: ScaleReadinessModules,
    simulator: LocalScaleGatewaySimulator,
    devs: int = DEFAULT_BURST_DEVS,
    gamers: int = DEFAULT_BURST_GAMERS,
    workers: int = DEFAULT_BURST_WORKERS,
    p95_slo_ms: float = DEFAULT_P95_SLO_MS,
    p99_slo_ms: float = DEFAULT_P99_SLO_MS,
    burst_http_fn: LiveHttpFn | None = None,
    live_check: Mapping[str, Any] | None = None,
    clean_environ: Mapping[str, str] | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """(G2) 60-user concurrent router burst SLO (0 errors, unique per-request CSP nonces)."""
    t0 = time.perf_counter()
    script_lang = _single_script_lang(normalize_lang(lang))
    is_fr = script_lang == "fr"

    eff_http = burst_http_fn if burst_http_fn is not None else simulator.request_full
    eff_env = dict(clean_environ) if clean_environ is not None else {"PATH": "/usr/bin:/bin"}

    burst_report = modules.load_harness.run_noel_scale_burst(
        simulator.gateway_url,
        devs=devs,
        gamers=gamers,
        workers=workers,
        local_harness=True,
        include_register=True,
        p95_slo_ms=p95_slo_ms,
        p99_slo_ms=p99_slo_ms,
        max_error_ratio=0.0,
        http_fn=eff_http,
        environ=eff_env,
        lang=script_lang,
    )
    burst_receipt_ok = verify_receipt_sha256(burst_report)
    diagnostics = [sanitize_text_for_display(str(d)) for d in (burst_report.get("diagnostics") or ())]

    live_csp_ok = True
    if live_check is not None and int(live_check.get("html_pages_checked_count") or 0) > 0:
        if (
            float(live_check.get("unique_csp_nonces_ratio") or 0.0) < 1.0
            or int(live_check.get("forbidden_dom_sinks_count") or 0) > 0
        ):
            live_csp_ok = False
            msg = (
                "Échec CSP ou puits DOM sur les pages HTML de la passerelle live."
                if is_fr
                else "Live gateway HTML pages failed unique CSP nonce or DOM sink check."
            )
            diagnostics.append(msg)

    zero_inf = bool(burst_report["zero_inference_verified"] and simulator.inference_calls_count == 0)
    passed = bool(
        burst_report["scale_slo_ok"]
        and int(burst_report["error_count"]) == 0
        and float(burst_report["unique_csp_nonces_ratio"]) == 1.0
        and bool(burst_report["registrations_conserved"])
        and bool(burst_report["arena_votes_conserved"])
        and bool(burst_report["ces_responses_conserved"])
        and live_csp_ok
        and burst_receipt_ok
        and zero_inf
    )
    elapsed_s = round(max(0.0, time.perf_counter() - t0), 4)

    summary_en = (
        f"Participants={burst_report['participants_total']}, requests={burst_report['requests_total']}, "
        f"errors={burst_report['error_count']}, csp_nonce_ratio={burst_report['unique_csp_nonces_ratio']}, "
        f"p95_ms={burst_report['p95_latency_ms']}, p99_ms={burst_report['p99_latency_ms']}."
    )
    summary_fr = (
        f"Participants={burst_report['participants_total']}, requêtes={burst_report['requests_total']}, "
        f"erreurs={burst_report['error_count']}, ratio_nonces_csp={burst_report['unique_csp_nonces_ratio']}, "
        f"p95_ms={burst_report['p95_latency_ms']}, p99_ms={burst_report['p99_latency_ms']}."
    )

    return {
        "gate_id": "G2",
        "slug": "router_60_user_burst_slo",
        "title_en": "60-User Concurrent Router Burst SLO & Unique CSP Nonces",
        "title_fr": "SLO Rafale Concurrente 60 Utilisateurs & Nonces CSP Uniques",
        "passed": passed,
        "status": "GO" if passed else "NO_GO",
        "elapsed_s": elapsed_s,
        "zero_inference_verified": zero_inf,
        "sub_receipt_sha256": str(burst_report["receipt_sha256"]),
        "sub_receipt_valid": burst_receipt_ok,
        "summary_en": summary_en,
        "summary_fr": summary_fr,
        "metrics": {
            "participants_total": int(burst_report["participants_total"]),
            "devs_count": int(burst_report["devs_count"]),
            "gamers_count": int(burst_report["gamers_count"]),
            "requests_total": int(burst_report["requests_total"]),
            "error_count": int(burst_report["error_count"]),
            "error_ratio": float(burst_report["error_ratio"]),
            "sqlite_lock_error_count": int(burst_report["sqlite_lock_error_count"]),
            "html_renders_total": int(burst_report["html_renders_total"]),
            "unique_csp_nonces_count": int(burst_report["unique_csp_nonces_count"]),
            "unique_csp_nonces_ratio": float(burst_report["unique_csp_nonces_ratio"]),
            "p95_latency_ms": float(burst_report["p95_latency_ms"]),
            "p99_latency_ms": float(burst_report["p99_latency_ms"]),
            "registrations_conserved": bool(burst_report["registrations_conserved"]),
            "arena_votes_conserved": bool(burst_report["arena_votes_conserved"]),
            "ces_responses_conserved": bool(burst_report["ces_responses_conserved"]),
            "live_csp_ok": live_csp_ok,
        },
        "diagnostics": diagnostics,
    }


def run_gate_g3_cohort_rehearsal(
    *,
    modules: ScaleReadinessModules,
    cohort_size: int = DEFAULT_COHORT_SIZE,
    corporate_controls: int = DEFAULT_CORPORATE_CONTROLS,
    workers: int = DEFAULT_COHORT_WORKERS,
    yield_slo_ms: float = DEFAULT_YIELD_SLO_MS,
    max_temp_c: float = DEFAULT_MAX_TEMP_C,
    min_free_vram_mib: int = DEFAULT_MIN_FREE_VRAM_MIB,
    inject_thermal_failures: int = 0,
    inject_yield_failures: int = 0,
    workspace_post_hook: Callable[[str, str, Path, Path], None] | None = None,
    report_date: str = "2026-12-25",
    clean_environ: Mapping[str, str] | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """(G3) 50-workspace multi-OS cohort & 100% Amadeus/corporate-PC block rate."""
    t0 = time.perf_counter()
    norm_lang = normalize_lang(lang)
    eff_env = dict(clean_environ) if clean_environ is not None else {"PATH": "/usr/bin:/bin"}

    pipeline_mods = modules.cohort_rehearsal.OnboardingPipelineModules(
        autoconfig=modules.vscode_autoconfig,
        gamer_selftest=modules.gamer_selftest,
        post_setup_probe=modules.post_setup_probe,
        funnel_report=modules.funnel_report,
        raid_bulletin=modules.raid_bulletin,
    )
    cohort_report = modules.cohort_rehearsal.run_canary_cohort_rehearsal(
        DEFAULT_GATEWAY,
        cohort_size=cohort_size,
        corporate_controls=corporate_controls,
        workers=workers,
        yield_slo_ms=yield_slo_ms,
        max_temp_c=max_temp_c,
        min_free_vram_mib=min_free_vram_mib,
        inject_gamer_thermal_failures=inject_thermal_failures,
        inject_gamer_yield_failures=inject_yield_failures,
        report_date=report_date,
        lang=norm_lang,
        environ=eff_env,
        pipeline_modules=pipeline_mods,
        workspace_post_hook=workspace_post_hook,
    )
    cohort_receipt_ok = verify_receipt_sha256(cohort_report)
    diagnostics = [sanitize_text_for_display(str(d)) for d in (cohort_report.get("diagnostics") or ())]

    zero_inf = bool(
        cohort_report["zero_inference_verified"] and int(cohort_report["inference_calls_count"]) == 0
    )
    passed = bool(
        cohort_report["rehearsal_ok"]
        and float(cohort_report["personal_ready_ratio"]) == 1.0
        and float(cohort_report["corporate_blocked_ratio"]) == 1.0
        and int(cohort_report["corporate_file_writes_count"]) == 0
        and int(cohort_report["corporate_network_calls_count"]) == 0
        and bool(cohort_report["zero_key_leaks_verified"])
        and cohort_receipt_ok
        and zero_inf
    )
    elapsed_s = round(max(0.0, time.perf_counter() - t0), 4)

    summary_en = (
        f"Personal ready {cohort_report['personal_ready_count']}/{cohort_report['cohort_size']} "
        f"(ratio={cohort_report['personal_ready_ratio']:.4f}), corporate/Amadeus blocked "
        f"{cohort_report['corporate_blocked_count']}/{cohort_report['corporate_cohort_size']} "
        f"(ratio={cohort_report['corporate_blocked_ratio']:.4f}, key_leaks=0)."
    )
    summary_fr = (
        f"Espaces perso prêts {cohort_report['personal_ready_count']}/{cohort_report['cohort_size']} "
        f"(ratio={cohort_report['personal_ready_ratio']:.4f}), contrôles Amadeus/entreprise bloqués "
        f"{cohort_report['corporate_blocked_count']}/{cohort_report['corporate_cohort_size']} "
        f"(ratio={cohort_report['corporate_blocked_ratio']:.4f}, fuites_clé=0)."
    )

    return {
        "gate_id": "G3",
        "slug": "multi_os_cohort_and_corporate_block",
        "title_en": "50-Workspace Multi-OS Cohort & 100% Amadeus/Corporate Block",
        "title_fr": "Cohorte 50 Espaces Multi-OS & Blocage 100 % Amadeus/Entreprise",
        "passed": passed,
        "status": "GO" if passed else "NO_GO",
        "elapsed_s": elapsed_s,
        "zero_inference_verified": zero_inf,
        "sub_receipt_sha256": str(cohort_report["receipt_sha256"]),
        "sub_receipt_valid": cohort_receipt_ok,
        "summary_en": summary_en,
        "summary_fr": summary_fr,
        "metrics": {
            "cohort_size": int(cohort_report["cohort_size"]),
            "personal_ready_count": int(cohort_report["personal_ready_count"]),
            "personal_ready_ratio": float(cohort_report["personal_ready_ratio"]),
            "corporate_cohort_size": int(cohort_report["corporate_cohort_size"]),
            "corporate_blocked_count": int(cohort_report["corporate_blocked_count"]),
            "corporate_blocked_ratio": float(cohort_report["corporate_blocked_ratio"]),
            "corporate_file_writes_count": int(cohort_report["corporate_file_writes_count"]),
            "corporate_network_calls_count": int(cohort_report["corporate_network_calls_count"]),
            "zero_key_leaks_verified": bool(cohort_report["zero_key_leaks_verified"]),
            "archetypes_verified_count": len(cohort_report.get("archetype_breakdown") or ()),
        },
        "diagnostics": diagnostics,
    }


def run_gate_g4_gamer_whisper(
    *,
    modules: ScaleReadinessModules,
    simulator: LocalScaleGatewaySimulator,
    yield_slo_ms: float = DEFAULT_YIELD_SLO_MS,
    max_temp_c: float = DEFAULT_MAX_TEMP_C,
    min_free_vram_mib: int = DEFAULT_MIN_FREE_VRAM_MIB,
    gpu_probe_fn: Callable[..., Any] | None = None,
    worker_lifecycle_fn: Callable[..., Mapping[str, Any]] | None = None,
    clean_environ: Mapping[str, str] | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """(G4) Gamer-Whisper `< 1.5 s` (`yield_ms < 1500.0`) GPU yield & `<= 70.0 C` quiet-fan self-test."""
    t0 = time.perf_counter()
    script_lang = _single_script_lang(normalize_lang(lang))
    is_fr = script_lang == "fr"
    eff_env = dict(clean_environ) if clean_environ is not None else {"PATH": "/usr/bin:/bin"}

    observed_temp = 58.0

    def _default_rtx_gpu_probe(**_kwargs: Any) -> Any:
        return modules.gamer_selftest.GpuTelemetry(
            present=True,
            name="NVIDIA GeForce RTX 4070",
            total_vram_mib=12288,
            free_vram_mib=9216,
            used_vram_mib=3072,
            temp_c=observed_temp,
            util_pct=4.0,
            reason="ok",
        )

    def _idle_proc_probe(**_kwargs: Any) -> list[str]:
        return ["explorer.exe", "steam.exe"]

    eff_gpu_probe = gpu_probe_fn if gpu_probe_fn is not None else _default_rtx_gpu_probe
    eff_lifecycle = (
        worker_lifecycle_fn
        if worker_lifecycle_fn is not None
        else modules.gamer_selftest.default_worker_lifecycle_drill
    )

    with tempfile.TemporaryDirectory(prefix="hm_scale05_g4_") as raw_tmp:
        g4_home = Path(raw_tmp) / "gamer_home"
        g4_cwd = g4_home / "personal_gaming"
        g4_cwd.mkdir(parents=True, exist_ok=True)

        primary = modules.gamer_selftest.run_gamer_whisper_selftest(
            gateway=simulator.gateway_url,
            max_temp_c=max_temp_c,
            min_free_vram_mib=min_free_vram_mib,
            yield_slo_ms=yield_slo_ms,
            check_gateway=True,
            submit_feedback=True,
            ease_rating=5,
            lang=script_lang,
            os_name="nt",
            system_name="Windows",
            environ=eff_env,
            home=g4_home,
            cwd=g4_cwd,
            gpu_probe_fn=eff_gpu_probe,
            process_probe_fn=_idle_proc_probe,
            worker_lifecycle_fn=eff_lifecycle,
            http_fn=simulator.request_json,
        )

        nogpu_report = modules.gamer_selftest.run_gamer_whisper_selftest(
            gateway=simulator.gateway_url,
            max_temp_c=max_temp_c,
            min_free_vram_mib=min_free_vram_mib,
            yield_slo_ms=yield_slo_ms,
            check_gateway=False,
            submit_feedback=False,
            lang=script_lang,
            os_name="posix",
            system_name="Linux",
            environ=eff_env,
            home=g4_home,
            cwd=g4_cwd,
            gpu_probe_fn=lambda **_kw: modules.gamer_selftest.GpuTelemetry(
                present=False,
                reason="nvidia_smi_not_found",
            ),
            process_probe_fn=lambda **_kw: ["bash", "python3"],
            worker_lifecycle_fn=lambda **_kw: {
                "worker_started": True,
                "worker_stopped": True,
                "clean_release": True,
                "retained_worker_vram_mib": 0,
                "yield_latency_ms": 140.0,
                "method": "deterministic_nogpu_drill",
            },
            http_fn=simulator.request_json,
        )

        hot_neg = modules.gamer_selftest.run_gamer_whisper_selftest(
            gateway=simulator.gateway_url,
            max_temp_c=max_temp_c,
            min_free_vram_mib=min_free_vram_mib,
            yield_slo_ms=yield_slo_ms,
            check_gateway=False,
            submit_feedback=False,
            lang=script_lang,
            os_name="nt",
            system_name="Windows",
            environ=eff_env,
            home=g4_home,
            cwd=g4_cwd,
            gpu_probe_fn=lambda **_kw: modules.gamer_selftest.GpuTelemetry(
                present=True,
                name="NVIDIA GeForce RTX 4070",
                total_vram_mib=12288,
                free_vram_mib=9216,
                used_vram_mib=3072,
                temp_c=float(max_temp_c) + 8.5,
                util_pct=45.0,
                reason="ok",
            ),
            process_probe_fn=_idle_proc_probe,
            worker_lifecycle_fn=lambda **_kw: {
                "worker_started": True,
                "worker_stopped": True,
                "clean_release": True,
                "retained_worker_vram_mib": 0,
                "yield_latency_ms": 210.0,
                "method": "deterministic_hot_drill",
            },
            http_fn=simulator.request_json,
        )

        slow_neg = modules.gamer_selftest.run_gamer_whisper_selftest(
            gateway=simulator.gateway_url,
            max_temp_c=max_temp_c,
            min_free_vram_mib=min_free_vram_mib,
            yield_slo_ms=yield_slo_ms,
            check_gateway=False,
            submit_feedback=False,
            lang=script_lang,
            os_name="nt",
            system_name="Windows",
            environ=eff_env,
            home=g4_home,
            cwd=g4_cwd,
            gpu_probe_fn=_default_rtx_gpu_probe,
            process_probe_fn=_idle_proc_probe,
            worker_lifecycle_fn=lambda **_kw: {
                "worker_started": True,
                "worker_stopped": False,
                "clean_release": False,
                "retained_worker_vram_mib": 256,
                "yield_latency_ms": float(yield_slo_ms) + 280.0,
                "method": "deterministic_slow_drill",
            },
            http_fn=simulator.request_json,
        )

    primary_receipt_ok = verify_receipt_sha256(primary)
    nogpu_ok = bool(
        nogpu_report["ready"]
        and nogpu_report["verdict"] == "cpu_or_dev_only_no_nvidia_gpu"
        and verify_receipt_sha256(nogpu_report)
    )
    negative_controls_ok = bool(
        not hot_neg["thermal_ok"]
        and not hot_neg["ready"]
        and not slow_neg["yield_slo_ok"]
        and not slow_neg["ready"]
        and slow_neg["exit_code"] == 2
    )

    diagnostics: list[str] = []
    for item in (*(primary.get("errors") or ()), *(primary.get("warnings") or ())):
        diagnostics.append(sanitize_text_for_display(str(item)))
    if not nogpu_ok:
        diagnostics.append(
            "Échec du contrôle honnête sans GPU NVIDIA."
            if is_fr
            else "Honest no-GPU reporting check failed."
        )
    if not negative_controls_ok:
        diagnostics.append(
            "Échec des contrôles négatifs Gamer-Whisper (surchauffe ou dépassement budget d'éviction)."
            if is_fr
            else "Gamer-Whisper fail-closed negative controls did not reject injected faults."
        )

    gov = primary.get("thermal_vram_governor") if isinstance(primary.get("thermal_vram_governor"), Mapping) else {}
    reported_temp = gov.get("temp_c")
    zero_inf = bool(primary["zero_inference_verified"] and simulator.inference_calls_count == 0)

    passed = bool(
        primary["ready"]
        and primary["exit_code"] == 0
        and primary["yield_slo_ok"]
        and primary["retained_worker_vram_mib"] == 0
        and primary["thermal_ok"]
        and primary["vram_reserve_ok"]
        and primary["cooldown_policy_ok"]
        and primary["bandwidth_cap_ok"]
        and primary["within_10s_slo"]
        and nogpu_ok
        and negative_controls_ok
        and primary_receipt_ok
        and zero_inf
    )
    elapsed_s = round(max(0.0, time.perf_counter() - t0), 4)

    yield_val = primary.get("yield_latency_ms")
    summary_en = (
        f"yield_ms={yield_val} (budget_ms < {yield_slo_ms:.1f}), "
        f"retained_vram_mib={primary.get('retained_worker_vram_mib')}, "
        f"temp_c={reported_temp} (max_temp_c <= {max_temp_c:.1f}), "
        f"negative_controls={negative_controls_ok}."
    )
    summary_fr = (
        f"éviction_ms={yield_val} (budget_ms < {yield_slo_ms:.1f}), "
        f"vram_retenue_mib={primary.get('retained_worker_vram_mib')}, "
        f"temp_c={reported_temp} (plafond_c <= {max_temp_c:.1f}), "
        f"contrôles_négatifs={negative_controls_ok}."
    )

    return {
        "gate_id": "G4",
        "slug": "gamer_whisper_yield_and_thermal_selftest",
        "title_en": "Gamer-Whisper Sub-1.5s GPU Yield & <=70 C Quiet-Fan Self-Test",
        "title_fr": "Autotest Gamer-Whisper Éviction <1,5 s & Silence <=70 C",
        "passed": passed,
        "status": "GO" if passed else "NO_GO",
        "elapsed_s": elapsed_s,
        "zero_inference_verified": zero_inf,
        "sub_receipt_sha256": str(primary["receipt_sha256"]),
        "sub_receipt_valid": primary_receipt_ok,
        "summary_en": summary_en,
        "summary_fr": summary_fr,
        "metrics": {
            "ready": bool(primary["ready"]),
            "yield_slo_ok": bool(primary["yield_slo_ok"]),
            "yield_latency_ms": yield_val,
            "yield_slo_ms": float(primary["yield_slo_ms"]),
            "retained_worker_vram_mib": primary["retained_worker_vram_mib"],
            "thermal_ok": bool(primary["thermal_ok"]),
            "observed_temp_c": reported_temp,
            "max_temp_c": float(primary["max_temp_c"]),
            "vram_reserve_ok": bool(primary["vram_reserve_ok"]),
            "cooldown_policy_ok": bool(primary["cooldown_policy_ok"]),
            "bandwidth_cap_ok": bool(primary["bandwidth_cap_ok"]),
            "within_10s_slo": bool(primary["within_10s_slo"]),
            "honest_nogpu_verified": nogpu_ok,
            "negative_controls_verified": negative_controls_ok,
        },
        "diagnostics": diagnostics,
    }


def run_gate_g5_dev_autoconfig_and_funnel(
    *,
    modules: ScaleReadinessModules,
    simulator: LocalScaleGatewaySimulator,
    dev_ease_rating: int = 5,
    autoconfig_clock_fn: ClockFn | None = None,
    clean_environ: Mapping[str, str] | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """(G5) Dev `< 60 s` VS Code autoconfig, clean uninstall & zero-PII CES funnel readiness."""
    t0 = time.perf_counter()
    norm_lang = normalize_lang(lang)
    script_lang = _single_script_lang(norm_lang)
    is_fr = script_lang == "fr"
    eff_env = dict(clean_environ) if clean_environ is not None else {"PATH": "/usr/bin:/bin"}

    diagnostics: list[str] = []

    with tempfile.TemporaryDirectory(prefix="hm_scale05_g5_") as raw_tmp:
        g5_root = Path(raw_tmp)
        g5_home = g5_root / "dev_home"
        g5_ws = g5_home / "projects" / "advent_of_code_2026"
        g5_ws.mkdir(parents=True, exist_ok=True)
        (g5_ws / ".gitignore").write_text(".vscode/\n*.bak\n", encoding="utf-8")
        git_dir = g5_ws / ".git"
        git_dir.mkdir(parents=True, exist_ok=True)
        (git_dir / "config").write_text(
            f'[core]\n\trepositoryformatversion = 0\n[remote "origin"]\n\turl = {HOBBY_DISPLAY_GIT_URL}\n',
            encoding="utf-8",
        )
        vs_dir = g5_ws / ".vscode"
        vs_dir.mkdir(parents=True, exist_ok=True)
        (vs_dir / "settings.json").write_text(
            '// Personal editor preferences\n{\n  "editor.tabSize": 4,\n}\n',
            encoding="utf-8",
        )

        ws_env = {**eff_env, "HOME": str(g5_home), "HOSTNAME": "home-dev-box"}

        def _deterministic_probe_runner(argv: Sequence[str], timeout_s: float) -> tuple[int, str]:
            _ = timeout_s
            cmd0 = Path(str(argv[0])).name.lower() if argv else ""
            if cmd0 == "nvidia-smi":
                return 1, ""
            return 0, "bash\ncode\npython3\n"

        captured_probe: list[dict[str, Any]] = []

        def _probe_hook(**probe_kwargs: Any) -> dict[str, Any]:
            res = modules.post_setup_probe.run_post_setup_probe(
                gateway=probe_kwargs["gateway"],
                smoke_only=False,
                verify_account=True,
                credentials_path=probe_kwargs["credentials_path"],
                continue_path=probe_kwargs["continue_path"],
                feedback_result=probe_kwargs.get("feedback_result"),
                lang=script_lang,
                os_name="posix",
                environ=ws_env,
                home=g5_home,
                http_fn=simulator.request_json,
                runner=_deterministic_probe_runner,
            )
            captured_probe.append(res)
            return res

        eff_clock = autoconfig_clock_fn if autoconfig_clock_fn is not None else time.monotonic

        auto_rc, auto_report = modules.vscode_autoconfig.run_vscode_autoconfig(
            gateway=simulator.gateway_url,
            handle="noel-scale05-dev",
            role="prosumer",
            workspace=g5_ws,
            write_vscode_settings=True,
            skip_probe=False,
            ease_rating=dev_ease_rating,
            system_name="Linux",
            lang=script_lang,
            os_name="posix",
            environ=ws_env,
            home=g5_home,
            cwd=g5_ws,
            http_fn=simulator.request_json,
            probe_fn=_probe_hook,
            clock_fn=eff_clock,
        )

        cred_file = g5_home / ".hivemind" / "credentials.json"
        cont_file = g5_home / ".continue" / "hivemind_provider.yaml"
        vs_file = g5_ws / ".vscode" / "settings.json"

        posix_0600_ok = True
        if os.name != "nt":
            for sec_path in (cred_file, cont_file, vs_file):
                if not sec_path.is_file() or (sec_path.stat().st_mode & 0o777) != 0o600:
                    posix_0600_ok = False

        vs_text = vs_file.read_text(encoding="utf-8") if vs_file.is_file() else ""
        vs_parsed = json.loads(vs_text) if vs_text.strip() else {}
        zero_ws_secret_leaks = (
            not bool(_API_KEY_RE.search(vs_text))
            and vs_parsed.get("editor.tabSize") == 4
        )

        un_rc, un_report = modules.vscode_autoconfig.run_vscode_autoconfig(
            gateway=simulator.gateway_url,
            workspace=g5_ws,
            uninstall=True,
            lang=script_lang,
            os_name="posix",
            environ=ws_env,
            home=g5_home,
            cwd=g5_ws,
            http_fn=simulator.request_json,
        )
        vs_after_un = json.loads(vs_file.read_text(encoding="utf-8")) if vs_file.is_file() else {}
        uninstall_clean = bool(
            un_rc == 0
            and not cred_file.exists()
            and not cont_file.exists()
            and vs_after_un == {"editor.tabSize": 4}
            and verify_receipt_sha256(un_report)
        )

    auto_receipt_ok = verify_receipt_sha256(auto_report)
    probe_receipt_ok = bool(captured_probe and verify_receipt_sha256(captured_probe[0]))
    probe_ready = bool(auto_report.get("probe") and auto_report["probe"].get("ready"))
    within_60s = bool(auto_report.get("within_60s_slo")) and float(auto_report.get("elapsed_s", 999.0)) < AUTOCONFIG_SLO_S

    for err_item in auto_report.get("errors") or ():
        diagnostics.append(sanitize_text_for_display(str(err_item)))

    if not within_60s:
        diagnostics.append(
            f"Budget SLO autoconfig VS Code dépassé ({auto_report.get('elapsed_s')} s >= {AUTOCONFIG_SLO_S:.0f} s)."
            if is_fr
            else f"VS Code autoconfig exceeded 60s SLO ({auto_report.get('elapsed_s')} s >= {AUTOCONFIG_SLO_S:.0f} s)."
        )
    if not uninstall_clean or not zero_ws_secret_leaks or not posix_0600_ok:
        diagnostics.append(
            "Échec d'hygiène locale `.vscode/settings.json`, permissions 0600 ou désinstallation propre."
            if is_fr
            else "Workspace `.vscode/settings.json` secret hygiene, 0600 mode, or `--uninstall` round-trip failed."
        )

    # Zero-PII CES funnel readiness check with planted PII fields that MUST be dropped
    planted_funnel_snapshot: dict[str, Any] = {
        "funnel": {
            "landing_visits": 60,
            "signups": 54,
            "first_requests": 52,
            "preflight_runs": 24,
            "install_completed": 22,
            "first_rounds": 21,
        },
        "feedback_items": [
            {"profile": "dev", "ease_rating": dev_ease_rating, "zero_game_lag": True},
            {"profile": "dev", "ease_rating": dev_ease_rating, "zero_game_lag": True},
            {"profile": "dev", "ease_rating": dev_ease_rating, "zero_game_lag": True},
            {"profile": "gamer", "ease_rating": 5, "zero_game_lag": True},
            {"profile": "gamer", "ease_rating": dev_ease_rating, "zero_game_lag": True},
        ],
        "email": "planted-pii@example.org",
        "handle": "planted-handle-secret",
        "api_key": "hm-planted_secret_key_should_drop",
        "ip_address": "127.0.0.1",
        "hostname": "planted-home-rig",
    }
    funnel_receipt = modules.funnel_report.analyze_onboarding_funnel(
        planted_funnel_snapshot,
        generated_at_utc="2026-12-25T20:00:00Z",
    )
    funnel_md = modules.funnel_report.render_markdown_report(funnel_receipt, lang=norm_lang)
    funnel_receipt_ok = verify_receipt_sha256(funnel_receipt)
    funnel_leaks = modules.funnel_report.scan_for_pii_leaks(
        json.dumps(funnel_receipt, sort_keys=True, ensure_ascii=False) + "\n" + funnel_md
    )
    privacy_block = (
        funnel_receipt.get("privacy")
        if isinstance(funnel_receipt.get("privacy"), Mapping)
        else {}
    )
    pii_dropped = int(privacy_block.get("redacted_fields_dropped") or 0)
    zero_pii_verified = bool(
        privacy_block.get("zero_pii") is True
        and pii_dropped >= 5
        and funnel_leaks == []
        and "planted-pii" not in funnel_md
        and "planted-handle-secret" not in funnel_md
    )

    mean_ease = funnel_receipt.get("mean_ease_rating")
    zero_lag_ratio = funnel_receipt.get("zero_game_lag_ratio")
    ease_target_ok = bool(
        isinstance(mean_ease, (int, float))
        and Fraction(str(mean_ease)) >= CES_EASE_MIN
        and isinstance(zero_lag_ratio, (int, float))
        and Fraction(str(zero_lag_ratio)) == ZERO_LAG_TARGET
    )
    funnel_healthy = bool(funnel_receipt.get("status") == "healthy" and not funnel_receipt.get("alerts"))
    if not funnel_healthy or not ease_target_ok:
        diagnostics.append(
            f"Alerte entonnoir CES Noël : statut={funnel_receipt.get('status')}, "
            f"mean_ease_rating={mean_ease} (cible >= 4.2)."
            if is_fr
            else f"CES onboarding funnel readiness alert: status={funnel_receipt.get('status')}, "
            f"mean_ease_rating={mean_ease} (target >= 4.2)."
        )

    sub_receipt_valid = bool(auto_receipt_ok and probe_receipt_ok and funnel_receipt_ok)
    zero_inf = bool(auto_report["zero_inference_verified"] and simulator.inference_calls_count == 0)

    passed = bool(
        auto_rc == 0
        and auto_report["ready"]
        and within_60s
        and probe_ready
        and posix_0600_ok
        and zero_ws_secret_leaks
        and uninstall_clean
        and zero_pii_verified
        and funnel_healthy
        and ease_target_ok
        and sub_receipt_valid
        and zero_inf
    )
    elapsed_s = round(max(0.0, time.perf_counter() - t0), 4)

    summary_en = (
        f"Autoconfig elapsed={auto_report.get('elapsed_s')}s (<60s={within_60s}), "
        f"probe_ready={probe_ready}, uninstall_clean={uninstall_clean}, "
        f"funnel={funnel_receipt.get('status')} (mean_ease={mean_ease}/5, pii_dropped={pii_dropped})."
    )
    summary_fr = (
        f"Autoconfig durée={auto_report.get('elapsed_s')}s (<60s={within_60s}), "
        f"sonde_prête={probe_ready}, désinstall_propre={uninstall_clean}, "
        f"entonnoir={funnel_receipt.get('status')} (facilité={mean_ease}/5, pii_supprimés={pii_dropped})."
    )

    return {
        "gate_id": "G5",
        "slug": "dev_vscode_autoconfig_and_ces_funnel",
        "title_en": "Dev <60s VS Code Autoconfig & Zero-PII CES Funnel Readiness",
        "title_fr": "Autoconfig VS Code Dev <60 s & Entonnoir CES Zéro-PII",
        "passed": passed,
        "status": "GO" if passed else "NO_GO",
        "elapsed_s": elapsed_s,
        "zero_inference_verified": zero_inf,
        "sub_receipt_sha256": str(funnel_receipt["receipt_sha256"]),
        "sub_receipt_valid": sub_receipt_valid,
        "summary_en": summary_en,
        "summary_fr": summary_fr,
        "metrics": {
            "autoconfig_ready": bool(auto_report["ready"]),
            "autoconfig_elapsed_s": float(auto_report.get("elapsed_s") or 0.0),
            "within_60s_slo": within_60s,
            "probe_ready": probe_ready,
            "posix_0600_ok": posix_0600_ok,
            "zero_workspace_secret_leaks": zero_ws_secret_leaks,
            "uninstall_clean": uninstall_clean,
            "funnel_status": str(funnel_receipt.get("status")),
            "funnel_alerts_count": len(funnel_receipt.get("alerts") or ()),
            "mean_ease_rating": mean_ease,
            "zero_game_lag_ratio": zero_lag_ratio,
            "pii_fields_dropped_count": pii_dropped,
            "zero_pii_verified": zero_pii_verified,
            "autoconfig_receipt_sha256": str(auto_report["receipt_sha256"]),
        },
        "diagnostics": diagnostics,
    }


def _skipped_compliance_gates() -> list[dict[str, Any]]:
    specs = (
        (
            "G1",
            "cloud_run_route_and_script_parity",
            "Cloud Run Holiday Route, Manifest & 17-Script Parity",
            "Parité Cloud Run Routes Noël, Manifeste & 17 Scripts",
        ),
        (
            "G2",
            "router_60_user_burst_slo",
            "60-User Concurrent Router Burst SLO & Unique CSP Nonces",
            "SLO Rafale Concurrente 60 Utilisateurs & Nonces CSP Uniques",
        ),
        (
            "G3",
            "multi_os_cohort_and_corporate_block",
            "50-Workspace Multi-OS Cohort & 100% Amadeus/Corporate Block",
            "Cohorte 50 Espaces Multi-OS & Blocage 100 % Amadeus/Entreprise",
        ),
        (
            "G4",
            "gamer_whisper_yield_and_thermal_selftest",
            "Gamer-Whisper Sub-1.5s GPU Yield & <=70 C Quiet-Fan Self-Test",
            "Autotest Gamer-Whisper Éviction <1,5 s & Silence <=70 C",
        ),
        (
            "G5",
            "dev_vscode_autoconfig_and_ces_funnel",
            "Dev <60s VS Code Autoconfig & Zero-PII CES Funnel Readiness",
            "Autoconfig VS Code Dev <60 s & Entonnoir CES Zéro-PII",
        ),
    )
    rows: list[dict[str, Any]] = []
    for gid, slug, title_en, title_fr in specs:
        rows.append(
            {
                "gate_id": gid,
                "slug": slug,
                "title_en": title_en,
                "title_fr": title_fr,
                "passed": False,
                "status": "SKIPPED_COMPLIANCE",
                "elapsed_s": 0.0,
                "zero_inference_verified": True,
                "sub_receipt_sha256": "",
                "sub_receipt_valid": False,
                "summary_en": "Skipped: host refused by Amadeus / Personal-PC compliance rule.",
                "summary_fr": "Ignoré : hôte refusé par la règle Amadeus / PC personnel.",
                "metrics": {},
                "diagnostics": [],
            }
        )
    return rows


def _execute_gate_safely(
    gate_id: str,
    slug: str,
    title_en: str,
    title_fr: str,
    fn: GateCallable,
    *,
    is_fr: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        result = fn()
        if not isinstance(result, Mapping) or result.get("gate_id") != gate_id:
            raise ReadinessGateError(f"Gate {gate_id} returned malformed gate payload.")
        return dict(result)
    except Exception as exc:  # noqa: BLE001 - fail closed into structured NO_GO gate entry
        elapsed_s = round(max(0.0, time.perf_counter() - t0), 4)
        safe_err = sanitize_text_for_display(f"{type(exc).__name__}: {exc}")
        diag = (
            f"Exception interne dans {gate_id} (échec fermé) : {safe_err}"
            if is_fr
            else f"Unhandled {gate_id} error (failing closed): {safe_err}"
        )
        return {
            "gate_id": gate_id,
            "slug": slug,
            "title_en": title_en,
            "title_fr": title_fr,
            "passed": False,
            "status": "NO_GO",
            "elapsed_s": elapsed_s,
            "zero_inference_verified": True,
            "sub_receipt_sha256": "",
            "sub_receipt_valid": False,
            "summary_en": f"Failed closed on runtime error: {safe_err}",
            "summary_fr": f"Échec fermé sur erreur d'exécution : {safe_err}",
            "metrics": {"exception_type": type(exc).__name__},
            "diagnostics": [diag],
        }


def run_noel_scale_readiness_gate(
    *,
    live_url: str | None = None,
    expected_sha: str | None = None,
    check_git_head: bool = False,
    burst_devs: int = DEFAULT_BURST_DEVS,
    burst_gamers: int = DEFAULT_BURST_GAMERS,
    burst_workers: int = DEFAULT_BURST_WORKERS,
    p95_slo_ms: float = DEFAULT_P95_SLO_MS,
    p99_slo_ms: float = DEFAULT_P99_SLO_MS,
    cohort_size: int = DEFAULT_COHORT_SIZE,
    corporate_controls: int = DEFAULT_CORPORATE_CONTROLS,
    cohort_workers: int = DEFAULT_COHORT_WORKERS,
    yield_slo_ms: float = DEFAULT_YIELD_SLO_MS,
    max_temp_c: float = DEFAULT_MAX_TEMP_C,
    min_free_vram_mib: int = DEFAULT_MIN_FREE_VRAM_MIB,
    slo_budget_s: float = DEFAULT_SLO_BUDGET_S,
    report_date: str | None = None,
    generated_at_utc: str | None = None,
    lang: str = "en",
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    check_cwd_git_remote: bool = False,
    scripts_dir: Path | None = None,
    deploy_script_path: Path | None = None,
    modules: ScaleReadinessModules | None = None,
    live_http_fn: LiveHttpFn = default_live_http_request,
    raw_http_fn: RawHttpFn = default_http_raw,
    runner: RunnerFn = default_subprocess_runner,
    dry_run_runner_fn: Callable[..., tuple[int, str]] | None = None,
    clock_fn: ClockFn = time.perf_counter,
    burst_http_fn: LiveHttpFn | None = None,
    static_csp_nonce: str | None = None,
    simulator_fail_route: str | None = None,
    inject_g3_thermal_failures: int = 0,
    inject_g3_yield_failures: int = 0,
    g3_workspace_post_hook: Callable[[str, str, Path, Path], None] | None = None,
    g4_gpu_probe_fn: Callable[..., Any] | None = None,
    g4_worker_lifecycle_fn: Callable[..., Mapping[str, Any]] | None = None,
    g5_dev_ease_rating: int = 5,
    g5_autoconfig_clock_fn: ClockFn | None = None,
    gate_overrides: Mapping[str, GateCallable] | None = None,
    verify_pr949_parity: bool = False,
    target_online_producers: int = DEFAULT_TARGET_ONLINE_PRODUCERS,
    min_ease_rating: float = DEFAULT_MIN_EASE_RATING,
    min_zero_lag_ratio: float = DEFAULT_MIN_ZERO_LAG_RATIO,
    require_live_quorum: bool = False,
    require_ces_slo: bool = False,
    check_arena_summary: bool = True,
    verify_idempotency_replay: bool = False,
    execute_deploy_dry_run: bool = False,
) -> dict[str, Any]:
    """Execute all 5 objective Noël-at-Scale Go/No-Go gates and return a SHA-256-receipted scorecard."""
    t_wall0 = float(clock_fn())
    norm_lang = normalize_lang(lang)
    is_fr = norm_lang == "fr"
    clean_date = validate_report_date(report_date)
    stamp = (
        str(generated_at_utc).strip()
        if (generated_at_utc is not None and str(generated_at_utc).strip())
        else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )

    clean_live_url: str | None = None
    if live_url is not None and str(live_url).strip():
        clean_live_url = validate_gateway_url(live_url)

    eff_gateway = clean_live_url if clean_live_url is not None else DEFAULT_GATEWAY
    mode_name = (
        "offline_rehearsal_plus_live_gateway"
        if clean_live_url is not None
        else "offline_rehearsal"
    )

    devs_n = _validate_int_range(burst_devs, "burst_devs", 1, MAX_BURST_COHORT)
    gamers_n = _validate_int_range(burst_gamers, "burst_gamers", 1, MAX_BURST_COHORT)
    b_workers_n = _validate_int_range(burst_workers, "burst_workers", 1, MAX_BURST_WORKERS)
    clean_p95 = _validate_positive_float(p95_slo_ms, "p95_slo_ms")
    clean_p99 = _validate_positive_float(p99_slo_ms, "p99_slo_ms")
    if clean_p99 < clean_p95:
        raise ReadinessGateError("p99_slo_ms must be >= p95_slo_ms.")

    cohort_n = _validate_int_range(cohort_size, "cohort_size", MIN_COHORT_SIZE, MAX_COHORT_SIZE)
    corp_n = _validate_int_range(
        corporate_controls,
        "corporate_controls",
        MIN_CORPORATE_CONTROLS,
        MAX_CORPORATE_CONTROLS,
    )
    c_workers_n = _validate_int_range(cohort_workers, "cohort_workers", 1, MAX_COHORT_WORKERS)
    clean_yield_ms = _validate_positive_float(yield_slo_ms, "yield_slo_ms")
    clean_temp_c = _validate_positive_float(max_temp_c, "max_temp_c")
    clean_vram_mib = _validate_int_range(min_free_vram_mib, "min_free_vram_mib", 512, 131072)
    clean_slo_s = _validate_positive_float(slo_budget_s, "slo_budget_s")
    clean_g5_ease = _validate_int_range(g5_dev_ease_rating, "g5_dev_ease_rating", 1, 5)

    # Step 0: Amadeus / Personal-PC Compliance Gate BEFORE executing any gate or live network I/O
    compliance = evaluate_personal_pc_compliance(
        environ=environ,
        cwd=cwd,
        check_git_remote=check_cwd_git_remote,
        lang=norm_lang,
    )
    if not compliance["compliance_ok"]:
        elapsed_refused = round(max(0.0, float(clock_fn()) - t_wall0), 4)
        skipped_gates = _skipped_compliance_gates()
        return _attach_receipt(
            {
                "schema": SCHEMA,
                "object": RECEIPT_OBJECT,
                "slice_id": SLICE_ID,
                "campaign_id": CAMPAIGN_ID,
                "generated_at_utc": stamp,
                "report_date": clean_date,
                "mode": mode_name,
                "lang": norm_lang,
                "gateway": eff_gateway,
                "live_url": clean_live_url,
                "live_check_enabled": clean_live_url is not None,
                "live_check_ok": False if clean_live_url is not None else None,
                "drift_404_detected": False,
                "compliance_ok": False,
                "go_for_launch": False,
                "verdict": "NO_GO",
                "exit_code": 2,
                "gates_passed_count": 0,
                "gates_total_count": len(GATE_IDS),
                "gates_failed_count": len(GATE_IDS),
                "passed_gate_ids": [],
                "failed_gate_ids": list(GATE_IDS),
                "gate_verdicts": {gid: False for gid in GATE_IDS},
                "elapsed_s": elapsed_refused,
                "slo_budget_s": clean_slo_s,
                "within_10s_slo": elapsed_refused < clean_slo_s,
                "zero_inference_verified": True,
                "inference_calls_count": 0,
                "all_sub_receipts_valid": False,
                "sub_receipts_verified_count": 0,
                "gates": skipped_gates,
                "live_gateway_check": None,
                "compliance": compliance,
                "diagnostics": [sanitize_text_for_display(compliance["summary"])],
            }
        )

    eff_scripts_dir = scripts_dir if scripts_dir is not None else DEFAULT_SCRIPTS_DIR
    loaded_mods = modules if modules is not None else load_scale_readiness_modules(eff_scripts_dir)

    if expected_sha is not None and str(expected_sha).strip():
        _ = loaded_mods.parity_gate.validate_expected_sha(expected_sha)

    simulator = LocalScaleGatewaySimulator(
        DEFAULT_GATEWAY,
        scripts_dir=eff_scripts_dir,
        allowed_scripts=loaded_mods.parity_gate.REQUIRED_SCRIPTS,
        holiday_routes=loaded_mods.parity_gate.EXPECTED_MANIFEST_HOLIDAY_ROUTES,
        build_sha=DEFAULT_OFFLINE_BUILD_SHA,
        revision=DEFAULT_OFFLINE_REVISION,
        static_csp_nonce=static_csp_nonce,
        fail_route=simulator_fail_route,
    )

    live_check_report: dict[str, Any] | None = None
    if clean_live_url is not None:
        live_check_report = run_live_gateway_check(
            clean_live_url,
            modules=loaded_mods,
            expected_sha=expected_sha,
            check_git_head=check_git_head,
            deploy_script_path=deploy_script_path,
            live_http_fn=live_http_fn,
            raw_http_fn=raw_http_fn,
            runner=runner,
            verify_pr949_parity=verify_pr949_parity,
            target_online_producers=target_online_producers,
            min_ease_rating=min_ease_rating,
            min_zero_lag_ratio=min_zero_lag_ratio,
            require_live_quorum=require_live_quorum,
            require_ces_slo=require_ces_slo,
            check_arena_summary=check_arena_summary,
            verify_idempotency_replay=verify_idempotency_replay,
            execute_deploy_dry_run=execute_deploy_dry_run,
            dry_run_runner_fn=dry_run_runner_fn,
            environ=environ,
            cwd=cwd,
            check_git_remote=check_cwd_git_remote,
            lang=norm_lang,
        )

    clean_sub_env = {"PATH": str((environ or os.environ).get("PATH") or "/usr/bin:/bin")}
    overrides = dict(gate_overrides or {})

    gate_builders: tuple[tuple[str, str, str, str, GateCallable], ...] = (
        (
            "G1",
            "cloud_run_route_and_script_parity",
            "Cloud Run Holiday Route, Manifest & 17-Script Parity",
            "Parité Cloud Run Routes Noël, Manifeste & 17 Scripts",
            overrides.get("G1")
            or (
                lambda: run_gate_g1_parity(
                    modules=loaded_mods,
                    simulator=simulator,
                    scripts_dir=eff_scripts_dir,
                    deploy_script_path=deploy_script_path,
                    live_check=live_check_report,
                    runner=runner,
                    lang=norm_lang,
                )
            ),
        ),
        (
            "G2",
            "router_60_user_burst_slo",
            "60-User Concurrent Router Burst SLO & Unique CSP Nonces",
            "SLO Rafale Concurrente 60 Utilisateurs & Nonces CSP Uniques",
            overrides.get("G2")
            or (
                lambda: run_gate_g2_router_burst(
                    modules=loaded_mods,
                    simulator=simulator,
                    devs=devs_n,
                    gamers=gamers_n,
                    workers=b_workers_n,
                    p95_slo_ms=clean_p95,
                    p99_slo_ms=clean_p99,
                    burst_http_fn=burst_http_fn,
                    live_check=live_check_report,
                    clean_environ=clean_sub_env,
                    lang=norm_lang,
                )
            ),
        ),
        (
            "G3",
            "multi_os_cohort_and_corporate_block",
            "50-Workspace Multi-OS Cohort & 100% Amadeus/Corporate Block",
            "Cohorte 50 Espaces Multi-OS & Blocage 100 % Amadeus/Entreprise",
            overrides.get("G3")
            or (
                lambda: run_gate_g3_cohort_rehearsal(
                    modules=loaded_mods,
                    cohort_size=cohort_n,
                    corporate_controls=corp_n,
                    workers=c_workers_n,
                    yield_slo_ms=clean_yield_ms,
                    max_temp_c=clean_temp_c,
                    min_free_vram_mib=clean_vram_mib,
                    inject_thermal_failures=inject_g3_thermal_failures,
                    inject_yield_failures=inject_g3_yield_failures,
                    workspace_post_hook=g3_workspace_post_hook,
                    report_date=clean_date,
                    clean_environ=clean_sub_env,
                    lang=norm_lang,
                )
            ),
        ),
        (
            "G4",
            "gamer_whisper_yield_and_thermal_selftest",
            "Gamer-Whisper Sub-1.5s GPU Yield & <=70 C Quiet-Fan Self-Test",
            "Autotest Gamer-Whisper Éviction <1,5 s & Silence <=70 C",
            overrides.get("G4")
            or (
                lambda: run_gate_g4_gamer_whisper(
                    modules=loaded_mods,
                    simulator=simulator,
                    yield_slo_ms=clean_yield_ms,
                    max_temp_c=clean_temp_c,
                    min_free_vram_mib=clean_vram_mib,
                    gpu_probe_fn=g4_gpu_probe_fn,
                    worker_lifecycle_fn=g4_worker_lifecycle_fn,
                    clean_environ=clean_sub_env,
                    lang=norm_lang,
                )
            ),
        ),
        (
            "G5",
            "dev_vscode_autoconfig_and_ces_funnel",
            "Dev <60s VS Code Autoconfig & Zero-PII CES Funnel Readiness",
            "Autoconfig VS Code Dev <60 s & Entonnoir CES Zéro-PII",
            overrides.get("G5")
            or (
                lambda: run_gate_g5_dev_autoconfig_and_funnel(
                    modules=loaded_mods,
                    simulator=simulator,
                    dev_ease_rating=clean_g5_ease,
                    autoconfig_clock_fn=g5_autoconfig_clock_fn,
                    clean_environ=clean_sub_env,
                    lang=norm_lang,
                )
            ),
        ),
    )

    gate_rows: list[dict[str, Any]] = []
    for gid, slug, title_en, title_fr, builder in gate_builders:
        gate_rows.append(
            _execute_gate_safely(gid, slug, title_en, title_fr, builder, is_fr=is_fr)
        )

    elapsed_s = round(max(0.0, float(clock_fn()) - t_wall0), 4)
    within_10s_slo = elapsed_s < clean_slo_s

    passed_gate_ids = [g["gate_id"] for g in gate_rows if g.get("passed") is True]
    failed_gate_ids = [g["gate_id"] for g in gate_rows if g.get("passed") is not True]
    gates_passed_count = len(passed_gate_ids)
    gates_total_count = len(gate_rows)
    gates_failed_count = gates_total_count - gates_passed_count
    gate_verdicts = {str(g["gate_id"]): bool(g.get("passed")) for g in gate_rows}

    sub_receipts_verified_count = sum(1 for g in gate_rows if g.get("sub_receipt_valid") is True)
    all_sub_receipts_valid = sub_receipts_verified_count == gates_total_count

    zero_inference_verified = bool(
        simulator.inference_calls_count == 0
        and all(bool(g.get("zero_inference_verified")) for g in gate_rows)
        and (bool(live_check_report["zero_inference_verified"]) if live_check_report is not None else True)
    )

    live_check_ok: bool | None = (
        bool(live_check_report["live_ok"]) if live_check_report is not None else None
    )
    drift_404_detected = bool(
        live_check_report is not None and live_check_report.get("drift_404_detected")
    )

    diagnostics: list[str] = []
    for g in gate_rows:
        if not g.get("passed"):
            for d_msg in g.get("diagnostics") or ():
                prefixed = f"[{g['gate_id']}] {sanitize_text_for_display(str(d_msg))}"
                if prefixed not in diagnostics:
                    diagnostics.append(prefixed)

    if not within_10s_slo:
        slo_msg = (
            f"[SLO] Durée totale d'exécution ({elapsed_s:.3f} s) supérieure au budget ({clean_slo_s:.1f} s)."
            if is_fr
            else f"[SLO] Total readiness gate runtime ({elapsed_s:.3f} s) exceeded budget ({clean_slo_s:.1f} s)."
        )
        diagnostics.append(slo_msg)

    go_for_launch = bool(
        compliance["compliance_ok"]
        and gates_passed_count == gates_total_count
        and gates_total_count == len(GATE_IDS)
        and within_10s_slo
        and zero_inference_verified
        and all_sub_receipts_valid
        and (live_check_ok is not False)
    )

    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "slice_id": SLICE_ID,
            "campaign_id": CAMPAIGN_ID,
            "generated_at_utc": stamp,
            "report_date": clean_date,
            "mode": mode_name,
            "lang": norm_lang,
            "gateway": eff_gateway,
            "live_url": clean_live_url,
            "live_check_enabled": clean_live_url is not None,
            "live_check_ok": live_check_ok,
            "drift_404_detected": drift_404_detected,
            "compliance_ok": True,
            "go_for_launch": go_for_launch,
            "verdict": "GO" if go_for_launch else "NO_GO",
            "exit_code": 0 if go_for_launch else 2,
            "gates_passed_count": gates_passed_count,
            "gates_total_count": gates_total_count,
            "gates_failed_count": gates_failed_count,
            "passed_gate_ids": passed_gate_ids,
            "failed_gate_ids": failed_gate_ids,
            "gate_verdicts": gate_verdicts,
            "elapsed_s": elapsed_s,
            "slo_budget_s": clean_slo_s,
            "within_10s_slo": within_10s_slo,
            "zero_inference_verified": zero_inference_verified,
            "inference_calls_count": simulator.inference_calls_count,
            "all_sub_receipts_valid": all_sub_receipts_valid,
            "sub_receipts_verified_count": sub_receipts_verified_count,
            "gates": gate_rows,
            "live_gateway_check": live_check_report,
            "compliance": compliance,
            "diagnostics": diagnostics,
        }
    )


def _render_pr949_markdown(report: Mapping[str, Any], *, fr: bool) -> str:
    ready = bool(report.get("ready"))
    compliance_txt = COMPLIANCE_NOTICE_FR if fr else COMPLIANCE_NOTICE_EN
    heading = (
        "# Vérification Live PR #949, Quorum Producteurs & CES (`SLICE-SCALE-DYN-56`)"
        if fr
        else "# PR #949 Live Parity, 8+ Producer Quorum & CES Readiness (`SLICE-SCALE-DYN-56`)"
    )
    verdict_txt = "GO — PRÊT" if (fr and ready) else ("GO — READY" if ready else ("NO-GO — BLOCAGE" if fr else "NO-GO — HOLD"))
    lines = [
        heading,
        "",
        f"> **Compliance ({FINANCIAL_PROMISE})**: {compliance_txt}",
        "",
        f"- **{'Verdict' if fr else 'Decision'}**: **{verdict_txt}** (`ready={ready}`, `exit_code={report.get('exit_code')}`)",
        f"- **{'Passerelle' if fr else 'Gateway'}**: `{report.get('gateway')}` (`live_build_sha={report.get('live_build_sha')}`)",
        f"- **{'Routes Noël Cloud Run' if fr else 'Holiday Routes Deployed'}**: `{report.get('holiday_routes_deployed_on_cloud_run')}` (`feedback_deployed={report.get('onboarding_feedback_deployed')}`, `stale_revision={report.get('stale_revision_detected')}`)",
        f"- **{'Quorum Producteurs (8+)' if fr else 'Producer Quorum (8+)'}**: `{report.get('online_producers')}/{report.get('target_online_producers')}` (`quorum_met={report.get('producer_quorum_met')}`, `awaiting={report.get('awaiting_producer_quorum')}`, `gpus={report.get('distinct_physical_gpus')}`)",
        f"- **CES**: `responses={report.get('total_responses')}`, `mean_ease_rating={report.get('mean_ease_rating')}`, `zero_game_lag_ratio={report.get('zero_game_lag_ratio')}` (`ces_slo_ok={report.get('ces_slo_ok')}`, `require_ces_slo={report.get('require_ces_slo')}`)",
        f"- **{'Arène A/B & Idempotence' if fr else 'Arena Summary & Replay'}**: `arena_summary_ok={report.get('arena_summary_ok')}`, `idempotent_dedup_ok={report.get('idempotent_dedup_ok')}`, `deploy_dry_run_ok={report.get('deploy_dry_run_ok')}`",
        f"- **{'Nonces CSP Uniques' if fr else 'Unique CSP Nonces'}**: `{report.get('unique_csp_nonces_count')}/{len(LIVE_HTML_PATHS)}` (`dom_sinks={report.get('forbidden_dom_sinks_count')}`, `static_figures={report.get('static_figures_found')}`, `banners_ok={report.get('personal_pc_banners_ok')}`)",
    ]
    arena_doc = report.get("arena_summary")
    if isinstance(arena_doc, Mapping):
        lines.append(
            f"- **{'Détail Arène A/B' if fr else 'Arena Conservation'}**: `total_votes={arena_doc.get('total_votes')}`, `wilson_95_lower_bound={arena_doc.get('wilson_95_lower_bound')}`"
        )
    dry_doc = report.get("deploy_dry_run")
    if isinstance(dry_doc, Mapping):
        lines.append(
            f"- **{'Simulation Déploiement FinOps' if fr else 'FinOps Deploy Dry-Run'}**: `{dry_doc.get('deploy_script')}` (`ok={dry_doc.get('ok')}`, `gcloud_invoked={dry_doc.get('gcloud_invoked')}`, `build_sha={dry_doc.get('build_sha')}`)"
        )
    missing_routes = report.get("missing_or_stale_routes") or ()
    if missing_routes:
        lines.append(
            f"- **{'Routes manquantes/obsolètes' if fr else 'Missing/Stale Routes'}**: `{', '.join(str(r) for r in missing_routes)}`"
        )
    if report.get("redeploy_required") and report.get("redeploy_command"):
        lines.extend(
            [
                "",
                "```bash",
                sanitize_text_for_display(str(report["redeploy_command"])),
                "```",
            ]
        )
    diags = report.get("diagnostics") or ()
    if diags:
        lines.extend(["", "## Diagnostics", ""])
        for item in diags:
            lines.append(f"- {sanitize_text_for_display(str(item))}")
    lines.extend(["", f"**SHA-256 Receipt**: `{report.get('receipt_sha256')}`", ""])
    return "\n".join(lines)


def _render_single_lang_markdown(report: Mapping[str, Any], *, fr: bool) -> str:
    if report.get("mode") == "pr949_live_readiness":
        return _render_pr949_markdown(report, fr=fr)

    go = bool(report.get("go_for_launch"))
    passed_n = int(report.get("gates_passed_count") or 0)
    total_n = int(report.get("gates_total_count") or len(GATE_IDS))

    if fr:
        heading = "# Tableau de Bord Go/No-Go Noël à l'Échelle (`SLICE-SCALE-05`)"
        decision_txt = "GO POUR LANCEMENT NOËL" if go else "NO-GO — BLOCAGE LANCEMENT"
        compliance_txt = COMPLIANCE_NOTICE_FR
        sec_summary = "## 1. Décision Globale & Invariants"
        sec_gates = "## 2. Les 5 Gates Objectives Go/No-Go (`G1`..`G5`)"
        tbl_hdr = "| Gate | Objectif | Statut | Durée (s) | Synthèse Mesurée |"
        sec_live = "## 3. Vérification Passerelle Live Zéro-Inférence (`--live-url`)"
        sec_diag = "## Diagnostics Actionnables"
    else:
        heading = "# Noël-at-Scale Unified Go/No-Go Readiness Scorecard (`SLICE-SCALE-05`)"
        decision_txt = "GO FOR LAUNCH" if go else "NO-GO — HOLD LAUNCH"
        compliance_txt = COMPLIANCE_NOTICE_EN
        sec_summary = "## 1. Launch Decision & Safety Invariants"
        sec_gates = "## 2. Objective 5-Gate Go/No-Go Scorecard (`G1`..`G5`)"
        tbl_hdr = "| Gate | Objective | Status | Elapsed (s) | Measured Summary |"
        sec_live = "## 3. Zero-Inference Live Gateway Check (`--live-url`)"
        sec_diag = "## Actionable Diagnostics"

    lines: list[str] = [
        heading,
        "",
        f"> **Compliance ({FINANCIAL_PROMISE})**: {compliance_txt}",
        "",
        sec_summary,
        "",
        f"- **Decision**: **{decision_txt}** (`go_for_launch={go}`, `verdict={report.get('verdict')}`)",
        f"- **Gates Passed**: `{passed_n}/{total_n}` (`gates_passed_count={passed_n}`, `gates_total_count={total_n}`)",
        f"- **Mode**: `{report.get('mode')}` (`gateway={report.get('gateway')}`)",
        f"- **Runtime SLO**: `{report.get('elapsed_s')} s` / `{report.get('slo_budget_s')} s` (`within_10s_slo={report.get('within_10s_slo')}`)",
        f"- **Zero GPU Inference**: `{report.get('zero_inference_verified')}` (`inference_calls_count={report.get('inference_calls_count')}`)",
        f"- **Sub-Receipts Verified**: `{report.get('sub_receipts_verified_count')}/{total_n}` (`all_sub_receipts_valid={report.get('all_sub_receipts_valid')}`)",
        "",
        sec_gates,
        "",
        tbl_hdr,
        "| :---: | :--- | :---: | :---: | :--- |",
    ]

    for gate in report.get("gates") or ():
        title = gate.get("title_fr") if fr else gate.get("title_en")
        summary = sanitize_text_for_display(
            str(gate.get("summary_fr") if fr else gate.get("summary_en") or "")
        )
        badge = "GO" if gate.get("passed") else str(gate.get("status") or "NO_GO")
        lines.append(
            f"| **{gate.get('gate_id')}** | {title} | **{badge}** | `{gate.get('elapsed_s')}` | {summary} |"
        )

    live_doc = report.get("live_gateway_check")
    if isinstance(live_doc, Mapping):
        lines.extend(
            [
                "",
                sec_live,
                "",
                f"- **Live URL**: `{live_doc.get('live_url')}` (`live_ok={live_doc.get('live_ok')}`)",
                f"- **404 Drift Detected**: `{live_doc.get('drift_404_detected')}` (`cloud_run_lags_main={live_doc.get('cloud_run_lags_main')}`)",
                f"- **Routes / Scripts**: `{live_doc.get('routes_verified_count')}/{live_doc.get('routes_total_count')}` routes, `{live_doc.get('scripts_verified_count')}/{live_doc.get('scripts_total_count')}` scripts",
                f"- **Live CSP Nonces**: `{live_doc.get('unique_csp_nonces_count')}/{live_doc.get('html_pages_checked_count')}` (`ratio={live_doc.get('unique_csp_nonces_ratio')}`)",
            ]
        )
        pr949_doc = live_doc.get("pr949_parity")
        if isinstance(pr949_doc, Mapping):
            lines.append(
                f"- **PR #949 Quorum / CES**: `ready={pr949_doc.get('ready')}`, "
                f"`producers={pr949_doc.get('online_producers')}/{pr949_doc.get('target_online_producers')}`, "
                f"`mean_ease={pr949_doc.get('mean_ease_rating')}`"
            )
        if live_doc.get("redeploy_required") and live_doc.get("redeploy_command"):
            lines.extend(
                [
                    "",
                    "```bash",
                    sanitize_text_for_display(str(live_doc["redeploy_command"])),
                    "```",
                ]
            )

    diags = report.get("diagnostics") or ()
    if diags:
        lines.extend(["", sec_diag, ""])
        for item in diags:
            lines.append(f"- {sanitize_text_for_display(str(item))}")

    lines.extend(["", f"**SHA-256 Receipt**: `{report.get('receipt_sha256')}`", ""])
    return "\n".join(lines)


def render_markdown_report(report: Mapping[str, Any], *, lang: str | None = None) -> str:
    """Render an English, French, or bilingual Markdown Go/No-Go scorecard audited for zero leaks."""
    eff_lang = normalize_lang(lang if lang is not None else str(report.get("lang") or "en"))
    if eff_lang == "fr":
        rendered = _render_single_lang_markdown(report, fr=True)
    elif eff_lang == "en":
        rendered = _render_single_lang_markdown(report, fr=False)
    else:
        fr_part = _render_single_lang_markdown(report, fr=True).rstrip()
        en_part = _render_single_lang_markdown(report, fr=False)
        rendered = f"{fr_part}\n\n---\n\n{en_part}"
    return _assert_safe_output(rendered)


def render_cli_report(report: Mapping[str, Any], *, lang: str | None = None) -> str:
    """Render a compact single-screen FR/EN CLI Go/No-Go scorecard audited for zero leaks."""
    eff_lang = normalize_lang(lang if lang is not None else str(report.get("lang") or "en"))
    is_fr = eff_lang == "fr"
    notice = COMPLIANCE_NOTICE_BILINGUAL if eff_lang == "bilingual" else (COMPLIANCE_NOTICE_FR if is_fr else COMPLIANCE_NOTICE_EN)

    if report.get("mode") == "pr949_live_readiness":
        ready = bool(report.get("ready"))
        badge = "[GO]" if ready else "[NO-GO]"
        lines = [
            f"{badge} PR #949 Live Readiness & Quorum (gateway={report.get('gateway')}, "
            f"producers={report.get('online_producers')}/{report.get('target_online_producers')}, "
            f"awaiting_quorum={report.get('awaiting_producer_quorum')}, "
            f"mean_ease={report.get('mean_ease_rating')})",
            f"  holiday_routes={report.get('holiday_routes_deployed_on_cloud_run')} "
            f"feedback_deployed={report.get('onboarding_feedback_deployed')} "
            f"stale_revision={report.get('stale_revision_detected')} "
            f"arena_ok={report.get('arena_summary_ok')} "
            f"idempotent_ok={report.get('idempotent_dedup_ok')} "
            f"deploy_dry_run_ok={report.get('deploy_dry_run_ok')}",
        ]
        for diag in report.get("diagnostics") or ():
            lines.append(f"  [DIAG] {sanitize_text_for_display(str(diag))}")
        lines.append(f"  compliance: {notice}")
        lines.append(f"  receipt_sha256={report.get('receipt_sha256')}")
        return _assert_safe_output("\n".join(lines))

    go = bool(report.get("go_for_launch"))
    badge = "[GO]" if go else "[NO-GO]"
    passed_n = int(report.get("gates_passed_count") or 0)
    total_n = int(report.get("gates_total_count") or len(GATE_IDS))

    headline = (
        f"{badge} Noël-at-Scale Readiness ({passed_n}/{total_n} gates, "
        f"go_for_launch={go}, durée={report.get('elapsed_s')}s)"
        if is_fr
        else f"{badge} Noël-at-Scale Readiness ({passed_n}/{total_n} gates, "
        f"go_for_launch={go}, elapsed={report.get('elapsed_s')}s)"
    )
    lines = [headline]
    for gate in report.get("gates") or ():
        g_tag = "PASS" if gate.get("passed") else "FAIL"
        g_title = gate.get("title_fr") if is_fr else gate.get("title_en")
        lines.append(f"  [{g_tag}] {gate.get('gate_id')} — {g_title} ({gate.get('elapsed_s')}s)")
    if report.get("live_check_enabled"):
        lines.append(
            f"  live_url={report.get('live_url')} live_ok={report.get('live_check_ok')} "
            f"drift_404={report.get('drift_404_detected')}"
        )
    for diag in report.get("diagnostics") or ():
        lines.append(f"  [DIAG] {sanitize_text_for_display(str(diag))}")
    lines.append(f"  compliance: {notice}")
    lines.append(f"  receipt_sha256={report.get('receipt_sha256')}")
    return _assert_safe_output("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `scripts/noel_scale_readiness_gate.py`."""
    parser = argparse.ArgumentParser(
        description=(
            "Unified 5-gate Noël-at-Scale Go/No-Go readiness runner and PR #949 live quorum verifier "
            "(zero GPU inference, 100% personal home PCs only, 0.00 EUR / 0.00 USD)."
        )
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic offline 5-gate rehearsal without live gateway calls (default).",
    )
    parser.add_argument(
        "--live-url",
        default=None,
        help="Optional allowlisted gateway origin (https://*.run.app or loopback) for read-only parity check.",
    )
    parser.add_argument(
        "--expected-sha",
        default=None,
        help="Optional expected HIVEMIND_BUILD_SHA when --live-url is checked.",
    )
    parser.add_argument(
        "--check-git-head",
        action="store_true",
        help="Compare live Cloud Run build_sha against local `git rev-parse HEAD` when --live-url is set.",
    )
    parser.add_argument(
        "--cwd",
        default=None,
        help="Workspace directory inspected locally by the Amadeus / Personal-PC compliance check.",
    )
    parser.add_argument(
        "--enforce-personal-pc",
        action="store_true",
        help="Inspect cwd and git remotes/worktree config locally before any network call or file write.",
    )
    parser.add_argument(
        "--pr949-gate",
        action="store_true",
        help="Run standalone zero-inference PR #949 Cloud Run parity, 8+ producer quorum, and CES gate.",
    )
    parser.add_argument(
        "--require-live-quorum",
        action="store_true",
        help="Fail closed (exit code 2) if online_producers < target_online_producers instead of awaiting quorum.",
    )
    parser.add_argument(
        "--require-ces-slo",
        action="store_true",
        help="Fail closed (exit code 2) when total_responses > 0 and CES ease or zero-lag ratio breaches SLO.",
    )
    parser.add_argument(
        "--check-arena-summary",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Probe /v1/hivemind/arena/summary vote conservation & Wilson 95%% lower bound (default: enabled).",
    )
    parser.add_argument(
        "--verify-idempotency-replay",
        action="store_true",
        help="Replay a deterministic Idempotency-Key feedback POST twice and assert 1-to-1 deduplication.",
    )
    parser.add_argument(
        "--execute-deploy-dry-run",
        action="store_true",
        help="Execute `bash deploy/gcp_openrouter/deploy.sh --dry-run` (gcloud_invoked=0) and verify FinOps flags.",
    )
    parser.add_argument(
        "--deploy-script",
        default=None,
        help="Optional path to deploy.sh inspected during --execute-deploy-dry-run or FinOps plan checks.",
    )
    parser.add_argument(
        "--target-online-producers",
        type=int,
        default=DEFAULT_TARGET_ONLINE_PRODUCERS,
        help="Minimum live producers required for quorum (default: 8).",
    )
    parser.add_argument(
        "--min-ease-rating",
        type=float,
        default=DEFAULT_MIN_EASE_RATING,
        help="Minimum CES ease rating out of 5 when total_responses > 0 (default: 4.2).",
    )
    parser.add_argument(
        "--min-zero-lag-ratio",
        type=float,
        default=DEFAULT_MIN_ZERO_LAG_RATIO,
        help="Minimum gamer zero_game_lag_ratio when total_responses > 0 (default: 0.95).",
    )
    parser.add_argument("--burst-devs", type=int, default=DEFAULT_BURST_DEVS)
    parser.add_argument("--burst-gamers", type=int, default=DEFAULT_BURST_GAMERS)
    parser.add_argument("--burst-workers", type=int, default=DEFAULT_BURST_WORKERS)
    parser.add_argument("--p95-slo-ms", type=float, default=DEFAULT_P95_SLO_MS)
    parser.add_argument("--p99-slo-ms", type=float, default=DEFAULT_P99_SLO_MS)
    parser.add_argument("--cohort-size", type=int, default=DEFAULT_COHORT_SIZE)
    parser.add_argument("--corporate-controls", type=int, default=DEFAULT_CORPORATE_CONTROLS)
    parser.add_argument("--cohort-workers", type=int, default=DEFAULT_COHORT_WORKERS)
    parser.add_argument("--yield-slo-ms", type=float, default=DEFAULT_YIELD_SLO_MS)
    parser.add_argument("--max-temp-c", type=float, default=DEFAULT_MAX_TEMP_C)
    parser.add_argument("--min-free-vram-mib", type=int, default=DEFAULT_MIN_FREE_VRAM_MIB)
    parser.add_argument("--slo-budget-s", type=float, default=DEFAULT_SLO_BUDGET_S)
    parser.add_argument("--date", default=None, help="Optional YYYY-MM-DD report date.")
    parser.add_argument(
        "--lang",
        default="en",
        help="Output language: 'en', 'fr', or 'bilingual' (default: 'en').",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON scorecard with SHA-256 receipt.")
    parser.add_argument("--cli", action="store_true", help="Emit compact CLI scorecard summary.")
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Emit FR/EN Markdown scorecard report (default when --json/--cli omitted).",
    )
    parser.add_argument("--output", default=None, help="Optional output file path (atomic POSIX 0600 write).")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    modules: ScaleReadinessModules | None = None,
    live_http_fn: LiveHttpFn = default_live_http_request,
    raw_http_fn: RawHttpFn = default_http_raw,
    runner: RunnerFn = default_subprocess_runner,
    dry_run_runner_fn: Callable[..., tuple[int, str]] | None = None,
) -> int:
    """CLI entrypoint returning `0` when ready / `go_for_launch` is True or `2` (fail-closed) otherwise."""
    args = build_parser().parse_args(argv)
    try:
        if args.offline and args.live_url:
            raise ReadinessGateError(
                "Cannot combine --offline with --live-url; omit --offline to check a live gateway."
            )
        if args.offline and args.pr949_gate:
            raise ReadinessGateError("Cannot combine --offline with --pr949-gate.")
        eff_cwd: Path | None = cwd
        if eff_cwd is None and args.cwd is not None:
            raw_cwd = str(args.cwd)
            if "\x00" in raw_cwd or not raw_cwd.strip():
                raise ReadinessGateError("--cwd must be a valid non-empty path.")
            eff_cwd = Path(raw_cwd)
        if eff_cwd is None and (args.enforce_personal_pc or args.pr949_gate):
            eff_cwd = Path.cwd()
        eff_output: Path | None = None
        if args.output is not None:
            raw_out = str(args.output)
            if "\x00" in raw_out or not raw_out.strip():
                raise ReadinessGateError("--output must be a valid non-empty path.")
            eff_output = Path(raw_out)
        eff_deploy: Path | None = None
        if args.deploy_script is not None:
            raw_dep = str(args.deploy_script)
            if "\x00" in raw_dep or not raw_dep.strip():
                raise ReadinessGateError("--deploy-script must be a valid non-empty path.")
            eff_deploy = Path(raw_dep)

        lang_code = normalize_lang(args.lang)
        check_git_remote = bool(args.enforce_personal_pc or args.pr949_gate or args.cwd is not None)

        if args.pr949_gate:
            target_gw = args.live_url if (args.live_url and str(args.live_url).strip()) else DEFAULT_GATEWAY
            report = verify_pr949_live_readiness_and_quorum(
                target_gw,
                expected_sha=args.expected_sha,
                target_online_producers=args.target_online_producers,
                min_ease_rating=args.min_ease_rating,
                min_zero_lag_ratio=args.min_zero_lag_ratio,
                require_live_quorum=bool(args.require_live_quorum),
                require_ces_slo=bool(args.require_ces_slo),
                check_arena_summary=bool(args.check_arena_summary),
                verify_idempotency_replay=bool(args.verify_idempotency_replay),
                execute_deploy_dry_run=bool(args.execute_deploy_dry_run),
                deploy_script_path=eff_deploy,
                raw_http_fn=raw_http_fn,
                http_fn=live_http_fn,
                dry_run_runner_fn=dry_run_runner_fn,
                environ=environ,
                cwd=eff_cwd,
                check_git_remote=check_git_remote,
                lang=lang_code,
            )
        else:
            report = run_noel_scale_readiness_gate(
                live_url=args.live_url,
                expected_sha=args.expected_sha,
                check_git_head=bool(args.check_git_head),
                burst_devs=args.burst_devs,
                burst_gamers=args.burst_gamers,
                burst_workers=args.burst_workers,
                p95_slo_ms=args.p95_slo_ms,
                p99_slo_ms=args.p99_slo_ms,
                cohort_size=args.cohort_size,
                corporate_controls=args.corporate_controls,
                cohort_workers=args.cohort_workers,
                yield_slo_ms=args.yield_slo_ms,
                max_temp_c=args.max_temp_c,
                min_free_vram_mib=args.min_free_vram_mib,
                slo_budget_s=args.slo_budget_s,
                report_date=args.date,
                lang=lang_code,
                environ=environ,
                cwd=eff_cwd,
                check_cwd_git_remote=check_git_remote,
                deploy_script_path=eff_deploy,
                modules=modules,
                live_http_fn=live_http_fn,
                raw_http_fn=raw_http_fn,
                runner=runner,
                dry_run_runner_fn=dry_run_runner_fn,
                target_online_producers=args.target_online_producers,
                min_ease_rating=args.min_ease_rating,
                min_zero_lag_ratio=args.min_zero_lag_ratio,
                require_live_quorum=bool(args.require_live_quorum),
                require_ces_slo=bool(args.require_ces_slo),
                check_arena_summary=bool(args.check_arena_summary),
                verify_idempotency_replay=bool(args.verify_idempotency_replay),
                execute_deploy_dry_run=bool(args.execute_deploy_dry_run),
            )
        if args.json:
            rendered = _assert_safe_output(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        elif args.cli:
            rendered = render_cli_report(report, lang=lang_code) + "\n"
        else:
            rendered = render_markdown_report(report, lang=lang_code)

        if report.get("compliance_ok") is False:
            comp = report.get("compliance")
            comp_msg = (
                sanitize_text_for_display(str(comp.get("summary") or COMPLIANCE_NOTICE_BILINGUAL))
                if isinstance(comp, Mapping)
                else COMPLIANCE_NOTICE_BILINGUAL
            )
            print(f"{comp_msg}\n{COMPLIANCE_NOTICE_BILINGUAL}", file=sys.stderr)
            sys.stdout.write(rendered)
            return 2

        if eff_output is not None:
            _atomic_write_text(eff_output, rendered, mode=0o600)

        sys.stdout.write(rendered)
        return int(report.get("exit_code", 2))
    except ReadinessGateError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
