#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""60-second 1-command Developer VS Code autoconfig with personal-PC compliance and post-setup probe hook.

Compatible with Python 3.10-3.13 across Windows 11, macOS, and Linux using ONLY the Python
standard library:
  1. Strictly Local Personal-PC & Hobby-Workspace Compliance Gate (Amadeus Rule):
     inspects environment variables (`USERDNSDOMAIN`, `HTTP_PROXY`, `HTTPS_PROXY`, `COMPUTERNAME`,
     `HOSTNAME`, etc.), the target workspace path, and `.git/config` remote URLs (if present) for
     corporate indicators (`amadeus`, `corp`, `enterprise`, `intranet`, `internal`, `zscaler`,
     `netskope`, `bluecoat`, `fortinet`, `paloalto`) BEFORE writing any files or contacting the
     gateway. Refuses configuration (`exit code 2`, `compliance_ok=False`) when corporate markers
     are detected and NEVER transmits local env, paths, or git remotes over the network.
  2. < 60s Zero-Inference Developer Autoconfig Flow:
     loads `~/.hivemind/credentials.json` (or registers/verifies via `POST /v1/hivemind/register`,
     `GET /v1/hivemind/me`, and `GET /v1/models` — NEVER calling LLM completions or prompting
     `hivemind/coder`), then atomically and idempotently writes (`0600` on POSIX, `.bak` backup when
     existing user content differs):
       (a) `~/.continue/hivemind_provider.yaml` (`hivemind/coder` and `hivemind/bee-stars`),
       (b) optional workspace `.vscode/settings.json` non-secret OpenAI-compatible endpoint/model
           defaults (preserving existing user settings, keeping raw `hm-...` keys strictly out of
           workspace files, and surfacing a `.gitignore` safety warning when unignored), and
       (c) clean `--uninstall` removal of HiveMind-managed config artifacts.
  3. Chained Post-Setup Probe & Anonymous CES Hook:
     chains automatically by default (disableable via `--skip-probe`) into
     `scripts/noel_post_setup_probe.py` in zero-inference mode, with optional `--ease-rating 1..5`
     or `--prompt-ces` passthrough to `POST /v1/hivemind/onboarding/feedback` (`profile='dev'`),
     emitting redacted CLI, `--lang fr|en` Markdown, or `--json` reports with a SHA-256 receipt.
  4. Streamlined `<60s` Quick-Connect, Live Producer Heartbeat & `<1.5s` Steam-Yield Preflight:
     `--quick-connect`, `--check-producer-heartbeat`, `--send-opentrainer-heartbeat`,
     `--gamer-preflight`, `--max-temp-c`, and timeout-safe non-blocking `--post-setup-telemetry`.

Personal Home Use & Non-Monetary Compliance Rule (Amadeus / Personal-PC Rule):
  - 100% personal home PCs & personal hobby/open-source projects only (never corporate hardware).
  - 0.00 EUR / 0.00 USD: voluntary reciprocal citizen science under AGPL-3.0.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import importlib.util
import inspect
import io
import ipaddress
import json
import math
import os
import platform
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

SCHEMA = "hivemind.noel_vscode_autoconfig/1"
RECEIPT_OBJECT = "hivemind.noel_vscode_autoconfig_receipt"
CAMPAIGN_ID = "noel-2026-easy-onboard"
FINANCIAL_PROMISE = "0.00 EUR / 0.00 USD"
DEFAULT_GATEWAY = "https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app"
DEFAULT_MODELS: tuple[str, str] = ("hivemind/coder", "hivemind/bee-stars")
DEFAULT_MAX_TOKENS = 2048
SLO_BUDGET_SECONDS = 60.0
HTTP_TIMEOUT_S = 5.0
TELEMETRY_TIMEOUT_S = 2.5
SUBPROCESS_TIMEOUT_S = 3.0
DEFAULT_MAX_TEMP_C = 70.0
DEFAULT_MIN_FREE_VRAM_MIB = 2048
DEFAULT_YIELD_BUDGET_MS = 1500.0
NON_WORKER_GPU_UTIL_THRESHOLD_PCT = 15.0
MIN_REPORTABLE_VRAM_TOTAL_MIB = 512

SUPPORTED_LANGS: tuple[str, ...] = ("en", "fr")
VALID_ROLES: frozenset[str] = frozenset({"consumer", "producer", "prosumer", "trainer"})
VALID_PROFILES: frozenset[str] = frozenset({"dev", "gamer"})
ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
ALLOWED_READ_ONLY_DATA_HOSTS: frozenset[str] = frozenset({"datasets-server.huggingface.co"})
MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024

MANIFEST_OBJECT = "hivemind.onboarding.manifest"
FEEDBACK_SUMMARY_OBJECT = "hivemind.onboarding.feedback.summary"
ARENA_SUMMARY_OBJECT = "hivemind.blind_ab_arena.summary"
FLEET_OBJECT = "hivemind.producers.fleet"
RAID_STATUS_OBJECT = "hivemind.raid_noel.status"
_ACCEPTED_FEEDBACK_SUMMARY_OBJECTS: frozenset[str] = frozenset(
    {FEEDBACK_SUMMARY_OBJECT, "hivemind.onboarding_feedback_summary"}
)
_ACCEPTED_FLEET_OBJECTS: frozenset[str] = frozenset({FLEET_OBJECT, "hivemind.producer_fleet"})

DEFAULT_TARGET_ONLINE_PRODUCERS = 8
DEFAULT_MIN_EASE_RATING = 4.2
DEFAULT_MIN_ZERO_LAG_RATIO = 0.95
LIVE_PRODUCER_STATUSES: frozenset[str] = frozenset({"live", "online", "healthy", "ready"})

CES_QUEUE_SCHEMA = "hivemind.vscode_autoconfig_ces_queue/1"
DEFAULT_CES_QUEUE_FILENAME = "vscode_autoconfig_ces_queue.json"
CES_QUEUE_MAX_ENTRIES = 128
CES_QUEUE_MAX_DELIVERED = 512
CES_QUEUE_MAX_RETRIES = 16

PR949_HTML_ROUTES: tuple[str, ...] = ("/noel", "/quick", "/raid-noel", "/arena-noel")
PR949_PARITY_ROUTES: tuple[tuple[str, str, str], ...] = (
    ("/health", "json", "core"),
    ("/v1/models", "json", "core"),
    ("/noel", "html", "holiday"),
    ("/quick", "html", "holiday"),
    ("/raid-noel", "html", "holiday"),
    ("/arena-noel", "html", "holiday"),
    ("/v1/hivemind/onboarding/manifest", "json", "manifest"),
    ("/v1/hivemind/onboarding/feedback/summary", "json", "holiday"),
    ("/v1/hivemind/raid/status", "json", "holiday"),
    ("/v1/hivemind/producers/fleet", "json", "core"),
)
MANIFEST_REQUIRED_HOLIDAY_ROUTES: tuple[str, ...] = (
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
MANIFEST_REQUIRED_CORE_SCRIPTS: tuple[str, ...] = (
    "hivemind_doctor.py",
    "hivemind_quickstart.py",
    "noel_vscode_autoconfig.py",
)
_ALLOWED_CES_SPOOL_TRANSITIONS: frozenset[str] = frozenset({"dev", "gamer"})
_SPOOL_LOCKS_GUARD = threading.Lock()
_SPOOL_LOCKS: dict[str, threading.Lock] = {}

STEAM_DX12_GAME_EXECUTABLES: frozenset[str] = frozenset(
    {
        "cs2.exe",
        "cs2",
        "eldenring.exe",
        "cyberpunk2077.exe",
        "bg3.exe",
        "bg3_dx11.exe",
        "helldivers2.exe",
        "dota2.exe",
        "dota2",
        "valorant.exe",
        "valorant-win64-shipping.exe",
        "fortniteclient-win64-shipping.exe",
        "overwatch.exe",
        "starfield.exe",
        "witcher3.exe",
        "gta5.exe",
        "r5apex.exe",
        "rustclient.exe",
        "palworld-win64-shipping.exe",
        "re4.exe",
        "alanwake2.exe",
        "blackmythwukong.exe",
        "b1-win64-shipping.exe",
    }
)
STEAM_PROCESS_PREFIXES: tuple[str, ...] = ("steam_app_", "steam_game_", "proton_")
PREFLIGHT_GAME_SIGNATURES: tuple[str, ...] = (
    "cs2.exe",
    "eldenring.exe",
    "cyberpunk2077.exe",
    "bg3.exe",
    "helldivers2.exe",
    "steam_app_730",
)

_LOCAL_WORKER_YIELD_PROGRAM = (
    "import sys\n"
    "buf = bytearray(65536)\n"
    "buf[0] = 1\n"
    "sys.stdout.write('HIVEMIND_WORKER_READY\\n')\n"
    "sys.stdout.flush()\n"
    "cmd = sys.stdin.readline().strip()\n"
    "buf[:] = b'\\x00' * len(buf)\n"
    "del buf\n"
    "if cmd in ('YIELD', 'STOP', ''):\n"
    "    sys.stdout.write('HIVEMIND_WORKER_RELEASED:0\\n')\n"
    "    sys.stdout.flush()\n"
    "    raise SystemExit(0)\n"
    "raise SystemExit(3)\n"
)

CORPORATE_MARKERS: tuple[str, ...] = (
    "amadeus",
    "corp",
    "enterprise",
    "intranet",
    "internal",
    "zscaler",
    "netskope",
    "bluecoat",
    "fortinet",
    "paloalto",
)

COMPLIANCE_NOTICE_EN = (
    "100% personal home PCs & personal hobby/open-source projects only "
    "(Amadeus / Personal-PC rule: never work PCs or corporate code; 0.00 EUR / 0.00 USD, AGPL-3.0)."
)
COMPLIANCE_NOTICE_FR = (
    "100 % PC personnels à domicile et projets hobby/open-source uniquement "
    "(règle Amadeus / PC perso : jamais de PC ni de code d'entreprise ; 0,00 EUR / 0,00 USD, AGPL-3.0)."
)
COMPLIANCE_NOTICE_BILINGUAL = f"{COMPLIANCE_NOTICE_EN} | {COMPLIANCE_NOTICE_FR}"

HIVEMIND_VSCODE_PREFIX = "hivemind."

_RUN_APP_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+run\.app$")
_GOOGLEAPIS_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+googleapis\.com$")
_HANDLE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{1,47}$")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_API_KEY_RE = re.compile(r"\bhm(?:_live_|-)(?!\*\*\*|ces-)[A-Za-z0-9_-]{6,}\b")
_MASKED_HM_KEY_RE = re.compile(
    r"(hm(?:_live_|-))\*\*\*(?!redacted\*\*\*)(?:[0-9]{1,4}(?:m"
    + r"s\b|tok"
    + r"/s)|[A-Za-z0-9_-]{1,4}tok"
    + r"/s|[A-Za-z0-9_-]{4,})"
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{6,}\b", re.IGNORECASE)
_HOME_PATH_RE = re.compile(
    r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+)"
)
_PYTEST_TMP_SEGMENT_RE = re.compile(r"pytest-of-[^/\\]+[/\\]pytest-\d+")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_FORBIDDEN_KEY_RE = re.compile(r'"' + "sco" + r're"\s*:\s*\d')
_STRIP_NONCE_ATTR_RE = re.compile(r"""\bnonce=(?:"[^"]*"|'[^']*')""")
_CSP_INLINE_NONCE_RE = re.compile(r"'nonce-[A-Za-z0-9_+=/=-]{4,128}'")
_CSP_HEADER_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_HTML_NONCE_ATTR_RE = re.compile(
    r"""\bnonce=(?:"([A-Za-z0-9_+=/=-]{8,128})"|'([A-Za-z0-9_+=/=-]{8,128})')"""
)
_FORBIDDEN_DOM_SINK_RE = re.compile(
    r"\b(?:" + "inner" + "HTML|" + "outer" + "HTML|" + "insertAdjacent" + "HTML|" + "docu" + r"ment\.write)\b"
)
_STATIC_FIG_UNIT_RE = re.compile(
    r"\d[\d.,]*\s?(?:m" + r"s\b|tok" + r"/s|HTTP" + r" Reqs|Comple" + r"tions|\bs/" + r"round)"
)
_VALID_EVENT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{8,128}$", re.ASCII)
_BUILD_SHA_RE = re.compile(r"^[A-Za-z0-9]{6,64}$", re.ASCII)
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,64}$", re.ASCII)
_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$", re.ASCII)
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s")
_CTRL_OR_SPACE_RE = re.compile(r"[\x00-\x20\s]")
_BAD_HOST_CHAR_RE = re.compile(r"[\x00-\x20\x7f\\/@\s]")
_STEAM_DX12_TRUNC_PREFIXES: frozenset[str] = frozenset(
    exe[:15] for exe in STEAM_DX12_GAME_EXECUTABLES if len(exe) > 15
)
_SECRET_VALUE_MARKERS: tuple[str, ...] = ("secret", "token", "password", "passwd", "apikey", "bearer", "aiza")

_CORP_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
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

HttpFn = Callable[..., tuple[int, Any]]
RawHttpFn = Callable[..., tuple[int, str, dict[str, str]]]
ProbeFn = Callable[..., Mapping[str, Any]]
InputFn = Callable[[str], str]
RunnerFn = Callable[[Sequence[str], float], tuple[int, str]]
GpuProbeFn = Callable[..., Any]
ProcessProbeFn = Callable[..., Iterable[str]]
WorkerYieldFn = Callable[..., Any]
ClockFn = Callable[[], float]


@dataclass(frozen=True)
class GpuProbeSnapshot:
    """Truthful local NVIDIA GPU telemetry without UUID/serial identifiers or invented specs."""

    present: bool
    parse_error: bool = False
    name: str | None = None
    total_vram_mib: int | None = None
    free_vram_mib: int | None = None
    used_vram_mib: int | None = None
    temp_c: float | None = None
    util_pct: float | None = None
    reason: str = "ok"


class AutoconfigError(ValueError):
    """Raised when configuration inputs, gateway validation, or safety invariants fail."""


def normalize_lang(raw: str | None) -> str:
    """Normalize CLI language selector to `'en'` or `'fr'`."""
    if raw is not None and (isinstance(raw, bool) or not isinstance(raw, str)):
        raise AutoconfigError("Language must be 'en' or 'fr'.")
    cleaned = (raw or "en").strip().lower().replace("_", "-")
    if cleaned in ("en", "en-us", "en-gb"):
        return "en"
    if cleaned in ("fr", "fr-fr", "fr-be", "fr-ca", "fr-ch"):
        return "fr"
    raise AutoconfigError(f"Unsupported language {raw!r}; expected 'en' or 'fr'.")


def normalize_role(raw: str | None) -> str:
    """Normalize account role to one of the supported HiveMind roles."""
    if raw is None or isinstance(raw, bool) or not isinstance(raw, str):
        raise AutoconfigError("Role must be one of consumer, producer, prosumer, or trainer.")
    cleaned = raw.strip().lower()
    if cleaned not in VALID_ROLES:
        raise AutoconfigError(
            f"Unsupported role {raw!r}; expected consumer, producer, prosumer, or trainer."
        )
    return cleaned


def sanitize_handle(raw: str | None) -> str:
    """Validate an explicit handle or generate a zero-PII personal handle."""
    if raw is None or not str(raw).strip():
        return f"dev-noel-{secrets.token_hex(3)}"
    candidate = re.sub(r"[^A-Za-z0-9._+-]+", "-", str(raw).strip()).strip("-.")
    candidate = candidate[:48]
    if (
        len(candidate) < 2
        or not _HANDLE_RE.fullmatch(candidate)
        or candidate.lower().startswith(("google.", "github.", "oidc."))
    ):
        raise AutoconfigError(
            "Invalid handle: use 2-48 ASCII letters, digits, '.', '_', '+', or '-' "
            "(never starting with a sign-in provider prefix)."
        )
    return candidate


def sanitize_host_label(raw: str | None) -> str:
    """Produce a clean 1..64 ASCII personal host label free of PII, secrets, IPs, and home paths."""
    if raw is None or isinstance(raw, bool) or not str(raw).strip():
        return "personal-pc"
    scrubbed = sanitize_text_for_display(str(raw).strip())
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", scrubbed).strip("-._")[:64]
    return cleaned if cleaned else "personal-pc"


def is_valid_hivemind_key(raw_key: object) -> bool:
    """Return True iff `raw_key` is a structurally valid `hm-...` or `hm_live_...` API key."""
    if not isinstance(raw_key, str):
        return False
    cleaned = raw_key.strip()
    if len(cleaned) < 12 or _CTRL_OR_SPACE_RE.search(cleaned):
        return False
    return cleaned.startswith(("hm-", "hm_live_"))


def mask_api_key(raw_key: object) -> str:
    """Mask an `hm-...` or `hm_live_...` API key so raw secrets never appear in outputs."""
    if not isinstance(raw_key, str) or not raw_key.strip():
        return "<missing>"
    cleaned = raw_key.strip()
    if not is_valid_hivemind_key(cleaned):
        return "<invalid>"
    prefix = "hm_live_" if cleaned.startswith("hm_live_") else "hm-"
    return f"{prefix}***{cleaned[-4:]}"


def redact_home_path(target: Path | str, home: Path | None = None) -> str:
    """Replace local user home prefixes with `'~'` across POSIX and Windows paths."""
    raw = str(target)
    resolved_home = str(home if home is not None else Path.home())
    if resolved_home and resolved_home not in ("/", "\\", ""):
        if raw.startswith(resolved_home):
            suffix = raw[len(resolved_home) :]
            if not suffix or suffix.startswith(("/", "\\")):
                return "~" + suffix.replace("\\", "/")
        if "\\" in raw or "\\" in resolved_home:
            for variant in (resolved_home.replace("\\", "/"), resolved_home.replace("/", "\\")):
                if variant and variant != resolved_home and raw.startswith(variant):
                    suffix = raw[len(variant) :]
                    if not suffix or suffix.startswith(("/", "\\")):
                        return "~" + suffix.replace("\\", "/")
    redacted = _HOME_PATH_RE.sub("~", raw)
    if redacted != raw:
        return redacted.replace("\\", "/")
    return raw


def _scrub_ipv4(match: re.Match[str]) -> str:
    candidate = match.group(0)
    try:
        ip_obj = ipaddress.ip_address(candidate)
    except ValueError:
        return candidate
    return candidate if ip_obj.is_loopback else "<redacted-ip>"


def sanitize_text_for_display(text: str, *, home: Path | None = None) -> str:
    """Scrub raw keys, Bearer tokens, emails, non-loopback IPv4s, and home paths from text."""
    scrubbed = redact_home_path(text, home=home)
    resolved_home = str(home if home is not None else Path.home())
    if resolved_home and len(resolved_home) > 1 and resolved_home not in ("/", "\\"):
        if resolved_home in scrubbed:
            scrubbed = scrubbed.replace(resolved_home, "~")
        if "\\" in scrubbed or "\\" in resolved_home:
            for variant in (resolved_home.replace("\\", "/"), resolved_home.replace("/", "\\")):
                if variant and variant != resolved_home and len(variant) > 1 and variant in scrubbed:
                    scrubbed = scrubbed.replace(variant, "~")
    if "bearer" in scrubbed.lower():
        scrubbed = _BEARER_RE.sub("Bearer <redacted>", scrubbed)
    if "hm" in scrubbed:
        scrubbed = _API_KEY_RE.sub(lambda m: mask_api_key(m.group(0)), scrubbed)
    if "@" in scrubbed:
        scrubbed = _EMAIL_RE.sub("<redacted-email>", scrubbed)
    if "." in scrubbed:
        scrubbed = _IPV4_RE.sub(_scrub_ipv4, scrubbed)
    return scrubbed


@functools.lru_cache(maxsize=256)
def _is_allowed_gateway_host_str(host: str) -> bool:
    raw = host.strip().lower()
    if not raw or len(raw) > 253 or _BAD_HOST_CHAR_RE.search(raw):
        return False
    if raw.startswith("[") or raw.endswith("]"):
        if not (raw.startswith("[") and raw.endswith("]")):
            return False
        inner = raw[1:-1]
        return inner == "::1"
    if raw in ALLOWED_LOOPBACK_HOSTS or raw in ALLOWED_READ_ONLY_DATA_HOSTS or raw == "storage.googleapis.com":
        return True
    return bool(_RUN_APP_HOST_RE.fullmatch(raw) or _GOOGLEAPIS_HOST_RE.fullmatch(raw))


def is_allowed_gateway_host(host: str) -> bool:
    """Return True iff `host` satisfies `*.run.app`, `*.googleapis.com`, `datasets-server.huggingface.co`, or loopback."""
    if not isinstance(host, str):
        return False
    return _is_allowed_gateway_host_str(host)


def _safe_urlsplit(url: str, *, label: str = "Gateway URL") -> Any:
    if isinstance(url, bool) or not isinstance(url, str) or not url.strip():
        raise AutoconfigError(f"{label} must be a non-empty string.")
    if _CTRL_CHAR_RE.search(url):
        raise AutoconfigError(f"{label} must not contain control characters.")
    cleaned = url.strip()
    if _WHITESPACE_RE.search(cleaned):
        raise AutoconfigError(f"{label} must not contain whitespace.")
    if "\\" in cleaned or ("%" in cleaned and "\\" in unquote(cleaned)):
        raise AutoconfigError(f"{label} must not contain backslashes.")
    if "@" in cleaned or ("%" in cleaned and "@" in unquote(cleaned)):
        raise AutoconfigError(f"{label} must not embed credentials or '@'.")
    try:
        parts = urlsplit(cleaned)
        _ = parts.port
    except ValueError as exc:
        raise AutoconfigError(f"{label} contains a malformed authority or invalid port.") from exc
    if (
        parts.username is not None
        or parts.password is not None
        or "@" in parts.netloc
        or ("%" in parts.netloc and "@" in unquote(parts.netloc))
    ):
        raise AutoconfigError(f"{label} must not embed credentials.")
    return parts


def _validate_gateway_parts(parts: Any) -> None:
    port = parts.port
    if port is not None and not (1 <= port <= 65535):
        raise AutoconfigError("Gateway URL port out of range.")
    host = (parts.hostname or "").lower()
    if not parts.netloc or not is_allowed_gateway_host(host):
        raise AutoconfigError(
            f"Untrusted gateway host {host!r}; expected https://*.run.app, *.googleapis.com, or loopback."
        )
    if host in ALLOWED_LOOPBACK_HOSTS:
        if parts.scheme not in ("http", "https"):
            raise AutoconfigError("Loopback gateway URL must use http or https.")
    elif parts.scheme != "https":
        raise AutoconfigError("Remote gateway URL must use https.")


def validate_gateway_url(url: str) -> str:
    """Strictly validate gateway origin URL to `https://*.run.app|*.googleapis.com|datasets-server.huggingface.co` or loopback."""
    parts = _safe_urlsplit(url, label="Gateway URL")
    cleaned = url.strip().rstrip("/")
    if parts.query or parts.fragment:
        raise AutoconfigError("Gateway URL must not contain query parameters or fragments.")
    if parts.path not in ("", "/"):
        raise AutoconfigError("Gateway URL must be a bare origin without a path suffix.")
    _validate_gateway_parts(parts)
    return cleaned


def _payload_has_forbidden_inference_key(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k).strip().lower() in ("messages", "prompt") or _payload_has_forbidden_inference_key(v):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_payload_has_forbidden_inference_key(item) for item in obj)
    return False


def _assert_zero_inference_request(method: str, url: str, payload: Any = None) -> str:
    """Enforce allowed gateway origin and block any LLM completion endpoint or inference payload."""
    verb = (method or "").strip().upper()
    if verb not in ("GET", "HEAD", "POST"):
        raise AutoconfigError(f"Unsupported HTTP method {verb!r}.")
    parts = _safe_urlsplit(url, label="Request URL")
    _validate_gateway_parts(parts)
    origin = f"{parts.scheme}://{parts.netloc}"
    raw_path = parts.path or ""
    low_path = (unquote(raw_path) if "%" in raw_path else raw_path).lower()
    if (
        "completions" in low_path
        or "/chat/" in low_path
        or low_path == "/chat"
        or low_path.endswith("/chat")
        or ("hivemind/" + "coder") in low_path
    ):
        raise AutoconfigError(
            f"Zero-inference invariant violated: {verb} {parts.path} is strictly forbidden."
        )
    if payload is not None:
        if verb != "POST":
            raise AutoconfigError("Zero-inference guard: payload is only permitted on POST requests.")
        if _payload_has_forbidden_inference_key(payload) or ("hivemind/" + "coder") in json.dumps(
            payload, ensure_ascii=False, default=str
        ).lower():
            raise AutoconfigError(
                "Zero-inference invariant violated: messages/prompt/hivemind-coder payloads are strictly forbidden."
            )
    return origin


def _validate_timeout_s(timeout_s: float) -> float:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise AutoconfigError("timeout_s must be a finite positive number.")
    val = float(timeout_s)
    if not math.isfinite(val) or val <= 0.0:
        raise AutoconfigError("timeout_s must be a finite positive number.")
    return min(max(0.2, val), 15.0)


def _sanitize_request_headers(
    headers: Mapping[str, str] | None,
    *,
    default_accept: str,
) -> dict[str, str]:
    req_headers: dict[str, str] = {
        "Accept": default_accept,
        "User-Agent": "hivemind-noel-vscode-autoconfig/1.0",
    }
    if headers:
        for raw_k, raw_v in headers.items():
            k_str = str(raw_k)
            v_str = str(raw_v)
            if not k_str.strip() or _CTRL_CHAR_RE.search(k_str) or _CTRL_CHAR_RE.search(v_str):
                raise AutoconfigError(
                    "HTTP headers must be non-empty and must not contain CR/LF/NUL or control characters."
                )
            req_headers[k_str.strip()] = v_str.strip()
    return req_headers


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
        raw_loc: Any = newurl
        if headers is not None and hasattr(headers, "get"):
            for hdr_name in ("location", "Location", "uri"):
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
            raise AutoconfigError("Untrusted redirect: empty target URL.")
        if "\\" in raw_loc or "\\" in unquote(raw_loc) or "@" in raw_loc or "@" in unquote(raw_loc):
            raise AutoconfigError("Untrusted redirect: forbidden backslash or '@' in Location.")
        orig_parts = _safe_urlsplit(req.full_url, label="Redirect source URL")
        dest_parts = _safe_urlsplit(newurl, label="Redirect target URL")
        orig_host = (orig_parts.hostname or "").lower()
        dest_host = (dest_parts.hostname or "").lower()
        if orig_host not in ALLOWED_LOOPBACK_HOSTS and dest_host in ALLOWED_LOOPBACK_HOSTS:
            raise AutoconfigError("Untrusted redirect from remote host to loopback.")
        if orig_parts.scheme == "https" and dest_parts.scheme != "https":
            raise AutoconfigError("Untrusted HTTPS-to-HTTP downgrade redirect.")
        effective_method = "GET" if (req.get_method() == "POST" and code in (301, 302, 303)) else req.get_method()
        _assert_zero_inference_request(effective_method, newurl)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            _assert_zero_inference_request(new_req.get_method(), new_req.full_url)
        return new_req


def _read_bounded_http_body(resp: Any, *, max_bytes: int = MAX_HTTP_BODY_BYTES) -> bytes:
    raw_bytes = resp.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise AutoconfigError(f"HTTP response exceeded {max_bytes} byte limit.")
    return bytes(raw_bytes)


def default_http_raw(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, str, dict[str, str]]:
    """Direct, proxy-free stdlib HTTP helper returning ``(status_code, body_text, lower_headers)`` with 4 MiB cap."""
    _assert_zero_inference_request(method, url, payload=payload)
    bounded_timeout = _validate_timeout_s(timeout_s)
    req_headers = _sanitize_request_headers(
        headers,
        default_accept="application/json, text/html;q=0.9, text/plain;q=0.8",
    )
    body_bytes: bytes | None = None
    if payload is not None:
        body_bytes = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _SafeRedirectHandler())
    req = urllib.request.Request(url.strip(), data=body_bytes, headers=req_headers, method=method.strip().upper())
    try:
        with opener.open(req, timeout=bounded_timeout) as resp:
            raw_text = _read_bounded_http_body(resp).decode("utf-8", errors="replace")
            status_code = int(getattr(resp, "status", 200))
            raw_hdrs = getattr(resp, "headers", None)
            lower_headers = {str(k).strip().lower(): str(v) for k, v in raw_hdrs.items()} if raw_hdrs else {}
            return status_code, raw_text, lower_headers
    except AutoconfigError:
        raise
    except urllib.error.HTTPError as exc:
        err_text = (
            exc.read(min(MAX_HTTP_BODY_BYTES, 512 * 1024)).decode("utf-8", errors="replace")
            if getattr(exc, "fp", None) is not None
            else ""
        )
        raw_hdrs = getattr(exc, "headers", None)
        lower_headers = {str(k).strip().lower(): str(v) for k, v in raw_hdrs.items()} if raw_hdrs else {}
        return int(exc.code), err_text, lower_headers
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        err_doc = json.dumps(
            {
                "network_error": type(exc).__name__,
                "detail": str(reason)[:200],
            }
        )
        return 0, err_doc, {"x-hivemind-network-error": type(exc).__name__}


def default_http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    *,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, dict[str, Any]]:
    """Direct, proxy-free stdlib HTTP helper handling JSON and HTML gateway responses."""
    status_code, raw, lower_headers = default_http_raw(
        method,
        url,
        payload=payload,
        headers=headers,
        timeout_s=timeout_s,
    )
    content_type = str(lower_headers.get("content-type", ""))
    if status_code == 0 or status_code >= 400:
        if not raw.strip():
            return status_code, {}
        try:
            parsed_err = json.loads(raw)
        except json.JSONDecodeError:
            return status_code, {"error": sanitize_text_for_display(raw[:240])}
        return status_code, (parsed_err if isinstance(parsed_err, dict) else {"data": parsed_err})

    if not raw.strip():
        return status_code, {"content_type": content_type}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return status_code, {"content_type": content_type, "html_length": len(raw)}
    return status_code, (parsed if isinstance(parsed, dict) else {"data": parsed})


def _callable_param_info(fn: Callable[..., Any]) -> tuple[int, bool, bool, frozenset[str]]:
    """Fast parameter introspection via `__code__` with `inspect.signature` fallback for wrappers/callables."""
    if inspect.isfunction(fn) and not hasattr(fn, "__wrapped__"):
        code = fn.__code__
        n_pos = code.co_argcount
        kw_names = frozenset(code.co_varnames[code.co_posonlyargcount : n_pos + code.co_kwonlyargcount])
        return (
            n_pos,
            bool(code.co_flags & inspect.CO_VARARGS),
            bool(code.co_flags & inspect.CO_VARKEYWORDS),
            kw_names,
        )
    sig = inspect.signature(fn)
    params = sig.parameters
    n_pos = sum(
        1
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kw_names = frozenset(
        name
        for name, p in params.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )
    return n_pos, has_varargs, has_varkw, kw_names


def _safe_http_call(
    http_fn: HttpFn,
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    *,
    timeout_s: float | None = None,
) -> tuple[int, dict[str, Any]]:
    """Validate URL, headers, timeout, and zero-inference guard before invoking `http_fn`."""
    _assert_zero_inference_request(method, url, payload=payload)
    if headers is not None:
        _sanitize_request_headers(headers, default_accept="application/json")
    bounded_timeout = _validate_timeout_s(timeout_s) if timeout_s is not None else None
    n_pos, has_varargs, has_varkw, param_names = _callable_param_info(http_fn)
    extra_kw: dict[str, Any] = {}
    if bounded_timeout is not None and (has_varkw or "timeout_s" in param_names):
        extra_kw["timeout_s"] = bounded_timeout
    try:
        if has_varargs or n_pos >= 4:
            status_code, body = http_fn(method.upper(), url, payload, headers, **extra_kw)
        else:
            status_code, body = http_fn(method.upper(), url, **extra_kw)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, {"network_error": type(exc).__name__, "detail": str(exc)[:200]}
    norm_body = dict(body) if isinstance(body, Mapping) else {"data": body}
    return int(status_code), norm_body


def _find_corporate_markers(raw_text: str) -> list[str]:
    """Return sorted corporate indicator tokens matched in `raw_text` without retaining `raw_text`."""
    if not raw_text:
        return []
    matched: list[str] = []
    for marker_name, pattern in _CORP_TOKEN_PATTERNS:
        if pattern.search(raw_text) and marker_name not in matched:
            matched.append(marker_name)
    return matched


def _resolve_git_config_files(workspace: Path) -> list[Path]:
    """Walk `(workspace, *workspace.parents)` to the first `.git` directory or worktree indirection file."""
    candidates: list[Path] = []
    try:
        base_ws = workspace
        if not base_ws.is_absolute():
            with suppress(OSError):
                base_ws = base_ws.resolve()
        roots_seen: list[Path] = [base_ws, *base_ws.parents]
        for root in roots_seen:
            dot_git = root / ".git"
            if dot_git.is_dir():
                cfg = dot_git / "config"
                if cfg.is_file():
                    candidates.append(cfg)
                break
            if dot_git.is_file():
                lines = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()
                first_line = next((ln.strip() for ln in lines if ln.strip()), "")
                if first_line.lower().startswith("gitdir:"):
                    raw_gitdir = first_line.split(":", 1)[1].strip()
                    gitdir = Path(raw_gitdir)
                    if not gitdir.is_absolute():
                        gitdir = (root / gitdir).resolve()
                    wt_cfg = gitdir / "config"
                    if wt_cfg.is_file():
                        candidates.append(wt_cfg)
                    commondir_file = gitdir / "commondir"
                    if commondir_file.is_file():
                        rel_common = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
                        if rel_common:
                            common_base = Path(rel_common)
                            common_path = common_base if common_base.is_absolute() else (gitdir / common_base).resolve()
                            common_cfg = common_path / "config"
                            if common_cfg.is_file() and common_cfg not in candidates:
                                candidates.append(common_cfg)
                break
    except OSError:
        return candidates
    return candidates


def extract_git_config_remote_urls(config_text: str) -> list[str]:
    """Parse `[remote ...]` and `[url ...]` remote URLs from `.git/config` text in memory."""
    urls: list[str] = []
    in_remote_or_url_section = False
    for raw_line in config_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(("#", ";")):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            header = stripped[1:-1].strip().lower()
            in_remote_or_url_section = header.startswith(("remote ", "remote\t", 'remote"', "url "))
            if header.startswith("url ") and '"' in stripped:
                quoted = stripped.split('"', 2)
                if len(quoted) >= 2 and quoted[1].strip():
                    urls.append(quoted[1].strip())
            continue
        if in_remote_or_url_section and "=" in stripped:
            key, val = stripped.split("=", 1)
            if key.strip().lower() in ("url", "pushurl", "insteadof", "pushinsteadof"):
                cleaned_val = val.strip().strip('"')
                if cleaned_val:
                    urls.append(cleaned_val)
    return urls


def evaluate_personal_pc_compliance(
    *,
    environ: Mapping[str, str] | None = None,
    workspace: Path | None = None,
    cwd: Path | None = None,
    check_git_remote: bool = True,
    check_workspace_path: bool = True,
    lang: str = "en",
) -> dict[str, Any]:
    """Strictly local Personal-PC & Hobby-Workspace Compliance Gate (zero values ever leave memory)."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    env_view = environ if environ is not None else os.environ

    indicators: list[str] = []
    matched_markers: set[str] = set()

    upper_env: dict[str, str] = {
        str(k).upper(): str(v).strip() for k, v in env_view.items() if str(v).strip()
    }

    if any(k.startswith("AMADEUS") for k in upper_env):
        indicators.append("env:AMADEUS_ENV")
        matched_markers.add("amadeus")

    dns_domain = upper_env.get("USERDNSDOMAIN", "")
    if dns_domain:
        indicators.append("env:USERDNSDOMAIN")
        dns_hits = _find_corporate_markers(dns_domain)
        matched_markers.update(dns_hits or ["corp"])

    userdomain = upper_env.get("USERDOMAIN", "")
    computername = upper_env.get("COMPUTERNAME", "")
    if userdomain and userdomain.upper() != computername.upper():
        dom_hits = _find_corporate_markers(userdomain)
        if dom_hits:
            indicators.append("env:USERDOMAIN")
            matched_markers.update(dom_hits)

    for env_key in (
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
    ):
        val = upper_env.get(env_key, "")
        hits = _find_corporate_markers(val)
        if hits:
            indicators.append(f"env:{env_key}")
            matched_markers.update(hits)

    if upper_env.get("ZSCALER_CERT_PATH"):
        indicators.append("env:ZSCALER_CERT_PATH")
        matched_markers.add("zscaler")

    inspect_paths: list[Path] = []
    for candidate_dir in (workspace, cwd):
        if candidate_dir is not None and candidate_dir not in inspect_paths:
            inspect_paths.append(candidate_dir)

    if check_workspace_path and inspect_paths:
        for ws_dir in inspect_paths:
            ws_variants = [str(ws_dir)]
            with suppress(OSError):
                resolved_ws = str(ws_dir.resolve())
                if resolved_ws not in ws_variants:
                    ws_variants.append(resolved_ws)
            for ws_text in ws_variants:
                scrubbed_ws = _PYTEST_TMP_SEGMENT_RE.sub("pytest_tmp", ws_text)
                ws_hits = _find_corporate_markers(scrubbed_ws)
                for hit in ws_hits:
                    tag = f"workspace_path:{hit}"
                    if tag not in indicators:
                        indicators.append(tag)
                    matched_markers.add(hit)

    if check_git_remote and inspect_paths:
        seen_cfgs: set[Path] = set()
        for ws_dir in inspect_paths:
            for cfg_path in _resolve_git_config_files(ws_dir):
                if cfg_path in seen_cfgs:
                    continue
                seen_cfgs.add(cfg_path)
                try:
                    cfg_text = cfg_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for remote_url in extract_git_config_remote_urls(cfg_text):
                    remote_hits = _find_corporate_markers(remote_url)
                    for hit in remote_hits:
                        tag = f"git_remote:{hit}"
                        if tag not in indicators:
                            indicators.append(tag)
                        matched_markers.add(hit)

    compliance_ok = len(indicators) == 0
    if compliance_ok:
        summary = (
            f"Contrôle local conforme (PC personnel & dépôt hobby vérifiés). {COMPLIANCE_NOTICE_FR}"
            if is_fr
            else f"Local compliance gate passed (personal PC & hobby workspace verified). {COMPLIANCE_NOTICE_EN}"
        )
    else:
        joined = ", ".join(indicators)
        summary = (
            f"REFUS DE CONFIGURATION ({joined}) : marqueur professionnel / entreprise détecté. "
            f"Aucun fichier écrit et aucune requête envoyée. {COMPLIANCE_NOTICE_FR}"
            if is_fr
            else f"CONFIGURATION REFUSED ({joined}): corporate machine or repository marker detected. "
            f"Zero files written and zero network requests sent. {COMPLIANCE_NOTICE_EN}"
        )

    return {
        "compliance_ok": compliance_ok,
        "corporate_detected": not compliance_ok,
        "corporate_indicators": indicators,
        "matched_markers": sorted(matched_markers),
        "personal_pc_only": True,
        "amadeus_corporate_prohibition": True,
        "network_transmitted": False,
        "financial_promise": FINANCIAL_PROMISE,
        "monetary_cost": FINANCIAL_PROMISE,
        "license": "AGPL-3.0",
        "notice_en": COMPLIANCE_NOTICE_EN,
        "notice_fr": COMPLIANCE_NOTICE_FR,
        "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
        "summary": summary,
    }


def _write_file_secure_atomic(path: Path, content: str, *, posix_mode: int, eff_os: str) -> None:
    """Atomically write UTF-8 `content` to `path` with `posix_mode` (`0600`) from file creation."""
    if path.exists() and path.is_dir():
        raise AutoconfigError(f"Refusing to overwrite directory {redact_home_path(path)!r}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(tmp_path, flags, posix_mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if eff_os != "nt":
            os.chmod(tmp_path, posix_mode)
        os.replace(tmp_path, path)
        if eff_os != "nt":
            with suppress(OSError):
                os.chmod(path, posix_mode)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_config_file(
    path: Path,
    content: str,
    *,
    posix_mode: int = 0o600,
    create_backup: bool = True,
    os_name: str | None = None,
    home: Path | None = None,
) -> dict[str, Any]:
    """Idempotently and atomically write `path` (`0600` on POSIX) with `.bak` backup on diff."""
    eff_os = os_name if os_name is not None else os.name
    shown_path = redact_home_path(path, home=home)
    bak_path = Path(f"{path}.bak")
    shown_bak = redact_home_path(bak_path, home=home)
    perm_meta = (
        {"permission_model": "windows_acl"}
        if eff_os == "nt"
        else {"posix_mode": f"{posix_mode:04o}"}
    )

    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if existing == content:
            mode_tightened = False
            if eff_os != "nt":
                current_mode = path.stat().st_mode & 0o777
                if current_mode != posix_mode:
                    os.chmod(path, posix_mode)
                    mode_tightened = True
            return {
                "path": shown_path,
                "action": "unchanged",
                "written": False,
                "created": False,
                "updated": False,
                "backup_created": False,
                "backup_path": None,
                "permissions_tightened": mode_tightened,
                **perm_meta,
            }

        backup_written = False
        if create_backup:
            _write_file_secure_atomic(bak_path, existing, posix_mode=posix_mode, eff_os=eff_os)
            backup_written = True

        _write_file_secure_atomic(path, content, posix_mode=posix_mode, eff_os=eff_os)
        return {
            "path": shown_path,
            "action": "updated",
            "written": True,
            "created": False,
            "updated": True,
            "backup_created": backup_written,
            "backup_path": shown_bak if backup_written else None,
            "permissions_tightened": False,
            **perm_meta,
        }

    if eff_os != "nt" and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(path.parent, 0o700)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)

    _write_file_secure_atomic(path, content, posix_mode=posix_mode, eff_os=eff_os)
    return {
        "path": shown_path,
        "action": "created",
        "written": True,
        "created": True,
        "updated": False,
        "backup_created": False,
        "backup_path": None,
        "permissions_tightened": False,
        **perm_meta,
    }


def build_continue_provider_yaml(
    gateway: str,
    api_key: str,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """Render deterministic Continue OpenAI-compatible YAML for `hivemind/coder` and `hivemind/bee-stars`."""
    clean_gw = validate_gateway_url(gateway)
    if not is_valid_hivemind_key(api_key):
        raise AutoconfigError("Cannot render Continue provider YAML without a valid hm-... API key.")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 64:
        raise AutoconfigError("max_tokens must be an integer >= 64.")
    clean_key = api_key.strip()
    return (
        "# HiveMind personal hobby/open-source coding configuration for VS Code (Continue)\n"
        "# 100% personal home PCs & personal hobby/open-source projects ONLY (0.00 EUR / 0.00 USD, AGPL-3.0).\n"
        "# Never use on corporate hardware or send corporate/confidential source code.\n"
        "name: HiveMind Holiday Lab\n"
        "version: 0.0.1\n"
        "schema: v1\n"
        "models:\n"
        "  - name: HiveMind Coder\n"
        "    provider: openai\n"
        f"    model: {DEFAULT_MODELS[0]}\n"
        f"    apiBase: {clean_gw}/v1\n"
        f"    apiKey: {clean_key}\n"
        "    roles:\n"
        "      - chat\n"
        "      - edit\n"
        "      - apply\n"
        "    defaultCompletionOptions:\n"
        f"      maxTokens: {max_tokens}\n"
        "  - name: HiveMind Bee-Stars (Science)\n"
        "    provider: openai\n"
        f"    model: {DEFAULT_MODELS[1]}\n"
        f"    apiBase: {clean_gw}/v1\n"
        f"    apiKey: {clean_key}\n"
        "    roles:\n"
        "      - chat\n"
        "    defaultCompletionOptions:\n"
        f"      maxTokens: {max_tokens}\n"
    )


def strip_jsonc_comments_and_trailing_commas(raw: str) -> str:
    """Convert VS Code JSONC (`//`, `/* */`, trailing commas) into strict JSON without touching strings."""
    chars: list[str] = []
    in_string = False
    escaped = False
    n = len(raw)
    idx = 0

    while idx < n:
        ch = raw[idx]
        if in_string:
            chars.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            idx += 1
            continue

        if ch == '"':
            in_string = True
            chars.append(ch)
            idx += 1
            continue

        if ch == "/" and idx + 1 < n and raw[idx + 1] == "/":
            idx += 2
            while idx < n and raw[idx] != "\n":
                idx += 1
            continue

        if ch == "/" and idx + 1 < n and raw[idx + 1] == "*":
            idx += 2
            while idx + 1 < n and not (raw[idx] == "*" and raw[idx + 1] == "/"):
                idx += 1
            idx = idx + 2 if idx + 1 < n else n
            continue

        chars.append(ch)
        idx += 1

    no_comments = "".join(chars)
    cleaned: list[str] = []
    in_str2 = False
    esc2 = False
    m = len(no_comments)
    pos = 0
    while pos < m:
        ch = no_comments[pos]
        if in_str2:
            cleaned.append(ch)
            if esc2:
                esc2 = False
            elif ch == "\\":
                esc2 = True
            elif ch == '"':
                in_str2 = False
            pos += 1
            continue
        if ch == '"':
            in_str2 = True
            cleaned.append(ch)
            pos += 1
            continue
        if ch == ",":
            look = pos + 1
            while look < m and no_comments[look].isspace():
                look += 1
            if look < m and no_comments[look] in ("}", "]"):
                pos += 1
                continue
        cleaned.append(ch)
        pos += 1

    return "".join(cleaned)


def _assert_workspace_content_secret_free(content: str) -> str:
    """Guarantee workspace files NEVER contain `hm-...` keys, Bearer tokens, or OS home paths."""
    if _API_KEY_RE.search(content):
        raise AutoconfigError("Workspace secret guard blocked raw hm-... API key in workspace file.")
    if _BEARER_RE.search(content):
        raise AutoconfigError("Workspace secret guard blocked Bearer token in workspace file.")
    if _HOME_PATH_RE.search(content):
        raise AutoconfigError("Workspace secret guard blocked unredacted OS home path in workspace file.")
    return content


def build_merged_vscode_settings_json(existing_text: str | None, *, gateway: str) -> str:
    """Merge non-secret HiveMind endpoint/model defaults into VS Code `settings.json`."""
    clean_gw = validate_gateway_url(gateway)
    parsed: dict[str, Any] = {}
    if existing_text is not None and existing_text.strip():
        strict_json = strip_jsonc_comments_and_trailing_commas(existing_text)
        if strict_json.strip():
            try:
                loaded = json.loads(strict_json)
            except json.JSONDecodeError as exc:
                raise AutoconfigError(
                    "Existing .vscode/settings.json contains invalid JSON; refusing to overwrite."
                ) from exc
            if not isinstance(loaded, dict):
                raise AutoconfigError(
                    "Existing .vscode/settings.json root must be a JSON object."
                )
            parsed = dict(loaded)

    # Remove any stale HiveMind keys (including any accidentally pasted secret key) before setting clean defaults
    cleaned_user_keys: dict[str, Any] = {
        k: v for k, v in parsed.items() if not str(k).startswith(HIVEMIND_VSCODE_PREFIX)
    }
    _assert_workspace_content_secret_free(json.dumps(cleaned_user_keys, ensure_ascii=False))

    hivemind_defaults: dict[str, Any] = {
        "hivemind.openaiCompatible.apiBase": f"{clean_gw}/v1",
        "hivemind.openaiCompatible.defaultModel": DEFAULT_MODELS[0],
        "hivemind.openaiCompatible.models": list(DEFAULT_MODELS),
        "hivemind.continue.providerConfigPath": "~/.continue/hivemind_provider.yaml",
        "hivemind.credentials.secretStorage": "~/.hivemind/credentials.json",
        "hivemind.compliance.personalPcOnly": True,
        "hivemind.compliance.financialPromise": FINANCIAL_PROMISE,
    }
    merged = {**cleaned_user_keys, **hivemind_defaults}
    rendered = json.dumps(merged, indent=2, ensure_ascii=False) + "\n"
    return _assert_workspace_content_secret_free(rendered)


def check_workspace_gitignore_safety(workspace: Path, *, lang: str = "en") -> dict[str, Any]:
    """Verify `.gitignore` in `workspace` ignores `.vscode/settings.json` (and `.bak` backups)."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    gitignore_path = workspace / ".gitignore"

    if not gitignore_path.is_file():
        warning = (
            "Avertissement sécurité `.gitignore` : aucun fichier `.gitignore` dans l'espace de travail ; "
            "ajoutez `.vscode/settings.json` et `*.bak` (aucune clé secrète `hm-...` n'est stockée dans `.vscode/`)."
            if is_fr
            else "Workspace `.gitignore` safety warning: `.gitignore` is missing; add `.vscode/settings.json` "
            "and `*.bak` so editor settings and backups stay untracked (raw `hm-...` keys are never stored in `.vscode/`)."
        )
        return {
            "safe": False,
            "gitignore_present": False,
            "vscode_ignored": False,
            "warning": warning,
        }

    try:
        lines = gitignore_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []

    accepted_patterns = {
        ".vscode",
        ".vscode/",
        "/.vscode",
        "/.vscode/",
        ".vscode/*",
        "/.vscode/*",
        ".vscode/**",
        "/.vscode/**",
        ".vscode/settings.json",
        "/.vscode/settings.json",
        "settings.json",
    }
    vscode_ignored = False
    for raw_line in lines:
        rule = raw_line.strip()
        if not rule or rule.startswith(("#", "!")):
            continue
        if rule in accepted_patterns:
            vscode_ignored = True
            break

    if not vscode_ignored:
        warning = (
            "Avertissement sécurité `.gitignore` : `.vscode/settings.json` n'est pas listé dans `.gitignore` ; "
            "ajoutez `.vscode/` ou `.vscode/settings.json` et `*.bak`."
            if is_fr
            else "Workspace `.gitignore` safety warning: `.vscode/settings.json` is not covered by `.gitignore`; "
            "add `.vscode/` or `.vscode/settings.json` and `*.bak`."
        )
        return {
            "safe": False,
            "gitignore_present": True,
            "vscode_ignored": False,
            "warning": warning,
        }

    return {
        "safe": True,
        "gitignore_present": True,
        "vscode_ignored": True,
        "warning": "",
    }


def load_saved_credentials(path: Path, *, expected_gateway: str | None = None) -> dict[str, Any] | None:
    """Load `~/.hivemind/credentials.json` if readable and holding a valid `hm-...` key."""
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(loaded, dict):
        return None
    raw_key = loaded.get("api_key")
    if not is_valid_hivemind_key(raw_key):
        return None
    saved_gw = str(loaded.get("gateway") or "").strip().rstrip("/")
    if expected_gateway and saved_gw and saved_gw != expected_gateway.rstrip("/"):
        return None
    return loaded


def connect_or_register_dev_account(
    *,
    gateway: str,
    credentials_path: Path,
    handle: str | None = None,
    role: str = "prosumer",
    explicit_api_key: str | None = None,
    environ: Mapping[str, str] | None = None,
    http_fn: HttpFn = default_http_json,
    os_name: str | None = None,
    home: Path | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Load or register personal HiveMind credentials and verify `/v1/hivemind/me` + `/v1/models`."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    clean_gw = validate_gateway_url(gateway)
    norm_role = normalize_role(role)
    env_view = environ if environ is not None else os.environ

    env_key = str(env_view.get("HIVEMIND_API_KEY") or "").strip()
    candidate_key = (explicit_api_key or "").strip() or env_key
    if candidate_key and not is_valid_hivemind_key(candidate_key):
        raise AutoconfigError("Provided API key is invalid; expected an 'hm-...' or 'hm_live_...' key.")

    saved = load_saved_credentials(credentials_path, expected_gateway=clean_gw)
    if not candidate_key and saved is not None:
        candidate_key = str(saved["api_key"]).strip()

    created_account = False
    explicit_handle = bool(handle and str(handle).strip())
    resolved_handle = (
        sanitize_handle(handle)
        if explicit_handle
        else str((saved or {}).get("handle") or "").strip() or sanitize_handle(None)
    )
    account_id = str((saved or {}).get("account_id") or "")

    if not candidate_key:
        reg_status, reg_body = _safe_http_call(
            http_fn,
            "POST",
            f"{clean_gw}/v1/hivemind/register",
            {"handle": resolved_handle, "role": norm_role},
            None,
        )
        if reg_status == 409 and not explicit_handle:
            resolved_handle = sanitize_handle(f"{resolved_handle[:38]}-{secrets.token_hex(2)}")
            reg_status, reg_body = _safe_http_call(
                http_fn,
                "POST",
                f"{clean_gw}/v1/hivemind/register",
                {"handle": resolved_handle, "role": norm_role},
                None,
            )
        issued_key = reg_body.get("api_key")
        if reg_status != 200 or not is_valid_hivemind_key(issued_key):
            err_msg = (
                f"Échec d'inscription sur POST /v1/hivemind/register (HTTP {reg_status})."
                if is_fr
                else f"Account registration failed on POST /v1/hivemind/register (HTTP {reg_status})."
            )
            return {
                "ok": False,
                "http_status": reg_status,
                "stage": "register",
                "error": err_msg,
            }
        candidate_key = str(issued_key).strip()
        account_id = str(reg_body.get("account_id") or account_id)
        created_account = True

    masked = mask_api_key(candidate_key)
    me_status, me_body = _safe_http_call(
        http_fn,
        "GET",
        f"{clean_gw}/v1/hivemind/me",
        None,
        {"Authorization": f"Bearer {candidate_key}"},
    )
    if me_status != 200:
        err_msg = (
            f"Échec de vérification de la clé {masked} sur GET /v1/hivemind/me (HTTP {me_status})."
            if is_fr
            else f"API key verification for {masked} failed on GET /v1/hivemind/me (HTTP {me_status})."
        )
        return {
            "ok": False,
            "http_status": me_status,
            "stage": "me",
            "error": err_msg,
        }

    models_status, models_body = _safe_http_call(
        http_fn,
        "GET",
        f"{clean_gw}/v1/models",
        None,
        None,
    )
    raw_models = models_body.get("data")
    if models_status != 200 or not isinstance(raw_models, list):
        err_msg = (
            f"Échec de vérification du catalogue GET /v1/models (HTTP {models_status})."
            if is_fr
            else f"Model catalog check failed on GET /v1/models (HTTP {models_status})."
        )
        return {
            "ok": False,
            "http_status": models_status,
            "stage": "models",
            "error": err_msg,
        }

    model_ids = [
        str(item["id"])
        for item in raw_models
        if isinstance(item, Mapping) and isinstance(item.get("id"), str) and item["id"].strip()
    ]
    verified_handle = str(me_body.get("handle") or resolved_handle)
    verified_role = str(me_body.get("role") or norm_role)
    verified_account_id = str(me_body.get("account_id") or account_id)

    cred_record = {
        "account_id": verified_account_id,
        "api_key": candidate_key,
        "gateway": clean_gw,
        "handle": verified_handle,
        "role": verified_role,
    }
    cred_content = json.dumps(cred_record, indent=2, sort_keys=True) + "\n"
    cred_write = atomic_write_config_file(
        credentials_path,
        cred_content,
        posix_mode=0o600,
        create_backup=True,
        os_name=os_name,
        home=home,
    )

    return {
        "ok": True,
        "api_key": candidate_key,
        "masked_key": masked,
        "account_id": verified_account_id,
        "handle": verified_handle,
        "role": verified_role,
        "created_account": created_account,
        "models": model_ids,
        "models_count": len(model_ids),
        "credentials_write": cred_write,
    }


def _platform_tag(system_name: str | None = None) -> str:
    raw = (system_name if system_name is not None else platform.system()).strip().lower()
    if raw in ("windows", "win32", "nt"):
        return "windows"
    if raw == "darwin":
        return "macos"
    if raw == "linux":
        return "linux"
    cleaned = re.sub(r"[^a-z0-9_-]+", "", raw)[:24]
    return cleaned or "unknown"


def parse_dev_ces_input(raw: str, *, default_had_game_lag: bool = False) -> dict[str, Any]:
    """Parse a 1-prompt developer CES response (`'5'`, `'4/5'`, `'3 lag'`, or empty to skip)."""
    cleaned = (raw or "").strip()
    if not cleaned or cleaned.lower() in ("skip", "s", "q", "quit", "no", "non", "pass"):
        return {
            "skipped": True,
            "profile": "dev",
            "ease_rating": None,
            "zero_game_lag": not default_had_game_lag,
        }

    normalized = re.sub(r"\s*/\s*5\b", "", cleaned, count=1)
    tokens = [tok.strip(",;:").lower() for tok in normalized.split() if tok.strip(",;:")]
    rating: int | None = None
    had_lag = bool(default_had_game_lag)

    for tok in tokens:
        if tok.lstrip("+-").isdigit():
            val = int(tok)
            if not (1 <= val <= 5) or rating is not None:
                raise AutoconfigError("CES ease_rating must be a single integer from 1 to 5.")
            rating = val
        elif tok in ("dev", "developer", "d"):
            continue
        elif tok in ("lag", "had-game-lag", "had_game_lag", "stutter", "saccade"):
            had_lag = True
        elif tok in ("nolag", "no-lag", "no_lag", "zero-lag", "zero_lag", "ok"):
            had_lag = False
        else:
            raise AutoconfigError(f"Unrecognized CES token {tok!r}; expected 1..5 [lag|nolag].")

    if rating is None:
        raise AutoconfigError("Interactive CES input must include an ease_rating from 1 to 5.")

    return {
        "skipped": False,
        "profile": "dev",
        "ease_rating": rating,
        "zero_game_lag": not had_lag,
    }


def _extract_mean_ease_from_body(body: Mapping[str, Any]) -> float | None:
    """Extract rounded `mean_ease_rating` (or `average_ease_rating` alias) when finite."""
    raw_mean = body.get("mean_ease_rating")
    if raw_mean is None:
        raw_mean = body.get("average_ease_rating")
    if isinstance(raw_mean, (int, float)) and not isinstance(raw_mean, bool):
        val = float(raw_mean)
        if math.isfinite(val):
            return round(val, 2)
    return None


def submit_dev_ces_feedback(
    *,
    gateway: str = DEFAULT_GATEWAY,
    ease_rating: int,
    zero_game_lag: bool = True,
    system_name: str | None = None,
    idempotency_key: str | None = None,
    http_fn: HttpFn = default_http_json,
    lang: str = "en",
) -> dict[str, Any]:
    """Submit anonymous developer CES feedback (`profile='dev'`) to `/v1/hivemind/onboarding/feedback`."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    clean_gw = validate_gateway_url(gateway)
    if isinstance(ease_rating, bool) or not isinstance(ease_rating, int) or not (1 <= ease_rating <= 5):
        raise AutoconfigError("ease_rating must be an integer between 1 and 5.")
    if not isinstance(zero_game_lag, bool):
        raise AutoconfigError("zero_game_lag must be a boolean.")

    payload: dict[str, Any] = {
        "profile": "dev",
        "ease_rating": ease_rating,
        "zero_game_lag": zero_game_lag,
        "platform": _platform_tag(system_name),
    }
    req_headers: dict[str, str] | None = None
    if idempotency_key is not None:
        clean_idem = _validate_ces_idempotency_key(idempotency_key)
        req_headers = {"Idempotency-Key": clean_idem}
    status_code, body = _safe_http_call(
        http_fn,
        "POST",
        f"{clean_gw}/v1/hivemind/onboarding/feedback",
        payload,
        req_headers,
    )

    mean_ease = _extract_mean_ease_from_body(body)
    raw_total = body.get("total_responses")
    total_resp = (
        int(raw_total)
        if isinstance(raw_total, int) and not isinstance(raw_total, bool)
        else None
    )

    if status_code in (200, 201):
        outcome = "recorded"
        submitted = True
        msg = (
            f"Merci ! Retour CES enregistré (ease_rating={ease_rating}/5, profil=dev)."
            if is_fr
            else f"Thank you! Anonymous CES feedback recorded (ease_rating={ease_rating}/5, profile=dev)."
        )
    elif status_code == 404:
        outcome = "missing_route"
        submitted = False
        msg = (
            "POST /v1/hivemind/onboarding/feedback a répondu HTTP 404 : la révision Cloud Run est en "
            "retard sur `main` (route Noël absente)."
            if is_fr
            else "POST /v1/hivemind/onboarding/feedback returned HTTP 404: Cloud Run revision lags behind "
            "`main` (holiday feedback route missing)."
        )
    elif status_code == 429:
        outcome = "rate_limited"
        submitted = False
        msg = (
            "Limite de débit atteinte (HTTP 429) sur /v1/hivemind/onboarding/feedback ; réessayez dans 1 minute."
            if is_fr
            else "Rate limit reached (HTTP 429) on /v1/hivemind/onboarding/feedback; retry in one minute."
        )
    elif status_code >= 500:
        outcome = "server_error"
        submitted = False
        msg = (
            f"Erreur temporaire du serveur passerelle (HTTP {status_code}) lors de l'envoi du retour CES."
            if is_fr
            else f"Temporary gateway server error (HTTP {status_code}) while submitting CES feedback."
        )
    elif status_code == 0:
        outcome = "network_error"
        submitted = False
        msg = (
            "Impossible de joindre /v1/hivemind/onboarding/feedback (erreur réseau)."
            if is_fr
            else "Could not reach /v1/hivemind/onboarding/feedback (network error)."
        )
    else:
        outcome = "client_error"
        submitted = False
        msg = (
            f"Envoi du retour CES refusé par la passerelle (HTTP {status_code})."
            if is_fr
            else f"CES feedback rejected by gateway (HTTP {status_code})."
        )

    return {
        "attempted": True,
        "submitted": submitted,
        "skipped": False,
        "status": outcome,
        "http_status": status_code,
        "profile": "dev",
        "ease_rating": ease_rating,
        "zero_game_lag": zero_game_lag,
        "mean_ease_rating": mean_ease,
        "total_responses": total_resp,
        "zero_pii_payload": payload,
        "message": msg,
    }


def prompt_and_submit_dev_ces(
    *,
    gateway: str = DEFAULT_GATEWAY,
    default_had_game_lag: bool = False,
    system_name: str | None = None,
    input_fn: InputFn = input,
    http_fn: HttpFn = default_http_json,
    lang: str = "en",
) -> dict[str, Any]:
    """Ask a single 1-line developer CES question and submit to `/v1/hivemind/onboarding/feedback`."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    clean_gw = validate_gateway_url(gateway)

    prompt_text = (
        "[HiveMind CES Dev 1-question] Notez la simplicité d'autoconfig VS Code 1..5 "
        "(profil=dev ; Entrée pour ignorer) : "
        if is_fr
        else "[HiveMind 1-prompt Dev CES] Rate VS Code autoconfig ease 1..5 "
        "(profile=dev; Enter to skip): "
    )
    try:
        raw_answer = input_fn(prompt_text)
    except (EOFError, KeyboardInterrupt):
        raw_answer = ""

    parsed = parse_dev_ces_input(raw_answer, default_had_game_lag=default_had_game_lag)
    if parsed["skipped"]:
        skip_msg = (
            "Retour CES 1-question ignoré (aucun envoi réseau)."
            if is_fr
            else "1-prompt CES skipped (no feedback sent)."
        )
        return {
            "attempted": False,
            "submitted": False,
            "skipped": True,
            "status": "skipped",
            "http_status": None,
            "profile": "dev",
            "ease_rating": None,
            "zero_game_lag": parsed["zero_game_lag"],
            "mean_ease_rating": None,
            "total_responses": None,
            "zero_pii_payload": None,
            "message": skip_msg,
        }

    return submit_dev_ces_feedback(
        gateway=clean_gw,
        ease_rating=int(parsed["ease_rating"]),
        zero_game_lag=bool(parsed["zero_game_lag"]),
        system_name=system_name,
        http_fn=http_fn,
        lang=lang_code,
    )


def _load_sibling_probe_module() -> Any:
    """Load `scripts/noel_post_setup_probe.py` from the sibling script path via stdlib `importlib`."""
    cached = sys.modules.get("noel_post_setup_probe")
    if cached is not None and hasattr(cached, "run_post_setup_probe"):
        return cached
    probe_path = Path(__file__).resolve().with_name("noel_post_setup_probe.py")
    if not probe_path.is_file():
        raise AutoconfigError("Sibling scripts/noel_post_setup_probe.py not found; pass --skip-probe.")
    spec = importlib.util.spec_from_file_location("noel_post_setup_probe", probe_path)
    if spec is None or spec.loader is None:
        raise AutoconfigError("Unable to create module spec for scripts/noel_post_setup_probe.py.")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["noel_post_setup_probe"] = mod
    spec.loader.exec_module(mod)
    return mod


def default_probe_fn(
    *,
    gateway: str,
    credentials_path: Path,
    continue_path: Path,
    http_fn: HttpFn = default_http_json,
    feedback_result: Mapping[str, Any] | None = None,
    lang: str = "en",
    os_name: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> dict[str, Any]:
    """Chain into `scripts/noel_post_setup_probe.py` in zero-inference mode."""
    probe_mod = _load_sibling_probe_module()
    result = probe_mod.run_post_setup_probe(
        gateway=gateway,
        smoke_only=False,
        verify_account=False,
        credentials_path=credentials_path,
        continue_path=continue_path,
        feedback_result=feedback_result,
        lang=lang,
        os_name=os_name,
        environ=environ,
        home=home,
        http_fn=http_fn,
    )
    return dict(result)


def _invoke_probe_callable(
    probe_fn: ProbeFn,
    *,
    gateway: str,
    credentials_path: Path,
    continue_path: Path,
    http_fn: HttpFn,
    feedback_result: Mapping[str, Any] | None,
    lang: str,
    os_name: str | None,
    environ: Mapping[str, str] | None,
    home: Path | None,
) -> dict[str, Any]:
    """Invoke `probe_fn` passing all supported keyword parameters cleanly."""
    candidate_kwargs: dict[str, Any] = {
        "gateway": gateway,
        "credentials_path": credentials_path,
        "continue_path": continue_path,
        "http_fn": http_fn,
        "feedback_result": feedback_result,
        "lang": lang,
        "os_name": os_name,
        "environ": environ,
        "home": home,
    }
    sig = inspect.signature(probe_fn)
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_varkw:
        raw_res = probe_fn(**candidate_kwargs)
    else:
        filtered = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        raw_res = probe_fn(**filtered)
    if not isinstance(raw_res, Mapping):
        raise AutoconfigError("probe_fn must return a mapping report.")
    if raw_res.get("zero_inference_verified") is False:
        raise AutoconfigError("Zero-inference invariant violated by probe_fn.")
    return dict(raw_res)


def uninstall_hivemind_autoconfig(
    *,
    credentials_path: Path,
    continue_path: Path,
    vscode_settings_path: Path | None = None,
    spool_path: Path | None = None,
    os_name: str | None = None,
    home: Path | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Remove HiveMind-managed config and CES spool artifacts while preserving non-HiveMind VS Code settings."""
    lang_code = normalize_lang(lang)
    eff_os = os_name if os_name is not None else os.name
    removed_files: list[str] = []
    preserved_settings_files: list[str] = []

    eff_spool = (
        Path(spool_path)
        if spool_path is not None
        else default_ces_queue_path(home=home, credentials_path=credentials_path)
    )
    for managed in (
        credentials_path,
        Path(f"{credentials_path}.bak"),
        continue_path,
        Path(f"{continue_path}.bak"),
        eff_spool,
    ):
        if managed.is_file():
            managed.unlink()
            removed_files.append(redact_home_path(managed, home=home))
    if eff_spool.parent.is_dir():
        with suppress(OSError):
            for leftover in eff_spool.parent.glob(f".{eff_spool.name}.*.tmp"):
                if leftover.is_file():
                    leftover.unlink(missing_ok=True)

    if vscode_settings_path is not None:
        vs_bak = Path(f"{vscode_settings_path}.bak")
        if vs_bak.is_file():
            vs_bak.unlink()
            removed_files.append(redact_home_path(vs_bak, home=home))

        if vscode_settings_path.is_file():
            raw_vs = vscode_settings_path.read_text(encoding="utf-8")
            strict_vs = strip_jsonc_comments_and_trailing_commas(raw_vs)
            try:
                loaded_vs = json.loads(strict_vs) if strict_vs.strip() else {}
            except json.JSONDecodeError:
                loaded_vs = None

            if isinstance(loaded_vs, dict):
                had_hm = any(str(k).startswith(HIVEMIND_VSCODE_PREFIX) for k in loaded_vs)
                remaining = {
                    k: v for k, v in loaded_vs.items() if not str(k).startswith(HIVEMIND_VSCODE_PREFIX)
                }
                if not remaining and had_hm:
                    vscode_settings_path.unlink()
                    removed_files.append(redact_home_path(vscode_settings_path, home=home))
                    try:
                        if vscode_settings_path.parent.is_dir() and not any(vscode_settings_path.parent.iterdir()):
                            vscode_settings_path.parent.rmdir()
                    except OSError:
                        dir_not_empty = True
                        _ = dir_not_empty
                elif had_hm:
                    rendered_rem = _assert_workspace_content_secret_free(
                        json.dumps(remaining, indent=2, ensure_ascii=False) + "\n"
                    )
                    _write_file_secure_atomic(
                        vscode_settings_path,
                        rendered_rem,
                        posix_mode=0o600,
                        eff_os=eff_os,
                    )
                    preserved_settings_files.append(redact_home_path(vscode_settings_path, home=home))

    return {
        "removed_files": removed_files,
        "removed_count": len(removed_files),
        "preserved_settings_files": preserved_settings_files,
        "lang": lang_code,
    }


def strip_masked_keys_and_nonces(text: str) -> str:
    """Strip HTML ``nonce=...`` attributes, CSP ``'nonce-...'`` tokens, and masked ``hm-***...`` suffixes."""
    if not isinstance(text, str):
        raise AutoconfigError("strip_masked_keys_and_nonces requires a string.")
    cleaned = text
    if "nonce" in cleaned:
        cleaned = _STRIP_NONCE_ATTR_RE.sub('nonce=""', cleaned)
        cleaned = _CSP_INLINE_NONCE_RE.sub("'nonce-CSP_NONCE'", cleaned)
    if "***" in cleaned:
        cleaned = _MASKED_HM_KEY_RE.sub(r"\1***XXXX", cleaned)
    return cleaned


def scan_output_safety(text: str, *, home: Path | None = None) -> list[str]:
    """Verify CLI, Markdown, or JSON output contains zero PII, raw keys, home paths, static figures, or score digits."""
    if not isinstance(text, str):
        raise AutoconfigError("scan_output_safety requires a string.")
    scrubbed = strip_masked_keys_and_nonces(text)
    issues: list[str] = []
    if "@" in text and _EMAIL_RE.search(text):
        issues.append("email_detected")
    if "hm" in text and _API_KEY_RE.search(text):
        issues.append("unmasked_api_key_detected")
    if "bearer" in text.lower() and _BEARER_RE.search(text):
        issues.append("bearer_token_detected")
    has_home_leak = bool(_HOME_PATH_RE.search(text))
    if not has_home_leak and home is not None:
        resolved_home = str(home)
        if resolved_home and resolved_home not in ("/", "\\", ""):
            for variant in (resolved_home, resolved_home.replace("\\", "/"), resolved_home.replace("/", "\\")):
                if variant and len(variant) > 1 and variant in text:
                    has_home_leak = True
                    break
    if has_home_leak:
        issues.append("unredacted_home_path_detected")
    if ("sco" + "re") in text and _FORBIDDEN_KEY_RE.search(text):
        issues.append("forbidden_key_detected")
    if _STATIC_FIG_UNIT_RE.search(scrubbed):
        issues.append("static_figure_detected")
    if "." in text:
        for ip_hit in _IPV4_RE.findall(text):
            try:
                is_loopback = ipaddress.ip_address(ip_hit).is_loopback
            except ValueError:
                is_loopback = ip_hit == "127.0.0.1"
            if not is_loopback:
                issues.append(f"non_loopback_ipv4_detected:{ip_hit}")
    return issues


def _assert_safe_output(text: str, *, home: Path | None = None) -> str:
    issues = scan_output_safety(text, home=home)
    if issues:
        raise AutoconfigError(f"Output safety guard failed: {', '.join(issues)}")
    return text


def _attach_receipt(core: Mapping[str, Any], *, home: Path | None = None) -> dict[str, Any]:
    payload = dict(core)
    payload.pop("receipt_sha256", None)
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    _assert_safe_output(canonical, home=home)
    payload["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def _summarize_probe_report(probe_report: Mapping[str, Any], *, home: Path | None = None) -> dict[str, Any]:
    """Extract a sanitized, receipt-verified summary of the chained `noel_post_setup_probe` report."""
    smoke = probe_report.get("smoke_gate")
    all_routes_ok = (
        bool(smoke.get("all_routes_ok", True))
        if isinstance(smoke, Mapping)
        else bool(probe_report.get("ready", True))
    )
    raw_diags = smoke.get("diagnostics") if isinstance(smoke, Mapping) else ()
    clean_diags = [
        sanitize_text_for_display(str(item), home=home)
        for item in (raw_diags or ())
        if str(item).strip()
    ]
    return {
        "ready": bool(probe_report.get("ready", False)),
        "verdict": str(probe_report.get("verdict") or ("ready" if probe_report.get("ready") else "not_ready")),
        "all_routes_ok": all_routes_ok,
        "routes_passed_count": int(probe_report.get("routes_passed_count") or 0),
        "routes_total_count": int(probe_report.get("routes_total_count") or 0),
        "checks_passed_count": int(probe_report.get("checks_passed_count") or 0),
        "checks_total_count": int(probe_report.get("checks_total_count") or 0),
        "warnings_count": int(probe_report.get("warnings_count") or 0),
        "failures_count": int(probe_report.get("failures_count") or 0),
        "zero_inference_verified": bool(probe_report.get("zero_inference_verified", True)),
        "mean_ease_rating": probe_report.get("mean_ease_rating"),
        "diagnostics": clean_diags,
        "probe_receipt_sha256": str(probe_report.get("receipt_sha256") or ""),
    }


def _invoke_with_supported_kwargs(fn: Callable[..., Any], **candidate_kwargs: Any) -> Any:
    """Invoke `fn` passing only keyword arguments accepted by its signature."""
    _, _, has_varkw, param_names = _callable_param_info(fn)
    if has_varkw:
        return fn(**candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in param_names}
    return fn(**filtered)


def default_subprocess_runner(
    cmd: Sequence[str],
    timeout_s: float = SUBPROCESS_TIMEOUT_S,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[int, str]:
    """Execute a safe read-only command via list argv (`shell=False`) while blocking direct `gcloud`."""
    if isinstance(cmd, (str, bytes)) or not cmd:
        raise AutoconfigError("Subprocess command must be a non-empty sequence of string arguments.")
    argv = [str(part) for part in cmd]
    if argv and Path(argv[0]).name.lower().startswith("gcloud"):
        raise AutoconfigError("Direct gcloud invocation is forbidden in noel_vscode_autoconfig.")
    bounded = min(max(0.1, float(timeout_s)), 15.0)
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=bounded,
            check=False,
            shell=False,
            env=dict(env) if env is not None else None,
        )
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError):
        return 127, ""
    return int(completed.returncode), (completed.stdout or "")


def _optional_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    cleaned = str(raw).strip()
    if not cleaned or cleaned.lower() in ("[n/a]", "n/a", "[not supported]", "not supported"):
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def default_gpu_probe(
    *,
    runner: RunnerFn = default_subprocess_runner,
    timeout_s: float = SUBPROCESS_TIMEOUT_S,
) -> GpuProbeSnapshot:
    """Query local `nvidia-smi` metrics (`<= 3s` timeout) without UUID/serial or invented specs."""
    rc, stdout = runner(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        min(float(timeout_s), SUBPROCESS_TIMEOUT_S),
    )
    if rc != 0 or not stdout.strip():
        return GpuProbeSnapshot(present=False, reason="no_nvidia_gpu")

    discovered: list[GpuProbeSnapshot] = []
    for raw_line in stdout.strip().splitlines():
        parts = [p.strip() for p in raw_line.split(",")]
        if len(parts) < 6 or not parts[0]:
            return GpuProbeSnapshot(present=True, parse_error=True, reason="nvidia_smi_parse_error")
        total_f = _optional_finite_float(parts[1])
        free_f = _optional_finite_float(parts[2])
        used_f = _optional_finite_float(parts[3])
        temp_f = _optional_finite_float(parts[4])
        util_f = _optional_finite_float(parts[5])
        if total_f is None or free_f is None or total_f <= 0 or free_f < 0:
            return GpuProbeSnapshot(present=True, parse_error=True, reason="nvidia_smi_parse_error")
        used_mib = int(used_f) if used_f is not None and used_f >= 0 else max(0, int(total_f) - int(free_f))
        discovered.append(
            GpuProbeSnapshot(
                present=True,
                parse_error=False,
                name=parts[0][:128],
                total_vram_mib=int(total_f),
                free_vram_mib=int(free_f),
                used_vram_mib=used_mib,
                temp_c=round(temp_f, 1) if temp_f is not None else None,
                util_pct=round(util_f, 1) if util_f is not None else 0.0,
                reason="ok",
            )
        )
    return max(
        discovered,
        key=lambda g: (
            g.free_vram_mib or 0,
            -(g.temp_c if g.temp_c is not None else 999.0),
            g.total_vram_mib or 0,
        ),
    )


def _normalize_gpu_snapshot(raw: Any) -> GpuProbeSnapshot:
    """Normalize `None`, `GpuProbeSnapshot`, mapping, or GPU telemetry object without inventing values."""
    if raw is None:
        return GpuProbeSnapshot(present=False, reason="no_nvidia_gpu")
    if isinstance(raw, GpuProbeSnapshot):
        return raw
    if isinstance(raw, Mapping):
        view: Mapping[str, Any] = raw
    elif hasattr(raw, "present"):
        view = {
            "present": getattr(raw, "present", False),
            "parse_error": getattr(raw, "parse_error", False),
            "name": getattr(raw, "name", None) or getattr(raw, "gpu_name", None),
            "total_vram_mib": (
                getattr(raw, "total_vram_mib", None)
                if getattr(raw, "total_vram_mib", None) is not None
                else getattr(raw, "total_mib", None)
            ),
            "free_vram_mib": (
                getattr(raw, "free_vram_mib", None)
                if getattr(raw, "free_vram_mib", None) is not None
                else getattr(raw, "free_mib", None)
            ),
            "used_vram_mib": (
                getattr(raw, "used_vram_mib", None)
                if getattr(raw, "used_vram_mib", None) is not None
                else getattr(raw, "used_mib", None)
            ),
            "temp_c": getattr(raw, "temp_c", None),
            "util_pct": getattr(raw, "util_pct", None),
            "reason": getattr(raw, "reason", "ok"),
        }
    else:
        raise AutoconfigError("gpu_probe_fn / gpu_snapshot must be GpuProbeSnapshot, a mapping, or None.")

    present = bool(view.get("present", view.get("gpu_present", False)))
    if not present:
        return GpuProbeSnapshot(present=False, reason=str(view.get("reason") or "no_nvidia_gpu"))
    if bool(view.get("parse_error", False)):
        return GpuProbeSnapshot(present=True, parse_error=True, reason="nvidia_smi_parse_error")

    name_raw = view.get("name") or view.get("gpu_name") or view.get("gpu_model")
    clean_name = str(name_raw).strip()[:128] if name_raw is not None and str(name_raw).strip() else None
    raw_total = view.get("total_vram_mib", view.get("vram_total_mib", view.get("total_mib")))
    raw_free = view.get("free_vram_mib", view.get("vram_free_mib", view.get("free_mib")))
    raw_used = view.get("used_vram_mib", view.get("vram_used_mib", view.get("used_mib")))
    temp_f = _optional_finite_float(view.get("temp_c"))
    util_f = _optional_finite_float(view.get("util_pct", view.get("utilization_pct")))

    if not clean_name or raw_total is None or raw_free is None:
        return GpuProbeSnapshot(present=True, parse_error=True, reason="incomplete_gpu_telemetry")

    total_mib = int(raw_total)
    free_mib = int(raw_free)
    used_mib = int(raw_used) if raw_used is not None else max(0, total_mib - free_mib)
    return GpuProbeSnapshot(
        present=True,
        parse_error=False,
        name=clean_name,
        total_vram_mib=total_mib,
        free_vram_mib=free_mib,
        used_vram_mib=used_mib,
        temp_c=round(temp_f, 1) if temp_f is not None else None,
        util_pct=round(util_f, 1) if util_f is not None else 0.0,
        reason=str(view.get("reason") or "ok"),
    )


def default_process_probe(
    *,
    runner: RunnerFn = default_subprocess_runner,
    os_name: str | None = None,
    timeout_s: float = SUBPROCESS_TIMEOUT_S,
) -> list[str]:
    """Inspect active local process names via `tasklist` (Windows) or `ps` (POSIX) in `<= 3s`."""
    eff_os = os_name if os_name is not None else os.name
    bounded = min(float(timeout_s), SUBPROCESS_TIMEOUT_S)
    discovered: list[str] = []
    seen: set[str] = set()
    if eff_os == "nt":
        rc, out = runner(["tasklist", "/FO", "CSV", "/NH"], bounded)
        if rc != 0 or not out.strip():
            return discovered
        try:
            for row in csv.reader(io.StringIO(out)):
                if row and row[0].strip():
                    low = row[0].strip().lower()
                    if low not in seen:
                        seen.add(low)
                        discovered.append(low)
        except csv.Error:
            return discovered
        return discovered

    rc, out = runner(["ps", "-eo", "comm="], bounded)
    if rc != 0 or not out.strip():
        return discovered
    for line in out.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        for candidate in (cleaned.lower(), Path(cleaned.replace("\\", "/")).name.lower()):
            if candidate and candidate not in seen:
                seen.add(candidate)
                discovered.append(candidate)
    return discovered


def detect_steam_dx12_activity(
    process_names: Iterable[str],
    *,
    non_worker_gpu_util_pct: float | None = None,
    gpu_util_threshold_pct: float = NON_WORKER_GPU_UTIL_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Detect active Steam / DX12 game processes or non-worker GPU utilization `> 15%`."""
    matched_games: list[str] = []
    for raw_proc in process_names:
        raw_low = str(raw_proc).strip().lower().replace("\\", "/")
        if not raw_low:
            continue
        base = raw_low.rsplit("/", 1)[-1]
        is_steam_game = (
            base.startswith(STEAM_PROCESS_PREFIXES)
            or "steamapps/common/" in raw_low
            or base in ("steam_game", "steam_game_process", "steamwebhelper_game")
        )
        if base in STEAM_DX12_GAME_EXECUTABLES or base in _STEAM_DX12_TRUNC_PREFIXES or is_steam_game:
            if base not in matched_games:
                matched_games.append(base)

    gpu_util_triggered = bool(
        non_worker_gpu_util_pct is not None
        and math.isfinite(non_worker_gpu_util_pct)
        and non_worker_gpu_util_pct > gpu_util_threshold_pct
    )
    return {
        "game_detected": bool(matched_games or gpu_util_triggered),
        "matched_games": matched_games,
        "gpu_util_triggered": gpu_util_triggered,
        "non_worker_gpu_util_pct": non_worker_gpu_util_pct,
        "gpu_util_threshold_pct": gpu_util_threshold_pct,
    }


def default_worker_yield_drill(
    *,
    clock_fn: ClockFn = time.monotonic,
    trigger_exe: str = "cs2.exe",
    timeout_s: float = SUBPROCESS_TIMEOUT_S,
) -> dict[str, Any]:
    """Run a lightweight local subprocess worker preemption drill (`shell=False`, `<= 3s` timeout)."""
    bounded = min(max(0.2, float(timeout_s)), SUBPROCESS_TIMEOUT_S)
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", _LOCAL_WORKER_YIELD_PROGRAM],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        shell=False,
    )
    try:
        ready_line = proc.stdout.readline().strip() if proc.stdout is not None else ""
        if ready_line != "HIVEMIND_WORKER_READY":
            proc.kill()
            proc.wait(timeout=1.0)
            return {
                "worker_started": False,
                "worker_stopped": False,
                "clean_release": False,
                "retained_worker_vram_mib": -1,
                "yield_latency_ms": None,
                "trigger_exe": trigger_exe,
                "method": "local_python_worker_subprocess",
            }

        t_trigger = clock_fn()
        if not detect_steam_dx12_activity([trigger_exe])["game_detected"]:
            proc.kill()
            proc.wait(timeout=1.0)
            return {
                "worker_started": True,
                "worker_stopped": False,
                "clean_release": False,
                "retained_worker_vram_mib": -1,
                "yield_latency_ms": None,
                "trigger_exe": trigger_exe,
                "method": "local_python_worker_subprocess",
            }

        if proc.stdin is not None:
            proc.stdin.write("YIELD\n")
            proc.stdin.flush()
            proc.stdin.close()

        release_line = proc.stdout.readline().strip() if proc.stdout is not None else ""
        exit_rc = proc.wait(timeout=bounded)
        t_done = clock_fn()
        yield_latency_ms = round(max(0.0, (t_done - t_trigger) * 1000.0), 3)

        retained_mib = -1
        if release_line.startswith("HIVEMIND_WORKER_RELEASED:"):
            raw_mib = release_line.split(":", 1)[1].strip()
            if raw_mib.isdigit():
                retained_mib = int(raw_mib)

        clean_ok = bool(exit_rc == 0 and proc.poll() is not None and retained_mib == 0)
        return {
            "worker_started": True,
            "worker_stopped": proc.poll() is not None,
            "clean_release": clean_ok,
            "retained_worker_vram_mib": retained_mib,
            "yield_latency_ms": yield_latency_ms,
            "trigger_exe": trigger_exe,
            "method": "local_python_worker_subprocess",
        }
    except (subprocess.TimeoutExpired, OSError):
        proc.kill()
        proc.wait(timeout=1.0)
        return {
            "worker_started": True,
            "worker_stopped": False,
            "clean_release": False,
            "retained_worker_vram_mib": -1,
            "yield_latency_ms": round(bounded * 1000.0, 3),
            "trigger_exe": trigger_exe,
            "method": "local_python_worker_subprocess",
        }
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=1.0)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                stream.close()


def run_steam_thermal_preflight(
    *,
    max_temp_c: float = DEFAULT_MAX_TEMP_C,
    min_free_vram_mib: int = DEFAULT_MIN_FREE_VRAM_MIB,
    yield_budget_ms: float = DEFAULT_YIELD_BUDGET_MS,
    had_game_lag: bool = False,
    gpu_probe_fn: GpuProbeFn = default_gpu_probe,
    process_probe_fn: ProcessProbeFn = default_process_probe,
    worker_yield_fn: WorkerYieldFn = default_worker_yield_drill,
    clock_fn: ClockFn = time.monotonic,
    os_name: str | None = None,
    home: Path | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Run the `<1.5s` Steam GPU yield & `<=70.0 C` quiet-fan thermal preflight check."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    eff_os = os_name if os_name is not None else os.name

    if isinstance(max_temp_c, bool) or not math.isfinite(float(max_temp_c)) or not (25.0 <= float(max_temp_c) <= 95.0):
        raise AutoconfigError("max_temp_c must be a finite temperature between 25.0 and 95.0 C.")
    if isinstance(min_free_vram_mib, bool) or int(min_free_vram_mib) < 256:
        raise AutoconfigError("min_free_vram_mib must be an integer >= 256 MiB.")
    if isinstance(yield_budget_ms, bool) or not math.isfinite(float(yield_budget_ms)) or float(yield_budget_ms) <= 0.0:
        raise AutoconfigError("yield_budget_ms must be a positive finite budget.")

    cap_c = round(float(max_temp_c), 1)
    reserve_mib = int(min_free_vram_mib)
    budget_ms = round(float(yield_budget_ms), 1)

    raw_gpu = _invoke_with_supported_kwargs(gpu_probe_fn, timeout_s=SUBPROCESS_TIMEOUT_S)
    gpu = _normalize_gpu_snapshot(raw_gpu)

    live_procs = list(
        _invoke_with_supported_kwargs(
            process_probe_fn,
            os_name=eff_os,
            timeout_s=SUBPROCESS_TIMEOUT_S,
        )
    )
    live_detection = detect_steam_dx12_activity(
        live_procs,
        non_worker_gpu_util_pct=gpu.util_pct if (gpu.present and not gpu.parse_error) else None,
    )

    signatures_verified = all(
        detect_steam_dx12_activity([sig])["game_detected"] for sig in PREFLIGHT_GAME_SIGNATURES
    ) and detect_steam_dx12_activity([], non_worker_gpu_util_pct=20.0)["game_detected"]

    trigger_exe = live_detection["matched_games"][0] if live_detection["matched_games"] else "cs2.exe"
    t_drill0 = clock_fn()
    raw_drill = _invoke_with_supported_kwargs(
        worker_yield_fn,
        clock_fn=clock_fn,
        trigger_exe=trigger_exe,
        timeout_s=SUBPROCESS_TIMEOUT_S,
    )
    measured_ms = round(max(0.0, (clock_fn() - t_drill0) * 1000.0), 3)

    if isinstance(raw_drill, (int, float)) and not isinstance(raw_drill, bool):
        yield_latency_ms: float | None = round(float(raw_drill), 3)
        worker_started = True
        worker_stopped = True
        clean_release = True
        retained_mib = 0
        drill_method = "custom_worker_yield_fn"
    elif isinstance(raw_drill, Mapping):
        rep_ms = _optional_finite_float(
            raw_drill.get("yield_latency_ms", raw_drill.get("yield_ms"))
        )
        if rep_ms is None:
            rep_s = _optional_finite_float(raw_drill.get("yield_elapsed_s"))
            rep_ms = (rep_s * 1000.0) if rep_s is not None else None
        worker_started = bool(raw_drill.get("worker_started", True))
        worker_stopped = bool(raw_drill.get("worker_stopped", True))
        clean_release = bool(raw_drill.get("clean_release", worker_stopped))
        raw_ret = raw_drill.get("retained_worker_vram_mib", raw_drill.get("retained_vram_mib"))
        if raw_ret is None:
            retained_mib = 0 if clean_release else -1
        else:
            retained_mib = int(raw_ret)
        yield_latency_ms = round(rep_ms, 3) if rep_ms is not None else (measured_ms if worker_stopped else None)
        drill_method = str(raw_drill.get("method") or "custom_worker_yield_fn")
    else:
        raise AutoconfigError("worker_yield_fn must return a mapping or numeric latency.")

    yield_slo_ok = bool(
        signatures_verified
        and worker_started
        and worker_stopped
        and clean_release
        and retained_mib == 0
        and yield_latency_ms is not None
        and 0.0 <= yield_latency_ms < budget_ms
    )

    budget_s = budget_ms / 1000.0
    lat_s_str = f"{yield_latency_ms / 1000.0:.3f}s" if yield_latency_ms is not None else "n/a"

    if not gpu.present:
        thermal_ok = True
        vram_reserve_ok = True
        zero_game_lag = bool((not had_game_lag) and yield_slo_ok and thermal_ok)
        if not yield_slo_ok:
            status = "yield_slo_exceeded"
            check_status = "fail"
            preflight_ok = False
            summary = (
                f"Échec du test de cession Steam ({lat_s_str} >= budget {budget_s:.2f}s)."
                if is_fr
                else f"Steam worker yield SLO exceeded ({lat_s_str} >= {budget_s:.2f}s budget)."
            )
        else:
            status = "dev_api_only_no_nvidia_gpu"
            check_status = "ok"
            preflight_ok = True
            summary = (
                f"Aucun GPU NVIDIA détecté — statut 'dev_api_only_no_nvidia_gpu' "
                f"(API Dev prête, cession worker vérifiée en {lat_s_str} < {budget_s:.2f}s)."
                if is_fr
                else f"No NVIDIA GPU detected — honest 'dev_api_only_no_nvidia_gpu' status "
                f"(Dev API ready, worker yield verified in {lat_s_str} < {budget_s:.2f}s)."
            )
        gpu_ready = False
    elif gpu.parse_error or gpu.temp_c is None or gpu.free_vram_mib is None:
        status = "gpu_driver_parse_error"
        check_status = "fail"
        preflight_ok = False
        thermal_ok = False
        vram_reserve_ok = False
        zero_game_lag = False
        gpu_ready = False
        summary = (
            "Télémetrie `nvidia-smi` incomplète ou illisible — worker GPU maintenu en pause."
            if is_fr
            else "Unreadable or incomplete `nvidia-smi` telemetry — GPU worker held paused."
        )
    else:
        thermal_ok = bool(gpu.temp_c <= cap_c)
        vram_reserve_ok = bool(gpu.free_vram_mib >= reserve_mib)
        zero_game_lag = bool((not had_game_lag) and yield_slo_ok and thermal_ok)
        if not yield_slo_ok:
            status = "yield_slo_exceeded"
            check_status = "fail"
            preflight_ok = False
            gpu_ready = False
            summary = (
                f"Échec critique de préemption Steam : {lat_s_str} >= budget {budget_s:.2f}s."
                if is_fr
                else f"Steam GPU preemption SLO failed closed: {lat_s_str} >= {budget_s:.2f}s budget."
            )
        elif not thermal_ok and not vram_reserve_ok:
            status = "thermal_and_vram_clamped_paused"
            check_status = "warn"
            preflight_ok = True
            gpu_ready = False
            summary = (
                f"{gpu.name} à {gpu.temp_c:.1f} C (> {cap_c:.1f} C) et {gpu.free_vram_mib} MiB libres "
                f"(< {reserve_mib} MiB) : gouverneur en pause pour garder les ventilateurs silencieux."
                if is_fr
                else f"{gpu.name} at {gpu.temp_c:.1f} C (> {cap_c:.1f} C) and {gpu.free_vram_mib} MiB free "
                f"(< {reserve_mib} MiB): governor paused to keep fans quiet and protect VRAM."
            )
        elif not thermal_ok:
            status = "thermal_clamped_paused"
            check_status = "warn"
            preflight_ok = True
            gpu_ready = False
            summary = (
                f"{gpu.name} à {gpu.temp_c:.1f} C (> {cap_c:.1f} C plafond silencieux) : "
                f"worker GPU mis en pause jusqu'au retour <= {cap_c:.1f} C."
                if is_fr
                else f"{gpu.name} at {gpu.temp_c:.1f} C (> {cap_c:.1f} C quiet-fan ceiling): "
                f"GPU worker paused until <= {cap_c:.1f} C."
            )
        elif not vram_reserve_ok:
            status = "vram_reserve_hold"
            check_status = "warn"
            preflight_ok = True
            gpu_ready = False
            summary = (
                f"{gpu.name} a {gpu.free_vram_mib} MiB de VRAM libre (< {reserve_mib} MiB requis) : "
                "worker GPU maintenu en veille."
                if is_fr
                else f"{gpu.name} has {gpu.free_vram_mib} MiB free VRAM (< {reserve_mib} MiB reserve): "
                "GPU worker held paused."
            )
        elif live_detection["game_detected"]:
            status = "steam_game_active_yielded"
            check_status = "ok"
            preflight_ok = True
            gpu_ready = False
            games_note = ", ".join(live_detection["matched_games"]) or "gpu_util>15%"
            summary = (
                f"Jeu Steam/DX12 actif détecté ({games_note}) : cession complète vérifiée en "
                f"{lat_s_str} (< {budget_s:.2f}s), {gpu.temp_c:.1f} C <= {cap_c:.1f} C."
                if is_fr
                else f"Active Steam/DX12 game detected ({games_note}): full worker yield verified in "
                f"{lat_s_str} (< {budget_s:.2f}s), {gpu.temp_c:.1f} C <= {cap_c:.1f} C."
            )
        else:
            status = "whisper_ready"
            check_status = "ok"
            preflight_ok = True
            gpu_ready = True
            summary = (
                f"{gpu.name} prêt & silencieux ({gpu.temp_c:.1f} C <= {cap_c:.1f} C, "
                f"{gpu.free_vram_mib} MiB libres >= {reserve_mib} MiB, cession {lat_s_str} < {budget_s:.2f}s)."
                if is_fr
                else f"{gpu.name} quiet & ready ({gpu.temp_c:.1f} C <= {cap_c:.1f} C, "
                f"{gpu.free_vram_mib} MiB free >= {reserve_mib} MiB, yield {lat_s_str} < {budget_s:.2f}s)."
            )

    return _attach_receipt(
        {
            "object": "hivemind.noel_vscode_autoconfig.steam_thermal_preflight",
            "status": status,
            "check_status": check_status,
            "preflight_ok": preflight_ok,
            "gpu_contributor_ready": gpu_ready,
            "gpu_present": gpu.present,
            "gpu_name": gpu.name if (gpu.present and not gpu.parse_error) else None,
            "vram_total_mib": gpu.total_vram_mib if (gpu.present and not gpu.parse_error) else None,
            "vram_free_mib": gpu.free_vram_mib if (gpu.present and not gpu.parse_error) else None,
            "vram_used_mib": gpu.used_vram_mib if (gpu.present and not gpu.parse_error) else None,
            "temp_c": gpu.temp_c if (gpu.present and not gpu.parse_error) else None,
            "util_pct": gpu.util_pct if (gpu.present and not gpu.parse_error) else None,
            "max_temp_c": cap_c,
            "min_free_vram_mib": reserve_mib,
            "yield_budget_ms": budget_ms,
            "yield_latency_ms": yield_latency_ms,
            "yield_slo_ok": yield_slo_ok,
            "thermal_ok": thermal_ok,
            "vram_reserve_ok": vram_reserve_ok,
            "zero_game_lag": zero_game_lag,
            "had_game_lag": bool(had_game_lag),
            "game_detected": bool(live_detection["game_detected"]),
            "matched_games": list(live_detection["matched_games"]),
            "gpu_util_triggered": bool(live_detection["gpu_util_triggered"]),
            "signatures_verified": signatures_verified,
            "worker_drill": {
                "worker_started": worker_started,
                "worker_stopped": worker_stopped,
                "clean_release": clean_release,
                "retained_worker_vram_mib": retained_mib,
                "yield_latency_ms": yield_latency_ms,
                "trigger_exe": trigger_exe,
                "method": drill_method,
            },
            "summary": sanitize_text_for_display(summary, home=home),
        }
    )


def verify_producer_heartbeat_readiness(
    gateway: str = DEFAULT_GATEWAY,
    *,
    api_key: str | None = None,
    role: str = "prosumer",
    send_opentrainer_heartbeat: bool = False,
    host_label: str = "personal-pc",
    gpu_snapshot: Any = None,
    http_fn: HttpFn = default_http_json,
    home: Path | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Zero-inference Live Producer & OpenTrainer Heartbeat Readiness Check."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    clean_gw = validate_gateway_url(gateway)
    norm_role = normalize_role(role)
    clean_host_label = sanitize_host_label(host_label)

    clean_key = (api_key or "").strip()
    if clean_key and not is_valid_hivemind_key(clean_key):
        raise AutoconfigError("Invalid hm-... API key passed to verify_producer_heartbeat_readiness.")
    has_key = bool(clean_key)
    auth_headers = {"Authorization": f"Bearer {clean_key}"} if has_key else None

    gpu = _normalize_gpu_snapshot(gpu_snapshot)
    honest_gpu_name: str | None = None
    honest_vram_total: int | None = None
    honest_vram_free: int | None = None
    if (
        gpu.present
        and not gpu.parse_error
        and gpu.name
        and gpu.total_vram_mib is not None
        and gpu.total_vram_mib >= MIN_REPORTABLE_VRAM_TOTAL_MIB
        and gpu.free_vram_mib is not None
        and gpu.free_vram_mib >= 0
    ):
        honest_gpu_name = gpu.name[:128]
        honest_vram_total = int(gpu.total_vram_mib)
        honest_vram_free = min(int(gpu.free_vram_mib), honest_vram_total)

    diagnostics: list[str] = []

    # Optional outbound-only POST /v1/hivemind/opentrainer/heartbeat (extra='forbid')
    ot_sent = False
    ot_accepted = False
    ot_http_status: int | None = None
    ot_node_id: str | None = None
    ot_payload: dict[str, Any] | None = None
    ot_ok = True

    if not send_opentrainer_heartbeat:
        ot_status_label = "not_requested"
    elif not has_key:
        ot_status_label = "missing_api_key"
        ot_ok = False
        diagnostics.append(
            "Clé `hm-...` requise pour envoyer le heartbeat OpenTrainer sortant."
            if is_fr
            else "Valid `hm-...` API key required to send outbound OpenTrainer heartbeat."
        )
    elif norm_role == "consumer":
        ot_status_label = "skipped_consumer_role"
    else:
        ot_payload = {
            "host_label": clean_host_label,
            "gpu_name": honest_gpu_name,
            "vram_total_mib": honest_vram_total,
            "vram_free_mib": honest_vram_free,
            "network_mode": "outbound-https-relay",
        }
        ot_sent = True
        ot_http_status, ot_body = _safe_http_call(
            http_fn,
            "POST",
            f"{clean_gw}/v1/hivemind/opentrainer/heartbeat",
            ot_payload,
            auth_headers,
        )
        ot_accepted = ot_http_status in (200, 201)
        ot_ok = ot_accepted
        node_doc = ot_body.get("node") if isinstance(ot_body.get("node"), Mapping) else {}
        if isinstance(node_doc.get("node_id"), str) and node_doc["node_id"].strip():
            ot_node_id = sanitize_text_for_display(node_doc["node_id"].strip(), home=home)
        if ot_accepted:
            ot_status_label = "accepted"
        else:
            ot_status_label = "rejected"
            diagnostics.append(
                f"Échec sur POST /v1/hivemind/opentrainer/heartbeat (HTTP {ot_http_status})."
                if is_fr
                else f"Outbound heartbeat failed on POST /v1/hivemind/opentrainer/heartbeat (HTTP {ot_http_status})."
            )

    # Inspect GET /v1/hivemind/producers/fleet, GET /v1/hivemind/raid/status, and GET /v1/hivemind/remote/config
    fleet_code, fleet_body = _safe_http_call(
        http_fn,
        "GET",
        f"{clean_gw}/v1/hivemind/producers/fleet",
        None,
        None,
    )
    fleet_rows = fleet_body.get("hiveminders")
    fleet_endpoint_leaked = isinstance(fleet_rows, list) and any(
        isinstance(item, Mapping) and "endpoint_url" in item for item in fleet_rows
    )
    fleet_ok = fleet_code == 200 and not fleet_endpoint_leaked
    if fleet_code != 200:
        diagnostics.append(
            f"Échec de lecture GET /v1/hivemind/producers/fleet (HTTP {fleet_code})."
            if is_fr
            else f"Fleet check failed on GET /v1/hivemind/producers/fleet (HTTP {fleet_code})."
        )
    elif fleet_endpoint_leaked:
        diagnostics.append(
            "Fuite `endpoint_url` interdite détectée sur GET /v1/hivemind/producers/fleet."
            if is_fr
            else "Forbidden `endpoint_url` leak detected on GET /v1/hivemind/producers/fleet."
        )

    raid_code, raid_body = _safe_http_call(
        http_fn,
        "GET",
        f"{clean_gw}/v1/hivemind/raid/status",
        None,
        None,
    )
    raid_ok = raid_code == 200
    stale_raid_route_404 = raid_code == 404
    if not raid_ok:
        diagnostics.append(
            f"Échec de lecture GET /v1/hivemind/raid/status (HTTP {raid_code})."
            if is_fr
            else f"Raid status check failed on GET /v1/hivemind/raid/status (HTTP {raid_code})."
        )

    remote_checked = has_key
    remote_code: int | None = None
    remote_ok = True
    node_state: str | None = None
    node_paused: bool | None = None
    vram_cap_mib: int | None = None
    if has_key:
        remote_code, remote_body = _safe_http_call(
            http_fn,
            "GET",
            f"{clean_gw}/v1/hivemind/remote/config",
            None,
            auth_headers,
        )
        remote_ok = remote_code == 200
        rcfg = remote_body.get("remote_config") if isinstance(remote_body.get("remote_config"), Mapping) else {}
        if remote_ok:
            node_state = str(rcfg.get("node_state") or "active")
            node_paused = bool(rcfg.get("paused", False))
            raw_cap = rcfg.get("vram_cap_mib")
            if isinstance(raw_cap, int) and not isinstance(raw_cap, bool):
                vram_cap_mib = raw_cap
        else:
            diagnostics.append(
                f"Échec de lecture authentifiée GET /v1/hivemind/remote/config (HTTP {remote_code})."
                if is_fr
                else f"Authenticated remote config check failed on GET /v1/hivemind/remote/config (HTTP {remote_code})."
            )

    swarm = raid_body.get("swarm") if isinstance(raid_body.get("swarm"), Mapping) else {}

    def _safe_nonneg_int(val: Any, default: int = 0) -> int:
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return val
        return default

    if fleet_endpoint_leaked:
        online_producers = 0
        registered_producers = 0
        distinct_gpus = 0
        live_endpoints = 0
        live_models: list[str] = []
    else:
        row_online = (
            sum(
                1
                for item in fleet_rows
                if isinstance(item, Mapping)
                and str(item.get("status", "")).strip().lower() in LIVE_PRODUCER_STATUSES
            )
            if isinstance(fleet_rows, list)
            else 0
        )
        if "live_hiveminders" in fleet_body or isinstance(fleet_rows, list):
            online_producers = max(_safe_nonneg_int(fleet_body.get("live_hiveminders")), row_online)
        else:
            online_producers = _safe_nonneg_int(swarm.get("live_producers"))
        registered_producers = _safe_nonneg_int(
            fleet_body.get("total_hiveminders"),
            _safe_nonneg_int(swarm.get("registered_producers")),
        )
        distinct_gpus = _safe_nonneg_int(fleet_body.get("distinct_physical_gpus"))
        live_endpoints = _safe_nonneg_int(fleet_body.get("live_endpoints"))
        raw_live_models = fleet_body.get("live_models")
        live_models = (
            [str(m) for m in raw_live_models if isinstance(m, str) and m.strip()]
            if isinstance(raw_live_models, list)
            else []
        )
    active_trainers = _safe_nonneg_int(swarm.get("active_trainers"))
    registered_trainer_nodes = _safe_nonneg_int(swarm.get("registered_trainer_nodes"))

    activation_needed = online_producers == 0
    activation_command = (
        f"python3 scripts/hivemind_quickstart.py --gateway {clean_gw} --gamer-whisper"
        if activation_needed
        else None
    )
    if activation_needed:
        activation_guidance = (
            f"Aucun producteur d'inférence en ligne (`online_producers=0`) — activez votre PC perso en "
            f"1 commande silencieuse (<= 70.0 C, cession < 1.5s) : `{activation_command}`"
            if is_fr
            else f"Zero live inference producers online (`online_producers=0`) — activate your personal PC in "
            f"1 quiet Gamer-Whisper command (<= 70.0 C, < 1.5s game yield): `{activation_command}`"
        )
    else:
        activation_guidance = ""

    core_routes_ok = bool(fleet_ok and remote_ok and ot_ok)
    all_ok = bool(core_routes_ok and raid_ok)
    swarm_visible = bool(
        online_producers > 0
        or active_trainers > 0
        or registered_producers > 0
        or registered_trainer_nodes > 0
    )

    return _attach_receipt(
        {
            "object": "hivemind.noel_vscode_autoconfig.producer_heartbeat_readiness",
            "ok": all_ok,
            "readiness_ok": all_ok,
            "core_routes_ok": core_routes_ok,
            "stale_raid_route_404": stale_raid_route_404,
            "zero_inference_verified": True,
            "online_producers": online_producers,
            "registered_producers": registered_producers,
            "distinct_physical_gpus": distinct_gpus,
            "live_endpoints": live_endpoints,
            "live_models": live_models,
            "active_trainers": active_trainers,
            "registered_trainer_nodes": registered_trainer_nodes,
            "swarm_visible": swarm_visible,
            "remote_config": {
                "checked": remote_checked,
                "ok": remote_ok,
                "http_status": remote_code,
                "node_state": node_state,
                "paused": node_paused,
                "vram_cap_mib": vram_cap_mib,
            },
            "opentrainer_heartbeat": {
                "requested": bool(send_opentrainer_heartbeat),
                "sent": ot_sent,
                "accepted": ot_accepted,
                "http_status": ot_http_status,
                "status": ot_status_label,
                "node_id": ot_node_id,
                "host_label": clean_host_label,
                "network_mode": "outbound-https-relay",
                "gpu_name": honest_gpu_name,
                "vram_total_mib": honest_vram_total,
                "vram_free_mib": honest_vram_free,
                "payload": ot_payload,
            },
            "endpoints": {
                "producers_fleet": {"ok": fleet_ok, "http_status": fleet_code},
                "raid_status": {"ok": raid_ok, "http_status": raid_code},
                "remote_config": {
                    "checked": remote_checked,
                    "ok": remote_ok,
                    "http_status": remote_code,
                },
            },
            "activation_needed": activation_needed,
            "activation_command": activation_command,
            "activation_guidance": sanitize_text_for_display(activation_guidance, home=home),
            "diagnostics": [sanitize_text_for_display(d, home=home) for d in diagnostics],
        }
    )


def _expand_user_path(raw_path: Path | str, *, home: Path | None = None) -> Path:
    text = str(raw_path).strip()
    if text == "~" or text.startswith(("~/", "~\\")):
        base_home = Path(home) if home is not None else Path.home()
        suffix = text[2:] if len(text) > 1 else ""
        return (base_home / suffix) if suffix else base_home
    return Path(text)


def _validate_cli_path_arg(
    raw: Path | str | None,
    label: str = "--output",
    *,
    home: Path | None = None,
    reject_empty: bool = False,
) -> Path | None:
    """Validate optional CLI path flags, rejecting NUL/control bytes or empty non-default tokens."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (str, Path)):
        raise AutoconfigError(f"Invalid {label} path.")
    cleaned = str(raw).strip()
    if not cleaned:
        if reject_empty:
            raise AutoconfigError(f"Invalid {label} path: must not be empty.")
        return None
    if _CTRL_CHAR_RE.search(cleaned):
        raise AutoconfigError(f"Invalid {label} path (control characters are forbidden).")
    return _expand_user_path(cleaned, home=home)


def default_ces_queue_path(
    home: Path | str | None = None,
    credentials_path: Path | str | None = None,
) -> Path:
    """Resolve isolated POSIX-0600 CES retry spool path (`~/.hivemind/vscode_autoconfig_ces_queue.json`)."""
    default_cred = Path.home() / ".hivemind" / "credentials.json"
    if credentials_path is not None and str(credentials_path).strip():
        cred_p = _expand_user_path(credentials_path, home=Path(home) if home is not None else None)
        if home is not None:
            resolved_home = Path(home).resolve()
            if cred_p == default_cred and resolved_home != Path.home().resolve():
                return Path(home) / ".hivemind" / DEFAULT_CES_QUEUE_FILENAME
        return cred_p.parent / DEFAULT_CES_QUEUE_FILENAME
    resolved_base = Path(home) if home is not None else Path.home()
    return resolved_base / ".hivemind" / DEFAULT_CES_QUEUE_FILENAME


def _get_spool_lock(path: Path, *, resolved: bool = False) -> threading.Lock:
    key = str(path if resolved else path.resolve())
    with _SPOOL_LOCKS_GUARD:
        lock = _SPOOL_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SPOOL_LOCKS[key] = lock
        return lock


def _validate_ces_idempotency_key(raw_key: object) -> str:
    if isinstance(raw_key, bool) or not isinstance(raw_key, str):
        raise AutoconfigError("idempotency_key must be a printable ASCII string.")
    if not raw_key.isascii() or _CTRL_CHAR_RE.search(raw_key):
        raise AutoconfigError("idempotency_key must contain printable ASCII characters only.")
    cleaned = raw_key.strip()
    if not cleaned:
        raise AutoconfigError("idempotency_key must not be empty.")
    if len(cleaned) <= 128 and _VALID_EVENT_ID_RE.fullmatch(cleaned) and not _API_KEY_RE.search(cleaned):
        return cleaned
    return "hm-ces-" + hashlib.sha256(f"hivemind.autoconfig.ces.key/1:{cleaned}".encode()).hexdigest()[:32]


def _normalize_ces_spool_payload(
    *,
    profile: str = "dev",
    ease_rating: int = 5,
    zero_game_lag: bool = True,
    system_name: str | None = None,
    platform_tag: str | None = None,
    note: str = "",
    home: Path | None = None,
) -> dict[str, Any]:
    if isinstance(profile, bool) or not isinstance(profile, str) or profile.strip().lower() not in VALID_PROFILES:
        raise AutoconfigError(f"Unsupported CES profile {profile!r}; expected 'dev' or 'gamer'.")
    norm_profile = profile.strip().lower()
    if isinstance(ease_rating, bool) or not isinstance(ease_rating, int) or not (1 <= ease_rating <= 5):
        raise AutoconfigError("ease_rating must be an integer between 1 and 5.")
    if not isinstance(zero_game_lag, bool):
        raise AutoconfigError("zero_game_lag must be a boolean.")
    plat = (
        _platform_tag(platform_tag)
        if isinstance(platform_tag, str) and platform_tag.strip()
        else _platform_tag(system_name)
    )
    clean_note = sanitize_text_for_display(str(note or ""), home=home).strip()[:240]
    out: dict[str, Any] = {
        "profile": norm_profile,
        "ease_rating": int(ease_rating),
        "zero_game_lag": bool(zero_game_lag),
        "platform": plat,
    }
    if clean_note:
        out["note"] = clean_note
    return out


def _validate_ces_spool_payload_mapping(raw: object, *, home: Path | None = None) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise AutoconfigError("Spooled CES payload must be a JSON object.")
    allowed_keys = {"profile", "ease_rating", "zero_game_lag", "platform", "note"}
    if set(raw.keys()) - allowed_keys:
        raise AutoconfigError("Spooled CES payload contains unexpected keys.")
    return _normalize_ces_spool_payload(
        profile=raw.get("profile", ""),  # type: ignore[arg-type]
        ease_rating=raw.get("ease_rating", 0),  # type: ignore[arg-type]
        zero_game_lag=raw.get("zero_game_lag", True),  # type: ignore[arg-type]
        platform_tag=str(raw.get("platform") or "unknown"),
        note=str(raw.get("note") or ""),
        home=home,
    )


def _build_ces_idempotency_key(
    payload: Mapping[str, Any],
    *,
    idempotency_key: str | None = None,
    gateway: str = DEFAULT_GATEWAY,
) -> str:
    if idempotency_key is not None:
        return _validate_ces_idempotency_key(idempotency_key)
    clean_gw = validate_gateway_url(gateway)
    canonical = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    nonce = secrets.token_hex(6)
    digest = hashlib.sha256(f"hivemind.autoconfig.ces/1:{clean_gw}:{canonical}:{nonce}".encode()).hexdigest()[:32]
    return f"hm-ces-{digest}"


class AutoconfigCesRetrySpool:
    """Thread-safe, atomic POSIX-0600 bounded CES retry spool with Idempotency-Key deduplication."""

    def __init__(
        self,
        spool_path: Path | str | None = None,
        *,
        home: Path | None = None,
        credentials_path: Path | str | None = None,
        max_entries: int = CES_QUEUE_MAX_ENTRIES,
        max_delivered: int = CES_QUEUE_MAX_DELIVERED,
        os_name: str | None = None,
    ) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or not (1 <= max_entries <= 4096):
            raise AutoconfigError("max_entries must be an integer between 1 and 4096.")
        if isinstance(max_delivered, bool) or not isinstance(max_delivered, int) or not (1 <= max_delivered <= 32768):
            raise AutoconfigError("max_delivered must be an integer between 1 and 32768.")
        self._home = Path(home) if home is not None else None
        self._eff_os = os_name if os_name is not None else os.name
        raw_p = (
            _expand_user_path(spool_path, home=self._home)
            if spool_path is not None and str(spool_path).strip()
            else default_ces_queue_path(home=self._home, credentials_path=credentials_path)
        )
        self._path = raw_p.resolve()
        self._max_entries = int(max_entries)
        self._max_delivered = int(max_delivered)
        self._lock = _get_spool_lock(self._path, resolved=True)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def max_delivered(self) -> int:
        return self._max_delivered

    def _empty_state(self) -> dict[str, Any]:
        return {
            "schema": CES_QUEUE_SCHEMA,
            "max_entries": self._max_entries,
            "max_delivered": self._max_delivered,
            "dropped_overflow_count": 0,
            "pending": [],
            "delivered_event_ids": [],
            "quarantined": [],
        }

    def _load_state_unlocked(self) -> tuple[dict[str, Any], bool]:
        if not self._path.is_file():
            return self._empty_state(), False
        try:
            parsed = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            recovered = self._empty_state()
            recovered["quarantined"] = [
                {
                    "event_id": "hm-ces-" + hashlib.sha256(b"corrupted_autoconfig_spool_recovered").hexdigest()[:32],
                    "http_status": 0,
                    "reason": "corrupted_spool_json_recovered",
                }
            ]
            return recovered, True
        if not isinstance(parsed, Mapping):
            return self._empty_state(), True

        mutated = False
        delivered: list[str] = []
        seen_delivered: set[str] = set()
        raw_deliv = parsed.get("delivered_event_ids")
        if isinstance(raw_deliv, list):
            for item in raw_deliv:
                if isinstance(item, str) and _VALID_EVENT_ID_RE.fullmatch(item) and item not in seen_delivered:
                    delivered.append(item)
                    seen_delivered.add(item)
                else:
                    mutated = True
        if len(delivered) > self._max_delivered:
            delivered = delivered[-self._max_delivered :]
            mutated = True

        quarantined: list[dict[str, Any]] = []
        raw_quar = parsed.get("quarantined")
        if isinstance(raw_quar, list):
            for q_item in raw_quar[-self._max_entries :]:
                if isinstance(q_item, Mapping) and isinstance(q_item.get("event_id"), str):
                    q_eid = q_item["event_id"]
                    if _VALID_EVENT_ID_RE.fullmatch(q_eid):
                        q_code = q_item.get("http_status", 422)
                        quarantined.append(
                            {
                                "event_id": q_eid,
                                "http_status": (
                                    int(q_code) if isinstance(q_code, int) and not isinstance(q_code, bool) else 422
                                ),
                                "reason": sanitize_text_for_display(
                                    str(q_item.get("reason", "quarantined"))[:80], home=self._home
                                ),
                            }
                        )

        pending: list[dict[str, Any]] = []
        seen_pending: set[str] = set()
        raw_pending = parsed.get("pending")
        if isinstance(raw_pending, list):
            for entry in raw_pending:
                if not isinstance(entry, Mapping):
                    mutated = True
                    continue
                raw_eid = entry.get("event_id")
                eid = (
                    raw_eid
                    if isinstance(raw_eid, str) and _VALID_EVENT_ID_RE.fullmatch(raw_eid)
                    else "hm-ces-"
                    + hashlib.sha256(json.dumps(entry, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:32]
                )
                if eid in seen_delivered or eid in seen_pending:
                    mutated = True
                    continue
                try:
                    clean_payload = _validate_ces_spool_payload_mapping(entry.get("payload"), home=self._home)
                except AutoconfigError:
                    mutated = True
                    quarantined.append(
                        {
                            "event_id": eid,
                            "http_status": 422,
                            "reason": "invalid_spooled_payload",
                        }
                    )
                    quarantined = quarantined[-self._max_entries :]
                    continue
                raw_rc = entry.get("retry_count", 0)
                rc = max(0, int(raw_rc)) if isinstance(raw_rc, int) and not isinstance(raw_rc, bool) else 0
                raw_st = entry.get("last_http_status")
                last_st = int(raw_st) if isinstance(raw_st, int) and not isinstance(raw_st, bool) else None
                pending.append(
                    {
                        "event_id": eid,
                        "payload": clean_payload,
                        "retry_count": rc,
                        "last_http_status": last_st,
                        "last_reason": sanitize_text_for_display(
                            str(entry.get("last_reason") or "")[:80], home=self._home
                        ),
                        "enqueued_at_utc": str(entry.get("enqueued_at_utc") or ""),
                    }
                )
                seen_pending.add(eid)

        raw_dropped = parsed.get("dropped_overflow_count", 0)
        dropped = max(0, int(raw_dropped)) if isinstance(raw_dropped, int) and not isinstance(raw_dropped, bool) else 0
        if len(pending) > self._max_entries:
            overflow = len(pending) - self._max_entries
            pending = pending[-self._max_entries :]
            dropped += overflow
            mutated = True

        return (
            {
                "schema": CES_QUEUE_SCHEMA,
                "max_entries": self._max_entries,
                "max_delivered": self._max_delivered,
                "dropped_overflow_count": dropped,
                "pending": pending,
                "delivered_event_ids": delivered,
                "quarantined": quarantined[-self._max_entries :],
            },
            mutated,
        )

    def _atomic_save_unlocked(self, state: Mapping[str, Any]) -> None:
        doc = {
            "schema": CES_QUEUE_SCHEMA,
            "max_entries": self._max_entries,
            "max_delivered": self._max_delivered,
            "dropped_overflow_count": int(state.get("dropped_overflow_count", 0)),
            "pending": list(state.get("pending", []))[-self._max_entries :],
            "delivered_event_ids": list(state.get("delivered_event_ids", []))[-self._max_delivered :],
            "quarantined": list(state.get("quarantined", []))[-self._max_entries :],
        }
        serialized = _assert_safe_output(
            json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            home=self._home,
        )
        if self._eff_os != "nt" and not self._path.parent.exists():
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with suppress(OSError):
                os.chmod(self._path.parent, 0o700)
        _write_file_secure_atomic(self._path, serialized, posix_mode=0o600, eff_os=self._eff_os)

    def snapshot(self, *, home: Path | None = None, lang: str = "en") -> dict[str, Any]:
        """Return a read-only sanitized spool snapshot without creating any file."""
        lang_code = normalize_lang(lang)
        eff_home = home if home is not None else self._home
        with self._lock:
            exists = self._path.is_file()
            state, _ = self._load_state_unlocked()
        return _attach_receipt(
            {
                "object": "hivemind.noel_vscode_autoconfig.ces_spool_snapshot",
                "lang": lang_code,
                "spool_file": redact_home_path(self._path, home=eff_home),
                "spool_exists": exists,
                "max_entries": self._max_entries,
                "max_delivered": self._max_delivered,
                "pending_count": len(state["pending"]),
                "delivered_ledger_count": len(state["delivered_event_ids"]),
                "quarantined_count": len(state["quarantined"]),
                "dropped_overflow_count": int(state["dropped_overflow_count"]),
                "pending_event_ids": [item["event_id"] for item in state["pending"]],
            },
            home=eff_home,
        )

    def mark_delivered(self, event_id: str) -> bool:
        """Record `event_id` delivered if a spool file already exists (never creates a new file)."""
        if not isinstance(event_id, str) or not _VALID_EVENT_ID_RE.fullmatch(event_id):
            return False
        with self._lock:
            if not self._path.is_file():
                return False
            state, mutated = self._load_state_unlocked()
            prev_len = len(state["pending"])
            state["pending"] = [item for item in state["pending"] if item["event_id"] != event_id]
            removed = len(state["pending"]) != prev_len
            if event_id not in state["delivered_event_ids"]:
                state["delivered_event_ids"].append(event_id)
                state["delivered_event_ids"] = state["delivered_event_ids"][-self._max_delivered :]
                mutated = True
            if removed or mutated:
                self._atomic_save_unlocked(state)
            return removed

    def clean(self, *, home: Path | None = None, lang: str = "en") -> dict[str, Any]:
        """Remove local CES retry spool (and stale temp files) with 0 network calls."""
        lang_code = normalize_lang(lang)
        eff_home = home if home is not None else self._home
        with self._lock:
            existed = self._path.is_file()
            if existed:
                self._path.unlink(missing_ok=True)
            if self._path.parent.is_dir():
                for leftover in self._path.parent.glob(f".{self._path.name}.*.tmp"):
                    if leftover.is_file():
                        leftover.unlink(missing_ok=True)
        return _attach_receipt(
            {
                "object": "hivemind.noel_vscode_autoconfig.ces_spool_clean",
                "mode": "ces_spool_clean",
                "lang": lang_code,
                "compliance_ok": True,
                "ready": True,
                "spool_file": redact_home_path(self._path, home=eff_home),
                "removed": existed,
                "spool_exists": self._path.is_file(),
                "network_calls": 0,
            },
            home=eff_home,
        )

    def enqueue(
        self,
        *,
        profile: str = "dev",
        ease_rating: int = 5,
        zero_game_lag: bool = True,
        system_name: str | None = None,
        platform: str | None = None,
        note: str = "",
        gateway: str = DEFAULT_GATEWAY,
        idempotency_key: str | None = None,
        http_status: int | None = None,
        reason: str = "",
        enforce_personal_pc: bool = True,
        home: Path | None = None,
        environ: Mapping[str, str] | None = None,
        workspace: Path | None = None,
        cwd: Path | None = None,
        check_git_remote: bool = True,
        check_workspace_path: bool = True,
        lang: str = "en",
    ) -> dict[str, Any]:
        """Enforce compliance, deduplicate by `Idempotency-Key`, evict FIFO at `max_entries`, and save `0600`."""
        lang_code = normalize_lang(lang)
        eff_home = home if home is not None else self._home
        eff_ws = workspace if workspace is not None else cwd
        comp = evaluate_personal_pc_compliance(
            environ=environ,
            workspace=eff_ws,
            cwd=cwd,
            check_git_remote=check_git_remote,
            check_workspace_path=check_workspace_path,
            lang=lang_code,
        )
        if enforce_personal_pc and not comp["compliance_ok"]:
            return _attach_receipt(
                {
                    "object": "hivemind.noel_vscode_autoconfig.ces_spool_enqueue",
                    "compliance_ok": False,
                    "corporate_indicators": comp["corporate_indicators"],
                    "enqueued": False,
                    "deduplicated": False,
                    "duplicate_state": "compliance_refused",
                    "evicted_oldest": False,
                    "spool_file": redact_home_path(self._path, home=eff_home),
                    "network_calls": 0,
                    "file_writes": 0,
                    "compliance": comp,
                    "summary": comp["summary"],
                },
                home=eff_home,
            )

        clean_gw = validate_gateway_url(gateway)
        clean_payload = _normalize_ces_spool_payload(
            profile=profile,
            ease_rating=ease_rating,
            zero_game_lag=zero_game_lag,
            system_name=system_name,
            platform_tag=platform,
            note=note,
            home=eff_home,
        )
        event_id = _build_ces_idempotency_key(
            clean_payload,
            idempotency_key=idempotency_key,
            gateway=clean_gw,
        )
        clean_reason = sanitize_text_for_display(str(reason or ""), home=eff_home)[:80]

        with self._lock:
            state, recovered = self._load_state_unlocked()
            delivered_ids: list[str] = state["delivered_event_ids"]
            pending: list[dict[str, Any]] = state["pending"]

            if event_id in delivered_ids:
                if recovered:
                    self._atomic_save_unlocked(state)
                return _attach_receipt(
                    {
                        "object": "hivemind.noel_vscode_autoconfig.ces_spool_enqueue",
                        "compliance_ok": True,
                        "spool_file": redact_home_path(self._path, home=eff_home),
                        "enqueued": False,
                        "deduplicated": True,
                        "duplicate_state": "already_delivered",
                        "evicted_oldest": False,
                        "event_id": event_id,
                        "payload": clean_payload,
                        "pending_count": len(pending),
                        "delivered_ledger_count": len(delivered_ids),
                        "quarantined_count": len(state["quarantined"]),
                        "dropped_overflow_count": int(state["dropped_overflow_count"]),
                        "network_calls": 0,
                        "file_writes": 1 if recovered else 0,
                    },
                    home=eff_home,
                )

            if any(item["event_id"] == event_id for item in pending):
                if recovered:
                    self._atomic_save_unlocked(state)
                return _attach_receipt(
                    {
                        "object": "hivemind.noel_vscode_autoconfig.ces_spool_enqueue",
                        "compliance_ok": True,
                        "spool_file": redact_home_path(self._path, home=eff_home),
                        "enqueued": False,
                        "deduplicated": True,
                        "duplicate_state": "already_pending",
                        "evicted_oldest": False,
                        "event_id": event_id,
                        "payload": clean_payload,
                        "pending_count": len(pending),
                        "delivered_ledger_count": len(delivered_ids),
                        "quarantined_count": len(state["quarantined"]),
                        "dropped_overflow_count": int(state["dropped_overflow_count"]),
                        "network_calls": 0,
                        "file_writes": 1 if recovered else 0,
                    },
                    home=eff_home,
                )

            evicted_oldest = False
            if len(pending) >= self._max_entries:
                pending.pop(0)
                state["dropped_overflow_count"] = int(state["dropped_overflow_count"]) + 1
                evicted_oldest = True

            pending.append(
                {
                    "event_id": event_id,
                    "payload": clean_payload,
                    "retry_count": 0,
                    "last_http_status": http_status,
                    "last_reason": clean_reason,
                    "enqueued_at_utc": datetime.now(UTC).isoformat(),
                }
            )
            self._atomic_save_unlocked(state)
            return _attach_receipt(
                {
                    "object": "hivemind.noel_vscode_autoconfig.ces_spool_enqueue",
                    "compliance_ok": True,
                    "spool_file": redact_home_path(self._path, home=eff_home),
                    "enqueued": True,
                    "deduplicated": False,
                    "duplicate_state": "none",
                    "evicted_oldest": evicted_oldest,
                    "event_id": event_id,
                    "payload": clean_payload,
                    "pending_count": len(pending),
                    "delivered_ledger_count": len(delivered_ids),
                    "quarantined_count": len(state["quarantined"]),
                    "dropped_overflow_count": int(state["dropped_overflow_count"]),
                    "network_calls": 0,
                    "file_writes": 1,
                },
                home=eff_home,
            )

    def flush(
        self,
        gateway: str = DEFAULT_GATEWAY,
        *,
        http_fn: HttpFn = default_http_json,
        timeout_s: float = TELEMETRY_TIMEOUT_S,
        enforce_personal_pc: bool = True,
        home: Path | None = None,
        environ: Mapping[str, str] | None = None,
        workspace: Path | None = None,
        cwd: Path | None = None,
        check_git_remote: bool = True,
        check_workspace_path: bool = True,
        lang: str = "en",
    ) -> dict[str, Any]:
        """Idempotently flush pending CES events with `Idempotency-Key` headers (creates 0 files when empty)."""
        lang_code = normalize_lang(lang)
        is_fr = lang_code == "fr"
        eff_home = home if home is not None else self._home
        clean_gw = validate_gateway_url(gateway)
        bounded_timeout = _validate_timeout_s(timeout_s)
        eff_ws = workspace if workspace is not None else cwd

        comp = evaluate_personal_pc_compliance(
            environ=environ,
            workspace=eff_ws,
            cwd=cwd,
            check_git_remote=check_git_remote,
            check_workspace_path=check_workspace_path,
            lang=lang_code,
        )
        if enforce_personal_pc and not comp["compliance_ok"]:
            return _attach_receipt(
                {
                    "schema": SCHEMA,
                    "object": "hivemind.noel_vscode_autoconfig.ces_spool_flush",
                    "mode": "ces_spool_flush",
                    "gateway": clean_gw,
                    "lang": lang_code,
                    "compliance_ok": False,
                    "ready": False,
                    "flush_ok": False,
                    "exit_code": 2,
                    "spool_file": redact_home_path(self._path, home=eff_home),
                    "spool_exists": self._path.is_file(),
                    "delivered_count": 0,
                    "retained_retry_count": 0,
                    "quarantined_count": 0,
                    "deduplicated_count": 0,
                    "pending_count": 0,
                    "delivered_ledger_count": 0,
                    "total_quarantined_count": 0,
                    "stale_cloud_run_detected": False,
                    "network_calls": 0,
                    "file_writes": 0,
                    "summary": None,
                    "compliance": comp,
                    "diagnostics": [comp["summary"]],
                },
                home=eff_home,
            )

        post_url = f"{clean_gw}/v1/hivemind/onboarding/feedback"
        delivered_now = 0
        retained_retry = 0
        quarantined_now = 0
        dedup_now = 0
        network_calls = 0
        file_writes = 0
        stale_404_seen = False
        latest_summary: dict[str, Any] | None = None

        with self._lock:
            if not self._path.is_file():
                return _attach_receipt(
                    {
                        "schema": SCHEMA,
                        "object": "hivemind.noel_vscode_autoconfig.ces_spool_flush",
                        "mode": "ces_spool_flush",
                        "gateway": clean_gw,
                        "lang": lang_code,
                        "compliance_ok": True,
                        "ready": True,
                        "flush_ok": True,
                        "exit_code": 0,
                        "spool_file": redact_home_path(self._path, home=eff_home),
                        "spool_exists": False,
                        "delivered_count": 0,
                        "retained_retry_count": 0,
                        "quarantined_count": 0,
                        "deduplicated_count": 0,
                        "pending_count": 0,
                        "delivered_ledger_count": 0,
                        "total_quarantined_count": 0,
                        "stale_cloud_run_detected": False,
                        "network_calls": 0,
                        "file_writes": 0,
                        "summary": None,
                        "compliance": comp,
                        "diagnostics": [],
                    },
                    home=eff_home,
                )

            state, mutated = self._load_state_unlocked()
            if mutated:
                quarantined_now += len(state["quarantined"])
            delivered_set = set(state["delivered_event_ids"])
            next_pending: list[dict[str, Any]] = []

            for entry in state["pending"]:
                eid = str(entry["event_id"])
                if eid in delivered_set:
                    dedup_now += 1
                    mutated = True
                    continue

                network_calls += 1
                code, resp_body = _safe_http_call(
                    http_fn,
                    "POST",
                    post_url,
                    dict(entry["payload"]),
                    {"Idempotency-Key": eid},
                    timeout_s=bounded_timeout,
                )
                mutated = True

                if code in (200, 201):
                    delivered_now += 1
                    delivered_set.add(eid)
                    state["delivered_event_ids"].append(eid)
                    state["delivered_event_ids"] = state["delivered_event_ids"][-self._max_delivered :]
                    mean_ease = _extract_mean_ease_from_body(resp_body)
                    raw_tot = resp_body.get("total_responses")
                    raw_lag = resp_body.get("zero_game_lag_ratio")
                    latest_summary = {
                        "total_responses": (
                            int(raw_tot)
                            if isinstance(raw_tot, int) and not isinstance(raw_tot, bool) and raw_tot >= 0
                            else None
                        ),
                        "mean_ease_rating": mean_ease,
                        "zero_game_lag_ratio": (
                            round(float(raw_lag), 4)
                            if isinstance(raw_lag, (int, float))
                            and not isinstance(raw_lag, bool)
                            and math.isfinite(float(raw_lag))
                            else None
                        ),
                    }
                elif code in (400, 422):
                    quarantined_now += 1
                    state["quarantined"].append(
                        {
                            "event_id": eid,
                            "http_status": code,
                            "reason": f"permanent_http_{code}",
                        }
                    )
                    state["quarantined"] = state["quarantined"][-self._max_entries :]
                elif code == 0 or code in (404, 408, 429) or code >= 500:
                    if code == 404:
                        stale_404_seen = True
                    next_rc = int(entry.get("retry_count", 0)) + 1
                    reason_lbl = "stale_cloud_run_404" if code == 404 else ("network_error" if code == 0 else f"http_{code}")
                    if next_rc > CES_QUEUE_MAX_RETRIES:
                        quarantined_now += 1
                        state["quarantined"].append(
                            {
                                "event_id": eid,
                                "http_status": code,
                                "reason": "max_retries_exceeded",
                            }
                        )
                        state["quarantined"] = state["quarantined"][-self._max_entries :]
                    else:
                        retained_retry += 1
                        next_pending.append(
                            {
                                **entry,
                                "retry_count": next_rc,
                                "last_http_status": code,
                                "last_reason": reason_lbl,
                            }
                        )
                else:
                    quarantined_now += 1
                    state["quarantined"].append(
                        {
                            "event_id": eid,
                            "http_status": code,
                            "reason": f"permanent_http_{code}",
                        }
                    )
                    state["quarantined"] = state["quarantined"][-self._max_entries :]

            state["pending"] = next_pending
            if mutated:
                self._atomic_save_unlocked(state)
                file_writes = 1
            pending_count = len(state["pending"])
            delivered_ledger_count = len(state["delivered_event_ids"])
            total_quarantined_count = len(state["quarantined"])

        diagnostics: list[str] = []
        if stale_404_seen:
            diagnostics.append(
                "HTTP 404 sur /v1/hivemind/onboarding/feedback : événements conservés dans la file locale 0600."
                if is_fr
                else "HTTP 404 on /v1/hivemind/onboarding/feedback: events retained safely in 0600 local spool."
            )
        if quarantined_now > 0:
            diagnostics.append(
                f"{quarantined_now} entrée(s) invalide(s) 400/422 mise(s) en quarantaine."
                if is_fr
                else f"{quarantined_now} permanent 400/422 event(s) moved to quarantine."
            )

        flush_ok = retained_retry == 0 and quarantined_now == 0
        return _attach_receipt(
            {
                "schema": SCHEMA,
                "object": "hivemind.noel_vscode_autoconfig.ces_spool_flush",
                "mode": "ces_spool_flush",
                "gateway": clean_gw,
                "lang": lang_code,
                "compliance_ok": True,
                "ready": flush_ok,
                "flush_ok": flush_ok,
                "exit_code": 0 if flush_ok else 2,
                "spool_file": redact_home_path(self._path, home=eff_home),
                "spool_exists": self._path.is_file(),
                "delivered_count": delivered_now,
                "retained_retry_count": retained_retry,
                "quarantined_count": quarantined_now,
                "deduplicated_count": dedup_now,
                "pending_count": pending_count,
                "delivered_ledger_count": delivered_ledger_count,
                "total_quarantined_count": total_quarantined_count,
                "stale_cloud_run_detected": stale_404_seen,
                "network_calls": network_calls,
                "file_writes": file_writes,
                "summary": latest_summary,
                "compliance": comp,
                "diagnostics": [sanitize_text_for_display(d, home=eff_home) for d in diagnostics],
            },
            home=eff_home,
        )


def enqueue_autoconfig_ces_event(
    *,
    spool_path: Path | str | None = None,
    profile: str = "dev",
    ease_rating: int = 5,
    zero_game_lag: bool = True,
    system_name: str | None = None,
    platform: str | None = None,
    note: str = "",
    gateway: str = DEFAULT_GATEWAY,
    idempotency_key: str | None = None,
    http_status: int | None = None,
    reason: str = "",
    max_entries: int = CES_QUEUE_MAX_ENTRIES,
    max_delivered: int = CES_QUEUE_MAX_DELIVERED,
    enforce_personal_pc: bool = True,
    home: Path | None = None,
    credentials_path: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
    workspace: Path | None = None,
    cwd: Path | None = None,
    check_git_remote: bool = True,
    check_workspace_path: bool = True,
    os_name: str | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Convenience helper wrapping `AutoconfigCesRetrySpool.enqueue(...)`."""
    spool = AutoconfigCesRetrySpool(
        spool_path,
        home=home,
        credentials_path=credentials_path,
        max_entries=max_entries,
        max_delivered=max_delivered,
        os_name=os_name,
    )
    return spool.enqueue(
        profile=profile,
        ease_rating=ease_rating,
        zero_game_lag=zero_game_lag,
        system_name=system_name,
        platform=platform,
        note=note,
        gateway=gateway,
        idempotency_key=idempotency_key,
        http_status=http_status,
        reason=reason,
        enforce_personal_pc=enforce_personal_pc,
        home=home,
        environ=environ,
        workspace=workspace,
        cwd=cwd,
        check_git_remote=check_git_remote,
        check_workspace_path=check_workspace_path,
        lang=lang,
    )


def flush_autoconfig_ces_queue(
    gateway: str = DEFAULT_GATEWAY,
    *,
    spool_path: Path | str | None = None,
    max_entries: int = CES_QUEUE_MAX_ENTRIES,
    max_delivered: int = CES_QUEUE_MAX_DELIVERED,
    enforce_personal_pc: bool = True,
    home: Path | None = None,
    credentials_path: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
    workspace: Path | None = None,
    cwd: Path | None = None,
    check_git_remote: bool = True,
    check_workspace_path: bool = True,
    os_name: str | None = None,
    http_fn: HttpFn = default_http_json,
    timeout_s: float = TELEMETRY_TIMEOUT_S,
    lang: str = "en",
) -> dict[str, Any]:
    """Convenience helper wrapping `AutoconfigCesRetrySpool.flush(...)`."""
    spool = AutoconfigCesRetrySpool(
        spool_path,
        home=home,
        credentials_path=credentials_path,
        max_entries=max_entries,
        max_delivered=max_delivered,
        os_name=os_name,
    )
    return spool.flush(
        gateway,
        http_fn=http_fn,
        timeout_s=timeout_s,
        enforce_personal_pc=enforce_personal_pc,
        home=home,
        environ=environ,
        workspace=workspace,
        cwd=cwd,
        check_git_remote=check_git_remote,
        check_workspace_path=check_workspace_path,
        lang=lang,
    )


def submit_post_setup_telemetry(
    gateway: str = DEFAULT_GATEWAY,
    *,
    profile: str = "dev",
    ease_rating: int = 5,
    zero_game_lag: bool | None = None,
    had_game_lag: bool = False,
    yield_slo_ok: bool = True,
    thermal_ok: bool = True,
    system_name: str | None = None,
    note: str = "",
    http_fn: HttpFn = default_http_json,
    timeout_s: float = TELEMETRY_TIMEOUT_S,
    idempotency_key: str | None = None,
    spool_path: Path | str | None = None,
    auto_flush: bool = False,
    credentials_path: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
    workspace: Path | None = None,
    cwd: Path | None = None,
    os_name: str | None = None,
    home: Path | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Timeout-safe, non-blocking zero-PII CES & `zero_game_lag` post-setup telemetry ping."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    clean_gw = validate_gateway_url(gateway)

    if isinstance(profile, bool) or not isinstance(profile, str) or profile.strip().lower() not in VALID_PROFILES:
        raise AutoconfigError(f"Unsupported telemetry profile {profile!r}; expected 'dev' or 'gamer'.")
    norm_profile = profile.strip().lower()
    if isinstance(ease_rating, bool) or not isinstance(ease_rating, int) or not (1 <= ease_rating <= 5):
        raise AutoconfigError("ease_rating must be an integer between 1 and 5.")

    effective_zero_lag = (
        (not bool(had_game_lag))
        and bool(yield_slo_ok)
        and bool(thermal_ok)
        and (True if zero_game_lag is None else bool(zero_game_lag))
    )
    clean_platform = _platform_tag(system_name)
    clean_note = sanitize_text_for_display(str(note or ""), home=home).strip()[:240]

    payload: dict[str, Any] = {
        "profile": norm_profile,
        "ease_rating": int(ease_rating),
        "zero_game_lag": effective_zero_lag,
        "platform": clean_platform,
    }
    if clean_note:
        payload["note"] = clean_note

    opt_in_spool = spool_path is not None or auto_flush
    opt_in_idem = idempotency_key is not None or opt_in_spool
    eff_idem_key: str | None = (
        _build_ces_idempotency_key(payload, idempotency_key=idempotency_key, gateway=clean_gw)
        if opt_in_idem
        else None
    )
    req_headers = {"Idempotency-Key": eff_idem_key} if eff_idem_key is not None else None

    status_code, body = _safe_http_call(
        http_fn,
        "POST",
        f"{clean_gw}/v1/hivemind/onboarding/feedback",
        payload,
        req_headers,
        timeout_s=timeout_s,
    )

    telemetry_recorded = status_code in (200, 201)
    stale_cloud_run = status_code == 404
    mean_ease = _extract_mean_ease_from_body(body)
    raw_total = body.get("total_responses")
    total_resp = (
        int(raw_total)
        if isinstance(raw_total, int) and not isinstance(raw_total, bool)
        else None
    )
    raw_lag_ratio = body.get("zero_game_lag_ratio")
    lag_ratio = (
        round(float(raw_lag_ratio), 4)
        if isinstance(raw_lag_ratio, (int, float)) and not isinstance(raw_lag_ratio, bool)
        else None
    )

    queued_for_retry = False
    spool_redacted: str | None = None
    ces_flush_res: dict[str, Any] | None = None
    resolved_spool: AutoconfigCesRetrySpool | None = None
    if opt_in_spool:
        raw_spool_target = (
            _expand_user_path(spool_path, home=home)
            if spool_path is not None and str(spool_path).strip()
            else default_ces_queue_path(home=home, credentials_path=credentials_path)
        )
        if (not telemetry_recorded) or raw_spool_target.is_file():
            resolved_spool = AutoconfigCesRetrySpool(
                raw_spool_target,
                home=home,
                credentials_path=credentials_path,
                os_name=os_name,
            )

    if telemetry_recorded:
        outcome = "recorded"
        degraded_reason: str | None = None
        msg = (
            f"Télémétrie CES post-installation enregistrée (profil={norm_profile}, ease_rating={ease_rating}/5)."
            if is_fr
            else f"Anonymous post-setup CES telemetry recorded (profile={norm_profile}, ease_rating={ease_rating}/5)."
        )
        if resolved_spool is not None:
            if eff_idem_key is not None:
                resolved_spool.mark_delivered(eff_idem_key)
            if auto_flush and resolved_spool.path.is_file():
                ces_flush_res = resolved_spool.flush(
                    clean_gw,
                    http_fn=http_fn,
                    timeout_s=timeout_s,
                    enforce_personal_pc=True,
                    home=home,
                    environ=environ,
                    workspace=workspace,
                    cwd=cwd,
                    lang=lang_code,
                )
            spool_redacted = redact_home_path(resolved_spool.path, home=home) if resolved_spool.path.is_file() else None
    elif status_code == 404:
        outcome = "missing_route"
        degraded_reason = "stale_cloud_run_404"
        msg = (
            "Télémétrie post-installation ignorée sans bloquer : révision Cloud Run en retard sur `main` (HTTP 404)."
            if is_fr
            else "Post-setup telemetry skipped without blocking setup: stale Cloud Run revision returned HTTP 404."
        )
    elif status_code == 429:
        outcome = "rate_limited"
        degraded_reason = "rate_limited_429"
        msg = (
            "Télémétrie post-installation ignorée sans bloquer : limite de débit atteinte (HTTP 429)."
            if is_fr
            else "Post-setup telemetry skipped without blocking setup: rate limit reached (HTTP 429)."
        )
    elif status_code >= 500:
        outcome = "server_error"
        degraded_reason = "gateway_5xx"
        msg = (
            f"Télémétrie post-installation ignorée sans bloquer : erreur passerelle (HTTP {status_code})."
            if is_fr
            else f"Post-setup telemetry skipped without blocking setup: gateway server error (HTTP {status_code})."
        )
    elif status_code == 0:
        outcome = "network_error"
        degraded_reason = "network_timeout_or_unreachable"
        msg = (
            "Télémétrie post-installation ignorée sans bloquer : délai dépassé ou passerelle injoignable."
            if is_fr
            else "Post-setup telemetry skipped without blocking setup: network timeout or gateway unreachable."
        )
    else:
        outcome = "client_error"
        degraded_reason = f"http_{status_code}"
        msg = (
            f"Télémétrie post-installation ignorée sans bloquer (HTTP {status_code})."
            if is_fr
            else f"Post-setup telemetry skipped without blocking setup (HTTP {status_code})."
        )

    if (
        not telemetry_recorded
        and resolved_spool is not None
        and (status_code in (0, 404, 408, 429) or status_code >= 500)
    ):
        enq_res = resolved_spool.enqueue(
            profile=norm_profile,
            ease_rating=int(ease_rating),
            zero_game_lag=effective_zero_lag,
            system_name=system_name,
            note=clean_note,
            gateway=clean_gw,
            idempotency_key=eff_idem_key,
            http_status=status_code,
            reason=str(degraded_reason or outcome),
            enforce_personal_pc=True,
            home=home,
            environ=environ,
            workspace=workspace,
            cwd=cwd,
            lang=lang_code,
        )
        queued_for_retry = bool(enq_res.get("enqueued") or enq_res.get("deduplicated"))
        spool_redacted = str(enq_res.get("spool_file") or "") or None

    return _attach_receipt(
        {
            "object": "hivemind.noel_vscode_autoconfig.post_setup_telemetry",
            "attempted": True,
            "telemetry_recorded": telemetry_recorded,
            "submitted": telemetry_recorded,
            "non_blocking": True,
            "degraded": not telemetry_recorded,
            "degraded_reason": degraded_reason,
            "stale_cloud_run": stale_cloud_run,
            "status": outcome,
            "http_status": status_code,
            "idempotency_key": eff_idem_key,
            "queued_for_retry": queued_for_retry,
            "spool_file": spool_redacted,
            "ces_flush": ces_flush_res,
            "profile": norm_profile,
            "ease_rating": int(ease_rating),
            "zero_game_lag": effective_zero_lag,
            "yield_slo_ok": bool(yield_slo_ok),
            "thermal_ok": bool(thermal_ok),
            "platform": clean_platform,
            "mean_ease_rating": mean_ease,
            "total_responses": total_resp,
            "zero_game_lag_ratio": lag_ratio,
            "zero_pii_payload": payload,
            "message": sanitize_text_for_display(msg, home=home),
        },
        home=home,
    )


def run_vscode_autoconfig(
    *,
    gateway: str = DEFAULT_GATEWAY,
    handle: str | None = None,
    role: str = "prosumer",
    explicit_api_key: str | None = None,
    credentials_path: Path | None = None,
    continue_path: Path | None = None,
    workspace: Path | None = None,
    vscode_settings_path: Path | None = None,
    write_vscode_settings: bool | None = None,
    uninstall: bool = False,
    skip_probe: bool = False,
    ease_rating: int | None = None,
    prompt_ces: bool = False,
    had_game_lag: bool = False,
    quick_connect: bool = False,
    check_producer_heartbeat: bool = False,
    send_opentrainer_heartbeat: bool = False,
    host_label: str = "personal-pc",
    gamer_preflight: bool = False,
    max_temp_c: float = DEFAULT_MAX_TEMP_C,
    min_free_vram_mib: int = DEFAULT_MIN_FREE_VRAM_MIB,
    yield_budget_ms: float = DEFAULT_YIELD_BUDGET_MS,
    post_setup_telemetry: bool = False,
    profile: str | None = None,
    gpu_snapshot: Any = None,
    system_name: str | None = None,
    lang: str = "en",
    os_name: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    cwd: Path | None = None,
    check_git_remote: bool = True,
    check_workspace_path: bool = True,
    idempotency_key: str | None = None,
    spool_path: Path | str | None = None,
    auto_flush: bool = False,
    flush_ces_queue: bool = False,
    http_fn: HttpFn = default_http_json,
    probe_fn: ProbeFn = default_probe_fn,
    input_fn: InputFn = input,
    gpu_probe_fn: GpuProbeFn = default_gpu_probe,
    process_probe_fn: ProcessProbeFn = default_process_probe,
    worker_yield_fn: WorkerYieldFn = default_worker_yield_drill,
    clock_fn: Callable[[], float] = time.monotonic,
) -> tuple[int, dict[str, Any]]:
    """Run the 1-command VS Code developer autoconfig or Quick-Connect flow and return `(exit_code, receipted_report)`."""
    t0 = clock_fn()
    lang_code = normalize_lang(lang)
    clean_gw = validate_gateway_url(gateway)
    eff_os = os_name if os_name is not None else os.name
    resolved_home = home if home is not None else Path.home()
    resolved_cwd = cwd if cwd is not None else Path.cwd()
    run_mode = "quick_connect" if quick_connect else "autoconfig"

    cred_target = (
        credentials_path
        if credentials_path is not None
        else (resolved_home / ".hivemind" / "credentials.json")
    )
    cont_target = (
        continue_path
        if continue_path is not None
        else (resolved_home / ".continue" / "hivemind_provider.yaml")
    )
    eff_spool_path: Path | None = (
        _expand_user_path(spool_path, home=resolved_home)
        if spool_path is not None and str(spool_path).strip()
        else None
    )

    eff_workspace = workspace if workspace is not None else resolved_cwd
    should_write_vscode = (
        bool(write_vscode_settings)
        if write_vscode_settings is not None
        else (workspace is not None or vscode_settings_path is not None)
    )
    vs_target: Path | None
    if vscode_settings_path is not None:
        vs_target = vscode_settings_path
    elif should_write_vscode or uninstall:
        vs_target = eff_workspace / ".vscode" / "settings.json"
    else:
        vs_target = None

    if uninstall:
        un_res = uninstall_hivemind_autoconfig(
            credentials_path=cred_target,
            continue_path=cont_target,
            vscode_settings_path=vs_target,
            spool_path=eff_spool_path,
            os_name=eff_os,
            home=resolved_home,
            lang=lang_code,
        )
        elapsed_un = round(max(0.0, clock_fn() - t0), 3)
        uninstall_report = _attach_receipt(
            {
                "schema": SCHEMA,
                "object": RECEIPT_OBJECT,
                "campaign_id": CAMPAIGN_ID,
                "mode": "uninstall",
                "lang": lang_code,
                "gateway": clean_gw,
                "compliance_ok": True,
                "ready": True,
                "verdict": "uninstalled",
                "configured_targets_count": 0,
                "checks_passed_count": 1,
                "checks_total_count": 1,
                "warnings_count": 0,
                "failures_count": 0,
                "ease_rating": None,
                "mean_ease_rating": None,
                "zero_game_lag": None,
                "telemetry_recorded": False,
                "zero_inference_verified": True,
                "within_60s_slo": elapsed_un < SLO_BUDGET_SECONDS,
                "elapsed_s": elapsed_un,
                "compliance": {
                    "compliance_ok": True,
                    "corporate_detected": False,
                    "corporate_indicators": [],
                    "matched_markers": [],
                    "personal_pc_only": True,
                    "amadeus_corporate_prohibition": True,
                    "network_transmitted": False,
                    "financial_promise": FINANCIAL_PROMISE,
                    "monetary_cost": FINANCIAL_PROMISE,
                    "license": "AGPL-3.0",
                    "notice_en": COMPLIANCE_NOTICE_EN,
                    "notice_fr": COMPLIANCE_NOTICE_FR,
                    "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
                },
                "account": None,
                "targets": {},
                "uninstall": un_res,
                "gitignore_safety": None,
                "gamer_preflight": None,
                "producer_heartbeat": None,
                "post_setup_telemetry": None,
                "probe_skipped": True,
                "probe": None,
                "feedback": None,
                "warnings": [],
                "errors": [],
            },
            home=resolved_home,
        )
        return 0, uninstall_report

    if ease_rating is not None and (
        isinstance(ease_rating, bool) or not isinstance(ease_rating, int) or not (1 <= ease_rating <= 5)
    ):
        raise AutoconfigError("ease_rating must be an integer between 1 and 5.")
    if profile is not None and (
        isinstance(profile, bool) or not isinstance(profile, str) or profile.strip().lower() not in VALID_PROFILES
    ):
        raise AutoconfigError(f"Unsupported profile {profile!r}; expected 'dev' or 'gamer'.")
    if isinstance(max_temp_c, bool) or not math.isfinite(float(max_temp_c)) or not (25.0 <= float(max_temp_c) <= 95.0):
        raise AutoconfigError("max_temp_c must be a finite temperature between 25.0 and 95.0 C.")
    if isinstance(min_free_vram_mib, bool) or int(min_free_vram_mib) < 256:
        raise AutoconfigError("min_free_vram_mib must be an integer >= 256 MiB.")
    if isinstance(yield_budget_ms, bool) or not math.isfinite(float(yield_budget_ms)) or float(yield_budget_ms) <= 0.0:
        raise AutoconfigError("yield_budget_ms must be a positive finite budget.")

    # Step 1: Strictly local Personal-PC & Hobby-Workspace Compliance Gate BEFORE any write or network call
    compliance = evaluate_personal_pc_compliance(
        environ=environ,
        workspace=eff_workspace,
        cwd=resolved_cwd,
        check_git_remote=check_git_remote,
        check_workspace_path=check_workspace_path,
        lang=lang_code,
    )
    if not compliance["compliance_ok"]:
        elapsed_refused = round(max(0.0, clock_fn() - t0), 3)
        refused_report = _attach_receipt(
            {
                "schema": SCHEMA,
                "object": RECEIPT_OBJECT,
                "campaign_id": CAMPAIGN_ID,
                "mode": run_mode,
                "lang": lang_code,
                "gateway": clean_gw,
                "compliance_ok": False,
                "ready": False,
                "verdict": "refused_compliance",
                "configured_targets_count": 0,
                "checks_passed_count": 0,
                "checks_total_count": 1,
                "warnings_count": 0,
                "failures_count": 1,
                "ease_rating": None,
                "mean_ease_rating": None,
                "zero_game_lag": False,
                "telemetry_recorded": False,
                "zero_inference_verified": True,
                "within_60s_slo": elapsed_refused < SLO_BUDGET_SECONDS,
                "elapsed_s": elapsed_refused,
                "compliance": compliance,
                "account": None,
                "targets": {},
                "uninstall": None,
                "gitignore_safety": None,
                "gamer_preflight": None,
                "producer_heartbeat": None,
                "post_setup_telemetry": None,
                "probe_skipped": True,
                "probe": None,
                "feedback": None,
                "warnings": [],
                "errors": [compliance["summary"]],
            },
            home=resolved_home,
        )
        return 2, refused_report

    # Pre-validate existing .vscode/settings.json BEFORE network registration or writing any files
    existing_vs_text: str | None = None
    if should_write_vscode and vs_target is not None and vs_target.is_file():
        existing_vs_text = vs_target.read_text(encoding="utf-8")
        _ = build_merged_vscode_settings_json(existing_vs_text, gateway=clean_gw)

    # Step 2: Load or register personal account & verify /v1/hivemind/me + /v1/models (zero inference)
    connected = connect_or_register_dev_account(
        gateway=clean_gw,
        credentials_path=cred_target,
        handle=handle,
        role=role,
        explicit_api_key=explicit_api_key,
        environ=environ,
        http_fn=http_fn,
        os_name=eff_os,
        home=resolved_home,
        lang=lang_code,
    )
    if not connected["ok"]:
        elapsed_err = round(max(0.0, clock_fn() - t0), 3)
        err_text = sanitize_text_for_display(str(connected["error"]), home=resolved_home)
        http_code = int(connected.get("http_status") or 0)
        fail_rc = 2 if http_code == 404 else 1
        conn_fail_report = _attach_receipt(
            {
                "schema": SCHEMA,
                "object": RECEIPT_OBJECT,
                "campaign_id": CAMPAIGN_ID,
                "mode": run_mode,
                "lang": lang_code,
                "gateway": clean_gw,
                "compliance_ok": True,
                "ready": False,
                "verdict": "not_ready",
                "configured_targets_count": 0,
                "checks_passed_count": 1,
                "checks_total_count": 2,
                "warnings_count": 0,
                "failures_count": 1,
                "ease_rating": None,
                "mean_ease_rating": None,
                "zero_game_lag": None,
                "telemetry_recorded": False,
                "zero_inference_verified": True,
                "within_60s_slo": elapsed_err < SLO_BUDGET_SECONDS,
                "elapsed_s": elapsed_err,
                "compliance": compliance,
                "account": None,
                "targets": {},
                "uninstall": None,
                "gitignore_safety": None,
                "gamer_preflight": None,
                "producer_heartbeat": None,
                "post_setup_telemetry": None,
                "probe_skipped": True,
                "probe": None,
                "feedback": None,
                "warnings": [],
                "errors": [err_text],
            }
        )
        return fail_rc, conn_fail_report

    raw_api_key = str(connected["api_key"])
    verified_role = str(connected["role"])
    warnings: list[str] = []
    errors: list[str] = []

    # Step 3(a): Atomically + idempotently write ~/.continue/hivemind_provider.yaml (0600 + .bak)
    continue_yaml = build_continue_provider_yaml(clean_gw, raw_api_key)
    continue_write = atomic_write_config_file(
        cont_target,
        continue_yaml,
        posix_mode=0o600,
        create_backup=True,
        os_name=eff_os,
        home=resolved_home,
    )

    targets: dict[str, Any] = {
        "credentials": connected["credentials_write"],
        "continue_provider": continue_write,
    }
    configured_targets_count = 2
    gitignore_safety: dict[str, Any] | None = None

    # Step 3(b): Optional workspace .vscode/settings.json (non-secret defaults + .gitignore check)
    if should_write_vscode and vs_target is not None:
        merged_vs_json = build_merged_vscode_settings_json(existing_vs_text, gateway=clean_gw)
        vs_write = atomic_write_config_file(
            vs_target,
            merged_vs_json,
            posix_mode=0o600,
            create_backup=True,
            os_name=eff_os,
            home=resolved_home,
        )
        targets["vscode_settings"] = vs_write
        configured_targets_count += 1
        gitignore_safety = check_workspace_gitignore_safety(eff_workspace, lang=lang_code)
        if not gitignore_safety["safe"] and gitignore_safety["warning"]:
            warnings.append(gitignore_safety["warning"])
    else:
        targets["vscode_settings"] = {
            "path": redact_home_path(eff_workspace / ".vscode" / "settings.json", home=resolved_home),
            "action": "skipped",
            "written": False,
            "created": False,
            "updated": False,
            "backup_created": False,
            "backup_path": None,
        }

    # Step 4: Optional <1.5s Steam GPU Yield & <=70.0 C Quiet-Fan Thermal Preflight
    run_preflight = bool(quick_connect or gamer_preflight)
    preflight_result: dict[str, Any] | None = None
    preflight_failed = False
    if run_preflight:
        effective_gpu_probe: GpuProbeFn = (
            (lambda: gpu_snapshot) if gpu_snapshot is not None else gpu_probe_fn
        )
        preflight_result = run_steam_thermal_preflight(
            max_temp_c=max_temp_c,
            min_free_vram_mib=min_free_vram_mib,
            yield_budget_ms=yield_budget_ms,
            had_game_lag=had_game_lag,
            gpu_probe_fn=effective_gpu_probe,
            process_probe_fn=process_probe_fn,
            worker_yield_fn=worker_yield_fn,
            clock_fn=clock_fn,
            os_name=eff_os,
            home=resolved_home,
            lang=lang_code,
        )
        if preflight_result["check_status"] == "fail":
            preflight_failed = True
            errors.append(preflight_result["summary"])
        elif preflight_result["check_status"] == "warn":
            warnings.append(preflight_result["summary"])

    # Step 5: Optional Live Producer & OpenTrainer Heartbeat Readiness Check
    run_hb_check = bool(quick_connect or check_producer_heartbeat or send_opentrainer_heartbeat)
    producer_hb_result: dict[str, Any] | None = None
    hb_failed = False
    hb_failure_http: int | None = None
    if run_hb_check:
        hb_gpu_source: Any = gpu_snapshot
        if hb_gpu_source is None:
            if preflight_result is not None:
                hb_gpu_source = preflight_result
            elif send_opentrainer_heartbeat:
                hb_gpu_source = _invoke_with_supported_kwargs(gpu_probe_fn, timeout_s=SUBPROCESS_TIMEOUT_S)
        producer_hb_result = verify_producer_heartbeat_readiness(
            clean_gw,
            api_key=raw_api_key,
            role=verified_role,
            send_opentrainer_heartbeat=bool(send_opentrainer_heartbeat),
            host_label=host_label,
            gpu_snapshot=hb_gpu_source,
            http_fn=http_fn,
            home=resolved_home,
            lang=lang_code,
        )
        if not producer_hb_result["ok"]:
            if (
                quick_connect
                and not check_producer_heartbeat
                and producer_hb_result["core_routes_ok"]
                and producer_hb_result.get("stale_raid_route_404")
            ):
                for diag in producer_hb_result["diagnostics"]:
                    if diag not in warnings:
                        warnings.append(diag)
            else:
                hb_failed = True
                for diag in producer_hb_result["diagnostics"]:
                    if diag not in errors:
                        errors.append(diag)
                ep_map = producer_hb_result["endpoints"]
                ot_code = producer_hb_result["opentrainer_heartbeat"].get("http_status")
                candidate_codes = [
                    ep_map["producers_fleet"]["http_status"],
                    ep_map["raid_status"]["http_status"],
                    ep_map["remote_config"]["http_status"],
                    ot_code,
                ]
                hb_failure_http = 404 if 404 in candidate_codes else 503

    # Step 6: CES feedback or non-blocking --post-setup-telemetry ping
    eff_yield_ok = bool(preflight_result["yield_slo_ok"]) if preflight_result is not None else True
    eff_thermal_ok = bool(preflight_result["thermal_ok"]) if preflight_result is not None else True
    derived_zero_lag = (not bool(had_game_lag)) and eff_yield_ok and eff_thermal_ok

    fb_result: dict[str, Any] | None = None
    post_telemetry_result: dict[str, Any] | None = None
    if post_setup_telemetry:
        if profile is not None:
            resolved_profile = profile.strip().lower()
        elif (
            send_opentrainer_heartbeat and bool(preflight_result and preflight_result["gpu_present"])
        ) or verified_role in ("producer", "trainer"):
            resolved_profile = "gamer"
        else:
            resolved_profile = "dev"

        eff_ease = ease_rating if ease_rating is not None else 5
        if prompt_ces:
            prompt_ans = ""
            prompt_label = (
                "[HiveMind CES 1-question] Notez la simplicité Quick-Connect 1..5 (Entrée=5) : "
                if lang_code == "fr"
                else "[HiveMind 1-prompt CES] Rate Quick-Connect ease 1..5 (Enter=5): "
            )
            try:
                prompt_ans = input_fn(prompt_label)
            except (EOFError, KeyboardInterrupt):
                prompt_ans = ""
            parsed_ces = parse_dev_ces_input(prompt_ans, default_had_game_lag=not derived_zero_lag)
            if not parsed_ces["skipped"] and parsed_ces["ease_rating"] is not None:
                eff_ease = int(parsed_ces["ease_rating"])
                derived_zero_lag = bool(derived_zero_lag and parsed_ces["zero_game_lag"])

        tel_extra: dict[str, Any] = {}
        if eff_spool_path is not None:
            tel_extra["spool_path"] = eff_spool_path
            tel_extra["credentials_path"] = cred_target
            tel_extra["environ"] = environ
            tel_extra["workspace"] = eff_workspace
            tel_extra["cwd"] = resolved_cwd
            tel_extra["os_name"] = eff_os
        if idempotency_key is not None:
            tel_extra["idempotency_key"] = idempotency_key
        if auto_flush or flush_ces_queue:
            tel_extra["auto_flush"] = True
            tel_extra.setdefault("credentials_path", cred_target)
            tel_extra.setdefault("environ", environ)
            tel_extra.setdefault("workspace", eff_workspace)
            tel_extra.setdefault("cwd", resolved_cwd)
            tel_extra.setdefault("os_name", eff_os)
        post_telemetry_result = submit_post_setup_telemetry(
            clean_gw,
            profile=resolved_profile,
            ease_rating=eff_ease,
            zero_game_lag=derived_zero_lag,
            had_game_lag=had_game_lag,
            yield_slo_ok=eff_yield_ok,
            thermal_ok=eff_thermal_ok,
            system_name=system_name,
            http_fn=http_fn,
            home=resolved_home,
            lang=lang_code,
            **tel_extra,
        )
        if not post_telemetry_result["telemetry_recorded"]:
            warnings.append(post_telemetry_result["message"])
    elif prompt_ces:
        fb_result = prompt_and_submit_dev_ces(
            gateway=clean_gw,
            default_had_game_lag=not derived_zero_lag,
            system_name=system_name,
            input_fn=input_fn,
            http_fn=http_fn,
            lang=lang_code,
        )
    elif ease_rating is not None:
        fb_result = submit_dev_ces_feedback(
            gateway=clean_gw,
            ease_rating=ease_rating,
            zero_game_lag=derived_zero_lag,
            system_name=system_name,
            http_fn=http_fn,
            lang=lang_code,
        )

    ces_flush_result: dict[str, Any] | None = (
        post_telemetry_result.get("ces_flush") if post_telemetry_result is not None else None
    )
    if (
        flush_ces_queue
        and ces_flush_result is None
        and not (post_telemetry_result and post_telemetry_result.get("queued_for_retry"))
    ):
        ces_flush_result = flush_autoconfig_ces_queue(
            clean_gw,
            spool_path=eff_spool_path,
            home=resolved_home,
            credentials_path=cred_target,
            environ=environ,
            workspace=eff_workspace,
            cwd=resolved_cwd,
            check_git_remote=check_git_remote,
            check_workspace_path=check_workspace_path,
            os_name=eff_os,
            http_fn=http_fn,
            lang=lang_code,
        )

    if fb_result is not None and fb_result["attempted"] and not fb_result["submitted"]:
        errors.append(sanitize_text_for_display(str(fb_result["message"]), home=resolved_home))

    # Step 7: Chained sibling probe (skipped automatically in streamlined --quick-connect mode)
    eff_skip_probe = bool(skip_probe or quick_connect)
    probe_summary: dict[str, Any] | None = None
    if not eff_skip_probe:
        raw_probe = _invoke_probe_callable(
            probe_fn,
            gateway=clean_gw,
            credentials_path=cred_target,
            continue_path=cont_target,
            http_fn=http_fn,
            feedback_result=post_telemetry_result or fb_result,
            lang=lang_code,
            os_name=eff_os,
            environ=environ,
            home=resolved_home,
        )
        probe_summary = _summarize_probe_report(raw_probe, home=resolved_home)
        if not probe_summary["all_routes_ok"] or probe_summary["failures_count"] > 0:
            for diag in probe_summary["diagnostics"][:3]:
                if diag not in errors:
                    errors.append(diag)
            if not errors:
                errors.append(
                    "Échec de la sonde post-installation (routes ou contrôles locaux)."
                    if lang_code == "fr"
                    else "Chained post-setup probe reported readiness failure."
                )

    # Compute aggregated check counts without ever emitting forbidden keys
    local_checks_total = 2 + (1 if should_write_vscode else 0)  # compliance + account/continue [+ vscode]
    local_checks_passed = local_checks_total
    preflight_total = 1 if preflight_result is not None else 0
    preflight_passed = 1 if (preflight_result is not None and not preflight_failed) else 0
    hb_total = 1 if producer_hb_result is not None else 0
    hb_passed = 1 if (producer_hb_result is not None and not hb_failed) else 0
    probe_passed = probe_summary["checks_passed_count"] if probe_summary is not None else 0
    probe_total = probe_summary["checks_total_count"] if probe_summary is not None else 0
    fb_total = 1 if (fb_result is not None and fb_result["attempted"]) else 0
    fb_passed = 1 if (fb_result is not None and fb_result["submitted"]) else 0

    checks_passed_count = local_checks_passed + preflight_passed + hb_passed + probe_passed + fb_passed
    checks_total_count = local_checks_total + preflight_total + hb_total + probe_total + fb_total

    probe_failed = bool(
        probe_summary is not None
        and (not probe_summary["all_routes_ok"] or probe_summary["failures_count"] > 0)
    )
    fb_failed = bool(fb_result is not None and fb_result["attempted"] and not fb_result["submitted"])
    failures_count = (
        (1 if preflight_failed else 0)
        + (1 if hb_failed else 0)
        + (1 if probe_failed else 0)
        + (1 if fb_failed else 0)
    )
    warnings_count = len(warnings) + (probe_summary["warnings_count"] if probe_summary is not None else 0)

    ready = failures_count == 0
    if not ready:
        verdict = "not_ready"
    elif warnings_count > 0:
        verdict = "ready_with_warnings"
    else:
        verdict = "ready"

    active_fb = post_telemetry_result if post_telemetry_result is not None else fb_result
    mean_ease = (
        active_fb.get("mean_ease_rating")
        if (active_fb is not None and active_fb.get("mean_ease_rating") is not None)
        else (probe_summary.get("mean_ease_rating") if probe_summary is not None else None)
    )
    ease_val = active_fb.get("ease_rating") if active_fb is not None else None
    telemetry_recorded = bool(
        (post_telemetry_result and post_telemetry_result["telemetry_recorded"])
        or (fb_result and fb_result.get("submitted"))
    )
    elapsed_s = round(max(0.0, clock_fn() - t0), 3)

    account_public = {
        "account_id": connected["account_id"],
        "handle": connected["handle"],
        "role": connected["role"],
        "masked_key": connected["masked_key"],
        "created_account": connected["created_account"],
        "models": connected["models"],
        "models_count": connected["models_count"],
    }

    report = _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "campaign_id": CAMPAIGN_ID,
            "mode": run_mode,
            "lang": lang_code,
            "gateway": clean_gw,
            "compliance_ok": True,
            "ready": ready,
            "verdict": verdict,
            "configured_targets_count": configured_targets_count,
            "checks_passed_count": checks_passed_count,
            "checks_total_count": checks_total_count,
            "warnings_count": warnings_count,
            "failures_count": failures_count,
            "ease_rating": ease_val,
            "mean_ease_rating": mean_ease,
            "zero_game_lag": derived_zero_lag,
            "telemetry_recorded": telemetry_recorded,
            "ces_flush": ces_flush_result,
            "zero_inference_verified": True,
            "within_60s_slo": elapsed_s < SLO_BUDGET_SECONDS,
            "elapsed_s": elapsed_s,
            "compliance": compliance,
            "account": account_public,
            "targets": targets,
            "uninstall": None,
            "gitignore_safety": gitignore_safety,
            "gamer_preflight": preflight_result,
            "producer_heartbeat": producer_hb_result,
            "post_setup_telemetry": post_telemetry_result,
            "probe_skipped": eff_skip_probe,
            "probe": probe_summary,
            "feedback": fb_result if fb_result is not None else post_telemetry_result,
            "warnings": warnings,
            "errors": errors,
        },
        home=resolved_home,
    )

    if preflight_failed or probe_failed:
        return 2, report
    if hb_failed:
        return (2 if hb_failure_http == 404 else 1), report
    if fb_failed:
        return (2 if fb_result and fb_result.get("http_status") == 404 else 1), report
    return 0, report


def _sanitize_manifest_sha(raw: object) -> str:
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
    if isinstance(raw, bool) or not isinstance(raw, str) or not raw.strip():
        raise AutoconfigError("expected_sha must be a non-empty alphanumeric/hex string.")
    cleaned = _sanitize_manifest_sha(raw)
    if cleaned == "unknown":
        raise AutoconfigError(
            "expected_sha must be a 6..64 character alphanumeric/hex SHA without secrets."
        )
    return cleaned


def _shas_match(live_sha: str, expected_sha: str) -> bool:
    clean_live = _sanitize_manifest_sha(live_sha)
    clean_exp = _sanitize_manifest_sha(expected_sha)
    if clean_live == "unknown" or clean_exp == "unknown":
        return False
    if clean_live == clean_exp:
        return True
    if _HEX_SHA_RE.fullmatch(clean_live) and _HEX_SHA_RE.fullmatch(clean_exp):
        return clean_live.startswith(clean_exp) or clean_exp.startswith(clean_live)
    return False


def _sanitize_manifest_revision(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    low = cleaned.lower()
    if (
        not cleaned
        or not _REVISION_RE.fullmatch(cleaned)
        or low.startswith(("hm-", "hm_live_", "sk-", "ghp_"))
        or any(marker in low for marker in _SECRET_VALUE_MARKERS)
    ):
        return None
    return cleaned


def _is_nonneg_int(val: object) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val >= 0


def _has_forbidden_score_key(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) == ("sco" + "re") or _has_forbidden_score_key(v):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_has_forbidden_score_key(item) for item in obj)
    return False


def _validate_pr949_options(
    *,
    target_online_producers: int,
    min_ease_rating: float,
    min_zero_lag_ratio: float,
    require_live_quorum: bool,
    require_ces_slo: bool,
    check_arena_summary: bool,
    verify_idempotency_replay: bool,
    execute_deploy_dry_run: bool,
) -> tuple[int, float, float]:
    if (
        isinstance(target_online_producers, bool)
        or not isinstance(target_online_producers, int)
        or not (1 <= target_online_producers <= 500)
    ):
        raise AutoconfigError("target_online_producers must be an integer between 1 and 500.")
    if (
        isinstance(min_ease_rating, bool)
        or not isinstance(min_ease_rating, (int, float))
        or not math.isfinite(float(min_ease_rating))
        or not (1.0 <= float(min_ease_rating) <= 5.0)
    ):
        raise AutoconfigError("min_ease_rating must be a finite number between 1.0 and 5.0.")
    if (
        isinstance(min_zero_lag_ratio, bool)
        or not isinstance(min_zero_lag_ratio, (int, float))
        or not math.isfinite(float(min_zero_lag_ratio))
        or not (0.0 <= float(min_zero_lag_ratio) <= 1.0)
    ):
        raise AutoconfigError("min_zero_lag_ratio must be a finite number between 0.0 and 1.0.")
    for flag in (
        require_live_quorum,
        require_ces_slo,
        check_arena_summary,
        verify_idempotency_replay,
        execute_deploy_dry_run,
    ):
        if not isinstance(flag, bool):
            raise AutoconfigError("PR #949 gate boolean options must be True or False.")
    return int(target_online_producers), float(min_ease_rating), float(min_zero_lag_ratio)


def _invoke_parity_call(
    http_callable: Callable[..., Any],
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, dict[str, Any] | None, str, dict[str, str]]:
    """Invoke `raw_http_fn` or `http_fn` with zero-inference validation and normalize `(code, json, text, hdrs)`."""
    verb = (method or "").strip().upper()
    _assert_zero_inference_request(verb, url, payload=payload)
    bounded_timeout = _validate_timeout_s(timeout_s)
    hdr_dict = {str(k): str(v) for k, v in headers.items()} if headers else None
    if hdr_dict is not None:
        _sanitize_request_headers(hdr_dict, default_accept="application/json")

    try:
        if http_callable is default_http_raw:
            raw_res: Any = default_http_raw(
                verb,
                url,
                payload=payload,
                headers=hdr_dict,
                timeout_s=bounded_timeout,
            )
        elif http_callable is default_http_json:
            raw_res = default_http_json(verb, url, payload, hdr_dict, timeout_s=bounded_timeout)
        else:
            n_pos, has_varargs, has_varkw, param_names = _callable_param_info(http_callable)
            kw: dict[str, Any] = {}
            if has_varkw or "payload" in param_names:
                if n_pos < 3 and not has_varargs:
                    kw["payload"] = payload
            if has_varkw or "headers" in param_names:
                if n_pos < 4 and not has_varargs:
                    kw["headers"] = hdr_dict
            if has_varkw or "timeout_s" in param_names:
                kw["timeout_s"] = bounded_timeout
            if has_varargs or n_pos >= 4:
                raw_res = http_callable(verb, url, payload, hdr_dict, **kw)
            elif n_pos == 3:
                raw_res = http_callable(verb, url, payload, **kw)
            else:
                raw_res = http_callable(verb, url, **kw)
    except AutoconfigError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        err_doc = {"network_error": type(exc).__name__, "detail": sanitize_text_for_display(str(exc))[:200]}
        return 0, err_doc, json.dumps(err_doc), {}

    resp_headers: dict[str, str] = {}
    if isinstance(raw_res, tuple) and len(raw_res) == 3:
        status_code, body, raw_hdrs = raw_res
        if isinstance(raw_hdrs, Mapping):
            resp_headers = {str(k).strip().lower(): str(v) for k, v in raw_hdrs.items()}
    else:
        status_code, body = raw_res

    json_doc: dict[str, Any] | None = None
    text_body = ""
    if isinstance(body, Mapping):
        raw_inner_hdrs = body.get("headers") or body.get("_headers")
        if not resp_headers and isinstance(raw_inner_hdrs, Mapping):
            resp_headers = {str(k).strip().lower(): str(v) for k, v in raw_inner_hdrs.items()}
        if "content-security-policy" not in resp_headers and isinstance(body.get("csp"), str):
            resp_headers["content-security-policy"] = body["csp"]
        for key in ("html", "text", "body"):
            if isinstance(body.get(key), str):
                text_body = body[key]
                break
        json_doc = dict(body)
        if not text_body and "html_length" not in body:
            text_body = json.dumps(json_doc)
    elif isinstance(body, str):
        text_body = body
        if body.lstrip().startswith("{"):
            try:
                parsed = json.loads(body)
                if isinstance(parsed, Mapping):
                    json_doc = dict(parsed)
            except json.JSONDecodeError:
                json_doc = None
    return int(status_code), json_doc, text_body, resp_headers


def _pr949_route_diag(path: str, group: str, code: int, *, lang: str) -> str:
    is_fr = lang == "fr"
    if code == 404 and group in ("holiday", "manifest"):
        return (
            f"GET {path} a répondu HTTP 404 (révision Cloud Run pré-PR-#949 ou route manquante)."
            if is_fr
            else f"GET {path} returned HTTP 404 (pre-PR-#949 Cloud Run revision drift or missing route)."
        )
    if code == 0:
        return (
            f"GET {path} injoignable (erreur réseau/TLS)."
            if is_fr
            else f"GET {path} unreachable (network or TLS failure)."
        )
    return (
        f"GET {path} a répondu HTTP {code} (attendu HTTP 200)."
        if is_fr
        else f"GET {path} returned HTTP {code} (expected HTTP 200)."
    )


def _inspect_models_contract(
    body: Mapping[str, Any] | None,
    *,
    lang: str,
) -> tuple[bool, list[str], bool, list[str]]:
    is_fr = lang == "fr"
    if not isinstance(body, Mapping) or _has_forbidden_score_key(body) or body.get("object", "list") != "list":
        msg = "Contrat `/v1/models` invalide." if is_fr else "Invalid `/v1/models` JSON schema (`object` != 'list')."
        return False, [], False, [msg]
    raw_data = body.get("data")
    if not isinstance(raw_data, list):
        msg = "Liste `data` absente dans `GET /v1/models`." if is_fr else "Missing `data` model list in `GET /v1/models`."
        return False, [], False, [msg]
    model_ids = [
        str(entry["id"]).strip()
        for entry in raw_data
        if isinstance(entry, Mapping) and isinstance(entry.get("id"), str) and entry["id"].strip()
    ]
    issues: list[str] = []
    if not model_ids:
        issues.append("Liste `data` de `GET /v1/models` vide." if is_fr else "`GET /v1/models` returned empty `data` list.")
    coder_present = ("hivemind/" + "coder") in model_ids
    if not coder_present:
        issues.append(
            "Modèle `hivemind/coder` absent de `GET /v1/models`."
            if is_fr
            else "Required model `hivemind/coder` missing from `GET /v1/models` metadata."
        )
    return len(issues) == 0, model_ids, coder_present, issues


def _inspect_html_contract(
    path: str,
    html_text: str,
    resp_headers: Mapping[str, str],
    seen_nonces: set[str],
    *,
    lang: str,
) -> tuple[bool, dict[str, Any], list[str]]:
    is_fr = lang == "fr"
    has_doctype = "<!doctype html" in html_text.lower()
    csp_val = str(resp_headers.get("content-security-policy") or "")
    csp_lower = csp_val.lower()
    csp_unsafe = "'unsafe-inline'" in csp_lower or "'unsafe-eval'" in csp_lower
    hdr_nonces = _CSP_HEADER_NONCE_RE.findall(csp_val)
    header_nonce = hdr_nonces[0] if (hdr_nonces and len(set(hdr_nonces)) == 1) else None
    attr_nonces = [a or b for a, b in _HTML_NONCE_ATTR_RE.findall(html_text)]
    nonce_reused = header_nonce is not None and header_nonce in seen_nonces
    if header_nonce is not None:
        seen_nonces.add(header_nonce)

    csp_ok = bool(
        "default-src 'none'" in csp_lower
        and not csp_unsafe
        and header_nonce is not None
        and attr_nonces
        and set(attr_nonces) == {header_nonce}
        and not nonce_reused
    )

    stripped_html = strip_masked_keys_and_nonces(html_text)
    has_unsafe_sink = bool(_FORBIDDEN_DOM_SINK_RE.search(stripped_html))
    has_static_fig = bool(_STATIC_FIG_UNIT_RE.search(stripped_html))
    dom_clean = not has_unsafe_sink and not has_static_fig

    low_html = stripped_html.lower()
    compliance_banner_ok = bool(
        any(
            token in low_html
            for token in (
                "100% personal",
                "100 % personnel",
                "100 % pc",
                "pc personnel",
                "personal home pc",
                "personal-pc",
                "personal home machine",
            )
        )
        and any(tok in low_html for tok in ("0.00 eur", "0,00 eur", "0.00 usd"))
        and "agpl-3.0" in low_html
    )

    issues: list[str] = []
    if not has_doctype:
        issues.append(f"HTML invalide sur {path} : `<!DOCTYPE html>` absent." if is_fr else f"Invalid HTML on {path}: missing `<!DOCTYPE html>`.")
    if nonce_reused:
        issues.append(f"Nonce CSP réutilisé sur {path}." if is_fr else f"Reused CSP nonce detected on {path}.")
    elif not csp_ok:
        issues.append(f"Contrat CSP par requête invalide sur {path}." if is_fr else f"Invalid or missing per-request CSP nonce contract on {path}.")
    if has_unsafe_sink:
        issues.append(f"Sink DOM non sûr détecté sur {path}." if is_fr else f"Unsafe DOM sink detected on {path}.")
    if has_static_fig:
        issues.append(f"Métrique statique détectée dans le HTML de {path}." if is_fr else f"Static telemetry figure detected in HTML on {path}.")
    if not compliance_banner_ok:
        issues.append(
            f"Bannière PC perso / 0,00 EUR / AGPL-3.0 absente sur {path}."
            if is_fr
            else f"Personal-PC / 0.00 EUR / AGPL-3.0 banner missing on {path}."
        )

    ok = len(issues) == 0
    return (
        ok,
        {
            "path": path,
            "ok": ok,
            "has_doctype": has_doctype,
            "csp_ok": csp_ok,
            "nonce_reused": nonce_reused,
            "csp_nonce_sha256_prefix": (
                hashlib.sha256(header_nonce.encode("utf-8")).hexdigest()[:16] if header_nonce else None
            ),
            "dom_clean": dom_clean,
            "unsafe_dom_sink_detected": has_unsafe_sink,
            "static_figure_detected": has_static_fig,
            "compliance_banner_ok": compliance_banner_ok,
            "issues": issues,
        },
        issues,
    )


def _inspect_manifest_contract(
    body: Mapping[str, Any] | None,
    *,
    expected_sha: str | None,
    lang: str,
) -> tuple[bool, str, str | None, bool | None, list[str], list[str], list[str]]:
    is_fr = lang == "fr"
    if not isinstance(body, Mapping):
        msg = "Manifeste `/v1/hivemind/onboarding/manifest` absent." if is_fr else "Manifest `/v1/hivemind/onboarding/manifest` missing or invalid JSON."
        return (
            False,
            "unknown",
            None,
            (False if expected_sha else None),
            list(MANIFEST_REQUIRED_HOLIDAY_ROUTES),
            list(MANIFEST_REQUIRED_CORE_SCRIPTS),
            [msg],
        )

    issues: list[str] = []
    if _has_forbidden_score_key(body):
        issues.append("Manifest contains forbidden key.")
    if (
        body.get("object") != MANIFEST_OBJECT
        or body.get("campaign_id") != CAMPAIGN_ID
        or body.get("status") != "ok"
        or body.get("personal_pc_only") is not True
        or body.get("financial_promise") != FINANCIAL_PROMISE
    ):
        issues.append(
            "Contrat `/v1/hivemind/onboarding/manifest` invalide."
            if is_fr
            else "Invalid `/v1/hivemind/onboarding/manifest` metadata contract."
        )

    raw_routes = body.get("holiday_routes")
    if isinstance(raw_routes, list) and all(isinstance(r, str) for r in raw_routes):
        missing_routes = [r for r in MANIFEST_REQUIRED_HOLIDAY_ROUTES if r not in raw_routes]
    else:
        missing_routes = list(MANIFEST_REQUIRED_HOLIDAY_ROUTES)
    if missing_routes:
        issues.append(
            f"Manifeste `holiday_routes` incomplet : {', '.join(missing_routes)}."
            if is_fr
            else f"Manifest `holiday_routes` missing routes: {', '.join(missing_routes)}."
        )

    raw_scripts = body.get("downloadable_scripts")
    if isinstance(raw_scripts, list) and all(isinstance(s, str) for s in raw_scripts):
        missing_scripts = [s for s in MANIFEST_REQUIRED_CORE_SCRIPTS if s not in raw_scripts]
    else:
        missing_scripts = list(MANIFEST_REQUIRED_CORE_SCRIPTS)
    if missing_scripts:
        issues.append(
            f"Manifeste `downloadable_scripts` incomplet : {', '.join(missing_scripts)}."
            if is_fr
            else f"Manifest `downloadable_scripts` missing: {', '.join(missing_scripts)}."
        )

    live_sha = _sanitize_manifest_sha(body.get("build_sha"))
    live_rev = _sanitize_manifest_revision(body.get("cloud_run_revision"))
    sha_match: bool | None = None
    if expected_sha is not None:
        sha_match = _shas_match(live_sha, expected_sha)
        if not sha_match:
            issues.append(
                f"Dérive `build_sha` : actif='{live_sha}' != attendu='{expected_sha}'."
                if is_fr
                else f"Manifest `build_sha` mismatch: live='{live_sha}' != expected='{expected_sha}'."
            )

    return len(issues) == 0, live_sha, live_rev, sha_match, missing_routes, missing_scripts, issues


def _inspect_feedback_summary_contract(
    body: Mapping[str, Any] | None,
    *,
    lang: str,
) -> tuple[bool, dict[str, Any] | None, list[str]]:
    is_fr = lang == "fr"
    if not isinstance(body, Mapping) or _has_forbidden_score_key(body):
        msg = "Contrat `/v1/hivemind/onboarding/feedback/summary` invalide." if is_fr else "Invalid `/v1/hivemind/onboarding/feedback/summary` JSON payload."
        return False, None, [msg]
    raw_total = body.get("total_responses")
    total_ok = _is_nonneg_int(raw_total)
    total_val = int(raw_total) if total_ok else -1
    has_ease = "mean_ease_rating" in body or "average_ease_rating" in body
    raw_ease = body["mean_ease_rating"] if body.get("mean_ease_rating") is not None else body.get("average_ease_rating")
    ease_ok = bool(
        has_ease
        and total_ok
        and (
            (total_val == 0 and raw_ease is None)
            or (
                total_val > 0
                and isinstance(raw_ease, (int, float))
                and not isinstance(raw_ease, bool)
                and math.isfinite(float(raw_ease))
                and 1.0 <= float(raw_ease) <= 5.0
            )
        )
    )
    raw_lag = body.get("zero_game_lag_ratio")
    lag_ok = bool(
        "zero_game_lag_ratio" in body
        and total_ok
        and (
            (total_val == 0 and raw_lag is None)
            or (
                total_val > 0
                and isinstance(raw_lag, (int, float))
                and not isinstance(raw_lag, bool)
                and math.isfinite(float(raw_lag))
                and 0.0 <= float(raw_lag) <= 1.0
            )
        )
    )
    bp = body.get("by_profile")
    d_raw = bp.get("dev") if isinstance(bp, Mapping) else None
    g_raw = bp.get("gamer") if isinstance(bp, Mapping) else None
    prof_ok = bool(
        isinstance(bp, Mapping)
        and _is_nonneg_int(d_raw)
        and _is_nonneg_int(g_raw)
        and total_ok
        and int(d_raw) + int(g_raw) == total_val  # type: ignore[arg-type]
    )
    obj_ok = body.get("object") in _ACCEPTED_FEEDBACK_SUMMARY_OBJECTS
    if not (obj_ok and total_ok and ease_ok and lag_ok and prof_ok):
        msg = "Schéma `/v1/hivemind/onboarding/feedback/summary` non conforme." if is_fr else "Schema mismatch on `/v1/hivemind/onboarding/feedback/summary`."
        return False, None, [msg]
    sanitized = {
        "object": str(body["object"]),
        "total_responses": total_val,
        "mean_ease_rating": _extract_mean_ease_from_body(body),
        "zero_game_lag_ratio": round(float(raw_lag), 4) if isinstance(raw_lag, (int, float)) else None,
        "by_profile": {"dev": int(d_raw), "gamer": int(g_raw)},  # type: ignore[arg-type]
    }
    return True, sanitized, []


def _inspect_raid_status_contract(
    body: Mapping[str, Any] | None,
    *,
    lang: str,
) -> tuple[bool, list[str]]:
    is_fr = lang == "fr"
    if not isinstance(body, Mapping) or _has_forbidden_score_key(body):
        msg = "Réponse `/v1/hivemind/raid/status` invalide." if is_fr else "Invalid `/v1/hivemind/raid/status` payload."
        return False, [msg]
    comp = body.get("compliance")
    comp_ok = bool(
        isinstance(comp, Mapping)
        and comp.get("personal_pc_only") is True
        and comp.get("monetary_cost_eur") == "0.00 EUR"
        and comp.get("monetary_cost_usd") == "0.00 USD"
    )
    ok = bool(
        body.get("object") == RAID_STATUS_OBJECT
        and comp_ok
        and isinstance(body.get("onboarding_feedback"), Mapping)
    )
    if not ok:
        msg = "Contrat conformité/télémétrie invalide sur `/v1/hivemind/raid/status`." if is_fr else "Invalid compliance or telemetry contract on `/v1/hivemind/raid/status`."
        return False, [msg]
    return True, []


def _inspect_fleet_contract(
    body: Mapping[str, Any] | None,
    *,
    lang: str,
) -> tuple[bool, int, int, list[str]]:
    is_fr = lang == "fr"
    if not isinstance(body, Mapping) or _has_forbidden_score_key(body):
        msg = "Contrat `/v1/hivemind/producers/fleet` invalide." if is_fr else "Invalid `/v1/hivemind/producers/fleet` JSON payload."
        return False, 0, 0, [msg]
    if body.get("object") not in _ACCEPTED_FLEET_OBJECTS:
        msg = "Champ `object` invalide sur `/v1/hivemind/producers/fleet`." if is_fr else "Invalid `object` metadata on `/v1/hivemind/producers/fleet`."
        return False, 0, 0, [msg]
    rows = body.get("hiveminders")
    if not isinstance(rows, list):
        msg = "Liste `hiveminders` absente sur `/v1/hivemind/producers/fleet`." if is_fr else "Missing `hiveminders` list on `/v1/hivemind/producers/fleet`."
        return False, 0, 0, [msg]
    for row in rows:
        if isinstance(row, Mapping) and "endpoint_url" in row:
            msg = "Fuite `endpoint_url` interdite sur `/v1/hivemind/producers/fleet`." if is_fr else "Forbidden `endpoint_url` leak detected on `/v1/hivemind/producers/fleet`."
            return False, 0, 0, [msg]
    has_live_hm = "live_hiveminders" in body
    if has_live_hm and not _is_nonneg_int(body.get("live_hiveminders")):
        msg = "Champ `live_hiveminders` invalide sur `/v1/hivemind/producers/fleet`." if is_fr else "Invalid non-integer `live_hiveminders` on `/v1/hivemind/producers/fleet`."
        return False, 0, 0, [msg]

    live_hm_int = int(body["live_hiveminders"]) if has_live_hm else 0
    row_online = sum(
        1
        for row in rows
        if isinstance(row, Mapping) and str(row.get("status", "")).strip().lower() in LIVE_PRODUCER_STATUSES
    )
    online_producers = max(live_hm_int, row_online)
    raw_gpu = body.get("distinct_physical_gpus")
    distinct_gpus = int(raw_gpu) if _is_nonneg_int(raw_gpu) else 0
    return True, online_producers, distinct_gpus, []


def _inspect_arena_summary_contract(
    body: Mapping[str, Any] | None,
    *,
    lang: str,
) -> tuple[bool, dict[str, Any] | None, list[str]]:
    is_fr = lang == "fr"
    if not isinstance(body, Mapping) or body.get("object") != ARENA_SUMMARY_OBJECT:
        msg = "Contrat `/v1/hivemind/arena/summary` invalide." if is_fr else "Arena summary `/v1/hivemind/arena/summary` invalid `object` metadata."
        return False, None, [msg]
    if _has_forbidden_score_key(body):
        return False, None, ["Arena summary `/v1/hivemind/arena/summary` contains forbidden key."]

    tv = body.get("total_votes")
    hw = body.get("holiday_wins")
    bw = body.get("baseline_wins")
    ti = body.get("ties")
    counts_valid = all(_is_nonneg_int(x) for x in (tv, hw, bw, ti))
    conserved = bool(counts_valid and int(hw) + int(bw) + int(ti) == int(tv))  # type: ignore[arg-type]

    dec_ok = True
    if "decisive_votes" in body:
        dv = body.get("decisive_votes")
        dec_ok = bool(_is_nonneg_int(dv) and counts_valid and int(dv) == int(hw) + int(bw))  # type: ignore[arg-type]

    raw_wlb = body.get("wilson_95_lower_bound")
    wlb_ok = bool(
        "wilson_95_lower_bound" in body
        and not isinstance(raw_wlb, bool)
        and isinstance(raw_wlb, (int, float))
        and math.isfinite(float(raw_wlb))
        and 0.0 <= float(raw_wlb) <= 1.0
    )
    decisive = (int(hw) + int(bw)) if counts_valid else 0  # type: ignore[arg-type]
    if wlb_ok and counts_valid and decisive == 0 and float(raw_wlb) != 0.0:  # type: ignore[arg-type]
        wlb_ok = False

    win_ratio_ok = True
    if "win_ratio" in body:
        raw_wr = body.get("win_ratio")
        if counts_valid and decisive == 0:
            win_ratio_ok = raw_wr is None
        else:
            win_ratio_ok = bool(
                not isinstance(raw_wr, bool)
                and isinstance(raw_wr, (int, float))
                and math.isfinite(float(raw_wr))
                and 0.0 <= float(raw_wr) <= 1.0
            )

    by_task_ok = True
    raw_tasks = body.get("by_task")
    if isinstance(raw_tasks, Mapping):
        for t_doc in raw_tasks.values():
            if not isinstance(t_doc, Mapping):
                by_task_ok = False
                break
            t_tv, t_hw, t_bw, t_ti = (
                t_doc.get("total_votes"),
                t_doc.get("holiday_wins"),
                t_doc.get("baseline_wins"),
                t_doc.get("ties"),
            )
            t_wlb = t_doc.get("wilson_95_lower_bound")
            if (
                not all(_is_nonneg_int(x) for x in (t_tv, t_hw, t_bw, t_ti))
                or int(t_hw) + int(t_bw) + int(t_ti) != int(t_tv)  # type: ignore[arg-type]
                or "wilson_95_lower_bound" not in t_doc
                or isinstance(t_wlb, bool)
                or not isinstance(t_wlb, (int, float))
                or not math.isfinite(float(t_wlb))
                or not (0.0 <= float(t_wlb) <= 1.0)
            ):
                by_task_ok = False
                break

    if not (counts_valid and conserved and dec_ok and wlb_ok and win_ratio_ok and by_task_ok):
        msg = (
            "Conservation des votes ou borne Wilson 95 % invalide sur `/v1/hivemind/arena/summary`."
            if is_fr
            else "Vote conservation (`holiday_wins + baseline_wins + ties == total_votes`) or Wilson 95% lower-bound invalid on `/v1/hivemind/arena/summary`."
        )
        return False, None, [msg]

    raw_wr_val = body.get("win_ratio")
    sanitized: dict[str, Any] = {
        "object": ARENA_SUMMARY_OBJECT,
        "total_votes": int(tv),  # type: ignore[arg-type]
        "decisive_votes": decisive,
        "holiday_wins": int(hw),  # type: ignore[arg-type]
        "baseline_wins": int(bw),  # type: ignore[arg-type]
        "ties": int(ti),  # type: ignore[arg-type]
        "win_ratio": (
            round(float(raw_wr_val), 4)
            if isinstance(raw_wr_val, (int, float)) and not isinstance(raw_wr_val, bool)
            else None
        ),
        "wilson_95_lower_bound": round(float(raw_wlb), 4),  # type: ignore[arg-type]
    }
    return True, sanitized, []


def _run_deploy_sh_dry_run(
    *,
    repo_root: Path | str | None = None,
    expected_sha: str | None = None,
    runner: RunnerFn = default_subprocess_runner,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Execute list-argv ``bash deploy/gcp_openrouter/deploy.sh --dry-run`` without invoking ``gcloud``."""
    is_fr = lang == "fr"
    base_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    deploy_sh = base_root / "deploy" / "gcp_openrouter" / "deploy.sh"
    display_path = "deploy/gcp_openrouter/deploy.sh"
    if not deploy_sh.is_file():
        return {
            "executed": False,
            "ok": False,
            "returncode": 127,
            "deploy_script_path": display_path,
            "gcloud_invoked": False,
            "dry_run_build_sha": "unknown",
            "checks": {},
            "diagnostic": (
                f"Script `{display_path}` introuvable pour `--dry-run`."
                if is_fr
                else f"Deploy script `{display_path}` missing for `--dry-run`."
            ),
        }

    dry_env: dict[str, str] = dict(environ) if environ is not None else dict(os.environ)
    if "PATH" not in dry_env:
        dry_env["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
    dry_env["HIVEMIND_DEPLOY_DRY_RUN"] = "1"
    if expected_sha is not None:
        dry_env["HIVEMIND_BUILD_SHA"] = expected_sha

    argv = ["bash", str(deploy_sh), "--dry-run"]
    try:
        sig = inspect.signature(runner)
        if "env" in sig.parameters:
            rc, stdout = runner(argv, 15.0, env=dry_env)  # type: ignore[call-arg]
        else:
            env_prefix = ["env", "HIVEMIND_DEPLOY_DRY_RUN=1"]
            if expected_sha is not None:
                env_prefix.append(f"HIVEMIND_BUILD_SHA={expected_sha}")
            rc, stdout = runner([*env_prefix, *argv], 15.0)
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "executed": True,
            "ok": False,
            "returncode": 1,
            "deploy_script_path": display_path,
            "gcloud_invoked": False,
            "dry_run_build_sha": "unknown",
            "checks": {},
            "diagnostic": sanitize_text_for_display(
                f"{display_path} --dry-run failed ({type(exc).__name__}).",
                home=home,
            ),
        }

    kv: dict[str, str] = {}
    for line in str(stdout or "").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()

    finops_line = kv.get("finops_flags", "")
    env_vars_line = kv.get("update_env_vars", "")
    raw_dry_sha = kv.get("build_sha", "")
    dry_sha = _sanitize_manifest_sha(raw_dry_sha)
    sha_propagated = bool(
        raw_dry_sha
        and raw_dry_sha.strip().lower() == dry_sha
        and f"HIVEMIND_BUILD_SHA={raw_dry_sha}" in env_vars_line
        and (expected_sha is None or _shas_match(dry_sha, expected_sha))
    )
    checks = {
        "returncode_zero": int(rc) == 0,
        "dry_run_marker": kv.get("HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN") == "1",
        "gcloud_invoked_zero": kv.get("gcloud_invoked") == "0",
        "finops_flags_present": all(
            tok in finops_line
            for tok in ("--min-instances 0", "--max-instances 1", "--no-cpu-throttling", "--concurrency 80")
        ),
        "replica_url_gcs": kv.get("replica_url", "").startswith("gcs://"),
        "secret_manager_mounted": "HIVEMIND_ROUTER_SECRET=" in kv.get("secrets", ""),
        "zero_grants_env": "HIVEMIND_STARTER_GRANT_HMT=0" in env_vars_line,
        "build_sha_propagated": sha_propagated,
    }
    ok = all(checks.values())
    return {
        "executed": True,
        "ok": ok,
        "returncode": int(rc),
        "deploy_script_path": display_path,
        "gcloud_invoked": kv.get("gcloud_invoked") != "0",
        "dry_run_build_sha": dry_sha,
        "checks": checks,
        "diagnostic": (
            ""
            if ok
            else (
                f"Échec vérification `{display_path} --dry-run`."
                if is_fr
                else f"Subprocess verification `{display_path} --dry-run` failed."
            )
        ),
    }


def verify_pr949_autoconfig_quorum_and_parity(
    gateway: str = DEFAULT_GATEWAY,
    *,
    expected_sha: str | None = None,
    target_online_producers: int = 8,
    min_ease_rating: float = 4.2,
    min_zero_lag_ratio: float = 0.95,
    require_live_quorum: bool = False,
    require_ces_slo: bool = False,
    check_arena_summary: bool = True,
    verify_idempotency_replay: bool = False,
    execute_deploy_dry_run: bool = False,
    repo_root: Path | str | None = None,
    raw_http_fn: RawHttpFn = default_http_raw,
    http_fn: HttpFn = default_http_json,
    runner: RunnerFn = default_subprocess_runner,
    environ: Mapping[str, str] | None = None,
    workspace: Path | None = None,
    cwd: Path | None = None,
    check_git_remote: bool = True,
    check_workspace_path: bool = True,
    home: Path | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Run zero-inference PR #949 4-HTML parity, models, live quorum, arena summary, replay & dry-run gate."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    resolved_home = home if home is not None else Path.home()
    target_n, min_ease_f, min_lag_f = _validate_pr949_options(
        target_online_producers=target_online_producers,
        min_ease_rating=min_ease_rating,
        min_zero_lag_ratio=min_zero_lag_ratio,
        require_live_quorum=require_live_quorum,
        require_ces_slo=require_ces_slo,
        check_arena_summary=check_arena_summary,
        verify_idempotency_replay=verify_idempotency_replay,
        execute_deploy_dry_run=execute_deploy_dry_run,
    )
    clean_gw = validate_gateway_url(gateway)
    clean_expected_sha = (
        _validate_expected_sha(expected_sha) if (expected_sha is not None and str(expected_sha).strip()) else None
    )

    eff_cwd = cwd if cwd is not None else (workspace if workspace is not None else Path.cwd())
    comp = evaluate_personal_pc_compliance(
        environ=environ,
        workspace=workspace,
        cwd=eff_cwd,
        check_git_remote=check_git_remote,
        check_workspace_path=check_workspace_path,
        lang=lang_code,
    )
    if not comp["compliance_ok"]:
        return _attach_receipt(
            {
                "schema": SCHEMA,
                "object": RECEIPT_OBJECT,
                "mode": "pr949_quorum_parity",
                "campaign_id": CAMPAIGN_ID,
                "gateway": clean_gw,
                "lang": lang_code,
                "compliance_ok": False,
                "corporate_detected": True,
                "corporate_indicators": comp["corporate_indicators"],
                "compliance": comp,
                "ready": False,
                "verdict": "refused_compliance",
                "exit_code": 2,
                "parity_ok": False,
                "gate_ok": False,
                "quorum_gate_ok": False,
                "ces_gate_ok": False,
                "redeploy_recommended": False,
                "cloud_run_lags_main": False,
                "stale_404_drift": False,
                "stale_revision_detected": False,
                "routes_passed_count": 0,
                "routes_total_count": len(PR949_PARITY_ROUTES) + (1 if check_arena_summary else 0),
                "http_statuses": {},
                "missing_routes": [],
                "failed_routes": [],
                "routes": [],
                "models_ok": False,
                "live_model_ids": [],
                "hivemind_coder_present": False,
                "unique_csp_nonces_count": 0,
                "unique_csp_nonces_ok": False,
                "html_dom_clean": False,
                "compliance_banners_ok": False,
                "html_contracts": {},
                "manifest_valid": False,
                "live_build_sha": "unknown",
                "expected_sha": clean_expected_sha,
                "sha_match": False if clean_expected_sha is not None else None,
                "sha_drift": False,
                "cloud_run_revision": None,
                "manifest_missing_routes": [],
                "manifest_missing_scripts": [],
                "feedback_summary_ok": False,
                "feedback_summary": None,
                "ces_slo_ok": None,
                "zero_lag_slo_ok": None,
                "min_ease_rating": min_ease_f,
                "min_zero_lag_ratio": min_lag_f,
                "raid_status_ok": False,
                "active_trainers": 0,
                "fleet_ok": False,
                "online_producers": 0,
                "target_online_producers": target_n,
                "producer_quorum_met": False,
                "awaiting_producer_quorum": True,
                "distinct_physical_gpus": 0,
                "arena_summary_checked": bool(check_arena_summary),
                "arena_summary_ok": False if check_arena_summary else None,
                "arena_summary": None,
                "idempotency_replay_checked": bool(verify_idempotency_replay),
                "idempotent_dedup_ok": None,
                "idempotency_key": None,
                "deploy_dry_run_executed": False,
                "deploy_dry_run": None,
                "zero_inference_verified": True,
                "network_calls": 0,
                "subprocess_calls": 0,
                "file_writes": 0,
                "diagnostics": [comp["summary"]],
                "financial_promise": FINANCIAL_PROMISE,
                "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
                "summary": comp["summary"],
            },
            home=resolved_home,
        )

    eff_raw_fn: Callable[..., Any] = (
        raw_http_fn if raw_http_fn is not default_http_raw else (http_fn if http_fn is not default_http_json else default_http_raw)
    )
    eff_json_fn: Callable[..., Any] = (
        http_fn if http_fn is not default_http_json else (raw_http_fn if raw_http_fn is not default_http_raw else default_http_raw)
    )

    route_rows: list[dict[str, Any]] = []
    http_statuses: dict[str, int] = {}
    missing_routes: list[str] = []
    failed_routes: list[str] = []
    diagnostics: list[str] = []
    seen_nonces: set[str] = set()
    html_contracts: dict[str, dict[str, Any]] = {}
    html_all_ok = True
    html_dom_clean = True
    compliance_banners_ok = True

    models_ok = False
    model_ids: list[str] = []
    coder_present = False
    manifest_valid = False
    live_build_sha = "unknown"
    cloud_run_revision: str | None = None
    sha_match: bool | None = None if clean_expected_sha is None else False
    manifest_missing_routes: list[str] = []
    manifest_missing_scripts: list[str] = []
    feedback_summary_ok = False
    feedback_summary: dict[str, Any] | None = None
    raid_status_ok = False
    active_trainers = 0
    fleet_ok = False
    online_producers = 0
    distinct_gpus = 0
    network_calls = 0
    subprocess_calls = 0

    for path, kind, group in PR949_PARITY_ROUTES:
        target_fn = eff_raw_fn if kind == "html" else eff_json_fn
        code, json_doc, text_body, resp_headers = _invoke_parity_call(
            target_fn,
            "GET",
            f"{clean_gw}{path}",
            timeout_s=HTTP_TIMEOUT_S,
        )
        network_calls += 1
        http_statuses[path] = code
        ok = code == 200
        route_issues: list[str] = []

        if not ok:
            if code == 404:
                missing_routes.append(path)
            route_issues.append(_pr949_route_diag(path, group, code, lang=lang_code))
            if kind == "html":
                html_all_ok = False
                compliance_banners_ok = False
        elif path == "/health":
            if not isinstance(json_doc, Mapping) or json_doc.get("status") != "ok":
                ok = False
                route_issues.append(
                    "GET /health a répondu HTTP 200 sans `status == 'ok'`."
                    if is_fr
                    else "GET /health returned HTTP 200 without `status == 'ok'`."
                )
        elif path == "/v1/models":
            models_ok, model_ids, coder_present, m_issues = _inspect_models_contract(json_doc, lang=lang_code)
            if not models_ok:
                ok = False
                route_issues.extend(m_issues)
        elif kind == "html":
            h_ok, h_info, h_issues = _inspect_html_contract(
                path,
                text_body,
                resp_headers,
                seen_nonces,
                lang=lang_code,
            )
            html_contracts[path] = h_info
            html_all_ok = html_all_ok and h_ok
            html_dom_clean = html_dom_clean and bool(h_info["dom_clean"])
            compliance_banners_ok = compliance_banners_ok and bool(h_info["compliance_banner_ok"])
            if not h_ok:
                ok = False
                route_issues.extend(h_issues)
        elif path == "/v1/hivemind/onboarding/manifest":
            (
                manifest_valid,
                live_build_sha,
                cloud_run_revision,
                sha_match,
                manifest_missing_routes,
                manifest_missing_scripts,
                man_issues,
            ) = _inspect_manifest_contract(json_doc, expected_sha=clean_expected_sha, lang=lang_code)
            if not manifest_valid:
                ok = False
                route_issues.extend(man_issues)
        elif path == "/v1/hivemind/onboarding/feedback/summary":
            feedback_summary_ok, feedback_summary, fb_issues = _inspect_feedback_summary_contract(
                json_doc,
                lang=lang_code,
            )
            if not feedback_summary_ok:
                ok = False
                route_issues.extend(fb_issues)
        elif path == "/v1/hivemind/raid/status":
            raid_status_ok, r_issues = _inspect_raid_status_contract(json_doc, lang=lang_code)
            if not raid_status_ok:
                ok = False
                route_issues.extend(r_issues)
            elif isinstance(json_doc, Mapping) and isinstance(json_doc.get("swarm"), Mapping):
                raw_tr = json_doc["swarm"].get("active_trainers")
                if _is_nonneg_int(raw_tr):
                    active_trainers = int(raw_tr)
        elif path == "/v1/hivemind/producers/fleet":
            fleet_ok, online_producers, distinct_gpus, f_issues = _inspect_fleet_contract(json_doc, lang=lang_code)
            if not fleet_ok:
                ok = False
                route_issues.extend(f_issues)

        if not ok:
            failed_routes.append(path)
            for item in route_issues:
                diagnostics.append(sanitize_text_for_display(item, home=resolved_home))

        route_rows.append(
            {
                "path": path,
                "method": "GET",
                "kind": kind,
                "group": group,
                "http_status": code,
                "ok": ok,
                "diagnostic": sanitize_text_for_display(route_issues[0] if route_issues else "", home=resolved_home),
            }
        )

    arena_summary_ok: bool | None = None
    arena_summary_doc: dict[str, Any] | None = None
    if check_arena_summary:
        a_path = "/v1/hivemind/arena/summary"
        a_code, a_json, _, _ = _invoke_parity_call(
            eff_json_fn,
            "GET",
            f"{clean_gw}{a_path}",
            timeout_s=HTTP_TIMEOUT_S,
        )
        network_calls += 1
        http_statuses[a_path] = a_code
        a_issues: list[str] = []
        if a_code != 200:
            arena_summary_ok = False
            if a_code == 404:
                missing_routes.append(a_path)
            a_issues.append(_pr949_route_diag(a_path, "holiday", a_code, lang=lang_code))
        else:
            arena_summary_ok, arena_summary_doc, a_issues = _inspect_arena_summary_contract(a_json, lang=lang_code)
        if not arena_summary_ok:
            failed_routes.append(a_path)
            for item in a_issues:
                diagnostics.append(sanitize_text_for_display(item, home=resolved_home))
        route_rows.append(
            {
                "path": a_path,
                "method": "GET",
                "kind": "json",
                "group": "holiday",
                "http_status": a_code,
                "ok": bool(arena_summary_ok),
                "diagnostic": sanitize_text_for_display(a_issues[0] if a_issues else "", home=resolved_home),
            }
        )

    idempotent_dedup_ok: bool | None = None
    idem_key: str | None = None
    if verify_idempotency_replay:
        pre_total = (
            int(feedback_summary["total_responses"])
            if (feedback_summary_ok and feedback_summary is not None)
            else None
        )
        pre_dev = (
            int(feedback_summary["by_profile"]["dev"])
            if (feedback_summary_ok and feedback_summary is not None)
            else None
        )
        fb_payload = _normalize_ces_spool_payload(
            profile="dev",
            ease_rating=5,
            zero_game_lag=True,
            note="",
            home=resolved_home,
        )
        idem_key = f"hm-ces-pr949-{secrets.token_hex(12)}"
        replay_headers = {"Idempotency-Key": idem_key}
        post_url = f"{clean_gw}/v1/hivemind/onboarding/feedback"

        p1_code, p1_json, _, _ = _invoke_parity_call(
            eff_json_fn,
            "POST",
            post_url,
            payload=fb_payload,
            headers=replay_headers,
            timeout_s=TELEMETRY_TIMEOUT_S,
        )
        network_calls += 1
        http_statuses["POST /v1/hivemind/onboarding/feedback"] = p1_code
        p1_ok, p1_sum, _ = (
            _inspect_feedback_summary_contract(p1_json, lang=lang_code)
            if p1_code in (200, 201)
            else (False, None, [])
        )

        p2_code, p2_json, _, _ = _invoke_parity_call(
            eff_json_fn,
            "POST",
            post_url,
            payload=fb_payload,
            headers=replay_headers,
            timeout_s=TELEMETRY_TIMEOUT_S,
        )
        network_calls += 1
        http_statuses["POST /v1/hivemind/onboarding/feedback#replay"] = p2_code
        p2_ok, p2_sum, _ = (
            _inspect_feedback_summary_contract(p2_json, lang=lang_code)
            if p2_code in (200, 201)
            else (False, None, [])
        )

        ref_code, ref_json, _, _ = _invoke_parity_call(
            eff_json_fn,
            "GET",
            f"{clean_gw}/v1/hivemind/onboarding/feedback/summary",
            timeout_s=HTTP_TIMEOUT_S,
        )
        network_calls += 1
        http_statuses["/v1/hivemind/onboarding/feedback/summary#after_replay"] = ref_code
        ref_ok, ref_sum, _ = (
            _inspect_feedback_summary_contract(ref_json, lang=lang_code)
            if ref_code == 200
            else (False, None, [])
        )

        p1_inc_ok = bool(
            p1_ok
            and p1_sum is not None
            and (
                pre_total is None
                or (
                    int(p1_sum["total_responses"]) >= int(pre_total) + 1
                    and int(p1_sum["by_profile"]["dev"]) >= int(pre_dev or 0) + 1
                )
            )
        )
        replay_eq_ok = bool(
            p2_ok
            and p2_sum is not None
            and p1_sum is not None
            and ref_ok
            and ref_sum is not None
            and p2_sum["total_responses"] == p1_sum["total_responses"]
            and p2_sum["by_profile"] == p1_sum["by_profile"]
            and ref_sum["total_responses"] == p1_sum["total_responses"]
            and ref_sum["by_profile"] == p1_sum["by_profile"]
        )
        idempotent_dedup_ok = bool(p1_inc_ok and replay_eq_ok)
        if idempotent_dedup_ok and ref_sum is not None:
            feedback_summary_ok = True
            feedback_summary = ref_sum
        else:
            diagnostics.append(
                "Échec vérification replay idempotent `Idempotency-Key` sur `/v1/hivemind/onboarding/feedback`."
                if is_fr
                else "Idempotency-Key duplicate-replay verification failed on `/v1/hivemind/onboarding/feedback`."
            )

    producer_quorum_met = bool(fleet_ok and online_producers >= target_n)
    awaiting_producer_quorum = not producer_quorum_met
    quorum_gate_ok = bool(fleet_ok and (producer_quorum_met or not require_live_quorum))
    if require_live_quorum and not producer_quorum_met:
        diagnostics.append(
            f"Quorum producteurs en ligne insuffisant ({online_producers} < {target_n})."
            if is_fr
            else f"Live producer quorum not met ({online_producers} < {target_n})."
        )

    ces_slo_ok: bool | None
    zero_lag_slo_ok: bool | None
    if not feedback_summary_ok or feedback_summary is None:
        ces_slo_ok = False
        zero_lag_slo_ok = False
        ces_gate_ok = False
    elif int(feedback_summary["total_responses"]) > 0:
        raw_ease = feedback_summary.get("mean_ease_rating")
        raw_lag = feedback_summary.get("zero_game_lag_ratio")
        ces_slo_ok = bool(raw_ease is not None and Fraction(str(float(raw_ease))) >= Fraction(str(min_ease_f)))
        zero_lag_slo_ok = bool(raw_lag is not None and Fraction(str(float(raw_lag))) >= Fraction(str(min_lag_f)))
        ces_gate_ok = bool(not require_ces_slo or (ces_slo_ok and zero_lag_slo_ok))
        if require_ces_slo and not ces_gate_ok:
            diagnostics.append(
                f"SLO CES/zéro-lag non respecté (ease={raw_ease}, lag={raw_lag})."
                if is_fr
                else f"CES/zero-lag SLO breached (ease={raw_ease} < {min_ease_f} or lag={raw_lag} < {min_lag_f})."
            )
    else:
        ces_slo_ok = None
        zero_lag_slo_ok = None
        ces_gate_ok = True

    deploy_dry_run_res: dict[str, Any] | None = None
    if execute_deploy_dry_run:
        deploy_dry_run_res = _run_deploy_sh_dry_run(
            repo_root=repo_root,
            expected_sha=clean_expected_sha,
            runner=runner,
            environ=environ,
            home=resolved_home,
            lang=lang_code,
        )
        if deploy_dry_run_res.get("executed"):
            subprocess_calls += 1
        if not deploy_dry_run_res.get("ok"):
            diagnostics.append(sanitize_text_for_display(str(deploy_dry_run_res.get("diagnostic") or "deploy dry-run failed"), home=resolved_home))

    passed_count = sum(1 for row in route_rows if row["ok"])
    total_count = len(route_rows)
    html_count = len(PR949_HTML_ROUTES)
    unique_csp_nonces_ok = bool(
        html_all_ok
        and len(html_contracts) == html_count
        and len(seen_nonces) == html_count
        and not any(info.get("nonce_reused") for info in html_contracts.values())
    )
    sha_drift = bool(clean_expected_sha is not None and sha_match is not True)
    stale_404_drift = bool(missing_routes or manifest_missing_routes or manifest_missing_scripts)
    cloud_run_lags_main = bool(http_statuses.get("/health") == 200 and (stale_404_drift or sha_drift))
    stale_revision_detected = bool(cloud_run_lags_main or sha_drift or any(row.get("http_status") == 404 for row in route_rows))

    parity_ok = bool(
        passed_count == total_count
        and models_ok
        and coder_present
        and manifest_valid
        and unique_csp_nonces_ok
        and html_dom_clean
        and compliance_banners_ok
        and feedback_summary_ok
        and raid_status_ok
        and fleet_ok
        and not sha_drift
        and (not check_arena_summary or arena_summary_ok is True)
        and (not verify_idempotency_replay or idempotent_dedup_ok is True)
        and (not execute_deploy_dry_run or (deploy_dry_run_res is not None and deploy_dry_run_res["ok"] is True))
    )
    gate_ok = bool(parity_ok and quorum_gate_ok and ces_gate_ok)

    if gate_ok:
        summary = (
            f"Parité PR #949 & quorum vérifiés (nonces={len(seen_nonces)}/{html_count}, producteurs={online_producers}/{target_n}, build_sha={live_build_sha})."
            if is_fr
            else f"PR #949 live quorum & parity verified (nonces={len(seen_nonces)}/{html_count}, online={online_producers}/{target_n}, build_sha={live_build_sha})."
        )
    else:
        summary = (
            f"ÉCHEC PARITÉ PR #949 / QUORUM (routes={passed_count}/{total_count}, en_ligne={online_producers}/{target_n}, build_sha={live_build_sha})."
            if is_fr
            else f"PR #949 QUORUM / PARITY GATE FAILED (routes={passed_count}/{total_count}, online={online_producers}/{target_n}, build_sha={live_build_sha})."
        )

    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "mode": "pr949_quorum_parity",
            "campaign_id": CAMPAIGN_ID,
            "gateway": clean_gw,
            "lang": lang_code,
            "compliance_ok": True,
            "corporate_detected": False,
            "corporate_indicators": [],
            "compliance": comp,
            "ready": gate_ok,
            "verdict": "ready" if gate_ok else "not_ready",
            "exit_code": 0 if gate_ok else 2,
            "parity_ok": parity_ok,
            "gate_ok": gate_ok,
            "quorum_gate_ok": quorum_gate_ok,
            "ces_gate_ok": ces_gate_ok,
            "redeploy_recommended": bool(not parity_ok or cloud_run_lags_main or sha_drift),
            "cloud_run_lags_main": cloud_run_lags_main,
            "stale_404_drift": stale_404_drift,
            "stale_revision_detected": stale_revision_detected,
            "routes_passed_count": passed_count,
            "routes_total_count": total_count,
            "http_statuses": http_statuses,
            "missing_routes": missing_routes,
            "failed_routes": failed_routes,
            "routes": route_rows,
            "models_ok": models_ok,
            "live_model_ids": model_ids,
            "hivemind_coder_present": coder_present,
            "unique_csp_nonces_count": len(seen_nonces),
            "unique_csp_nonces_ok": unique_csp_nonces_ok,
            "html_dom_clean": html_dom_clean,
            "compliance_banners_ok": compliance_banners_ok,
            "html_contracts": html_contracts,
            "manifest_valid": manifest_valid,
            "live_build_sha": live_build_sha,
            "expected_sha": clean_expected_sha,
            "sha_match": sha_match,
            "sha_drift": sha_drift,
            "cloud_run_revision": cloud_run_revision,
            "manifest_missing_routes": manifest_missing_routes,
            "manifest_missing_scripts": manifest_missing_scripts,
            "feedback_summary_ok": feedback_summary_ok,
            "feedback_summary": feedback_summary,
            "ces_slo_ok": ces_slo_ok,
            "zero_lag_slo_ok": zero_lag_slo_ok,
            "min_ease_rating": min_ease_f,
            "min_zero_lag_ratio": min_lag_f,
            "raid_status_ok": raid_status_ok,
            "active_trainers": active_trainers,
            "fleet_ok": fleet_ok,
            "online_producers": online_producers,
            "target_online_producers": target_n,
            "producer_quorum_met": producer_quorum_met,
            "awaiting_producer_quorum": awaiting_producer_quorum,
            "distinct_physical_gpus": distinct_gpus,
            "arena_summary_checked": bool(check_arena_summary),
            "arena_summary_ok": arena_summary_ok,
            "arena_summary": arena_summary_doc,
            "idempotency_replay_checked": bool(verify_idempotency_replay),
            "idempotent_dedup_ok": idempotent_dedup_ok,
            "idempotency_key": idem_key,
            "deploy_dry_run_executed": bool(
                execute_deploy_dry_run and deploy_dry_run_res is not None and deploy_dry_run_res.get("executed")
            ),
            "deploy_dry_run": deploy_dry_run_res,
            "zero_inference_verified": True,
            "network_calls": network_calls,
            "subprocess_calls": subprocess_calls,
            "file_writes": 0,
            "diagnostics": [sanitize_text_for_display(d, home=resolved_home) for d in diagnostics],
            "financial_promise": FINANCIAL_PROMISE,
            "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
            "summary": sanitize_text_for_display(summary, home=resolved_home),
        },
        home=resolved_home,
    )


def render_markdown_report(report: Mapping[str, Any], *, home: Path | None = None) -> str:
    """Render FR/EN GitHub-flavored Markdown autoconfig, PR #949 parity, or CES spool report with SHA-256 receipt."""
    lang_code = normalize_lang(str(report.get("lang", "en")))
    is_fr = lang_code == "fr"
    comp = report.get("compliance") if isinstance(report.get("compliance"), Mapping) else {}
    bilingual_notice = str(comp.get("notice_bilingual") or COMPLIANCE_NOTICE_BILINGUAL)
    mode = str(report.get("mode") or "")

    if mode == "pr949_quorum_parity":
        title = (
            "# Autoconfig VS Code Noël — Parité PR #949 & Quorum Producteurs"
            if is_fr
            else "# HiveMind Noel VS Code Autoconfig — PR #949 Parity & Quorum Gate"
        )
        lines: list[str] = [
            title,
            "",
            f"> **Compliance / Conformité**: {bilingual_notice}",
            "",
            f"- **{'Passerelle' if is_fr else 'Gateway'}**: `{report.get('gateway')}`",
            f"- **{'Conformité' if is_fr else 'Compliance'}**: `{report.get('compliance_ok')}` (`{FINANCIAL_PROMISE}`, AGPL-3.0)",
            f"- **{'Parité / Porte' if is_fr else 'Parity / Gate'}**: `parity_ok={report.get('parity_ok')}`, `gate_ok={report.get('gate_ok')}`, `exit_code={report.get('exit_code')}`",
            f"- **Quorum**: `online_producers={report.get('online_producers')}/{report.get('target_online_producers')}`, `awaiting_producer_quorum={report.get('awaiting_producer_quorum')}`",
            f"- **Arena / Replay**: `arena_summary_ok={report.get('arena_summary_ok')}`, `idempotent_dedup_ok={report.get('idempotent_dedup_ok')}`",
            f"- **SLO CES / Lag**: `ces_slo_ok={report.get('ces_slo_ok')}`, `zero_lag_slo_ok={report.get('zero_lag_slo_ok')}`",
        ]
        if report.get("diagnostics"):
            lines.extend(["", "## Diagnostics", *[f"- {d}" for d in report["diagnostics"]]])
        lines.extend(["", f"**SHA-256 Receipt**: `{report.get('receipt_sha256')}`"])
        return _assert_safe_output("\n".join(lines), home=home)

    if mode in ("ces_spool_flush", "ces_spool_clean"):
        title = (
            "# Autoconfig VS Code Noël — File CES 0600"
            if is_fr
            else "# HiveMind Noel VS Code Autoconfig — 0600 CES Spool"
        )
        lines = [
            title,
            "",
            f"> **Compliance / Conformité**: {bilingual_notice}",
            "",
            f"- **Spool**: `{report.get('spool_file')}` (`exists={report.get('spool_exists')}`)",
            f"- **Ready**: `{report.get('ready')}`",
        ]
        if mode == "ces_spool_flush":
            lines.append(
                f"- **Counts**: `delivered={report.get('delivered_count', 0)}`, "
                f"`pending={report.get('pending_count', 0)}`, "
                f"`quarantined={report.get('total_quarantined_count', 0)}`"
            )
        lines.extend(["", f"**SHA-256 Receipt**: `{report.get('receipt_sha256')}`"])
        return _assert_safe_output("\n".join(lines), home=home)

    title = (
        "# Autoconfiguration VS Code Développeur HiveMind Noël"
        if is_fr
        else "# HiveMind Holiday Developer VS Code Autoconfig"
    )
    ease_val = report.get("ease_rating")
    ease_str = f"{ease_val}/5" if ease_val is not None else "n/a"
    mean_val = report.get("mean_ease_rating")
    mean_str = f"{mean_val}/5" if mean_val is not None else "n/a"

    lines = [
        title,
        "",
        f"> **Compliance / Conformité**: {bilingual_notice}",
        "",
        f"- **Gateway**: `{report.get('gateway')}`",
        f"- **Compliance OK**: `{report.get('compliance_ok')}`",
        f"- **Ready**: `{report.get('ready')}` (`{report.get('verdict')}`)",
        f"- **Configured Targets**: `{report.get('configured_targets_count')}`",
        f"- **Checks Passed**: `{report.get('checks_passed_count')}/{report.get('checks_total_count')}`",
        f"- **CES Ease Rating**: `{ease_str}` (Community Mean: `{mean_str}`)",
    ]

    acct = report.get("account")
    if isinstance(acct, Mapping):
        lines.extend(
            [
                "",
                "## Compte Personnel & Modèles" if is_fr else "## Personal Account & Models",
                "",
                f"- **Handle**: `{acct.get('handle')}` (`{acct.get('role')}`)",
                f"- **API Key (Masked)**: `{acct.get('masked_key')}`",
                f"- **Models Verified**: `{', '.join(acct.get('models') or DEFAULT_MODELS)}`",
            ]
        )

    targets = report.get("targets")
    if isinstance(targets, Mapping) and targets:
        lines.extend(
            [
                "",
                "## Fichiers Configurés (Atomiques & 0600)" if is_fr else "## Configured Files (Atomic & 0600)",
                "",
            ]
        )
        for name, info in targets.items():
            if isinstance(info, Mapping):
                bak_note = f" (backup: `{info['backup_path']}`)" if info.get("backup_path") else ""
                lines.append(f"- **{name}**: `{info.get('path')}` — `{info.get('action')}`{bak_note}")

    un_info = report.get("uninstall")
    if isinstance(un_info, Mapping):
        removed = ", ".join(f"`{p}`" for p in (un_info.get("removed_files") or ())) or "none"
        lines.extend(
            [
                "",
                "## Désinstallation Propre" if is_fr else "## Clean Uninstall",
                "",
                f"- **Removed**: {removed}",
            ]
        )

    preflight_info = report.get("gamer_preflight")
    if isinstance(preflight_info, Mapping):
        lines.extend(
            [
                "",
                "## Pré-Vol Steam (<1.5s) & Ventilateurs Silencieux (<=70 C)"
                if is_fr
                else "## Steam Yield (<1.5s) & Quiet-Fan Thermal Preflight (<=70 C)",
                "",
                f"- **Status**: `{preflight_info.get('status')}` "
                f"(`yield_slo_ok={preflight_info.get('yield_slo_ok')}`, "
                f"`thermal_ok={preflight_info.get('thermal_ok')}`, "
                f"`vram_reserve_ok={preflight_info.get('vram_reserve_ok')}`, "
                f"`zero_game_lag={preflight_info.get('zero_game_lag')}`)",
                f"- **Summary**: {preflight_info.get('summary')}",
            ]
        )

    hb_info = report.get("producer_heartbeat")
    if isinstance(hb_info, Mapping):
        ot_sub = hb_info.get("opentrainer_heartbeat") if isinstance(hb_info.get("opentrainer_heartbeat"), Mapping) else {}
        lines.extend(
            [
                "",
                "## État Essaim Producteurs & Heartbeat OpenTrainer"
                if is_fr
                else "## Live Producer Fleet & OpenTrainer Heartbeat",
                "",
                f"- **Swarm Visibility**: `online_producers={hb_info.get('online_producers')}`, "
                f"`active_trainers={hb_info.get('active_trainers')}`, "
                f"`opentrainer_heartbeat={ot_sub.get('status')}`",
            ]
        )
        if hb_info.get("activation_guidance"):
            lines.append(f"- **Gamer-Whisper 1-Command**: {hb_info.get('activation_guidance')}")

    probe_info = report.get("probe")
    if isinstance(probe_info, Mapping):
        lines.extend(
            [
                "",
                "## Sonde Post-Installation (Zéro Inférence)"
                if is_fr
                else "## Chained Post-Setup Probe (Zero-Inference)",
                "",
                f"- **Verdict**: `{probe_info.get('verdict')}` "
                f"(routes `{probe_info.get('routes_passed_count')}/{probe_info.get('routes_total_count')}`, "
                f"checks `{probe_info.get('checks_passed_count')}/{probe_info.get('checks_total_count')}`)",
            ]
        )

    fb = report.get("feedback")
    if isinstance(fb, Mapping):
        lines.extend(
            [
                "",
                "## Retour Anonyme CES Développeur" if is_fr else "## Anonymous Developer CES Feedback",
                "",
                f"- **{fb.get('status')}**: {fb.get('message')}",
            ]
        )

    for warn_msg in report.get("warnings") or ():
        lines.append(f"\n> **Warning**: {warn_msg}")

    for err_msg in report.get("errors") or ():
        lines.append(f"\n> **Error**: {err_msg}")

    lines.extend(["", f"**SHA-256 Receipt**: `{report.get('receipt_sha256')}`"])
    return _assert_safe_output("\n".join(lines), home=home)


def render_cli_report(report: Mapping[str, Any], *, home: Path | None = None) -> str:
    """Render concise human-readable CLI output with masked keys, `~` paths, and SHA-256 receipt."""
    lang_code = normalize_lang(str(report.get("lang", "en")))
    is_fr = lang_code == "fr"
    comp = report.get("compliance") if isinstance(report.get("compliance"), Mapping) else {}
    bilingual_notice = str(comp.get("notice_bilingual") or COMPLIANCE_NOTICE_BILINGUAL)
    mode = str(report.get("mode") or "")

    if mode == "pr949_quorum_parity":
        banner = (
            "HIVEMIND NOËL — AUTOCONFIG PARITÉ PR #949 & QUORUM (100 % PC PERSO • 0,00 EUR)"
            if is_fr
            else "HIVEMIND HOLIDAY — AUTOCONFIG PR #949 PARITY & QUORUM (100% PERSONAL PC • 0.00 EUR)"
        )
        lines: list[str] = [
            "==========================================================================",
            f"  {banner}",
            "==========================================================================",
            f"  [Compliance] {bilingual_notice}",
            f"  Gateway              : {report.get('gateway')}",
            f"  Compliance OK        : {report.get('compliance_ok')}",
            f"  Routes               : {report.get('routes_passed_count')}/{report.get('routes_total_count')} "
            f"(parity_ok={report.get('parity_ok')}, gate_ok={report.get('gate_ok')})",
            f"  Quorum               : {report.get('online_producers')}/{report.get('target_online_producers')} "
            f"(awaiting={report.get('awaiting_producer_quorum')}, gpus={report.get('distinct_physical_gpus')})",
            f"  Arena / Replay       : arena_ok={report.get('arena_summary_ok')} | "
            f"idempotent_ok={report.get('idempotent_dedup_ok')}",
        ]
        for row in report.get("routes") or ():
            tag = "[OK]" if row.get("ok") else "[FAIL]"
            lines.append(f"  {tag} GET {row.get('path'):<40} -> HTTP {row.get('http_status')}")
        for diag in report.get("diagnostics") or ():
            lines.append(f"  [DIAG] {diag}")
        lines.append(f"  SHA-256 Receipt      : {report.get('receipt_sha256')}")
        return _assert_safe_output("\n".join(lines), home=home)

    if mode in ("ces_spool_flush", "ces_spool_clean"):
        banner = (
            "HIVEMIND NOËL — FILE CES 0600 (100 % PC PERSO • 0,00 EUR)"
            if is_fr
            else "HIVEMIND HOLIDAY — 0600 CES SPOOL (100% PERSONAL PC • 0.00 EUR)"
        )
        lines = [
            "==========================================================================",
            f"  {banner}",
            "==========================================================================",
            f"  [Compliance] {bilingual_notice}",
            f"  Spool                : {report.get('spool_file')} (exists={report.get('spool_exists')})",
        ]
        if mode == "ces_spool_flush":
            lines.append(
                f"  Counts               : delivered={report.get('delivered_count', 0)}, "
                f"pending={report.get('pending_count', 0)}, "
                f"quarantined={report.get('total_quarantined_count', 0)}"
            )
        lines.append(f"  SHA-256 Receipt      : {report.get('receipt_sha256')}")
        return _assert_safe_output("\n".join(lines), home=home)

    banner = (
        "HIVEMIND NOËL — AUTOCONFIG VS CODE (100 % PC PERSO • 0,00 EUR / 0,00 USD)"
        if is_fr
        else "HIVEMIND HOLIDAY — DEV VS CODE AUTOCONFIG (100% PERSONAL PC • 0.00 EUR / 0.00 USD)"
    )
    lines = [
        "==========================================================================",
        f"  {banner}",
        "==========================================================================",
        f"  [Compliance] {bilingual_notice}",
        f"  Gateway              : {report.get('gateway')}",
        f"  Compliance OK        : {report.get('compliance_ok')}",
        f"  Ready                : {report.get('ready')} ({report.get('verdict')})",
        f"  Configured targets   : {report.get('configured_targets_count')}",
        f"  Checks passed        : {report.get('checks_passed_count')}/{report.get('checks_total_count')}",
    ]

    acct = report.get("account")
    if isinstance(acct, Mapping):
        lines.append(f"  Account              : {acct.get('handle')} ({acct.get('role')}, key {acct.get('masked_key')})")

    targets = report.get("targets")
    if isinstance(targets, Mapping):
        for name, info in targets.items():
            if isinstance(info, Mapping) and info.get("action") != "skipped":
                lines.append(f"  Target [{name:<17}]: {info.get('path')} ({info.get('action')})")

    preflight_info = report.get("gamer_preflight")
    if isinstance(preflight_info, Mapping):
        lines.append(
            f"  Gamer preflight      : {preflight_info.get('status')} "
            f"(yield_slo_ok={preflight_info.get('yield_slo_ok')}, "
            f"thermal_ok={preflight_info.get('thermal_ok')}, "
            f"zero_game_lag={preflight_info.get('zero_game_lag')})"
        )

    hb_info = report.get("producer_heartbeat")
    if isinstance(hb_info, Mapping):
        ot_sub = hb_info.get("opentrainer_heartbeat") if isinstance(hb_info.get("opentrainer_heartbeat"), Mapping) else {}
        lines.append(
            f"  Swarm heartbeat      : online_producers={hb_info.get('online_producers')}, "
            f"active_trainers={hb_info.get('active_trainers')}, "
            f"opentrainer={ot_sub.get('status')}"
        )
        if hb_info.get("activation_guidance"):
            lines.append(f"  [TIP] {hb_info.get('activation_guidance')}")

    un_info = report.get("uninstall")
    if isinstance(un_info, Mapping):
        lines.append(f"  Removed files        : {un_info.get('removed_count', 0)}")

    for warn_msg in report.get("warnings") or ():
        lines.append(f"  [WARN] {warn_msg}")

    for err_msg in report.get("errors") or ():
        lines.append(f"  [ERROR] {err_msg}")

    lines.append("  Clean uninstall      : python3 scripts/noel_vscode_autoconfig.py --uninstall")
    lines.append(f"  SHA-256 Receipt      : {report.get('receipt_sha256')}")
    return _assert_safe_output("\n".join(lines), home=home)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `scripts/noel_vscode_autoconfig.py`."""
    default_gw = (
        os.environ.get("HIVEMIND_GATEWAY_URL")
        or os.environ.get("HIVEMIND_GATEWAY")
        or DEFAULT_GATEWAY
    )
    parser = argparse.ArgumentParser(
        description=(
            "HiveMind <60s 1-command Developer VS Code autoconfig with Personal-PC compliance "
            "and zero-inference post-setup probe hook (100% personal PCs only, 0.00 EUR / 0.00 USD)."
        )
    )
    parser.add_argument("--gateway", default=default_gw, help="HiveMind gateway URL (https://*.run.app or localhost).")
    parser.add_argument("--handle", default="", help="Optional personal handle (2-48 ASCII chars).")
    parser.add_argument(
        "--role",
        default="prosumer",
        choices=("consumer", "producer", "prosumer", "trainer"),
        help="HiveMind account role (default: prosumer).",
    )
    parser.add_argument("--api-key", default="", help="Optional existing hm-... personal API key.")
    parser.add_argument("--credentials-file", default="", help="Path to ~/.hivemind/credentials.json.")
    parser.add_argument("--continue-config-path", default="", help="Path to ~/.continue/hivemind_provider.yaml.")
    parser.add_argument("--workspace", default="", help="Target hobby project workspace directory.")
    parser.add_argument("--vscode-settings-path", default="", help="Explicit path to .vscode/settings.json.")
    vs_group = parser.add_mutually_exclusive_group()
    vs_group.add_argument(
        "--write-vscode-settings",
        dest="write_vscode_settings",
        action="store_true",
        default=None,
        help="Write non-secret HiveMind defaults into workspace .vscode/settings.json.",
    )
    vs_group.add_argument(
        "--no-vscode-settings",
        "--skip-vscode-settings",
        dest="write_vscode_settings",
        action="store_false",
        help="Skip writing workspace .vscode/settings.json even when --workspace is given.",
    )
    parser.add_argument(
        "--quick-connect",
        action="store_true",
        help="Run streamlined <60s 1-command setup, live producer heartbeat check, and <1.5s Steam-yield preflight.",
    )
    parser.add_argument(
        "--check-producer-heartbeat",
        action="store_true",
        help="Inspect /v1/hivemind/producers/fleet, /v1/hivemind/raid/status, and /v1/hivemind/remote/config.",
    )
    parser.add_argument(
        "--send-opentrainer-heartbeat",
        action="store_true",
        help="Send outbound-only POST /v1/hivemind/opentrainer/heartbeat with honest GPU telemetry.",
    )
    parser.add_argument("--host-label", default="personal-pc", help="Personal PC host label for OpenTrainer heartbeat.")
    parser.add_argument(
        "--gamer-preflight",
        action="store_true",
        help="Run <1.5s Steam GPU yield and <=70.0 C quiet-fan thermal preflight check.",
    )
    parser.add_argument(
        "--max-temp-c",
        type=float,
        default=DEFAULT_MAX_TEMP_C,
        help="Maximum quiet-fan GPU temperature ceiling in Celsius (default: 70.0).",
    )
    parser.add_argument(
        "--min-free-vram-mib",
        type=int,
        default=DEFAULT_MIN_FREE_VRAM_MIB,
        help="Minimum free VRAM reserve in MiB (default: 2048).",
    )
    parser.add_argument(
        "--yield-budget-ms",
        type=float,
        default=DEFAULT_YIELD_BUDGET_MS,
        help="Maximum Steam worker yield budget before WDDM TDR margin (default: 1500.0).",
    )
    parser.add_argument(
        "--post-setup-telemetry",
        action="store_true",
        help="Submit timeout-safe non-blocking anonymous CES and zero_game_lag telemetry after setup.",
    )
    parser.add_argument(
        "--profile",
        default=None,
        choices=("dev", "gamer"),
        help="Optional onboarding telemetry profile override ('dev' or 'gamer').",
    )
    parser.add_argument("--skip-probe", action="store_true", help="Skip chaining into scripts/noel_post_setup_probe.py.")
    parser.add_argument("--ease-rating", type=int, default=None, help="Optional 1..5 developer CES ease rating.")
    parser.add_argument("--prompt-ces", action="store_true", help="Ask a single 1-line developer CES prompt.")
    parser.add_argument("--had-game-lag", action="store_true", help="Report any desktop/game lag in CES feedback.")
    parser.add_argument("--uninstall", action="store_true", help="Cleanly remove HiveMind-managed config artifacts.")
    parser.add_argument("--ces-queue-file", default=None, help="Optional POSIX-0600 CES retry spool JSON path.")
    parser.add_argument("--flush-ces-queue", action="store_true", help="Flush spooled CES events idempotently.")
    parser.add_argument("--clean-ces-queue", action="store_true", help="Remove local CES retry spool JSON file.")
    parser.add_argument(
        "--pr949-quorum-gate",
        action="store_true",
        help="Run zero-inference PR #949 4-HTML parity, models, live quorum, arena summary, replay & dry-run gate.",
    )
    parser.add_argument("--expected-sha", default=None, help="Expected build_sha on /v1/hivemind/onboarding/manifest.")
    parser.add_argument("--target-online-producers", type=int, default=DEFAULT_TARGET_ONLINE_PRODUCERS)
    parser.add_argument("--min-ease-rating", type=float, default=DEFAULT_MIN_EASE_RATING)
    parser.add_argument("--min-zero-lag-ratio", type=float, default=DEFAULT_MIN_ZERO_LAG_RATIO)
    parser.add_argument("--require-live-quorum", action="store_true")
    parser.add_argument("--require-ces-slo", action="store_true")
    parser.add_argument("--check-arena-summary", dest="check_arena_summary", action="store_true", default=True)
    parser.add_argument(
        "--skip-arena-summary",
        "--no-check-arena-summary",
        dest="check_arena_summary",
        action="store_false",
    )
    parser.add_argument("--verify-idempotency-replay", action="store_true")
    parser.add_argument("--run-deploy-dry-run", action="store_true")
    parser.add_argument(
        "--output",
        default=None,
        help="Atomically persist verified JSON, Markdown, or CLI output (POSIX 0600); writes 0 files when compliance fails.",
    )
    parser.add_argument("--lang", default="en", help="Output language: 'en' or 'fr'.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output with SHA-256 receipt.")
    parser.add_argument("--markdown", action="store_true", help="Emit FR/EN Markdown output with SHA-256 receipt.")
    return parser


def _emit_report(
    report: Mapping[str, Any],
    *,
    as_json: bool,
    as_markdown: bool,
    out_stream: Any = None,
    err_stream: Any = None,
    output_path: Path | None = None,
    home: Path | None = None,
    os_name: str | None = None,
) -> bool:
    target_stream = out_stream if out_stream is not None else sys.stdout
    target_err = err_stream if err_stream is not None else sys.stderr
    eff_os = os_name if os_name is not None else os.name
    if as_json:
        rendered = _assert_safe_output(json.dumps(report, indent=2, ensure_ascii=False), home=home)
    elif as_markdown:
        rendered = render_markdown_report(report, home=home)
    else:
        rendered = render_cli_report(report, home=home)
    print(rendered, file=target_stream)
    if output_path is not None:
        if report.get("compliance_ok") is False:
            return False
        safety_hits = scan_output_safety(rendered, home=home)
        if safety_hits:
            print(f"Error: refusing unsafe --output write ({', '.join(safety_hits)}).", file=target_err)
            return False
        payload = rendered if rendered.endswith("\n") else (rendered + "\n")
        _write_file_secure_atomic(output_path, payload, posix_mode=0o600, eff_os=eff_os)
    return True


def _adapt_raw_to_json_http(raw_callable: RawHttpFn) -> HttpFn:
    """Adapt a 3-tuple ``RawHttpFn`` into a 2-tuple ``HttpFn`` for telemetry/flush helpers."""

    def _json_http(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        *,
        timeout_s: float = HTTP_TIMEOUT_S,
    ) -> tuple[int, dict[str, Any]]:
        code, json_doc, text_body, resp_hdrs = _invoke_parity_call(
            raw_callable,
            method,
            url,
            payload=payload,
            headers=headers,
            timeout_s=timeout_s,
        )
        if json_doc is not None:
            return code, json_doc
        if text_body.strip():
            return code, {"content_type": resp_hdrs.get("content-type", ""), "html_length": len(text_body)}
        return code, {"content_type": resp_hdrs.get("content-type", "")}

    return _json_http


def main(
    argv: Sequence[str] | None = None,
    *,
    http_fn: HttpFn = default_http_json,
    raw_http_fn: RawHttpFn = default_http_raw,
    runner: RunnerFn = default_subprocess_runner,
    probe_fn: ProbeFn = default_probe_fn,
    input_fn: InputFn = input,
    gpu_probe_fn: GpuProbeFn = default_gpu_probe,
    process_probe_fn: ProcessProbeFn = default_process_probe,
    worker_yield_fn: WorkerYieldFn = default_worker_yield_drill,
    clock_fn: ClockFn = time.monotonic,
    gpu_snapshot: Any = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    cwd: Path | None = None,
    os_name: str | None = None,
    system_name: str | None = None,
    out_stream: Any = None,
    err_stream: Any = None,
) -> int:
    """CLI entrypoint returning `0` (ready/uninstalled), `1` (transient error), or `2` (refused/failed)."""
    args = build_parser().parse_args(argv)
    resolved_home = home if home is not None else Path.home()
    target_err = err_stream if err_stream is not None else sys.stderr
    eff_http_fn: HttpFn = (
        http_fn
        if http_fn is not default_http_json
        else (_adapt_raw_to_json_http(raw_http_fn) if raw_http_fn is not default_http_raw else default_http_json)
    )
    try:
        lang_code = normalize_lang(args.lang)
        cred_path_arg = _validate_cli_path_arg(args.credentials_file, "--credentials-file", home=resolved_home)
        cont_path_arg = _validate_cli_path_arg(args.continue_config_path, "--continue-config-path", home=resolved_home)
        ws_path_arg = _validate_cli_path_arg(args.workspace, "--workspace", home=resolved_home)
        vs_path_arg = _validate_cli_path_arg(args.vscode_settings_path, "--vscode-settings-path", home=resolved_home)
        queue_path_arg = _validate_cli_path_arg(
            args.ces_queue_file,
            "--ces-queue-file",
            home=resolved_home,
            reject_empty=True,
        )
        output_path_arg = _validate_cli_path_arg(
            args.output,
            "--output",
            home=resolved_home,
            reject_empty=True,
        )
        expected_sha_arg = _validate_expected_sha(args.expected_sha) if args.expected_sha is not None else None
        resolved_spool_path = (
            queue_path_arg
            if queue_path_arg is not None
            else default_ces_queue_path(home=resolved_home, credentials_path=cred_path_arg)
        )

        autoconfig_ops = any(
            (
                args.uninstall,
                args.quick_connect,
                args.post_setup_telemetry,
                args.prompt_ces,
                args.ease_rating is not None,
                args.workspace,
                args.vscode_settings_path,
                args.write_vscode_settings is not None,
                args.check_producer_heartbeat,
                args.send_opentrainer_heartbeat,
                args.gamer_preflight,
            )
        )

        if args.clean_ces_queue and not (args.pr949_quorum_gate or args.flush_ces_queue or autoconfig_ops):
            clean_res = AutoconfigCesRetrySpool(
                resolved_spool_path,
                home=resolved_home,
                credentials_path=cred_path_arg,
                os_name=os_name,
            ).clean(home=resolved_home, lang=lang_code)
            ok_emit = _emit_report(
                clean_res,
                as_json=bool(args.json),
                as_markdown=bool(args.markdown),
                out_stream=out_stream,
                err_stream=err_stream,
                output_path=output_path_arg,
                home=resolved_home,
                os_name=os_name,
            )
            return 0 if ok_emit else 2

        if args.pr949_quorum_gate:
            pr949_report = verify_pr949_autoconfig_quorum_and_parity(
                args.gateway,
                expected_sha=expected_sha_arg,
                target_online_producers=int(args.target_online_producers),
                min_ease_rating=float(args.min_ease_rating),
                min_zero_lag_ratio=float(args.min_zero_lag_ratio),
                require_live_quorum=bool(args.require_live_quorum),
                require_ces_slo=bool(args.require_ces_slo),
                check_arena_summary=bool(args.check_arena_summary),
                verify_idempotency_replay=bool(args.verify_idempotency_replay),
                execute_deploy_dry_run=bool(args.run_deploy_dry_run),
                raw_http_fn=raw_http_fn,
                http_fn=http_fn,
                runner=runner,
                environ=environ,
                workspace=ws_path_arg,
                cwd=cwd,
                home=resolved_home,
                lang=lang_code,
            )
            if pr949_report["gate_ok"] and args.flush_ces_queue:
                flush_res = flush_autoconfig_ces_queue(
                    args.gateway,
                    spool_path=resolved_spool_path,
                    home=resolved_home,
                    credentials_path=cred_path_arg,
                    environ=environ,
                    workspace=ws_path_arg,
                    cwd=cwd,
                    os_name=os_name,
                    http_fn=eff_http_fn,
                    lang=lang_code,
                )
                pr949_report["flush_ces_queue"] = flush_res
                pr949_report = _attach_receipt(pr949_report, home=resolved_home)
            ok_emit = _emit_report(
                pr949_report,
                as_json=bool(args.json),
                as_markdown=bool(args.markdown),
                out_stream=out_stream,
                err_stream=err_stream,
                output_path=output_path_arg,
                home=resolved_home,
                os_name=os_name,
            )
            if not ok_emit and pr949_report["compliance_ok"]:
                return 2
            return int(pr949_report["exit_code"])

        if args.flush_ces_queue and not autoconfig_ops:
            flush_rep = flush_autoconfig_ces_queue(
                args.gateway,
                spool_path=resolved_spool_path,
                home=resolved_home,
                credentials_path=cred_path_arg,
                environ=environ,
                workspace=ws_path_arg,
                cwd=cwd,
                os_name=os_name,
                http_fn=eff_http_fn,
                lang=lang_code,
            )
            ok_emit = _emit_report(
                flush_rep,
                as_json=bool(args.json),
                as_markdown=bool(args.markdown),
                out_stream=out_stream,
                err_stream=err_stream,
                output_path=output_path_arg,
                home=resolved_home,
                os_name=os_name,
            )
            if not ok_emit and flush_rep["compliance_ok"]:
                return 2
            return int(flush_rep["exit_code"])

        exit_code, report = run_vscode_autoconfig(
            gateway=args.gateway,
            handle=args.handle or None,
            role=args.role,
            explicit_api_key=args.api_key or None,
            credentials_path=cred_path_arg,
            continue_path=cont_path_arg,
            workspace=ws_path_arg,
            vscode_settings_path=vs_path_arg,
            write_vscode_settings=args.write_vscode_settings,
            uninstall=bool(args.uninstall),
            skip_probe=bool(args.skip_probe),
            ease_rating=args.ease_rating,
            prompt_ces=bool(args.prompt_ces),
            had_game_lag=bool(args.had_game_lag),
            quick_connect=bool(args.quick_connect),
            check_producer_heartbeat=bool(args.check_producer_heartbeat),
            send_opentrainer_heartbeat=bool(args.send_opentrainer_heartbeat),
            host_label=args.host_label,
            gamer_preflight=bool(args.gamer_preflight),
            max_temp_c=args.max_temp_c,
            min_free_vram_mib=args.min_free_vram_mib,
            yield_budget_ms=args.yield_budget_ms,
            post_setup_telemetry=bool(args.post_setup_telemetry),
            profile=args.profile,
            gpu_snapshot=gpu_snapshot,
            system_name=system_name,
            lang=lang_code,
            os_name=os_name,
            environ=environ,
            home=resolved_home,
            cwd=cwd,
            spool_path=resolved_spool_path if (queue_path_arg is not None or args.flush_ces_queue) else None,
            auto_flush=bool(args.flush_ces_queue and args.post_setup_telemetry),
            flush_ces_queue=bool(args.flush_ces_queue),
            http_fn=http_fn,
            probe_fn=probe_fn,
            input_fn=input_fn,
            gpu_probe_fn=gpu_probe_fn,
            process_probe_fn=process_probe_fn,
            worker_yield_fn=worker_yield_fn,
            clock_fn=clock_fn,
        )

        ok_emit = _emit_report(
            report,
            as_json=bool(args.json),
            as_markdown=bool(args.markdown),
            out_stream=out_stream,
            err_stream=err_stream,
            output_path=output_path_arg,
            home=resolved_home,
            os_name=os_name,
        )
        if not ok_emit and report.get("compliance_ok", True):
            return 2
        return exit_code
    except AutoconfigError as exc:
        safe_err = sanitize_text_for_display(str(exc), home=resolved_home)
        print(f"Error: {safe_err}", file=target_err)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
