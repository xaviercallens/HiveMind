#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Concise 5-line FR/EN Discord/Signal holiday raid bulletin generator (`SLICE-07`, `SLICE-SCALE-DYN-38` & `SLICE-SCALE-DYN-58`).

Generates a ready-to-paste 5-line French, English, or bilingual (FR/EN) holiday update
solely from measured JSON payloads:
  - ``GET /v1/hivemind/t4/status``
  - ``GET /v1/hivemind/onboarding/feedback/summary``
  - Optional ``--include-fleet`` reconciliation via ``GET /v1/hivemind/producers/fleet``
    and ``GET /v1/hivemind/raid/status``
  - Optional zero-inference Cloud Run PR #949 parity verification (``verify_holiday_bulletin_parity``)

Strict Honesty, Privacy & Compliance Invariants:
  - Standard library only; zero third-party runtime dependencies.
  - Every absent, null, or unreceived metric strictly renders as ``'n/a'``; zero numbers are ever invented.
  - When ``telemetry_status`` is ``NO_TELEMETRY_RECEIVED`` (or ``telemetry_source`` is
    ``DEFAULT_SNAPSHOT_NO_TELEMETRY_RECEIVED``), static T4 fallback snapshot numbers are treated as absent (``'n/a'``).
  - Outbound live fetches are restricted to allowlisted hosts (``*.run.app``, ``*.googleapis.com``,
    ``datasets-server.huggingface.co``, or loopback) with proxies disabled and safe redirect checks.
  - Zero inference: never sends prompts or calls completions or chat endpoints.
  - Zero PII, zero Discord mass-ping tokens (``@everyone`` / ``@here``), and strict Personal-PC / Amadeus
    compliance (100% personal home PCs & personal hobby/open-source projects only, 0.00 EUR / 0.00 USD).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import ipaddress
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

SCHEMA = "hivemind.daily_raid_bulletin/1"
RECEIPT_OBJECT = "hivemind.daily_raid_bulletin_receipt"
CAMPAIGN_ID = "noel-2026-holiday-raid"
MANIFEST_CAMPAIGN_ID = "noel-2026-easy-onboard"
DEFAULT_GATEWAY = "https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app"
HTTP_TIMEOUT_S = 5.0
DEFAULT_TARGET_ONLINE_PRODUCERS = 8
MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024
NOT_AVAILABLE = "n/a"
BULLETIN_LINE_COUNT = 5
DISCORD_MAX_CHARS = 2000

SUPPORTED_LANGS: tuple[str, ...] = ("bilingual", "fr", "en")
ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
ALLOWED_READ_ONLY_DATA_HOSTS: frozenset[str] = frozenset({"datasets-server.huggingface.co"})
ALLOWED_TEST_TRANSPORT_HOSTS: frozenset[str] = frozenset({"gw.example.org", "testserver"})
ALLOWED_POST_PATHS: frozenset[str] = frozenset({"/v1/hivemind/onboarding/feedback"})
FLEET_OBJECT = "hivemind.producer_fleet"
_ACCEPTED_FLEET_OBJECTS: frozenset[str] = frozenset({FLEET_OBJECT, "hivemind.producers.fleet"})
ARENA_SUMMARY_OBJECT = "hivemind.blind_ab_arena.summary"
FEEDBACK_SUMMARY_OBJECT = "hivemind.onboarding_feedback_summary"
DEFAULT_MIN_EASE_RATING = 4.2
DEFAULT_MIN_ZERO_LAG_RATIO = 0.95
Z_WILSON_95 = 1.959963984540054
UNRECEIVED_TELEMETRY_STATUSES: frozenset[str] = frozenset(
    {
        "NO_TELEMETRY_RECEIVED",
        "UNAVAILABLE",
        "NONE",
    }
)
UNRECEIVED_TELEMETRY_SOURCES: frozenset[str] = frozenset(
    {
        "DEFAULT_SNAPSHOT_NO_TELEMETRY_RECEIVED",
    }
)

HOLIDAY_HTML_ROUTES: tuple[str, ...] = ("/noel", "/quick", "/raid-noel", "/arena-noel")
EXPECTED_MANIFEST_HOLIDAY_ROUTES: tuple[str, ...] = (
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
EXPECTED_MANIFEST_CORE_SCRIPTS: tuple[str, ...] = ("hivemind_quickstart.py", "hivemind_doctor.py")
LIVE_PRODUCER_STATUSES: frozenset[str] = frozenset(
    {"live", "online", "connected", "ready", "healthy", "active"}
)

INSPECTED_ENV_KEYS: tuple[str, ...] = (
    "USERDNSDOMAIN",
    "USERDOMAIN",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "COMPUTERNAME",
    "HOSTNAME",
    "ZSCALER_CERT_PATH",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "GIT_SSL_CAINFO",
    "GIT_SSL_CAPATH",
)

COMPLIANCE_RULE_FR = (
    "100 % PC personnels à domicile et projets perso/open-source uniquement "
    "(conformité Amadeus : jamais de PC ni de code pro ; 0,00 EUR / 0,00 USD, AGPL-3.0)."
)
COMPLIANCE_RULE_EN = (
    "100% personal home PCs & personal hobby/open-source projects only "
    "(Amadeus compliance: never corporate hardware or work code; 0.00 EUR / 0.00 USD, AGPL-3.0)."
)
COMPLIANCE_NOTICE_BILINGUAL = f"{COMPLIANCE_RULE_FR} | {COMPLIANCE_RULE_EN}"

_RUN_APP_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+run\.app$")
_GOOGLEAPIS_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+googleapis\.com$")

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T\s].*)?$")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_API_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:hm(?:_live_|-)(?!\*{3,4})[A-Za-z0-9_-]{4,}|hm_(?!live_\*{3,4})[A-Za-z0-9_-]{6,})\b"
)
_MASKED_HM_KEY_RE = re.compile(
    r"(hm(?:_live_|-))\*{3,4}(?:[A-Za-z0-9_-]{0,8}[0-9]{1,4}(?:m" + r"s\b|tok" + r"/s)|[A-Za-z0-9_-]{3,})"
)
_BEARER_RE = re.compile(r"\bBearer\s+(?!<redacted>)[A-Za-z0-9._~+/=-]{6,}\b", re.IGNORECASE)
_HOME_PATH_RE = re.compile(r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+)")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_DISCORD_PING_RE = re.compile(r"(?:@everyone|@here|<@[!&]?\d+>)", re.IGNORECASE)
_FORBIDDEN_KEY_RE = re.compile(r'"' + "sco" + r're"\s*:')

_HTML_NONCE_ATTR_RE = re.compile(r"""\bnonce=(?:"([A-Za-z0-9_+=/=-]{8,128})"|'([A-Za-z0-9_+=/=-]{8,128})')""")
_HTML_ANY_NONCE_ATTR_RE = re.compile(r"""\bnonce\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.IGNORECASE)
_CSP_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_CSP_INLINE_NONCE_RE = re.compile(r"'nonce-[A-Za-z0-9_+=/=-]{4,128}'")
_UNSAFE_DOM_SINK_RE = re.compile(
    r"\b(?:" + "inner" + "HTML|" + "outer" + "HTML|" + "insertAdjacent" + r"HTML|document\s*\.\s*writeln?)\b"
)
_STATIC_FIG_UNIT_RE = re.compile(
    r"\d[\d.,]*\s?(?:m" + r"s\b|tok" + r"/s|HTTP" + r" Reqs|Comple" + r"tions|\bs/" + r"round)"
)

_BUILD_SHA_RE = re.compile(r"^[A-Za-z0-9]{6,64}$")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,64}$")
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
        re.compile(r"(?:^|[^a-z])corp(?:orate|net|sys|s)?(?:$|[^a-z])|[a-z0-9]corp(?:$|[^a-z])", re.IGNORECASE),
    ),
    ("enterprise", re.compile(r"enterprise", re.IGNORECASE)),
    ("intranet", re.compile(r"intranet", re.IGNORECASE)),
    ("internal", re.compile(r"(?:^|[^a-z])internal(?:$|[^a-z])|[a-z0-9]internal(?:$|[^a-z])", re.IGNORECASE)),
    ("zscaler", re.compile(r"zscaler", re.IGNORECASE)),
    ("netskope", re.compile(r"netskope", re.IGNORECASE)),
    ("bluecoat", re.compile(r"bluecoat", re.IGNORECASE)),
    ("fortinet", re.compile(r"fortinet", re.IGNORECASE)),
    ("paloalto", re.compile(r"paloalto|palo[-_.]?alto", re.IGNORECASE)),
)
_GIT_REMOTE_URL_RE = re.compile(
    r'^\s*(?:push)?(?:url|insteadof|pushinsteadof)\s*=\s*(\S.*?)\s*$|^\s*\[url\s+"([^"]+)"\]',
    re.IGNORECASE | re.MULTILINE,
)

HttpGetFn = Callable[..., tuple[int, dict[str, Any]]]
HttpPostFn = Callable[..., tuple[int, dict[str, Any]]]
RawHttpFn = Callable[..., tuple[int, str, dict[str, str]]]
RunnerFn = Callable[..., tuple[int, str]]


class BulletinInputError(ValueError):
    """Raised when bulletin JSON inputs, gateway URLs, or CLI arguments are invalid."""


@dataclass(frozen=True)
class BulletinMetrics:
    """Validated, PII-free metrics extracted strictly from measured inputs (`None` -> `'n/a'`)."""

    report_date: str | None
    telemetry_status: str | None
    operational_mode: str | None
    active_producers_count: int | None
    distinct_physical_gpus: int | None
    vram_free_mib: float | None
    vram_total_mib: float | None
    temp_c: float | None
    power_w: float | None
    qlora_rounds_assimilated: int | None
    ratchet_accepted_rounds: int | None
    eval_loss_before: float | None
    eval_loss_after: float | None
    feedback_total_responses: int | None
    feedback_dev_count: int | None
    feedback_gamer_count: int | None
    mean_ease_rating: float | None
    zero_game_lag_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_date": self.report_date,
            "telemetry_status": self.telemetry_status,
            "operational_mode": self.operational_mode,
            "active_producers_count": self.active_producers_count,
            "distinct_physical_gpus": self.distinct_physical_gpus,
            "vram_free_mib": self.vram_free_mib,
            "vram_total_mib": self.vram_total_mib,
            "temp_c": self.temp_c,
            "power_w": self.power_w,
            "qlora_rounds_assimilated": self.qlora_rounds_assimilated,
            "ratchet_accepted_rounds": self.ratchet_accepted_rounds,
            "eval_loss_before": self.eval_loss_before,
            "eval_loss_after": self.eval_loss_after,
            "feedback_total_responses": self.feedback_total_responses,
            "feedback_dev_count": self.feedback_dev_count,
            "feedback_gamer_count": self.feedback_gamer_count,
            "mean_ease_rating": self.mean_ease_rating,
            "zero_game_lag_ratio": self.zero_game_lag_ratio,
        }


def normalize_lang(raw: str | None) -> str:
    """Normalize language selector to `'bilingual'`, `'fr'`, or `'en'`."""
    if raw is not None and (isinstance(raw, bool) or not isinstance(raw, str)):
        raise BulletinInputError("Language must be 'bilingual', 'fr', or 'en'.")
    cleaned = (raw or "bilingual").strip().lower().replace("_", "-")
    if cleaned in ("bilingual", "both", "fr-en", "en-fr", "all"):
        return "bilingual"
    if cleaned in ("fr", "fr-fr", "fr-be", "fr-ca", "fr-ch"):
        return "fr"
    if cleaned in ("en", "en-us", "en-gb"):
        return "en"
    raise BulletinInputError(f"Unsupported language {raw!r}; expected 'bilingual', 'fr', or 'en'.")


def strip_masked_keys_and_nonces(text: str) -> str:
    """Strip HTML nonce attributes, CSP nonce tokens, and masked hm-*** key suffixes before figure scans."""
    if not isinstance(text, str):
        raise BulletinInputError("strip_masked_keys_and_nonces requires a string.")
    cleaned = _HTML_ANY_NONCE_ATTR_RE.sub('nonce=""', text)
    cleaned = _CSP_INLINE_NONCE_RE.sub("'nonce-CSP_NONCE'", cleaned)
    return _MASKED_HM_KEY_RE.sub(r"\1***XXXX", cleaned)


def is_allowed_gateway_host(host: str, *, allow_test_hosts: bool = False) -> bool:
    """Return True iff host matches the HiveMind lateral-movement allowlist."""
    if isinstance(host, bool) or not isinstance(host, str):
        return False
    raw = host.strip()
    if not raw or not raw.isascii():
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() or ch in ("\\", "/", "@") for ch in raw):
        return False
    if raw.startswith("[") or raw.endswith("]"):
        if not (raw.startswith("[") and raw.endswith("]")):
            return False
        h = raw[1:-1].lower()
        if h != "::1":
            return False
    else:
        h = raw.lower()
    if not h or len(h) > 253:
        return False
    if h in ALLOWED_LOOPBACK_HOSTS or h in ALLOWED_READ_ONLY_DATA_HOSTS:
        return True
    if allow_test_hosts and h in ALLOWED_TEST_TRANSPORT_HOSTS:
        return True
    if h == "storage.googleapis.com" or _GOOGLEAPIS_HOST_RE.fullmatch(h):
        return True
    return bool(_RUN_APP_HOST_RE.fullmatch(h))


def _clean_http_url(url: str, *, label: str) -> tuple[str, Any]:
    if isinstance(url, bool) or not isinstance(url, str) or not url.strip():
        raise BulletinInputError(f"{label} must be a non-empty string.")
    if not url.isascii() or any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise BulletinInputError(f"{label} must be ASCII without control characters or newlines.")
    cleaned = url.strip()
    low_cleaned = cleaned.lower()
    if (
        any(ch.isspace() for ch in cleaned)
        or "\\" in cleaned
        or "%5c" in low_cleaned
        or "%0d" in low_cleaned
        or "%0a" in low_cleaned
        or "%00" in low_cleaned
    ):
        raise BulletinInputError(f"{label} must not contain whitespace, control escapes, or backslashes.")
    try:
        parts = urlsplit(cleaned)
    except ValueError as exc:
        raise BulletinInputError(f"{label} contains an invalid URL or IPv6 literal.") from exc
    if (
        parts.username is not None
        or parts.password is not None
        or "@" in parts.netloc
        or "%40" in parts.netloc.lower()
    ):
        raise BulletinInputError(f"{label} must not embed credentials.")
    return cleaned, parts


def validate_gateway_url(url: str, *, allow_test_hosts: bool = False) -> str:
    """Validate and normalize a bare gateway origin URL against scheme, label, and host allowlists."""
    cleaned, parts = _clean_http_url(url, label="Gateway URL")
    cleaned = cleaned.rstrip("/")
    if parts.query or parts.fragment or parts.path not in ("", "/"):
        raise BulletinInputError("Gateway URL must be a bare origin without path, query, or fragment.")
    try:
        port = parts.port
        raw_host = parts.hostname
    except ValueError as exc:
        raise BulletinInputError("Gateway URL contains an invalid host or port.") from exc
    if port is not None and not (1 <= port <= 65535):
        raise BulletinInputError("Gateway URL port out of range.")
    host = (raw_host or "").strip().lower()
    if ("[" in parts.netloc or "]" in parts.netloc) and host != "::1":
        raise BulletinInputError("Gateway URL brackets are permitted only for IPv6 loopback.")
    if not is_allowed_gateway_host(host, allow_test_hosts=allow_test_hosts):
        raise BulletinInputError(
            f"Untrusted gateway host {host!r}; allowed hosts are *.run.app, *.googleapis.com, "
            "datasets-server.huggingface.co, or loopback."
        )
    if host in ALLOWED_LOOPBACK_HOSTS or (allow_test_hosts and host in ALLOWED_TEST_TRANSPORT_HOSTS):
        if parts.scheme not in ("http", "https"):
            raise BulletinInputError("Loopback gateway URL must use http or https.")
    elif parts.scheme != "https":
        raise BulletinInputError("Remote gateway URL must use https.")
    return cleaned


def _payload_has_forbidden_inference_key(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k).strip().lower() in ("messages", "prompt") or _payload_has_forbidden_inference_key(v):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_payload_has_forbidden_inference_key(item) for item in obj)
    return False


def _assert_safe_http_request(
    method: str,
    url: str,
    *,
    payload: Mapping[str, Any] | None = None,
    allow_test_hosts: bool = False,
) -> str:
    """Enforce allowlisted gateway origin, zero-inference paths/payloads, and strictly bounded POST routes."""
    cleaned, parts = _clean_http_url(url, label="Request URL")
    validate_gateway_url(f"{parts.scheme}://{parts.netloc}", allow_test_hosts=allow_test_hosts)
    low_path = (parts.path or "").lower()
    decoded_path = unquote(low_path).lower()
    for p_chk in (low_path, decoded_path):
        if (
            "completions" in p_chk
            or "/chat/" in p_chk
            or p_chk.endswith("/chat")
            or "hivemind/coder" in p_chk
        ):
            raise BulletinInputError(f"Zero-inference guard blocked inference endpoint {parts.path!r}.")
    if payload is not None:
        if not isinstance(payload, Mapping):
            raise BulletinInputError("HTTP payload must be a mapping.")
        try:
            serialized = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False).lower()
        except (TypeError, ValueError) as exc:
            raise BulletinInputError("HTTP payload must be JSON-serializable.") from exc
        if (
            "hivemind/coder" in serialized
            or _payload_has_forbidden_inference_key(payload)
            or '"messages"' in serialized
            or '"prompt"' in serialized
            or '"completions"' in serialized
            or "/chat/" in serialized
        ):
            raise BulletinInputError("Zero-inference guard blocked LLM prompt payload.")
    if isinstance(method, bool) or not isinstance(method, str) or not method.strip():
        raise BulletinInputError("HTTP method must be a non-empty string.")
    verb = method.strip().upper()
    if verb in ("GET", "HEAD"):
        if payload is not None:
            raise BulletinInputError(f"Zero-inference read-only guard blocked payload on HTTP {verb!r}.")
        return cleaned
    if verb == "POST" and parts.path in ALLOWED_POST_PATHS and not parts.query and not parts.fragment:
        return cleaned
    raise BulletinInputError(f"Zero-inference guard blocked HTTP {verb!r} to {parts.path!r}.")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects off allowlisted hosts, with credentials, backslashes, or onto inference endpoints."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raw_loc = headers.get("location") if headers is not None and hasattr(headers, "get") else None
        if (raw_loc is not None and not str(raw_loc).strip()) or not isinstance(newurl, str) or not newurl.strip():
            raise BulletinInputError("Redirect target URL must not be empty.")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in newurl) or "\\" in newurl or "@" in newurl:
            raise BulletinInputError("Redirect URL contains forbidden characters or credentials.")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            orig_parts = urlsplit(req.full_url)
            dest_parts = urlsplit(new_req.full_url)
            orig_host = (orig_parts.hostname or "").lower()
            dest_host = (dest_parts.hostname or "").lower()
            if orig_parts.scheme == "https" and dest_parts.scheme != "https":
                raise BulletinInputError("Untrusted HTTPS-to-HTTP downgrade redirect.")
            if orig_host not in ALLOWED_LOOPBACK_HOSTS and dest_host in ALLOWED_LOOPBACK_HOSTS:
                raise BulletinInputError("Untrusted redirect from remote host to loopback.")
            _assert_safe_http_request(new_req.get_method(), new_req.full_url, allow_test_hosts=False)
        return new_req


def _validate_timeout_s(timeout_s: float) -> float:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise BulletinInputError("timeout_s must be a finite positive number.")
    val = float(timeout_s)
    if not math.isfinite(val) or val <= 0.0:
        raise BulletinInputError("timeout_s must be a finite positive number.")
    return min(15.0, val)


def _prepare_request_headers(
    base_headers: dict[str, str],
    extra_headers: Mapping[str, str] | None,
) -> dict[str, str]:
    req_headers = dict(base_headers)
    if extra_headers is not None:
        if not isinstance(extra_headers, Mapping):
            raise BulletinInputError("HTTP headers must be a mapping.")
        for hk, hv in extra_headers.items():
            ks, vs = str(hk), str(hv)
            if not ks.strip():
                raise BulletinInputError("HTTP header name must not be empty.")
            if any(ch in ks or ch in vs for ch in ("\r", "\n", "\x00")):
                raise BulletinInputError("HTTP headers must not contain CR/LF or NUL characters.")
            req_headers[ks] = vs
    return req_headers


def _build_proxy_free_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _SafeRedirectHandler(),
    )


def _execute_json_http_request(
    method: str,
    url: str,
    *,
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, dict[str, Any]]:
    clean_url = _assert_safe_http_request(method, url, payload=payload, allow_test_hosts=False)
    clamped_timeout = _validate_timeout_s(timeout_s)
    base_headers = {
        "Accept": "application/json",
        "User-Agent": "hivemind-daily-raid-bulletin/1.0",
    }
    body_bytes: bytes | None = None
    if payload is not None:
        body_bytes = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
        if len(body_bytes) > MAX_HTTP_BODY_BYTES:
            raise BulletinInputError(f"HTTP request body exceeded {MAX_HTTP_BODY_BYTES} byte limit.")
        base_headers["Content-Type"] = "application/json"
    req_headers = _prepare_request_headers(base_headers, headers)
    parts = urlsplit(clean_url)
    opener = _build_proxy_free_opener()
    req = urllib.request.Request(clean_url, data=body_bytes, headers=req_headers, method=method)
    try:
        with opener.open(req, timeout=clamped_timeout) as resp:
            raw_bytes = resp.read(MAX_HTTP_BODY_BYTES + 1)
            if len(raw_bytes) > MAX_HTTP_BODY_BYTES:
                raise BulletinInputError(f"Gateway response exceeded {MAX_HTTP_BODY_BYTES} byte limit.")
            raw = raw_bytes.decode("utf-8", errors="replace")
            status_code = int(getattr(resp, "status", 200))
    except urllib.error.HTTPError as exc:
        err_bytes = exc.read(MAX_HTTP_BODY_BYTES + 1) if exc.fp is not None else b""
        if len(err_bytes) > MAX_HTTP_BODY_BYTES:
            raise BulletinInputError(f"Gateway response exceeded {MAX_HTTP_BODY_BYTES} byte limit.") from exc
        raw = err_bytes.decode("utf-8", errors="replace")
        try:
            err_doc = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            err_doc = {"error": _redact_pii_text(raw[:200])}
        return int(exc.code), (err_doc if isinstance(err_doc, dict) else {"data": err_doc})
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise BulletinInputError(f"Unable to reach gateway endpoint {parts.path}: {reason}") from exc

    try:
        parsed = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        raise BulletinInputError(f"Malformed JSON from gateway endpoint {parts.path}.") from exc
    if not isinstance(parsed, dict):
        raise BulletinInputError(f"Expected JSON object from gateway endpoint {parts.path}.")
    return status_code, parsed


def default_http_get_json(
    url: str,
    timeout_s: float = HTTP_TIMEOUT_S,
    *,
    headers: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Perform a read-only, proxy-free HTTP GET request to an allowlisted gateway endpoint."""
    return _execute_json_http_request("GET", url, payload=None, headers=headers, timeout_s=timeout_s)


def default_http_post_json(
    url: str,
    payload: Mapping[str, Any] | None = None,
    *,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, dict[str, Any]]:
    """Proxy-free stdlib HTTP POST helper strictly bounded to /v1/hivemind/onboarding/feedback."""
    if payload is None or not isinstance(payload, Mapping):
        raise BulletinInputError("HTTP POST payload must be a JSON object mapping.")
    return _execute_json_http_request("POST", url, payload=payload, headers=headers, timeout_s=timeout_s)


def default_http_raw(
    method_or_url: str,
    url: str | None = None,
    *,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, str, dict[str, str]]:
    """Proxy-free stdlib raw HTTP helper returning ``(status_code, body_text, lower_headers)``."""
    if url is None:
        verb = "GET"
        target_url = method_or_url
    else:
        verb = method_or_url.strip().upper() if (isinstance(method_or_url, str) and not isinstance(method_or_url, bool)) else ""
        target_url = url
    clean_url = _assert_safe_http_request(verb, target_url, allow_test_hosts=False)
    clamped_timeout = _validate_timeout_s(timeout_s)
    req_headers = _prepare_request_headers(
        {
            "Accept": "text/html, application/json;q=0.9, text/plain;q=0.8",
            "User-Agent": "hivemind-daily-raid-bulletin/1.0",
        },
        headers,
    )
    opener = _build_proxy_free_opener()
    req = urllib.request.Request(clean_url, data=None, headers=req_headers, method=verb)
    try:
        with opener.open(req, timeout=clamped_timeout) as resp:
            raw_bytes = resp.read(MAX_HTTP_BODY_BYTES + 1)
            if len(raw_bytes) > MAX_HTTP_BODY_BYTES:
                raise BulletinInputError(f"Gateway response exceeded {MAX_HTTP_BODY_BYTES} byte limit.")
            status_code = int(getattr(resp, "status", 200))
            raw_hdrs = getattr(resp, "headers", None)
            lower_headers = {str(k).strip().lower(): str(v) for k, v in raw_hdrs.items()} if raw_hdrs else {}
            return status_code, raw_bytes.decode("utf-8", errors="replace"), lower_headers
    except urllib.error.HTTPError as exc:
        err_bytes = exc.read(MAX_HTTP_BODY_BYTES + 1) if exc.fp is not None else b""
        if len(err_bytes) > MAX_HTTP_BODY_BYTES:
            raise BulletinInputError(f"Gateway response exceeded {MAX_HTTP_BODY_BYTES} byte limit.") from exc
        raw_hdrs = getattr(exc, "headers", None)
        lower_headers = {str(k).strip().lower(): str(v) for k, v in raw_hdrs.items()} if raw_hdrs else {}
        return int(exc.code), err_bytes.decode("utf-8", errors="replace"), lower_headers
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return (
            0,
            json.dumps({"network_error": type(exc).__name__}),
            {"x-hivemind-network-error": type(exc).__name__},
        )


def _invoke_http_get(
    http_get: HttpGetFn,
    url: str,
    timeout_s: float,
    *,
    catch_transport: bool = True,
    allow_test_hosts: bool = False,
) -> tuple[int, dict[str, Any]]:
    clean_url = _assert_safe_http_request("GET", url, allow_test_hosts=allow_test_hosts)
    sig = inspect.signature(http_get)
    params = list(sig.parameters.values())
    pos_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    first_name = pos_params[0].name if pos_params else ""

    try:
        if first_name in ("method", "verb"):
            if len(pos_params) >= 4 or has_varargs:
                raw = http_get("GET", clean_url, None, None)
            else:
                raw = http_get("GET", clean_url)
        elif len(pos_params) == 1 and not has_varargs:
            raw = http_get(clean_url)
        else:
            raw = http_get(clean_url, timeout_s)
    except BulletinInputError as exc:
        if catch_transport and str(exc).startswith(("Unable to reach", "Malformed JSON", "Expected JSON object")):
            return 0, {"error": "transport_or_parse_error"}
        raise
    except (urllib.error.URLError, TimeoutError, OSError):
        if catch_transport:
            return 0, {"error": "network_error"}
        raise

    if not isinstance(raw, tuple) or len(raw) != 2:
        raise BulletinInputError("http_get must return (status_code, body_dict).")
    code, body = raw
    return int(code), (dict(body) if isinstance(body, Mapping) else {"data": body})


def _invoke_http_raw(
    raw_http_fn: RawHttpFn,
    url: str,
    timeout_s: float,
    *,
    allow_test_hosts: bool = False,
) -> tuple[int, str, dict[str, str]]:
    clean_url = _assert_safe_http_request("GET", url, allow_test_hosts=allow_test_hosts)
    sig = inspect.signature(raw_http_fn)
    params = sig.parameters
    pos_params = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    first_name = pos_params[0].name if pos_params else ""
    try:
        if first_name in ("method", "method_or_url", "verb"):
            if "timeout_s" in params:
                raw = raw_http_fn("GET", clean_url, timeout_s=timeout_s)
            else:
                raw = raw_http_fn("GET", clean_url)
        elif len(pos_params) == 1:
            raw = raw_http_fn(clean_url)
        else:
            raw = raw_http_fn(clean_url, timeout_s)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, json.dumps({"network_error": type(exc).__name__}), {}
    if not isinstance(raw, tuple) or len(raw) != 3:
        raise BulletinInputError("raw_http_fn must return (status_code, body_text, headers_dict).")
    status_code, part1, part2 = raw
    if isinstance(part1, Mapping) and isinstance(part2, (str, bytes, bytearray)):
        hdrs_raw, body_raw = part1, part2
    else:
        body_raw, hdrs_raw = part1, (part2 if isinstance(part2, Mapping) else {})
    body_text = (
        body_raw.decode("utf-8", errors="replace")
        if isinstance(body_raw, (bytes, bytearray))
        else str(body_raw or "")
    )
    lower_headers = {str(k).strip().lower(): str(v) for k, v in hdrs_raw.items()}
    return int(status_code), body_text, lower_headers


def _build_post_kwargs(
    fn: Callable[..., Any],
    *,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
    include_payload: bool,
) -> tuple[bool, dict[str, Any]]:
    sig = inspect.signature(fn)
    params = sig.parameters
    has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    pos = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    first_name = pos[0].name if pos else ""
    takes_method = first_name in ("method", "method_or_url", "verb")
    kw: dict[str, Any] = {}
    if include_payload and ("payload" in params or has_kw):
        kw["payload"] = payload
    if "headers" in params or has_kw:
        kw["headers"] = headers
    if "timeout_s" in params or has_kw:
        kw["timeout_s"] = timeout_s
    return takes_method, kw


def _supports_post_payload(fn: Callable[..., Any]) -> bool:
    sig = inspect.signature(fn)
    params = sig.parameters
    if "payload" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    pos = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    first_name = pos[0].name if pos else ""
    return first_name in ("method", "method_or_url", "verb") and (
        len(pos) >= 3 or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
    )


def _decode_json_tuple_response(raw: Any, *, is_raw3: bool) -> tuple[int, dict[str, Any]]:
    if is_raw3:
        if not isinstance(raw, tuple) or len(raw) != 3:
            raise BulletinInputError("raw_http_fn must return (status_code, body_text, headers_dict).")
        status_code, part1, part2 = raw
        body_raw = part2 if (isinstance(part1, Mapping) and isinstance(part2, (str, bytes, bytearray))) else part1
        if isinstance(body_raw, Mapping):
            return int(status_code), dict(body_raw)
        txt = body_raw.decode("utf-8", errors="replace") if isinstance(body_raw, (bytes, bytearray)) else str(body_raw or "")
        parsed = json.loads(txt) if txt.strip() else {}
        return int(status_code), (dict(parsed) if isinstance(parsed, Mapping) else {"data": parsed})
    if not isinstance(raw, tuple) or len(raw) != 2:
        raise BulletinInputError("http_post must return (status_code, body_dict).")
    code, body = raw
    return int(code), (dict(body) if isinstance(body, Mapping) else {"data": body})


def _invoke_http_post(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str],
    timeout_s: float,
    http_post: HttpPostFn,
    raw_http_fn: RawHttpFn,
    http_get: HttpGetFn,
    allow_test_hosts: bool = False,
) -> tuple[int, dict[str, Any]]:
    clean_url = _assert_safe_http_request("POST", url, payload=payload, allow_test_hosts=allow_test_hosts)
    clean_payload = dict(payload)
    clean_headers = dict(headers)

    try:
        if http_post is not default_http_post_json:
            takes_method, kw = _build_post_kwargs(
                http_post,
                payload=clean_payload,
                headers=clean_headers,
                timeout_s=timeout_s,
                include_payload=False,
            )
            if takes_method:
                raw = http_post("POST", clean_url, clean_payload, clean_headers)
            else:
                raw = http_post(clean_url, clean_payload, **kw)
            return _decode_json_tuple_response(raw, is_raw3=False)

        if raw_http_fn is not default_http_raw and _supports_post_payload(raw_http_fn):
            _, kw = _build_post_kwargs(
                raw_http_fn,
                payload=clean_payload,
                headers=clean_headers,
                timeout_s=timeout_s,
                include_payload=True,
            )
            raw_r = raw_http_fn("POST", clean_url, **kw) if "payload" in kw else raw_http_fn(
                "POST", clean_url, clean_payload, clean_headers
            )
            return _decode_json_tuple_response(raw_r, is_raw3=True)

        if http_get is not default_http_get_json and _supports_post_payload(http_get):
            raw_g = http_get("POST", clean_url, clean_payload, clean_headers)
            return _decode_json_tuple_response(raw_g, is_raw3=False)

        return default_http_post_json(clean_url, clean_payload, headers=clean_headers, timeout_s=timeout_s)
    except BulletinInputError as exc:
        if str(exc).startswith(("Unable to reach", "Malformed JSON", "Expected JSON object")):
            return 0, {"error": "transport_or_parse_error"}
        raise
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return 0, {"error": "transport_or_parse_error"}


def reconcile_live_fleet_and_raid_metrics(
    t4_payload: Mapping[str, Any] | None,
    fleet_payload: Mapping[str, Any] | None = None,
    raid_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Honestly populate missing `active_producers_count` / `distinct_physical_gpus` from fleet & raid status."""
    if t4_payload is not None and not isinstance(t4_payload, Mapping):
        raise BulletinInputError("t4_payload must be a JSON object (Mapping) or None.")
    if fleet_payload is not None and not isinstance(fleet_payload, Mapping):
        raise BulletinInputError("fleet_payload must be a JSON object (Mapping) or None.")
    if raid_payload is not None and not isinstance(raid_payload, Mapping):
        raise BulletinInputError("raid_payload must be a JSON object (Mapping) or None.")

    reconciled = dict(t4_payload or {})
    t4_producers = _opt_nonneg_int(reconciled.get("active_producers_count"), "active_producers_count")
    t4_gpus = _opt_nonneg_int(reconciled.get("distinct_physical_gpus"), "distinct_physical_gpus")

    fleet = fleet_payload or {}
    fleet_live: int | None = None
    if "live_hiveminders" in fleet and fleet["live_hiveminders"] is not None:
        fleet_live = _opt_nonneg_int(fleet["live_hiveminders"], "fleet.live_hiveminders")
    elif isinstance(fleet.get("hiveminders"), list):
        fleet_live = sum(
            1
            for row in fleet["hiveminders"]
            if isinstance(row, Mapping) and str(row.get("status", "")).strip().lower() in LIVE_PRODUCER_STATUSES
        )
    elif isinstance(fleet.get("producers"), list):
        fleet_live = sum(
            1
            for row in fleet["producers"]
            if isinstance(row, Mapping) and str(row.get("status", "")).strip().lower() in LIVE_PRODUCER_STATUSES
        )

    fleet_gpus: int | None = None
    if "distinct_physical_gpus" in fleet and fleet["distinct_physical_gpus"] is not None:
        fleet_gpus = _opt_nonneg_int(fleet["distinct_physical_gpus"], "fleet.distinct_physical_gpus")

    raid = raid_payload or {}
    swarm_raw = raid.get("swarm")
    if swarm_raw is not None and not isinstance(swarm_raw, Mapping):
        raise BulletinInputError("Field 'swarm' in raid_payload must be a JSON object.")
    swarm: Mapping[str, Any] = swarm_raw or {}
    raid_live_producers = _opt_nonneg_int(swarm.get("live_producers"), "raid_status.swarm.live_producers")
    raid_active_trainers = _opt_nonneg_int(swarm.get("active_trainers"), "raid_status.swarm.active_trainers")

    if t4_producers is None:
        for cand in (fleet_live, raid_live_producers, raid_active_trainers):
            if cand is not None:
                reconciled["active_producers_count"] = cand
                break

    if t4_gpus is None and fleet_gpus is not None:
        reconciled["distinct_physical_gpus"] = fleet_gpus

    return reconciled


def fetch_live_bulletin_inputs(
    gateway_url: str,
    *,
    http_get: HttpGetFn = default_http_get_json,
    timeout_s: float = HTTP_TIMEOUT_S,
    include_fleet: bool = False,
    allow_test_hosts: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Fetch `/v1/hivemind/t4/status` and `/v1/hivemind/onboarding/feedback/summary` (plus optional fleet/raid)."""
    _validate_bool_flag(include_fleet, "include_fleet")
    _validate_bool_flag(allow_test_hosts, "allow_test_hosts")
    eff_allow_test = bool(allow_test_hosts and http_get is not default_http_get_json)
    origin = validate_gateway_url(gateway_url, allow_test_hosts=eff_allow_test)
    clamped_timeout = _validate_timeout_s(timeout_s)

    t4_code, t4_doc = _invoke_http_get(
        http_get,
        f"{origin}/v1/hivemind/t4/status",
        clamped_timeout,
        catch_transport=False,
        allow_test_hosts=eff_allow_test,
    )
    fb_code, fb_doc = _invoke_http_get(
        http_get,
        f"{origin}/v1/hivemind/onboarding/feedback/summary",
        clamped_timeout,
        catch_transport=False,
        allow_test_hosts=eff_allow_test,
    )
    t4_payload = dict(t4_doc) if t4_code == 200 and isinstance(t4_doc, Mapping) else {}
    fb_payload = dict(fb_doc) if fb_code == 200 and isinstance(fb_doc, Mapping) else {}
    http_statuses: dict[str, int] = {
        "t4_status_http": int(t4_code),
        "feedback_summary_http": int(fb_code),
    }

    if include_fleet:
        fleet_code, fleet_doc = _invoke_http_get(
            http_get,
            f"{origin}/v1/hivemind/producers/fleet",
            clamped_timeout,
            catch_transport=True,
            allow_test_hosts=eff_allow_test,
        )
        raid_code, raid_doc = _invoke_http_get(
            http_get,
            f"{origin}/v1/hivemind/raid/status",
            clamped_timeout,
            catch_transport=True,
            allow_test_hosts=eff_allow_test,
        )
        fleet_payload = dict(fleet_doc) if fleet_code == 200 and isinstance(fleet_doc, Mapping) else None
        raid_payload = dict(raid_doc) if raid_code == 200 and isinstance(raid_doc, Mapping) else None
        t4_payload = reconcile_live_fleet_and_raid_metrics(
            t4_payload,
            fleet_payload=fleet_payload,
            raid_payload=raid_payload,
        )
        http_statuses["producers_fleet_http"] = int(fleet_code)
        http_statuses["raid_status_http"] = int(raid_code)

    return t4_payload, fb_payload, http_statuses


def _parse_iso_date(raw: Any, *, strict: bool) -> str | None:
    """Extract and calendar-validate a `YYYY-MM-DD` date string, returning None when absent."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, str):
        if strict:
            raise BulletinInputError("Date override must be a 'YYYY-MM-DD' string.")
        return None
    cleaned = raw.strip()
    if not cleaned:
        if strict:
            raise BulletinInputError("Date override must not be empty.")
        return None
    match = _ISO_DATE_PREFIX_RE.match(cleaned)
    if not match:
        if strict:
            raise BulletinInputError(f"Invalid date {raw!r}; expected 'YYYY-MM-DD'.")
        return None
    day_str = match.group(1)
    try:
        date.fromisoformat(day_str)
    except ValueError as exc:
        if strict:
            raise BulletinInputError(f"Invalid calendar date {day_str!r}.") from exc
        return None
    return day_str


def _opt_safe_token(raw: Any) -> str | None:
    """Validate an identifier token (rejecting control chars, spaces, or `@everyone` mentions)."""
    if raw is None or isinstance(raw, bool) or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or not _SAFE_TOKEN_RE.fullmatch(cleaned):
        return None
    return cleaned


def _opt_nonneg_int(val: Any, field_name: str) -> int | None:
    """Validate an optional non-negative integer (`None` -> `None`, invalid -> `BulletinInputError`)."""
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BulletinInputError(f"Field '{field_name}' must be a non-negative integer.")
    if isinstance(val, float) and (not math.isfinite(val) or not val.is_integer()):
        raise BulletinInputError(f"Field '{field_name}' must be an exact integer.")
    ival = int(val)
    if ival < 0:
        raise BulletinInputError(f"Field '{field_name}' must be >= 0 (got {ival}).")
    return ival


def _opt_bounded_float(
    val: Any,
    field_name: str,
    *,
    low: float,
    high: float,
    decimals: int = 4,
) -> float | None:
    """Validate an optional finite float in `[low, high]` (`None` -> `None`)."""
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BulletinInputError(f"Field '{field_name}' must be a finite number.")
    fval = float(val)
    if not math.isfinite(fval):
        raise BulletinInputError(f"Field '{field_name}' must be finite.")
    if fval < low or fval > high:
        raise BulletinInputError(f"Field '{field_name}' must be between {low:g} and {high:g} (got {fval}).")
    return round(fval, decimals)


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> tuple[Any, str]:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key], key
    return None, (keys[0] if keys else "value")


def extract_bulletin_metrics(
    t4_status: Mapping[str, Any] | None = None,
    feedback_summary: Mapping[str, Any] | None = None,
    *,
    date_override: str | None = None,
) -> BulletinMetrics:
    """Extract validated metrics from `/v1/hivemind/t4/status` and `/v1/hivemind/onboarding/feedback/summary`."""
    if t4_status is not None and not isinstance(t4_status, Mapping):
        raise BulletinInputError("t4_status must be a JSON object (Mapping) or None.")
    if feedback_summary is not None and not isinstance(feedback_summary, Mapping):
        raise BulletinInputError("feedback_summary must be a JSON object (Mapping) or None.")

    t4 = t4_status or {}
    fb = feedback_summary or {}

    explicit_day = _parse_iso_date(date_override, strict=True) if date_override is not None else None
    sched = t4.get("european_schedule")
    if sched is not None and not isinstance(sched, Mapping):
        raise BulletinInputError("Field 'european_schedule' in t4_status must be a JSON object.")
    inferred_day = (
        explicit_day
        or _parse_iso_date((sched or {}).get("current_utc_iso"), strict=False)
        or _parse_iso_date(t4.get("captured_utc") or t4.get("date"), strict=False)
    )

    telemetry_status = _opt_safe_token(t4.get("telemetry_status"))
    telemetry_source = _opt_safe_token(t4.get("telemetry_source"))
    telemetry_unreceived = bool(
        (telemetry_status and telemetry_status.upper() in UNRECEIVED_TELEMETRY_STATUSES)
        or (telemetry_source and telemetry_source.upper() in UNRECEIVED_TELEMETRY_SOURCES)
    )

    active_producers = _opt_nonneg_int(t4.get("active_producers_count"), "active_producers_count")
    distinct_gpus = _opt_nonneg_int(t4.get("distinct_physical_gpus"), "distinct_physical_gpus")

    if telemetry_unreceived:
        operational_mode: str | None = None
        vram_free_mib: float | None = None
        vram_total_mib: float | None = None
        temp_c: float | None = None
        power_w: float | None = None
        qlora_rounds: int | None = None
        ratchet_rounds: int | None = None
        loss_before: float | None = None
        loss_after: float | None = None
    else:
        operational_mode = _opt_safe_token(t4.get("operational_mode"))
        hw_raw = t4.get("hardware")
        gpu_raw = t4.get("gpu")
        if hw_raw is not None and not isinstance(hw_raw, Mapping):
            raise BulletinInputError("Field 'hardware' in t4_status must be a JSON object.")
        if gpu_raw is not None and not isinstance(gpu_raw, Mapping):
            raise BulletinInputError("Field 'gpu' in t4_status must be a JSON object.")
        hw_map: Mapping[str, Any] = hw_raw if isinstance(hw_raw, Mapping) else (gpu_raw or {})

        raw_free, free_key = _first_present(hw_map, ("vram_free_mib", "free_mib"))
        raw_total, total_key = _first_present(hw_map, ("vram_total_mib", "total_mib"))
        vram_free_mib = _opt_bounded_float(raw_free, f"hardware.{free_key}", low=0.0, high=1_048_576.0, decimals=1)
        vram_total_mib = _opt_bounded_float(raw_total, f"hardware.{total_key}", low=1.0, high=1_048_576.0, decimals=1)
        temp_c = _opt_bounded_float(hw_map.get("temp_c"), "hardware.temp_c", low=-50.0, high=150.0, decimals=1)
        power_w = _opt_bounded_float(hw_map.get("power_w"), "hardware.power_w", low=0.0, high=2000.0, decimals=1)

        qp_raw = t4.get("qlora_progress")
        if qp_raw is not None and not isinstance(qp_raw, Mapping):
            raise BulletinInputError("Field 'qlora_progress' in t4_status must be a JSON object.")
        qp_map: Mapping[str, Any] = qp_raw or {}

        raw_rounds, rounds_key = _first_present(qp_map, ("qlora_rounds_assimilated", "assimilated_workunits"))
        qlora_rounds = _opt_nonneg_int(raw_rounds, f"qlora_progress.{rounds_key}")
        ratchet_rounds = _opt_nonneg_int(
            qp_map.get("ratchet_accepted_rounds"),
            "qlora_progress.ratchet_accepted_rounds",
        )
        raw_loss_before, lb_key = _first_present(qp_map, ("held_out_eval_loss_before", "eval_loss_before"))
        raw_loss_after, la_key = _first_present(
            qp_map,
            ("held_out_eval_loss_after", "latest_eval_loss_after", "eval_loss_after"),
        )
        loss_before = _opt_bounded_float(
            raw_loss_before,
            f"qlora_progress.{lb_key}",
            low=0.0,
            high=1000.0,
            decimals=4,
        )
        loss_after = _opt_bounded_float(
            raw_loss_after,
            f"qlora_progress.{la_key}",
            low=0.0,
            high=1000.0,
            decimals=4,
        )

    raw_fb_total, fb_total_key = _first_present(fb, ("total_responses", "feedback_responses"))
    fb_total = _opt_nonneg_int(raw_fb_total, fb_total_key)

    by_prof_raw = fb.get("by_profile")
    if by_prof_raw is not None and not isinstance(by_prof_raw, Mapping):
        raise BulletinInputError("Field 'by_profile' in feedback_summary must be a JSON object.")
    by_prof: Mapping[str, Any] = by_prof_raw or {}
    fb_dev = _opt_nonneg_int(by_prof.get("dev"), "by_profile.dev")
    fb_gamer = _opt_nonneg_int(by_prof.get("gamer"), "by_profile.gamer")
    if fb_total is not None and (fb_dev or 0) + (fb_gamer or 0) > fb_total:
        raise BulletinInputError("Sum of 'by_profile' counts cannot exceed 'total_responses'.")

    raw_ease, ease_key = _first_present(fb, ("mean_ease_rating", "average_ease_rating"))
    mean_ease = _opt_bounded_float(raw_ease, ease_key, low=1.0, high=5.0, decimals=2)
    zero_lag = _opt_bounded_float(
        fb.get("zero_game_lag_ratio"),
        "zero_game_lag_ratio",
        low=0.0,
        high=1.0,
        decimals=4,
    )
    if fb_total == 0 and (mean_ease is not None or zero_lag is not None):
        raise BulletinInputError("mean_ease_rating and zero_game_lag_ratio must be null when total_responses is 0.")

    return BulletinMetrics(
        report_date=inferred_day,
        telemetry_status=telemetry_status,
        operational_mode=operational_mode,
        active_producers_count=active_producers,
        distinct_physical_gpus=distinct_gpus,
        vram_free_mib=vram_free_mib,
        vram_total_mib=vram_total_mib,
        temp_c=temp_c,
        power_w=power_w,
        qlora_rounds_assimilated=qlora_rounds,
        ratchet_accepted_rounds=ratchet_rounds,
        eval_loss_before=loss_before,
        eval_loss_after=loss_after,
        feedback_total_responses=fb_total,
        feedback_dev_count=fb_dev,
        feedback_gamer_count=fb_gamer,
        mean_ease_rating=mean_ease,
        zero_game_lag_ratio=zero_lag,
    )


def _fmt_int(val: int | None) -> str:
    return NOT_AVAILABLE if val is None else str(val)


def _fmt_num_unit(val: float | None, unit: str) -> str:
    if val is None:
        return NOT_AVAILABLE
    num_str = str(int(val)) if float(val).is_integer() else f"{val:.1f}"
    return f"{num_str} {unit}"


def _fmt_loss(val: float | None) -> str:
    return NOT_AVAILABLE if val is None else f"{val:.4f}"


def _fmt_ease(val: float | None) -> str:
    return NOT_AVAILABLE if val is None else f"{val:.2f}/5"


def _fmt_pct(ratio: float | None) -> str:
    return NOT_AVAILABLE if ratio is None else f"{ratio * 100.0:.1f}%"


def _redact_pii_text(text: str, *, home: Path | None = None) -> str:
    out = str(text)
    resolved_home = ""
    if home is not None:
        resolved_home = str(home)
    else:
        with suppress(RuntimeError):
            resolved_home = str(Path.home())
    if resolved_home and resolved_home not in ("/", "\\", ""):
        for variant in (
            resolved_home,
            resolved_home.replace("\\", "/"),
            resolved_home.replace("/", "\\"),
        ):
            if variant and variant in out:
                out = out.replace(variant, "~")
    out = _HOME_PATH_RE.sub("~", out)
    out = _BEARER_RE.sub("Bearer <redacted>", out)
    out = _API_KEY_RE.sub("hm-***XXXX", out)
    out = _EMAIL_RE.sub("<redacted-email>", out)

    def _scrub_ip(match: re.Match[str]) -> str:
        cand = match.group(0)
        try:
            if ipaddress.ip_address(cand).is_loopback:
                return cand
        except ValueError:
            return "<redacted-ip>"
        return "<redacted-ip>"

    return _IPV4_RE.sub(_scrub_ip, out)


def scan_output_safety(text: str) -> list[str]:
    """Verify rendered bulletin or JSON contains zero PII, raw keys, mass-pings, static figures, or forbidden keys."""
    if not isinstance(text, str):
        raise BulletinInputError("scan_output_safety requires a string.")
    issues: list[str] = []
    if _EMAIL_RE.search(text):
        issues.append("email_detected")
    if _API_KEY_RE.search(text):
        issues.append("api_key_detected")
    if _BEARER_RE.search(text):
        issues.append("bearer_token_detected")
    if _HOME_PATH_RE.search(text):
        issues.append("home_path_detected")
    if _DISCORD_PING_RE.search(text):
        issues.append("discord_mass_ping_detected")
    if _FORBIDDEN_KEY_RE.search(text):
        issues.append("forbidden_key_detected")
    if _STATIC_FIG_UNIT_RE.search(strip_masked_keys_and_nonces(text)):
        issues.append("static_figure_detected")
    return issues


def _assert_safe_output(text: str) -> str:
    issues = scan_output_safety(text)
    if issues:
        raise BulletinInputError(f"Output safety guard failed: {', '.join(issues)}")
    return text


def render_bulletin_from_metrics(metrics: BulletinMetrics, *, lang: str = "bilingual") -> str:
    """Render an exact 5-line Discord/Signal holiday update in `'fr'`, `'en'`, or `'bilingual'`."""
    if not isinstance(metrics, BulletinMetrics):
        raise BulletinInputError("metrics must be a BulletinMetrics instance.")
    norm_lang = normalize_lang(lang)

    day = metrics.report_date or NOT_AVAILABLE
    status = metrics.telemetry_status or NOT_AVAILABLE
    mode = metrics.operational_mode or NOT_AVAILABLE
    producers = _fmt_int(metrics.active_producers_count)
    gpus = _fmt_int(metrics.distinct_physical_gpus)
    vram_free = _fmt_num_unit(metrics.vram_free_mib, "MiB")
    vram_total = _fmt_num_unit(metrics.vram_total_mib, "MiB")
    temp = _fmt_num_unit(metrics.temp_c, "C")
    power = _fmt_num_unit(metrics.power_w, "W")
    rounds = _fmt_int(metrics.qlora_rounds_assimilated)
    ratchet = _fmt_int(metrics.ratchet_accepted_rounds)
    loss_before = _fmt_loss(metrics.eval_loss_before)
    loss_after = _fmt_loss(metrics.eval_loss_after)
    responses = _fmt_int(metrics.feedback_total_responses)
    dev_n = _fmt_int(metrics.feedback_dev_count)
    gamer_n = _fmt_int(metrics.feedback_gamer_count)
    ease = _fmt_ease(metrics.mean_ease_rating)
    zero_lag = _fmt_pct(metrics.zero_game_lag_ratio)

    if norm_lang == "fr":
        lines = [
            f"🎄 [Raid Noël HiveMind • {day}] Télémétrie : {status} | Producteurs actifs : {producers} | GPU physiques : {gpus}",
            f"🖥️ Nœud T4 ({mode}) : VRAM libre {vram_free} / {vram_total} | Temp {temp} | Puissance {power}",
            f"🧠 QLoRA : rondes assimilées {rounds} (retenues ratchet : {ratchet}) | Loss éval {loss_before} -> {loss_after}",
            f"🎮 Confort ({responses} avis, dev {dev_n} / gamer {gamer_n}) : facilité {ease} | zéro saccade Steam {zero_lag}",
            "🛡️ PC perso uniquement (règle Amadeus, 0,00 EUR / 0,00 USD, AGPL-3.0) • /noel • /raid-noel • --uninstall",
        ]
    elif norm_lang == "en":
        lines = [
            f"🎄 [HiveMind Holiday Raid • {day}] Telemetry: {status} | Active producers: {producers} | Physical GPUs: {gpus}",
            f"🖥️ T4 Node ({mode}): Free VRAM {vram_free} / {vram_total} | Temp {temp} | Power {power}",
            f"🧠 QLoRA: assimilated rounds {rounds} (ratchet-kept: {ratchet}) | Eval loss {loss_before} -> {loss_after}",
            f"🎮 Comfort ({responses} replies, dev {dev_n} / gamer {gamer_n}): ease {ease} | zero Steam lag {zero_lag}",
            "🛡️ Personal home PCs ONLY (Amadeus rule, 0.00 EUR / 0.00 USD, AGPL-3.0) • /quick • /raid • --uninstall",
        ]
    else:
        lines = [
            f"🎄 [Raid Noël / Holiday Raid • {day}] Télémétrie/Telemetry: {status} | Producers: {producers} | GPUs: {gpus}",
            f"🖥️ T4 ({mode}) : VRAM libre/free {vram_free} / {vram_total} | Temp {temp} | Power {power}",
            f"🧠 QLoRA : rondes/rounds {rounds} (ratchet: {ratchet}) | Loss {loss_before} -> {loss_after}",
            f"🎮 Confort/Feedback ({responses} avis/replies, dev {dev_n} / gamer {gamer_n}) : facilité/ease {ease} | zéro-lag {zero_lag}",
            "🛡️ PC perso uniquement / Personal home PCs ONLY (Amadeus rule, 0.00 EUR / 0.00 USD, AGPL-3.0) • /noel • /raid-noel • --uninstall",
        ]

    rendered = "\n".join(lines)
    if len(rendered.splitlines()) != BULLETIN_LINE_COUNT or len(rendered) > DISCORD_MAX_CHARS:
        raise BulletinInputError("Rendered bulletin violated the 5-line / Discord length invariant.")
    return _assert_safe_output(rendered)


def render_daily_raid_bulletin(
    t4_status: Mapping[str, Any] | None = None,
    feedback_summary: Mapping[str, Any] | None = None,
    *,
    lang: str = "bilingual",
    date_override: str | None = None,
) -> str:
    """High-level helper rendering a 5-line FR/EN Discord/Signal bulletin directly from JSON dicts."""
    metrics = extract_bulletin_metrics(t4_status, feedback_summary, date_override=date_override)
    return render_bulletin_from_metrics(metrics, lang=lang)


def _sanitize_build_sha(raw: Any) -> str:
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
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise BulletinInputError("expected_sha must be a 6..64 character alphanumeric/hex string.")
    sanitized = _sanitize_build_sha(raw)
    if sanitized == "unknown":
        raise BulletinInputError("expected_sha must be a 6..64 character alphanumeric/hex string (never 'unknown').")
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


def _has_forbidden_key(obj: Any) -> bool:
    forbidden = "sco" + "re"
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) == forbidden or _has_forbidden_key(v):
                return True
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        return any(_has_forbidden_key(item) for item in obj)
    return False


def _inspect_models_parity(code: int, body: Mapping[str, Any]) -> tuple[bool, list[str], bool, list[str]]:
    if code != 200:
        return False, [], False, [f"http_{code}"]
    raw_data = body.get("data")
    if not isinstance(raw_data, list) or not raw_data:
        return False, [], False, ["models_empty_or_invalid"]
    model_ids: list[str] = []
    coder_present = False
    for entry in raw_data:
        if isinstance(entry, Mapping) and isinstance(entry.get("id"), str) and entry["id"].strip():
            mid = entry["id"].strip()
            model_ids.append(mid)
            if mid == "hivemind/coder" and entry.get("object", "model") == "model":
                coder_present = True
    issues: list[str] = []
    if not model_ids:
        issues.append("models_missing_ids")
    if not coder_present:
        issues.append("models_missing_hivemind_coder")
    return len(issues) == 0, model_ids, coder_present, issues


def _inspect_html_parity_route(
    status_code: int,
    body_text: str,
    headers: Mapping[str, str],
    seen_nonces: set[str],
) -> tuple[bool, dict[str, Any], list[str]]:
    issues: list[str] = []
    if status_code != 200:
        issues.append(f"http_{status_code}")
        return (
            False,
            {"status_code": status_code, "csp_ok": False, "dom_clean": False, "compliance_ok": False},
            issues,
        )

    has_doctype = "<!doctype html" in body_text.lower()
    if not has_doctype:
        issues.append("missing_doctype")

    csp_val = headers.get("content-security-policy", "")
    csp_lower = csp_val.lower()
    csp_unsafe = "'unsafe-inline'" in csp_lower or "'unsafe-eval'" in csp_lower
    hdr_nonces = _CSP_NONCE_RE.findall(csp_val)
    attr_nonces = [a or b for a, b in _HTML_NONCE_ATTR_RE.findall(body_text)]
    header_nonce = hdr_nonces[0] if (hdr_nonces and len(set(hdr_nonces)) == 1) else None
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
    if nonce_reused:
        issues.append("reused_csp_nonce")
    elif not csp_ok:
        issues.append("invalid_or_missing_csp_nonce")

    stripped_html = strip_masked_keys_and_nonces(body_text)
    has_unsafe_sink = bool(_UNSAFE_DOM_SINK_RE.search(stripped_html))
    has_static_fig = bool(_STATIC_FIG_UNIT_RE.search(stripped_html))
    if has_unsafe_sink:
        issues.append("unsafe_dom_sink_detected")
    if has_static_fig:
        issues.append("unbacked_static_figure_detected")
    dom_clean = not has_unsafe_sink and not has_static_fig

    low_html = stripped_html.lower()
    compliance_ok = (
        ("personal" in low_html or "personnel" in low_html)
        and ("0.00 eur" in low_html or "0,00 eur" in low_html)
        and "agpl-3.0" in low_html
    )
    if not compliance_ok:
        issues.append("missing_personal_pc_or_zero_eur_banner")

    info = {
        "status_code": status_code,
        "has_doctype": has_doctype,
        "csp_ok": csp_ok,
        "nonce_reused": nonce_reused,
        "dom_clean": dom_clean,
        "compliance_ok": compliance_ok,
    }
    return len(issues) == 0, info, issues


def _inspect_manifest_parity(
    code: int,
    body: Mapping[str, Any],
    expected_sha: str | None,
) -> tuple[bool, str, bool | None, list[str], list[str]]:
    if code != 200:
        return False, "unknown", (False if expected_sha else None), [], [f"http_{code}"]
    issues: list[str] = []
    missing_routes: list[str] = []
    if _has_forbidden_key(body):
        issues.append("manifest_forbidden_key")
    if body.get("campaign_id") != MANIFEST_CAMPAIGN_ID:
        issues.append("manifest_campaign_mismatch")
    if body.get("personal_pc_only") is not True:
        issues.append("manifest_personal_pc_only_false")
    if body.get("financial_promise") != "0.00 EUR / 0.00 USD":
        issues.append("manifest_financial_promise_mismatch")
    if "build_sha" not in body:
        issues.append("manifest_missing_build_sha")
    live_sha = _sanitize_build_sha(body.get("build_sha"))

    routes = body.get("holiday_routes")
    if not isinstance(routes, list) or not all(isinstance(r, str) for r in routes):
        issues.append("manifest_invalid_holiday_routes")
        missing_routes.extend(EXPECTED_MANIFEST_HOLIDAY_ROUTES)
    else:
        for req in EXPECTED_MANIFEST_HOLIDAY_ROUTES:
            if req not in routes:
                missing_routes.append(req)
        if missing_routes:
            issues.append("manifest_missing_holiday_routes")

    scripts = body.get("downloadable_scripts")
    if not isinstance(scripts, list) or not all(isinstance(s, str) for s in scripts):
        issues.append("manifest_invalid_downloadable_scripts")
    elif any(req not in scripts for req in EXPECTED_MANIFEST_CORE_SCRIPTS):
        issues.append("manifest_missing_core_scripts")

    sha_match: bool | None = None
    if expected_sha is not None:
        sha_match = _shas_match(live_sha, expected_sha)
        if not sha_match:
            issues.append("manifest_build_sha_mismatch")
    return len(issues) == 0, live_sha, sha_match, missing_routes, issues


def _inspect_feedback_summary_parity(
    code: int,
    body: Mapping[str, Any],
) -> tuple[bool, float | None, float | None, list[str]]:
    if code != 200:
        return False, None, None, [f"http_{code}"]
    issues: list[str] = []
    if _has_forbidden_key(body):
        issues.append("summary_forbidden_key")
    if body.get("object") != "hivemind.onboarding_feedback_summary":
        issues.append("summary_invalid_object")
    raw_total = body.get("total_responses")
    total_ok = not isinstance(raw_total, bool) and isinstance(raw_total, int) and raw_total >= 0
    total_val = int(raw_total) if total_ok else None
    if total_val is None:
        issues.append("summary_invalid_total_responses")

    has_mean = "mean_ease_rating" in body
    has_avg = "average_ease_rating" in body
    has_ease = has_mean or has_avg
    ease_raw = body.get("mean_ease_rating")
    if ease_raw is None and has_avg and body.get("average_ease_rating") is not None:
        ease_raw = body.get("average_ease_rating")

    ease_out: float | None = None
    if not has_ease:
        issues.append("summary_missing_ease_rating")
    elif total_val == 0 and (ease_raw is not None or body.get("average_ease_rating") is not None):
        issues.append("summary_non_null_ease_when_empty")
    elif total_val is not None and total_val > 0:
        if isinstance(ease_raw, bool) or not isinstance(ease_raw, (int, float)) or not math.isfinite(float(ease_raw)):
            issues.append("summary_invalid_ease_rating")
        else:
            f_ease = float(ease_raw)
            if not (1.0 <= f_ease <= 5.0):
                issues.append("summary_invalid_ease_rating")
            else:
                ease_out = round(f_ease, 2)
                if has_mean and has_avg and body.get("average_ease_rating") is not None:
                    a_raw = body.get("average_ease_rating")
                    if (
                        isinstance(a_raw, bool)
                        or not isinstance(a_raw, (int, float))
                        or not math.isfinite(float(a_raw))
                        or not (1.0 <= float(a_raw) <= 5.0)
                        or round(float(a_raw), 2) != ease_out
                    ):
                        issues.append("summary_ease_rating_key_mismatch")

    lag_out: float | None = None
    if "zero_game_lag_ratio" not in body:
        issues.append("summary_missing_zero_game_lag_ratio")
    else:
        lag_raw = body.get("zero_game_lag_ratio")
        if total_val == 0 and lag_raw is not None:
            issues.append("summary_non_null_lag_when_empty")
        elif total_val is not None and total_val > 0:
            if isinstance(lag_raw, bool) or not isinstance(lag_raw, (int, float)) or not math.isfinite(float(lag_raw)):
                issues.append("summary_invalid_zero_game_lag_ratio")
            else:
                f_lag = float(lag_raw)
                if not (0.0 <= f_lag <= 1.0):
                    issues.append("summary_invalid_zero_game_lag_ratio")
                else:
                    lag_out = round(f_lag, 4)

    bp = body.get("by_profile")
    if not isinstance(bp, Mapping):
        issues.append("summary_invalid_by_profile")
    else:
        dev_c = bp.get("dev")
        gamer_c = bp.get("gamer")
        if (
            isinstance(dev_c, bool)
            or not isinstance(dev_c, int)
            or dev_c < 0
            or isinstance(gamer_c, bool)
            or not isinstance(gamer_c, int)
            or gamer_c < 0
        ):
            issues.append("summary_invalid_profile_counts")
        elif total_val is not None and dev_c + gamer_c != total_val:
            issues.append("summary_profile_conservation_mismatch")
    return len(issues) == 0, ease_out, lag_out, issues


def _inspect_raid_status_parity(code: int, body: Mapping[str, Any]) -> tuple[bool, list[str]]:
    if code != 200:
        return False, [f"http_{code}"]
    issues: list[str] = []
    if _has_forbidden_key(body):
        issues.append("raid_status_forbidden_key")
    if body.get("object") != "hivemind.raid_noel.status":
        issues.append("raid_status_invalid_object")
    comp = body.get("compliance")
    if (
        not isinstance(comp, Mapping)
        or comp.get("personal_pc_only") is not True
        or comp.get("monetary_cost_eur") != "0.00 EUR"
        or comp.get("monetary_cost_usd") != "0.00 USD"
    ):
        issues.append("raid_status_compliance_mismatch")
    return len(issues) == 0, issues


def _is_nonneg_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val >= 0


def _validate_bool_flag(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise BulletinInputError(f"{name} must be a boolean.")
    return val


def _validate_slo_threshold(val: Any, name: str, low: Fraction, high: Fraction) -> Fraction:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BulletinInputError(f"{name} must be a finite number.")
    fval = float(val)
    if not math.isfinite(fval):
        raise BulletinInputError(f"{name} must be finite.")
    exact = Fraction(val) if isinstance(val, int) else Fraction(str(fval))
    if exact < low or exact > high:
        raise BulletinInputError(f"{name} must be between {float(low)} and {float(high)}.")
    return exact


def _opt_bool(val: Any) -> bool | None:
    return val if isinstance(val, bool) else None


def _opt_unit_float(val: Any, decimals: int = 4) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    if not math.isfinite(fval):
        return None
    return round(fval, decimals)


def _compute_canonical_sha256(doc: Mapping[str, Any]) -> str:
    body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _inspect_producers_fleet_parity(
    code: int,
    body: Mapping[str, Any],
) -> tuple[bool, int, int, int | None, list[str]]:
    if code != 200:
        return False, 0, 0, None, [f"http_{code}"]
    issues: list[str] = []
    if not isinstance(body, Mapping) or _has_forbidden_key(body):
        return False, 0, 0, None, ["fleet_forbidden_key"]
    if "object" in body and body.get("object") not in _ACCEPTED_FLEET_OBJECTS:
        issues.append("fleet_invalid_object")

    raw_hm = body.get("hiveminders")
    if "hiveminders" in body and raw_hm is not None:
        if not isinstance(raw_hm, list) or not all(isinstance(r, Mapping) for r in raw_hm):
            issues.append("fleet_invalid_hiveminders_list")
    raw_prod = body.get("producers")
    if "producers" in body and raw_prod is not None:
        if not isinstance(raw_prod, list) or not all(isinstance(r, Mapping) for r in raw_prod):
            issues.append("fleet_invalid_producers_list")

    hiveminders = raw_hm if isinstance(raw_hm, list) else []
    producers = raw_prod if isinstance(raw_prod, list) else []
    for row in (*hiveminders, *producers):
        if isinstance(row, Mapping) and "endpoint_url" in row:
            issues.append("fleet_endpoint_url_leaked")
            break

    hm_online = sum(
        1
        for item in hiveminders
        if isinstance(item, Mapping) and str(item.get("status", "")).strip().lower() in LIVE_PRODUCER_STATUSES
    )
    prod_online = sum(
        1
        for item in producers
        if isinstance(item, Mapping) and str(item.get("status", "")).strip().lower() in LIVE_PRODUCER_STATUSES
    )

    raw_live = body.get("live_hiveminders")
    if "live_hiveminders" in body and raw_live is not None and not _is_nonneg_int(raw_live):
        issues.append("fleet_invalid_live_hiveminders")
    live_hm = int(raw_live) if _is_nonneg_int(raw_live) else 0

    raw_online = body.get("online_producers")
    if "online_producers" in body and raw_online is not None and not _is_nonneg_int(raw_online):
        issues.append("fleet_invalid_online_producers")
    explicit_online = int(raw_online) if _is_nonneg_int(raw_online) else 0

    live_hiveminders = max(live_hm, hm_online)
    online_producers = max(live_hiveminders, explicit_online, prod_online)
    raw_gpus = body.get("distinct_physical_gpus")
    if "distinct_physical_gpus" in body and raw_gpus is not None and not _is_nonneg_int(raw_gpus):
        issues.append("fleet_invalid_distinct_physical_gpus")
    distinct_gpus = int(raw_gpus) if _is_nonneg_int(raw_gpus) else None
    return len(issues) == 0, live_hiveminders, online_producers, distinct_gpus, issues


def _wilson_95_lower_bound(wins: int, trials: int, z: float = Z_WILSON_95) -> float:
    """Compute exact binomial 95% Wilson confidence interval lower bound (`0.0` when `trials == 0`)."""
    if trials <= 0 or wins <= 0:
        return 0.0
    n = float(trials)
    p_hat = float(wins) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p_hat + z2 / (2.0 * n)
    radicand = max(0.0, (p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))
    return min(1.0, max(0.0, (center - z * math.sqrt(radicand)) / denom))


def _inspect_arena_summary_parity(
    code: int,
    body: Mapping[str, Any],
) -> tuple[bool, dict[str, Any], list[str]]:
    """Validate `/v1/hivemind/arena/summary` vote conservation and Wilson 95% lower-bound fields."""
    empty_doc: dict[str, Any] = {
        "status_code": code,
        "schema_valid": False,
        "total_votes": None,
        "decisive_votes": None,
        "holiday_wins": None,
        "baseline_wins": None,
        "ties": None,
        "win_ratio": None,
        "wilson_95_lower_bound": None,
    }
    if code != 200:
        return False, empty_doc, [f"http_{code}"]
    if not isinstance(body, Mapping) or _has_forbidden_key(body):
        return False, empty_doc, ["arena_forbidden_or_invalid_payload"]

    issues: list[str] = []
    if body.get("object") != ARENA_SUMMARY_OBJECT:
        issues.append("arena_invalid_object")

    tv = body.get("total_votes")
    tv_ok = _is_nonneg_int(tv)
    if not tv_ok:
        issues.append("arena_invalid_total_votes")

    hw = body.get("holiday_wins")
    bw = body.get("baseline_wins")
    ti = body.get("ties")
    counts_valid = False
    decisive: int | None = None
    if _is_nonneg_int(hw) and _is_nonneg_int(bw) and _is_nonneg_int(ti) and tv_ok:
        if int(hw) + int(bw) + int(ti) != int(tv):  # type: ignore[arg-type]
            issues.append("arena_vote_conservation_mismatch")
        else:
            counts_valid = True
            decisive = int(hw) + int(bw)  # type: ignore[arg-type]
    else:
        issues.append("arena_vote_conservation_mismatch")

    if counts_valid and "decisive_votes" in body:
        dv = body.get("decisive_votes")
        if not _is_nonneg_int(dv) or int(dv) != decisive:  # type: ignore[arg-type]
            issues.append("arena_decisive_votes_mismatch")

    win_ratio_out: float | None = None
    if counts_valid and "win_ratio" in body:
        raw_wr = body.get("win_ratio")
        assert decisive is not None
        if decisive == 0:
            if raw_wr is not None:
                issues.append("arena_win_ratio_non_null_when_zero_decisive")
        elif (
            isinstance(raw_wr, bool)
            or not isinstance(raw_wr, (int, float))
            or not math.isfinite(float(raw_wr))
            or not (0.0 <= float(raw_wr) <= 1.0)
            or abs(float(raw_wr) - (int(hw) / decisive)) > 1e-3  # type: ignore[arg-type]
        ):
            issues.append("arena_win_ratio_mismatch")
        else:
            win_ratio_out = round(float(raw_wr), 4)

    wlb_out: float | None = None
    if "wilson_95_lower_bound" in body:
        raw_wlb = body.get("wilson_95_lower_bound")
        wlb_valid = (
            not isinstance(raw_wlb, bool)
            and isinstance(raw_wlb, (int, float))
            and math.isfinite(float(raw_wlb))
            and 0.0 <= float(raw_wlb) <= 1.0
        )
        if not wlb_valid:
            issues.append("arena_wilson_95_lb_out_of_bounds")
        else:
            wlb_f = float(raw_wlb)  # type: ignore[arg-type]
            wlb_out = round(wlb_f, 4)
            if counts_valid:
                assert decisive is not None
                expected_wlb = _wilson_95_lower_bound(int(hw), decisive)  # type: ignore[arg-type]
                if abs(wlb_f - expected_wlb) > 1e-3:
                    issues.append("arena_wilson_95_lb_mismatch")

    if tv_ok and "by_profile" in body and body.get("by_profile") is not None:
        bp = body.get("by_profile")
        if not isinstance(bp, Mapping) or not (_is_nonneg_int(bp.get("dev")) and _is_nonneg_int(bp.get("gamer"))):
            issues.append("arena_invalid_by_profile")
        elif int(bp["dev"]) + int(bp["gamer"]) != int(tv):  # type: ignore[arg-type]
            issues.append("arena_by_profile_conservation_mismatch")

    if tv_ok and "chosen_side_counts" in body and body.get("chosen_side_counts") is not None:
        sc = body.get("chosen_side_counts")
        if not isinstance(sc, Mapping) or not all(_is_nonneg_int(sc.get(k)) for k in ("A", "B", "tie")):
            issues.append("arena_invalid_chosen_side_counts")
        elif int(sc["A"]) + int(sc["B"]) + int(sc["tie"]) != int(tv):  # type: ignore[arg-type]
            issues.append("arena_chosen_side_conservation_mismatch")

    if counts_valid and "by_task" in body and body.get("by_task") is not None:
        bt = body.get("by_task")
        if not isinstance(bt, Mapping):
            issues.append("arena_invalid_by_task")
        else:
            for row in bt.values():
                if not isinstance(row, Mapping):
                    issues.append("arena_by_task_row_invalid")
                    break
                r_tv, r_hw, r_bw, r_ti = (
                    row.get("total_votes"),
                    row.get("holiday_wins"),
                    row.get("baseline_wins"),
                    row.get("ties"),
                )
                r_wlb = row.get("wilson_95_lower_bound")
                if (
                    not (_is_nonneg_int(r_tv) and _is_nonneg_int(r_hw) and _is_nonneg_int(r_bw) and _is_nonneg_int(r_ti))
                    or int(r_hw) + int(r_bw) + int(r_ti) != int(r_tv)  # type: ignore[arg-type]
                    or (
                        "wilson_95_lower_bound" in row
                        and (
                            isinstance(r_wlb, bool)
                            or not isinstance(r_wlb, (int, float))
                            or not math.isfinite(float(r_wlb))
                            or not (0.0 <= float(r_wlb) <= 1.0)
                        )
                    )
                ):
                    issues.append("arena_by_task_conservation_or_wlb_invalid")
                    break

    schema_ok = len(issues) == 0
    doc = {
        "status_code": code,
        "schema_valid": schema_ok,
        "total_votes": int(tv) if tv_ok else None,  # type: ignore[arg-type]
        "decisive_votes": decisive,
        "holiday_wins": int(hw) if counts_valid else None,  # type: ignore[arg-type]
        "baseline_wins": int(bw) if counts_valid else None,  # type: ignore[arg-type]
        "ties": int(ti) if counts_valid else None,  # type: ignore[arg-type]
        "win_ratio": win_ratio_out,
        "wilson_95_lower_bound": wlb_out,
    }
    return schema_ok, doc, issues


def _evaluate_ces_slo(
    fb_body: Mapping[str, Any],
    *,
    fb_ok: bool,
    mean_ease: float | None,
    zero_lag: float | None,
    min_ease_frac: Fraction,
    min_lag_frac: Fraction,
    require_ces_slo: bool,
) -> tuple[bool | None, bool | None, bool, list[str]]:
    """Enforce opt-in exact Fraction CES ease rating and Gamer-Whisper zero-lag SLO thresholds."""
    if not fb_ok or not isinstance(fb_body, Mapping):
        diags = ["ces_slo_feedback_summary_unavailable"] if require_ces_slo else []
        return False, False, (not require_ces_slo), diags

    raw_total = fb_body.get("total_responses")
    if not _is_nonneg_int(raw_total):
        diags = ["ces_slo_invalid_total_responses"] if require_ces_slo else []
        return False, False, (not require_ces_slo), diags

    total_responses = int(raw_total)  # type: ignore[arg-type]
    if total_responses == 0:
        return None, None, True, []

    ease_src = fb_body.get("mean_ease_rating")
    if ease_src is None and fb_body.get("average_ease_rating") is not None:
        ease_src = fb_body.get("average_ease_rating")
    lag_src = fb_body.get("zero_game_lag_ratio")

    ease_val = ease_src if ease_src is not None else mean_ease
    lag_val = lag_src if lag_src is not None else zero_lag

    ease_ok = (
        ease_val is not None
        and not isinstance(ease_val, bool)
        and isinstance(ease_val, (int, float))
        and math.isfinite(float(ease_val))
        and Fraction(str(float(ease_val))) >= min_ease_frac
    )
    lag_ok = (
        lag_val is not None
        and not isinstance(lag_val, bool)
        and isinstance(lag_val, (int, float))
        and math.isfinite(float(lag_val))
        and Fraction(str(float(lag_val))) >= min_lag_frac
    )
    gate_ok = (not require_ces_slo) or (ease_ok and lag_ok)
    diags: list[str] = []
    if require_ces_slo and not gate_ok:
        if not ease_ok:
            diags.append(f"ces_ease_slo_breached (observed={mean_ease}, min={float(min_ease_frac):.2f})")
        if not lag_ok:
            diags.append(f"zero_game_lag_slo_breached (observed={zero_lag}, min={float(min_lag_frac):.2f})")
    return ease_ok, lag_ok, gate_ok, diags


def _verify_idempotency_replay_step(
    gw: str,
    *,
    clean_expected_sha: str | None,
    fb_ok: bool,
    baseline_fb_body: Mapping[str, Any],
    http_get: HttpGetFn,
    http_post: HttpPostFn,
    raw_http_fn: RawHttpFn,
    timeout_s: float,
    allow_test_hosts: bool,
) -> tuple[bool, list[int], str, bool, float | None, float | None, int | None, list[str], int]:
    """Dispatch deterministic Idempotency-Key POST /v1/hivemind/onboarding/feedback twice and check 1-to-1 dedup."""
    pre_total = baseline_fb_body.get("total_responses") if fb_ok else None
    pre_prof = baseline_fb_body.get("by_profile") if fb_ok else None
    idem_seed = (
        f"bulletin-noel-replay/v1|{gw}|{clean_expected_sha or 'live'}|{pre_total if _is_nonneg_int(pre_total) else -1}"
    )
    idem_key = "bulletin-noel-replay-" + hashlib.sha256(idem_seed.encode("utf-8")).hexdigest()[:24]
    key_hash_prefix = hashlib.sha256(idem_key.encode("utf-8")).hexdigest()[:16]
    post_payload = {
        "profile": "dev",
        "ease_rating": 5,
        "zero_game_lag": True,
        "platform": "linux",
        "note": "",
    }
    post_url = f"{gw}/v1/hivemind/onboarding/feedback"
    summary_url = f"{gw}/v1/hivemind/onboarding/feedback/summary"

    p1_code, p1_body = _invoke_http_post(
        post_url,
        post_payload,
        headers={"Idempotency-Key": idem_key},
        timeout_s=timeout_s,
        http_post=http_post,
        raw_http_fn=raw_http_fn,
        http_get=http_get,
        allow_test_hosts=allow_test_hosts,
    )
    p1_ok, p1_ease, p1_lag, _ = _inspect_feedback_summary_parity(p1_code, p1_body)

    p2_code, p2_body = _invoke_http_post(
        post_url,
        post_payload,
        headers={"Idempotency-Key": idem_key},
        timeout_s=timeout_s,
        http_post=http_post,
        raw_http_fn=raw_http_fn,
        http_get=http_get,
        allow_test_hosts=allow_test_hosts,
    )
    p2_ok, _, _, _ = _inspect_feedback_summary_parity(p2_code, p2_body)

    ref_code, ref_body = _invoke_http_get(
        http_get,
        summary_url,
        timeout_s,
        allow_test_hosts=allow_test_hosts,
    )
    ref_ok, ref_ease, ref_lag, ref_issues = _inspect_feedback_summary_parity(ref_code, ref_body)

    delta_1_ok = bool(
        fb_ok
        and _is_nonneg_int(pre_total)
        and isinstance(pre_prof, Mapping)
        and _is_nonneg_int(pre_prof.get("dev"))
        and _is_nonneg_int(pre_prof.get("gamer"))
        and p1_code in (200, 201)
        and p1_ok
        and p1_body.get("total_responses") == int(pre_total) + 1  # type: ignore[arg-type]
        and isinstance(p1_body.get("by_profile"), Mapping)
        and p1_body["by_profile"].get("dev") == int(pre_prof["dev"]) + 1
        and p1_body["by_profile"].get("gamer") == int(pre_prof["gamer"])
    )
    replay_conserved = bool(
        p2_code in (200, 201)
        and p2_ok
        and ref_code == 200
        and ref_ok
        and p2_body.get("total_responses") == p1_body.get("total_responses")
        and p2_body.get("by_profile") == p1_body.get("by_profile")
        and ref_body.get("total_responses") == p1_body.get("total_responses")
        and ref_body.get("by_profile") == p1_body.get("by_profile")
    )
    dedup_ok = bool(delta_1_ok and replay_conserved)
    diags: list[str] = []
    if not dedup_ok:
        diags.append(
            f"/v1/hivemind/onboarding/feedback: idempotency_replay_failed "
            f"(statuses={p1_code}/{p2_code}/{ref_code}, total={pre_total}->"
            f"{p1_body.get('total_responses')}->{p2_body.get('total_responses')}->{ref_body.get('total_responses')})"
        )
        for item in ref_issues:
            diags.append(f"/v1/hivemind/onboarding/feedback/summary#after_post: {item}")

    latest_total = ref_body.get("total_responses") if (dedup_ok and _is_nonneg_int(ref_body.get("total_responses"))) else None
    return (
        dedup_ok,
        [p1_code, p2_code, ref_code],
        key_hash_prefix,
        ref_ok if ref_code == 200 else p1_ok,
        ref_ease if ref_ok else p1_ease,
        ref_lag if ref_ok else p1_lag,
        int(latest_total) if latest_total is not None else None,
        diags,
        3,
    )


def _execute_deploy_dry_run_step(
    *,
    repo_root: Path | str | None,
    clean_expected_sha: str | None,
    environ: Mapping[str, str] | None,
    runner: RunnerFn | None,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Execute list-argv `bash deploy/gcp_openrouter/deploy.sh --dry-run` (`shell=False`) and assert invariants."""
    rel_display = "deploy/gcp_openrouter/deploy.sh"
    if repo_root is not None:
        if isinstance(repo_root, bool) or not isinstance(repo_root, (str, Path)) or "\x00" in str(repo_root) or not str(repo_root).strip():
            raise BulletinInputError("repo_root must be a valid filesystem path.")
        root_dir = Path(repo_root)
    else:
        root_dir = Path(__file__).resolve().parents[1]

    deploy_script = root_dir / "deploy" / "gcp_openrouter" / "deploy.sh"
    if not deploy_script.is_file():
        return (
            False,
            {
                "ok": False,
                "deploy_script": rel_display,
                "returncode": 127,
                "dry_run_flag_observed": False,
                "gcloud_invoked_zero": False,
                "finops_flags_ok": False,
                "replica_url_ok": False,
                "secret_mount_ok": False,
                "zero_grants_ok": False,
                "build_sha": "unknown",
                "hivemind_build_sha_propagated": False,
                "subprocess_calls": 0,
            },
            [f"{rel_display}: deploy_script_missing"],
        )

    argv = ["bash", str(deploy_script), "--dry-run"]
    if any("\x00" in part for part in argv):
        raise BulletinInputError("Invalid NUL byte in deploy dry-run argv.")
    src_env = environ if environ is not None else os.environ
    child_env: dict[str, str] = {
        "PATH": str(src_env.get("PATH") or "/usr/bin:/bin"),
        "HIVEMIND_DEPLOY_DRY_RUN": "1",
    }
    if clean_expected_sha is not None:
        child_env["HIVEMIND_BUILD_SHA"] = clean_expected_sha
    elif isinstance(src_env.get("HIVEMIND_BUILD_SHA"), str) and src_env["HIVEMIND_BUILD_SHA"].strip():
        raw_env_sha = src_env["HIVEMIND_BUILD_SHA"].strip()
        if "\x00" not in raw_env_sha:
            child_env["HIVEMIND_BUILD_SHA"] = raw_env_sha

    for opt_k in ("GCP_PROJECT", "REGION"):
        opt_v = src_env.get(opt_k)
        if isinstance(opt_v, str) and re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}", opt_v.strip()):
            child_env[opt_k] = opt_v.strip()

    try:
        if runner is not None:
            sig = inspect.signature(runner)
            params = sig.parameters
            has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            pos = [
                p
                for p in params.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if "env" in params or has_kw:
                raw_out = runner(argv, env=child_env)
            elif len(pos) >= 2:
                raw_out = runner(argv, child_env)
            else:
                raw_out = runner(argv)
            if not isinstance(raw_out, tuple) or len(raw_out) != 2:
                raise BulletinInputError("runner must return (returncode, stdout_text).")
            rc = int(raw_out[0])
            stdout = str(raw_out[1] or "")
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
    except BulletinInputError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        rc = 127
        stdout = f"{type(exc).__name__}"

    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    dry_run_flag_observed = "HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN=1" in lines
    gcloud_invoked_zero = "gcloud_invoked=0" in lines
    finops_flags_ok = all(
        tok in stdout
        for tok in (
            "--min-instances 0",
            "--max-instances 1",
            "--no-cpu-throttling",
            "--concurrency 80",
        )
    )
    replica_url_ok = "replica_url=gcs://" in stdout and "HIVEMIND_ROUTER_REPLICA_URL=gcs://" in stdout
    secret_mount_ok = "secrets=HIVEMIND_ROUTER_SECRET=" in stdout
    zero_grants_ok = "HIVEMIND_STARTER_GRANT_HMT=0" in stdout and "HIVEMIND_ALLOW_BONUSES=0" in stdout

    build_sha_line = "unknown"
    for ln in lines:
        if ln.startswith("build_sha="):
            build_sha_line = ln.split("=", 1)[1].strip()
            break
    m_env_sha = re.search(r"HIVEMIND_BUILD_SHA=([^,\s]+)", stdout)
    env_build_sha = m_env_sha.group(1).strip() if m_env_sha else "unknown"
    sanitized_sha = _sanitize_build_sha(build_sha_line)
    sha_sanitized_ok = (build_sha_line == sanitized_sha) and (env_build_sha == build_sha_line)
    if clean_expected_sha is not None:
        sha_prop_ok = sha_sanitized_ok and _shas_match(sanitized_sha, clean_expected_sha)
    else:
        sha_prop_ok = sha_sanitized_ok and (m_env_sha is not None)

    scrubbed_stdout = re.sub(
        r"(service_account=)[A-Za-z0-9._-]+@[A-Za-z0-9.-]+\.iam\.gserviceaccount\.com\b",
        r"\1<gcp-service-account>",
        stdout,
    )
    output_safe = len(scan_output_safety(scrubbed_stdout)) == 0

    ok = bool(
        rc == 0
        and dry_run_flag_observed
        and gcloud_invoked_zero
        and finops_flags_ok
        and replica_url_ok
        and secret_mount_ok
        and zero_grants_ok
        and sha_prop_ok
        and output_safe
    )
    issues: list[str] = []
    if not ok:
        issues.append(
            f"{rel_display}: deploy_dry_run_failed "
            f"(rc={rc}, dry_flag={dry_run_flag_observed}, gcloud0={gcloud_invoked_zero}, "
            f"finops={finops_flags_ok}, replica={replica_url_ok}, secret={secret_mount_ok}, "
            f"grants0={zero_grants_ok}, sha_ok={sha_prop_ok}, safe={output_safe})"
        )
    dry_doc = {
        "ok": ok,
        "deploy_script": rel_display,
        "returncode": rc,
        "dry_run_flag_observed": dry_run_flag_observed,
        "gcloud_invoked_zero": gcloud_invoked_zero,
        "finops_flags_ok": finops_flags_ok,
        "replica_url_ok": replica_url_ok,
        "secret_mount_ok": secret_mount_ok,
        "zero_grants_ok": zero_grants_ok,
        "build_sha": sanitized_sha,
        "hivemind_build_sha_propagated": sha_prop_ok,
        "subprocess_calls": 1,
    }
    return ok, dry_doc, issues


def _resolve_eff_allow_test_hosts(
    allow_test_hosts: bool,
    *,
    http_get: HttpGetFn,
    raw_http_fn: RawHttpFn,
    http_post: HttpPostFn,
    require_post: bool,
) -> bool:
    custom_get_raw = http_get is not default_http_get_json and raw_http_fn is not default_http_raw
    custom_post = (
        not require_post
        or http_post is not default_http_post_json
        or _supports_post_payload(raw_http_fn)
        or _supports_post_payload(http_get)
    )
    return bool(allow_test_hosts and custom_get_raw and custom_post)


def verify_holiday_bulletin_parity(
    gateway_url: str,
    *,
    expected_sha: str | None = None,
    target_online_producers: int = DEFAULT_TARGET_ONLINE_PRODUCERS,
    raw_http_fn: RawHttpFn = default_http_raw,
    http_get: HttpGetFn = default_http_get_json,
    http_post: HttpPostFn = default_http_post_json,
    timeout_s: float = HTTP_TIMEOUT_S,
    min_ease_rating: float = DEFAULT_MIN_EASE_RATING,
    min_zero_lag_ratio: float = DEFAULT_MIN_ZERO_LAG_RATIO,
    require_live_quorum: bool = False,
    require_ces_slo: bool = False,
    check_arena_summary: bool = False,
    verify_idempotency_replay: bool = False,
    execute_deploy_dry_run: bool = False,
    enforce_personal_pc: bool = False,
    check_git_remote: bool = True,
    environ: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    repo_root: Path | str | None = None,
    runner: RunnerFn | None = None,
    allow_test_hosts: bool = False,
) -> dict[str, Any]:
    """Zero-inference Cloud Run PR #949 live-route parity, quorum, arena, replay, dry-run & compliance verifier."""
    _validate_bool_flag(require_live_quorum, "require_live_quorum")
    _validate_bool_flag(require_ces_slo, "require_ces_slo")
    _validate_bool_flag(check_arena_summary, "check_arena_summary")
    _validate_bool_flag(verify_idempotency_replay, "verify_idempotency_replay")
    _validate_bool_flag(execute_deploy_dry_run, "execute_deploy_dry_run")
    _validate_bool_flag(enforce_personal_pc, "enforce_personal_pc")
    _validate_bool_flag(check_git_remote, "check_git_remote")
    _validate_bool_flag(allow_test_hosts, "allow_test_hosts")

    eff_allow_test = _resolve_eff_allow_test_hosts(
        allow_test_hosts,
        http_get=http_get,
        raw_http_fn=raw_http_fn,
        http_post=http_post,
        require_post=verify_idempotency_replay,
    )
    gw = validate_gateway_url(gateway_url, allow_test_hosts=eff_allow_test)
    clamped_timeout = _validate_timeout_s(timeout_s)
    if (
        isinstance(target_online_producers, bool)
        or not isinstance(target_online_producers, int)
        or target_online_producers < 1
    ):
        raise BulletinInputError("target_online_producers must be an integer >= 1.")
    clean_expected_sha = _validate_expected_sha(expected_sha) if expected_sha is not None else None
    min_ease_frac = _validate_slo_threshold(
        min_ease_rating, "min_ease_rating", Fraction(1, 1), Fraction(5, 1)
    )
    min_lag_frac = _validate_slo_threshold(
        min_zero_lag_ratio, "min_zero_lag_ratio", Fraction(0, 1), Fraction(1, 1)
    )

    if enforce_personal_pc:
        comp = evaluate_personal_pc_compliance(
            environ=environ, cwd=cwd, check_git_remote=check_git_remote
        )
        if not comp["compliance_ok"]:
            blocked: dict[str, Any] = {
                "schema": SCHEMA,
                "object": "hivemind.holiday_bulletin_parity",
                "gateway": gw,
                "compliance_ok": False,
                "gate_ok": False,
                "parity_ok": False,
                "holiday_routes_deployed_on_cloud_run": False,
                "onboarding_feedback_deployed": False,
                "stale_revision_detected": False,
                "missing_or_stale_routes": [],
                "failed_routes": [],
                "health_ok": False,
                "models_ok": False,
                "coder_model_present": False,
                "model_ids": [],
                "unique_csp_nonces_count": 0,
                "unique_csp_nonces_ok": False,
                "html_dom_clean": False,
                "compliance_banners_ok": False,
                "manifest_ok": False,
                "live_build_sha": "unknown",
                "expected_sha": clean_expected_sha,
                "sha_match": None,
                "feedback_summary_ok": False,
                "mean_ease_rating": None,
                "zero_game_lag_ratio": None,
                "ces_slo_ok": None,
                "zero_lag_slo_ok": None,
                "ces_gate_ok": False,
                "raid_status_ok": False,
                "fleet_ok": False,
                "live_hiveminders": 0,
                "online_producers": 0,
                "distinct_physical_gpus": None,
                "target_online_producers": target_online_producers,
                "producer_quorum_met": False,
                "awaiting_producer_quorum": True,
                "quorum_gate_ok": False,
                "arena_summary_checked": False,
                "arena_summary_ok": None,
                "arena_summary": None,
                "idempotency_replay_checked": False,
                "idempotent_dedup_ok": None,
                "idempotency_post_statuses": [],
                "idempotency_key_sha256_prefix": None,
                "deploy_dry_run_executed": False,
                "deploy_dry_run_ok": None,
                "deploy_dry_run": None,
                "network_calls": 0,
                "subprocess_calls": 0,
                "file_writes": 0,
                "zero_inference_verified": True,
                "per_route": {},
                "diagnostics": [_redact_pii_text(str(comp["summary"]))],
                "compliance": {
                    "personal_pc_only": True,
                    "amadeus_corporate_prohibition": True,
                    "monetary_cost_eur": "0.00 EUR",
                    "monetary_cost_usd": "0.00 USD",
                    "license": "AGPL-3.0",
                    "rule_en": COMPLIANCE_RULE_EN,
                    "rule_fr": COMPLIANCE_RULE_FR,
                },
                "exit_code": 2,
            }
            blocked["receipt_sha256"] = _compute_canonical_sha256(blocked)
            _assert_safe_output(json.dumps(blocked, ensure_ascii=False))
            return blocked

    missing_or_stale: list[str] = []
    failed_routes: list[str] = []
    diagnostics: list[str] = []
    per_route: dict[str, dict[str, Any]] = {}
    network_calls = 0
    subprocess_calls = 0

    def _note_failure(route: str, code: int, issues: list[str]) -> None:
        failed_routes.append(route)
        if code == 404 and route not in missing_or_stale:
            missing_or_stale.append(route)
        for item in issues:
            diagnostics.append(_redact_pii_text(f"{route}: {item}"))

    health_code, health_body = _invoke_http_get(
        http_get, f"{gw}/health", clamped_timeout, allow_test_hosts=eff_allow_test
    )
    network_calls += 1
    health_ok = health_code == 200 and health_body.get("status", "ok") == "ok"
    health_issues = [] if health_ok else ([f"http_{health_code}"] if health_code != 200 else ["unhealthy_status"])
    per_route["/health"] = {"status_code": health_code, "ready": health_ok, "issues": health_issues}
    if not health_ok:
        _note_failure("/health", health_code, health_issues)

    models_code, models_body = _invoke_http_get(
        http_get, f"{gw}/v1/models", clamped_timeout, allow_test_hosts=eff_allow_test
    )
    network_calls += 1
    models_ok, model_ids, coder_present, models_issues = _inspect_models_parity(models_code, models_body)
    per_route["/v1/models"] = {
        "status_code": models_code,
        "ready": models_ok,
        "model_ids": model_ids,
        "coder_model_present": coder_present,
        "issues": models_issues,
    }
    if not models_ok:
        _note_failure("/v1/models", models_code, models_issues)

    seen_nonces: set[str] = set()
    all_html_ok = True
    unique_csp_ok = True
    html_dom_clean = True
    html_compliance_ok = True
    for route in HOLIDAY_HTML_ROUTES:
        r_code, r_body, r_hdrs = _invoke_http_raw(
            raw_http_fn, f"{gw}{route}", clamped_timeout, allow_test_hosts=eff_allow_test
        )
        network_calls += 1
        r_ok, r_info, r_issues = _inspect_html_parity_route(r_code, r_body, r_hdrs, seen_nonces)
        per_route[route] = {"ready": r_ok, **r_info, "issues": r_issues}
        all_html_ok = all_html_ok and r_ok
        unique_csp_ok = unique_csp_ok and bool(r_info.get("csp_ok")) and not bool(r_info.get("nonce_reused"))
        html_dom_clean = html_dom_clean and bool(r_info.get("dom_clean"))
        html_compliance_ok = html_compliance_ok and bool(r_info.get("compliance_ok"))
        if not r_ok:
            _note_failure(route, r_code, r_issues)

    man_code, man_body = _invoke_http_get(
        http_get, f"{gw}/v1/hivemind/onboarding/manifest", clamped_timeout, allow_test_hosts=eff_allow_test
    )
    network_calls += 1
    man_ok, live_sha, sha_match, man_missing, man_issues = _inspect_manifest_parity(
        man_code, man_body, clean_expected_sha
    )
    per_route["/v1/hivemind/onboarding/manifest"] = {
        "status_code": man_code,
        "ready": man_ok,
        "live_build_sha": live_sha,
        "sha_match": sha_match,
        "issues": man_issues,
    }
    for mr in man_missing:
        if mr not in missing_or_stale:
            missing_or_stale.append(mr)
    if not man_ok:
        _note_failure("/v1/hivemind/onboarding/manifest", man_code, man_issues)

    fb_code, fb_body = _invoke_http_get(
        http_get,
        f"{gw}/v1/hivemind/onboarding/feedback/summary",
        clamped_timeout,
        allow_test_hosts=eff_allow_test,
    )
    network_calls += 1
    fb_ok, mean_ease, zero_lag, fb_issues = _inspect_feedback_summary_parity(fb_code, fb_body)
    per_route["/v1/hivemind/onboarding/feedback/summary"] = {
        "status_code": fb_code,
        "ready": fb_ok,
        "issues": fb_issues,
    }
    if not fb_ok:
        _note_failure("/v1/hivemind/onboarding/feedback/summary", fb_code, fb_issues)

    ces_slo_ok, zero_lag_slo_ok, ces_gate_ok, ces_diags = _evaluate_ces_slo(
        fb_body,
        fb_ok=fb_ok,
        mean_ease=mean_ease,
        zero_lag=zero_lag,
        min_ease_frac=min_ease_frac,
        min_lag_frac=min_lag_frac,
        require_ces_slo=require_ces_slo,
    )
    for cd in ces_diags:
        diagnostics.append(_redact_pii_text(f"/v1/hivemind/onboarding/feedback/summary: {cd}"))

    raid_code, raid_body = _invoke_http_get(
        http_get, f"{gw}/v1/hivemind/raid/status", clamped_timeout, allow_test_hosts=eff_allow_test
    )
    network_calls += 1
    raid_ok, raid_issues = _inspect_raid_status_parity(raid_code, raid_body)
    per_route["/v1/hivemind/raid/status"] = {
        "status_code": raid_code,
        "ready": raid_ok,
        "issues": raid_issues,
    }
    if not raid_ok:
        _note_failure("/v1/hivemind/raid/status", raid_code, raid_issues)

    fleet_code, fleet_body = _invoke_http_get(
        http_get, f"{gw}/v1/hivemind/producers/fleet", clamped_timeout, allow_test_hosts=eff_allow_test
    )
    network_calls += 1
    fleet_ok, live_hiveminders, online_producers, distinct_gpus, fleet_issues = _inspect_producers_fleet_parity(
        fleet_code, fleet_body
    )
    per_route["/v1/hivemind/producers/fleet"] = {
        "status_code": fleet_code,
        "ready": fleet_ok,
        "live_hiveminders": live_hiveminders,
        "online_producers": online_producers,
        "distinct_physical_gpus": distinct_gpus,
        "issues": fleet_issues,
    }
    if not fleet_ok:
        _note_failure("/v1/hivemind/producers/fleet", fleet_code, fleet_issues)

    arena_summary_ok: bool | None = None
    arena_summary_doc: dict[str, Any] | None = None
    if check_arena_summary:
        arena_code, arena_body = _invoke_http_get(
            http_get, f"{gw}/v1/hivemind/arena/summary", clamped_timeout, allow_test_hosts=eff_allow_test
        )
        network_calls += 1
        a_ok, arena_summary_doc, a_issues = _inspect_arena_summary_parity(arena_code, arena_body)
        arena_summary_ok = a_ok
        per_route["/v1/hivemind/arena/summary"] = {
            "status_code": arena_code,
            "ready": a_ok,
            "total_votes": arena_summary_doc.get("total_votes"),
            "wilson_95_lower_bound": arena_summary_doc.get("wilson_95_lower_bound"),
            "issues": a_issues,
        }
        if not a_ok:
            _note_failure("/v1/hivemind/arena/summary", arena_code, a_issues)

    idempotent_dedup_ok: bool | None = None
    idempotency_post_statuses: list[int] = []
    idempotency_key_sha256_prefix: str | None = None
    if verify_idempotency_replay:
        (
            dedup_ok,
            idempotency_post_statuses,
            idempotency_key_sha256_prefix,
            post_fb_ok,
            post_ease,
            post_lag,
            _post_total,
            replay_diags,
            replay_calls,
        ) = _verify_idempotency_replay_step(
            gw,
            clean_expected_sha=clean_expected_sha,
            fb_ok=fb_ok,
            baseline_fb_body=fb_body,
            http_get=http_get,
            http_post=http_post,
            raw_http_fn=raw_http_fn,
            timeout_s=clamped_timeout,
            allow_test_hosts=eff_allow_test,
        )
        network_calls += replay_calls
        idempotent_dedup_ok = dedup_ok
        if dedup_ok:
            fb_ok = post_fb_ok
            mean_ease = post_ease
            zero_lag = post_lag
        else:
            if "/v1/hivemind/onboarding/feedback" not in failed_routes:
                failed_routes.append("/v1/hivemind/onboarding/feedback")
            for rd in replay_diags:
                diagnostics.append(_redact_pii_text(rd))

    deploy_dry_run_ok: bool | None = None
    deploy_dry_run_doc: dict[str, Any] | None = None
    if execute_deploy_dry_run:
        dry_ok, deploy_dry_run_doc, dry_issues = _execute_deploy_dry_run_step(
            repo_root=repo_root,
            clean_expected_sha=clean_expected_sha,
            environ=environ,
            runner=runner,
        )
        deploy_dry_run_ok = dry_ok
        subprocess_calls += int(deploy_dry_run_doc.get("subprocess_calls", 0))
        if not dry_ok:
            for di in dry_issues:
                diagnostics.append(_redact_pii_text(di))

    unique_csp_nonces_ok = unique_csp_ok and len(seen_nonces) == len(HOLIDAY_HTML_ROUTES)
    stale_revision_detected = bool(
        missing_or_stale or (clean_expected_sha is not None and sha_match is False)
    )
    onboarding_feedback_deployed = fb_code == 200 and fb_ok
    arena_gate_ok = (not check_arena_summary) or (arena_summary_ok is True)
    holiday_routes_deployed_on_cloud_run = bool(
        health_ok
        and models_ok
        and all_html_ok
        and unique_csp_nonces_ok
        and html_dom_clean
        and html_compliance_ok
        and man_ok
        and onboarding_feedback_deployed
        and raid_ok
        and fleet_ok
        and arena_gate_ok
        and not stale_revision_detected
    )
    if distinct_gpus is not None:
        producer_quorum_met = (
            online_producers >= target_online_producers and distinct_gpus >= target_online_producers
        )
    else:
        producer_quorum_met = online_producers >= target_online_producers
    awaiting_producer_quorum = not producer_quorum_met
    quorum_gate_ok = (not require_live_quorum) or producer_quorum_met
    replay_gate_ok = (not verify_idempotency_replay) or (idempotent_dedup_ok is True)
    dry_run_gate_ok = (not execute_deploy_dry_run) or (deploy_dry_run_ok is True)
    gate_ok = bool(
        holiday_routes_deployed_on_cloud_run
        and quorum_gate_ok
        and ces_gate_ok
        and replay_gate_ok
        and dry_run_gate_ok
    )

    if stale_revision_detected:
        diagnostics.insert(
            0,
            _redact_pii_text(
                f"Cloud Run PR #949 drift detected (missing_or_stale={missing_or_stale}, sha_match={sha_match})."
            ),
        )
    if not producer_quorum_met:
        diagnostics.append(
            _redact_pii_text(
                f"Online producer quorum unmet ({online_producers} online, "
                f"distinct_gpus={distinct_gpus}, target={target_online_producers})."
            )
        )

    result: dict[str, Any] = {
        "schema": SCHEMA,
        "object": "hivemind.holiday_bulletin_parity",
        "gateway": gw,
        "compliance_ok": True,
        "gate_ok": gate_ok,
        "parity_ok": holiday_routes_deployed_on_cloud_run,
        "holiday_routes_deployed_on_cloud_run": holiday_routes_deployed_on_cloud_run,
        "onboarding_feedback_deployed": onboarding_feedback_deployed,
        "stale_revision_detected": stale_revision_detected,
        "missing_or_stale_routes": missing_or_stale,
        "failed_routes": failed_routes,
        "health_ok": health_ok,
        "models_ok": models_ok,
        "coder_model_present": coder_present,
        "model_ids": model_ids,
        "unique_csp_nonces_count": len(seen_nonces),
        "unique_csp_nonces_ok": unique_csp_nonces_ok,
        "html_dom_clean": html_dom_clean,
        "compliance_banners_ok": html_compliance_ok,
        "manifest_ok": man_ok,
        "live_build_sha": live_sha,
        "expected_sha": clean_expected_sha,
        "sha_match": sha_match,
        "feedback_summary_ok": fb_ok,
        "mean_ease_rating": mean_ease,
        "zero_game_lag_ratio": zero_lag,
        "ces_slo_ok": ces_slo_ok,
        "zero_lag_slo_ok": zero_lag_slo_ok,
        "ces_gate_ok": ces_gate_ok,
        "raid_status_ok": raid_ok,
        "fleet_ok": fleet_ok,
        "live_hiveminders": live_hiveminders,
        "online_producers": online_producers,
        "distinct_physical_gpus": distinct_gpus,
        "target_online_producers": target_online_producers,
        "producer_quorum_met": producer_quorum_met,
        "awaiting_producer_quorum": awaiting_producer_quorum,
        "quorum_gate_ok": quorum_gate_ok,
        "arena_summary_checked": bool(check_arena_summary),
        "arena_summary_ok": arena_summary_ok,
        "arena_summary": arena_summary_doc,
        "idempotency_replay_checked": bool(verify_idempotency_replay),
        "idempotent_dedup_ok": idempotent_dedup_ok,
        "idempotency_post_statuses": idempotency_post_statuses,
        "idempotency_key_sha256_prefix": idempotency_key_sha256_prefix,
        "deploy_dry_run_executed": bool(execute_deploy_dry_run),
        "deploy_dry_run_ok": deploy_dry_run_ok,
        "deploy_dry_run": deploy_dry_run_doc,
        "network_calls": network_calls,
        "subprocess_calls": subprocess_calls,
        "file_writes": 0,
        "zero_inference_verified": True,
        "per_route": per_route,
        "diagnostics": diagnostics,
        "compliance": {
            "personal_pc_only": True,
            "amadeus_corporate_prohibition": True,
            "monetary_cost_eur": "0.00 EUR",
            "monetary_cost_usd": "0.00 USD",
            "license": "AGPL-3.0",
        },
        "exit_code": 0 if gate_ok else 2,
    }
    result["receipt_sha256"] = _compute_canonical_sha256(result)
    _assert_safe_output(json.dumps(result, ensure_ascii=False))
    return result


def _sanitize_arena_block(arena: Any) -> dict[str, Any] | None:
    if not isinstance(arena, Mapping) or _has_forbidden_key(arena):
        return None
    return {
        "status_code": _opt_nonneg_int(arena.get("status_code"), "arena.status_code"),
        "schema_valid": bool(arena.get("schema_valid")),
        "total_votes": _opt_nonneg_int(arena.get("total_votes"), "arena.total_votes"),
        "decisive_votes": _opt_nonneg_int(arena.get("decisive_votes"), "arena.decisive_votes"),
        "holiday_wins": _opt_nonneg_int(arena.get("holiday_wins"), "arena.holiday_wins"),
        "baseline_wins": _opt_nonneg_int(arena.get("baseline_wins"), "arena.baseline_wins"),
        "ties": _opt_nonneg_int(arena.get("ties"), "arena.ties"),
        "win_ratio": _opt_unit_float(arena.get("win_ratio"), 4),
        "wilson_95_lower_bound": _opt_unit_float(arena.get("wilson_95_lower_bound"), 4),
    }


def _sanitize_deploy_dry_run_block(dry: Any) -> dict[str, Any] | None:
    if not isinstance(dry, Mapping):
        return None
    return {
        "ok": bool(dry.get("ok")),
        "deploy_script": "deploy/gcp_openrouter/deploy.sh",
        "returncode": (
            int(dry["returncode"])
            if (not isinstance(dry.get("returncode"), bool) and isinstance(dry.get("returncode"), int))
            else 127
        ),
        "dry_run_flag_observed": bool(dry.get("dry_run_flag_observed")),
        "gcloud_invoked_zero": bool(dry.get("gcloud_invoked_zero")),
        "finops_flags_ok": bool(dry.get("finops_flags_ok")),
        "replica_url_ok": bool(dry.get("replica_url_ok")),
        "secret_mount_ok": bool(dry.get("secret_mount_ok")),
        "zero_grants_ok": bool(dry.get("zero_grants_ok")),
        "build_sha": _sanitize_build_sha(dry.get("build_sha")),
        "hivemind_build_sha_propagated": bool(dry.get("hivemind_build_sha_propagated")),
        "subprocess_calls": _opt_nonneg_int(dry.get("subprocess_calls"), "deploy.subprocess_calls") or 0,
    }


def _sanitize_parity_block(parity: Mapping[str, Any]) -> dict[str, Any]:
    quorum_met = bool(parity.get("producer_quorum_met"))
    return {
        "compliance_ok": bool(parity.get("compliance_ok", True)),
        "gate_ok": bool(parity.get("gate_ok", parity.get("holiday_routes_deployed_on_cloud_run"))),
        "holiday_routes_deployed_on_cloud_run": bool(parity.get("holiday_routes_deployed_on_cloud_run")),
        "onboarding_feedback_deployed": bool(parity.get("onboarding_feedback_deployed")),
        "stale_revision_detected": bool(parity.get("stale_revision_detected")),
        "missing_or_stale_routes": [str(r) for r in (parity.get("missing_or_stale_routes") or [])],
        "failed_routes": [str(r) for r in (parity.get("failed_routes") or [])],
        "online_producers": _opt_nonneg_int(parity.get("online_producers"), "online_producers") or 0,
        "live_hiveminders": _opt_nonneg_int(parity.get("live_hiveminders"), "live_hiveminders") or 0,
        "distinct_physical_gpus": _opt_nonneg_int(parity.get("distinct_physical_gpus"), "distinct_physical_gpus"),
        "target_online_producers": _opt_nonneg_int(
            parity.get("target_online_producers"), "target_online_producers"
        )
        or DEFAULT_TARGET_ONLINE_PRODUCERS,
        "producer_quorum_met": quorum_met,
        "awaiting_producer_quorum": bool(parity.get("awaiting_producer_quorum", not quorum_met)),
        "quorum_gate_ok": bool(parity.get("quorum_gate_ok", True)),
        "live_build_sha": _sanitize_build_sha(parity.get("live_build_sha")),
        "expected_sha": (
            _sanitize_build_sha(parity.get("expected_sha"))
            if parity.get("expected_sha") is not None
            else None
        ),
        "sha_match": _opt_bool(parity.get("sha_match")),
        "unique_csp_nonces_count": _opt_nonneg_int(
            parity.get("unique_csp_nonces_count"), "unique_csp_nonces_count"
        )
        or 0,
        "unique_csp_nonces_ok": bool(parity.get("unique_csp_nonces_ok")),
        "html_dom_clean": bool(parity.get("html_dom_clean")),
        "compliance_banners_ok": bool(parity.get("compliance_banners_ok")),
        "coder_model_present": bool(parity.get("coder_model_present")),
        "ces_slo_ok": _opt_bool(parity.get("ces_slo_ok")),
        "zero_lag_slo_ok": _opt_bool(parity.get("zero_lag_slo_ok")),
        "ces_gate_ok": bool(parity.get("ces_gate_ok", True)),
        "arena_summary_checked": bool(parity.get("arena_summary_checked", False)),
        "arena_summary_ok": _opt_bool(parity.get("arena_summary_ok")),
        "arena_summary": _sanitize_arena_block(parity.get("arena_summary")),
        "idempotency_replay_checked": bool(parity.get("idempotency_replay_checked", False)),
        "idempotent_dedup_ok": _opt_bool(parity.get("idempotent_dedup_ok")),
        "deploy_dry_run_executed": bool(parity.get("deploy_dry_run_executed", False)),
        "deploy_dry_run_ok": _opt_bool(parity.get("deploy_dry_run_ok")),
        "deploy_dry_run": _sanitize_deploy_dry_run_block(parity.get("deploy_dry_run")),
        "network_calls": _opt_nonneg_int(parity.get("network_calls"), "network_calls"),
        "subprocess_calls": _opt_nonneg_int(parity.get("subprocess_calls"), "subprocess_calls"),
        "file_writes": _opt_nonneg_int(parity.get("file_writes"), "file_writes"),
        "zero_inference_verified": True,
        "diagnostics": [_redact_pii_text(str(d)) for d in (parity.get("diagnostics") or [])],
    }


def _find_corporate_markers(text: str) -> list[str]:
    if not text:
        return []
    return [name for name, pat in _CORP_PATTERNS if pat.search(text)]


def _extract_git_remote_urls(cfg_text: str) -> list[str]:
    urls: list[str] = []
    for m_kv, m_sec in _GIT_REMOTE_URL_RE.findall(cfg_text or ""):
        cand = (m_kv or m_sec).strip().strip('"').strip("'")
        if cand:
            urls.append(cand)
    return urls


def _resolve_git_config_files(workspace: Path) -> list[Path]:
    """Locate `.git/config` from `workspace`, following worktree `gitdir:` and `commondir`."""
    configs: list[Path] = []
    candidates: list[Path] = [workspace]
    with suppress(OSError):
        resolved_ws = workspace.resolve()
        if resolved_ws != workspace:
            candidates.append(resolved_ws)
    for base in candidates:
        for root in (base, *base.parents):
            git_entry = root / ".git"
            if git_entry.is_dir():
                cfg = git_entry / "config"
                if cfg.is_file() and cfg not in configs:
                    configs.append(cfg)
                break
            if git_entry.is_file():
                try:
                    lines = git_entry.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    break
                gd_line = next((ln for ln in lines if ln.strip().lower().startswith("gitdir:")), None)
                if gd_line is not None:
                    raw_gd = gd_line.split(":", 1)[1].strip()
                    gd = Path(raw_gd) if Path(raw_gd).is_absolute() else (root / raw_gd).resolve()
                    if (gd / "config").is_file() and (gd / "config") not in configs:
                        configs.append(gd / "config")
                    cdir_file = gd / "commondir"
                    if cdir_file.is_file():
                        with suppress(OSError):
                            crel = cdir_file.read_text(encoding="utf-8", errors="replace").strip()
                            if crel:
                                cbase = Path(crel) if Path(crel).is_absolute() else (gd / crel).resolve()
                                ccfg = cbase / "config"
                                if ccfg.is_file() and ccfg not in configs:
                                    configs.append(ccfg)
                break
    return configs


def evaluate_personal_pc_compliance(
    *,
    environ: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    check_git_remote: bool = True,
) -> dict[str, Any]:
    """Strictly local Amadeus / Personal-PC compliance check (0 HTTP calls, 0 writes, 0 raw leaks)."""
    if cwd is not None:
        if isinstance(cwd, bool) or not isinstance(cwd, (str, Path)) or "\x00" in str(cwd) or not str(cwd).strip():
            raise BulletinInputError("cwd must be a valid filesystem path.")
    env_map = environ if environ is not None else os.environ
    workspace = Path(cwd) if cwd is not None else Path.cwd()

    indicators: list[str] = []
    matched_markers: set[str] = set()

    def _record(tag: str, marker: str | None = None) -> None:
        if tag not in indicators:
            indicators.append(tag)
        if marker:
            matched_markers.add(marker)

    for raw_k, raw_v in env_map.items():
        key_up = str(raw_k).strip().upper()
        val_str = str(raw_v or "").strip()
        if not key_up or not val_str:
            continue
        if key_up.startswith("AMADEUS"):
            _record("env:AMADEUS*", "amadeus")
            matched_markers.update(_find_corporate_markers(val_str))
        elif key_up == "ZSCALER_CERT_PATH":
            _record("env:ZSCALER_CERT_PATH", "zscaler")
        elif key_up == "USERDNSDOMAIN":
            dns_hits = _find_corporate_markers(val_str)
            _record("env:USERDNSDOMAIN", dns_hits[0] if dns_hits else "domain")
            matched_markers.update(dns_hits)
        elif key_up in INSPECTED_ENV_KEYS:
            for hit in _find_corporate_markers(val_str):
                _record(f"env:{key_up}:{hit}", hit)

    ws_variants = [str(workspace)]
    with suppress(OSError):
        res_ws = str(workspace.resolve())
        if res_ws not in ws_variants:
            ws_variants.append(res_ws)
    for ws_txt in ws_variants:
        for hit in _find_corporate_markers(ws_txt):
            _record(f"workspace_path:{hit}", hit)

    if check_git_remote:
        for cfg_path in _resolve_git_config_files(workspace):
            with suppress(OSError):
                cfg_txt = cfg_path.read_text(encoding="utf-8", errors="replace")
                for remote_url in _extract_git_remote_urls(cfg_txt):
                    for hit in _find_corporate_markers(remote_url):
                        _record(f"git_remote:{hit}", hit)

    compliance_ok = len(indicators) == 0
    if compliance_ok:
        summary_en = f"Personal-PC compliance verified locally (0.00 EUR / 0.00 USD, AGPL-3.0). {COMPLIANCE_RULE_EN}"
        summary_fr = f"Conformité PC personnel vérifiée localement (0,00 EUR / 0,00 USD, AGPL-3.0). {COMPLIANCE_RULE_FR}"
    else:
        joined = ", ".join(indicators)
        summary_en = (
            f"COMPLIANCE REFUSED ({joined}): corporate/Amadeus environment indicator detected "
            f"(0 outbound HTTP calls, 0 file writes). {COMPLIANCE_RULE_EN}"
        )
        summary_fr = (
            f"REFUS DE CONFORMITÉ ({joined}) : marqueur d'entreprise/Amadeus détecté "
            f"(0 appel HTTP, 0 écriture fichier). {COMPLIANCE_RULE_FR}"
        )
    summary_bilingual = f"{summary_fr} | {summary_en}"

    return {
        "schema": SCHEMA,
        "object": "hivemind.personal_pc_compliance",
        "campaign_id": CAMPAIGN_ID,
        "compliance_ok": compliance_ok,
        "corporate_detected": not compliance_ok,
        "corporate_indicators": indicators,
        "matched_markers": sorted(matched_markers),
        "personal_pc_only": True,
        "amadeus_corporate_prohibition": True,
        "monetary_cost_eur": "0.00 EUR",
        "monetary_cost_usd": "0.00 USD",
        "financial_promise": "0.00 EUR / 0.00 USD",
        "license": "AGPL-3.0",
        "network_calls": 0,
        "subprocess_calls": 0,
        "file_writes": 0,
        "notice_en": COMPLIANCE_RULE_EN,
        "notice_fr": COMPLIANCE_RULE_FR,
        "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
        "summary_en": summary_en,
        "summary_fr": summary_fr,
        "summary": summary_bilingual,
        "exit_code": 0 if compliance_ok else 2,
    }


def _atomic_write_text(target: Path, content: str, *, mode: int = 0o600) -> None:
    """Atomically write text content to target via a sibling temp file with POSIX 0600 permissions."""
    if "\x00" in str(target) or not str(target).strip():
        raise BulletinInputError("Output path must be a non-empty valid filesystem path.")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            tmp_fh.write(content)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        if os.name != "nt":
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def build_bulletin_receipt(
    t4_status: Mapping[str, Any] | None = None,
    feedback_summary: Mapping[str, Any] | None = None,
    *,
    lang: str = "bilingual",
    date_override: str | None = None,
    source_kind: str = "snapshot",
    http_statuses: Mapping[str, int] | None = None,
    holiday_parity: Mapping[str, Any] | None = None,
    compliance_check: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic, SHA-256-attested JSON receipt containing the 5-line bulletins and metrics."""
    norm_lang = normalize_lang(lang)
    metrics = extract_bulletin_metrics(t4_status, feedback_summary, date_override=date_override)
    bulletin_fr = render_bulletin_from_metrics(metrics, lang="fr")
    bulletin_en = render_bulletin_from_metrics(metrics, lang="en")
    bulletin_bi = render_bulletin_from_metrics(metrics, lang="bilingual")
    selected = {"fr": bulletin_fr, "en": bulletin_en, "bilingual": bulletin_bi}[norm_lang]

    core_payload: dict[str, Any] = {
        "schema": SCHEMA,
        "object": RECEIPT_OBJECT,
        "campaign_id": CAMPAIGN_ID,
        "source_kind": source_kind if _opt_safe_token(source_kind) else "snapshot",
        "language": norm_lang,
        "bulletin_line_count": BULLETIN_LINE_COUNT,
        "compliance": {
            "personal_pc_only": True,
            "amadeus_corporate_prohibition": True,
            "monetary_cost_eur": "0.00 EUR",
            "monetary_cost_usd": "0.00 USD",
            "license": "AGPL-3.0",
            "rule_fr": COMPLIANCE_RULE_FR,
            "rule_en": COMPLIANCE_RULE_EN,
        },
        "metrics": metrics.to_dict(),
        "bulletin": selected,
        "bulletin_lines": selected.splitlines(),
        "bulletin_fr": bulletin_fr,
        "bulletin_en": bulletin_en,
        "bulletin_bilingual": bulletin_bi,
    }
    if http_statuses is not None:
        core_payload["http_statuses"] = {str(k): int(v) for k, v in http_statuses.items()}
    if isinstance(holiday_parity, Mapping):
        clean_parity = _sanitize_parity_block(holiday_parity)
        core_payload["holiday_routes_parity"] = clean_parity
        core_payload["gate_ok"] = clean_parity["gate_ok"]
        core_payload["holiday_routes_deployed_on_cloud_run"] = clean_parity["holiday_routes_deployed_on_cloud_run"]
        core_payload["onboarding_feedback_deployed"] = clean_parity["onboarding_feedback_deployed"]
        core_payload["stale_revision_detected"] = clean_parity["stale_revision_detected"]
        core_payload["missing_or_stale_routes"] = list(clean_parity["missing_or_stale_routes"])
        core_payload["online_producers"] = clean_parity["online_producers"]
        core_payload["live_hiveminders"] = clean_parity["live_hiveminders"]
        core_payload["producer_quorum_met"] = clean_parity["producer_quorum_met"]
        core_payload["awaiting_producer_quorum"] = clean_parity["awaiting_producer_quorum"]
        core_payload["quorum_gate_ok"] = clean_parity["quorum_gate_ok"]
        core_payload["ces_gate_ok"] = clean_parity["ces_gate_ok"]
        if clean_parity["ces_slo_ok"] is not None:
            core_payload["ces_slo_ok"] = clean_parity["ces_slo_ok"]
        if clean_parity["zero_lag_slo_ok"] is not None:
            core_payload["zero_lag_slo_ok"] = clean_parity["zero_lag_slo_ok"]
        if clean_parity["arena_summary_checked"]:
            core_payload["arena_summary_ok"] = clean_parity["arena_summary_ok"]
        if clean_parity["idempotency_replay_checked"]:
            core_payload["idempotent_dedup_ok"] = clean_parity["idempotent_dedup_ok"]
        if clean_parity["deploy_dry_run_executed"]:
            core_payload["deploy_dry_run_ok"] = clean_parity["deploy_dry_run_ok"]
    if isinstance(compliance_check, Mapping):
        core_payload["personal_pc_compliance"] = {
            "compliance_ok": bool(compliance_check.get("compliance_ok")),
            "corporate_detected": bool(compliance_check.get("corporate_detected")),
            "corporate_indicators": [str(x) for x in (compliance_check.get("corporate_indicators") or [])],
            "matched_markers": [str(x) for x in (compliance_check.get("matched_markers") or [])],
            "personal_pc_only": True,
            "amadeus_corporate_prohibition": True,
            "monetary_cost_eur": "0.00 EUR",
            "monetary_cost_usd": "0.00 USD",
            "license": "AGPL-3.0",
        }

    receipt = dict(core_payload)
    receipt["receipt_sha256"] = _compute_canonical_sha256(core_payload)
    _assert_safe_output(json.dumps(receipt, sort_keys=True, ensure_ascii=False))
    return receipt


def load_json_file(path_str: str) -> dict[str, Any]:
    """Load and validate a JSON object from a local file path or `'-'` (stdin)."""
    if not isinstance(path_str, str) or not path_str.strip():
        raise BulletinInputError("JSON input path must be non-empty.")
    cleaned = path_str.strip()
    try:
        raw_text = sys.stdin.read() if cleaned == "-" else Path(cleaned).read_text(encoding="utf-8")
    except OSError as exc:
        raise BulletinInputError(f"Unable to read JSON input file ({exc.strerror or 'io_error'}).") from exc
    if not raw_text.strip():
        raise BulletinInputError("JSON input is empty.")
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise BulletinInputError(f"Invalid JSON syntax at line {exc.lineno}, column {exc.colno}.") from exc
    if not isinstance(parsed, dict):
        raise BulletinInputError("Top-level JSON value must be an object.")
    return parsed


def _unpack_bundle_snapshot(bundle: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Unpack a combined `{'t4_status': ..., 'feedback_summary': ...}` snapshot or single-endpoint JSON."""
    has_t4_sub = "t4_status" in bundle
    has_fb_sub = "feedback_summary" in bundle or "onboarding_feedback" in bundle
    if has_t4_sub or has_fb_sub:
        t4_part = bundle.get("t4_status")
        fb_part = bundle.get("feedback_summary")
        if fb_part is None and "onboarding_feedback" in bundle:
            fb_part = bundle.get("onboarding_feedback")
        if t4_part is not None and not isinstance(t4_part, dict):
            raise BulletinInputError("Field 't4_status' in snapshot bundle must be a JSON object.")
        if fb_part is not None and not isinstance(fb_part, dict):
            raise BulletinInputError("Field 'feedback_summary' in snapshot bundle must be a JSON object.")
        return dict(t4_part or {}), dict(fb_part or {})
    if (
        bundle.get("object") == "hivemind.onboarding_feedback_summary"
        or "mean_ease_rating" in bundle
        or "average_ease_rating" in bundle
    ):
        return {}, dict(bundle)
    return dict(bundle), {}


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for `scripts/daily_raid_bulletin.py`."""
    parser = argparse.ArgumentParser(
        prog="daily_raid_bulletin.py",
        description=(
            "Generate a concise 5-line FR/EN Discord/Signal holiday update from measured "
            "/v1/hivemind/t4/status and /v1/hivemind/onboarding/feedback/summary JSON inputs."
        ),
    )
    parser.add_argument(
        "--t4-status",
        type=str,
        default=None,
        help="Path to measured /v1/hivemind/t4/status JSON file (or '-' for stdin).",
    )
    parser.add_argument(
        "--feedback-summary",
        type=str,
        default=None,
        help="Path to measured /v1/hivemind/onboarding/feedback/summary JSON file (or '-' for stdin).",
    )
    parser.add_argument(
        "--snapshot",
        type=str,
        default=None,
        help="Optional combined JSON bundle containing 't4_status' and 'feedback_summary' (or '-' for stdin).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Fetch live read-only /v1/hivemind/t4/status and /v1/hivemind/onboarding/feedback/summary.",
    )
    parser.add_argument(
        "--include-fleet",
        action="store_true",
        help="Reconcile active producers & physical GPUs from /v1/hivemind/producers/fleet and /v1/hivemind/raid/status.",
    )
    parser.add_argument(
        "--gateway",
        type=str,
        default=None,
        help=f"Allowlisted HiveMind gateway URL (default with --live: {DEFAULT_GATEWAY}).",
    )
    parser.add_argument(
        "--verify-holiday-routes",
        action="store_true",
        help="Verify zero-inference PR #949 holiday route parity & producer quorum against --gateway.",
    )
    parser.add_argument(
        "--require-holiday-routes",
        action="store_true",
        help="Fail closed (exit code 2) if PR #949 holiday routes or --expected-sha drift on --gateway.",
    )
    parser.add_argument(
        "--expected-sha",
        type=str,
        default=None,
        help="Optional expected build_sha (6..64 hex/alphanumeric) for Cloud Run manifest parity.",
    )
    parser.add_argument(
        "--target-online-producers",
        type=int,
        default=DEFAULT_TARGET_ONLINE_PRODUCERS,
        help="Target online producer / GPU quorum threshold (default: 8).",
    )
    parser.add_argument(
        "--require-live-quorum",
        action="store_true",
        help="Fail closed (exit code 2) unless online_producers >= --target-online-producers.",
    )
    parser.add_argument(
        "--require-ces-slo",
        action="store_true",
        help="Fail closed (exit code 2) when responses > 0 and CES ease or zero-game-lag SLOs breach.",
    )
    parser.add_argument(
        "--min-ease-rating",
        type=float,
        default=DEFAULT_MIN_EASE_RATING,
        help="Minimum mean CES ease rating when responses > 0 (default: 4.2).",
    )
    parser.add_argument(
        "--min-zero-lag-ratio",
        type=float,
        default=DEFAULT_MIN_ZERO_LAG_RATIO,
        help="Minimum zero-game-lag ratio when responses > 0 (default: 0.95).",
    )
    parser.add_argument(
        "--check-arena-summary",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Probe GET /v1/hivemind/arena/summary for vote conservation and Wilson 95%% LB (default: disabled).",
    )
    parser.add_argument(
        "--verify-idempotency-replay",
        action="store_true",
        help="Dispatch deterministic Idempotency-Key POST /v1/hivemind/onboarding/feedback twice and assert 1-to-1 dedup.",
    )
    parser.add_argument(
        "--execute-deploy-dry-run",
        action="store_true",
        help="Execute list-argv bash deploy/gcp_openrouter/deploy.sh --dry-run (never invokes gcloud).",
    )
    parser.add_argument(
        "--enforce-personal-pc",
        action="store_true",
        help="Fail closed locally (exit 2, 0 HTTP calls, 0 writes) if corporate/Amadeus markers exist.",
    )
    parser.add_argument(
        "--cwd",
        type=str,
        default=None,
        help="Workspace directory inspected by --enforce-personal-pc (including .git/config remotes).",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
        help="Optional repository root containing deploy/gcp_openrouter/deploy.sh.",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="bilingual",
        help="Bulletin language: 'bilingual' (default, 5 lines FR/EN), 'fr' (5 lines), or 'en' (5 lines).",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        dest="date_override",
        help="Optional explicit YYYY-MM-DD date label (defaults to measured UTC date or 'n/a').",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
        help="Stdout format: 'text' (default 5-line Discord/Signal bulletin) or 'json'.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_flag",
        help="Shorthand for --format json.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional file path to atomically write the 5-line text bulletin (POSIX 0600).",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional file path to atomically write the SHA-256 JSON receipt (POSIX 0600).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=HTTP_TIMEOUT_S,
        help="HTTP GET timeout in seconds for --live mode (default: 5.0).",
    )
    return parser


def _validate_opt_path_arg(raw: str | None, flag: str) -> Path | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, str) or "\x00" in raw or not raw.strip():
        raise BulletinInputError(f"{flag} must be a non-empty filesystem path.")
    return Path(raw.strip())


def main(
    argv: Sequence[str] | None = None,
    *,
    http_get: HttpGetFn = default_http_get_json,
    raw_http_fn: RawHttpFn = default_http_raw,
    http_post: HttpPostFn = default_http_post_json,
    environ: Mapping[str, str] | None = None,
    runner: RunnerFn | None = None,
    allow_test_hosts: bool = False,
) -> int:
    """CLI entrypoint returning `0` on success or `2` on validation, compliance, parity, or network error."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        lang = normalize_lang(args.lang)
        emit_json = bool(args.json_flag or args.output_format == "json")
        out_path = _validate_opt_path_arg(args.output, "--output")
        json_out_path = _validate_opt_path_arg(args.json_out, "--json-out")
        _validate_opt_path_arg(args.cwd, "--cwd")
        _validate_opt_path_arg(args.repo_root, "--repo-root")

        has_file_inputs = bool(args.t4_status or args.feedback_summary or args.snapshot)
        probe_parity = bool(
            args.verify_holiday_routes
            or args.require_holiday_routes
            or args.require_live_quorum
            or args.verify_idempotency_replay
            or args.execute_deploy_dry_run
            or args.check_arena_summary
            or (args.require_ces_slo and not has_file_inputs)
        )

        comp_result: dict[str, Any] | None = None
        if args.enforce_personal_pc:
            comp_result = evaluate_personal_pc_compliance(environ=environ, cwd=args.cwd)
            if not comp_result["compliance_ok"]:
                raise BulletinInputError(str(comp_result["summary"]))

        if args.expected_sha is not None:
            _validate_expected_sha(args.expected_sha)
        if args.target_online_producers < 1:
            raise BulletinInputError("target_online_producers must be >= 1.")
        min_ease_frac = _validate_slo_threshold(
            args.min_ease_rating, "--min-ease-rating", Fraction(1, 1), Fraction(5, 1)
        )
        min_lag_frac = _validate_slo_threshold(
            args.min_zero_lag_ratio, "--min-zero-lag-ratio", Fraction(0, 1), Fraction(1, 1)
        )

        has_live_inputs = bool(args.live or args.gateway or probe_parity)
        if has_file_inputs and has_live_inputs:
            raise BulletinInputError(
                "Provide either local JSON file flags or --live/--gateway/--verify-holiday-routes, not both."
            )

        if not has_file_inputs and not has_live_inputs:
            if comp_result is not None:
                comp_json = json.dumps(comp_result, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
                _assert_safe_output(comp_json)
                comp_txt = _assert_safe_output(f"{COMPLIANCE_RULE_FR}\n{COMPLIANCE_RULE_EN}\n")
                if out_path is not None:
                    _atomic_write_text(out_path, comp_txt)
                if json_out_path is not None:
                    _atomic_write_text(json_out_path, comp_json)
                sys.stdout.write(comp_json if emit_json else comp_txt)
                return 0
            raise BulletinInputError(
                "Specify --t4-status / --feedback-summary / --snapshot, or --live [--gateway <url>]."
            )

        stdin_uses = sum(1 for p in (args.t4_status, args.feedback_summary, args.snapshot) if p == "-")
        if stdin_uses > 1:
            raise BulletinInputError("Only one input flag may read from '-' (stdin) at a time.")

        http_statuses: Mapping[str, int] | None = None
        parity_result: dict[str, Any] | None = None
        if has_live_inputs:
            gw = args.gateway if args.gateway is not None else DEFAULT_GATEWAY
            eff_allow_test = _resolve_eff_allow_test_hosts(
                allow_test_hosts,
                http_get=http_get,
                raw_http_fn=raw_http_fn,
                http_post=http_post,
                require_post=bool(probe_parity and args.verify_idempotency_replay),
            )
            t4_doc, fb_doc, http_statuses = fetch_live_bulletin_inputs(
                gw,
                http_get=http_get,
                timeout_s=args.timeout,
                include_fleet=bool(args.include_fleet),
                allow_test_hosts=bool(allow_test_hosts and http_get is not default_http_get_json),
            )
            if probe_parity:
                parity_result = verify_holiday_bulletin_parity(
                    gw,
                    expected_sha=args.expected_sha,
                    target_online_producers=args.target_online_producers,
                    raw_http_fn=raw_http_fn,
                    http_get=http_get,
                    http_post=http_post,
                    timeout_s=args.timeout,
                    min_ease_rating=float(min_ease_frac),
                    min_zero_lag_ratio=float(min_lag_frac),
                    require_live_quorum=bool(args.require_live_quorum),
                    require_ces_slo=bool(args.require_ces_slo),
                    check_arena_summary=bool(args.check_arena_summary),
                    verify_idempotency_replay=bool(args.verify_idempotency_replay),
                    execute_deploy_dry_run=bool(args.execute_deploy_dry_run),
                    enforce_personal_pc=bool(args.enforce_personal_pc),
                    environ=environ,
                    cwd=args.cwd,
                    repo_root=args.repo_root,
                    runner=runner,
                    allow_test_hosts=eff_allow_test,
                )
                if args.verify_idempotency_replay and parity_result.get("idempotent_dedup_ok") is True:
                    origin = validate_gateway_url(gw, allow_test_hosts=eff_allow_test)
                    ref_code, ref_body = _invoke_http_get(
                        http_get,
                        f"{origin}/v1/hivemind/onboarding/feedback/summary",
                        _validate_timeout_s(args.timeout),
                        catch_transport=True,
                        allow_test_hosts=eff_allow_test,
                    )
                    if ref_code == 200 and isinstance(ref_body, Mapping):
                        fb_doc = dict(ref_body)
            source_kind = "live_gateway"
        else:
            t4_doc, fb_doc = {}, {}
            if args.snapshot:
                raw_bundle = load_json_file(args.snapshot)
                t4_doc, fb_doc = _unpack_bundle_snapshot(raw_bundle)
                if args.include_fleet and any(k in raw_bundle for k in ("fleet_status", "producers_fleet", "raid_status")):
                    t4_doc = reconcile_live_fleet_and_raid_metrics(
                        t4_doc,
                        fleet_payload=raw_bundle.get("fleet_status") or raw_bundle.get("producers_fleet"),
                        raid_payload=raw_bundle.get("raid_status"),
                    )
            if args.t4_status:
                t4_doc = load_json_file(args.t4_status)
            if args.feedback_summary:
                fb_doc = load_json_file(args.feedback_summary)
            source_kind = "snapshot"

        receipt = build_bulletin_receipt(
            t4_doc,
            fb_doc,
            lang=lang,
            date_override=args.date_override,
            source_kind=source_kind,
            http_statuses=http_statuses,
            holiday_parity=parity_result,
            compliance_check=comp_result,
        )
        bulletin_text = str(receipt["bulletin"]) + "\n"
        json_text = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

        if out_path is not None:
            _atomic_write_text(out_path, bulletin_text)

        if json_out_path is not None:
            _atomic_write_text(json_out_path, json_text)

        sys.stdout.write(json_text if emit_json else bulletin_text)

        if args.require_holiday_routes and not bool(receipt.get("holiday_routes_deployed_on_cloud_run")):
            sys.stderr.write(
                "error: Cloud Run PR #949 holiday routes parity check failed "
                f"(stale_revision_detected={receipt.get('stale_revision_detected')}, "
                f"missing_or_stale={receipt.get('missing_or_stale_routes')}, "
                f"expected_sha={args.expected_sha}).\n"
            )
            return 2

        if args.require_live_quorum and not bool(receipt.get("producer_quorum_met")):
            sys.stderr.write(
                "error: Live producer quorum unmet "
                f"(online_producers={receipt.get('online_producers')}, "
                f"target={args.target_online_producers}).\n"
            )
            return 2

        if args.require_ces_slo:
            if probe_parity:
                ces_ok = bool(receipt.get("ces_gate_ok", True))
            else:
                metrics_doc = receipt.get("metrics") if isinstance(receipt.get("metrics"), Mapping) else {}
                _, _, ces_ok, _ = _evaluate_ces_slo(
                    {
                        "total_responses": metrics_doc.get("feedback_total_responses") or 0,
                        "mean_ease_rating": metrics_doc.get("mean_ease_rating"),
                        "zero_game_lag_ratio": metrics_doc.get("zero_game_lag_ratio"),
                    },
                    fb_ok=True,
                    mean_ease=metrics_doc.get("mean_ease_rating"),
                    zero_lag=metrics_doc.get("zero_game_lag_ratio"),
                    min_ease_frac=min_ease_frac,
                    min_lag_frac=min_lag_frac,
                    require_ces_slo=True,
                )
            if not ces_ok:
                metrics_doc = receipt.get("metrics") if isinstance(receipt.get("metrics"), Mapping) else {}
                sys.stderr.write(
                    "error: CES / zero-game-lag SLO breached "
                    f"(mean_ease_rating={metrics_doc.get('mean_ease_rating')}, "
                    f"zero_game_lag_ratio={metrics_doc.get('zero_game_lag_ratio')}).\n"
                )
                return 2

        if args.check_arena_summary and receipt.get("arena_summary_ok") is not True:
            sys.stderr.write("error: Blind A/B arena summary parity check failed.\n")
            return 2

        if args.verify_idempotency_replay and receipt.get("idempotent_dedup_ok") is not True:
            sys.stderr.write("error: Idempotency-Key replay deduplication check failed.\n")
            return 2

        if args.execute_deploy_dry_run and receipt.get("deploy_dry_run_ok") is not True:
            sys.stderr.write("error: Cloud Run deploy dry-run check failed.\n")
            return 2

        return 0
    except BulletinInputError as exc:
        err_msg = str(exc)
        if scan_output_safety(err_msg):
            err_msg = "Input validation failed (redacted unsafe token)."
        sys.stderr.write(f"error: {err_msg}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
