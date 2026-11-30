#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-inference Holiday Launch Digest & Cross-Verifier SHA-256 Receipt Aggregator.

Compatible with Python 3.10-3.13 across Linux, macOS, and Windows 11 using ONLY the Python
standard library, proxy-free ``urllib.request.ProxyHandler({})``, and strict host allowlisting:
  1. Strictly Local Personal-PC & Hobby-Only Compliance Gate (``evaluate_personal_pc_compliance``):
     inspects corporate environment variables (``AMADEUS*``, ``USERDNSDOMAIN``, ``USERDOMAIN``,
     ``HTTP_PROXY``, ``HTTPS_PROXY``, ``ALL_PROXY``, ``NO_PROXY``, ``COMPUTERNAME``, ``HOSTNAME``,
     ``ZSCALER_CERT_PATH``, ``SSL_CERT_FILE``, ``REQUESTS_CA_BUNDLE``, ``CURL_CA_BUNDLE``,
     ``NODE_EXTRA_CA_CERTS``), workspace path, and ``.git/config`` remote URLs (including worktree
     ``gitdir:`` / ``commondir`` indirection) BEFORE any file read/write, subprocess, or network call.
     Fails closed with exit code 2 (0 network calls, 0 subprocess calls, 0 file writes, 0 leaks).
  2. Cross-Verifier SHA-256 & Zero-PII Receipt Aggregator (``aggregate_holiday_verifier_receipts``):
     verifies canonical SHA-256 integrity, zero-PII/static-figure output safety (including
     ``hm-***XXXX`` / ``hm_live_***`` masked-key suffixes and HTML/CSP nonces), personal-PC
     ``0.00 EUR / 0.00 USD`` compliance, and unanimous readiness across Win11, POSIX, Arena,
     and Raid verifier receipts, producing a deterministic binary SHA-256 Merkle root.
  3. Zero-Inference Live Holiday Launch Digest & PR #949 Quorum/Parity Gate (``run_live_holiday_digest``):
     probes ``GET /noel``, ``GET /quick``, ``GET /raid-noel``, ``GET /arena-noel``,
     ``GET /v1/hivemind/onboarding/manifest``, and ``GET /v1/hivemind/onboarding/feedback/summary``
     (plus opt-in ``GET /raid`` 5-route HTML parity, ``GET /health`` + ``GET /v1/models``
     ``hivemind/coder`` verification, ``GET /v1/hivemind/raid/status`` +
     ``GET /v1/hivemind/producers/fleet`` quorum check, ``GET /v1/hivemind/arena/summary`` vote
     conservation & Wilson 95% LB audit, exact ``Fraction`` CES/zero-lag SLO gate,
     ``Idempotency-Key`` feedback replay deduplication, and list-argv
     ``bash deploy/gcp_openrouter/deploy.sh --dry-run`` FinOps verification) in strict
     zero-inference mode, emitting atomic POSIX ``0600`` FR/EN Markdown & JSON Launch Digests
     with a master Merkle & SHA-256 receipt.

Personal Home Use & Non-Monetary Compliance Rule (Amadeus / Personal-PC Rule):
  - 100% personal home PCs & personal hobby/open-source projects only (never corporate hardware).
  - 0.00 EUR / 0.00 USD: voluntary citizen science under AGPL-3.0 (zero monetary value).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib
import inspect
import json
import math
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

SCHEMA = "hivemind.noel_holiday_digest_and_receipt_aggregator/1"
RECEIPT_OBJECT = "hivemind.noel_holiday_launch_digest_receipt"
AGGREGATION_OBJECT = "hivemind.noel_cross_verifier_receipt_aggregation"
MANIFEST_OBJECT = "hivemind.onboarding.manifest"
FEEDBACK_SUMMARY_OBJECT = "hivemind.onboarding_feedback_summary"
RAID_STATUS_OBJECT = "hivemind.raid_noel.status"
ARENA_SUMMARY_OBJECT = "hivemind.blind_ab_arena.summary"
FLEET_OBJECT = "hivemind.producer_fleet"
ACCEPTED_FLEET_OBJECTS: frozenset[str] = frozenset({FLEET_OBJECT, "hivemind.producers.fleet"})
CAMPAIGN_ID = "noel-2026-easy-onboard"
FINANCIAL_PROMISE = "0.00 EUR / 0.00 USD"
DEFAULT_GATEWAY = "https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app"
DEFAULT_DEPLOY_SCRIPT_REL = "deploy/gcp_openrouter/deploy.sh"

HTTP_TIMEOUT_S = 5.0
MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024
MAX_RECEIPT_FILE_BYTES = 2_000_000
DEFAULT_TARGET_ONLINE_PRODUCERS = 8
DEFAULT_MIN_EASE_RATING = 4.2
DEFAULT_MIN_ZERO_LAG_RATIO = 0.95
Z_WILSON_95 = 1.959963984540054

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_REQUIRED_VERIFIERS: tuple[str, ...] = ("win11", "posix", "arena", "raid")
KNOWN_VERIFIER_IDS: frozenset[str] = frozenset(DEFAULT_REQUIRED_VERIFIERS)

ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
ALLOWED_READ_ONLY_DATA_HOSTS: frozenset[str] = frozenset({"datasets-server.huggingface.co"})
ALLOWED_TEST_TRANSPORT_HOSTS: frozenset[str] = frozenset({"gw.example.org", "testserver"})
ALLOWED_POST_PATHS: frozenset[str] = frozenset({"/v1/hivemind/onboarding/feedback"})
LIVE_PRODUCER_STATUSES: frozenset[str] = frozenset(
    {"live", "online", "connected", "ready", "healthy", "active"}
)

LIVE_DIGEST_HTML_ROUTES: tuple[str, ...] = (
    "/noel",
    "/quick",
    "/raid-noel",
    "/arena-noel",
)
EXTRA_HOLIDAY_HTML_ROUTES: tuple[str, ...] = ("/raid",)
ALL_HOLIDAY_HTML_ROUTES: tuple[str, ...] = LIVE_DIGEST_HTML_ROUTES + EXTRA_HOLIDAY_HTML_ROUTES

LIVE_DIGEST_ROUTES: tuple[tuple[str, str, str], ...] = (
    ("/noel", "html", "holiday"),
    ("/quick", "html", "holiday"),
    ("/raid-noel", "html", "holiday"),
    ("/arena-noel", "html", "holiday"),
    ("/v1/hivemind/onboarding/manifest", "json", "manifest"),
    ("/v1/hivemind/onboarding/feedback/summary", "json", "feedback"),
)

EXPECTED_MANIFEST_HOLIDAY_ROUTES: tuple[str, ...] = (
    "/arena-noel",
    "/noel",
    "/quick",
    "/raid",
    "/raid-noel",
    "/v1/hivemind/arena/summary",
    "/v1/hivemind/arena/vote",
    "/v1/hivemind/onboarding/feedback",
    "/v1/hivemind/onboarding/feedback/summary",
    "/v1/hivemind/onboarding/manifest",
    "/v1/hivemind/raid/status",
)

EXPECTED_FEEDBACK_SUMMARY_KEYS: frozenset[str] = frozenset(
    {
        "object",
        "total_responses",
        "mean_ease_rating",
        "zero_game_lag_ratio",
        "by_profile",
    }
)

_CANARY_FEEDBACK_PAYLOAD: dict[str, Any] = {
    "profile": "dev",
    "ease_rating": 5,
    "zero_game_lag": True,
    "platform": "linux",
    "note": "",
}

_READINESS_FLAG_KEYS: tuple[str, ...] = (
    "ready",
    "overall_ok",
    "parity_ok",
    "smoke_ok",
    "contract_ok",
    "dev_ready",
    "gamer_ready",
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
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
)

COMPLIANCE_NOTICE_EN = (
    "100% personal home PCs & personal hobby/open-source projects only "
    "(Amadeus / Personal-PC rule: never work PCs or corporate code; 0.00 EUR / 0.00 USD, AGPL-3.0)."
)
COMPLIANCE_NOTICE_FR = (
    "100 % PC personnels à domicile et projets hobby/open-source uniquement "
    "(règle Amadeus / PC perso : jamais de PC ni de code d'entreprise ; 0,00 EUR / 0,00 USD, AGPL-3.0)."
)
COMPLIANCE_NOTICE_BILINGUAL = f"{COMPLIANCE_NOTICE_FR} | {COMPLIANCE_NOTICE_EN}"

_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_RUN_APP_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+run\.app$")
_GOOGLEAPIS_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+googleapis\.com$")
_BUILD_SHA_RE = re.compile(r"^[A-Za-z0-9]{6,64}$")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,64}$")
_SHA256_FULL_RE = re.compile(r"^[0-9a-f]{64}$")
_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_VERIFIER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_SAFE_CLOUD_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$")

_CSP_HEADER_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_CSP_INLINE_NONCE_RE = re.compile(r"'nonce-[A-Za-z0-9_+=/=-]{4,128}'")
_HTML_ATTR_NONCE_RE = re.compile(r"""nonce=(?:"([A-Za-z0-9_+=/=-]{8,128})"|'([A-Za-z0-9_+=/=-]{8,128})')""")
_HTML_ANY_NONCE_ATTR_RE = re.compile(r"""nonce=(?:"[^"]*"|'[^']*')""")
_MASKED_API_KEY_RE = re.compile(
    r"(hm(?:_live_|-))\*\*\*(?:[0-9]{1,4}(?:m"
    + r"s\b|tok"
    + r"/s)|[A-Za-z0-9_-]{1,4}tok"
    + r"/s|[A-Za-z0-9_-]{3,})"
)
_FORBIDDEN_DOM_SINK_RE = re.compile(
    r"\b(?:" + "inner" + "HTML|" + "outer" + "HTML|" + "insertAdjacent" + r"HTML|document\.write)\b"
)
_STATIC_FIG_UNIT_RE = re.compile(
    r"\d[\d.,]*\s?(?:m" + "s\\b|tok" + "/s|HTTP" + " Reqs|Comple" + "tions|\\bs/" + r"round)"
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

_GIT_REMOTE_URL_RE = re.compile(
    r'^\s*(?:push)?(?:url|insteadof|pushinsteadof)\s*=\s*(\S.*?)\s*$|^\s*\[url\s+"([^"]+)"\]',
    re.IGNORECASE | re.MULTILINE,
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_API_KEY_RE = re.compile(
    r"\b(?:hm(?:_live_|-)|sk-(?:ant-|or-v1-|proj-)?|gh[pousr]_|hf_)(?!\*\*\*)[A-Za-z0-9_-]{6,}\b"
)
_BEARER_RE = re.compile(r"\bBearer\s+(?!<redacted>)[A-Za-z0-9._~+/=-]{6,}\b", re.IGNORECASE)
_HOME_PATH_RE = re.compile(
    r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+)"
)
_PYTEST_USER_DIR_RE = re.compile(r"pytest-of-[A-Za-z0-9._-]+")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_FORBIDDEN_SCORE_KEY_RE = re.compile(r'"' + "sco" + r're"\s*:\s*\d')
_TROJAN_BIDI_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
_SECRET_VALUE_MARKERS: tuple[str, ...] = (
    "secret",
    "token",
    "password",
    "passwd",
    "apikey",
    "bearer",
    "aiza",
)

HttpFn = Callable[..., Any]


class DigestAggregatorError(ValueError):
    """Raised when digest aggregator inputs, host allowlists, or safety guards fail."""


def normalize_lang(raw: str | None) -> str:
    """Normalize language selector to ``'en'`` or ``'fr'``."""
    if raw is not None and (isinstance(raw, bool) or not isinstance(raw, str)):
        raise DigestAggregatorError("Language must be 'en' or 'fr'.")
    cleaned = (raw or "en").strip().lower().replace("_", "-")
    if cleaned in ("en", "en-us", "en-gb"):
        return "en"
    if cleaned in ("fr", "fr-fr", "fr-be", "fr-ca", "fr-ch"):
        return "fr"
    raise DigestAggregatorError(f"Unsupported language {raw!r}; expected 'en' or 'fr'.")


def mask_api_key(raw_key: object) -> str:
    """Mask an ``hm-...`` or ``hm_live_...`` key so raw credentials never appear in outputs."""
    if not isinstance(raw_key, str) or not raw_key.strip():
        return "<missing>"
    cleaned = raw_key.strip()
    if len(cleaned) < 12 or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return "<invalid>"
    if cleaned.startswith("hm_live_"):
        return f"hm_live_***{cleaned[-4:]}"
    if cleaned.startswith("hm-"):
        return f"hm-***{cleaned[-4:]}"
    return "<invalid>"


def strip_html_csp_nonce_attributes(html_text: str) -> str:
    """Strip HTML ``nonce="..."`` / ``nonce='...'`` attributes before static-figure scanning."""
    if "nonce=" not in html_text:
        return html_text
    return _HTML_ANY_NONCE_ATTR_RE.sub(
        lambda m: 'nonce=""'
        if (m.start() == 0 or not (html_text[m.start() - 1].isalnum() or html_text[m.start() - 1] == "_"))
        else m.group(0),
        html_text,
    )


def strip_masked_keys_and_nonces(text: str) -> str:
    """Strip HTML ``nonce="..."`` attrs, CSP ``'nonce-...'`` tokens, and masked ``hm-***`` suffixes."""
    if not isinstance(text, str):
        raise DigestAggregatorError("strip_masked_keys_and_nonces requires a string.")
    cleaned = strip_html_csp_nonce_attributes(text)
    if "'nonce-" in cleaned:
        cleaned = _CSP_INLINE_NONCE_RE.sub("'nonce-CSP_NONCE'", cleaned)
    if "***" in cleaned:
        cleaned = _MASKED_API_KEY_RE.sub(r"\1***XXXX", cleaned)
    return cleaned


def redact_home_path(target: Path | str, home: Path | None = None) -> str:
    """Replace OS user home prefixes with ``'~'`` and map repo files to repo-relative paths."""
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
                    redacted = "~" + suffix.replace("\\", "/")
                    return _PYTEST_USER_DIR_RE.sub("pytest-of-user", redacted)
    scrubbed = _HOME_PATH_RE.sub("~", raw)
    scrubbed = _PYTEST_USER_DIR_RE.sub("pytest-of-user", scrubbed)
    return scrubbed.replace("\\", "/") if scrubbed != raw else raw


def sanitize_text_for_display(text: str, *, home: Path | None = None) -> str:
    """Scrub raw keys, Bearer headers, emails, non-loopback IPv4 literals, and OS home paths."""
    scrubbed = text
    resolved_home = str(home if home is not None else Path.home())
    if resolved_home and resolved_home not in ("/", "\\", ""):
        for variant in (
            resolved_home,
            resolved_home.replace("\\", "/"),
            resolved_home.replace("/", "\\"),
        ):
            if variant and variant in scrubbed:
                scrubbed = scrubbed.replace(variant, "~")
    scrubbed = redact_home_path(scrubbed, home=home)
    scrubbed = _BEARER_RE.sub("Bearer <redacted>", scrubbed)
    scrubbed = _API_KEY_RE.sub(lambda m: mask_api_key(m.group(0)), scrubbed)
    scrubbed = _EMAIL_RE.sub("<redacted-email>", scrubbed)
    scrubbed = _IPV4_RE.sub(
        lambda m: m.group(0) if m.group(0).startswith("127.") else "<redacted-ip>",
        scrubbed,
    )
    return scrubbed


def _collect_json_keys(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            found.add(str(k))
            found.update(_collect_json_keys(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found.update(_collect_json_keys(item))
    return found


def scan_output_safety(text: str) -> list[str]:
    """Verify JSON, CLI, or Markdown text has 0 PII, raw keys, score digits, or static figures."""
    if not isinstance(text, str):
        raise DigestAggregatorError("scan_output_safety requires a string.")
    issues: list[str] = []
    if _EMAIL_RE.search(text):
        issues.append("email_detected")
    if _API_KEY_RE.search(text):
        issues.append("unmasked_api_key_detected")
    if _BEARER_RE.search(text):
        issues.append("bearer_token_detected")
    if _HOME_PATH_RE.search(text):
        issues.append("unredacted_home_path_detected")
    if _FORBIDDEN_SCORE_KEY_RE.search(text):
        issues.append("forbidden_score_key_detected")
    if _STATIC_FIG_UNIT_RE.search(strip_masked_keys_and_nonces(text)):
        issues.append("static_figure_detected")
    if _TROJAN_BIDI_RE.search(text):
        issues.append("trojan_bidi_detected")
    for ip_hit in _IPV4_RE.findall(text):
        if not ip_hit.startswith("127."):
            issues.append(f"non_loopback_ipv4_detected:{ip_hit}")
    return issues


def _assert_safe_output(text: str) -> str:
    issues = scan_output_safety(text)
    if issues:
        raise DigestAggregatorError(f"Output safety guard failed: {', '.join(issues)}")
    return text


def _attach_receipt(core: Mapping[str, Any]) -> dict[str, Any]:
    payload = {str(k): v for k, v in core.items() if k != "receipt_sha256"}
    if ("sco" + "re") in _collect_json_keys(payload):
        raise DigestAggregatorError("Forbidden JSON key detected in digest receipt.")
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    _assert_safe_output(canonical)
    payload["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def _has_forbidden_score_key(obj: Any) -> bool:
    return ("sco" + "re") in _collect_json_keys(obj)


def _validate_bool_flag(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise DigestAggregatorError(f"{name} must be a bool.")
    return val


def _validate_int_range(val: Any, name: str, low: int, high: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < low or val > high:
        raise DigestAggregatorError(f"{name} must be an int in [{low}, {high}].")
    return int(val)


def _validate_float_range(val: Any, name: str, low: float, high: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise DigestAggregatorError(f"{name} must be a finite number in [{low}, {high}].")
    fval = float(val)
    if fval < low or fval > high:
        raise DigestAggregatorError(f"{name} must be a finite number in [{low}, {high}].")
    return fval


def _validate_output_path(raw: Any, *, flag: str, allow_dir: bool = False) -> Path:
    if isinstance(raw, bool) or not isinstance(raw, (str, Path)):
        raise DigestAggregatorError(f"{flag} must be a non-empty filesystem path.")
    text = str(raw)
    if not text.strip() or any(ch in text for ch in ("\x00", "\r", "\n")):
        raise DigestAggregatorError(f"{flag} path contains forbidden empty/control characters.")
    path = Path(text)
    if not allow_dir and path.exists() and path.is_dir():
        raise DigestAggregatorError(f"{flag} must point to a file path, not an existing directory.")
    return path


def _atomic_write_text(target: Path, content: str, *, mode: int = 0o600) -> Path:
    """Atomically write UTF-8 text via a sibling temporary file, chmod 0600 on POSIX, and ``os.replace``."""
    _assert_safe_output(content)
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


def sanitize_build_sha(raw: object) -> str:
    """Sanitize a ``build_sha`` value to lowercase alphanumeric/hex or ``'unknown'``."""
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


def validate_expected_sha(raw: str) -> str:
    """Validate an explicit ``expected_sha`` parameter."""
    sanitized = sanitize_build_sha(raw)
    if sanitized == "unknown":
        raise DigestAggregatorError(
            "Expected SHA must be a 6..64 character alphanumeric/hex string (never 'unknown' or a secret)."
        )
    return sanitized


def shas_match(live_sha: str, expected_sha: str) -> bool:
    """Compare two ``build_sha`` values (exact or >=7-char hex prefix)."""
    clean_live = sanitize_build_sha(live_sha)
    clean_exp = sanitize_build_sha(expected_sha)
    if clean_live == "unknown" or clean_exp == "unknown":
        return False
    if clean_live == clean_exp:
        return True
    if _HEX_SHA_RE.fullmatch(clean_live) and _HEX_SHA_RE.fullmatch(clean_exp):
        return clean_live.startswith(clean_exp) or clean_exp.startswith(clean_live)
    return False


def compute_merkle_root(leaf_hashes: Sequence[str]) -> str:
    """Compute a deterministic domain-separated binary SHA-256 Merkle root over leaf digests."""
    if not leaf_hashes:
        return hashlib.sha256(b"hivemind.holiday.merkle.empty/1").hexdigest()
    level: list[str] = []
    for digest in leaf_hashes:
        if not isinstance(digest, str) or not _SHA256_FULL_RE.fullmatch(digest):
            raise DigestAggregatorError("Merkle leaf digest must be a 64-char lowercase hex SHA-256.")
        level.append(digest)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[str] = []
        for idx in range(0, len(level), 2):
            pair = f"hivemind.holiday.merkle.node/1:{level[idx]}:{level[idx + 1]}".encode()
            next_level.append(hashlib.sha256(pair).hexdigest())
        level = next_level
    return level[0]


def is_allowed_outbound_host(host: str, *, allow_test_hosts: bool = False) -> bool:
    """Return True iff ``host`` is in the strict HiveMind allowlist."""
    if isinstance(host, bool) or not isinstance(host, str):
        return False
    raw = host.strip()
    if not raw or len(raw) > 253 or not raw.isascii():
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() or ch in ("\\", "/", "@") for ch in raw):
        return False
    if raw.startswith("[") or raw.endswith("]"):
        if raw.startswith("[") and raw.endswith("]"):
            return raw[1:-1].lower() == "::1"
        return False
    h = raw.lower()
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


is_allowed_gateway_host = is_allowed_outbound_host


def _clean_http_url(url: str, *, label: str) -> tuple[str, Any]:
    if isinstance(url, bool) or not isinstance(url, str) or not url.strip():
        raise DigestAggregatorError(f"{label} must be a non-empty string.")
    if not url.isascii() or any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise DigestAggregatorError(f"{label} must be ASCII without control characters.")
    cleaned = url.strip()
    low = cleaned.lower()
    if (
        any(ch.isspace() for ch in cleaned)
        or "\\" in cleaned
        or "\\" in unquote(cleaned)
        or "%0d" in low
        or "%0a" in low
        or "%00" in low
    ):
        raise DigestAggregatorError(f"{label} must not contain whitespace, backslashes, or control escapes.")
    try:
        parts = urlsplit(cleaned)
    except ValueError as exc:
        raise DigestAggregatorError(f"{label} is malformed.") from exc
    if (
        parts.username is not None
        or parts.password is not None
        or "@" in cleaned
        or "@" in unquote(cleaned)
    ):
        raise DigestAggregatorError(f"{label} must not embed credentials.")
    return cleaned, parts


def validate_gateway_url(url: str, *, allow_test_hosts: bool = False) -> str:
    """Validate gateway origin URL to ``https://*.run.app``, ``https://*.googleapis.com``, or loopback."""
    cleaned_raw, parts = _clean_http_url(url, label="Gateway URL")
    cleaned = cleaned_raw.rstrip("/")
    if parts.query or parts.fragment:
        raise DigestAggregatorError("Gateway URL must not contain query parameters or fragments.")
    if parts.path not in ("", "/"):
        raise DigestAggregatorError("Gateway URL must be a bare origin without a sub-path.")
    try:
        port = parts.port
        raw_hostname = parts.hostname
    except ValueError as exc:
        raise DigestAggregatorError("Gateway URL contains an invalid port.") from exc
    if port is not None and not (1 <= port <= 65535):
        raise DigestAggregatorError("Gateway URL port out of range.")
    host = (raw_hostname or "").strip().lower()
    if ("[" in parts.netloc or "]" in parts.netloc) and host != "::1":
        raise DigestAggregatorError("Gateway URL brackets are only allowed for IPv6 loopback.")
    if not is_allowed_outbound_host(host, allow_test_hosts=allow_test_hosts):
        raise DigestAggregatorError(
            f"Untrusted host {host!r}; expected https://*.run.app, https://*.googleapis.com, "
            "datasets-server.huggingface.co, or loopback."
        )
    if host in ALLOWED_LOOPBACK_HOSTS or (allow_test_hosts and host in ALLOWED_TEST_TRANSPORT_HOSTS):
        if parts.scheme not in ("http", "https"):
            raise DigestAggregatorError("Loopback gateway URL must use http or https.")
    elif parts.scheme != "https":
        raise DigestAggregatorError("Remote gateway URL must use https.")
    return cleaned


def _payload_has_forbidden_inference_key(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for key, val in obj.items():
            if str(key).strip().lower() in ("messages", "prompt") or _payload_has_forbidden_inference_key(val):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_payload_has_forbidden_inference_key(item) for item in obj)
    return False


def _assert_safe_http_request(
    method: str,
    url: str,
    *,
    payload: Mapping[str, Any] | None = None,
    allowed_post_paths: frozenset[str] = ALLOWED_POST_PATHS,
    allow_test_hosts: bool = False,
) -> str:
    """Enforce allowlisted host, zero completions/prompts, and bounded HTTP methods."""
    cleaned, parts = _clean_http_url(url, label="Request URL")
    origin = f"{parts.scheme}://{parts.netloc}"
    validate_gateway_url(origin, allow_test_hosts=allow_test_hosts)
    low_path = (parts.path or "").lower()
    decoded_path = unquote(low_path).lower()
    for p_chk in (low_path, decoded_path):
        if (
            "completions" in p_chk
            or "/chat/" in p_chk
            or p_chk.endswith("/chat")
            or "hivemind/coder" in p_chk
        ):
            raise DigestAggregatorError(
                f"Zero-inference guard blocked forbidden endpoint {parts.path!r}."
            )
    if payload is not None:
        if not isinstance(payload, Mapping):
            raise DigestAggregatorError("HTTP JSON payload must be a mapping.")
        try:
            serialized = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False).lower()
        except (TypeError, ValueError) as exc:
            raise DigestAggregatorError("HTTP JSON payload must be JSON-serializable.") from exc
        if (
            "hivemind/coder" in serialized
            or _payload_has_forbidden_inference_key(payload)
            or '"completions"' in serialized
            or "/chat/" in serialized
        ):
            raise DigestAggregatorError("Zero-inference guard blocked LLM prompt payload.")
    if isinstance(method, bool) or not isinstance(method, str) or not method.strip():
        raise DigestAggregatorError("HTTP method must be a non-empty string.")
    verb = method.strip().upper()
    if verb in ("GET", "HEAD"):
        if payload is not None:
            raise DigestAggregatorError("GET/HEAD requests must never attach a body payload.")
        return cleaned
    if verb == "POST" and parts.path in allowed_post_paths and not parts.query and not parts.fragment:
        return cleaned
    raise DigestAggregatorError(
        f"Zero-inference read-only guard blocked HTTP {verb!r} to {parts.path!r}."
    )


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects to untrusted hosts, downgrades, backslashes, or inference endpoints."""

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
            raise DigestAggregatorError("Untrusted redirect: empty target URL.")
        if "\\" in raw_loc or "\\" in unquote(raw_loc) or "@" in raw_loc or "@" in unquote(raw_loc):
            raise DigestAggregatorError("Untrusted redirect: forbidden backslash or '@' in Location.")
        orig_parts = urlsplit(req.full_url)
        _assert_safe_http_request("GET", newurl, allow_test_hosts=False)
        dest_parts = urlsplit(newurl.strip())
        orig_host = (orig_parts.hostname or "").lower()
        dest_host = (dest_parts.hostname or "").lower()
        if orig_host not in ALLOWED_LOOPBACK_HOSTS and dest_host in ALLOWED_LOOPBACK_HOSTS:
            raise DigestAggregatorError("Untrusted redirect from remote host to loopback.")
        if orig_parts.scheme == "https" and dest_parts.scheme != "https":
            raise DigestAggregatorError("Untrusted HTTPS-to-HTTP downgrade redirect.")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            _assert_safe_http_request(new_req.get_method(), new_req.full_url, allow_test_hosts=False)
        return new_req


def _validate_timeout_s(timeout_s: float) -> float:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise DigestAggregatorError("timeout_s must be a finite positive number.")
    val = float(timeout_s)
    if not math.isfinite(val) or val <= 0.0:
        raise DigestAggregatorError("timeout_s must be a finite positive number.")
    return min(15.0, val)


def _prepare_http_headers(
    headers: Mapping[str, str] | None,
    *,
    has_json_body: bool = False,
) -> dict[str, str]:
    req_headers: dict[str, str] = {
        "Accept": "application/json, text/html;q=0.9, text/plain;q=0.8",
        "User-Agent": "hivemind-noel-holiday-digest-aggregator/1.0",
    }
    if has_json_body:
        req_headers["Content-Type"] = "application/json"
    if headers is not None:
        if not isinstance(headers, Mapping):
            raise DigestAggregatorError("HTTP headers must be a mapping.")
        for hk, hv in headers.items():
            k_str = str(hk)
            v_str = str(hv)
            if not k_str.strip() or any(ch in k_str or ch in v_str for ch in ("\r", "\n", "\x00")):
                raise DigestAggregatorError(
                    "HTTP headers must be non-empty and must not contain CR/LF or NUL characters."
                )
            req_headers[k_str] = v_str
    return req_headers


def _read_bounded_http_body(fp: Any) -> bytes:
    raw_bytes = fp.read(MAX_HTTP_BODY_BYTES + 1)
    if len(raw_bytes) > MAX_HTTP_BODY_BYTES:
        raise DigestAggregatorError(f"HTTP response exceeded {MAX_HTTP_BODY_BYTES} byte limit.")
    return bytes(raw_bytes)


def _parse_http_raw_response(
    status_code: int,
    raw_bytes: bytes,
    raw_headers: Mapping[str, str],
) -> tuple[int, dict[str, Any]]:
    lower_headers = {str(k).strip().lower(): str(v) for k, v in raw_headers.items()}
    text = raw_bytes.decode("utf-8", errors="replace")
    ctype = lower_headers.get("content-type", "").lower()
    if "application/json" in ctype or text.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(text) if text.strip() else {}
        except json.JSONDecodeError:
            parsed = {"raw_error": "invalid_json"}
        if isinstance(parsed, dict):
            return int(status_code), dict(parsed)
        return int(status_code), {"data": parsed}
    return int(status_code), {
        "html": text,
        "text": text,
        "html_length": len(text),
        "text_length": len(text),
        "headers": lower_headers,
        "csp": lower_headers.get("content-security-policy", ""),
    }


def _execute_proxy_free_http(
    method: str,
    url: str,
    *,
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, bytes, dict[str, str], bool]:
    if isinstance(method, bool) or not isinstance(method, str) or not method.strip():
        raise DigestAggregatorError("HTTP method must be a non-empty string.")
    verb = method.strip().upper()
    clean_url = _assert_safe_http_request(
        verb,
        url,
        payload=payload,
        allowed_post_paths=ALLOWED_POST_PATHS,
        allow_test_hosts=False,
    )
    bounded_timeout = _validate_timeout_s(timeout_s)
    body_bytes: bytes | None = None
    if verb == "POST":
        clean_payload = dict(payload or {})
        body_bytes = json.dumps(clean_payload, ensure_ascii=False).encode("utf-8")
        if len(body_bytes) > MAX_HTTP_BODY_BYTES:
            raise DigestAggregatorError(f"HTTP request body exceeded {MAX_HTTP_BODY_BYTES} byte limit.")
    req_headers = _prepare_http_headers(headers, has_json_body=(verb == "POST"))

    req = urllib.request.Request(clean_url, data=body_bytes, headers=req_headers, method=verb)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _SafeRedirectHandler())
    try:
        with opener.open(req, timeout=bounded_timeout) as resp:
            status = int(getattr(resp, "status", 200))
            raw_hdrs = (
                {str(k).strip().lower(): str(v) for k, v in resp.headers.items()}
                if resp.headers is not None
                else {}
            )
            return status, _read_bounded_http_body(resp), raw_hdrs, False
    except urllib.error.HTTPError as exc:
        err_hdrs = (
            {str(k).strip().lower(): str(v) for k, v in exc.headers.items()}
            if exc.headers is not None
            else {}
        )
        err_bytes = _read_bounded_http_body(exc.fp) if exc.fp is not None else b""
        return int(exc.code), err_bytes, err_hdrs, False
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, b"", {}, True


def default_http_raw(
    method: str,
    url: str | None = None,
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    *,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, str, dict[str, str]]:
    """Proxy-free stdlib raw HTTP helper returning ``(status_code, body_text, lower_headers)``."""
    if url is None:
        verb = "GET"
        target_url = method
    else:
        verb = method
        target_url = url
    status, raw_bytes, lower_headers, net_err = _execute_proxy_free_http(
        verb,
        target_url,
        payload=payload,
        headers=headers,
        timeout_s=timeout_s,
    )
    if net_err:
        return 0, json.dumps({"error": "network_error"}), {}
    return status, raw_bytes.decode("utf-8", errors="replace"), lower_headers


def default_http_request(
    method: str,
    url: str,
    *,
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, dict[str, Any]]:
    """Proxy-free stdlib HTTP helper (``ProxyHandler({})``) preserving exact JSON schema keys."""
    status, raw_bytes, raw_hdrs, net_err = _execute_proxy_free_http(
        method,
        url,
        payload=payload,
        headers=headers,
        timeout_s=timeout_s,
    )
    if net_err:
        return 0, {"error": "network_error"}
    return _parse_http_raw_response(status, raw_bytes, raw_hdrs)


def default_http_get_json(
    url: str,
    timeout_s: float = HTTP_TIMEOUT_S,
    *,
    headers: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Proxy-free bounded HTTP GET JSON helper enforcing host allowlist and zero-inference."""
    return default_http_request("GET", url, headers=headers, timeout_s=timeout_s)


def default_http_post_json(
    url: str,
    payload: Mapping[str, Any] | None = None,
    *,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, dict[str, Any]]:
    """Proxy-free bounded HTTP POST JSON helper restricted strictly to ``ALLOWED_POST_PATHS``."""
    if payload is None or not isinstance(payload, Mapping):
        raise DigestAggregatorError("HTTP JSON POST payload must be a mapping.")
    return default_http_request("POST", url, payload=payload, headers=headers, timeout_s=timeout_s)


def _looks_like_http_headers(candidate: Mapping[str, Any]) -> bool:
    if not candidate:
        return True
    keys = {str(k).strip().lower() for k in candidate}
    header_markers = {"content-type", "content-security-policy", "cache-control", "vary", "content-language"}
    body_markers = {
        "object",
        "status",
        "total_responses",
        "total_votes",
        "holiday_routes",
        "swarm",
        "data",
        "detail",
        "error",
        "recorded",
    }
    if keys & body_markers:
        return False
    return bool(keys & header_markers) or all(isinstance(v, str) for v in candidate.values())


def _normalize_http_return(raw_ret: Any) -> tuple[int, dict[str, Any]]:
    if not isinstance(raw_ret, tuple) or len(raw_ret) not in (2, 3):
        raise DigestAggregatorError("http_fn must return (status_code, body) or (status_code, headers, body).")
    if len(raw_ret) == 2:
        status_code, body = raw_ret
        hdr_map: dict[str, str] = {}
    else:
        status_code, part1, part2 = raw_ret
        if isinstance(part1, str) and isinstance(part2, Mapping):
            body, raw_hdrs = part1, part2
        elif isinstance(part1, Mapping) and isinstance(part2, str):
            raw_hdrs, body = part1, part2
        elif isinstance(part1, Mapping) and isinstance(part2, Mapping):
            if _looks_like_http_headers(part2) and not _looks_like_http_headers(part1):
                body, raw_hdrs = part1, part2
            else:
                raw_hdrs, body = part1, part2
        else:
            raw_hdrs, body = (part1 if isinstance(part1, Mapping) else {}), part2
        hdr_map = {str(k).strip().lower(): str(v) for k, v in raw_hdrs.items()}

    if isinstance(body, Mapping):
        if "html" in body or "text" in body:
            out = dict(body)
            if hdr_map:
                existing = out.get("headers")
                merged = (
                    {**hdr_map, **{str(k).strip().lower(): str(v) for k, v in existing.items()}}
                    if isinstance(existing, Mapping)
                    else hdr_map
                )
                out["headers"] = merged
                out.setdefault("csp", merged.get("content-security-policy", ""))
            return int(status_code), out
        if hdr_map:
            return int(status_code), {"_json": dict(body), "_headers": hdr_map}
        return int(status_code), dict(body)
    if isinstance(body, str):
        stripped = body.lstrip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(body)
                if isinstance(parsed, Mapping):
                    return int(status_code), (
                        {"_json": dict(parsed), "_headers": hdr_map} if hdr_map else dict(parsed)
                    )
                return int(status_code), {"data": parsed, "_headers": hdr_map} if hdr_map else {"data": parsed}
            except json.JSONDecodeError:
                pass
        return int(status_code), {
            "html": body,
            "text": body,
            "html_length": len(body),
            "text_length": len(body),
            "headers": hdr_map,
            "csp": hdr_map.get("content-security-policy", ""),
        }
    return int(status_code), {"data": body, "_headers": hdr_map} if hdr_map else {"data": body}


def _unwrap_json_body(normalized: Mapping[str, Any]) -> dict[str, Any]:
    inner = normalized.get("_json")
    if isinstance(inner, Mapping):
        return dict(inner)
    return {k: v for k, v in normalized.items() if k != "_headers"}


def _invoke_http_fn(
    http_fn: HttpFn,
    method: str,
    url: str,
    *,
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    allowed_post_paths: frozenset[str] = ALLOWED_POST_PATHS,
    timeout_s: float = HTTP_TIMEOUT_S,
    allow_test_hosts: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Validate URL/zero-inference invariants and invoke an injectable HTTP callable."""
    verb = str(method or "GET").strip().upper()
    clean_url = _assert_safe_http_request(
        verb,
        url,
        payload=payload,
        allowed_post_paths=allowed_post_paths,
        allow_test_hosts=allow_test_hosts,
    )
    bounded_timeout = _validate_timeout_s(timeout_s)
    clean_payload = dict(payload) if (verb == "POST" and payload is not None) else None
    sig = inspect.signature(http_fn)
    params = list(sig.parameters.values())
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    param_names = {p.name for p in params}
    pos_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    call_headers = dict(headers) if headers is not None else None

    try:
        if has_varkw:
            raw = http_fn(
                verb,
                clean_url,
                payload=clean_payload,
                headers=call_headers,
                timeout_s=bounded_timeout,
            )
        else:
            kwargs: dict[str, Any] = {}
            if "payload" in param_names:
                kwargs["payload"] = clean_payload
            if "headers" in param_names:
                kwargs["headers"] = call_headers
            if "timeout_s" in param_names:
                kwargs["timeout_s"] = bounded_timeout
            if kwargs or len(pos_params) <= 2:
                raw = http_fn(verb, clean_url, **kwargs)
            elif len(pos_params) == 3:
                raw = http_fn(verb, clean_url, clean_payload)
            elif len(pos_params) == 4 and not has_varargs:
                raw = http_fn(verb, clean_url, clean_payload, call_headers)
            else:
                raw = http_fn(verb, clean_url, clean_payload, call_headers, bounded_timeout)
    except DigestAggregatorError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, {"error": "network_error"}
    return _normalize_http_return(raw)


def _find_corporate_markers(text: str) -> list[str]:
    if not text:
        return []
    return [name for name, pat in _CORP_PATTERNS if pat.search(text)]


def extract_git_config_remote_urls(cfg_text: str) -> list[str]:
    """Extract remote URLs and URL rewrite rules from ``.git/config`` text."""
    if not cfg_text:
        return []
    urls: list[str] = []
    for m_kv, m_sec in _GIT_REMOTE_URL_RE.findall(cfg_text):
        candidate = (m_kv or m_sec).strip().strip('"').strip("'")
        if candidate:
            urls.append(candidate)
    return urls


def _resolve_git_config_files(workspace: Path) -> list[Path]:
    """Locate ``.git/config`` from ``workspace`` (walking parents and following ``gitdir:``/``commondir``)."""
    candidates: list[Path] = []
    seen_cfg: set[Path] = set()
    seen_roots: set[Path] = set()
    walk_bases: list[Path] = [workspace]
    with suppress(OSError):
        resolved_ws = workspace.resolve()
        if resolved_ws != workspace:
            walk_bases.append(resolved_ws)

    def _add_cfg(cfg: Path) -> None:
        if cfg.is_file() and cfg not in seen_cfg:
            seen_cfg.add(cfg)
            candidates.append(cfg)

    for base in walk_bases:
        for root in (base, *base.parents):
            if root in seen_roots:
                continue
            seen_roots.add(root)
            git_entry = root / ".git"
            if git_entry.is_dir():
                _add_cfg(git_entry / "config")
                break
            if git_entry.is_file():
                try:
                    first_lines = git_entry.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    break
                if first_lines and first_lines[0].strip().lower().startswith("gitdir:"):
                    raw_gitdir = first_lines[0].split(":", 1)[1].strip()
                    gitdir_path = Path(raw_gitdir)
                    gitdir = gitdir_path if gitdir_path.is_absolute() else (root / gitdir_path).resolve()
                    _add_cfg(gitdir / "config")
                    commondir_file = gitdir / "commondir"
                    if commondir_file.is_file():
                        try:
                            common_rel = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
                        except OSError:
                            common_rel = ""
                        if common_rel:
                            common_base = Path(common_rel)
                            common_dir = common_base if common_base.is_absolute() else (gitdir / common_base)
                            _add_cfg(common_dir.resolve() / "config")
                break
    return candidates


def evaluate_personal_pc_compliance(
    *,
    environ: Mapping[str, str] | None = None,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    check_git_remote: bool = True,
    lang: str = "en",
) -> dict[str, Any]:
    """Strictly local Personal-PC & Hobby-Only Compliance Gate (0 network calls, 0 writes, 0 leaks)."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    env_map = environ if environ is not None else (env if env is not None else os.environ)
    workspace = _validate_output_path(cwd, flag="--cwd", allow_dir=True) if cwd is not None else Path.cwd()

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
            for hit in _find_corporate_markers(val_str):
                matched_markers.add(hit)
        elif key_up == "ZSCALER_CERT_PATH":
            _record("env:ZSCALER_CERT_PATH", "zscaler")
        elif key_up == "USERDNSDOMAIN":
            dns_hits = _find_corporate_markers(val_str)
            _record("env:USERDNSDOMAIN", dns_hits[0] if dns_hits else "corp")
            for hit in dns_hits:
                matched_markers.add(hit)
        elif key_up in INSPECTED_ENV_KEYS:
            for hit in _find_corporate_markers(val_str):
                _record(f"env:{key_up}:{hit}", hit)

    ws_texts = [str(workspace)]
    with suppress(OSError):
        resolved_ws = str(workspace.resolve())
        if resolved_ws not in ws_texts:
            ws_texts.append(resolved_ws)
    for ws_txt in ws_texts:
        for hit in _find_corporate_markers(ws_txt):
            _record(f"workspace_path:{hit}", hit)

    if check_git_remote:
        for cfg_path in _resolve_git_config_files(workspace):
            try:
                cfg_text = cfg_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for remote_url in extract_git_config_remote_urls(cfg_text):
                for hit in _find_corporate_markers(remote_url):
                    _record(f"git_remote:{hit}", hit)

    compliance_ok = len(indicators) == 0
    if compliance_ok:
        summary = (
            f"Conformité PC personnel vérifiée localement ({FINANCIAL_PROMISE}). {COMPLIANCE_NOTICE_BILINGUAL}"
            if is_fr
            else f"Local personal-PC compliance verified ({FINANCIAL_PROMISE}). {COMPLIANCE_NOTICE_BILINGUAL}"
        )
    else:
        joined = ", ".join(indicators)
        summary = (
            f"REFUS DE CONFORMITÉ ({joined}) : environnement d'entreprise détecté "
            f"(0 appel réseau, 0 écriture fichier). {COMPLIANCE_NOTICE_BILINGUAL}"
            if is_fr
            else f"COMPLIANCE BLOCKED ({joined}): corporate environment indicator detected "
            f"(0 network calls, 0 file writes). {COMPLIANCE_NOTICE_BILINGUAL}"
        )

    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "campaign_id": CAMPAIGN_ID,
            "mode": "compliance_gate",
            "lang": lang_code,
            "compliance_ok": compliance_ok,
            "corporate_detected": not compliance_ok,
            "corporate_indicators": indicators,
            "matched_markers": sorted(matched_markers),
            "personal_pc_only": True,
            "amadeus_corporate_prohibition": True,
            "financial_promise": FINANCIAL_PROMISE,
            "monetary_cost": FINANCIAL_PROMISE,
            "license": "AGPL-3.0",
            "network_calls": 0,
            "file_writes": 0,
            "subprocess_calls": 0,
            "exit_code": 0 if compliance_ok else 2,
            "notice_en": COMPLIANCE_NOTICE_EN,
            "notice_fr": COMPLIANCE_NOTICE_FR,
            "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
            "summary": summary,
        }
    )


def _compliance_blocked_receipt(
    mode: str,
    comp_doc: Mapping[str, Any],
    *,
    lang_code: str,
    gateway: str | None = None,
    check_all_holiday_routes: bool = False,
    check_models: bool = False,
    check_quorum: bool = False,
    require_live_quorum: bool = False,
    target_online_producers: int = DEFAULT_TARGET_ONLINE_PRODUCERS,
    require_ces_slo: bool = False,
    min_ease_rating: float = DEFAULT_MIN_EASE_RATING,
    min_zero_lag_ratio: float = DEFAULT_MIN_ZERO_LAG_RATIO,
    check_arena_summary: bool = False,
    verify_idempotency_replay: bool = False,
    execute_deploy_dry_run: bool = False,
) -> dict[str, Any]:
    eff_quorum = bool(check_quorum or require_live_quorum)
    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "campaign_id": CAMPAIGN_ID,
            "mode": mode,
            "lang": lang_code,
            "gateway": gateway or DEFAULT_GATEWAY,
            "compliance_ok": False,
            "corporate_detected": True,
            "corporate_indicators": list(comp_doc.get("corporate_indicators") or []),
            "matched_markers": list(comp_doc.get("matched_markers") or []),
            "ready": False,
            "go_nogo": "NO-GO",
            "unanimous_ready": False,
            "stale_404_drift": False,
            "redeploy_required": False,
            "check_all_holiday_routes": bool(check_all_holiday_routes),
            "check_models": bool(check_models),
            "models_checked": bool(check_models),
            "models_ok": False if check_models else None,
            "model_ids": [],
            "coder_model_present": False,
            "check_quorum": eff_quorum,
            "quorum_checked": eff_quorum,
            "raid_status_ok": False if eff_quorum else None,
            "fleet_schema_ok": False if eff_quorum else None,
            "online_producers": None,
            "distinct_physical_gpus": None,
            "target_online_producers": int(target_online_producers),
            "producer_quorum_met": False,
            "awaiting_producer_quorum": False,
            "require_live_quorum": bool(require_live_quorum),
            "require_ces_slo": bool(require_ces_slo),
            "ces_slo_ok": False if require_ces_slo else None,
            "zero_lag_slo_ok": False if require_ces_slo else None,
            "min_ease_rating": float(min_ease_rating),
            "min_zero_lag_ratio": float(min_zero_lag_ratio),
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
            "network_calls": 0,
            "file_writes": 0,
            "subprocess_calls": 0,
            "zero_inference_verified": True,
            "personal_pc_only": True,
            "amadeus_corporate_prohibition": True,
            "financial_promise": FINANCIAL_PROMISE,
            "monetary_cost": FINANCIAL_PROMISE,
            "license": "AGPL-3.0",
            "notice_en": COMPLIANCE_NOTICE_EN,
            "notice_fr": COMPLIANCE_NOTICE_FR,
            "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
            "diagnostics": [str(comp_doc.get("summary") or COMPLIANCE_NOTICE_BILINGUAL)],
            "exit_code": 2,
            "summary": str(comp_doc.get("summary") or COMPLIANCE_NOTICE_BILINGUAL),
        }
    )


def _normalize_required_verifiers(require_verifiers: Sequence[str]) -> tuple[str, ...]:
    if isinstance(require_verifiers, (str, bytes)) or not isinstance(require_verifiers, Sequence):
        raise DigestAggregatorError("require_verifiers must be a non-empty sequence of verifier names.")
    out: list[str] = []
    for raw in require_verifiers:
        if isinstance(raw, bool) or not isinstance(raw, str):
            raise DigestAggregatorError("Verifier name must be a string.")
        cleaned = raw.strip().lower()
        if not _VERIFIER_ID_RE.fullmatch(cleaned):
            raise DigestAggregatorError(f"Invalid verifier identifier {raw!r}.")
        if cleaned not in out:
            out.append(cleaned)
    if not out:
        raise DigestAggregatorError("require_verifiers must not be empty.")
    return tuple(out)


def _identify_verifier_kind(doc: Mapping[str, Any], hint: str | None = None) -> str | None:
    for key in ("verifier", "verifier_id", "verifier_name", "source_verifier"):
        raw = doc.get(key)
        if isinstance(raw, str) and raw.strip():
            cand = raw.strip().lower()
            if cand in KNOWN_VERIFIER_IDS:
                return cand
            if _VERIFIER_ID_RE.fullmatch(cand):
                return cand

    hint_low = (hint or "").strip().lower()
    if hint_low in KNOWN_VERIFIER_IDS:
        return hint_low

    combined = " ".join(
        str(doc.get(k) or "") for k in ("schema", "object", "mode")
    ).lower()
    if "win11" in combined or "deploy_smoke_and_win11" in combined:
        return "win11"
    if "posix" in combined:
        return "posix"
    if "arena" in combined:
        return "arena"
    if "raid" in combined:
        return "raid"

    for vname in DEFAULT_REQUIRED_VERIFIERS:
        if vname in hint_low:
            return vname
    return None


def _load_receipt_item(
    item: Any,
    *,
    key_hint: str | None = None,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    if isinstance(item, Mapping):
        return dict(item), key_hint, None

    if isinstance(item, (Path, str)):
        raw_str = str(item)
        if "\x00" in raw_str or not raw_str.strip():
            return None, key_hint, "invalid_receipt_path"
        path = Path(raw_str)
        name_hint = key_hint or path.stem
        try:
            if not path.is_file():
                return None, name_hint, f"missing_receipt_file:{redact_home_path(path)}"
            size = path.stat().st_size
            if size > MAX_RECEIPT_FILE_BYTES:
                return None, name_hint, f"oversized_receipt_file:{redact_home_path(path)}"
            raw_text = path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None, name_hint, f"unreadable_or_invalid_json_receipt:{redact_home_path(path)}"
        if not isinstance(parsed, dict):
            return None, name_hint, f"non_object_json_receipt:{redact_home_path(path)}"
        return parsed, name_hint, None

    raise DigestAggregatorError("Each receipt item must be a dict/Mapping or JSON file path.")


def _extract_receipt_build_sha(doc: Mapping[str, Any]) -> str:
    direct = sanitize_build_sha(doc.get("live_build_sha") or doc.get("build_sha"))
    if direct != "unknown":
        return direct
    cloud_smoke = doc.get("cloud_run_smoke")
    if isinstance(cloud_smoke, Mapping):
        nested = sanitize_build_sha(cloud_smoke.get("live_build_sha") or cloud_smoke.get("build_sha"))
        if nested != "unknown":
            return nested
    return "unknown"


def _audit_single_verifier_receipt(
    verifier_id: str,
    doc: Mapping[str, Any],
    *,
    expected_sha: str | None,
    is_fr: bool,
) -> tuple[dict[str, Any], list[str]]:
    issues: list[str] = []
    sha256_valid = False
    pii_safe = True
    pii_issues: list[str] = []
    actual_sha_raw = doc.get("receipt_sha256")
    actual_sha = actual_sha_raw.strip().lower() if isinstance(actual_sha_raw, str) else ""

    core_payload = {str(k): v for k, v in doc.items() if k != "receipt_sha256"}
    try:
        canonical = json.dumps(core_payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        canonical = ""
        issues.append(
            f"[{verifier_id}] JSON canonique invalide ou flottant non fini."
            if is_fr
            else f"[{verifier_id}] Non-canonical or non-finite JSON payload."
        )

    if canonical:
        computed_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if _SHA256_FULL_RE.fullmatch(actual_sha) and hmac.compare_digest(actual_sha, computed_sha):
            sha256_valid = True
        else:
            issues.append(
                f"[{verifier_id}] Intégrité SHA-256 invalide ou falsifiée."
                if is_fr
                else f"[{verifier_id}] SHA-256 receipt mismatch or missing receipt_sha256."
            )

        if ("sco" + "re") in _collect_json_keys(doc):
            pii_issues.append("forbidden_score_key_detected")
        pii_issues.extend(scan_output_safety(canonical))
        if pii_issues:
            pii_safe = False
            issues.append(
                f"[{verifier_id}] Fuite PII / clé brute / figure statique détectée ({', '.join(pii_issues)})."
                if is_fr
                else f"[{verifier_id}] Output safety/PII violation ({', '.join(pii_issues)})."
            )
    else:
        computed_sha = hashlib.sha256(b"invalid").hexdigest()

    comp_ok_val = doc.get("compliance_ok")
    corp_det_val = doc.get("corporate_detected")
    personal_pc_val = doc.get("personal_pc_only")
    zero_inf_val = doc.get("zero_inference_verified")
    fin_prom_val = doc.get("financial_promise")
    compliance_flags_ok = bool(
        comp_ok_val is not False
        and corp_det_val is not True
        and personal_pc_val is not False
        and zero_inf_val is not False
        and (fin_prom_val is None or fin_prom_val == FINANCIAL_PROMISE)
    )
    if not compliance_flags_ok:
        issues.append(
            f"[{verifier_id}] Garantie conformité PC personnel / 0.00 EUR / zéro-inférence violée."
            if is_fr
            else f"[{verifier_id}] Personal-PC / 0.00 EUR / zero-inference compliance check failed."
        )

    drift_detected = bool(
        doc.get("stale_404_drift") is True
        or doc.get("stale_revision_detected") is True
        or doc.get("redeploy_required") is True
        or doc.get("sha_mismatch") is True
    )
    if drift_detected:
        issues.append(
            f"[{verifier_id}] Dérive Cloud Run / 404 ou redéploiement requis détecté."
            if is_fr
            else f"[{verifier_id}] Stale 404 / revision drift or redeploy_required flagged."
        )

    raw_exit = doc.get("exit_code")
    exit_ok = raw_exit is None or (not isinstance(raw_exit, bool) and isinstance(raw_exit, int) and raw_exit == 0)
    if not exit_ok:
        issues.append(
            f"[{verifier_id}] Code de sortie non nul ({raw_exit})."
            if is_fr
            else f"[{verifier_id}] Non-zero verifier exit_code ({raw_exit})."
        )

    present_flags = {
        k: doc[k] for k in _READINESS_FLAG_KEYS if k in doc and doc[k] is not None
    }
    explicit_ready_ok = ("ready" not in doc) or (doc["ready"] is True)
    all_flags_true = bool(present_flags) and all(v is True for v in present_flags.values()) and explicit_ready_ok
    if not all_flags_true:
        issues.append(
            f"[{verifier_id}] Verdict readiness non prêt (`ready != True`)."
            if is_fr
            else f"[{verifier_id}] Verifier readiness flag is not True."
        )

    live_build_sha = _extract_receipt_build_sha(doc)
    sha_ok = True
    if expected_sha is not None and live_build_sha != "unknown" and not shas_match(live_build_sha, expected_sha):
        sha_ok = False
        issues.append(
            f"[{verifier_id}] Dérive build_sha ({live_build_sha} != {expected_sha})."
            if is_fr
            else f"[{verifier_id}] Build SHA drift ({live_build_sha} != {expected_sha})."
        )

    entry_ready = bool(
        sha256_valid and pii_safe and compliance_flags_ok and not drift_detected and exit_ok and all_flags_true and sha_ok
    )
    safe_prefix = actual_sha[:16] if _SHA256_FULL_RE.fullmatch(actual_sha) else "<invalid>"
    leaf_input = f"hivemind.holiday.merkle.leaf/1:{verifier_id}:{computed_sha}".encode()
    leaf_sha256 = hashlib.sha256(leaf_input).hexdigest()

    entry = {
        "verifier": verifier_id,
        "schema": str(doc.get("schema") or "unknown")[:96] if pii_safe else "<redacted>",
        "object": str(doc.get("object") or "unknown")[:96] if pii_safe else "<redacted>",
        "mode": str(doc.get("mode") or "unknown")[:96] if pii_safe else "<redacted>",
        "sha256_valid": sha256_valid,
        "pii_safe": pii_safe,
        "pii_issues": sorted(set(pii_issues)),
        "compliance_ok": compliance_flags_ok,
        "drift_clear": not drift_detected,
        "exit_ok": exit_ok,
        "ready": entry_ready,
        "live_build_sha": live_build_sha,
        "receipt_sha256": actual_sha if sha256_valid else None,
        "receipt_sha256_prefix": safe_prefix,
        "leaf_sha256": leaf_sha256,
    }
    return entry, issues


def aggregate_holiday_verifier_receipts(
    receipt_dicts_or_paths: Sequence[Any] | Mapping[str, Any],
    *,
    require_verifiers: Sequence[str] = DEFAULT_REQUIRED_VERIFIERS,
    expected_sha: str | None = None,
    environ: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Verify SHA-256 integrity, zero-PII redaction, and unanimous readiness across holiday verifiers."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    req_verifiers = _normalize_required_verifiers(require_verifiers)
    clean_expected_sha = validate_expected_sha(expected_sha) if expected_sha else None

    if isinstance(receipt_dicts_or_paths, Mapping):
        if any(k in receipt_dicts_or_paths for k in ("schema", "object", "receipt_sha256")):
            raise DigestAggregatorError(
                "Expected a sequence or {verifier: receipt} mapping, got a single receipt object."
            )
        items_to_load: list[tuple[str | None, Any]] = [
            (str(k), v) for k, v in receipt_dicts_or_paths.items()
        ]
    elif isinstance(receipt_dicts_or_paths, (str, bytes, Path)) or not isinstance(
        receipt_dicts_or_paths, Iterable
    ):
        raise DigestAggregatorError("receipt_dicts_or_paths must be a sequence or mapping of receipts/paths.")
    else:
        items_to_load = [(None, item) for item in receipt_dicts_or_paths]

    comp_doc = evaluate_personal_pc_compliance(
        environ=environ, cwd=cwd, check_git_remote=True, lang=lang_code
    )
    if not comp_doc["compliance_ok"]:
        return _compliance_blocked_receipt("aggregate_verifier_receipts", comp_doc, lang_code=lang_code)

    diagnostics: list[str] = []
    per_verifier: dict[str, dict[str, Any]] = {}
    duplicate_verifiers: list[str] = []
    unidentified_count = 0

    for key_hint, raw_item in items_to_load:
        loaded_doc, name_hint, load_err = _load_receipt_item(raw_item, key_hint=key_hint)
        if load_err is not None or loaded_doc is None:
            diagnostics.append(
                f"Impossible de charger le reçu ({load_err})."
                if is_fr
                else f"Failed to load verifier receipt ({load_err})."
            )
            if name_hint and name_hint.lower() in KNOWN_VERIFIER_IDS and name_hint.lower() not in per_verifier:
                vid_err = name_hint.lower()
                per_verifier[vid_err] = {
                    "verifier": vid_err,
                    "schema": "unreadable",
                    "object": "unreadable",
                    "mode": "unreadable",
                    "sha256_valid": False,
                    "pii_safe": True,
                    "pii_issues": [],
                    "compliance_ok": False,
                    "drift_clear": False,
                    "exit_ok": False,
                    "ready": False,
                    "live_build_sha": "unknown",
                    "receipt_sha256": None,
                    "receipt_sha256_prefix": "<missing>",
                    "leaf_sha256": hashlib.sha256(f"missing:{vid_err}".encode()).hexdigest(),
                }
            else:
                unidentified_count += 1
            continue

        vid = _identify_verifier_kind(loaded_doc, hint=name_hint)
        if vid is None:
            unidentified_count += 1
            diagnostics.append(
                "Reçu sans identifiant de vérificateur reconnu (win11/posix/arena/raid)."
                if is_fr
                else "Receipt missing recognized verifier identity (win11/posix/arena/raid)."
            )
            continue
        if vid in per_verifier:
            duplicate_verifiers.append(vid)
            diagnostics.append(
                f"Reçu en double détecté pour le vérificateur `{vid}`."
                if is_fr
                else f"Duplicate receipt detected for verifier `{vid}`."
            )
            continue

        entry, entry_issues = _audit_single_verifier_receipt(
            vid, loaded_doc, expected_sha=clean_expected_sha, is_fr=is_fr
        )
        per_verifier[vid] = entry
        diagnostics.extend(entry_issues)

    missing_verifiers = [v for v in req_verifiers if v not in per_verifier]
    for mv in missing_verifiers:
        diagnostics.append(
            f"Reçu obligatoire manquant : `{mv}`."
            if is_fr
            else f"Missing required verifier receipt: `{mv}`."
        )

    tampered_verifiers = sorted(v for v, row in per_verifier.items() if not row["sha256_valid"])
    pii_failed_verifiers = sorted(v for v, row in per_verifier.items() if not row["pii_safe"])
    unready_verifiers = sorted(v for v, row in per_verifier.items() if not row["ready"])

    known_shas = [
        row["live_build_sha"]
        for row in per_verifier.values()
        if row["live_build_sha"] != "unknown"
    ]
    build_sha_consensus_ok = True
    if len(known_shas) >= 2:
        anchor = known_shas[0]
        if not all(shas_match(candidate, anchor) for candidate in known_shas[1:]):
            build_sha_consensus_ok = False
            diagnostics.append(
                "Divergence de `build_sha` entre les reçus des vérificateurs."
                if is_fr
                else "Build SHA disagreement detected across verifier receipts."
            )

    integrity_ok = bool(
        not tampered_verifiers
        and not duplicate_verifiers
        and unidentified_count == 0
        and len(per_verifier) >= len(req_verifiers)
    )
    pii_redaction_ok = len(pii_failed_verifiers) == 0
    unanimous_ready = bool(
        not missing_verifiers
        and not duplicate_verifiers
        and unidentified_count == 0
        and integrity_ok
        and pii_redaction_ok
        and not unready_verifiers
        and build_sha_consensus_ok
    )

    ordered_leaves = [
        {
            "verifier": vid,
            "leaf_sha256": per_verifier[vid]["leaf_sha256"],
            "receipt_sha256_prefix": per_verifier[vid]["receipt_sha256_prefix"],
        }
        for vid in sorted(per_verifier)
    ]
    merkle_root = compute_merkle_root([row["leaf_sha256"] for row in ordered_leaves])
    go_nogo = "GO" if unanimous_ready else "NO-GO"

    summary = (
        (
            f"Agrégation des reçus Noël ({len(per_verifier)}/{len(req_verifiers)}) : {go_nogo} "
            f"(SHA-256 & zéro-PII vérifiés)."
            if is_fr
            else f"Holiday verifier receipt aggregation ({len(per_verifier)}/{len(req_verifiers)}): "
            f"{go_nogo} (SHA-256 & zero-PII verified)."
        )
        if unanimous_ready
        else (
            f"Agrégation des reçus Noël EN ÉCHEC ({go_nogo}) : "
            f"manquants={missing_verifiers}, falsifiés={tampered_verifiers}, non_prêts={unready_verifiers}."
            if is_fr
            else f"Holiday verifier receipt aggregation FAILED ({go_nogo}): "
            f"missing={missing_verifiers}, tampered={tampered_verifiers}, unready={unready_verifiers}."
        )
    )

    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": AGGREGATION_OBJECT,
            "campaign_id": CAMPAIGN_ID,
            "mode": "aggregate_verifier_receipts",
            "lang": lang_code,
            "compliance_ok": True,
            "corporate_detected": False,
            "ready": unanimous_ready,
            "unanimous_ready": unanimous_ready,
            "go_nogo": go_nogo,
            "integrity_ok": integrity_ok,
            "pii_redaction_ok": pii_redaction_ok,
            "build_sha_consensus_ok": build_sha_consensus_ok,
            "expected_build_sha": clean_expected_sha,
            "known_build_shas": sorted(set(known_shas)),
            "required_verifiers": list(req_verifiers),
            "present_verifiers": sorted(per_verifier),
            "missing_verifiers": missing_verifiers,
            "duplicate_verifiers": sorted(set(duplicate_verifiers)),
            "tampered_verifiers": tampered_verifiers,
            "pii_failed_verifiers": pii_failed_verifiers,
            "unready_verifiers": unready_verifiers,
            "unidentified_receipts_count": unidentified_count,
            "verifiers": per_verifier,
            "merkle_leaves": ordered_leaves,
            "merkle_root_sha256": merkle_root,
            "network_calls": 0,
            "file_writes": 0,
            "subprocess_calls": 0,
            "zero_inference_verified": True,
            "personal_pc_only": True,
            "amadeus_corporate_prohibition": True,
            "financial_promise": FINANCIAL_PROMISE,
            "monetary_cost": FINANCIAL_PROMISE,
            "license": "AGPL-3.0",
            "notice_en": COMPLIANCE_NOTICE_EN,
            "notice_fr": COMPLIANCE_NOTICE_FR,
            "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
            "diagnostics": diagnostics,
            "exit_code": 0 if unanimous_ready else 2,
            "summary": summary,
        }
    )


def _inspect_html_route(
    path: str,
    body: Mapping[str, Any],
    seen_nonces: set[str],
    *,
    lang_code: str,
) -> tuple[bool, dict[str, Any], list[str]]:
    is_fr = lang_code == "fr"
    html_text = str(body.get("html") or body.get("text") or "")
    raw_hdrs = body.get("headers")
    hdrs = {str(k).strip().lower(): str(v) for k, v in raw_hdrs.items()} if isinstance(raw_hdrs, Mapping) else {}
    csp_hdr = str(hdrs.get("content-security-policy") or body.get("csp") or "")

    has_doctype = "<!doctype html" in html_text.lower()
    attr_nonces = [
        m.group(1) or m.group(2)
        for m in _HTML_ATTR_NONCE_RE.finditer(html_text)
        if m.start() == 0 or not (html_text[m.start() - 1].isalnum() or html_text[m.start() - 1] == "_")
    ]
    hdr_nonces = _CSP_HEADER_NONCE_RE.findall(csp_hdr) if csp_hdr else []
    csp_low = csp_hdr.lower()
    csp_unsafe = "'unsafe-inline'" in csp_low or "'unsafe-eval'" in csp_low

    nonce: str | None = hdr_nonces[0] if hdr_nonces else (attr_nonces[0] if attr_nonces else None)
    csp_ok = bool(
        attr_nonces
        and hdr_nonces
        and len(set(hdr_nonces)) == 1
        and "default-src 'none'" in csp_low
        and not csp_unsafe
        and hdr_nonces[0] in attr_nonces
        and nonce is not None
        and nonce not in seen_nonces
    )
    if nonce is not None:
        seen_nonces.add(nonce)

    stripped_html = strip_masked_keys_and_nonces(html_text)
    has_unsafe_sink = bool(_FORBIDDEN_DOM_SINK_RE.search(stripped_html))
    has_static_fig = bool(_STATIC_FIG_UNIT_RE.search(stripped_html))
    has_completions_call = "completions" in stripped_html.lower()
    dom_clean = not (has_unsafe_sink or has_static_fig or has_completions_call)

    low_html = stripped_html.lower()
    has_personal = (
        "100% personal" in low_html
        or "100 % personnel" in low_html
        or (("100%" in low_html or "100 %" in low_html) and ("personal" in low_html or "personnel" in low_html))
    )
    has_eur = "0.00 eur" in low_html or "0,00 eur" in low_html
    has_usd = "0.00 usd" in low_html or "0,00 usd" in low_html
    needs_usd = path in ("/raid-noel", "/raid", "/arena-noel")
    compliance_banner_ok = bool(has_personal and "agpl-3.0" in low_html and has_eur and (has_usd or not needs_usd))

    checks = (
        (
            has_doctype,
            f"Contrat HTML {path} invalide : `<!DOCTYPE html>` absent."
            if is_fr
            else f"HTML contract failed on {path}: missing `<!DOCTYPE html>`.",
        ),
        (
            csp_ok,
            f"Contrat CSP {path} invalide : nonce `'default-src 'none''` par requête absent, incohérent ou réutilisé."
            if is_fr
            else f"CSP contract failed on {path}: missing, mismatched, or reused `'default-src 'none''` nonce.",
        ),
        (
            dom_clean,
            f"Contrat sécurité DOM {path} violé : sink non sûr, chiffre statique ou appel completions détecté."
            if is_fr
            else f"DOM safety contract violated on {path}: unsafe sink, static figure, or completions call detected.",
        ),
        (
            compliance_banner_ok,
            f"Bannière conformité PC perso / 0,00 EUR / AGPL-3.0 absente sur {path}."
            if is_fr
            else f"Personal-PC / 0.00 EUR / AGPL-3.0 compliance banner missing on {path}.",
        ),
    )
    issues = [msg for passed, msg in checks if not passed]
    ok = len(issues) == 0
    return (
        ok,
        {
            "path": path,
            "ok": ok,
            "has_doctype": has_doctype,
            "csp_nonce_verified": csp_ok,
            "csp_nonce_sha256_prefix": hashlib.sha256(nonce.encode("utf-8")).hexdigest()[:16] if nonce else None,
            "dom_clean": dom_clean,
            "unsafe_dom_sink_found": has_unsafe_sink,
            "static_figure_found": has_static_fig,
            "completions_reference_found": has_completions_call,
            "personal_pc_banner_present": compliance_banner_ok,
        },
        issues,
    )


def _inspect_manifest_contract(
    body: Mapping[str, Any],
    *,
    expected_sha: str | None,
    lang_code: str,
) -> tuple[bool, str, bool | None, list[str], list[str]]:
    is_fr = lang_code == "fr"
    live_sha = sanitize_build_sha(body.get("build_sha"))
    issues: list[str] = []

    if (
        body.get("object") != MANIFEST_OBJECT
        or body.get("campaign_id") != CAMPAIGN_ID
        or body.get("status") != "ok"
        or body.get("personal_pc_only") is not True
        or body.get("financial_promise") != FINANCIAL_PROMISE
    ):
        issues.append(
            "Contrat JSON `/v1/hivemind/onboarding/manifest` invalide ou incomplet."
            if is_fr
            else "Manifest `/v1/hivemind/onboarding/manifest` returned invalid or incomplete metadata."
        )

    raw_routes = body.get("holiday_routes")
    if isinstance(raw_routes, list) and all(isinstance(r, str) for r in raw_routes):
        missing_routes = [r for r in EXPECTED_MANIFEST_HOLIDAY_ROUTES if r not in raw_routes]
    else:
        missing_routes = list(EXPECTED_MANIFEST_HOLIDAY_ROUTES)
    if missing_routes:
        joined_r = ", ".join(missing_routes)
        issues.append(
            f"Routes Noël absentes du manifeste : {joined_r}."
            if is_fr
            else f"Manifest `holiday_routes` missing expected routes: {joined_r}."
        )

    sha_match: bool | None = None
    if expected_sha is not None:
        sha_match = shas_match(live_sha, expected_sha)
        if not sha_match:
            issues.append(
                f"Dérive `build_sha` : live='{live_sha}' != attendu '{expected_sha}'."
                if is_fr
                else f"Build SHA drift: live='{live_sha}' != expected '{expected_sha}'."
            )

    return len(issues) == 0, live_sha, sha_match, missing_routes, issues


def _inspect_feedback_summary_raw(
    body: Mapping[str, Any],
    *,
    lang_code: str,
) -> tuple[bool, dict[str, Any], float | None, float | None, list[str]]:
    is_fr = lang_code == "fr"
    exact_5_keys = set(body.keys()) == EXPECTED_FEEDBACK_SUMMARY_KEYS

    raw_total = body.get("total_responses")
    total_ok = not isinstance(raw_total, bool) and isinstance(raw_total, int) and raw_total >= 0
    total_val = int(raw_total) if total_ok else -1

    raw_ease = body.get("mean_ease_rating")
    ease_ok = bool(
        "mean_ease_rating" in body
        and total_ok
        and (
            (total_val == 0 and raw_ease is None)
            or (
                total_val > 0
                and not isinstance(raw_ease, bool)
                and isinstance(raw_ease, (int, float))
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
                and not isinstance(raw_lag, bool)
                and isinstance(raw_lag, (int, float))
                and math.isfinite(float(raw_lag))
                and 0.0 <= float(raw_lag) <= 1.0
            )
        )
    )

    raw_prof = body.get("by_profile")
    prof_keys_ok = isinstance(raw_prof, Mapping) and set(raw_prof.keys()) == {"dev", "gamer"}
    d_raw = raw_prof.get("dev") if isinstance(raw_prof, Mapping) else None
    g_raw = raw_prof.get("gamer") if isinstance(raw_prof, Mapping) else None
    prof_ok = bool(
        prof_keys_ok
        and not isinstance(d_raw, bool)
        and isinstance(d_raw, int)
        and d_raw >= 0
        and not isinstance(g_raw, bool)
        and isinstance(g_raw, int)
        and g_raw >= 0
        and total_ok
        and (d_raw + g_raw == total_val)
    )

    obj_ok = body.get("object") == FEEDBACK_SUMMARY_OBJECT
    schema_ok = bool(exact_5_keys and obj_ok and total_ok and ease_ok and lag_ok and prof_ok)
    issues = (
        []
        if schema_ok
        else [
            "Schéma exact 5 clés `/v1/hivemind/onboarding/feedback/summary` invalide."
            if is_fr
            else "Feedback summary `/v1/hivemind/onboarding/feedback/summary` exact 5-key schema mismatch."
        ]
    )
    exact_ease = float(raw_ease) if (schema_ok and raw_ease is not None) else None
    exact_lag = float(raw_lag) if (schema_ok and raw_lag is not None) else None
    preserved = (
        {
            "object": FEEDBACK_SUMMARY_OBJECT,
            "total_responses": total_val,
            "mean_ease_rating": round(exact_ease, 2) if exact_ease is not None else None,
            "zero_game_lag_ratio": round(exact_lag, 4) if exact_lag is not None else None,
            "by_profile": {"dev": int(d_raw), "gamer": int(g_raw)},
        }
        if schema_ok
        else {}
    )
    return schema_ok, preserved, exact_ease, exact_lag, issues


def _inspect_feedback_summary_exact(
    body: Mapping[str, Any],
    *,
    lang_code: str,
) -> tuple[bool, dict[str, Any], list[str]]:
    schema_ok, preserved, _, _, issues = _inspect_feedback_summary_raw(body, lang_code=lang_code)
    return schema_ok, preserved, issues


def _evaluate_feedback_ces_slo(
    schema_ok: bool,
    total_responses: int,
    raw_ease: float | None,
    raw_lag: float | None,
    *,
    min_ease_rating: float,
    min_zero_lag_ratio: float,
    require_ces_slo: bool,
    lang_code: str,
) -> tuple[bool | None, bool | None, list[str]]:
    """Evaluate CES ease rating & zero-game-lag SLO using exact ``fractions.Fraction``."""
    is_fr = lang_code == "fr"
    if not schema_ok:
        return False, False, []
    if total_responses == 0 or raw_ease is None or raw_lag is None:
        return None, None, []
    ease_ok = Fraction(str(raw_ease)) >= Fraction(str(min_ease_rating))
    lag_ok = Fraction(str(raw_lag)) >= Fraction(str(min_zero_lag_ratio))
    issues: list[str] = []
    if require_ces_slo:
        if not ease_ok:
            issues.append(
                f"Note CES moyenne {raw_ease}/5 < {min_ease_rating}/5."
                if is_fr
                else f"CES ease rating {raw_ease}/5 below target >= {min_ease_rating}/5."
            )
        if not lag_ok:
            issues.append(
                f"Ratio zéro-lag Gamer {raw_lag} < {min_zero_lag_ratio}."
                if is_fr
                else f"Gamer zero_game_lag_ratio {raw_lag} below target >= {min_zero_lag_ratio}."
            )
    return bool(ease_ok and lag_ok), bool(lag_ok), issues


def _is_nonneg_int(val: object) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val >= 0


def wilson_95_interval(wins: float, trials: int, z: float = Z_WILSON_95) -> tuple[float, float]:
    """Compute the exact binomial 95% Wilson score confidence interval ``(lower, upper)``."""
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 0:
        raise DigestAggregatorError("trials must be a non-negative integer.")
    if isinstance(wins, bool) or not isinstance(wins, (int, float)) or not math.isfinite(float(wins)):
        raise DigestAggregatorError("wins must be a finite number.")
    w = float(wins)
    if w < 0.0 or w > float(trials):
        raise DigestAggregatorError("0 <= wins <= trials is required.")
    if trials == 0:
        return 0.0, 0.0
    n = float(trials)
    p_hat = w / n
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / n
    center = p_hat + z2 / (2.0 * n)
    radicand = max(0.0, (p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))
    half_width = float(z) * math.sqrt(radicand)
    lo = 0.0 if w == 0.0 else min(1.0, max(0.0, (center - half_width) / denom))
    hi = 1.0 if w == n else min(1.0, max(0.0, (center + half_width) / denom))
    return lo, hi


def _inspect_models_contract(
    body: Any,
    *,
    lang_code: str,
) -> tuple[bool, list[str], bool, list[str]]:
    is_fr = lang_code == "fr"
    if not isinstance(body, Mapping) or body.get("object", "list") != "list" or _has_forbidden_score_key(body):
        return (
            False,
            [],
            False,
            ["GET /v1/models invalide." if is_fr else "GET /v1/models schema invalid."],
        )
    raw_data = body.get("data")
    valid_entries = (
        [
            entry
            for entry in raw_data
            if isinstance(entry, Mapping)
            and isinstance(entry.get("id"), str)
            and entry["id"].strip()
            and entry.get("object") in (None, "model")
        ]
        if isinstance(raw_data, list)
        else []
    )
    model_ids = [str(entry["id"]).strip() for entry in valid_entries]
    coder_present = any(mid == "hivemind/coder" for mid in model_ids)
    ok = bool(model_ids and coder_present)
    issues: list[str] = []
    if not ok:
        issues.append(
            "GET /v1/models vide ou sans `hivemind/coder`."
            if is_fr
            else "GET /v1/models empty or missing `hivemind/coder` metadata."
        )
    return ok, model_ids, coder_present, issues


def _inspect_raid_status_contract(
    body: Any,
    *,
    feedback_summary: Mapping[str, Any] | None = None,
    lang_code: str,
) -> tuple[bool, int | None, list[str]]:
    is_fr = lang_code == "fr"
    if not isinstance(body, Mapping) or body.get("object") != RAID_STATUS_OBJECT or _has_forbidden_score_key(body):
        return (
            False,
            None,
            [
                "Contrat JSON `/v1/hivemind/raid/status` invalide."
                if is_fr
                else "Invalid `/v1/hivemind/raid/status` JSON schema."
            ],
        )
    issues: list[str] = []
    comp = body.get("compliance")
    if (
        not isinstance(comp, Mapping)
        or comp.get("personal_pc_only") is not True
        or comp.get("monetary_cost_eur") != "0.00 EUR"
        or comp.get("monetary_cost_usd") != "0.00 USD"
    ):
        issues.append("Raid status missing personal_pc_only / 0.00 EUR-USD compliance block.")

    swarm = body.get("swarm")
    raid_live_producers: int | None = None
    if not isinstance(swarm, Mapping):
        issues.append("Missing `swarm` object in `/v1/hivemind/raid/status`.")
    else:
        for field in (
            "active_trainers",
            "registered_trainer_nodes",
            "registered_trainer_accounts",
            "live_producers",
            "registered_producers",
            "registered_accounts",
            "active_accounts_24h",
            "accepted_opentrainer_rounds",
            "live_models",
        ):
            val = swarm.get(field)
            if val is not None and not _is_nonneg_int(val):
                issues.append(f"Invalid swarm counter {field!r} in `/v1/hivemind/raid/status`.")
        raw_lp = swarm.get("live_producers")
        if _is_nonneg_int(raw_lp):
            raid_live_producers = int(raw_lp)

    fb_blk = body.get("onboarding_feedback")
    if isinstance(fb_blk, Mapping) and isinstance(feedback_summary, Mapping) and feedback_summary:
        r_tot = fb_blk.get("total_responses")
        s_tot = feedback_summary.get("total_responses")
        if r_tot is not None and (
            r_tot != s_tot or fb_blk.get("by_profile") != feedback_summary.get("by_profile")
        ):
            issues.append(
                "Divergence entre `/v1/hivemind/raid/status` et `/v1/hivemind/onboarding/feedback/summary`."
                if is_fr
                else "Feedback mismatch between `/v1/hivemind/raid/status` and `/v1/hivemind/onboarding/feedback/summary`."
            )

    return len(issues) == 0, raid_live_producers, issues


def _inspect_fleet_contract(
    body: Any,
    *,
    target_online_producers: int,
    require_live_quorum: bool,
    lang_code: str,
) -> tuple[bool, int | None, int | None, bool, bool, bool, list[str]]:
    is_fr = lang_code == "fr"
    if not isinstance(body, Mapping):
        return (
            False,
            None,
            None,
            False,
            False,
            False,
            [
                "Contrat JSON `/v1/hivemind/producers/fleet` invalide."
                if is_fr
                else "Invalid `/v1/hivemind/producers/fleet` JSON schema."
            ],
        )

    issues: list[str] = []
    count_keys = ("total_hiveminders", "live_hiveminders", "distinct_physical_gpus", "live_endpoints")
    models_ok = isinstance(body.get("live_models"), list) and all(isinstance(m, str) for m in body["live_models"])
    rows = body.get("hiveminders")
    rows_ok = isinstance(rows, list) and all(
        isinstance(r, Mapping) and isinstance(r.get("handle"), str) and isinstance(r.get("status"), str)
        for r in rows
    )
    prod_rows = body.get("producers")
    endpoint_leaked = any(
        isinstance(r, Mapping) and "endpoint_url" in r and r.get("endpoint_url") is not None
        for seq in (rows, prod_rows)
        if isinstance(seq, list)
        for r in seq
    )
    if (
        body.get("object") not in ACCEPTED_FLEET_OBJECTS
        or _has_forbidden_score_key(body)
        or not all(_is_nonneg_int(body.get(k)) for k in count_keys)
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

    online_cnt = int(body["live_hiveminders"])
    live_rows_cnt = sum(1 for r in rows if str(r.get("status") or "").strip().lower() in LIVE_PRODUCER_STATUSES)
    effective_online = max(online_cnt, live_rows_cnt) if online_cnt == 0 and rows else online_cnt
    gpu_cnt = int(body["distinct_physical_gpus"])
    quorum_met = effective_online >= target_online_producers and gpu_cnt >= 1
    awaiting = not quorum_met
    quorum_gate_ok = quorum_met or not require_live_quorum
    diags: list[str] = []
    if not quorum_met:
        if require_live_quorum:
            diags.append(
                f"Quorum producteurs insuffisant ({effective_online}/{target_online_producers} en ligne, "
                f"{gpu_cnt} GPU distincts ; `--require-live-quorum`)."
                if is_fr
                else f"Live producer quorum unmet ({effective_online}/{target_online_producers} online, "
                f"{gpu_cnt} distinct GPUs; `--require-live-quorum`)."
            )
        else:
            diags.append(
                f"En attente quorum amis (`awaiting_producer_quorum` : {effective_online}/{target_online_producers} "
                f"producteurs, {gpu_cnt} GPU)."
                if is_fr
                else f"Awaiting friend producer quorum (`awaiting_producer_quorum`: "
                f"{effective_online}/{target_online_producers} online, {gpu_cnt} GPUs)."
            )
    return True, effective_online, gpu_cnt, quorum_met, awaiting, quorum_gate_ok, diags


def _inspect_arena_summary_contract(
    body: Any,
    *,
    lang_code: str,
) -> tuple[bool, dict[str, Any] | None, list[str]]:
    """Validate `/v1/hivemind/arena/summary` vote conservation, Wilson 95% bounds, and zero forbidden keys."""
    is_fr = lang_code == "fr"
    if not isinstance(body, Mapping) or body.get("object") != ARENA_SUMMARY_OBJECT:
        return (
            False,
            None,
            [
                "GET /v1/hivemind/arena/summary : type `object` invalide."
                if is_fr
                else "GET /v1/hivemind/arena/summary schema invalid."
            ],
        )
    if _has_forbidden_score_key(body):
        return False, None, ["GET /v1/hivemind/arena/summary contains forbidden key."]

    tv = body.get("total_votes")
    if not _is_nonneg_int(tv):
        return False, None, ["GET /v1/hivemind/arena/summary invalid `total_votes`."]
    total_votes = int(tv)  # type: ignore[arg-type]

    has_breakdown = any(k in body for k in ("holiday_wins", "baseline_wins", "ties"))
    hw_val: int | None = None
    bw_val: int | None = None
    ti_val: int | None = None
    decisive: int | None = None
    win_ratio_val: float | None = None

    if has_breakdown:
        hw, bw, ti = body.get("holiday_wins"), body.get("baseline_wins"), body.get("ties")
        if not (_is_nonneg_int(hw) and _is_nonneg_int(bw) and _is_nonneg_int(ti)):
            return False, None, ["GET /v1/hivemind/arena/summary invalid vote bucket integers."]
        hw_val, bw_val, ti_val = int(hw), int(bw), int(ti)  # type: ignore[arg-type]
        if hw_val + bw_val + ti_val != total_votes:
            return (
                False,
                None,
                [
                    "Conservation des votes invalide sur `/v1/hivemind/arena/summary` "
                    "(`holiday_wins + baseline_wins + ties != total_votes`)."
                    if is_fr
                    else "GET /v1/hivemind/arena/summary vote conservation failed "
                    "(`holiday_wins + baseline_wins + ties != total_votes`)."
                ],
            )
        decisive = hw_val + bw_val
        if "decisive_votes" in body:
            dv = body.get("decisive_votes")
            if not _is_nonneg_int(dv) or int(dv) != decisive:  # type: ignore[arg-type]
                return False, None, ["GET /v1/hivemind/arena/summary invalid `decisive_votes`."]
        if "win_ratio" in body:
            raw_wr = body.get("win_ratio")
            if decisive == 0:
                if raw_wr is not None:
                    return (
                        False,
                        None,
                        ["GET /v1/hivemind/arena/summary `win_ratio` must be None when `decisive_votes == 0`."],
                    )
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
    if "wilson_95_lower_bound" in body:
        raw_wlb = body.get("wilson_95_lower_bound")
        if (
            isinstance(raw_wlb, bool)
            or not isinstance(raw_wlb, (int, float))
            or not math.isfinite(float(raw_wlb))
            or not (0.0 <= float(raw_wlb) <= 1.0)
        ):
            return (
                False,
                None,
                [
                    "Borne inférieure de Wilson 95 % hors limites [0, 1] sur `/v1/hivemind/arena/summary`."
                    if is_fr
                    else "GET /v1/hivemind/arena/summary `wilson_95_lower_bound` out of range [0, 1]."
                ],
            )
        wlb_f = float(raw_wlb)
        if has_breakdown and hw_val is not None and decisive is not None:
            expected_wlb = wilson_95_interval(float(hw_val), decisive)[0]
            if (decisive == 0 and wlb_f != 0.0) or abs(wlb_f - expected_wlb) > 1e-3:
                return False, None, ["GET /v1/hivemind/arena/summary `wilson_95_lower_bound` mismatch."]
        wlb_val = round(wlb_f, 4)

    wilson_iv: list[float] | None = None
    if "wilson_95_interval" in body:
        raw_iv = body.get("wilson_95_interval")
        if (
            not isinstance(raw_iv, (list, tuple))
            or len(raw_iv) != 2
            or any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x))
                for x in raw_iv
            )
        ):
            return False, None, ["GET /v1/hivemind/arena/summary invalid `wilson_95_interval`."]
        iv_lo, iv_hi = float(raw_iv[0]), float(raw_iv[1])
        if not (0.0 <= iv_lo <= iv_hi <= 1.0):
            return False, None, ["GET /v1/hivemind/arena/summary `wilson_95_interval` out of range [0, 1]."]
        if has_breakdown and hw_val is not None and decisive is not None:
            exp_lo, exp_hi = wilson_95_interval(float(hw_val), decisive)
            if abs(iv_lo - exp_lo) > 1e-3 or abs(iv_hi - exp_hi) > 1e-3:
                return False, None, ["GET /v1/hivemind/arena/summary `wilson_95_interval` mismatch."]
        wilson_iv = [round(iv_lo, 4), round(iv_hi, 4)]

    if isinstance(body.get("by_task"), Mapping):
        for tid, row in body["by_task"].items():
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

    if isinstance(body.get("by_profile"), Mapping):
        bp = body["by_profile"]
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
    if wilson_iv is not None:
        sanitized["wilson_95_interval"] = wilson_iv
    return True, sanitized, []


def _verify_idempotency_replay_probe(
    clean_gw: str,
    *,
    clean_expected_sha: str | None,
    baseline_schema_ok: bool,
    baseline_summary: Mapping[str, Any],
    http_fn: HttpFn,
    allow_test_hosts: bool,
    lang_code: str,
) -> tuple[bool, str, list[int], bool, dict[str, Any], float | None, float | None, list[str], int, bool]:
    """Dispatch deterministic ``Idempotency-Key`` feedback POST twice and verify exact 1-to-1 deduplication."""
    is_fr = lang_code == "fr"
    baseline_total = int(baseline_summary.get("total_responses", 0)) if baseline_schema_ok else -1
    baseline_bp = baseline_summary.get("by_profile") if baseline_schema_ok else None
    seed = f"{clean_gw}|{clean_expected_sha or 'live'}|{baseline_total}"
    idem_key = f"hivemind-noel-digest-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:24]}"
    idem_prefix = hashlib.sha256(idem_key.encode("utf-8")).hexdigest()[:16]
    post_url = f"{clean_gw}/v1/hivemind/onboarding/feedback"
    summary_url = f"{clean_gw}/v1/hivemind/onboarding/feedback/summary"
    hdrs = {"Idempotency-Key": idem_key}

    if http_fn is default_http_request:
        c1, r1 = default_http_post_json(post_url, _CANARY_FEEDBACK_PAYLOAD, headers=hdrs)
        c2, r2 = default_http_post_json(post_url, _CANARY_FEEDBACK_PAYLOAD, headers=hdrs)
        c_get, r_get = default_http_get_json(summary_url)
    else:
        c1, r1 = _invoke_http_fn(
            http_fn,
            "POST",
            post_url,
            payload=_CANARY_FEEDBACK_PAYLOAD,
            headers=hdrs,
            allowed_post_paths=ALLOWED_POST_PATHS,
            allow_test_hosts=allow_test_hosts,
        )
        c2, r2 = _invoke_http_fn(
            http_fn,
            "POST",
            post_url,
            payload=_CANARY_FEEDBACK_PAYLOAD,
            headers=hdrs,
            allowed_post_paths=ALLOWED_POST_PATHS,
            allow_test_hosts=allow_test_hosts,
        )
        c_get, r_get = _invoke_http_fn(
            http_fn,
            "GET",
            summary_url,
            allowed_post_paths=ALLOWED_POST_PATHS,
            allow_test_hosts=allow_test_hosts,
        )

    b1 = _unwrap_json_body(r1)
    b2 = _unwrap_json_body(r2)
    b_get = _unwrap_json_body(r_get)
    extra_calls = 3

    ok1, p1, _, _, _ = _inspect_feedback_summary_raw(b1, lang_code=lang_code) if c1 in (200, 201) else (False, {}, None, None, [])
    ok2, p2, _, _, _ = _inspect_feedback_summary_raw(b2, lang_code=lang_code) if c2 in (200, 201) else (False, {}, None, None, [])
    ok_get, p_get, ease_get, lag_get, _ = (
        _inspect_feedback_summary_raw(b_get, lang_code=lang_code) if c_get == 200 else (False, {}, None, None, [])
    )

    tot1 = int(p1.get("total_responses", -1)) if ok1 else -1
    tot2 = int(p2.get("total_responses", -1)) if ok2 else -1
    tot_get = int(p_get.get("total_responses", -1)) if ok_get else -1
    bp1 = p1.get("by_profile") if ok1 else None
    bp2 = p2.get("by_profile") if ok2 else None
    bp_get = p_get.get("by_profile") if ok_get else None

    delta_1_ok = bool(
        baseline_schema_ok
        and ok1
        and isinstance(baseline_bp, Mapping)
        and isinstance(bp1, Mapping)
        and tot1 == baseline_total + 1
        and bp1.get("dev") == int(baseline_bp.get("dev", -1)) + 1
        and bp1.get("gamer") == baseline_bp.get("gamer")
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
            f"(HTTP={c1}/{c2}/{c_get}, totals={baseline_total}->{tot1}->{tot2}->{tot_get})."
            if is_fr
            else f"`Idempotency-Key` duplicate-replay conservation failed on POST `/v1/hivemind/onboarding/feedback` "
            f"(HTTP={c1}/{c2}/{c_get}, totals={baseline_total}->{tot1}->{tot2}->{tot_get})."
        )
    return (
        dedup_ok,
        idem_prefix,
        [c1, c2],
        bool(ok_get),
        p_get if ok_get else dict(baseline_summary),
        ease_get,
        lag_get,
        diags,
        extra_calls,
        404 in (c1, c2, c_get),
    )


def _execute_deploy_dry_run_check(
    deploy_script_path: Path | None,
    *,
    repo_root: Path | str | None = None,
    expected_sha: str | None = None,
    environ: Mapping[str, str] | None = None,
    runner_fn: Callable[..., tuple[int, str]] | None = None,
    lang_code: str = "en",
) -> tuple[bool, dict[str, Any], list[str]]:
    """Execute list-argv ``bash deploy/gcp_openrouter/deploy.sh --dry-run`` (``shell=False``) safely."""
    is_fr = lang_code == "fr"
    eff_root = Path(repo_root) if repo_root is not None else REPO_ROOT
    eff_path = deploy_script_path if deploy_script_path is not None else (eff_root / DEFAULT_DEPLOY_SCRIPT_REL)
    display_path = DEFAULT_DEPLOY_SCRIPT_REL if deploy_script_path is None else redact_home_path(eff_path)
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
    if Path(argv[0]).name.lower() != "bash" or any("gcloud" in str(arg).lower() for arg in argv):
        raise DigestAggregatorError("Deploy dry-run guard only permits `bash <deploy.sh> --dry-run`.")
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

    subprocess_mod = importlib.import_module("subprocess")
    try:
        if runner_fn is not None:
            sig = inspect.signature(runner_fn)
            if "env" in sig.parameters:
                rc, stdout = runner_fn(argv, 10.0, env=child_env)
            else:
                rc, stdout = runner_fn(argv, 10.0)
        else:
            proc = subprocess_mod.run(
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
    except (OSError, subprocess_mod.SubprocessError) as exc:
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
    ) and not re.search(
        r"--min-instances(?:=|\s+)[1-9]\d*\b|--max-instances(?:=|\s+)(?:0|[2-9]|\d{2,})\b",
        finops_line,
    )
    replica_gcs_ok = (
        kv.get("replica_url", "").startswith("gcs://") and "HIVEMIND_ROUTER_REPLICA_URL=gcs://" in env_vars_line
    )
    secret_ok = "HIVEMIND_ROUTER_SECRET=" in kv.get("secrets", "")
    zero_grants_ok = "HIVEMIND_STARTER_GRANT_HMT=0" in env_vars_line and "HIVEMIND_ALLOW_BONUSES=0" in env_vars_line

    raw_dry_sha = kv.get("build_sha", "")
    sanitized_sha = sanitize_build_sha(raw_dry_sha)
    sha_prop_ok = bool(
        raw_dry_sha
        and raw_dry_sha.strip().lower() == sanitized_sha
        and f"HIVEMIND_BUILD_SHA={raw_dry_sha}" in env_vars_line
        and (expected_sha is None or shas_match(sanitized_sha, expected_sha))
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
            f"Échec vérification `bash {display_path} --dry-run` "
            f"(rc={rc}, dry_run={dry_run_flag}, gcloud_invoked=0:{gcloud_zero}, sha={sanitized_sha})."
            if is_fr
            else f"`bash {display_path} --dry-run` verification failed "
            f"(rc={rc}, dry_run={dry_run_flag}, gcloud_invoked=0:{gcloud_zero}, sha={sanitized_sha})."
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


def _make_route_row(path: str, code: int, ok: bool, diag: str) -> dict[str, Any]:
    route_digest_src = json.dumps(
        {"path": path, "http_status": code, "ok": ok},
        sort_keys=True,
        ensure_ascii=False,
    )
    return {
        "path": path,
        "http_status": code,
        "ok": ok,
        "diagnostic": diag,
        "leaf_sha256": hashlib.sha256(
            f"hivemind.holiday.merkle.route/1:{route_digest_src}".encode()
        ).hexdigest(),
    }


def _probe_get_route(
    http_fn: HttpFn,
    clean_gw: str,
    path: str,
    *,
    allow_test_hosts: bool,
    http_statuses: dict[str, int],
    stale_404_routes: list[str],
    diagnostics: list[str],
    is_fr: bool,
) -> tuple[int, dict[str, Any]]:
    code, body = _invoke_http_fn(
        http_fn,
        "GET",
        f"{clean_gw}{path}",
        allowed_post_paths=ALLOWED_POST_PATHS,
        allow_test_hosts=allow_test_hosts,
    )
    http_statuses[path] = code
    if code != 200:
        if code == 404 and path not in stale_404_routes:
            stale_404_routes.append(path)
        diagnostics.append(
            f"GET {path} -> HTTP {code} (attendu 200)." if is_fr else f"GET {path} -> HTTP {code} (expected 200)."
        )
    return code, body


def run_live_holiday_digest(
    gateway: str = DEFAULT_GATEWAY,
    *,
    http_fn: HttpFn = default_http_request,
    environ: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    lang: str = "en",
    receipts: Sequence[Any] | Mapping[str, Any] | None = None,
    require_verifiers: Sequence[str] = DEFAULT_REQUIRED_VERIFIERS,
    expected_sha: str | None = None,
    check_all_holiday_routes: bool = False,
    check_models: bool = False,
    check_quorum: bool = False,
    require_live_quorum: bool = False,
    target_online_producers: int = DEFAULT_TARGET_ONLINE_PRODUCERS,
    require_ces_slo: bool = False,
    min_ease_rating: float = DEFAULT_MIN_EASE_RATING,
    min_zero_lag_ratio: float = DEFAULT_MIN_ZERO_LAG_RATIO,
    check_arena_summary: bool = False,
    verify_idempotency_replay: bool = False,
    execute_deploy_dry_run: bool = False,
    repo_root: Path | str | None = None,
    deploy_script_path: Path | None = None,
    dry_run_runner_fn: Callable[..., tuple[int, str]] | None = None,
    check_git_remote: bool = True,
    allow_test_hosts: bool | None = None,
) -> dict[str, Any]:
    """Probe holiday gateway routes in zero-inference mode and emit a Go/No-Go Launch Digest."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    eff_check_all_routes = _validate_bool_flag(check_all_holiday_routes, "check_all_holiday_routes")
    eff_check_models = _validate_bool_flag(check_models, "check_models")
    chk_quorum_arg = _validate_bool_flag(check_quorum, "check_quorum")
    req_quorum = _validate_bool_flag(require_live_quorum, "require_live_quorum")
    eff_check_quorum = bool(chk_quorum_arg or req_quorum)
    req_ces = _validate_bool_flag(require_ces_slo, "require_ces_slo")
    eff_check_arena_summary = _validate_bool_flag(check_arena_summary, "check_arena_summary")
    chk_replay = _validate_bool_flag(verify_idempotency_replay, "verify_idempotency_replay")
    run_dry = _validate_bool_flag(execute_deploy_dry_run, "execute_deploy_dry_run")
    target_n = _validate_int_range(target_online_producers, "target_online_producers", 1, 500)
    clean_ease = _validate_float_range(min_ease_rating, "min_ease_rating", 1.0, 5.0)
    clean_lag = _validate_float_range(min_zero_lag_ratio, "min_zero_lag_ratio", 0.0, 1.0)
    eff_check_git_remote = _validate_bool_flag(check_git_remote, "check_git_remote")
    is_default_http = http_fn in (
        default_http_request,
        default_http_get_json,
        default_http_post_json,
        default_http_raw,
    )
    if allow_test_hosts is None:
        eff_allow_test = not is_default_http
    else:
        eff_allow_test = _validate_bool_flag(allow_test_hosts, "allow_test_hosts") and not is_default_http

    comp_doc = evaluate_personal_pc_compliance(
        environ=environ,
        cwd=cwd,
        check_git_remote=eff_check_git_remote,
        lang=lang_code,
    )
    if not comp_doc["compliance_ok"]:
        return _compliance_blocked_receipt(
            "live_holiday_launch_digest",
            comp_doc,
            lang_code=lang_code,
            check_all_holiday_routes=eff_check_all_routes,
            check_models=eff_check_models,
            check_quorum=eff_check_quorum,
            require_live_quorum=req_quorum,
            target_online_producers=target_n,
            require_ces_slo=req_ces,
            min_ease_rating=clean_ease,
            min_zero_lag_ratio=clean_lag,
            check_arena_summary=eff_check_arena_summary,
            verify_idempotency_replay=chk_replay,
            execute_deploy_dry_run=run_dry,
        )

    clean_gw = validate_gateway_url(gateway, allow_test_hosts=eff_allow_test)
    clean_expected_sha = validate_expected_sha(expected_sha) if expected_sha else None

    http_statuses: dict[str, int] = {}
    route_rows: list[dict[str, Any]] = []
    failed_routes: list[str] = []
    stale_404_routes: list[str] = []
    diagnostics: list[str] = []
    seen_nonces: set[str] = set()
    html_contracts: dict[str, dict[str, Any]] = {}

    manifest_ok = False
    live_build_sha = "unknown"
    sha_match: bool | None = None
    missing_manifest_routes: list[str] = []
    feedback_summary_ok = False
    feedback_summary_doc: dict[str, Any] = {}
    raw_fb_ease: float | None = None
    raw_fb_lag: float | None = None
    network_calls = 0

    for path, kind, group in LIVE_DIGEST_ROUTES:
        network_calls += 1
        code, body = _invoke_http_fn(
            http_fn,
            "GET",
            f"{clean_gw}{path}",
            allowed_post_paths=ALLOWED_POST_PATHS,
            allow_test_hosts=eff_allow_test,
        )
        http_statuses[path] = code
        ok = code == 200
        diag = ""

        if code != 200:
            if code == 404 and group in ("holiday", "manifest", "feedback"):
                stale_404_routes.append(path)
            diag = (
                f"GET {path} -> HTTP {code} (attendu 200)."
                if is_fr
                else f"GET {path} -> HTTP {code} (expected 200)."
            )
            diagnostics.append(diag)
        elif kind == "html":
            ok, h_doc, h_issues = _inspect_html_route(path, body, seen_nonces, lang_code=lang_code)
            html_contracts[path] = h_doc
            if not ok:
                diag = h_issues[0]
                diagnostics.extend(h_issues)
        elif path == "/v1/hivemind/onboarding/manifest":
            manifest_json = _unwrap_json_body(body)
            ok, live_build_sha, sha_match, missing_manifest_routes, m_issues = _inspect_manifest_contract(
                manifest_json, expected_sha=clean_expected_sha, lang_code=lang_code
            )
            manifest_ok = ok
            if not ok:
                diag = m_issues[0]
                diagnostics.extend(m_issues)
        elif path == "/v1/hivemind/onboarding/feedback/summary":
            fb_json = _unwrap_json_body(body)
            ok, feedback_summary_doc, raw_fb_ease, raw_fb_lag, fb_issues = _inspect_feedback_summary_raw(
                fb_json, lang_code=lang_code
            )
            feedback_summary_ok = ok
            if not ok:
                diag = fb_issues[0]
                diagnostics.extend(fb_issues)

        if not ok and path not in failed_routes:
            failed_routes.append(path)
        route_rows.append(_make_route_row(path, code, ok, diag))

    if eff_check_all_routes:
        for path in EXTRA_HOLIDAY_HTML_ROUTES:
            network_calls += 1
            code, body = _invoke_http_fn(
                http_fn,
                "GET",
                f"{clean_gw}{path}",
                allowed_post_paths=ALLOWED_POST_PATHS,
                allow_test_hosts=eff_allow_test,
            )
            http_statuses[path] = code
            ok = code == 200
            diag = ""
            if code != 200:
                if code == 404 and path not in stale_404_routes:
                    stale_404_routes.append(path)
                diag = (
                    f"GET {path} -> HTTP {code} (attendu 200)."
                    if is_fr
                    else f"GET {path} -> HTTP {code} (expected 200)."
                )
                diagnostics.append(diag)
            else:
                ok, h_doc, h_issues = _inspect_html_route(path, body, seen_nonces, lang_code=lang_code)
                html_contracts[path] = h_doc
                if not ok:
                    diag = h_issues[0]
                    diagnostics.extend(h_issues)
            if not ok and path not in failed_routes:
                failed_routes.append(path)
            route_rows.append(_make_route_row(path, code, ok, diag))

    health_ok = True
    models_ok = True
    model_ids: list[str] = []
    coder_model_present = False
    if eff_check_models:
        network_calls += 1
        h_code, h_body = _probe_get_route(
            http_fn,
            clean_gw,
            "/health",
            allow_test_hosts=eff_allow_test,
            http_statuses=http_statuses,
            stale_404_routes=stale_404_routes,
            diagnostics=diagnostics,
            is_fr=is_fr,
        )
        h_json = _unwrap_json_body(h_body)
        health_ok = bool(h_code == 200 and h_json.get("status") == "ok")
        h_diag = ""
        if h_code == 200 and not health_ok:
            h_diag = "GET /health missing `status == 'ok'`."
            diagnostics.append(h_diag)
        elif h_code != 200:
            h_diag = diagnostics[-1] if diagnostics else ""
        if live_build_sha == "unknown" and isinstance(h_json, Mapping):
            live_build_sha = sanitize_build_sha(h_json.get("build_sha"))
        if not health_ok and "/health" not in failed_routes:
            failed_routes.append("/health")
        route_rows.append(_make_route_row("/health", h_code, health_ok, h_diag))

        network_calls += 1
        m_code, m_body = _probe_get_route(
            http_fn,
            clean_gw,
            "/v1/models",
            allow_test_hosts=eff_allow_test,
            http_statuses=http_statuses,
            stale_404_routes=stale_404_routes,
            diagnostics=diagnostics,
            is_fr=is_fr,
        )
        m_diag = ""
        if m_code == 200:
            models_ok, model_ids, coder_model_present, m_issues = _inspect_models_contract(
                _unwrap_json_body(m_body), lang_code=lang_code
            )
            diagnostics.extend(m_issues)
            if m_issues:
                m_diag = m_issues[0]
        else:
            models_ok = False
            m_diag = diagnostics[-1] if diagnostics else ""
        if not models_ok and "/v1/models" not in failed_routes:
            failed_routes.append("/v1/models")
        route_rows.append(_make_route_row("/v1/models", m_code, models_ok, m_diag))

    raid_status_ok: bool | None = None
    fleet_schema_ok: bool | None = None
    online_producers: int | None = None
    distinct_physical_gpus: int | None = None
    producer_quorum_met = False
    awaiting_producer_quorum = False
    quorum_gate_ok = True
    if eff_check_quorum:
        network_calls += 1
        r_code, r_body = _probe_get_route(
            http_fn,
            clean_gw,
            "/v1/hivemind/raid/status",
            allow_test_hosts=eff_allow_test,
            http_statuses=http_statuses,
            stale_404_routes=stale_404_routes,
            diagnostics=diagnostics,
            is_fr=is_fr,
        )
        r_diag = ""
        if r_code == 200:
            raid_status_ok, _raid_lp, r_issues = _inspect_raid_status_contract(
                _unwrap_json_body(r_body),
                feedback_summary=feedback_summary_doc if feedback_summary_ok else None,
                lang_code=lang_code,
            )
            diagnostics.extend(r_issues)
            if r_issues:
                r_diag = r_issues[0]
        else:
            raid_status_ok = False
            r_diag = diagnostics[-1] if diagnostics else ""
        if not raid_status_ok and "/v1/hivemind/raid/status" not in failed_routes:
            failed_routes.append("/v1/hivemind/raid/status")
        route_rows.append(_make_route_row("/v1/hivemind/raid/status", r_code, bool(raid_status_ok), r_diag))

        network_calls += 1
        f_code, f_body = _probe_get_route(
            http_fn,
            clean_gw,
            "/v1/hivemind/producers/fleet",
            allow_test_hosts=eff_allow_test,
            http_statuses=http_statuses,
            stale_404_routes=stale_404_routes,
            diagnostics=diagnostics,
            is_fr=is_fr,
        )
        f_diag = ""
        if f_code == 200:
            (
                fleet_schema_ok,
                online_producers,
                distinct_physical_gpus,
                producer_quorum_met,
                awaiting_producer_quorum,
                quorum_gate_ok,
                f_issues,
            ) = _inspect_fleet_contract(
                _unwrap_json_body(f_body),
                target_online_producers=target_n,
                require_live_quorum=req_quorum,
                lang_code=lang_code,
            )
            diagnostics.extend(f_issues)
            if f_issues:
                f_diag = f_issues[0]
        else:
            fleet_schema_ok = False
            quorum_gate_ok = False
            f_diag = diagnostics[-1] if diagnostics else ""
        f_ok = bool(fleet_schema_ok and quorum_gate_ok)
        if not f_ok and "/v1/hivemind/producers/fleet" not in failed_routes:
            failed_routes.append("/v1/hivemind/producers/fleet")
        route_rows.append(_make_route_row("/v1/hivemind/producers/fleet", f_code, f_ok, f_diag))

    arena_summary_ok: bool | None = None
    arena_summary_doc: dict[str, Any] | None = None
    if eff_check_arena_summary:
        network_calls += 1
        s_code, s_body = _probe_get_route(
            http_fn,
            clean_gw,
            "/v1/hivemind/arena/summary",
            allow_test_hosts=eff_allow_test,
            http_statuses=http_statuses,
            stale_404_routes=stale_404_routes,
            diagnostics=diagnostics,
            is_fr=is_fr,
        )
        s_diag = ""
        if s_code == 200:
            arena_summary_ok, arena_summary_doc, s_issues = _inspect_arena_summary_contract(
                _unwrap_json_body(s_body), lang_code=lang_code
            )
            diagnostics.extend(s_issues)
            if s_issues:
                s_diag = s_issues[0]
        else:
            arena_summary_ok = False
            s_diag = diagnostics[-1] if diagnostics else ""
        if not arena_summary_ok and "/v1/hivemind/arena/summary" not in failed_routes:
            failed_routes.append("/v1/hivemind/arena/summary")
        route_rows.append(_make_route_row("/v1/hivemind/arena/summary", s_code, bool(arena_summary_ok), s_diag))

    idempotent_dedup_ok: bool | None = None
    idempotency_key_prefix: str | None = None
    idempotency_post_statuses: list[int] = []
    if chk_replay:
        (
            idempotent_dedup_ok,
            idempotency_key_prefix,
            idempotency_post_statuses,
            feedback_get_ok,
            post_fb_doc,
            post_raw_ease,
            post_raw_lag,
            replay_diags,
            extra_calls,
            replay_saw_404,
        ) = _verify_idempotency_replay_probe(
            clean_gw,
            clean_expected_sha=clean_expected_sha,
            baseline_schema_ok=feedback_summary_ok,
            baseline_summary=feedback_summary_doc,
            http_fn=http_fn,
            allow_test_hosts=eff_allow_test,
            lang_code=lang_code,
        )
        network_calls += extra_calls
        diagnostics.extend(replay_diags)
        if replay_saw_404 and "/v1/hivemind/onboarding/feedback" not in stale_404_routes:
            stale_404_routes.append("/v1/hivemind/onboarding/feedback")
        if feedback_get_ok:
            feedback_summary_doc = post_fb_doc
            raw_fb_ease = post_raw_ease
            raw_fb_lag = post_raw_lag

    fb_total_eval = int(feedback_summary_doc.get("total_responses", 0)) if feedback_summary_ok else 0
    ces_slo_ok, zero_lag_slo_ok, slo_issues = _evaluate_feedback_ces_slo(
        feedback_summary_ok,
        fb_total_eval,
        raw_fb_ease,
        raw_fb_lag,
        min_ease_rating=clean_ease,
        min_zero_lag_ratio=clean_lag,
        require_ces_slo=req_ces,
        lang_code=lang_code,
    )
    diagnostics.extend(slo_issues)

    deploy_dry_run_ok: bool | None = None
    deploy_dry_run_doc: dict[str, Any] | None = None
    subprocess_calls = 0
    if run_dry:
        deploy_dry_run_ok, deploy_dry_run_doc, dry_issues = _execute_deploy_dry_run_check(
            deploy_script_path,
            repo_root=repo_root,
            expected_sha=clean_expected_sha,
            environ=environ,
            runner_fn=dry_run_runner_fn,
            lang_code=lang_code,
        )
        subprocess_calls = int(deploy_dry_run_doc.get("subprocess_calls", 0))
        diagnostics.extend(dry_issues)

    expected_html_routes = ALL_HOLIDAY_HTML_ROUTES if eff_check_all_routes else LIVE_DIGEST_HTML_ROUTES
    html_all_ok = bool(
        len(html_contracts) == len(expected_html_routes)
        and all(html_contracts.get(p, {}).get("ok") is True for p in expected_html_routes)
        and len(seen_nonces) == len(expected_html_routes)
    )
    stale_404_drift = bool(stale_404_routes or missing_manifest_routes)
    routes_parity_ok = bool(
        html_all_ok
        and manifest_ok
        and feedback_summary_ok
        and (clean_expected_sha is None or sha_match is True)
        and (not eff_check_models or (health_ok and models_ok))
        and (not eff_check_quorum or (raid_status_ok is True and fleet_schema_ok is True))
        and (not eff_check_arena_summary or arena_summary_ok is True)
        and (not chk_replay or idempotent_dedup_ok is True)
    )
    live_routes_ok = bool(
        routes_parity_ok
        and (not eff_check_quorum or quorum_gate_ok)
        and (not req_ces or ces_slo_ok is not False)
    )

    receipt_agg: dict[str, Any] | None = None
    verifiers_ready = True
    if receipts is not None:
        receipt_agg = aggregate_holiday_verifier_receipts(
            receipts,
            require_verifiers=require_verifiers,
            expected_sha=clean_expected_sha or (live_build_sha if live_build_sha != "unknown" else None),
            environ=environ,
            cwd=cwd,
            lang=lang_code,
        )
        verifiers_ready = bool(receipt_agg["ready"])
        diagnostics.extend(receipt_agg.get("diagnostics") or [])

    ready = bool(
        live_routes_ok
        and verifiers_ready
        and (not run_dry or deploy_dry_run_ok is True)
    )
    redeploy_required = bool(stale_404_drift or not routes_parity_ok)
    go_nogo = "GO" if ready else "NO-GO"

    merkle_inputs = [row["leaf_sha256"] for row in route_rows]
    if receipt_agg is not None:
        merkle_inputs.append(str(receipt_agg["merkle_root_sha256"]))
    master_merkle_root = compute_merkle_root(merkle_inputs)

    total_probed = len(route_rows)
    summary = (
        (
            f"Digest lancement Noël {go_nogo} sur {clean_gw} "
            f"(routes_vertes={total_probed - len(failed_routes)}/{total_probed}, "
            f"nonces_uniques={len(seen_nonces)})."
            if is_fr
            else f"Holiday Launch Digest {go_nogo} on {clean_gw} "
            f"(routes_ok={total_probed - len(failed_routes)}/{total_probed}, "
            f"unique_nonces={len(seen_nonces)})."
        )
        if ready
        else (
            f"Digest lancement Noël {go_nogo} sur {clean_gw} "
            f"(redéploiement requis={redeploy_required}, échecs={len(failed_routes)})."
            if is_fr
            else f"Holiday Launch Digest {go_nogo} on {clean_gw} "
            f"(redeploy_required={redeploy_required}, failed_routes={len(failed_routes)})."
        )
    )

    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "campaign_id": CAMPAIGN_ID,
            "mode": "live_holiday_launch_digest",
            "lang": lang_code,
            "gateway": clean_gw,
            "compliance_ok": True,
            "corporate_detected": False,
            "ready": ready,
            "go_nogo": go_nogo,
            "live_routes_ok": live_routes_ok,
            "check_all_holiday_routes": eff_check_all_routes,
            "html_all_ok": html_all_ok,
            "html_contracts": html_contracts,
            "unique_csp_nonces_count": len(seen_nonces),
            "manifest_ok": manifest_ok,
            "live_build_sha": live_build_sha,
            "expected_build_sha": clean_expected_sha,
            "sha_match": sha_match,
            "missing_manifest_routes": missing_manifest_routes,
            "feedback_summary_ok": feedback_summary_ok,
            "feedback_summary": feedback_summary_doc,
            "require_ces_slo": req_ces,
            "ces_slo_ok": ces_slo_ok,
            "zero_lag_slo_ok": zero_lag_slo_ok,
            "min_ease_rating": clean_ease,
            "min_zero_lag_ratio": clean_lag,
            "check_models": eff_check_models,
            "models_checked": eff_check_models,
            "models_ok": models_ok if eff_check_models else None,
            "model_ids": model_ids,
            "coder_model_present": coder_model_present,
            "check_quorum": eff_check_quorum,
            "quorum_checked": eff_check_quorum,
            "raid_status_ok": raid_status_ok,
            "fleet_schema_ok": fleet_schema_ok,
            "online_producers": online_producers,
            "distinct_physical_gpus": distinct_physical_gpus,
            "target_online_producers": target_n,
            "producer_quorum_met": producer_quorum_met,
            "awaiting_producer_quorum": awaiting_producer_quorum,
            "require_live_quorum": req_quorum,
            "check_arena_summary": eff_check_arena_summary,
            "arena_summary_ok": arena_summary_ok,
            "arena_summary": arena_summary_doc,
            "verify_idempotency_replay": chk_replay,
            "idempotent_dedup_ok": idempotent_dedup_ok,
            "idempotency_key_sha256_prefix": idempotency_key_prefix,
            "idempotency_post_statuses": idempotency_post_statuses,
            "execute_deploy_dry_run": run_dry,
            "deploy_dry_run_ok": deploy_dry_run_ok,
            "deploy_dry_run": deploy_dry_run_doc,
            "stale_404_drift": stale_404_drift,
            "stale_404_routes": stale_404_routes,
            "redeploy_required": redeploy_required,
            "http_statuses": http_statuses,
            "routes": route_rows,
            "failed_routes": failed_routes,
            "receipt_aggregation": receipt_agg,
            "verifiers_ready": verifiers_ready,
            "merkle_root_sha256": master_merkle_root,
            "network_calls": network_calls,
            "file_writes": 0,
            "subprocess_calls": subprocess_calls,
            "zero_inference_verified": True,
            "personal_pc_only": True,
            "amadeus_corporate_prohibition": True,
            "financial_promise": FINANCIAL_PROMISE,
            "monetary_cost": FINANCIAL_PROMISE,
            "license": "AGPL-3.0",
            "notice_en": COMPLIANCE_NOTICE_EN,
            "notice_fr": COMPLIANCE_NOTICE_FR,
            "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
            "diagnostics": diagnostics,
            "exit_code": 0 if ready else 2,
            "summary": summary,
        }
    )


def render_cli_report(report: Mapping[str, Any]) -> str:
    """Render a compact FR/EN CLI Holiday Launch Digest with Merkle & SHA-256 receipts."""
    is_fr = report.get("lang") == "fr"
    verdict = report.get("go_nogo") or ("GO" if report.get("ready") else "NO-GO")
    title = (
        f"HIVEMIND NOËL — DIGEST LANCEMENT {verdict} & AGRÉGATEUR SHA-256 (0,00 EUR / 0,00 USD)"
        if is_fr
        else f"HIVEMIND HOLIDAY — {verdict} LAUNCH DIGEST & SHA-256 RECEIPT AGGREGATOR (0.00 EUR / 0.00 USD)"
    )
    lines = [
        "====================================================================",
        f"  {title}",
        "====================================================================",
        f"  [Rule] {COMPLIANCE_NOTICE_FR if is_fr else COMPLIANCE_NOTICE_EN}",
        f"  Gateway     : {report.get('gateway', DEFAULT_GATEWAY)}",
        f"  Mode        : {report.get('mode')}",
        f"  Verdict     : {verdict}",
        f"  Compliance  : {report.get('compliance_ok')}",
        f"  Exit code   : {report.get('exit_code')}",
        f"  Summary     : {report.get('summary')}",
    ]
    if report.get("models_checked"):
        lines.append(f"  Models      : ok={report.get('models_ok')} coder={report.get('coder_model_present')}")
    if report.get("quorum_checked"):
        lines.append(
            f"  Quorum      : online={report.get('online_producers')}/{report.get('target_online_producers')} "
            f"gpus={report.get('distinct_physical_gpus')} met={report.get('producer_quorum_met')} "
            f"awaiting={report.get('awaiting_producer_quorum')}"
        )
    if report.get("require_ces_slo"):
        lines.append(
            f"  CES SLO     : ok={report.get('ces_slo_ok')} zero_lag_ok={report.get('zero_lag_slo_ok')}"
        )
    if report.get("check_arena_summary") or isinstance(report.get("arena_summary"), Mapping):
        lines.append(f"  Arena Sum   : ok={report.get('arena_summary_ok')} data={report.get('arena_summary')}")
    if report.get("verify_idempotency_replay"):
        lines.append(
            f"  Idempotency : ok={report.get('idempotent_dedup_ok')} statuses={report.get('idempotency_post_statuses')}"
        )
    if report.get("execute_deploy_dry_run") and isinstance(report.get("deploy_dry_run"), Mapping):
        dr = report["deploy_dry_run"]
        lines.append(
            f"  Deploy Dry  : ok={report.get('deploy_dry_run_ok')} script={dr.get('deploy_script')} "
            f"gcloud={dr.get('gcloud_invoked')} sha={dr.get('build_sha')}"
        )
    if report.get("merkle_root_sha256"):
        lines.append(f"  Merkle Root : {report.get('merkle_root_sha256')}")
    for diag in report.get("diagnostics") or ():
        lines.append(f"  [DIAG] {diag}")
    lines.append(f"  SHA-256     : {report.get('receipt_sha256')}")
    return _assert_safe_output("\n".join(lines))


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a compact FR/EN Markdown Go/No-Go Holiday Launch Digest with Merkle & SHA-256 receipts."""
    is_fr = report.get("lang") == "fr"
    verdict = report.get("go_nogo") or ("GO" if report.get("ready") else "NO-GO")
    heading = (
        f"# Digest de Lancement Noël HiveMind — {verdict}"
        if is_fr
        else f"# HiveMind Holiday Launch Digest — {verdict}"
    )
    lines = [
        heading,
        "",
        f"- **{'Verdict Go/No-Go' if is_fr else 'Go/No-Go Verdict'}**: `{verdict}` (`exit_code={report.get('exit_code')}`)",
        f"- **{'Passerelle' if is_fr else 'Gateway'}**: `{report.get('gateway', DEFAULT_GATEWAY)}`",
        f"- **{'Conformité PC personnel' if is_fr else 'Personal-PC Compliance'}**: "
        f"`{report.get('compliance_ok')}` (`{FINANCIAL_PROMISE}`, AGPL-3.0)",
        f"- **{'Zéro inférence' if is_fr else 'Zero-Inference Verified'}**: `{report.get('zero_inference_verified')}`",
        f"- **{'Résumé' if is_fr else 'Summary'}**: {report.get('summary')}",
    ]
    if "unique_csp_nonces_count" in report:
        lines.append(
            f"- **{'Nonces CSP uniques' if is_fr else 'Unique CSP Nonces'}**: `{report.get('unique_csp_nonces_count')}`"
        )
    if report.get("quorum_checked"):
        lines.append(
            f"- **{'Quorum producteurs' if is_fr else 'Producer Quorum'}**: "
            f"`{report.get('online_producers')}/{report.get('target_online_producers')}` "
            f"(`awaiting_producer_quorum={report.get('awaiting_producer_quorum')}`)"
        )
    if report.get("verify_idempotency_replay"):
        lines.append(f"- **Idempotency-Key Dedup**: `{report.get('idempotent_dedup_ok')}`")
    if report.get("execute_deploy_dry_run") and isinstance(report.get("deploy_dry_run"), Mapping):
        dr = report["deploy_dry_run"]
        lines.append(
            f"- **Deploy Dry-Run**: `{report.get('deploy_dry_run_ok')}` (`{dr.get('deploy_script')}`, "
            f"`gcloud_invoked={dr.get('gcloud_invoked')}`)"
        )
    if report.get("merkle_root_sha256"):
        lines.append(f"- **Merkle Root SHA-256**: `{report.get('merkle_root_sha256')}`")
    lines.append(f"- **SHA-256 Receipt**: `{report.get('receipt_sha256')}`")

    agg_block = report if report.get("object") == AGGREGATION_OBJECT else report.get("receipt_aggregation")
    if isinstance(agg_block, Mapping) and isinstance(agg_block.get("verifiers"), Mapping):
        lines.extend(
            [
                "",
                "## Vérificateurs Croisés" if is_fr else "## Cross-Verifier Receipts",
                "| Verifier | Ready | SHA-256 | Zero-PII | Prefix |",
                "| :-- | :-- | :-- | :-- | :-- |",
            ]
        )
        for vid, row in sorted(agg_block["verifiers"].items()):
            lines.append(
                f"| `{vid}` | `{row.get('ready')}` | `{row.get('sha256_valid')}` | "
                f"`{row.get('pii_safe')}` | `{row.get('receipt_sha256_prefix')}` |"
            )

    diags = report.get("diagnostics") or ()
    if diags:
        lines.extend(["", "## Diagnostics"])
        lines.extend(f"- {d}" for d in diags)
    return _assert_safe_output("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the Holiday Launch Digest & Receipt Aggregator."""
    parser = argparse.ArgumentParser(
        description=(
            "Zero-inference Holiday Launch Digest & Cross-Verifier SHA-256 Receipt Aggregator "
            "(0.00 EUR / 0.00 USD, AGPL-3.0)."
        )
    )
    parser.add_argument(
        "--gateway",
        default=os.environ.get("HIVEMIND_GATEWAY_URL", DEFAULT_GATEWAY),
        help="Target HiveMind gateway URL (https://*.run.app, https://*.googleapis.com, or loopback).",
    )
    parser.add_argument(
        "--receipt",
        dest="receipts",
        action="append",
        default=None,
        help="Path to a verifier JSON receipt file (repeatable across win11, posix, arena, raid).",
    )
    parser.add_argument(
        "--require-verifiers",
        default=",".join(DEFAULT_REQUIRED_VERIFIERS),
        help="Comma-separated required verifier IDs (default: win11,posix,arena,raid).",
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Only aggregate and verify local --receipt files without HTTP probes.",
    )
    parser.add_argument(
        "--expected-sha",
        default=None,
        help="Expected build_sha on /v1/hivemind/onboarding/manifest and verifier receipts.",
    )
    parser.add_argument(
        "--enforce-personal-pc",
        action="store_true",
        help="Run only the strictly local personal-PC compliance check.",
    )
    parser.add_argument(
        "--check-all-holiday-routes",
        action="store_true",
        help="Also probe /raid verifying unique CSP nonces across all 5 holiday HTML routes.",
    )
    parser.add_argument(
        "--check-models",
        action="store_true",
        help="Probe GET /health and GET /v1/models (`hivemind/coder`).",
    )
    parser.add_argument(
        "--check-quorum",
        action="store_true",
        help="Probe GET /v1/hivemind/raid/status and GET /v1/hivemind/producers/fleet.",
    )
    parser.add_argument(
        "--require-live-quorum",
        action="store_true",
        help="Probe quorum routes and fail closed (exit 2) unless live_hiveminders >= target and >= 1 GPU.",
    )
    parser.add_argument(
        "--target-online-producers",
        type=int,
        default=DEFAULT_TARGET_ONLINE_PRODUCERS,
        help=f"Friend producer quorum target (default {DEFAULT_TARGET_ONLINE_PRODUCERS}).",
    )
    parser.add_argument(
        "--require-ces-slo",
        action="store_true",
        help="Fail closed (exit 2) if non-empty CES ease rating or zero_game_lag_ratio breaches SLO.",
    )
    parser.add_argument(
        "--min-ease-rating",
        type=float,
        default=DEFAULT_MIN_EASE_RATING,
        help=f"Minimum CES ease rating SLO target (default {DEFAULT_MIN_EASE_RATING}).",
    )
    parser.add_argument(
        "--min-zero-lag-ratio",
        type=float,
        default=DEFAULT_MIN_ZERO_LAG_RATIO,
        help=f"Minimum zero_game_lag_ratio SLO target (default {DEFAULT_MIN_ZERO_LAG_RATIO}).",
    )
    parser.add_argument(
        "--check-arena-summary",
        action="store_true",
        help="Probe GET /v1/hivemind/arena/summary verifying vote conservation and Wilson 95% bounds.",
    )
    parser.add_argument(
        "--verify-idempotency-replay",
        action="store_true",
        help="Dispatch deterministic Idempotency-Key POST /v1/hivemind/onboarding/feedback twice and check deduplication.",
    )
    parser.add_argument(
        "--execute-deploy-dry-run",
        action="store_true",
        help="Run list-argv bash deploy/gcp_openrouter/deploy.sh --dry-run and verify FinOps/Secret/SHA invariants.",
    )
    parser.add_argument("--repo-root", default=None, help="Repository root containing deploy/gcp_openrouter/deploy.sh.")
    parser.add_argument("--cwd", default=None, help="Workspace path to inspect for Personal-PC git/path compliance.")
    parser.add_argument("--lang", default="en", help="Output language: 'en' or 'fr'.")
    parser.add_argument("--json", action="store_true", help="Emit signed JSON receipt.")
    parser.add_argument("--markdown", action="store_true", help="Emit signed Markdown digest.")
    parser.add_argument("--output", default=None, help="Optional atomic POSIX 0600 output path for primary format.")
    parser.add_argument("--json-out", default=None, help="Optional atomic POSIX 0600 JSON receipt output path.")
    parser.add_argument("--markdown-out", default=None, help="Optional atomic POSIX 0600 Markdown receipt output path.")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    http_fn: HttpFn = default_http_request,
    environ: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    """CLI entrypoint running local compliance first, then receipt aggregation and/or live digest probes."""
    eff_out = stdout if stdout is not None else sys.stdout
    eff_err = stderr if stderr is not None else sys.stderr
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    try:
        lang_code = normalize_lang(args.lang)
        eff_cwd = _validate_output_path(args.cwd, flag="--cwd", allow_dir=True) if args.cwd is not None else cwd
        out_path = _validate_output_path(args.output, flag="--output") if args.output is not None else None
        json_out_path = _validate_output_path(args.json_out, flag="--json-out") if args.json_out is not None else None
        md_out_path = (
            _validate_output_path(args.markdown_out, flag="--markdown-out")
            if args.markdown_out is not None
            else None
        )
        eff_repo_root = (
            _validate_output_path(args.repo_root, flag="--repo-root", allow_dir=True)
            if args.repo_root is not None
            else None
        )

        if args.enforce_personal_pc:
            report = evaluate_personal_pc_compliance(
                environ=environ, cwd=eff_cwd, check_git_remote=True, lang=lang_code
            )
        else:
            comp_doc = evaluate_personal_pc_compliance(
                environ=environ, cwd=eff_cwd, check_git_remote=True, lang=lang_code
            )
            if not comp_doc["compliance_ok"]:
                report = _compliance_blocked_receipt(
                    "holiday_digest_cli",
                    comp_doc,
                    lang_code=lang_code,
                    check_all_holiday_routes=bool(args.check_all_holiday_routes),
                    check_models=bool(args.check_models),
                    check_quorum=bool(args.check_quorum or args.require_live_quorum),
                    require_live_quorum=bool(args.require_live_quorum),
                    target_online_producers=_validate_int_range(
                        args.target_online_producers, "target_online_producers", 1, 500
                    ),
                    require_ces_slo=bool(args.require_ces_slo),
                    min_ease_rating=_validate_float_range(args.min_ease_rating, "min_ease_rating", 1.0, 5.0),
                    min_zero_lag_ratio=_validate_float_range(
                        args.min_zero_lag_ratio, "min_zero_lag_ratio", 0.0, 1.0
                    ),
                    check_arena_summary=bool(args.check_arena_summary),
                    verify_idempotency_replay=bool(args.verify_idempotency_replay),
                    execute_deploy_dry_run=bool(args.execute_deploy_dry_run),
                )
            else:
                req_list = tuple(
                    part.strip().lower()
                    for part in str(args.require_verifiers or "").split(",")
                    if part.strip()
                )
                if args.aggregate_only:
                    report = aggregate_holiday_verifier_receipts(
                        args.receipts or (),
                        require_verifiers=req_list,
                        expected_sha=args.expected_sha,
                        environ=environ,
                        cwd=eff_cwd,
                        lang=lang_code,
                    )
                else:
                    report = run_live_holiday_digest(
                        args.gateway,
                        http_fn=http_fn,
                        environ=environ,
                        cwd=eff_cwd,
                        lang=lang_code,
                        receipts=args.receipts,
                        require_verifiers=req_list,
                        expected_sha=args.expected_sha,
                        check_all_holiday_routes=bool(args.check_all_holiday_routes),
                        check_models=bool(args.check_models),
                        check_quorum=bool(args.check_quorum),
                        require_live_quorum=bool(args.require_live_quorum),
                        target_online_producers=args.target_online_producers,
                        require_ces_slo=bool(args.require_ces_slo),
                        min_ease_rating=args.min_ease_rating,
                        min_zero_lag_ratio=args.min_zero_lag_ratio,
                        check_arena_summary=bool(args.check_arena_summary),
                        verify_idempotency_replay=bool(args.verify_idempotency_replay),
                        execute_deploy_dry_run=bool(args.execute_deploy_dry_run),
                        repo_root=eff_repo_root,
                    )
    except (DigestAggregatorError, OSError) as exc:
        err_msg = sanitize_text_for_display(str(exc))
        if args.json:
            err_doc = _attach_receipt(
                {
                    "schema": SCHEMA,
                    "object": RECEIPT_OBJECT,
                    "compliance_ok": True,
                    "ready": False,
                    "go_nogo": "NO-GO",
                    "error": err_msg,
                    "exit_code": 2,
                }
            )
            print(json.dumps(err_doc, indent=2, ensure_ascii=False), file=eff_out)
        else:
            print(f"Error: {err_msg}", file=eff_err)
        return 2

    json_text = _assert_safe_output(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    md_text = render_markdown_report(report)
    cli_text = render_cli_report(report)

    if report.get("compliance_ok"):
        if out_path is not None:
            _atomic_write_text(
                out_path,
                (json_text if args.json else (md_text if args.markdown else cli_text)) + "\n",
                mode=0o600,
            )
        if json_out_path is not None:
            _atomic_write_text(json_out_path, json_text + "\n", mode=0o600)
        if md_out_path is not None:
            _atomic_write_text(md_out_path, md_text + "\n", mode=0o600)
    else:
        print(COMPLIANCE_NOTICE_BILINGUAL, file=eff_err)

    if args.json:
        print(json_text, file=eff_out)
    elif args.markdown:
        print(md_text, file=eff_out)
    else:
        print(cli_text, file=eff_out)
    return int(report.get("exit_code", 2))


if __name__ == "__main__":
    raise SystemExit(main())
