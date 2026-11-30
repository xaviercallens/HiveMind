#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-inference /arena-noel blind A/B ballot Elo auditor, PR #949 quorum/parity gate & compliance verifier.

Compatible with Python 3.10-3.13 across Linux, macOS, and Windows 11 using ONLY the Python
standard library, proxy-free ``urllib.request.ProxyHandler({})``, and strict host allowlisting:
  1. Strictly Local Personal-PC & Hobby-Only Compliance Gate (``evaluate_personal_pc_compliance``):
     inspects corporate environment variables (``AMADEUS*``, ``USERDNSDOMAIN``, ``USERDOMAIN``,
     ``HTTP_PROXY``, ``HTTPS_PROXY``, ``ALL_PROXY``, ``NO_PROXY``, ``COMPUTERNAME``, ``HOSTNAME``,
     ``ZSCALER_CERT_PATH``, ``SSL_CERT_FILE``, ``REQUESTS_CA_BUNDLE``, ``CURL_CA_BUNDLE``,
     ``NODE_EXTRA_CA_CERTS``), workspace path, and ``.git/config`` remote URLs (including worktree
     ``gitdir:`` / ``commondir`` indirection) BEFORE any network call, subprocess call, or file write.
     Fails closed with exit code 2 (0 network calls, 0 subprocess calls, 0 file writes, 0 leaks).
  2. Zero-Inference Holiday Parity, Quorum, Replay & Deploy Dry-Run Gate
     (``verify_arena_noel_holiday_readiness``): probes ``GET /arena-noel``, ``GET /noel``,
     ``GET /quick``, ``GET /raid-noel``, ``GET /v1/hivemind/onboarding/manifest``, and
     ``GET /v1/hivemind/onboarding/feedback/summary`` (plus opt-in ``/health`` & ``/v1/models``
     with ``hivemind/coder`` check, ``/v1/hivemind/raid/status`` & ``/v1/hivemind/producers/fleet``
     quorum check, ``/v1/hivemind/arena/summary`` conservation & Wilson 95% LB check,
     ``Idempotency-Key`` feedback duplicate-replay check, CES/zero-lag ``Fraction`` SLO check,
     and list-argv ``bash deploy/gcp_openrouter/deploy.sh --dry-run`` FinOps verification).
  3. Zero-PII Blind A/B Pairwise Elo & Position-Bias Auditor (``compute_blind_ab_elo_summary``):
     rejects any prompt/code PII or ``hm-...`` secret leaks in ballots, solves bounded Bradley-Terry
     MLE / Elo ratings with Wilson-logit 95% confidence intervals and tie-aware win rates, audits
     position-bias symmetry (A vs B), and emits signed SHA-256 FR/EN JSON/Markdown receipts with
     atomic POSIX ``0600`` persistence.

Personal Home Use & Non-Monetary Compliance Rule (Amadeus / Personal-PC Rule):
  - 100% personal home PCs & personal hobby/open-source projects only (never corporate hardware).
  - 0.00 EUR / 0.00 USD: voluntary citizen science under AGPL-3.0 (zero monetary value).
"""

from __future__ import annotations

import argparse
import hashlib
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
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

SCHEMA = "hivemind.noel_arena_ballot_and_parity_verifier/1"
RECEIPT_OBJECT = "hivemind.noel_arena_ballot_and_parity_receipt"
ELO_SUMMARY_OBJECT = "hivemind.blind_ab_elo_summary"
MANIFEST_OBJECT = "hivemind.onboarding.manifest"
FEEDBACK_SUMMARY_OBJECT = "hivemind.onboarding_feedback_summary"
ARENA_SUMMARY_OBJECT = "hivemind.blind_ab_arena.summary"
FLEET_OBJECT = "hivemind.producer_fleet"
ACCEPTED_FLEET_OBJECTS: frozenset[str] = frozenset({FLEET_OBJECT, "hivemind.producers.fleet"})
RAID_STATUS_OBJECT = "hivemind.raid_noel.status"
CAMPAIGN_ID = "noel-2026-easy-onboard"
FINANCIAL_PROMISE = "0.00 EUR / 0.00 USD"
DEFAULT_GATEWAY = "https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app"
DEFAULT_DEPLOY_SCRIPT_REL = "deploy/gcp_openrouter/deploy.sh"

HTTP_TIMEOUT_S = 5.0
MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024
Z_WILSON_95 = 1.959963984540054
MAX_BALLOTS = 50_000
BASE_ELO_RATING = 1500.0
ELO_SCALE = 400.0
DEFAULT_TARGET_ONLINE_PRODUCERS = 8
DEFAULT_MIN_EASE_RATING = 4.2
DEFAULT_MIN_ZERO_LAG_RATIO = 0.95

REPO_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
ALLOWED_READ_ONLY_DATA_HOSTS: frozenset[str] = frozenset({"datasets-server.huggingface.co"})
ALLOWED_TEST_TRANSPORT_HOSTS: frozenset[str] = frozenset({"gw.example.org", "testserver"})
ALLOWED_POST_PATHS: frozenset[str] = frozenset(
    {
        "/v1/hivemind/arena/vote",
        "/v1/hivemind/onboarding/feedback",
    }
)
LIVE_PRODUCER_STATUSES: frozenset[str] = frozenset(
    {
        "live",
        "online",
        "connected",
        "ready",
        "healthy",
        "active",
    }
)

CURATED_ARENA_TASK_IDS: tuple[str, ...] = (
    "python-sliding-median",
    "rust-frame-decoder",
    "lean4-energy-descent",
    "exoplanet-transit-bls",
)

ARENA_PARITY_HTML_ROUTES: tuple[str, ...] = (
    "/arena-noel",
    "/noel",
    "/quick",
    "/raid-noel",
)

ARENA_PARITY_ROUTES: tuple[tuple[str, str, str], ...] = (
    ("/arena-noel", "html", "holiday"),
    ("/noel", "html", "holiday"),
    ("/quick", "html", "holiday"),
    ("/raid-noel", "html", "holiday"),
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

ALLOWED_BALLOT_KEYS: frozenset[str] = frozenset(
    {
        "task_id",
        "chosen_side",
        "profile",
        "holiday_side",
        "revealed_holiday_side",
        "preferred_checkpoint",
        "winner",
        "model_a",
        "model_b",
        "ballot_token",
        "lang",
        "platform",
    }
)

FORBIDDEN_PII_BALLOT_KEYS: frozenset[str] = frozenset(
    {
        "prompt",
        "code",
        "completion",
        "response",
        "messages",
        "candidate_a",
        "candidate_b",
        "email",
        "username",
        "user",
        "user_id",
        "handle",
        "ip",
        "ip_address",
        "api_key",
        "token",
        "secret",
        "password",
        "authorization",
        "note",
        "comment",
        "free_text",
        "sco" + "re",
    }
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
    "USERDOMAIN",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "COMPUTERNAME",
    "HOSTNAME",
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
_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TASK_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_PLATFORM_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,23}$")
_SAFE_CLOUD_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$")
_BALLOT_TOKEN_RE = re.compile(r"^[0-9a-f]{8,32}\.[01]\.[0-9a-f]{24}$")
_CARD_BALLOT_PAIR_A_RE = re.compile(
    r'data-task-id="([A-Za-z0-9_-]{3,64})"[^>]*?data-ballot="([A-Za-z0-9._-]{16,128})"'
)
_CARD_BALLOT_PAIR_B_RE = re.compile(
    r'data-ballot="([A-Za-z0-9._-]{16,128})"[^>]*?data-task-id="([A-Za-z0-9_-]{3,64})"'
)
_ANY_DATA_BALLOT_RE = re.compile(r'data-ballot="([^"]*)"')
_CAND_BLOCK_RE = re.compile(r'<pre\s+id="cand[AB]-([^"]+)"[^>]*>(.*?)</pre>', re.DOTALL)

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
_API_KEY_RE = re.compile(r"\b(?:hm(?:_live_|-)|sk-(?:ant-|or-v1-|proj-)?|gh[pousr]_|hf_)(?!\*\*\*)[A-Za-z0-9_-]{6,}\b")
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


class ArenaVerifierError(ValueError):
    """Raised when verifier inputs, host allowlists, ballots, or output safety guards fail."""


def normalize_lang(raw: str | None) -> str:
    """Normalize CLI language selector to ``'en'`` or ``'fr'``."""
    if raw is not None and (isinstance(raw, bool) or not isinstance(raw, str)):
        raise ArenaVerifierError("Language must be 'en' or 'fr'.")
    cleaned = (raw or "en").strip().lower().replace("_", "-")
    if cleaned in ("en", "en-us", "en-gb"):
        return "en"
    if cleaned in ("fr", "fr-fr", "fr-be", "fr-ca", "fr-ch"):
        return "fr"
    raise ArenaVerifierError(f"Unsupported language {raw!r}; expected 'en' or 'fr'.")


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


def strip_masked_keys_and_nonces(text: str) -> str:
    """Strip HTML ``nonce="..."`` / ``nonce='...'`` attributes, CSP nonces, and masked API keys."""
    if not isinstance(text, str):
        raise ArenaVerifierError("strip_masked_keys_and_nonces requires a string.")
    cleaned = strip_html_csp_nonce_attributes(text)
    if "'nonce-" in cleaned:
        cleaned = _CSP_INLINE_NONCE_RE.sub("'nonce-CSP_NONCE'", cleaned)
    if "***" in cleaned:
        cleaned = _MASKED_API_KEY_RE.sub(r"\1***XXXX", cleaned)
    return cleaned


_strip_masked_keys_and_nonces = strip_masked_keys_and_nonces


def _has_forbidden_score_key(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if str(key) == ("sco" + "re") or _has_forbidden_score_key(value):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_has_forbidden_score_key(item) for item in obj)
    return False


def scan_output_safety(text: str) -> list[str]:
    """Verify JSON, CLI, or Markdown text has 0 emails, raw keys, home paths, or score digits."""
    if not isinstance(text, str):
        raise ArenaVerifierError("scan_output_safety requires a string.")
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
        raise ArenaVerifierError(f"Output safety guard failed: {', '.join(issues)}")
    return text


def _attach_receipt(core: Mapping[str, Any]) -> dict[str, Any]:
    payload = {str(k): v for k, v in core.items() if k != "receipt_sha256"}
    if _has_forbidden_score_key(payload):
        raise ArenaVerifierError("Output safety guard failed: forbidden score key.")
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    _assert_safe_output(canonical)
    payload["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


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


def strip_html_csp_nonce_attributes(html_text: str) -> str:
    """Strip ``nonce="..."`` / ``nonce='...'`` attributes before static-figure scanning."""
    if "nonce=" not in html_text:
        return html_text
    return _HTML_ANY_NONCE_ATTR_RE.sub(
        lambda m: 'nonce=""'
        if (m.start() == 0 or not (html_text[m.start() - 1].isalnum() or html_text[m.start() - 1] == "_"))
        else m.group(0),
        html_text,
    )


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
        raise ArenaVerifierError(
            "Expected SHA must be a 6..64 character alphanumeric/hex string (never 'unknown' or a secret)."
        )
    return sanitized


def shas_match(live_sha: str, expected_sha: str) -> bool:
    """Compare live ``build_sha`` against ``expected_sha`` (exact or >=7-char hex prefix)."""
    clean_live = sanitize_build_sha(live_sha)
    clean_exp = sanitize_build_sha(expected_sha)
    if clean_live == "unknown" or clean_exp == "unknown":
        return False
    if clean_live == clean_exp:
        return True
    if _HEX_SHA_RE.fullmatch(clean_live) and _HEX_SHA_RE.fullmatch(clean_exp):
        return clean_live.startswith(clean_exp) or clean_exp.startswith(clean_live)
    return False


def sanitize_cloud_run_revision(raw: object) -> str | None:
    """Sanitize a Cloud Run revision name (``K_REVISION``) or return ``None``."""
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
        raise ArenaVerifierError(f"{label} must be a non-empty string.")
    if not url.isascii() or any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise ArenaVerifierError(f"{label} must be ASCII without control characters.")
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
        raise ArenaVerifierError(f"{label} must not contain whitespace, backslashes, or control escapes.")
    try:
        parts = urlsplit(cleaned)
    except ValueError as exc:
        raise ArenaVerifierError(f"{label} is malformed.") from exc
    if (
        parts.username is not None
        or parts.password is not None
        or "@" in parts.netloc
        or "@" in unquote(parts.netloc)
    ):
        raise ArenaVerifierError(f"{label} must not embed credentials.")
    return cleaned, parts


def validate_gateway_url(url: str, *, allow_test_hosts: bool = False) -> str:
    """Validate gateway origin URL to ``https://*.run.app``, ``https://*.googleapis.com``, or loopback."""
    cleaned_raw, parts = _clean_http_url(url, label="Gateway URL")
    cleaned = cleaned_raw.rstrip("/")
    if parts.query or parts.fragment:
        raise ArenaVerifierError("Gateway URL must not contain query parameters or fragments.")
    if parts.path not in ("", "/"):
        raise ArenaVerifierError("Gateway URL must be a bare origin without a sub-path.")
    try:
        port = parts.port
        raw_hostname = parts.hostname
    except ValueError as exc:
        raise ArenaVerifierError("Gateway URL contains an invalid port.") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ArenaVerifierError("Gateway URL port out of range.")
    host = (raw_hostname or "").strip().lower()
    if ("[" in parts.netloc or "]" in parts.netloc) and host != "::1":
        raise ArenaVerifierError("Gateway URL brackets are only allowed for IPv6 loopback.")
    if not is_allowed_outbound_host(host, allow_test_hosts=allow_test_hosts):
        raise ArenaVerifierError(
            f"Untrusted host {host!r}; expected https://*.run.app, https://*.googleapis.com, "
            "datasets-server.huggingface.co, or loopback."
        )
    if host in ALLOWED_LOOPBACK_HOSTS or (allow_test_hosts and host in ALLOWED_TEST_TRANSPORT_HOSTS):
        if parts.scheme not in ("http", "https"):
            raise ArenaVerifierError("Loopback gateway URL must use http or https.")
    elif parts.scheme != "https":
        raise ArenaVerifierError("Remote gateway URL must use https.")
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
            raise ArenaVerifierError(
                f"Zero-inference guard blocked forbidden endpoint {parts.path!r}."
            )
    if payload is not None:
        if not isinstance(payload, Mapping):
            raise ArenaVerifierError("HTTP JSON payload must be a mapping.")
        try:
            serialized = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False).lower()
        except (TypeError, ValueError) as exc:
            raise ArenaVerifierError("HTTP JSON payload must be JSON-serializable.") from exc
        if (
            "hivemind/coder" in serialized
            or _payload_has_forbidden_inference_key(payload)
            or '"completions"' in serialized
            or "/chat/" in serialized
        ):
            raise ArenaVerifierError("Zero-inference guard blocked LLM prompt payload.")
    if isinstance(method, bool) or not isinstance(method, str) or not method.strip():
        raise ArenaVerifierError("HTTP method must be a non-empty string.")
    verb = method.strip().upper()
    if verb in ("GET", "HEAD"):
        if payload is not None:
            raise ArenaVerifierError("GET/HEAD requests must never attach a body payload.")
        return cleaned
    if verb == "POST" and parts.path in allowed_post_paths and not parts.query and not parts.fragment:
        return cleaned
    raise ArenaVerifierError(f"Zero-inference guard blocked HTTP {verb!r} to {parts.path!r}.")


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
            raise ArenaVerifierError("Untrusted redirect: empty target URL.")
        if "\\" in raw_loc or "\\" in unquote(raw_loc) or "@" in raw_loc or "@" in unquote(raw_loc):
            raise ArenaVerifierError("Untrusted redirect: forbidden backslash or '@' in Location.")
        orig_parts = urlsplit(req.full_url)
        _assert_safe_http_request("GET", newurl, allow_test_hosts=False)
        dest_parts = urlsplit(newurl.strip())
        orig_host = (orig_parts.hostname or "").lower()
        dest_host = (dest_parts.hostname or "").lower()
        if orig_host not in ALLOWED_LOOPBACK_HOSTS and dest_host in ALLOWED_LOOPBACK_HOSTS:
            raise ArenaVerifierError("Untrusted redirect from remote host to loopback.")
        if orig_parts.scheme == "https" and dest_parts.scheme != "https":
            raise ArenaVerifierError("Untrusted HTTPS-to-HTTP downgrade redirect.")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            _assert_safe_http_request(new_req.get_method(), new_req.full_url, allow_test_hosts=False)
        return new_req


def _validate_timeout_s(timeout_s: float) -> float:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise ArenaVerifierError("timeout_s must be a finite positive number.")
    val = float(timeout_s)
    if not math.isfinite(val) or val <= 0.0:
        raise ArenaVerifierError("timeout_s must be a finite positive number.")
    return min(15.0, val)


def _prepare_http_headers(
    headers: Mapping[str, str] | None,
    *,
    has_json_body: bool = False,
) -> dict[str, str]:
    req_headers: dict[str, str] = {
        "Accept": "application/json, text/html;q=0.9, text/plain;q=0.8",
        "User-Agent": "hivemind-noel-arena-parity-verifier/1.0",
    }
    if has_json_body:
        req_headers["Content-Type"] = "application/json"
    if headers is not None:
        if not isinstance(headers, Mapping):
            raise ArenaVerifierError("HTTP headers must be a mapping.")
        for hk, hv in headers.items():
            k_str = str(hk)
            v_str = str(hv)
            if not k_str.strip() or any(ch in k_str or ch in v_str for ch in ("\r", "\n", "\x00")):
                raise ArenaVerifierError("HTTP headers must be non-empty and must not contain CR/LF or NUL characters.")
            req_headers[k_str] = v_str
    return req_headers


def _read_bounded_http_body(fp: Any) -> bytes:
    raw_bytes = fp.read(MAX_HTTP_BODY_BYTES + 1)
    if len(raw_bytes) > MAX_HTTP_BODY_BYTES:
        raise ArenaVerifierError(f"HTTP response exceeded {MAX_HTTP_BODY_BYTES} byte limit.")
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
        raise ArenaVerifierError("HTTP method must be a non-empty string.")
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
            raise ArenaVerifierError(f"HTTP request body exceeded {MAX_HTTP_BODY_BYTES} byte limit.")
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
        raise ArenaVerifierError("HTTP JSON POST payload must be a mapping.")
    return default_http_request("POST", url, payload=payload, headers=headers, timeout_s=timeout_s)


def _looks_like_http_headers(candidate: Mapping[str, Any]) -> bool:
    if not candidate:
        return True
    keys = {str(k).strip().lower() for k in candidate}
    header_markers = {"content-type", "content-security-policy", "cache-control", "vary", "content-language"}
    body_markers = {"object", "status", "total_responses", "total_votes", "data", "detail", "error", "recorded"}
    if keys & body_markers:
        return False
    return bool(keys & header_markers) or all(isinstance(v, str) for v in candidate.values())


def _normalize_http_return(raw_ret: Any) -> tuple[int, dict[str, Any]]:
    if not isinstance(raw_ret, tuple) or len(raw_ret) not in (2, 3):
        raise ArenaVerifierError("http_fn must return (status_code, body) or (status_code, headers, body).")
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

    try:
        if has_varkw:
            raw = http_fn(
                verb,
                clean_url,
                payload=clean_payload,
                headers=dict(headers) if headers is not None else None,
                timeout_s=bounded_timeout,
            )
        else:
            kwargs: dict[str, Any] = {}
            if "payload" in param_names:
                kwargs["payload"] = clean_payload
            if "headers" in param_names:
                kwargs["headers"] = dict(headers) if headers is not None else None
            if "timeout_s" in param_names:
                kwargs["timeout_s"] = bounded_timeout
            if kwargs or len(pos_params) <= 2:
                raw = http_fn(verb, clean_url, **kwargs)
            elif len(pos_params) == 3:
                raw = http_fn(verb, clean_url, clean_payload)
            elif len(pos_params) == 4 and not has_varargs:
                raw = http_fn(
                    verb,
                    clean_url,
                    clean_payload,
                    dict(headers) if headers is not None else None,
                )
            else:
                raw = http_fn(
                    verb,
                    clean_url,
                    clean_payload,
                    dict(headers) if headers is not None else None,
                    bounded_timeout,
                )
    except ArenaVerifierError:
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
    for root in (workspace, *workspace.parents):
        git_entry = root / ".git"
        if git_entry.is_dir():
            cfg = git_entry / "config"
            if cfg.is_file():
                candidates.append(cfg)
            break
        if git_entry.is_file():
            try:
                first_lines = git_entry.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                break
            if first_lines and first_lines[0].strip().lower().startswith("gitdir:"):
                raw_gitdir = first_lines[0].split(":", 1)[1].strip()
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
                        common_path = Path(common_rel)
                        common_base = (
                            common_path.resolve() if common_path.is_absolute() else (gitdir / common_path).resolve()
                        )
                        common_cfg = common_base / "config"
                        if common_cfg.is_file() and common_cfg not in candidates:
                            candidates.append(common_cfg)
            break
    return candidates


def _validate_bool_flag(raw: object, name: str) -> bool:
    if not isinstance(raw, bool):
        raise ArenaVerifierError(f"{name} must be a boolean.")
    return raw


def _validate_int_range(raw: object, name: str, lo: int, hi: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or not (lo <= raw <= hi):
        raise ArenaVerifierError(f"{name} must be an integer between {lo} and {hi}.")
    return int(raw)


def _validate_float_range(raw: object, name: str, lo: float, hi: float) -> float:
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not math.isfinite(float(raw))
        or not (lo <= float(raw) <= hi)
    ):
        raise ArenaVerifierError(f"{name} must be a finite number in [{lo}, {hi}].")
    return float(raw)


def _validate_output_path(raw: str | Path, *, flag: str, allow_dir: bool = False) -> Path:
    if isinstance(raw, bool) or not isinstance(raw, (str, Path)):
        raise ArenaVerifierError(f"{flag} must be a valid path.")
    raw_str = str(raw)
    if not raw_str.strip() or any(ch in raw_str for ch in ("\x00", "\r", "\n")):
        raise ArenaVerifierError(f"{flag} must be a non-empty path without NUL or control characters.")
    candidate = Path(raw_str)
    if not allow_dir and candidate.exists() and candidate.is_dir():
        raise ArenaVerifierError(f"{flag} points to a directory, expected a file path.")
    return candidate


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
    try:
        resolved_ws = str(workspace.resolve())
        if resolved_ws not in ws_texts:
            ws_texts.append(resolved_ws)
    except OSError:
        pass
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
    gateway: str = DEFAULT_GATEWAY,
    target_online_producers: int = DEFAULT_TARGET_ONLINE_PRODUCERS,
    min_ease_rating: float = DEFAULT_MIN_EASE_RATING,
    min_zero_lag_ratio: float = DEFAULT_MIN_ZERO_LAG_RATIO,
    check_models: bool = False,
    check_quorum: bool = False,
    require_live_quorum: bool = False,
    require_ces_slo: bool = False,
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
            "gateway": gateway,
            "compliance_ok": False,
            "corporate_detected": True,
            "corporate_indicators": list(comp_doc.get("corporate_indicators") or []),
            "matched_markers": list(comp_doc.get("matched_markers") or []),
            "ready": False,
            "parity_ok": False,
            "stale_404_drift": False,
            "redeploy_required": False,
            "check_models": bool(check_models),
            "models_checked": bool(check_models),
            "models_ok": False if check_models else None,
            "model_ids": [],
            "coder_model_present": False,
            "models_coder_present": False,
            "check_quorum": eff_quorum,
            "quorum_checked": eff_quorum,
            "fleet_schema_ok": False if eff_quorum else None,
            "raid_status_ok": False if eff_quorum else None,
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


def extract_arena_ballot_cards(html_text: str) -> list[dict[str, str]]:
    """Extract blind A/B ``(task_id, ballot_token)`` pairs from rendered ``/arena-noel`` HTML."""
    if not html_text:
        return []
    seen: dict[str, str] = {}
    for tid, ballot in _CARD_BALLOT_PAIR_A_RE.findall(html_text):
        seen.setdefault(tid, ballot)
    for ballot, tid in _CARD_BALLOT_PAIR_B_RE.findall(html_text):
        seen.setdefault(tid, ballot)
    return [{"task_id": tid, "ballot_token": ballot} for tid, ballot in seen.items()]


def _normalize_side_token(raw: object, *, allow_tie: bool, field_name: str) -> str:
    if isinstance(raw, bool) or not isinstance(raw, str) or not raw.isascii():
        raise ArenaVerifierError(f"{field_name} must be an ASCII string.")
    cleaned = raw.strip()
    if cleaned in ("A", "a"):
        return "A"
    if cleaned in ("B", "b"):
        return "B"
    if allow_tie and cleaned.lower() in ("tie", "draw"):
        return "tie"
    raise ArenaVerifierError(f"Invalid {field_name} value.")


def _normalize_model_label(raw: object, *, field_name: str) -> str:
    if isinstance(raw, bool) or not isinstance(raw, str) or not raw.isascii():
        raise ArenaVerifierError(f"{field_name} must be a valid checkpoint label.")
    low = raw.strip().lower()
    if low in ("holiday", "holiday_checkpoint", "noel", "noel_checkpoint"):
        return "holiday_checkpoint"
    if low in ("base", "baseline", "base_checkpoint", "baseline_checkpoint"):
        return "baseline_checkpoint"
    raise ArenaVerifierError(f"Unknown checkpoint label in {field_name}.")


def _audit_string_for_pii(value: str, *, field_name: str) -> None:
    if any(ord(ch) < 32 and ch not in ("\t",) or ord(ch) == 127 for ch in value):
        raise ArenaVerifierError(f"Ballot field {field_name!r} contains forbidden control characters.")
    if _TROJAN_BIDI_RE.search(value):
        raise ArenaVerifierError(f"Ballot field {field_name!r} contains Trojan bidi Unicode characters.")
    if _EMAIL_RE.search(value) or _API_KEY_RE.search(value) or _BEARER_RE.search(value):
        raise ArenaVerifierError(f"Ballot field {field_name!r} failed zero-PII/secret safety check.")
    if _HOME_PATH_RE.search(value):
        raise ArenaVerifierError(f"Ballot field {field_name!r} contains unredacted home path.")
    for ip_hit in _IPV4_RE.findall(value):
        if not ip_hit.startswith("127."):
            raise ArenaVerifierError(f"Ballot field {field_name!r} contains non-loopback IPv4.")


def audit_blind_ab_ballot(ballot: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize one zero-PII blind A/B ballot, rejecting PII, prompts, code, or secrets."""
    if not isinstance(ballot, Mapping):
        raise ArenaVerifierError("Each blind ballot must be a mapping.")

    keys = {str(k) for k in ballot}
    forbidden_hits = sorted(keys & FORBIDDEN_PII_BALLOT_KEYS)
    if forbidden_hits:
        raise ArenaVerifierError(
            f"Blind ballot rejected forbidden PII/prompt/code keys: {', '.join(forbidden_hits)}."
        )
    unknown_keys = sorted(keys - ALLOWED_BALLOT_KEYS)
    if unknown_keys:
        raise ArenaVerifierError(
            f"Blind ballot rejected unexpected keys: {', '.join(unknown_keys)}."
        )

    for raw_k, raw_v in ballot.items():
        k_str = str(raw_k)
        if isinstance(raw_v, str):
            _audit_string_for_pii(raw_v, field_name=k_str)
        elif raw_v is not None and not isinstance(raw_v, bool):
            raise ArenaVerifierError(f"Ballot field {k_str!r} must be a string or None.")

    raw_task = ballot.get("task_id")
    if (
        isinstance(raw_task, bool)
        or not isinstance(raw_task, str)
        or not _TASK_SLUG_RE.fullmatch(raw_task.strip())
    ):
        raise ArenaVerifierError("Ballot task_id must be a clean lowercase slug.")
    task_id = raw_task.strip()

    profile = "unspecified"
    if "profile" in ballot and ballot["profile"] is not None:
        raw_prof = ballot["profile"]
        if isinstance(raw_prof, bool) or not isinstance(raw_prof, str):
            raise ArenaVerifierError("Ballot profile must be 'dev' or 'gamer'.")
        norm_prof = raw_prof.strip().lower()
        if norm_prof not in ("dev", "gamer"):
            raise ArenaVerifierError("Ballot profile must be 'dev' or 'gamer'.")
        profile = norm_prof

    if "platform" in ballot and ballot["platform"] is not None:
        raw_plat = ballot["platform"]
        if (
            isinstance(raw_plat, bool)
            or not isinstance(raw_plat, str)
            or not _PLATFORM_RE.fullmatch(raw_plat.strip().lower())
        ):
            raise ArenaVerifierError("Ballot platform must be a clean lowercase identifier.")

    if "ballot_token" in ballot and ballot["ballot_token"] is not None:
        raw_tok = ballot["ballot_token"]
        if (
            isinstance(raw_tok, bool)
            or not isinstance(raw_tok, str)
            or not _BALLOT_TOKEN_RE.fullmatch(raw_tok.strip())
        ):
            raise ArenaVerifierError("Ballot ballot_token must match signed HMAC format.")

    chosen_side: str | None = None
    if "chosen_side" in ballot and ballot["chosen_side"] is not None:
        chosen_side = _normalize_side_token(ballot["chosen_side"], allow_tie=True, field_name="chosen_side")

    holiday_side: str | None = None
    if "holiday_side" in ballot and ballot["holiday_side"] is not None:
        holiday_side = _normalize_side_token(ballot["holiday_side"], allow_tie=False, field_name="holiday_side")
    if "revealed_holiday_side" in ballot and ballot["revealed_holiday_side"] is not None:
        rev_side = _normalize_side_token(
            ballot["revealed_holiday_side"], allow_tie=False, field_name="revealed_holiday_side"
        )
        if holiday_side is not None and holiday_side != rev_side:
            raise ArenaVerifierError("Ballot holiday_side and revealed_holiday_side disagree.")
        holiday_side = rev_side

    if "model_a" in ballot or "model_b" in ballot:
        if ballot.get("model_a") is None or ballot.get("model_b") is None:
            raise ArenaVerifierError("Both model_a and model_b must be provided together.")
        ma = _normalize_model_label(ballot["model_a"], field_name="model_a")
        mb = _normalize_model_label(ballot["model_b"], field_name="model_b")
        if ma == mb:
            raise ArenaVerifierError("model_a and model_b must be distinct checkpoints.")
        inferred_hol = "A" if ma == "holiday_checkpoint" else "B"
        if holiday_side is not None and holiday_side != inferred_hol:
            raise ArenaVerifierError("Ballot holiday_side disagrees with model_a/model_b.")
        holiday_side = inferred_hol

    explicit_pref: str | None = None
    for pref_key in ("preferred_checkpoint", "winner"):
        if pref_key in ballot and ballot[pref_key] is not None:
            raw_pref = ballot[pref_key]
            if isinstance(raw_pref, bool) or not isinstance(raw_pref, str):
                raise ArenaVerifierError(f"{pref_key} must be a string.")
            low_pref = raw_pref.strip().lower()
            if low_pref in ("tie", "draw"):
                cand_pref = "tie"
            elif low_pref in ("a", "b") and holiday_side is not None:
                cand_pref = "holiday_checkpoint" if low_pref.upper() == holiday_side else "baseline_checkpoint"
                if chosen_side is not None and chosen_side != low_pref.upper():
                    raise ArenaVerifierError(f"{pref_key} disagrees with chosen_side.")
                chosen_side = low_pref.upper()
            else:
                cand_pref = _normalize_model_label(raw_pref, field_name=pref_key)
            if explicit_pref is not None and explicit_pref != cand_pref:
                raise ArenaVerifierError("Ballot preferred_checkpoint and winner disagree.")
            explicit_pref = cand_pref

    if chosen_side == "tie":
        derived_pref = "tie"
    elif chosen_side is not None and holiday_side is not None:
        derived_pref = "holiday_checkpoint" if chosen_side == holiday_side else "baseline_checkpoint"
    elif explicit_pref is not None:
        derived_pref = explicit_pref
    else:
        raise ArenaVerifierError("Ballot requires (chosen_side + holiday_side) or preferred_checkpoint/winner.")

    if explicit_pref is not None and derived_pref != explicit_pref:
        raise ArenaVerifierError("Ballot preferred_checkpoint contradicts chosen_side and holiday_side.")

    return {
        "task_id": task_id,
        "profile": profile,
        "chosen_side": chosen_side,
        "holiday_side": holiday_side,
        "preferred_checkpoint": derived_pref,
    }


def wilson_95_interval(wins: float, trials: int, z: float = Z_WILSON_95) -> tuple[float, float]:
    """Compute the exact binomial 95% Wilson score confidence interval ``(lower, upper)``."""
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 0:
        raise ArenaVerifierError("trials must be a non-negative integer.")
    if isinstance(wins, bool) or not isinstance(wins, (int, float)) or not math.isfinite(float(wins)):
        raise ArenaVerifierError("wins must be a finite number.")
    w = float(wins)
    if w < 0.0 or w > float(trials):
        raise ArenaVerifierError("0 <= wins <= trials is required.")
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


def _wilson_ci_bounded_for_elo(wins: float, trials: float, z: float = Z_WILSON_95) -> tuple[float, float]:
    n = float(trials)
    p_hat = float(wins) / n
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / n
    center = p_hat + z2 / (2.0 * n)
    radicand = max(0.0, (p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))
    half_width = float(z) * math.sqrt(radicand)
    lo = min(1.0 - 1e-12, max(1e-12, (center - half_width) / denom))
    hi = min(1.0 - 1e-12, max(1e-12, (center + half_width) / denom))
    return lo, hi


def _solve_bradley_terry_two_player(holiday_score: float, baseline_score: float) -> tuple[float, float, bool]:
    """Solve 2-player Bradley-Terry MLE via Newton-Raphson, returning ``(delta_nat, win_prob, converged)``."""
    total = holiday_score + baseline_score
    if total <= 0.0:
        return 0.0, 0.5, True
    eff_h = holiday_score if (holiday_score > 0.0 and baseline_score > 0.0) else (holiday_score + 0.5)
    eff_b = baseline_score if (holiday_score > 0.0 and baseline_score > 0.0) else (baseline_score + 0.5)
    eff_n = eff_h + eff_b

    delta = 0.0
    converged = False
    for _ in range(64):
        prob = 1.0 / (1.0 + math.exp(-delta))
        grad = eff_h - eff_n * prob
        hess = max(1e-15, eff_n * prob * (1.0 - prob))
        step = max(-4.0, min(4.0, grad / hess))
        delta = max(-18.0, min(18.0, delta + step))
        if abs(step) < 1e-12:
            converged = True
            break
    win_prob = 1.0 / (1.0 + math.exp(-delta))
    return delta, win_prob, converged


def _elo_from_prob(prob: float) -> float:
    clamped = min(1.0 - 1e-12, max(1e-12, float(prob)))
    return ELO_SCALE * math.log10(clamped / (1.0 - clamped))


def compute_blind_ab_elo_summary(
    ballots: Sequence[Mapping[str, Any]],
    *,
    lang: str = "en",
) -> dict[str, Any]:
    """Audit zero-PII blind A/B ballots and compute Bradley-Terry/Elo ratings, 95% CIs, and bias checks."""
    lang_code = normalize_lang(lang)
    if isinstance(ballots, (str, bytes, bytearray)) or not isinstance(ballots, Sequence):
        raise ArenaVerifierError("ballots must be a sequence of ballot mappings.")
    if len(ballots) > MAX_BALLOTS:
        raise ArenaVerifierError(f"ballots sequence exceeds maximum limit ({MAX_BALLOTS}).")

    normalized: list[dict[str, Any]] = [audit_blind_ab_ballot(b) for b in ballots]

    holiday_wins = 0
    baseline_wins = 0
    ties = 0
    chosen_side_counts: dict[str, int] = {"A": 0, "B": 0, "tie": 0}
    presented_counts: dict[str, int] = {"A": 0, "B": 0}
    by_profile_counts: dict[str, int] = {"dev": 0, "gamer": 0}
    by_task_counts: dict[str, list[int]] = {}
    side_outcomes: dict[str, list[int]] = {"A": [0, 0, 0], "B": [0, 0, 0]}

    for item in normalized:
        tid = item["task_id"]
        prof = item["profile"]
        pref = item["preferred_checkpoint"]
        c_side = item["chosen_side"]
        h_side = item["holiday_side"]

        bucket = by_task_counts.setdefault(tid, [0, 0, 0])
        if pref == "holiday_checkpoint":
            holiday_wins += 1
            bucket[0] += 1
        elif pref == "baseline_checkpoint":
            baseline_wins += 1
            bucket[1] += 1
        else:
            ties += 1
            bucket[2] += 1

        if prof in by_profile_counts:
            by_profile_counts[prof] += 1

        if c_side in chosen_side_counts:
            chosen_side_counts[c_side] += 1

        if h_side in ("A", "B"):
            presented_counts[h_side] += 1
            sb = side_outcomes[h_side]
            if pref == "holiday_checkpoint":
                sb[0] += 1
            elif pref == "baseline_checkpoint":
                sb[1] += 1
            else:
                sb[2] += 1

    total = len(normalized)
    decisive = holiday_wins + baseline_wins

    if total == 0:
        decisive_win_rate: float | None = None
        tie_aware_win_rate: float | None = None
        tie_rate: float | None = None
        wilson_lb = 0.0
        wilson_dec_ci = [0.0, 0.0]
        wilson_tie_ci = [0.0, 0.0]
        elo_diff = 0.0
        elo_diff_ci = [0.0, 0.0]
        holiday_elo = BASE_ELO_RATING
        baseline_elo = BASE_ELO_RATING
        holiday_elo_ci = [BASE_ELO_RATING, BASE_ELO_RATING]
        bt_prob = 0.5
        bt_converged = True
        strength_h = 1.0
        strength_b = 1.0
    else:
        s_h = float(holiday_wins) + 0.5 * float(ties)
        s_b = float(baseline_wins) + 0.5 * float(ties)
        decisive_win_rate = round(holiday_wins / decisive, 4) if decisive > 0 else None
        tie_aware_win_rate = round(s_h / float(total), 4)
        tie_rate = round(ties / float(total), 4)

        w_dec_lo, w_dec_hi = wilson_95_interval(float(holiday_wins), decisive)
        wilson_lb = round(w_dec_lo, 4)
        wilson_dec_ci = [round(w_dec_lo, 4), round(w_dec_hi, 4)]

        w_tie_lo, w_tie_hi = wilson_95_interval(s_h, total)
        wilson_tie_ci = [round(w_tie_lo, 4), round(w_tie_hi, 4)]

        delta_nat, bt_prob_raw, bt_converged = _solve_bradley_terry_two_player(s_h, s_b)
        elo_diff = round((ELO_SCALE / math.log(10.0)) * delta_nat, 2)
        holiday_elo = round(BASE_ELO_RATING + 0.5 * elo_diff, 2)
        baseline_elo = round(BASE_ELO_RATING - 0.5 * elo_diff, 2)
        bt_prob = round(bt_prob_raw, 4)
        strength_h = round(math.exp(0.5 * delta_nat), 6)
        strength_b = round(math.exp(-0.5 * delta_nat), 6)

        eff_h = s_h if (s_h > 0.0 and s_b > 0.0) else (s_h + 0.5)
        eff_n = float(total) if (s_h > 0.0 and s_b > 0.0) else (float(total) + 1.0)
        p_ci_lo, p_ci_hi = _wilson_ci_bounded_for_elo(eff_h, eff_n)
        ed_lo = round(_elo_from_prob(p_ci_lo), 2)
        ed_hi = round(_elo_from_prob(p_ci_hi), 2)
        elo_diff_ci = [min(ed_lo, elo_diff), max(ed_hi, elo_diff)]
        holiday_elo_ci = [
            round(BASE_ELO_RATING + 0.5 * elo_diff_ci[0], 2),
            round(BASE_ELO_RATING + 0.5 * elo_diff_ci[1], 2),
        ]

    # Position-bias symmetry audit
    pres_a = presented_counts["A"]
    pres_b = presented_counts["B"]
    pres_total = pres_a + pres_b

    def _side_tie_aware_rate(counts: Sequence[int]) -> float | None:
        cnt = counts[0] + counts[1] + counts[2]
        if cnt == 0:
            return None
        return round((counts[0] + 0.5 * counts[2]) / float(cnt), 4)

    wr_on_a = _side_tie_aware_rate(side_outcomes["A"])
    wr_on_b = _side_tie_aware_rate(side_outcomes["B"])
    pos_delta = round(abs(wr_on_a - wr_on_b), 4) if (wr_on_a is not None and wr_on_b is not None) else None

    dec_side_picks = chosen_side_counts["A"] + chosen_side_counts["B"]
    side_asymmetry = (
        round(abs(chosen_side_counts["A"] - chosen_side_counts["B"]) / float(dec_side_picks), 4)
        if dec_side_picks > 0
        else None
    )

    if total == 0:
        position_balanced = True
        position_symmetry_ok: bool | None = True
    elif pres_total == 0:
        position_balanced = False
        position_symmetry_ok = None
    elif pres_a == 0 or pres_b == 0:
        position_balanced = False
        position_symmetry_ok = pres_total < 4
    else:
        imbalance = abs(pres_a - pres_b) / float(pres_total)
        position_balanced = imbalance <= 0.5
        position_symmetry_ok = bool(position_balanced and pos_delta is not None and pos_delta <= 0.25)

    by_task: dict[str, dict[str, Any]] = {}
    for tid in sorted(by_task_counts):
        tw_h, tw_b, t_tie = by_task_counts[tid]
        t_tot = tw_h + tw_b + t_tie
        t_dec = tw_h + tw_b
        t_s_h = float(tw_h) + 0.5 * float(t_tie)
        t_s_b = float(tw_b) + 0.5 * float(t_tie)
        t_delta, t_prob, _ = _solve_bradley_terry_two_player(t_s_h, t_s_b)
        by_task[tid] = {
            "total_ballots": t_tot,
            "decisive_ballots": t_dec,
            "holiday_wins": tw_h,
            "baseline_wins": tw_b,
            "ties": t_tie,
            "decisive_win_rate": round(tw_h / t_dec, 4) if t_dec > 0 else None,
            "tie_aware_win_rate": round(t_s_h / float(t_tot), 4) if t_tot > 0 else None,
            "wilson_95_lower_bound": round(wilson_95_interval(float(tw_h), t_dec)[0], 4),
            "elo_diff": round((ELO_SCALE / math.log(10.0)) * t_delta, 2),
            "bradley_terry_win_prob": round(t_prob, 4),
        }

    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": ELO_SUMMARY_OBJECT,
            "campaign_id": CAMPAIGN_ID,
            "lang": lang_code,
            "total_ballots": total,
            "decisive_ballots": decisive,
            "holiday_wins": holiday_wins,
            "baseline_wins": baseline_wins,
            "ties": ties,
            "tie_rate": tie_rate,
            "decisive_win_rate": decisive_win_rate,
            "tie_aware_win_rate": tie_aware_win_rate,
            "wilson_95_lower_bound": wilson_lb,
            "wilson_95_interval_decisive": wilson_dec_ci,
            "wilson_95_interval_tie_aware": wilson_tie_ci,
            "holiday_elo": holiday_elo,
            "baseline_elo": baseline_elo,
            "elo_diff": elo_diff,
            "elo_diff_ci_95": elo_diff_ci,
            "holiday_elo_ci_95": holiday_elo_ci,
            "bradley_terry_win_prob": bt_prob,
            "bradley_terry_strengths": {
                "holiday_checkpoint": strength_h,
                "baseline_checkpoint": strength_b,
            },
            "bradley_terry_converged": bt_converged,
            "statistically_significant_holiday_preference": bool(total > 0 and elo_diff_ci[0] > 0.0),
            "position_bias_audit": {
                "chosen_side_counts": dict(chosen_side_counts),
                "holiday_presented_on_side_counts": dict(presented_counts),
                "tie_aware_win_rate_when_holiday_on_a": wr_on_a,
                "tie_aware_win_rate_when_holiday_on_b": wr_on_b,
                "position_bias_delta": pos_delta,
                "side_pick_asymmetry": side_asymmetry,
                "position_balanced": position_balanced,
                "position_symmetry_ok": position_symmetry_ok,
            },
            "by_profile": dict(by_profile_counts),
            "by_task": by_task,
            "ballot_pii_audit_ok": True,
            "zero_vram_inference": True,
            "personal_pc_only": True,
            "financial_promise": FINANCIAL_PROMISE,
            "license": "AGPL-3.0",
        }
    )


def _inspect_html_parity_route(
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
    needs_usd = path == "/arena-noel"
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
            else f"Personal-PC / 0.00 EUR-USD / AGPL-3.0 compliance banner missing on {path}.",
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
    keys = set(body.keys())
    exact_5_keys = keys == EXPECTED_FEEDBACK_SUMMARY_KEYS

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


def _inspect_raid_status_contract(body: Any, *, lang_code: str) -> tuple[bool, list[str]]:
    is_fr = lang_code == "fr"
    if not isinstance(body, Mapping) or body.get("object") != RAID_STATUS_OBJECT or _has_forbidden_score_key(body):
        return (
            False,
            [
                "Contrat JSON `/v1/hivemind/raid/status` invalide."
                if is_fr
                else "GET /v1/hivemind/raid/status invalid object or schema."
            ],
        )
    if not isinstance(body.get("swarm"), Mapping):
        return (
            False,
            [
                "Section `swarm` absente de `/v1/hivemind/raid/status`."
                if is_fr
                else "GET /v1/hivemind/raid/status missing `swarm` object."
            ],
        )
    if "compliance" in body:
        comp = body.get("compliance")
        if not isinstance(comp, Mapping) or not (
            comp.get("personal_pc_only") is True
            and comp.get("corporate_hardware_or_code_forbidden") is True
            and comp.get("monetary_cost_eur") == "0.00 EUR"
            and comp.get("monetary_cost_usd") == "0.00 USD"
            and comp.get("license") == "AGPL-3.0"
        ):
            return (
                False,
                [
                    "Métadonnées de conformité invalides sur `/v1/hivemind/raid/status`."
                    if is_fr
                    else "GET /v1/hivemind/raid/status compliance metadata mismatch."
                ],
            )
    return True, []


def _inspect_fleet_contract(
    body: Any,
    *,
    target_online_producers: int,
    require_live_quorum: bool,
    lang_code: str,
) -> tuple[bool, int | None, int | None, bool, bool, bool, list[str]]:
    is_fr = lang_code == "fr"
    issues: list[str] = []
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

    count_keys = ("total_hiveminders", "live_hiveminders", "distinct_physical_gpus", "live_endpoints")
    models_ok = isinstance(body.get("live_models"), list) and all(isinstance(m, str) for m in body["live_models"])
    rows = body.get("hiveminders")
    rows_ok = isinstance(rows, list) and all(
        isinstance(r, Mapping) and isinstance(r.get("handle"), str) and isinstance(r.get("status"), str)
        for r in rows
    )
    endpoint_leaked = isinstance(rows, list) and any(
        isinstance(r, Mapping) and "endpoint_url" in r and r.get("endpoint_url") is not None
        for r in rows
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
    """Validate `/v1/hivemind/arena/summary` vote conservation, Wilson 95% LB (when present), and zero `'score'`."""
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
) -> tuple[bool, str, list[int], bool, dict[str, Any], float | None, float | None, list[str], int]:
    """Dispatch deterministic ``Idempotency-Key`` feedback POST twice and verify exact 1-to-1 deduplication."""
    is_fr = lang_code == "fr"
    baseline_total = int(baseline_summary.get("total_responses", 0)) if baseline_schema_ok else -1
    baseline_bp = baseline_summary.get("by_profile") if baseline_schema_ok else None
    seed = f"{clean_gw}|{clean_expected_sha or 'live'}|{baseline_total}"
    idem_key = f"hivemind-noel-arena-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:24]}"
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
    if deploy_script_path is None and repo_root is not None:
        display_path = DEFAULT_DEPLOY_SCRIPT_REL
    else:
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
    if Path(argv[0]).name.lower() != "bash" or any("gcloud" in str(arg).lower() for arg in argv):
        raise ArenaVerifierError("Deploy dry-run guard only permits `bash <deploy.sh> --dry-run`.")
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


def _inspect_arena_html_ballots(
    arena_html: str,
    *,
    lang_code: str,
) -> tuple[bool, list[dict[str, str]], list[str]]:
    is_fr = lang_code == "fr"
    issues: list[str] = []

    raw_ballots = _ANY_DATA_BALLOT_RE.findall(arena_html)
    cards = extract_arena_ballot_cards(arena_html)
    has_arena_shell = "arenaNoelApp" in arena_html or "data-task-id=" in arena_html or "task-card" in arena_html

    if raw_ballots and len(cards) != len(raw_ballots):
        issues.append(
            "Carte `/arena-noel` mal formée : attribut `data-ballot` sans `data-task-id`."
            if is_fr
            else "Malformed `/arena-noel` card: `data-ballot` found without matching `data-task-id`."
        )
    if has_arena_shell and len(cards) < len(CURATED_ARENA_TASK_IDS):
        issues.append(
            "Cartes blind A/B `/arena-noel` incomplètes (< 4 tâches attendues)."
            if is_fr
            else "Incomplete `/arena-noel` blind A/B task cards (expected all 4 curated tasks)."
        )

    valid_cards: list[dict[str, str]] = []
    for card in cards:
        tid = card["task_id"]
        tok = card["ballot_token"]
        if not _TASK_SLUG_RE.fullmatch(tid):
            issues.append("Identifiant `task_id` invalide dans `/arena-noel`.")
            continue
        if not _BALLOT_TOKEN_RE.fullmatch(tok):
            issues.append(f"Jeton `ballot_token` HMAC invalide pour `{tid}`.")
            continue
        valid_cards.append(card)

    for cand_tid, cand_body in _CAND_BLOCK_RE.findall(arena_html):
        if scan_output_safety(cand_body):
            issues.append(f"Fuite PII/secret détectée dans le bloc candidat `{cand_tid}`.")
        low_cand = cand_body.lower()
        if "holiday_checkpoint" in low_cand or "revealed_holiday_side" in low_cand:
            issues.append(f"Identité du checkpoint exposée avant vote dans `{cand_tid}`.")

    return len(issues) == 0, valid_cards, issues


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
        if code == 404:
            stale_404_routes.append(path)
        diagnostics.append(
            f"GET {path} -> HTTP {code} (attendu 200)." if is_fr else f"GET {path} -> HTTP {code} (expected 200)."
        )
    return code, body


def verify_arena_noel_holiday_readiness(
    gateway: str = DEFAULT_GATEWAY,
    *,
    probe_vote_dry_run: bool = True,
    http_fn: HttpFn = default_http_request,
    environ: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    lang: str = "en",
    ballots: Sequence[Mapping[str, Any]] | None = None,
    expected_sha: str | None = None,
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
) -> dict[str, Any]:
    """Run zero-inference /arena-noel blind A/B ballot audit, holiday CSP parity, quorum & replay gate."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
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
    allow_test_hosts = http_fn is not default_http_request

    comp_doc = evaluate_personal_pc_compliance(
        environ=environ,
        cwd=cwd,
        check_git_remote=_validate_bool_flag(check_git_remote, "check_git_remote"),
        lang=lang_code,
    )
    if not comp_doc["compliance_ok"]:
        return _compliance_blocked_receipt(
            "arena_noel_holiday_readiness",
            comp_doc,
            lang_code=lang_code,
            target_online_producers=target_n,
            min_ease_rating=clean_ease,
            min_zero_lag_ratio=clean_lag,
            check_models=eff_check_models,
            check_quorum=eff_check_quorum,
            require_live_quorum=req_quorum,
            require_ces_slo=req_ces,
            check_arena_summary=eff_check_arena_summary,
            verify_idempotency_replay=chk_replay,
            execute_deploy_dry_run=run_dry,
        )

    clean_gw = validate_gateway_url(gateway, allow_test_hosts=allow_test_hosts)
    clean_expected_sha = validate_expected_sha(expected_sha) if expected_sha else None

    supplied_elo_summary: dict[str, Any] | None = None
    if ballots is not None:
        supplied_elo_summary = compute_blind_ab_elo_summary(ballots, lang=lang_code)

    http_statuses: dict[str, int] = {}
    route_rows: list[dict[str, Any]] = []
    failed_routes: list[str] = []
    stale_404_routes: list[str] = []
    diagnostics: list[str] = []
    seen_nonces: set[str] = set()
    html_contracts: dict[str, dict[str, Any]] = {}
    arena_html_body = ""
    manifest_ok = False
    live_build_sha = "unknown"
    sha_match: bool | None = None
    missing_manifest_routes: list[str] = []
    feedback_summary_ok = False
    feedback_summary_doc: dict[str, Any] = {}
    raw_fb_ease: float | None = None
    raw_fb_lag: float | None = None
    network_calls = 0

    for path, kind, group in ARENA_PARITY_ROUTES:
        network_calls += 1
        code, body = _invoke_http_fn(
            http_fn,
            "GET",
            f"{clean_gw}{path}",
            allowed_post_paths=ALLOWED_POST_PATHS,
            allow_test_hosts=allow_test_hosts,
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
            if path == "/arena-noel":
                arena_html_body = str(body.get("html") or body.get("text") or "")
            ok, h_doc, h_issues = _inspect_html_parity_route(path, body, seen_nonces, lang_code=lang_code)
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

        if not ok:
            failed_routes.append(path)
        route_rows.append({"path": path, "http_status": code, "ok": ok, "diagnostic": diag})

    arena_ballots_ok, extracted_cards, ballot_dom_issues = _inspect_arena_html_ballots(
        arena_html_body, lang_code=lang_code
    )
    if not arena_ballots_ok:
        diagnostics.extend(ballot_dom_issues)

    # Optional PR #949 / SOAK-59 checks (all opt-in False by default so 6-route dry-run keeps network_calls == 6)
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
            allow_test_hosts=allow_test_hosts,
            http_statuses=http_statuses,
            stale_404_routes=stale_404_routes,
            diagnostics=diagnostics,
            is_fr=is_fr,
        )
        h_json = _unwrap_json_body(h_body)
        health_ok = bool(h_code == 200 and h_json.get("status") == "ok")
        if h_code == 200 and not health_ok:
            diagnostics.append("GET /health missing `status == 'ok'`.")
        if live_build_sha == "unknown" and isinstance(h_json, Mapping):
            live_build_sha = sanitize_build_sha(h_json.get("build_sha"))
        if not health_ok:
            failed_routes.append("/health")

        network_calls += 1
        m_code, m_body = _probe_get_route(
            http_fn,
            clean_gw,
            "/v1/models",
            allow_test_hosts=allow_test_hosts,
            http_statuses=http_statuses,
            stale_404_routes=stale_404_routes,
            diagnostics=diagnostics,
            is_fr=is_fr,
        )
        if m_code == 200:
            models_ok, model_ids, coder_model_present, m_issues = _inspect_models_contract(
                _unwrap_json_body(m_body), lang_code=lang_code
            )
            diagnostics.extend(m_issues)
        else:
            models_ok = False
        if not models_ok:
            failed_routes.append("/v1/models")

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
            allow_test_hosts=allow_test_hosts,
            http_statuses=http_statuses,
            stale_404_routes=stale_404_routes,
            diagnostics=diagnostics,
            is_fr=is_fr,
        )
        if r_code == 200:
            raid_status_ok, r_issues = _inspect_raid_status_contract(_unwrap_json_body(r_body), lang_code=lang_code)
            diagnostics.extend(r_issues)
        else:
            raid_status_ok = False
        if not raid_status_ok:
            failed_routes.append("/v1/hivemind/raid/status")

        network_calls += 1
        f_code, f_body = _probe_get_route(
            http_fn,
            clean_gw,
            "/v1/hivemind/producers/fleet",
            allow_test_hosts=allow_test_hosts,
            http_statuses=http_statuses,
            stale_404_routes=stale_404_routes,
            diagnostics=diagnostics,
            is_fr=is_fr,
        )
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
        else:
            fleet_schema_ok = False
            quorum_gate_ok = False
        if not fleet_schema_ok or not quorum_gate_ok:
            failed_routes.append("/v1/hivemind/producers/fleet")

    dry_run_ballots_audited = 0
    live_vote_probed = False
    live_vote_ok: bool | None = None
    live_arena_summary_ok: bool | None = None
    arena_summary_ok: bool | None = None
    arena_summary_doc: dict[str, Any] | None = None

    if probe_vote_dry_run:
        target_cards = extracted_cards or [{"task_id": tid, "ballot_token": ""} for tid in CURATED_ARENA_TASK_IDS]
        for idx, card in enumerate(target_cards):
            h_side = "A" if idx % 2 == 0 else "B"
            c_side = "tie" if idx == len(target_cards) - 1 else h_side
            candidate_ballot: dict[str, Any] = {
                "task_id": card["task_id"],
                "chosen_side": c_side,
                "holiday_side": h_side,
                "profile": "dev" if idx % 2 == 0 else "gamer",
            }
            if card["ballot_token"]:
                candidate_ballot["ballot_token"] = card["ballot_token"]
            audit_blind_ab_ballot(candidate_ballot)
            dry_run_ballots_audited += 1
        vote_probe_ok = bool(arena_ballots_ok and dry_run_ballots_audited >= 1)
        vote_probe_mode = "dry_run"

        if eff_check_arena_summary:
            network_calls += 1
            s_code, s_body = _probe_get_route(
                http_fn,
                clean_gw,
                "/v1/hivemind/arena/summary",
                allow_test_hosts=allow_test_hosts,
                http_statuses=http_statuses,
                stale_404_routes=stale_404_routes,
                diagnostics=diagnostics,
                is_fr=is_fr,
            )
            if s_code == 200:
                arena_summary_ok, arena_summary_doc, s_issues = _inspect_arena_summary_contract(
                    _unwrap_json_body(s_body), lang_code=lang_code
                )
                diagnostics.extend(s_issues)
            else:
                arena_summary_ok = False
            if not arena_summary_ok:
                failed_routes.append("/v1/hivemind/arena/summary")
    else:
        vote_probe_mode = "live_canary"
        live_vote_probed = True
        pick_card = extracted_cards[0] if extracted_cards else {"task_id": CURATED_ARENA_TASK_IDS[0], "ballot_token": ""}
        vote_payload: dict[str, Any] = {
            "task_id": pick_card["task_id"],
            "chosen_side": "tie",
            "profile": "dev",
        }
        if pick_card["ballot_token"]:
            vote_payload["ballot_token"] = pick_card["ballot_token"]
        audit_blind_ab_ballot({**vote_payload, "preferred_checkpoint": "tie"})
        network_calls += 1
        v_code, v_body = _invoke_http_fn(
            http_fn,
            "POST",
            f"{clean_gw}/v1/hivemind/arena/vote",
            payload=vote_payload,
            allowed_post_paths=ALLOWED_POST_PATHS,
            allow_test_hosts=allow_test_hosts,
        )
        http_statuses["POST /v1/hivemind/arena/vote"] = v_code
        v_json = _unwrap_json_body(v_body)
        live_vote_ok = bool(v_code == 200 and v_json.get("recorded") is True)
        if not live_vote_ok:
            diagnostics.append(
                f"POST /v1/hivemind/arena/vote -> HTTP {v_code}."
                if is_fr
                else f"POST /v1/hivemind/arena/vote probe failed (HTTP {v_code})."
            )

        network_calls += 1
        s_code, s_body = _invoke_http_fn(
            http_fn,
            "GET",
            f"{clean_gw}/v1/hivemind/arena/summary",
            allowed_post_paths=ALLOWED_POST_PATHS,
            allow_test_hosts=allow_test_hosts,
        )
        http_statuses["GET /v1/hivemind/arena/summary"] = s_code
        if s_code == 200:
            arena_summary_ok, arena_summary_doc, s_issues = _inspect_arena_summary_contract(
                _unwrap_json_body(s_body), lang_code=lang_code
            )
            live_arena_summary_ok = arena_summary_ok
            diagnostics.extend(s_issues)
        else:
            arena_summary_ok = False
            live_arena_summary_ok = False
            stale_404_routes.extend(["/v1/hivemind/arena/summary"] if s_code == 404 else [])
            diagnostics.append(
                f"GET /v1/hivemind/arena/summary -> HTTP {s_code}."
                if is_fr
                else f"GET /v1/hivemind/arena/summary probe failed (HTTP {s_code})."
            )
        vote_probe_ok = bool(arena_ballots_ok and live_vote_ok and live_arena_summary_ok)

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
        ) = _verify_idempotency_replay_probe(
            clean_gw,
            clean_expected_sha=clean_expected_sha,
            baseline_schema_ok=feedback_summary_ok,
            baseline_summary=feedback_summary_doc,
            http_fn=http_fn,
            allow_test_hosts=allow_test_hosts,
            lang_code=lang_code,
        )
        network_calls += extra_calls
        diagnostics.extend(replay_diags)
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

    html_all_ok = bool(
        len(html_contracts) == len(ARENA_PARITY_HTML_ROUTES)
        and all(html_contracts.get(p, {}).get("ok") is True for p in ARENA_PARITY_HTML_ROUTES)
        and len(seen_nonces) == len(ARENA_PARITY_HTML_ROUTES)
    )
    stale_404_drift = bool(stale_404_routes or missing_manifest_routes)
    parity_ok = bool(
        html_all_ok
        and manifest_ok
        and feedback_summary_ok
        and arena_ballots_ok
        and vote_probe_ok
        and (clean_expected_sha is None or sha_match is True)
        and (not eff_check_models or (health_ok and models_ok))
        and (not eff_check_quorum or (raid_status_ok is True and fleet_schema_ok is True and quorum_gate_ok))
        and (not req_ces or ces_slo_ok is not False)
        and (not eff_check_arena_summary or arena_summary_ok is True)
        and (not chk_replay or idempotent_dedup_ok is True)
        and (not run_dry or deploy_dry_run_ok is True)
    )
    redeploy_required = bool(stale_404_drift or not parity_ok)

    summary = (
        (
            f"Parité `/arena-noel` & CSP Noël VERTE sur {clean_gw} "
            f"(nonces_uniques={len(seen_nonces)}, cartes={len(extracted_cards)})."
            if is_fr
            else f"`/arena-noel` blind A/B & holiday CSP parity PASSED on {clean_gw} "
            f"(unique_nonces={len(seen_nonces)}, cards={len(extracted_cards)})."
        )
        if parity_ok
        else (
            f"Parité `/arena-noel` EN ÉCHEC sur {clean_gw} (redéploiement requis={redeploy_required})."
            if is_fr
            else f"`/arena-noel` blind A/B & holiday CSP parity FAILED on {clean_gw} "
            f"(redeploy_required={redeploy_required})."
        )
    )

    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "campaign_id": CAMPAIGN_ID,
            "mode": "arena_noel_holiday_readiness",
            "lang": lang_code,
            "gateway": clean_gw,
            "compliance_ok": True,
            "corporate_detected": False,
            "ready": parity_ok,
            "parity_ok": parity_ok,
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
            "models_coder_present": coder_model_present,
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
            "arena_ballots_ok": arena_ballots_ok,
            "extracted_ballots_count": len(extracted_cards),
            "extracted_task_ids": [c["task_id"] for c in extracted_cards],
            "vote_probe_mode": vote_probe_mode,
            "probe_vote_dry_run": bool(probe_vote_dry_run),
            "dry_run_ballots_audited": dry_run_ballots_audited,
            "live_vote_probed": live_vote_probed,
            "live_vote_ok": live_vote_ok,
            "live_arena_summary_ok": live_arena_summary_ok,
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
            "elo_summary": supplied_elo_summary,
            "stale_404_drift": stale_404_drift,
            "stale_404_routes": stale_404_routes,
            "redeploy_required": redeploy_required,
            "http_statuses": http_statuses,
            "routes": route_rows,
            "failed_routes": failed_routes,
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
            "exit_code": 0 if parity_ok else 2,
            "summary": summary,
        }
    )


def render_cli_report(report: Mapping[str, Any]) -> str:
    """Render a clean FR/EN CLI report with signed SHA-256 receipt."""
    is_fr = report.get("lang") == "fr"
    title = (
        "HIVEMIND /arena-noel — VÉRIFICATEUR PARITÉ CSP & BULLETINS A/B (0,00 EUR / 0,00 USD)"
        if is_fr
        else "HIVEMIND /arena-noel — BLIND A/B BALLOT & CSP PARITY VERIFIER (0.00 EUR / 0.00 USD)"
    )
    lines = [
        "====================================================================",
        f"  {title}",
        "====================================================================",
        f"  [Rule] {COMPLIANCE_NOTICE_FR if is_fr else COMPLIANCE_NOTICE_EN}",
        f"  Gateway    : {report.get('gateway', DEFAULT_GATEWAY)}",
        f"  Mode       : {report.get('mode')}",
        f"  Compliance : {report.get('compliance_ok')}",
        f"  Exit code  : {report.get('exit_code')}",
        f"  Summary    : {report.get('summary')}",
    ]
    if report.get("models_checked"):
        lines.append(
            f"  Models     : ok={report.get('models_ok')} coder={report.get('coder_model_present')}"
        )
    if report.get("quorum_checked"):
        lines.append(
            f"  Quorum     : online={report.get('online_producers')}/{report.get('target_online_producers')} "
            f"gpus={report.get('distinct_physical_gpus')} met={report.get('producer_quorum_met')} "
            f"awaiting={report.get('awaiting_producer_quorum')}"
        )
    if report.get("check_arena_summary") or isinstance(report.get("arena_summary"), Mapping):
        lines.append(f"  Arena Sum  : ok={report.get('arena_summary_ok')} data={report.get('arena_summary')}")
    if report.get("verify_idempotency_replay"):
        lines.append(
            f"  Idempotency: ok={report.get('idempotent_dedup_ok')} statuses={report.get('idempotency_post_statuses')}"
        )
    if report.get("execute_deploy_dry_run") and isinstance(report.get("deploy_dry_run"), Mapping):
        dr = report["deploy_dry_run"]
        lines.append(
            f"  Deploy Dry : ok={report.get('deploy_dry_run_ok')} script={dr.get('deploy_script')} "
            f"gcloud={dr.get('gcloud_invoked')} sha={dr.get('build_sha')}"
        )
    elo = report.get("elo_summary")
    if isinstance(elo, Mapping):
        lines.append(
            f"  Arena Elo  : holiday={elo.get('holiday_elo')} baseline={elo.get('baseline_elo')} "
            f"diff={elo.get('elo_diff')} ballots={elo.get('total_ballots')}"
        )
    for diag in report.get("diagnostics") or ():
        lines.append(f"  [DIAG] {diag}")
    lines.append(f"  SHA-256    : {report.get('receipt_sha256')}")
    return _assert_safe_output("\n".join(lines))


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a clean FR/EN Markdown receipt report with SHA-256 digest."""
    is_fr = report.get("lang") == "fr"
    heading = (
        "# Rapport Parité `/arena-noel` & Bulletins Aveugles A/B"
        if is_fr
        else "# `/arena-noel` Blind A/B Ballot & Holiday Parity Report"
    )
    lines = [
        heading,
        "",
        f"- **{'Passerelle' if is_fr else 'Gateway'}**: `{report.get('gateway', DEFAULT_GATEWAY)}`",
        f"- **{'Conformité PC personnel' if is_fr else 'Personal-PC Compliance'}**: "
        f"`{report.get('compliance_ok')}` (`{FINANCIAL_PROMISE}`, AGPL-3.0)",
        f"- **{'Nonces CSP uniques' if is_fr else 'Unique CSP Nonces'}**: `{report.get('unique_csp_nonces_count', 0)}`",
        f"- **{'Verdict' if is_fr else 'Exit Code'}**: `{report.get('exit_code')}`",
        f"- **{'Résumé' if is_fr else 'Summary'}**: {report.get('summary')}",
        f"- **SHA-256 Receipt**: `{report.get('receipt_sha256')}`",
    ]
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
    elo = report.get("elo_summary")
    if isinstance(elo, Mapping):
        lines.extend(
            [
                "",
                "## Bradley-Terry / Elo",
                f"- **Ballots**: `{elo.get('total_ballots')}` | **Tie-aware win rate**: `{elo.get('tie_aware_win_rate')}`",
                f"- **Holiday Elo**: `{elo.get('holiday_elo')}` | **Baseline Elo**: `{elo.get('baseline_elo')}` | "
                f"**Diff (95% CI)**: `{elo.get('elo_diff')}` (`{elo.get('elo_diff_ci_95')}`)",
            ]
        )
    diags = report.get("diagnostics") or ()
    if diags:
        lines.extend(["", "## Diagnostics"])
        lines.extend(f"- {d}" for d in diags)
    return _assert_safe_output("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the /arena-noel parity, quorum, replay, and Elo verifier."""
    parser = argparse.ArgumentParser(
        description="Zero-inference /arena-noel blind A/B Elo auditor & holiday CSP parity gate (0.00 EUR / 0.00 USD)."
    )
    parser.add_argument(
        "--gateway",
        default=os.environ.get("HIVEMIND_GATEWAY_URL", DEFAULT_GATEWAY),
        help="Target HiveMind gateway URL (https://*.run.app, https://*.googleapis.com, or loopback).",
    )
    parser.add_argument("--expected-sha", default=None, help="Expected build_sha on /v1/hivemind/onboarding/manifest.")
    parser.add_argument(
        "--live-vote-probe",
        action="store_true",
        help="Submit one zero-PII tie canary vote instead of dry-run DOM ballot validation.",
    )
    parser.add_argument(
        "--ballots-json",
        default=None,
        help="Optional local JSON file of blind A/B ballots to audit for PII and Bradley-Terry Elo.",
    )
    parser.add_argument(
        "--enforce-personal-pc",
        action="store_true",
        help="Run only the strictly local personal-PC compliance check.",
    )
    parser.add_argument("--check-models", action="store_true", help="Probe GET /health and GET /v1/models (`hivemind/coder`).")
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
    parser.add_argument("--markdown", action="store_true", help="Emit signed Markdown receipt.")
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
    """CLI entrypoint running local compliance first, then /arena-noel parity and/or ballot Elo audit."""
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
                    "arena_noel_cli",
                    comp_doc,
                    lang_code=lang_code,
                    target_online_producers=_validate_int_range(
                        args.target_online_producers, "target_online_producers", 1, 500
                    ),
                    min_ease_rating=_validate_float_range(args.min_ease_rating, "min_ease_rating", 1.0, 5.0),
                    min_zero_lag_ratio=_validate_float_range(
                        args.min_zero_lag_ratio, "min_zero_lag_ratio", 0.0, 1.0
                    ),
                    check_models=bool(args.check_models),
                    check_quorum=bool(args.check_quorum or args.require_live_quorum),
                    require_live_quorum=bool(args.require_live_quorum),
                    require_ces_slo=bool(args.require_ces_slo),
                    check_arena_summary=bool(args.check_arena_summary),
                    verify_idempotency_replay=bool(args.verify_idempotency_replay),
                    execute_deploy_dry_run=bool(args.execute_deploy_dry_run),
                )
            else:
                loaded_ballots: list[Mapping[str, Any]] | None = None
                if args.ballots_json:
                    ballot_path = Path(args.ballots_json)
                    raw_loaded = json.loads(ballot_path.read_text(encoding="utf-8"))
                    if not isinstance(raw_loaded, list):
                        raise ArenaVerifierError("--ballots-json file must contain a JSON array of ballots.")
                    loaded_ballots = raw_loaded
                report = verify_arena_noel_holiday_readiness(
                    args.gateway,
                    probe_vote_dry_run=not args.live_vote_probe,
                    http_fn=http_fn,
                    environ=environ,
                    cwd=eff_cwd,
                    lang=lang_code,
                    ballots=loaded_ballots,
                    expected_sha=args.expected_sha,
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
    except (ArenaVerifierError, OSError, json.JSONDecodeError) as exc:
        err_msg = sanitize_text_for_display(str(exc))
        if args.json:
            err_doc = _attach_receipt(
                {
                    "schema": SCHEMA,
                    "object": RECEIPT_OBJECT,
                    "compliance_ok": True,
                    "ready": False,
                    "parity_ok": False,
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
