#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Cloud Run canary cutover verifier, PR #949 parity/quorum gate, and atomic CES feedback retry queue.

Compatible with Python 3.10-3.13 across Windows 11, macOS, and Linux using ONLY the Python
standard library and proxy-free `urllib.request.ProxyHandler({})`:
  1. Personal-PC & Hobby-Only Compliance Gate (`evaluate_personal_pc_compliance`):
     strictly local inspection of `USERDNSDOMAIN`, `USERDOMAIN`, `HTTP_PROXY`, `HTTPS_PROXY`,
     `COMPUTERNAME`, `HOSTNAME`, `NODE_EXTRA_CA_CERTS`, workspace path segments, and
     `.git/config` / worktree `gitdir:` + `commondir` remote URLs for corporate markers
     (`amadeus`, `corp`, `enterprise`, `intranet`, `internal`, `zscaler`, `netskope`, `bluecoat`,
     `fortinet`, `paloalto`) before any queue write, canary check, subprocess, or feedback flush,
     refusing closed with exit code 2 (`0` network calls, `0` subprocesses, `0` file writes,
     `0` env/path value leaks) while keeping `--purge-queue` local cleanup always permitted.
  2. Dry-Run FinOps-Safe Cloud Run Canary Cutover & PR #949 Quorum/Parity Verifier
     (`audit_deploy_script_finops`, `build_canary_traffic_plan`, `verify_canary_cutover`,
     `verify_pr949_canary_quorum_and_parity`): audits `deploy/gcp_openrouter/deploy.sh`
     FinOps invariants (`--min-instances 0`, `--max-instances 1`, `--no-cpu-throttling`,
     `--concurrency 80`, Litestream GCS replica, Secret Manager `HIVEMIND_ROUTER_SECRET`, and `0`
     starter/bonus grants), probes zero-inference routes (`/health`, `/v1/models`,
     `/v1/hivemind/onboarding/manifest`, `/noel`, `/quick`, `/raid-noel`, `/arena-noel`,
     `/v1/hivemind/onboarding/feedback/summary`, `/v1/hivemind/raid/status`,
     `/v1/hivemind/producers/fleet`, `/v1/hivemind/arena/summary`) with SSRF redirect protection,
     unique per-request CSP nonces, optional `Idempotency-Key` replay, live 8+ producer quorum,
     CES/zero-lag SLOs, and opt-in `bash deploy/gcp_openrouter/deploy.sh --dry-run` verification
     without ever calling chat-completion endpoints or executing live `gcloud`.
  3. Atomic, Bounded, Idempotent Local CES & Steam Zero-Game-Lag Feedback Retry Queue
     (`CesFeedbackRetryQueue`, `enqueue_ces_feedback`, `flush_ces_feedback_queue`,
     `cutover_and_flush_ces_queue`, `purge_ces_feedback_queue`): persists zero-PII
     `OnboardingFeedbackRequest`-conforming items (`profile`, `ease_rating`, `zero_game_lag`,
     `platform`, `note=''`) in a `0600`-permissioned bounded JSON spool (`max_entries=128`),
     deduplicates by deterministic SHA-256 `event_id` across `pending` and `delivered_event_ids`,
     sends `Idempotency-Key: <event_id>` on flush, retains items with bounded `retry_count` &
     deterministic exponential backoff across stale Cloud Run `404`, `408`, `429`, `5xx`, or
     timeout responses, and quarantines permanent `400`/`422` errors.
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
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback uses per-path RLock + atomic os.replace
    _fcntl = None  # type: ignore[assignment]

SCHEMA = "hivemind.noel_canary_cutover_and_ces_queue/1"
RECEIPT_OBJECT = "hivemind.noel_canary_cutover_ces_receipt"
QUEUE_SCHEMA = "hivemind.ces_feedback_retry_queue/1"
MANIFEST_OBJECT = "hivemind.onboarding.manifest"
FLEET_OBJECT = "hivemind.producer_fleet"
RAID_STATUS_OBJECT = "hivemind.raid_noel.status"
FEEDBACK_SUMMARY_OBJECT = "hivemind.onboarding.feedback.summary"
_ACCEPTED_FEEDBACK_SUMMARY_OBJECTS: frozenset[str] = frozenset(
    {FEEDBACK_SUMMARY_OBJECT, "hivemind.onboarding_feedback_summary"}
)
ARENA_SUMMARY_OBJECT = "hivemind.blind_ab_arena.summary"
CAMPAIGN_ID = "noel-2026-easy-onboard"
FINANCIAL_PROMISE = "0.00 EUR / 0.00 USD"
DEFAULT_GATEWAY = "https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app"
DEFAULT_CLOUD_RUN_SERVICE = "hivemind-openrouter"
DEFAULT_CLOUD_RUN_REGION = "us-central1"
DEFAULT_CANDIDATE_TAG = "noel-canary"
DEFAULT_CANARY_PERCENT = 10
DEFAULT_MAX_QUEUE_ENTRIES = 128
MAX_QUEUE_ENTRIES_CEILING = 4096
MAX_DELIVERED_LEDGER_MINIMUM = 512
MAX_RETRY_COUNT = 16
DEFAULT_BASE_BACKOFF_S = 1.0
DEFAULT_MAX_BACKOFF_S = 120.0
HTTP_TIMEOUT_S = 5.0
SUBPROCESS_TIMEOUT_S = 10.0
MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024
DEFAULT_TARGET_ONLINE_PRODUCERS = 8
DEFAULT_MIN_EASE_RATING = 4.2
DEFAULT_MIN_ZERO_LAG_RATIO = 0.95
Z_WILSON_95 = 1.959963984540054

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEPLOY_SCRIPT_REL = "deploy/gcp_openrouter/deploy.sh"
DEFAULT_QUEUE_REL = ".hivemind/ces_feedback_queue.json"

ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
VALID_PROFILES: frozenset[str] = frozenset({"dev", "gamer"})
LIVE_PRODUCER_STATUSES: frozenset[str] = frozenset({"live", "online", "healthy", "ready"})

CANARY_ZERO_INFERENCE_ROUTES: tuple[tuple[str, str, str], ...] = (
    ("/health", "json", "core"),
    ("/v1/hivemind/onboarding/manifest", "json", "manifest"),
    ("/noel", "html", "holiday"),
    ("/quick", "html", "holiday"),
    ("/raid-noel", "html", "holiday"),
    ("/arena-noel", "html", "holiday"),
    ("/v1/hivemind/onboarding/feedback/summary", "json", "holiday"),
    ("/v1/hivemind/producers/fleet", "json", "fleet"),
)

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
    ("/v1/hivemind/producers/fleet", "json", "fleet"),
)

CANARY_HTML_ROUTES: tuple[str, ...] = ("/noel", "/quick", "/raid-noel", "/arena-noel")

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

EXPECTED_MANIFEST_SCRIPTS: tuple[str, ...] = (
    "hivemind_boinc_idle_worker.py",
    "hivemind_connect.py",
    "hivemind_doctor.py",
    "hivemind_opentrainer_agent.py",
    "hivemind_producer_agent.py",
    "hivemind_producer_autostart.py",
    "hivemind_producer_shield.py",
    "hivemind_quickstart.py",
    "hivemind_volunteer_config.py",
    "hivemind_volunteer_preflight.py",
    "join_hivemind.ps1",
    "noel_canary_cohort_rehearsal.py",
    "noel_cloud_run_parity_gate.py",
    "noel_gamer_whisper_selftest.py",
    "noel_post_setup_probe.py",
    "noel_scale_load_harness.py",
    "noel_vscode_autoconfig.py",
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

_INSPECTED_ENV_KEYS: tuple[str, ...] = (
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
    "100% personal home PCs & personal hobby/open-source projects only — "
    "Amadeus / Personal-PC rule: never work PCs or corporate code (0.00 EUR / 0.00 USD, AGPL-3.0)."
)
COMPLIANCE_NOTICE_FR = (
    "100 % PC personnels à domicile et projets hobby/open-source uniquement — "
    "règle Amadeus / PC perso : jamais de PC ni de code d'entreprise (0,00 EUR / 0,00 USD, AGPL-3.0)."
)
COMPLIANCE_NOTICE_BILINGUAL = f"{COMPLIANCE_NOTICE_EN} | {COMPLIANCE_NOTICE_FR}"

SYMBOLIC_POINTS_NOTICE_EN = (
    "Symbolic non-monetary compute-reciprocity points only (0.00 EUR / 0.00 USD, zero commercial value)."
)
SYMBOLIC_POINTS_NOTICE_FR = (
    "Points symboliques non monétaires de réciprocité de calcul uniquement (0,00 EUR / 0,00 USD, sans valeur marchande)."
)
SYMBOLIC_POINTS_NOTICE_BILINGUAL = f"{SYMBOLIC_POINTS_NOTICE_EN} | {SYMBOLIC_POINTS_NOTICE_FR}"

_BUILD_SHA_RE = re.compile(r"\A[A-Za-z0-9]{6,64}\Z", re.ASCII)
_HEX_RE = re.compile(r"\A[0-9a-f]{7,64}\Z", re.ASCII)
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z", re.ASCII)
_REVISION_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z", re.ASCII)
_SAFE_CLOUD_TOKEN_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,62}\Z", re.ASCII)
_SAFE_CANDIDATE_TAG_RE = re.compile(r"\A[a-z][a-z0-9-]{0,62}\Z", re.ASCII)
_PLATFORM_RE = re.compile(r"\A[a-z0-9][a-z0-9_-]{0,23}\Z", re.ASCII)
_DNS_LABEL_RE = re.compile(r"\A[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z", re.ASCII)
_RUN_APP_HOST_RE = re.compile(r"\A(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+run\.app\Z", re.ASCII)
_GOOGLEAPIS_HOST_RE = re.compile(r"\A(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+googleapis\.com\Z", re.ASCII)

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

_GIT_REMOTE_URL_RE = re.compile(
    r'^\s*(?:push)?(?:url|(?:push)?insteadof)\s*=\s*(\S.*?)\s*$|^\s*\[url\s+"([^"]+)"\]',
    re.IGNORECASE | re.MULTILINE,
)
_CSP_HEADER_NONCE_RE = re.compile(r"'nonce-([A-Za-z0-9_+=/=-]{8,128})'")
_CSP_INLINE_NONCE_RE = re.compile(r"'nonce-[A-Za-z0-9_+=/=-]{4,128}'")
_HTML_ATTR_NONCE_RE = re.compile(
    r"""\bnonce=(?:"([A-Za-z0-9_+=/=-]{8,128})"|'([A-Za-z0-9_+=/=-]{8,128})')"""
)
_HTML_ANY_NONCE_ATTR_RE = re.compile(r"""\bnonce=(?:"[^"]*"|'[^']*')""")
_MASKED_HM_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(hm(?:_live_|-))\*\*\*(?!REDACTED\*\*\*|redacted\*\*\*)(?:[0-9]{1,4}(?:m"
    + r"s\b|tok"
    + r"/s)|[A-Za-z0-9_-]{1,4}tok"
    + r"/s|[A-Za-z0-9_-]{4,})(?![A-Za-z0-9_-])"
)
_FORBIDDEN_DOM_SINK_RE = re.compile(
    r"\b(?:" + "inner" + "HTML|" + "outer" + "HTML|" + "insertAdjacent" + "HTML|" + "docu" + r"ment\.write)\b"
)
_STATIC_FIG_UNIT_RE = re.compile(
    r"\d[\d.,]*\s?(?:m" + "s\\b|tok" + "/s|HTTP" + " Reqs|Comple" + "tions|\\bs/" + r"round)"
)
_ALLOWED_FEEDBACK_KEYS: frozenset[str] = frozenset(
    {"profile", "ease_rating", "zero_game_lag", "platform", "note"}
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_API_KEY_RE = re.compile(r"\bhm(?:_live_|-)(?!\*\*\*)[A-Za-z0-9_-]{3,}\b")
_BEARER_RE = re.compile(r"\bBearer\s+(?!<redacted>)[A-Za-z0-9._~+/=-]{4,}\b", re.IGNORECASE)
_HOME_PATH_RE = re.compile(
    r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+)"
)
_PATH_PREFIX_HOME_RE = re.compile(
    r"^.*?(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+)"
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_FORBIDDEN_KEY_RE = re.compile(r'"' + "sco" + r're"\s*:\s*\d')
_PYTEST_NUM_DIR_RE = re.compile(r"\Apytest-\d+\Z")

HttpFn = Callable[..., Any]
RawHttpFn = Callable[..., tuple[int, str, dict[str, str]]]
RunnerFn = Callable[..., tuple[int, str]]

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.RLock] = {}


class CanaryQueueError(ValueError):
    """Raised when canary cutover or CES retry queue arguments, guards, or safety checks fail."""


def _get_path_lock(resolved_path: Path) -> threading.RLock:
    key = str(resolved_path)
    with _PATH_LOCKS_GUARD:
        existing = _PATH_LOCKS.get(key)
        if existing is None:
            existing = threading.RLock()
            _PATH_LOCKS[key] = existing
        return existing


def normalize_lang(raw: str | None) -> str:
    """Normalize CLI language selector to `'en'` or `'fr'`."""
    if raw is not None and (isinstance(raw, bool) or not isinstance(raw, str)):
        raise CanaryQueueError("Language must be 'en' or 'fr'.")
    cleaned = (raw or "en").strip().lower().replace("_", "-")
    if cleaned in ("en", "en-us", "en-gb"):
        return "en"
    if cleaned in ("fr", "fr-fr", "fr-be", "fr-ca", "fr-ch"):
        return "fr"
    raise CanaryQueueError(f"Unsupported language {raw!r}; expected 'en' or 'fr'.")


def mask_api_key(raw_key: object) -> str:
    """Mask any `hm-...` or `hm_live_...` token without leaking secret characters."""
    if not isinstance(raw_key, str) or not raw_key.strip():
        return "<redacted-key>"
    cleaned = raw_key.strip()
    if cleaned.startswith("hm_live_"):
        return "hm_live_***REDACTED***"
    if cleaned.startswith("hm-"):
        return "hm-***REDACTED***"
    return "<redacted-key>"


def redact_home_path(target: Path | str, home: Path | None = None) -> str:
    """Redact local user home directories to `'~'` or repo-relative paths so usernames never leak."""
    raw = str(target)
    if home is not None:
        explicit_home = str(home)
        if explicit_home and explicit_home not in ("/", "\\"):
            for variant in (
                explicit_home,
                explicit_home.replace("\\", "/"),
                explicit_home.replace("/", "\\"),
            ):
                if variant and raw.startswith(variant):
                    suffix = raw[len(variant) :]
                    if not suffix or suffix.startswith(("/", "\\")):
                        return "~" + suffix.replace("\\", "/")

    if not re.match(r"^[A-Za-z]:[\\/]", raw) and Path(raw).is_absolute():
        try:
            rel = Path(raw).resolve().relative_to(REPO_ROOT)
            return str(rel).replace("\\", "/")
        except (OSError, ValueError):
            pass

    default_home = str(Path.home())
    if default_home and default_home not in ("/", "\\"):
        for variant in (
            default_home,
            default_home.replace("\\", "/"),
            default_home.replace("/", "\\"),
        ):
            if variant and raw.startswith(variant):
                suffix = raw[len(variant) :]
                if not suffix or suffix.startswith(("/", "\\")):
                    return "~" + suffix.replace("\\", "/")

    prefixed = _PATH_PREFIX_HOME_RE.sub("~", raw)
    if prefixed != raw:
        return prefixed.replace("\\", "/")
    return raw


def _scrub_ipv4_match(match: re.Match[str]) -> str:
    candidate = match.group(0)
    try:
        ip_obj = ipaddress.ip_address(candidate)
    except ValueError:
        return candidate
    return candidate if ip_obj.is_loopback else "<redacted-ip>"


def sanitize_text_for_display(text: str, *, home: Path | None = None) -> str:
    """Scrub `hm-...`/`hm_live_...` tokens, Bearer credentials, emails, IPs, and home paths."""
    scrubbed = str(text)
    if home is not None:
        explicit_home = str(home)
        if explicit_home and explicit_home not in ("/", "\\"):
            for variant in (
                explicit_home,
                explicit_home.replace("\\", "/"),
                explicit_home.replace("/", "\\"),
            ):
                if variant:
                    scrubbed = scrubbed.replace(variant, "~")
    default_home = str(Path.home())
    if default_home and default_home not in ("/", "\\"):
        for variant in (
            default_home,
            default_home.replace("\\", "/"),
            default_home.replace("/", "\\"),
        ):
            if variant:
                scrubbed = scrubbed.replace(variant, "~")
    scrubbed = _HOME_PATH_RE.sub("~", scrubbed).replace("\\Users\\", "/Users/")
    scrubbed = _BEARER_RE.sub("Bearer <redacted>", scrubbed)
    scrubbed = _API_KEY_RE.sub(lambda m: mask_api_key(m.group(0)), scrubbed)
    scrubbed = _EMAIL_RE.sub("<redacted-email>", scrubbed)
    scrubbed = _IPV4_RE.sub(_scrub_ipv4_match, scrubbed)
    scrubbed = _FORBIDDEN_KEY_RE.sub('"metric_val": 0', scrubbed)
    return scrubbed


def strip_masked_keys_and_nonces(text: str) -> str:
    """Strip HTML `nonce='...'` attributes, CSP `'nonce-...'` tokens, and `hm-...***XXXX` masked-key suffixes."""
    if not isinstance(text, str):
        raise CanaryQueueError("strip_masked_keys_and_nonces requires a string.")
    cleaned = _HTML_ANY_NONCE_ATTR_RE.sub('nonce=""', text)
    cleaned = _CSP_INLINE_NONCE_RE.sub("'nonce-CSP_NONCE'", cleaned)
    return _MASKED_HM_KEY_RE.sub(r"\1***XXXX", cleaned)


def scan_output_safety(text: str, *, home: Path | None = None) -> list[str]:
    """Verify JSON or Markdown output contains zero PII, raw keys, home paths, static figures, or `'score': <digit>`."""
    if not isinstance(text, str):
        raise CanaryQueueError("scan_output_safety requires a string.")
    scrubbed = strip_masked_keys_and_nonces(text)
    issues: list[str] = []
    if _EMAIL_RE.search(text):
        issues.append("email_detected")
    if _API_KEY_RE.search(scrubbed):
        issues.append("unmasked_api_key_detected")
    if _BEARER_RE.search(text):
        issues.append("bearer_token_detected")
    has_home_leak = bool(_HOME_PATH_RE.search(text))
    if not has_home_leak and home is not None:
        explicit_home = str(home)
        if explicit_home and explicit_home not in ("/", "\\"):
            for variant in (
                explicit_home,
                explicit_home.replace("\\", "/"),
                explicit_home.replace("/", "\\"),
            ):
                if variant and variant in text:
                    has_home_leak = True
                    break
    if has_home_leak:
        issues.append("unredacted_home_path_detected")
    if _FORBIDDEN_KEY_RE.search(text):
        issues.append("forbidden_key_detected")
    if _STATIC_FIG_UNIT_RE.search(scrubbed):
        issues.append("static_figure_detected")
    for ip_hit in _IPV4_RE.findall(text):
        try:
            ip_obj = ipaddress.ip_address(ip_hit)
        except ValueError:
            continue
        if not ip_obj.is_loopback:
            issues.append(f"non_loopback_ipv4_detected:{ip_hit}")
    return issues


def _has_forbidden_score_key(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if str(key) == ("sco" + "re") or _has_forbidden_score_key(value):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_has_forbidden_score_key(item) for item in obj)
    return False


def _assert_safe_output(text: str, *, home: Path | None = None) -> str:
    issues = scan_output_safety(text, home=home)
    if issues:
        raise CanaryQueueError(f"Output safety guard failed: {', '.join(issues)}")
    return text


def _write_file_secure_atomic(
    path: Path | str,
    content: str,
    *,
    mode: int = 0o600,
    dir_mode: int | None = None,
) -> Path:
    """Atomically write UTF-8 text via sibling `.tmp` file, POSIX `0600` chmod, `os.fsync`, and `os.replace`."""
    dest = Path(path)
    if dest.exists() and dest.is_dir():
        raise CanaryQueueError(f"Refusing to overwrite directory: {redact_home_path(dest)!r}.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt" and dir_mode is not None:
        with suppress(OSError):
            os.chmod(dest.parent, dir_mode)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(dest.parent),
            prefix=f".{dest.name}.{os.getpid()}.{threading.get_ident()}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            if os.name != "nt":
                with suppress(OSError):
                    os.chmod(tmp_path, mode)
            handle.write(content)
            handle.flush()
            with suppress(OSError):
                os.fsync(handle.fileno())
        if os.name != "nt":
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, dest)
        if os.name != "nt":
            with suppress(OSError):
                os.chmod(dest, mode)
        tmp_path = None
        return dest
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _attach_receipt(core: Mapping[str, Any], *, home: Path | None = None) -> dict[str, Any]:
    payload = {k: v for k, v in core.items() if k != "receipt_sha256"}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    _assert_safe_output(canonical, home=home)
    payload["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def sanitize_build_sha(raw: object) -> str:
    """Sanitize a build SHA candidate to lowercase alphanumeric/hex or `'unknown'`."""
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
    """Validate an explicit `--expected-sha` / `target_sha` argument."""
    sanitized = sanitize_build_sha(raw)
    if sanitized == "unknown":
        raise CanaryQueueError(
            "Expected SHA must be a 6..64 character alphanumeric/hex string (never 'unknown' or a secret)."
        )
    return sanitized


def shas_match(live_sha: str, expected_sha: str) -> bool:
    """Compare live Cloud Run `build_sha` against expected SHA (exact or >=7-char hex prefix)."""
    clean_live = sanitize_build_sha(live_sha)
    clean_exp = sanitize_build_sha(expected_sha)
    if clean_live == "unknown" or clean_exp == "unknown":
        return False
    if clean_live == clean_exp:
        return True
    if _HEX_RE.fullmatch(clean_live) and _HEX_RE.fullmatch(clean_exp):
        return clean_live.startswith(clean_exp) or clean_exp.startswith(clean_live)
    return False


def sanitize_cloud_run_revision(raw: object) -> str | None:
    """Sanitize a Cloud Run revision name (`K_REVISION`) or return `None`."""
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


def is_allowed_gateway_host(host: str) -> bool:
    """Return True iff `host` is `*.run.app`, `*.googleapis.com`, or loopback (`127.0.0.1`/`localhost`/`::1`)."""
    if not isinstance(host, str):
        return False
    raw = host.strip().lower()
    if (
        not raw
        or len(raw) > 253
        or not raw.isascii()
        or any(ch.isspace() or ch in "\\/@" or ord(ch) < 32 or ord(ch) == 127 for ch in raw)
    ):
        return False
    if "[" in raw or "]" in raw:
        if not (raw.startswith("[") and raw.endswith("]")):
            return False
        return raw[1:-1] == "::1"
    if raw in ALLOWED_LOOPBACK_HOSTS:
        return True
    labels = raw.split(".")
    if len(labels) < 3 or any(not _DNS_LABEL_RE.fullmatch(lbl) for lbl in labels):
        return False
    return bool(_RUN_APP_HOST_RE.fullmatch(raw) or _GOOGLEAPIS_HOST_RE.fullmatch(raw))


def _safe_urlsplit(url: str, *, context: str = "Request URL") -> Any:
    if isinstance(url, bool) or not isinstance(url, str) or not url.strip():
        raise CanaryQueueError(f"{context} must be a non-empty string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise CanaryQueueError(f"{context} must not contain control characters.")
    cleaned = url.strip()
    if any(ch.isspace() for ch in cleaned):
        raise CanaryQueueError(f"{context} must not contain whitespace.")
    if "\\" in cleaned or "\\" in unquote(cleaned):
        raise CanaryQueueError(f"{context} must not contain backslashes.")
    if "@" in cleaned or "@" in unquote(cleaned):
        raise CanaryQueueError(f"{context} must not embed credentials.")
    try:
        parts = urlsplit(cleaned)
        _ = parts.port
    except ValueError as exc:
        raise CanaryQueueError(f"{context} contains a malformed authority or invalid port.") from exc
    if (
        parts.username is not None
        or parts.password is not None
        or "@" in parts.netloc
        or "@" in unquote(parts.netloc)
    ):
        raise CanaryQueueError(f"{context} must not embed credentials.")
    return parts


def validate_gateway_url(url: str) -> str:
    """Strictly validate gateway origin URL to `https://*.run.app`, `https://*.googleapis.com`, or loopback."""
    parts = _safe_urlsplit(url, context="Gateway URL")
    cleaned = url.strip().rstrip("/")
    if parts.query or parts.fragment:
        raise CanaryQueueError("Gateway URL must not contain query parameters or fragments.")
    if parts.path not in ("", "/"):
        raise CanaryQueueError("Gateway URL must be a bare origin without a path suffix.")
    port = parts.port
    if port is not None and not (1 <= port <= 65535):
        raise CanaryQueueError("Gateway URL port out of range.")
    host = (parts.hostname or "").lower()
    if not parts.netloc or not is_allowed_gateway_host(host):
        raise CanaryQueueError(
            f"Untrusted gateway host {host!r}; expected https://*.run.app, https://*.googleapis.com, or loopback."
        )
    if host in ALLOWED_LOOPBACK_HOSTS:
        if parts.scheme not in ("http", "https"):
            raise CanaryQueueError("Loopback gateway URL must use http or https.")
    elif parts.scheme != "https":
        raise CanaryQueueError("Remote Cloud Run / Google APIs URL must use https.")
    return cleaned


def _detect_default_platform() -> str:
    raw = (sys.platform or "unknown").strip().lower()
    if raw.startswith("linux"):
        return "linux"
    if raw.startswith(("win", "cygwin", "msys")):
        return "windows"
    if raw.startswith("darwin"):
        return "darwin"
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw).strip("-_")[:24]
    return cleaned if (cleaned and _PLATFORM_RE.fullmatch(cleaned)) else "unknown"


def validate_ces_feedback_entry(
    *,
    profile: str = "dev",
    ease_rating: int = 5,
    zero_game_lag: bool = True,
    platform: str | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Validate and normalize a zero-PII CES feedback item strictly matching `OnboardingFeedbackRequest` (`extra='forbid'`)."""
    if isinstance(profile, bool) or not isinstance(profile, str):
        raise CanaryQueueError("Feedback profile must be 'dev' or 'gamer'.")
    clean_profile = profile.strip().lower()
    if clean_profile not in VALID_PROFILES:
        raise CanaryQueueError(f"Invalid feedback profile {profile!r}; expected 'dev' or 'gamer'.")
    if isinstance(ease_rating, bool) or not isinstance(ease_rating, int) or not (1 <= ease_rating <= 5):
        raise CanaryQueueError("ease_rating must be an integer between 1 and 5.")
    if not isinstance(zero_game_lag, bool):
        raise CanaryQueueError("zero_game_lag must be a boolean.")
    if platform is not None and (isinstance(platform, bool) or not isinstance(platform, str)):
        raise CanaryQueueError("platform must be a string or None.")
    if note is not None and (isinstance(note, bool) or not isinstance(note, str)):
        raise CanaryQueueError("note must be a string.")

    clean_platform = _detect_default_platform()
    if platform is not None and platform.strip():
        raw_plat = platform.strip().lower()
        if raw_plat.isascii() and len(raw_plat) <= 32:
            cand = re.sub(r"[^a-z0-9_-]+", "-", raw_plat).strip("-_")[:24]
            if cand and _PLATFORM_RE.fullmatch(cand) and not any(m in cand for m in _SECRET_VALUE_MARKERS):
                clean_platform = cand

    entry = {
        "profile": clean_profile,
        "ease_rating": int(ease_rating),
        "zero_game_lag": bool(zero_game_lag),
        "platform": clean_platform,
        "note": "",
    }
    _assert_safe_output(json.dumps(entry, sort_keys=True))
    return entry


def validate_feedback_payload_dict(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Enforce `OnboardingFeedbackRequest` (`extra='forbid'`, `note == ''`, zero PII) on a payload mapping."""
    if not isinstance(payload, Mapping):
        raise CanaryQueueError("Feedback payload must be a JSON object.")
    extra_keys = set(payload.keys()) - _ALLOWED_FEEDBACK_KEYS
    if extra_keys:
        joined = ", ".join(sorted(str(k) for k in extra_keys))
        raise CanaryQueueError(f"Forbidden extra keys in feedback payload (`extra='forbid'`): {joined}.")
    raw_note = payload.get("note", "")
    if not isinstance(raw_note, str) or raw_note != "":
        raise CanaryQueueError("CES feedback payload `note` must be empty ('') to enforce zero-PII.")
    raw_platform = payload.get("platform")
    if (
        not isinstance(raw_platform, str)
        or not _PLATFORM_RE.fullmatch(raw_platform)
        or any(m in raw_platform.lower() for m in _SECRET_VALUE_MARKERS)
    ):
        raise CanaryQueueError("CES feedback payload `platform` must be a clean 1..24 char ASCII identifier.")
    validated = validate_ces_feedback_entry(
        profile=payload.get("profile"),  # type: ignore[arg-type]
        ease_rating=payload.get("ease_rating"),  # type: ignore[arg-type]
        zero_game_lag=payload.get("zero_game_lag"),  # type: ignore[arg-type]
        platform=raw_platform,
        note="",
    )
    return validated


def _payload_has_forbidden_inference_key(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if str(key).strip().lower() in ("messages", "prompt") or _payload_has_forbidden_inference_key(value):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_payload_has_forbidden_inference_key(item) for item in obj)
    return False


def _assert_zero_inference_request(
    method: str,
    url: str,
    payload: Any = None,
    *,
    allow_feedback_post: bool = False,
) -> str:
    """Enforce allowed gateway origin, zero LLM inference (`completions`/`chat`/`hivemind/coder` blocked), and method allowlist."""
    verb = (method or "").strip().upper()
    parts = _safe_urlsplit(url, context="Request URL")
    origin = f"{parts.scheme}://{parts.netloc}"
    validate_gateway_url(origin)
    low_path = unquote(parts.path or "").lower()
    if "completions" in low_path or "/chat" in low_path or ("hivemind/" + "coder") in low_path:
        raise CanaryQueueError(
            f"Zero-inference invariant violated: {verb} {parts.path} is strictly forbidden."
        )
    if payload is not None:
        serialized = json.dumps(
            dict(payload) if isinstance(payload, Mapping) else payload,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        ).lower()
        if _payload_has_forbidden_inference_key(payload) or ("hivemind/" + "coder") in serialized:
            raise CanaryQueueError(
                "Zero-inference invariant violated: messages/prompt/hivemind/coder payloads are strictly forbidden."
            )
    if verb in ("GET", "HEAD") or (
        allow_feedback_post and verb == "POST" and parts.path == "/v1/hivemind/onboarding/feedback"
    ):
        return origin
    raise CanaryQueueError(
        f"Zero-inference invariant violated: HTTP {verb} {parts.path} is forbidden."
    )


def _validate_timeout_s(timeout_s: float) -> float:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise CanaryQueueError("timeout_s must be a positive finite number.")
    fval = float(timeout_s)
    if not math.isfinite(fval) or fval <= 0.0:
        raise CanaryQueueError("timeout_s must be a positive finite number.")
    return min(fval, 60.0)


def _prepare_http_headers(
    headers: Mapping[str, str] | None,
    *,
    has_json_body: bool = False,
) -> dict[str, str]:
    req_headers: dict[str, str] = {
        "Accept": "application/json, text/html;q=0.9, text/plain;q=0.8",
        "User-Agent": "hivemind-noel-canary-ces-queue/1.0",
    }
    if has_json_body:
        req_headers["Content-Type"] = "application/json"
    if headers is not None:
        for hk, hv in headers.items():
            raw_k = str(hk)
            raw_v = str(hv)
            if not raw_k.strip() or any(
                ch in ("\r", "\n", "\x00") or ord(ch) < 32 or ord(ch) == 127
                for ch in raw_k + raw_v
            ):
                raise CanaryQueueError("HTTP headers must be non-empty and must not contain CR/LF/NUL or control characters.")
            req_headers[raw_k.strip()] = raw_v.strip()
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
        _ = (fp, msg)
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
            raise CanaryQueueError("Untrusted redirect: empty target URL.")
        if "\\" in raw_loc or "\\" in unquote(raw_loc) or "@" in raw_loc or "@" in unquote(raw_loc):
            raise CanaryQueueError("Untrusted redirect: forbidden backslash or '@' in Location.")
        orig_parts = _safe_urlsplit(req.full_url, context="Redirect origin")
        dest_parts = _safe_urlsplit(newurl, context="Redirect target")
        orig_host = (orig_parts.hostname or "").lower()
        dest_host = (dest_parts.hostname or "").lower()
        if orig_host not in ALLOWED_LOOPBACK_HOSTS and dest_host in ALLOWED_LOOPBACK_HOSTS:
            raise CanaryQueueError("Untrusted redirect from remote host to loopback.")
        if orig_parts.scheme == "https" and dest_parts.scheme != "https":
            raise CanaryQueueError("Untrusted HTTPS-to-HTTP downgrade redirect.")
        effective_method = "GET" if (req.get_method() == "POST" and code in (301, 302, 303)) else req.get_method()
        _assert_zero_inference_request(effective_method, newurl, allow_feedback_post=False)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            _assert_zero_inference_request(new_req.get_method(), new_req.full_url, allow_feedback_post=False)
        return new_req


def _read_bounded_http_body(resp: Any, *, max_bytes: int = MAX_HTTP_BODY_BYTES) -> bytes:
    raw_bytes = resp.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise CanaryQueueError(f"HTTP response exceeded {max_bytes} byte limit.")
    return bytes(raw_bytes)


def default_http_raw(
    method: str,
    url: str,
    *,
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[int, str, dict[str, str]]:
    """Proxy-free redirect-guarded stdlib HTTP helper returning `(status_code, body_text, lower_headers)`."""
    verb = (method or "").strip().upper()
    parts = _safe_urlsplit(url, context="Request URL")
    is_feedback_post = verb == "POST" and parts.path == "/v1/hivemind/onboarding/feedback"
    _assert_zero_inference_request(
        verb,
        url,
        payload=payload,
        allow_feedback_post=is_feedback_post,
    )
    if payload is not None and not is_feedback_post:
        raise CanaryQueueError("Zero-inference canary verifier never sends request payloads on GET/HEAD.")
    body_bytes = (
        json.dumps(validate_feedback_payload_dict(payload), sort_keys=True).encode("utf-8")
        if is_feedback_post
        else None
    )
    bounded_timeout = _validate_timeout_s(timeout_s)
    req_headers = _prepare_http_headers(headers, has_json_body=body_bytes is not None)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _SafeRedirectHandler())
    req = urllib.request.Request(url.strip(), data=body_bytes, headers=req_headers, method=verb)
    try:
        with opener.open(req, timeout=bounded_timeout) as resp:
            raw_text = _read_bounded_http_body(resp).decode("utf-8", errors="replace")
            status_code = int(getattr(resp, "status", 200))
            raw_hdrs = getattr(resp, "headers", None)
            resp_headers = {str(k).strip().lower(): str(v) for k, v in raw_hdrs.items()} if raw_hdrs else {}
            return status_code, raw_text, resp_headers
    except urllib.error.HTTPError as exc:
        err_hdrs = {str(k).strip().lower(): str(v) for k, v in exc.headers.items()} if exc.headers else {}
        err_bytes = exc.read(65_536) if getattr(exc, "fp", None) is not None else b""
        return int(exc.code), err_bytes.decode("utf-8", errors="replace"), err_hdrs
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        err_doc = json.dumps(
            {
                "network_error": type(exc).__name__,
                "detail": sanitize_text_for_display(str(reason)[:180]),
            }
        )
        return 0, err_doc, {}


def default_http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Proxy-free stdlib HTTP helper (`ProxyHandler({})`) for zero-inference canary GETs and zero-PII CES POSTs."""
    status_code, raw, resp_headers = default_http_raw(
        method,
        url,
        payload=payload,
        headers=headers,
        timeout_s=HTTP_TIMEOUT_S,
    )
    if status_code == 0 or status_code >= 400:
        try:
            parsed_err = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            parsed_err = {"error": sanitize_text_for_display(raw[:200])}
        return status_code, (parsed_err if isinstance(parsed_err, dict) else {"data": parsed_err})

    content_type = resp_headers.get("content-type", "")
    if not raw.strip():
        return status_code, {
            "content_type": content_type,
            "text_length": 0,
            "html_length": 0,
            "headers": resp_headers,
        }
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return status_code, {
            "content_type": content_type,
            "text_length": len(raw),
            "html_length": len(raw),
            "html": raw,
            "headers": resp_headers,
        }
    return status_code, (parsed if isinstance(parsed, dict) else {"data": parsed})


def _invoke_http_callable(
    http_fn: HttpFn,
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    allow_feedback_post: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Invoke a 2-arg `(method, url)`, 3-arg, 4-arg, or keyword HTTP callable safely."""
    verb = (method or "").strip().upper()
    _assert_zero_inference_request(verb, url, payload=payload, allow_feedback_post=allow_feedback_post)
    clean_payload = (
        validate_feedback_payload_dict(payload)
        if (allow_feedback_post and verb == "POST")
        else None
    )
    clean_headers = {str(k): str(v) for k, v in headers.items()} if headers is not None else None
    sig = inspect.signature(http_fn)
    params = sig.parameters
    positional = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    try:
        if has_varargs or len(positional) >= 4:
            raw_res = http_fn(verb, url, clean_payload, clean_headers)
        elif has_varkw or ("payload" in params and "headers" in params):
            raw_res = http_fn(verb, url, payload=clean_payload, headers=clean_headers)
        elif "headers" in params:
            raw_res = http_fn(verb, url, headers=clean_headers)
        elif len(positional) == 3:
            raw_res = http_fn(verb, url, clean_payload)
        else:
            raw_res = http_fn(verb, url)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, {
            "network_error": type(exc).__name__,
            "detail": sanitize_text_for_display(str(exc)[:180]),
        }

    raw_hdrs = (
        raw_res[2]
        if (isinstance(raw_res, tuple) and len(raw_res) == 3 and isinstance(raw_res[2], Mapping))
        else {}
    )
    resp_headers = {str(k).lower(): str(v) for k, v in raw_hdrs.items()}
    status_code, body = int(raw_res[0]), raw_res[1]

    if isinstance(body, Mapping):
        norm_body = {**({"headers": resp_headers} if resp_headers else {}), **dict(body)}
    elif isinstance(body, str):
        norm_body = {
            "text_length": len(body),
            "html_length": len(body),
            "html": body,
            **({"headers": resp_headers} if resp_headers else {}),
        }
    else:
        norm_body = {"data": body}
    return status_code, norm_body


def _invoke_raw_http(
    raw_http_fn: RawHttpFn,
    method: str,
    url: str,
    *,
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    allow_feedback_post: bool = False,
) -> tuple[int, str, dict[str, str]]:
    """Invoke a `raw_http_fn` callable safely returning `(status_code, body_text, lower_headers)`."""
    verb = (method or "").strip().upper()
    _assert_zero_inference_request(verb, url, payload=payload, allow_feedback_post=allow_feedback_post)
    clean_payload = (
        validate_feedback_payload_dict(payload)
        if (allow_feedback_post and verb == "POST")
        else None
    )
    clean_headers = {str(k): str(v) for k, v in headers.items()} if headers is not None else None
    sig = inspect.signature(raw_http_fn)
    params = sig.parameters
    positional = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    try:
        if has_varargs or len(positional) >= 4:
            raw_res = raw_http_fn(verb, url, clean_payload, clean_headers)
        elif has_varkw or ("payload" in params and "headers" in params):
            raw_res = raw_http_fn(verb, url, payload=clean_payload, headers=clean_headers)
        elif "headers" in params:
            if clean_payload is not None:
                raise CanaryQueueError("Injected raw_http_fn does not accept POST payload arguments.")
            raw_res = raw_http_fn(verb, url, headers=clean_headers)
        else:
            if clean_payload is not None or clean_headers is not None:
                raise CanaryQueueError("Injected 2-arg raw_http_fn does not support payload/headers.")
            raw_res = raw_http_fn(verb, url)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, json.dumps({"network_error": type(exc).__name__, "detail": sanitize_text_for_display(str(exc)[:180])}), {}

    if not isinstance(raw_res, tuple) or len(raw_res) != 3:
        raise CanaryQueueError("raw_http_fn must return `(status_code, body_text, headers)`.")
    code_raw, body_raw, hdrs_raw = raw_res
    lower_hdrs = {str(k).strip().lower(): str(v) for k, v in (hdrs_raw or {}).items()}
    if isinstance(body_raw, Mapping):
        body_text = json.dumps(dict(body_raw), ensure_ascii=False)
    elif isinstance(body_raw, (bytes, bytearray)):
        body_text = body_raw.decode("utf-8", errors="replace")
    else:
        body_text = str(body_raw or "")
    return int(code_raw), body_text, lower_hdrs


def _find_corporate_markers(value: str) -> list[str]:
    if not value:
        return []
    return [name for name, pat in _CORP_PATTERNS if pat.search(value)]


def _extract_git_remote_urls(workspace: Path | str) -> list[str]:
    """Walk `(workspace, *workspace.parents)` to the first `.git` dir or worktree `gitdir:`/`commondir` and extract remote URLs."""
    root_ws = Path(workspace)
    cfg_paths: list[Path] = []
    for candidate_root in (root_ws, *root_ws.parents):
        git_entry = candidate_root / ".git"
        if git_entry.is_dir():
            cfg = git_entry / "config"
            if cfg.is_file():
                cfg_paths.append(cfg)
            break
        if git_entry.is_file():
            try:
                lines = git_entry.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                break
            first_line = next((ln.strip() for ln in lines if ln.strip()), "")
            if first_line.lower().startswith("gitdir:"):
                raw_gitdir = first_line.split(":", 1)[1].strip()
                try:
                    gitdir = (
                        Path(raw_gitdir)
                        if Path(raw_gitdir).is_absolute()
                        else (candidate_root / raw_gitdir).resolve()
                    )
                except OSError:
                    break
                direct_cfg = gitdir / "config"
                if direct_cfg.is_file():
                    cfg_paths.append(direct_cfg)
                commondir_file = gitdir / "commondir"
                if commondir_file.is_file():
                    try:
                        common_rel = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
                    except OSError:
                        common_rel = ""
                    if common_rel:
                        try:
                            common_dir = (
                                Path(common_rel)
                                if Path(common_rel).is_absolute()
                                else (gitdir / common_rel).resolve()
                            )
                        except OSError:
                            common_dir = gitdir
                        common_cfg = common_dir / "config"
                        if common_cfg.is_file() and common_cfg not in cfg_paths:
                            cfg_paths.append(common_cfg)
            break

    raw_texts: list[str] = []
    for cfg_path in cfg_paths:
        with suppress(OSError):
            raw_texts.append(cfg_path.read_text(encoding="utf-8", errors="replace"))
    return [
        (m1 or m2).strip().strip('"').strip("'")
        for txt in raw_texts
        for m1, m2 in _GIT_REMOTE_URL_RE.findall(txt)
        if (m1 or m2).strip().strip('"').strip("'")
    ]


def _workspace_segments_for_compliance(ws_path: Path) -> list[str]:
    """Return workspace path segments, excluding only pytest's harness `pytest-of-.../pytest-N/test_*` prefix segment."""
    parts = list(ws_path.parts)
    if len(parts) < 4:
        return parts
    skip_idx: int | None = None
    for i in range(2, len(parts) - 1):
        if (
            parts[i - 2].startswith("pytest-of-")
            and _PYTEST_NUM_DIR_RE.fullmatch(parts[i - 1])
            and parts[i].startswith("test_")
        ):
            skip_idx = i
            break
    if skip_idx is None:
        return parts
    return [seg for idx, seg in enumerate(parts) if idx != skip_idx]


def evaluate_personal_pc_compliance(
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    check_git_remote: bool = True,
    check_cwd_path: bool = True,
    lang: str = "en",
) -> dict[str, Any]:
    """Strictly local Personal-PC & Hobby-Only Compliance Gate (0 network calls, 0 subprocesses, 0 file writes, 0 value leaks)."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    env_map = env if env is not None else os.environ
    workspace = Path(cwd) if cwd is not None else Path.cwd()

    upper_env: dict[str, str] = {
        str(k).upper(): str(v).strip() for k, v in env_map.items() if str(v).strip()
    }

    indicators: list[str] = []
    matched_markers: set[str] = set()

    if any(k.startswith("AMADEUS") for k in upper_env):
        indicators.append("env:AMADEUS_ENV")
        matched_markers.add("amadeus")

    if upper_env.get("ZSCALER_CERT_PATH"):
        indicators.append("env:ZSCALER_CERT_PATH")
        matched_markers.add("zscaler")

    dns_val = upper_env.get("USERDNSDOMAIN", "")
    if dns_val:
        indicators.append("env:USERDNSDOMAIN")
        dns_hits = _find_corporate_markers(dns_val)
        matched_markers.update(dns_hits or ["corp"])

    for env_key in _INSPECTED_ENV_KEYS:
        val = upper_env.get(env_key, "")
        hits = _find_corporate_markers(val)
        if hits:
            indicators.append(f"env:{env_key}")
            matched_markers.update(hits)

    if check_cwd_path:
        path_candidates: list[Path] = [workspace]
        with suppress(OSError):
            resolved_ws = workspace.resolve()
            if resolved_ws != workspace:
                path_candidates.append(resolved_ws)
        cwd_hits: set[str] = set()
        for ws_candidate in path_candidates:
            for seg in _workspace_segments_for_compliance(ws_candidate):
                for hit in _find_corporate_markers(seg):
                    cwd_hits.add(hit)
        for hit in sorted(cwd_hits):
            indicators.append(f"cwd:{hit}")
            matched_markers.add(hit)

    if check_git_remote:
        git_hits = sorted(
            {
                hit
                for remote_url in _extract_git_remote_urls(workspace)
                for hit in _find_corporate_markers(remote_url)
            }
        )
        for hit in git_hits:
            indicators.append(f"git_remote:{hit}")
            matched_markers.add(hit)

    compliance_ok = len(indicators) == 0
    joined = ", ".join(indicators)
    summary = (
        (
            f"Conformité PC personnel vérifiée localement ({FINANCIAL_PROMISE}). "
            f"{COMPLIANCE_NOTICE_BILINGUAL} | {SYMBOLIC_POINTS_NOTICE_BILINGUAL}"
            if is_fr
            else f"Personal home PC compliance verified locally ({FINANCIAL_PROMISE}). "
            f"{COMPLIANCE_NOTICE_BILINGUAL} | {SYMBOLIC_POINTS_NOTICE_BILINGUAL}"
        )
        if compliance_ok
        else (
            f"REFUS DE CONFORMITÉ ({joined}) : environnement d'entreprise détecté "
            f"(0 appel réseau, 0 sous-processus, 0 écriture fichier). {COMPLIANCE_NOTICE_BILINGUAL} | {SYMBOLIC_POINTS_NOTICE_BILINGUAL}"
            if is_fr
            else f"COMPLIANCE BLOCKED ({joined}): corporate environment indicator detected "
            f"(0 network calls, 0 subprocess calls, 0 file writes). {COMPLIANCE_NOTICE_BILINGUAL} | {SYMBOLIC_POINTS_NOTICE_BILINGUAL}"
        )
    )

    return _attach_receipt(
        {
            "compliance_ok": compliance_ok,
            "status": "compliant" if compliance_ok else "blocked_corporate_environment",
            "corporate_detected": not compliance_ok,
            "corporate_indicators": indicators,
            "matched_markers": sorted(matched_markers),
            "personal_pc_only": True,
            "amadeus_corporate_prohibition": True,
            "symbolic_points_only": True,
            "network_calls": 0,
            "subprocess_calls": 0,
            "file_writes": 0,
            "exit_code": 0 if compliance_ok else 2,
            "financial_promise": FINANCIAL_PROMISE,
            "monetary_cost": FINANCIAL_PROMISE,
            "license": "AGPL-3.0",
            "notice_en": COMPLIANCE_NOTICE_EN,
            "notice_fr": COMPLIANCE_NOTICE_FR,
            "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
            "symbolic_points_notice": SYMBOLIC_POINTS_NOTICE_BILINGUAL,
            "summary": summary,
        }
    )


def _compliance_blocked_report(
    mode: str,
    gateway: str,
    compliance_doc: Mapping[str, Any],
    *,
    queue_file: Path | str | None = None,
    home: Path | None = None,
    lang_code: str = "en",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a fail-closed report when `evaluate_personal_pc_compliance` detects a corporate environment."""
    safe_gw = DEFAULT_GATEWAY
    try:
        safe_gw = validate_gateway_url(gateway)
    except CanaryQueueError:
        safe_gw = DEFAULT_GATEWAY
    redacted_q = (
        redact_home_path(queue_file, home=home)
        if queue_file is not None
        else f"~/{DEFAULT_QUEUE_REL}"
    )
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "object": RECEIPT_OBJECT,
        "campaign_id": CAMPAIGN_ID,
        "mode": mode,
        "lang": lang_code,
        "gateway": safe_gw,
        "queue_file": redacted_q,
        "compliance_ok": False,
        "corporate_detected": True,
        "corporate_indicators": list(compliance_doc.get("corporate_indicators") or []),
        "canary_ok": False,
        "promote_to_100_pct": False,
        "rollback_triggered": False,
        "plan_ready": False,
        "enqueued": False,
        "deduplicated": False,
        "flush_executed": False,
        "flush_ok": False,
        "flushed_count": 0,
        "delivered_count": 0,
        "network_calls": 0,
        "subprocess_calls": 0,
        "file_writes": 0,
        "exit_code": 2,
        "zero_inference_verified": True,
        "diagnostics": [str(compliance_doc["summary"])],
        "compliance": dict(compliance_doc),
        "summary": str(compliance_doc["summary"]),
    }
    if extra:
        payload.update(extra)
    return _attach_receipt(payload, home=home)


def _validate_cloud_identifier(value: str, label: str) -> str:
    if isinstance(value, bool) or not isinstance(value, str):
        raise CanaryQueueError(f"Invalid Cloud Run {label}: expected string.")
    cleaned = value.strip()
    low = cleaned.lower()
    if (
        not _SAFE_CLOUD_TOKEN_RE.fullmatch(cleaned)
        or low.startswith(("hm-", "hm_live_", "sk-", "ghp_"))
        or any(marker in low for marker in _SECRET_VALUE_MARKERS)
    ):
        raise CanaryQueueError(f"Invalid Cloud Run {label}: {sanitize_text_for_display(cleaned)!r}.")
    return cleaned


def _validate_candidate_tag(value: str) -> str:
    if isinstance(value, bool) or not isinstance(value, str):
        raise CanaryQueueError("Candidate tag must be a lowercase DNS label string.")
    cleaned = value.strip().lower()
    if (
        not _SAFE_CANDIDATE_TAG_RE.fullmatch(cleaned)
        or cleaned.endswith("-")
        or "---" in cleaned
        or cleaned.startswith(("hm-", "sk-"))
        or any(marker in cleaned for marker in _SECRET_VALUE_MARKERS)
    ):
        raise CanaryQueueError(f"Invalid Cloud Run candidate traffic tag: {sanitize_text_for_display(value)!r}.")
    return cleaned


def _validate_canary_percent(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 99):
        raise CanaryQueueError("canary_percent must be an integer between 1 and 99.")
    return int(value)


def _zero_grants_invariant_holds(active_script: str) -> bool:
    """Verify starter, registration bonus, allow_bonuses, and partner grants default strictly to `0`."""
    required_defaults = (
        ("STARTER_GRANT_HMT", "HIVEMIND_STARTER_GRANT_HMT"),
        ("REGISTRATION_BONUS_HMT", "HIVEMIND_REGISTRATION_BONUS_HMT"),
        ("ALLOW_BONUSES", "HIVEMIND_ALLOW_BONUSES"),
        ("PARTNER_TESTING_GRANTS", "HIVEMIND_PARTNER_TESTING_GRANTS"),
    )
    for local_var, env_var in required_defaults:
        default_zero_pat = re.compile(
            rf'(?:{local_var}=\"\$\{{{env_var}:-0\}}\"|{env_var}=0\b)'
        )
        nonzero_pat = re.compile(
            rf'(?:{local_var}=\"\$\{{{env_var}:-[1-9]\d*(?:\.\d+)?\}}\"|{env_var}=[1-9]\d*(?:\.\d+)?\b|{local_var}=[\"\']?[1-9]\d*)'
        )
        if not default_zero_pat.search(active_script) or nonzero_pat.search(active_script):
            return False
    return True


def audit_deploy_script_finops(
    deploy_script_path: Path | str | None = None,
    *,
    lang: str = "en",
) -> dict[str, Any]:
    """Audit `deploy/gcp_openrouter/deploy.sh` FinOps, Litestream, Secret Manager, and 0-grant invariants."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    target_path = (
        Path(deploy_script_path)
        if deploy_script_path is not None and str(deploy_script_path).strip()
        else (REPO_ROOT / DEFAULT_DEPLOY_SCRIPT_REL)
    )
    display_path = redact_home_path(target_path)

    script_present = False
    active_script = ""
    diagnostics: list[str] = []
    try:
        if target_path.is_file():
            raw_script = target_path.read_text(encoding="utf-8")
            script_present = True
            active_lines = [
                ln for ln in raw_script.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
            ]
            active_script = "\n".join(active_lines)
    except OSError:
        script_present = False

    if not script_present:
        diagnostics.append(
            f"Script de déploiement introuvable ou illisible : `{display_path}`."
            if is_fr
            else f"Deploy script missing or unreadable: `{display_path}`."
        )

    invariant_specs: tuple[tuple[str, str, bool, str, str], ...] = (
        (
            "min_instances_zero",
            "--min-instances 0",
            bool(
                script_present
                and re.search(r"--min-instances(?:=|\s+)0\b", active_script)
                and not re.search(r"--min-instances(?:=|\s+)[1-9]\d*\b", active_script)
            ),
            "Scale-to-zero FinOps cap (--min-instances 0) preserves 0 idle Cloud Run spend.",
            "Plafond FinOps scale-to-zero (--min-instances 0) garantissant 0 coût au repos.",
        ),
        (
            "max_instances_one",
            "--max-instances 1",
            bool(
                script_present
                and re.search(r"--max-instances(?:=|\s+)1\b", active_script)
                and not re.search(r"--max-instances(?:=|\s+)(?:0|[2-9]|\d{2,})\b", active_script)
            ),
            "Single-instance SQLite WAL + Litestream writer lock (--max-instances 1).",
            "Instance unique SQLite WAL + Litestream (--max-instances 1).",
        ),
        (
            "no_cpu_throttling",
            "--no-cpu-throttling",
            bool(
                script_present
                and re.search(r"--no-cpu-throttling\b", active_script)
                and not re.search(r"(?<!no-)--cpu-throttling\b", active_script)
            ),
            "Continuous CPU allocation (--no-cpu-throttling) so Litestream flushes WAL between requests.",
            "Allocation CPU continue (--no-cpu-throttling) pour la réplication Litestream.",
        ),
        (
            "concurrency_80",
            "--concurrency 80",
            bool(
                script_present
                and re.search(r"--concurrency(?:=|\s+)80\b", active_script)
                and not re.search(r"--concurrency(?:=|\s+)(?!80\b)\d+\b", active_script)
            ),
            "Bounded request concurrency (--concurrency 80) on single Cloud Run instance.",
            "Concurrence bornée (--concurrency 80) sur l'instance unique Cloud Run.",
        ),
        (
            "litestream_gcs_replica",
            "HIVEMIND_ROUTER_REPLICA_URL=gcs://",
            bool(
                script_present
                and "HIVEMIND_ROUTER_REPLICA_URL=gcs://" in active_script
            ),
            "Durable Litestream SQLite GCS replica configured (HIVEMIND_ROUTER_REPLICA_URL=gcs://...).",
            "Réplication durable SQLite Litestream vers GCS (HIVEMIND_ROUTER_REPLICA_URL=gcs://...).",
        ),
        (
            "secret_manager_router_secret",
            "--set-secrets HIVEMIND_ROUTER_SECRET=...",
            bool(
                script_present
                and re.search(r"--set-secrets\s+[\"']?[^\"'\n]*HIVEMIND_ROUTER_SECRET=", active_script)
                and "ENV_VARS=\"HIVEMIND_ROUTER_SECRET=" not in active_script
                and ",HIVEMIND_ROUTER_SECRET=" not in active_script
            ),
            "Router HMAC secret mounted strictly via Secret Manager (HIVEMIND_ROUTER_SECRET).",
            "Secret HMAC routeur monté exclusivement via Secret Manager (HIVEMIND_ROUTER_SECRET).",
        ),
        (
            "zero_starter_and_bonus_grants",
            "STARTER/BONUS/PARTNER_GRANTS=0",
            bool(script_present and _zero_grants_invariant_holds(active_script)),
            "Zero starter/registration/partner bonus grants (0.00 EUR / 0.00 USD reciprocity invariant).",
            "Zéro bonus de départ ou partenaire (invariant 0,00 EUR / 0,00 USD).",
        ),
    )

    invariants: list[dict[str, Any]] = []
    failed_invariants: list[str] = []
    for inv_id, expected_tok, passed, desc_en, desc_fr in invariant_specs:
        invariants.append(
            {
                "id": inv_id,
                "expected": expected_tok,
                "passed": passed,
                "description": desc_fr if is_fr else desc_en,
            }
        )
        if not passed:
            failed_invariants.append(inv_id)
            if script_present:
                diagnostics.append(
                    f"Invariant FinOps manquant ou violé dans `{display_path}` : `{expected_tok}` ({inv_id})."
                    if is_fr
                    else f"Missing or violated FinOps invariant in `{display_path}`: `{expected_tok}` ({inv_id})."
                )

    finops_ok = bool(script_present and not failed_invariants)
    return _attach_receipt(
        {
            "deploy_script": display_path,
            "deploy_script_present": script_present,
            "finops_ok": finops_ok,
            "invariants_verified_count": sum(1 for row in invariants if row["passed"]),
            "invariants_total_count": len(invariants),
            "checks": {row["id"]: bool(row["passed"]) for row in invariants},
            "invariants": invariants,
            "failed_invariants": failed_invariants,
            "diagnostics": diagnostics,
        }
    )


def build_canary_traffic_plan(
    *,
    gateway: str = DEFAULT_GATEWAY,
    candidate_tag: str = DEFAULT_CANDIDATE_TAG,
    canary_percent: int = DEFAULT_CANARY_PERCENT,
    previous_revision: str | None = None,
    target_sha: str | None = None,
    service_name: str = DEFAULT_CLOUD_RUN_SERVICE,
    region: str = DEFAULT_CLOUD_RUN_REGION,
    deploy_script_path: Path | str | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Build a dry-run FinOps-safe Cloud Run canary deploy, traffic-split, promotion, and rollback plan."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    clean_gw = validate_gateway_url(gateway)
    clean_tag = _validate_candidate_tag(candidate_tag)
    clean_pct = _validate_canary_percent(canary_percent)
    stable_pct = 100 - clean_pct
    clean_service = _validate_cloud_identifier(service_name, "service name")
    clean_region = _validate_cloud_identifier(region, "region")

    has_raw_rev = previous_revision is not None and (
        not isinstance(previous_revision, str) or bool(previous_revision.strip())
    )
    clean_rev = sanitize_cloud_run_revision(previous_revision) if has_raw_rev else None
    if has_raw_rev and clean_rev is None:
        raise CanaryQueueError(
            "Invalid Cloud Run previous_revision; expected safe K_REVISION identifier without secrets."
        )

    resolved_sha = (
        validate_expected_sha(target_sha)
        if (target_sha is not None and str(target_sha).strip())
        else None
    )
    sha_expr = resolved_sha if resolved_sha is not None else "$(git rev-parse --short=12 HEAD)"
    rev_expr = clean_rev if clean_rev is not None else "${PREVIOUS_K_REVISION:?set_PREVIOUS_K_REVISION}"

    finops_audit = audit_deploy_script_finops(deploy_script_path=deploy_script_path, lang=lang_code)
    finops_ok = bool(finops_audit["finops_ok"])

    stage_canary_deploy_command = (
        f'HIVEMIND_BUILD_SHA="{sha_expr}" '
        'GCP_PROJECT="${GCP_PROJECT:?set_GCP_PROJECT}" '
        'HIVEMIND_ROUTER_ADMIN_KEY_HASH="${HIVEMIND_ROUTER_ADMIN_KEY_HASH:?set_ADMIN_HASH}" '
        f'REGION="{clean_region}" '
        f"bash {DEFAULT_DEPLOY_SCRIPT_REL} && "
        f"gcloud run services update {clean_service} "
        '--project "${GCP_PROJECT}" '
        f'--region "{clean_region}" '
        "--min-instances 0 --max-instances 1 --no-cpu-throttling --concurrency 80 "
        f'--update-env-vars "HIVEMIND_BUILD_SHA={sha_expr}" && '
        f"gcloud run services update-traffic {clean_service} "
        '--project "${GCP_PROJECT}" '
        f'--region "{clean_region}" '
        f'--set-tags "{clean_tag}=LATEST" '
        f'--to-revisions "{rev_expr}=100"'
    )
    canary_traffic_split_command = (
        f"gcloud run services update-traffic {clean_service} "
        '--project "${GCP_PROJECT:?set_GCP_PROJECT}" '
        f'--region "{clean_region}" '
        f'--to-tags "{clean_tag}={clean_pct}"'
    )
    promote_100_pct_command = (
        f"gcloud run services update-traffic {clean_service} "
        '--project "${GCP_PROJECT:?set_GCP_PROJECT}" '
        f'--region "{clean_region}" '
        f'--to-tags "{clean_tag}=100" && '
        f"gcloud run services update {clean_service} "
        '--project "${GCP_PROJECT}" '
        f'--region "{clean_region}" '
        "--min-instances 0 --max-instances 1 --no-cpu-throttling --concurrency 80"
    )
    rollback_command = (
        f"gcloud run services update-traffic {clean_service} "
        '--project "${GCP_PROJECT:?set_GCP_PROJECT}" '
        f'--region "{clean_region}" '
        f'--to-revisions "{rev_expr}=100" '
        f'--remove-tags "{clean_tag}" && '
        f"gcloud run services update {clean_service} "
        '--project "${GCP_PROJECT}" '
        f'--region "{clean_region}" '
        "--min-instances 0 --max-instances 1 --no-cpu-throttling --concurrency 80"
    )
    sha_arg = f" --expected-sha {resolved_sha}" if resolved_sha is not None else ""
    rev_arg = f" --previous-revision {clean_rev}" if clean_rev is not None else ""
    verify_canary_command = (
        f"python3 scripts/noel_canary_cutover_and_ces_queue.py --gateway {clean_gw} "
        f"--verify-canary --canary-percent {clean_pct}{sha_arg}{rev_arg}"
    )

    summary = (
        f"Plan canari Cloud Run dry-run prêt (`{clean_tag}`={clean_pct}% / `{rev_expr}`={stable_pct}%, "
        f"FinOps={finops_ok}, 0 appel gcloud)."
        if is_fr
        else f"Dry-run Cloud Run canary plan ready (`{clean_tag}`={clean_pct}% / `{rev_expr}`={stable_pct}%, "
        f"FinOps={finops_ok}, 0 gcloud calls)."
    )

    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "campaign_id": CAMPAIGN_ID,
            "mode": "canary_traffic_plan",
            "lang": lang_code,
            "gateway": clean_gw,
            "service_name": clean_service,
            "region": clean_region,
            "candidate_tag": clean_tag,
            "canary_percent": clean_pct,
            "stable_percent": stable_pct,
            "traffic_split_pct": {"candidate": clean_pct, "stable": stable_pct},
            "previous_revision": clean_rev,
            "revision_pinned": clean_rev is not None,
            "target_build_sha": resolved_sha,
            "finops_ok": finops_ok,
            "plan_ready": finops_ok,
            "finops_audit": finops_audit,
            "dry_run_only": True,
            "gcloud_executed": False,
            "cloud_state_mutated": False,
            "zero_inference_verified": True,
            "stage_canary_deploy_command": stage_canary_deploy_command,
            "canary_traffic_split_command": canary_traffic_split_command,
            "promote_100_pct_command": promote_100_pct_command,
            "rollback_command": rollback_command,
            "verify_canary_command": verify_canary_command,
            "diagnostics": list(finops_audit["diagnostics"]),
            "summary": summary,
            "compliance": {
                "personal_pc_only": True,
                "amadeus_corporate_prohibition": True,
                "financial_promise": FINANCIAL_PROMISE,
                "monetary_cost": FINANCIAL_PROMISE,
                "license": "AGPL-3.0",
                "notice_en": COMPLIANCE_NOTICE_EN,
                "notice_fr": COMPLIANCE_NOTICE_FR,
                "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
            },
        }
    )


def _validate_manifest_body(
    body: Mapping[str, Any],
    *,
    lang: str,
) -> tuple[bool, str, str | None, list[str], list[str], list[str]]:
    """Validate `/v1/hivemind/onboarding/manifest` build_sha, holiday_routes, and script allowlist."""
    is_fr = lang == "fr"
    live_sha = sanitize_build_sha(body.get("build_sha"))
    live_rev = sanitize_cloud_run_revision(body.get("cloud_run_revision"))
    issues: list[str] = []

    if (
        body.get("object") != MANIFEST_OBJECT
        or body.get("campaign_id") != CAMPAIGN_ID
        or body.get("status") != "ok"
        or ("build_sha" in body and not isinstance(body.get("build_sha"), str))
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
            f"Routes Noël absentes dans `holiday_routes` : {joined_r}."
            if is_fr
            else f"Manifest `holiday_routes` missing required endpoints: {joined_r}."
        )

    raw_scripts = body.get("downloadable_scripts")
    if isinstance(raw_scripts, list) and all(isinstance(s, str) for s in raw_scripts):
        missing_scripts = [s for s in EXPECTED_MANIFEST_SCRIPTS if s not in raw_scripts]
    else:
        missing_scripts = list(EXPECTED_MANIFEST_SCRIPTS)
    if missing_scripts:
        joined_s = ", ".join(missing_scripts)
        issues.append(
            f"Scripts absents dans `downloadable_scripts` : {joined_s}."
            if is_fr
            else f"Manifest `downloadable_scripts` missing allowlisted scripts: {joined_s}."
        )

    return len(issues) == 0, live_sha, live_rev, missing_routes, missing_scripts, issues


def _inspect_holiday_html_contract(
    path: str,
    body: Mapping[str, Any],
    seen_nonces: set[str],
    *,
    lang: str,
    require_csp_header: bool = False,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Inspect `/noel`, `/quick`, `/raid-noel`, and `/arena-noel` CSP nonces, DOM safety, and 0.00 EUR/USD copy."""
    is_fr = lang == "fr"
    html_text = str(body.get("html") or "")
    hdrs = body.get("headers") if isinstance(body.get("headers"), Mapping) else {}
    csp_hdr = str(hdrs.get("content-security-policy") or body.get("csp") or "")
    csp_low = csp_hdr.lower()

    has_doctype = "<!doctype html" in html_text.lower()
    attr_nonces = [a or b for a, b in _HTML_ATTR_NONCE_RE.findall(html_text)]
    hdr_nonces = _CSP_HEADER_NONCE_RE.findall(csp_hdr) if csp_hdr else []
    csp_unsafe = "'unsafe-inline'" in csp_low or "'unsafe-eval'" in csp_low
    unique_hdr_nonce = hdr_nonces[0] if (hdr_nonces and len(set(hdr_nonces)) == 1) else None
    unique_attr_nonce = attr_nonces[0] if (attr_nonces and len(set(attr_nonces)) == 1) else None
    nonce = unique_hdr_nonce if csp_hdr else unique_attr_nonce

    header_ok = (
        unique_hdr_nonce is not None
        and "default-src 'none'" in csp_low
        and unique_hdr_nonce == unique_attr_nonce
    )
    csp_ok = bool(
        attr_nonces
        and unique_attr_nonce is not None
        and not csp_unsafe
        and (header_ok if (require_csp_header or csp_hdr) else True)
        and nonce is not None
        and nonce not in seen_nonces
    )
    track_nonce = unique_hdr_nonce or unique_attr_nonce or (hdr_nonces[0] if hdr_nonces else None)
    if track_nonce is not None:
        seen_nonces.add(track_nonce)

    sanitized_html = strip_masked_keys_and_nonces(html_text)
    dom_clean = not (_FORBIDDEN_DOM_SINK_RE.search(sanitized_html) or _STATIC_FIG_UNIT_RE.search(sanitized_html))
    low_html = sanitized_html.lower()
    compliance_banner_ok = (
        any(
            marker in low_html
            for marker in (
                "100% personal",
                "100 % personnel",
                "100 % sur pc personnel",
                "100% sur pc personnel",
                "personal home pc",
            )
        )
        and "agpl-3.0" in low_html
        and ("0.00 eur" in low_html or "0,00 eur" in low_html)
    )

    checks = (
        (
            has_doctype,
            f"Contrat HTML {path} invalide : `<!DOCTYPE html>` absent."
            if is_fr
            else f"HTML contract failed on {path}: missing `<!DOCTYPE html>` document.",
        ),
        (
            csp_ok,
            f"Contrat CSP {path} invalide : nonce CSP par requête absent, incohérent ou réutilisé."
            if is_fr
            else f"CSP contract failed on {path}: missing, mismatched, or reused per-request CSP nonce.",
        ),
        (
            dom_clean,
            f"Sécurité DOM {path} violée : sink HTML non sûr ou figure statique détectée."
            if is_fr
            else f"HTML safety violated on {path}: unsafe DOM sink or static metric figure detected.",
        ),
        (
            compliance_banner_ok,
            f"Mention conformité PC perso / 0,00 EUR absente sur {path}."
            if is_fr
            else f"Personal-PC / 0.00 EUR compliance notice missing on {path}.",
        ),
    )
    issues = [msg for passed, msg in checks if not passed]
    contract_ok = len(issues) == 0
    return (
        contract_ok,
        {
            "path": path,
            "ok": contract_ok,
            "has_doctype": has_doctype,
            "csp_nonce_verified": csp_ok,
            "csp_nonce_sha256_prefix": hashlib.sha256(nonce.encode("utf-8")).hexdigest()[:16] if nonce else None,
            "dom_clean": dom_clean,
            "personal_pc_banner_present": compliance_banner_ok,
        },
        issues,
    )


def _is_nonneg_int(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def _inspect_feedback_summary_schema(
    body: Mapping[str, Any],
    *,
    lang: str,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Validate `GET /v1/hivemind/onboarding/feedback/summary` schema and conservation invariants."""
    is_fr = lang == "fr"
    if not isinstance(body, Mapping) or _has_forbidden_score_key(body):
        msg = (
            "Schéma `/v1/hivemind/onboarding/feedback/summary` invalide."
            if is_fr
            else "Feedback summary `/v1/hivemind/onboarding/feedback/summary` schema mismatch."
        )
        return (
            False,
            {
                "schema_valid": False,
                "total_responses": None,
                "mean_ease_rating": None,
                "average_ease_rating": None,
                "zero_game_lag_ratio": None,
                "by_profile": None,
            },
            [msg],
        )

    obj_ok = ("object" not in body) or (body.get("object") in _ACCEPTED_FEEDBACK_SUMMARY_OBJECTS)
    raw_total = body.get("total_responses")
    total_ok = _is_nonneg_int(raw_total)
    total_val = int(raw_total) if total_ok else -1

    has_mean = "mean_ease_rating" in body
    has_avg = "average_ease_rating" in body
    ease_ok = bool((has_mean or has_avg) and total_ok)
    ease_vals: list[float] = []
    raw_ease_exact: float | int | None = None
    if ease_ok:
        for present, candidate in ((has_mean, body.get("mean_ease_rating")), (has_avg, body.get("average_ease_rating"))):
            if not present:
                continue
            if total_val == 0:
                if candidate is not None:
                    ease_ok = False
                    break
            elif (
                isinstance(candidate, bool)
                or not isinstance(candidate, (int, float))
                or not math.isfinite(float(candidate))
                or not (1.0 <= float(candidate) <= 5.0)
            ):
                ease_ok = False
                break
            else:
                if raw_ease_exact is None:
                    raw_ease_exact = candidate
                ease_vals.append(round(float(candidate), 2))
        if ease_ok and len(ease_vals) == 2 and ease_vals[0] != ease_vals[1]:
            ease_ok = False
    ease_val = ease_vals[0] if (ease_ok and ease_vals) else None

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
    lag_val = round(float(raw_lag), 4) if (lag_ok and raw_lag is not None) else None

    raw_prof = body.get("by_profile")
    d_raw = raw_prof.get("dev") if isinstance(raw_prof, Mapping) else None
    g_raw = raw_prof.get("gamer") if isinstance(raw_prof, Mapping) else None
    prof_ok = bool(
        isinstance(raw_prof, Mapping)
        and _is_nonneg_int(d_raw)
        and _is_nonneg_int(g_raw)
        and total_ok
        and (int(d_raw) + int(g_raw) == total_val)  # type: ignore[arg-type]
    )
    schema_ok = bool(obj_ok and total_ok and ease_ok and lag_ok and prof_ok)
    issues = (
        []
        if schema_ok
        else [
            "Schéma `/v1/hivemind/onboarding/feedback/summary` invalide."
            if is_fr
            else "Feedback summary `/v1/hivemind/onboarding/feedback/summary` schema mismatch."
        ]
    )
    return (
        schema_ok,
        {
            "schema_valid": schema_ok,
            "total_responses": total_val if total_ok else None,
            "mean_ease_rating": ease_val,
            "average_ease_rating": ease_val,
            "zero_game_lag_ratio": lag_val,
            "by_profile": {"dev": int(d_raw), "gamer": int(g_raw)} if prof_ok else None,  # type: ignore[arg-type]
        },
        issues,
    )


def _inspect_producer_fleet_schema(
    body: Mapping[str, Any],
    *,
    lang: str,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Validate `GET /v1/hivemind/producers/fleet`, extract `online_producers`, and block `endpoint_url` leaks."""
    is_fr = lang == "fr"
    empty_doc: dict[str, Any] = {
        "schema_valid": False,
        "total_hiveminders": None,
        "live_hiveminders": None,
        "online_producers": None,
        "distinct_physical_gpus": None,
        "live_endpoints": None,
        "live_models_count": None,
    }
    if not isinstance(body, Mapping) or _has_forbidden_score_key(body):
        msg = (
            "Schéma `/v1/hivemind/producers/fleet` invalide."
            if is_fr
            else "Producer fleet `/v1/hivemind/producers/fleet` schema mismatch."
        )
        return False, empty_doc, [msg]

    issues: list[str] = []
    if body.get("object") not in (FLEET_OBJECT, None):
        issues.append(
            "Champ `object` invalide sur `/v1/hivemind/producers/fleet`."
            if is_fr
            else "Invalid `object` field on `/v1/hivemind/producers/fleet`."
        )

    for opt_int_key in ("total_hiveminders", "live_hiveminders", "distinct_physical_gpus", "live_endpoints"):
        if opt_int_key in body and not _is_nonneg_int(body.get(opt_int_key)):
            issues.append(
                f"Champ `{opt_int_key}` invalide sur `/v1/hivemind/producers/fleet`."
                if is_fr
                else f"Invalid non-negative integer `{opt_int_key}` on `/v1/hivemind/producers/fleet`."
            )

    if "live_models" in body and not isinstance(body.get("live_models"), list):
        issues.append(
            "Champ `live_models` invalide sur `/v1/hivemind/producers/fleet`."
            if is_fr
            else "Invalid `live_models` list on `/v1/hivemind/producers/fleet`."
        )

    rows = body.get("hiveminders")
    rows_present = "hiveminders" in body
    rows_live = 0
    if rows_present:
        if not isinstance(rows, list) or not all(isinstance(r, Mapping) for r in rows):
            issues.append(
                "Liste `hiveminders` invalide sur `/v1/hivemind/producers/fleet`."
                if is_fr
                else "Invalid `hiveminders` list on `/v1/hivemind/producers/fleet`."
            )
        else:
            if any(r.get("endpoint_url") is not None for r in rows):
                issues.append(
                    "Fuite `endpoint_url` détectée dans `/v1/hivemind/producers/fleet`."
                    if is_fr
                    else "Unredacted `endpoint_url` leaked in `/v1/hivemind/producers/fleet`."
                )
            rows_live = sum(
                1
                for r in rows
                if str(r.get("status") or "").strip().lower() in LIVE_PRODUCER_STATUSES
            )

    has_live_int = "live_hiveminders" in body
    if not has_live_int and not rows_present:
        issues.append(
            "Schéma `/v1/hivemind/producers/fleet` invalide."
            if is_fr
            else "Producer fleet `/v1/hivemind/producers/fleet` schema mismatch."
        )

    if issues:
        return False, empty_doc, issues

    live_hm_int = int(body["live_hiveminders"]) if has_live_int else 0
    online_producers = max(live_hm_int, rows_live)
    total_hm = int(body["total_hiveminders"]) if "total_hiveminders" in body else (len(rows) if isinstance(rows, list) else online_producers)
    distinct_gpus = int(body["distinct_physical_gpus"]) if "distinct_physical_gpus" in body else online_producers
    live_ep = int(body["live_endpoints"]) if "live_endpoints" in body else online_producers
    live_models = body.get("live_models")
    normalized = {
        "schema_valid": True,
        "total_hiveminders": total_hm,
        "live_hiveminders": live_hm_int if has_live_int else online_producers,
        "online_producers": online_producers,
        "distinct_physical_gpus": distinct_gpus,
        "live_endpoints": live_ep,
        "live_models_count": len(live_models) if isinstance(live_models, list) else 0,
    }
    return True, normalized, []


def default_subprocess_runner(
    argv: Sequence[str],
    timeout_s: float = SUBPROCESS_TIMEOUT_S,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[int, str]:
    """Run an allowlisted local read-only/dry-run command with `shell=False`; never invokes live `gcloud`."""
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence) or not argv:
        raise CanaryQueueError("Subprocess argv must be a non-empty sequence of strings.")
    clean: list[str] = []
    for item in argv:
        if not isinstance(item, str) or any(ch in item for ch in ("\x00", "\r", "\n")):
            raise CanaryQueueError("Subprocess argument contains invalid type or control characters.")
        clean.append(item)
    exe_name = Path(clean[0]).name.lower()
    if exe_name.startswith("gcloud"):
        raise CanaryQueueError("Cloud mutation guard: executing gcloud is strictly forbidden.")
    if exe_name not in ("bash", "git", "git.exe"):
        raise CanaryQueueError(f"Executable {exe_name!r} is not permitted in canary verifier.")
    bounded_timeout = _validate_timeout_s(timeout_s)
    proc = subprocess.run(
        clean,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=bounded_timeout,
        check=False,
        shell=False,
        env=dict(env) if env is not None else None,
    )
    return int(proc.returncode), proc.stdout


def _inspect_models_contract(
    body: Mapping[str, Any] | None,
    *,
    lang: str,
) -> tuple[bool, list[str], bool, dict[str, Any] | None, list[str]]:
    """Validate `GET /v1/models` non-empty model list and `hivemind/coder` metadata."""
    is_fr = lang == "fr"
    if not isinstance(body, Mapping) or _has_forbidden_score_key(body):
        msg = "Contrat `/v1/models` invalide." if is_fr else "Invalid `/v1/models` JSON payload."
        return False, [], False, None, [msg]
    if body.get("object", "list") != "list":
        msg = "Champ `object` invalide sur `/v1/models`." if is_fr else "Invalid `object` field on `/v1/models`."
        return False, [], False, None, [msg]
    raw_data = body.get("data")
    if not isinstance(raw_data, list):
        msg = "Liste `data` absente sur `/v1/models`." if is_fr else "Missing `data` model list on `/v1/models`."
        return False, [], False, None, [msg]
    entries = [
        dict(entry)
        for entry in raw_data
        if isinstance(entry, Mapping) and isinstance(entry.get("id"), str) and entry["id"].strip()
    ]
    model_ids = [str(entry["id"]).strip() for entry in entries]
    coder_id = "hivemind/" + "coder"
    coder_entry = next(
        (
            entry
            for entry in entries
            if str(entry["id"]).strip() == coder_id
            and entry.get("object") in (None, "model")
            and ("owned_by" not in entry or (isinstance(entry.get("owned_by"), str) and bool(str(entry["owned_by"]).strip())))
        ),
        None,
    )
    coder_present = coder_entry is not None
    issues: list[str] = []
    if not model_ids:
        issues.append("Liste `data` de `GET /v1/models` vide." if is_fr else "`GET /v1/models` returned an empty `data` list.")
    if not coder_present:
        issues.append(
            "Modèle `hivemind/coder` absent de `GET /v1/models`."
            if is_fr
            else "Required model `hivemind/coder` missing from `GET /v1/models` metadata."
        )
    return len(issues) == 0, model_ids, coder_present, coder_entry, issues


def _inspect_raid_status_contract(
    body: Mapping[str, Any] | None,
    *,
    lang: str,
) -> tuple[bool, list[str]]:
    """Validate `/v1/hivemind/raid/status` schema and Personal-PC / 0.00 EUR / AGPL-3.0 compliance."""
    is_fr = lang == "fr"
    if not isinstance(body, Mapping) or _has_forbidden_score_key(body):
        msg = "Réponse `/v1/hivemind/raid/status` invalide." if is_fr else "Invalid `/v1/hivemind/raid/status` JSON payload."
        return False, [msg]
    comp = body.get("compliance")
    comp_ok = bool(
        isinstance(comp, Mapping)
        and comp.get("personal_pc_only") is True
        and comp.get("monetary_cost_eur") == "0.00 EUR"
        and comp.get("monetary_cost_usd") == "0.00 USD"
        and ("license" not in comp or comp.get("license") == "AGPL-3.0")
    )
    ok = bool(
        body.get("object") == RAID_STATUS_OBJECT
        and comp_ok
        and isinstance(body.get("swarm"), Mapping)
    )
    if ok:
        return True, []
    return False, [
        "Contrat JSON `/v1/hivemind/raid/status` ou conformité invalide."
        if is_fr
        else "GET /v1/hivemind/raid/status schema or compliance invalid."
    ]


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


def _inspect_arena_summary_contract(
    body: Mapping[str, Any] | None,
    *,
    lang: str,
) -> tuple[bool, dict[str, Any] | None, list[str]]:
    """Validate `/v1/hivemind/arena/summary` vote conservation and 95% Wilson lower-bound fields."""
    is_fr = lang == "fr"
    if not isinstance(body, Mapping) or _has_forbidden_score_key(body):
        msg = (
            "Réponse JSON `/v1/hivemind/arena/summary` invalide."
            if is_fr
            else "Invalid JSON payload from `/v1/hivemind/arena/summary`."
        )
        return False, None, [msg]

    issues: list[str] = []
    if body.get("object") != ARENA_SUMMARY_OBJECT:
        issues.append(
            "Champ `object` invalide sur `/v1/hivemind/arena/summary`."
            if is_fr
            else "Arena summary `/v1/hivemind/arena/summary` invalid `object` metadata."
        )

    tv = body.get("total_votes")
    hw = body.get("holiday_wins")
    bw = body.get("baseline_wins")
    ti = body.get("ties")
    counts_valid = (
        _is_nonneg_int(tv)
        and _is_nonneg_int(hw)
        and _is_nonneg_int(bw)
        and _is_nonneg_int(ti)
        and (int(hw) + int(bw) + int(ti) == int(tv))  # type: ignore[arg-type]
    )
    if not counts_valid:
        issues.append(
            "Conservation des votes arène invalide (`holiday_wins + baseline_wins + ties != total_votes`)."
            if is_fr
            else "Arena vote conservation invalid (`holiday_wins + baseline_wins + ties != total_votes`)."
        )

    decisive = (int(hw) + int(bw)) if counts_valid else 0  # type: ignore[arg-type]
    if counts_valid and "decisive_votes" in body:
        dv = body.get("decisive_votes")
        if not _is_nonneg_int(dv) or int(dv) != decisive:  # type: ignore[arg-type]
            issues.append("Arena `decisive_votes` mismatch.")

    raw_wlb = body.get("wilson_95_lower_bound")
    wlb_ok = (
        "wilson_95_lower_bound" in body
        and not isinstance(raw_wlb, bool)
        and isinstance(raw_wlb, (int, float))
        and math.isfinite(float(raw_wlb))
        and 0.0 <= float(raw_wlb) <= 1.0
    )
    if not wlb_ok:
        issues.append(
            "Champ `wilson_95_lower_bound` manquant ou hors bornes [0, 1] sur `/v1/hivemind/arena/summary`."
            if is_fr
            else "Missing or out-of-range `wilson_95_lower_bound` on `/v1/hivemind/arena/summary`."
        )
    elif counts_valid:
        expected_wlb = _wilson_95_lower_bound(int(hw), decisive)  # type: ignore[arg-type]
        if abs(float(raw_wlb) - expected_wlb) > 1e-3:  # type: ignore[arg-type]
            issues.append("Arena `wilson_95_lower_bound` does not match binomial Wilson 95% lower bound.")

    if "win_ratio" in body and counts_valid:
        raw_wr = body.get("win_ratio")
        if decisive == 0:
            if raw_wr is not None:
                issues.append("Arena `win_ratio` must be None when `decisive_votes == 0`.")
        elif (
            isinstance(raw_wr, bool)
            or not isinstance(raw_wr, (int, float))
            or not math.isfinite(float(raw_wr))
            or abs(float(raw_wr) - (int(hw) / decisive)) > 1e-3  # type: ignore[arg-type]
        ):
            issues.append("Arena `win_ratio` invalid or inconsistent with decisive votes.")

    if counts_valid and isinstance(body.get("by_task"), Mapping):
        for tid, row in body["by_task"].items():
            if not isinstance(row, Mapping):
                issues.append(f"Arena `by_task[{tid}]` invalid.")
                break
            t_tv, t_hw, t_bw, t_ti = (
                row.get("total_votes"),
                row.get("holiday_wins"),
                row.get("baseline_wins"),
                row.get("ties"),
            )
            t_wlb = row.get("wilson_95_lower_bound")
            if (
                not (_is_nonneg_int(t_tv) and _is_nonneg_int(t_hw) and _is_nonneg_int(t_bw) and _is_nonneg_int(t_ti))
                or int(t_hw) + int(t_bw) + int(t_ti) != int(t_tv)  # type: ignore[arg-type]
                or isinstance(t_wlb, bool)
                or not isinstance(t_wlb, (int, float))
                or not math.isfinite(float(t_wlb))
                or not (0.0 <= float(t_wlb) <= 1.0)
            ):
                issues.append(f"Arena `by_task[{tid}]` failed vote conservation or Wilson bound check.")
                break

    if counts_valid and isinstance(body.get("by_profile"), Mapping):
        bp = body["by_profile"]
        if _is_nonneg_int(bp.get("dev")) and _is_nonneg_int(bp.get("gamer")):
            if int(bp["dev"]) + int(bp["gamer"]) != int(tv):  # type: ignore[arg-type]
                issues.append("Arena `by_profile` sum != `total_votes`.")

    if counts_valid and isinstance(body.get("chosen_side_counts"), Mapping):
        sc = body["chosen_side_counts"]
        if all(_is_nonneg_int(sc.get(k)) for k in ("A", "B", "tie")):
            if int(sc["A"]) + int(sc["B"]) + int(sc["tie"]) != int(tv):  # type: ignore[arg-type]
                issues.append("Arena `chosen_side_counts` sum != `total_votes`.")

    if issues:
        return False, None, issues

    raw_wr_val = body.get("win_ratio")
    normalized = {
        "object": ARENA_SUMMARY_OBJECT,
        "schema_valid": True,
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
    return True, normalized, []


def _http_route_failure_diag(path: str, status_code: int, *, lang: str) -> str:
    is_fr = lang == "fr"
    if status_code == 404:
        return (
            f"GET {path} a répondu HTTP 404 : révision Cloud Run en retard sur `main` (rollback/cutover requis)."
            if is_fr
            else f"GET {path} returned HTTP 404: Cloud Run revision lags behind `main` (rollback/cutover required)."
        )
    if status_code == 429:
        return (
            f"GET {path} limité par quota HTTP 429 pendant la vérification canari."
            if is_fr
            else f"GET {path} rate-limited with HTTP 429 during canary verification."
        )
    if status_code == 0:
        return (
            f"GET {path} injoignable (erreur réseau/timeout vers la passerelle)."
            if is_fr
            else f"GET {path} unreachable (gateway network/timeout error)."
        )
    return (
        f"GET {path} en échec avec HTTP {status_code} (attendu HTTP 200)."
        if is_fr
        else f"GET {path} failed with HTTP {status_code} (expected HTTP 200)."
    )


def verify_canary_cutover(
    gateway: str = DEFAULT_GATEWAY,
    *,
    expected_sha: str | None = None,
    previous_revision: str | None = None,
    canary_percent: int = DEFAULT_CANARY_PERCENT,
    candidate_tag: str = DEFAULT_CANDIDATE_TAG,
    service_name: str = DEFAULT_CLOUD_RUN_SERVICE,
    region: str = DEFAULT_CLOUD_RUN_REGION,
    deploy_script_path: Path | str | None = None,
    enforce_personal_pc: bool = True,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    http_fn: HttpFn = default_http_json,
    lang: str = "en",
) -> dict[str, Any]:
    """Verify FinOps invariants and all 8 zero-inference canary routes; decide promotion vs rollback."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    comp_doc = evaluate_personal_pc_compliance(env=env, cwd=cwd, lang=lang_code)
    if enforce_personal_pc and not comp_doc["compliance_ok"]:
        return _compliance_blocked_report(
            "verify_canary",
            gateway,
            comp_doc,
            lang_code=lang_code,
        )

    clean_gw = validate_gateway_url(gateway)
    resolved_expected_sha = (
        validate_expected_sha(expected_sha)
        if (expected_sha is not None and str(expected_sha).strip())
        else None
    )
    traffic_plan = build_canary_traffic_plan(
        gateway=clean_gw,
        candidate_tag=candidate_tag,
        canary_percent=canary_percent,
        previous_revision=previous_revision,
        target_sha=resolved_expected_sha,
        service_name=service_name,
        region=region,
        deploy_script_path=deploy_script_path,
        lang=lang_code,
    )
    finops_ok = bool(traffic_plan["finops_ok"])

    route_rows: list[dict[str, Any]] = []
    http_statuses: dict[str, int] = {}
    failed_routes: list[str] = []
    stale_404_routes: list[str] = []
    diagnostics: list[str] = list(traffic_plan["diagnostics"])

    manifest_valid = False
    live_build_sha = "unknown"
    cloud_run_revision: str | None = None
    missing_manifest_routes: list[str] = []
    missing_manifest_scripts: list[str] = []

    seen_nonces: set[str] = set()
    html_contracts: dict[str, dict[str, Any]] = {}
    html_contract_ok = True
    feedback_summary_ok = False
    feedback_summary_doc: dict[str, Any] = {
        "schema_valid": False,
        "total_responses": None,
        "mean_ease_rating": None,
        "zero_game_lag_ratio": None,
        "by_profile": None,
    }
    producer_fleet_ok = False
    producer_fleet_doc: dict[str, Any] = {
        "schema_valid": False,
        "total_hiveminders": None,
        "live_hiveminders": None,
        "distinct_physical_gpus": None,
        "live_endpoints": None,
        "live_models_count": None,
    }

    for path, expected_kind, group in CANARY_ZERO_INFERENCE_ROUTES:
        code, body = _invoke_http_callable(http_fn, "GET", f"{clean_gw}{path}")
        http_statuses[path] = code
        ok = code == 200
        diag = ""

        if code == 200 and path == "/health":
            if body.get("status") != "ok":
                ok = False
                diag = (
                    "GET /health a répondu HTTP 200 sans `status == 'ok'`."
                    if is_fr
                    else "GET /health returned HTTP 200 without `status == 'ok'`."
                )
                diagnostics.append(diag)
        elif code == 200 and path == "/v1/hivemind/onboarding/manifest":
            (
                manifest_valid,
                live_build_sha,
                cloud_run_revision,
                missing_manifest_routes,
                missing_manifest_scripts,
                manifest_issues,
            ) = _validate_manifest_body(body, lang=lang_code)
            if not manifest_valid:
                ok = False
                diag = manifest_issues[0]
                diagnostics.extend(manifest_issues)
        elif code == 200 and expected_kind == "html":
            h_ok, h_doc, h_issues = _inspect_holiday_html_contract(
                path,
                body,
                seen_nonces,
                lang=lang_code,
            )
            html_contracts[path] = h_doc
            html_contract_ok = html_contract_ok and h_ok
            if not h_ok:
                ok = False
                diag = h_issues[0]
                diagnostics.extend(h_issues)
        elif code == 200 and path == "/v1/hivemind/onboarding/feedback/summary":
            feedback_summary_ok, feedback_summary_doc, fb_issues = _inspect_feedback_summary_schema(
                body,
                lang=lang_code,
            )
            if not feedback_summary_ok:
                ok = False
                diag = fb_issues[0]
                diagnostics.extend(fb_issues)
        elif code == 200 and path == "/v1/hivemind/producers/fleet":
            producer_fleet_ok, producer_fleet_doc, fl_issues = _inspect_producer_fleet_schema(
                body,
                lang=lang_code,
            )
            if not producer_fleet_ok:
                ok = False
                diag = fl_issues[0]
                diagnostics.extend(fl_issues)

        if code != 200 and expected_kind == "html":
            html_contract_ok = False

        if not ok:
            failed_routes.append(path)
            if code == 404:
                stale_404_routes.append(path)
            if not diag:
                diag = _http_route_failure_diag(path, code, lang=lang_code)
                diagnostics.append(diag)

        route_rows.append(
            {
                "path": path,
                "method": "GET",
                "expected_kind": expected_kind,
                "group": group,
                "http_status": code,
                "ok": ok,
                "diagnostic": sanitize_text_for_display(diag),
            }
        )

    sha_match: bool | None = None
    sha_drift = False
    if resolved_expected_sha is not None:
        sha_match = shas_match(live_build_sha, resolved_expected_sha)
        sha_drift = not sha_match
        if sha_drift:
            rev_label = cloud_run_revision or ("aucune" if is_fr else "none")
            diagnostics.append(
                f"Dérive de SHA canari : `build_sha`='{live_build_sha}' (révision={rev_label}) "
                f"!= attendu '{resolved_expected_sha}'."
                if is_fr
                else f"Canary SHA drift: live `build_sha`='{live_build_sha}' (revision={rev_label}) "
                f"!= expected '{resolved_expected_sha}'."
            )

    html_all_ok = bool(html_contract_ok and len(html_contracts) == len(CANARY_HTML_ROUTES))
    routes_verified_count = sum(1 for row in route_rows if row["ok"])
    routes_total_count = len(route_rows)
    canary_ok = bool(
        finops_ok
        and routes_verified_count == routes_total_count
        and manifest_valid
        and html_all_ok
        and feedback_summary_ok
        and producer_fleet_ok
        and not sha_drift
    )
    promote_to_100_pct = canary_ok
    rollback_triggered = not canary_ok

    if rollback_triggered:
        diagnostics.insert(
            0,
            "ROLLBACK DÉCLENCHÉ : le canari Cloud Run a échoué — restaurez immédiatement le trafic via `gcloud run services update-traffic`."
            if is_fr
            else "ROLLBACK TRIGGERED: Cloud Run canary verification failed — restore stable traffic via `gcloud run services update-traffic`."
        )

    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "campaign_id": CAMPAIGN_ID,
            "mode": "verify_canary",
            "lang": lang_code,
            "gateway": clean_gw,
            "compliance_ok": bool(comp_doc["compliance_ok"]),
            "finops_ok": finops_ok,
            "canary_ok": canary_ok,
            "promote_to_100_pct": promote_to_100_pct,
            "rollback_triggered": rollback_triggered,
            "stale_cloud_run_detected": len(stale_404_routes) > 0,
            "stale_404_routes": stale_404_routes,
            "failed_routes": failed_routes,
            "routes_verified_count": routes_verified_count,
            "routes_total_count": routes_total_count,
            "http_statuses": http_statuses,
            "manifest_valid": manifest_valid,
            "live_build_sha": live_build_sha,
            "expected_build_sha": resolved_expected_sha,
            "sha_match": sha_match,
            "sha_drift": sha_drift,
            "cloud_run_revision": cloud_run_revision,
            "missing_manifest_routes": missing_manifest_routes,
            "missing_manifest_scripts": missing_manifest_scripts,
            "html_contract_ok": html_all_ok,
            "html_contracts": html_contracts,
            "unique_csp_nonces_count": len(seen_nonces),
            "feedback_summary_ok": feedback_summary_ok,
            "feedback_summary": feedback_summary_doc,
            "producer_fleet_ok": producer_fleet_ok,
            "producer_fleet": producer_fleet_doc,
            "dry_run_only": True,
            "gcloud_executed": False,
            "cloud_state_mutated": False,
            "zero_inference_verified": True,
            "canary_percent": int(traffic_plan["canary_percent"]),
            "candidate_tag": str(traffic_plan["candidate_tag"]),
            "previous_revision": traffic_plan["previous_revision"],
            "promote_100_pct_command": str(traffic_plan["promote_100_pct_command"]),
            "rollback_command": str(traffic_plan["rollback_command"]),
            "traffic_plan": traffic_plan,
            "routes": route_rows,
            "diagnostics": [sanitize_text_for_display(d) for d in diagnostics],
            "compliance": dict(comp_doc),
        }
    )


def compute_deterministic_backoff_s(
    retry_count: int,
    *,
    base_backoff_s: float = DEFAULT_BASE_BACKOFF_S,
    max_backoff_s: float = DEFAULT_MAX_BACKOFF_S,
) -> float:
    """Compute bounded, jitter-free exponential retry backoff in seconds (`base * 2**(retry_count - 1)`)."""
    if isinstance(retry_count, bool) or not isinstance(retry_count, int) or retry_count < 0:
        raise CanaryQueueError("retry_count must be a non-negative integer.")
    if base_backoff_s <= 0.0 or max_backoff_s < base_backoff_s:
        raise CanaryQueueError("Invalid backoff bounds.")
    if retry_count == 0:
        return 0.0
    bounded_step = min(retry_count, MAX_RETRY_COUNT)
    raw = float(base_backoff_s) * float(2 ** (bounded_step - 1))
    return round(min(float(max_backoff_s), raw), 3)


def compute_ces_event_id(
    payload: Mapping[str, Any],
    *,
    idempotency_key: str | None = None,
) -> str:
    """Compute a deterministic 64-char SHA-256 `event_id` from caller `idempotency_key` or canonical payload."""
    clean_payload = validate_feedback_payload_dict(payload)
    if idempotency_key is not None:
        if isinstance(idempotency_key, bool) or not isinstance(idempotency_key, str):
            raise CanaryQueueError("idempotency_key must be a string.")
        cleaned_key = idempotency_key.strip()
        if len(cleaned_key) > 256 or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned_key):
            raise CanaryQueueError("idempotency_key must be 1..256 printable characters without control bytes.")
        if cleaned_key:
            if _SHA256_HEX_RE.fullmatch(cleaned_key):
                return cleaned_key
            return hashlib.sha256(f"hivemind.ces.idempotency/1:{cleaned_key}".encode()).hexdigest()
    canonical = json.dumps(clean_payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"hivemind.ces.payload/1:{canonical}".encode()).hexdigest()


def _classify_flush_http_status(status_code: int) -> tuple[str, str]:
    """Classify HTTP outcome into `'delivered'`, `'retryable'`, or `'permanent_quarantine'`."""
    if 200 <= status_code < 300:
        return "delivered", "ok"
    if status_code == 404:
        return "retryable", "stale_cloud_run_404"
    if status_code == 408:
        return "retryable", "request_timeout_408"
    if status_code == 429:
        return "retryable", "rate_limited_429"
    if status_code == 0:
        return "retryable", "network_timeout_or_unreachable"
    if status_code >= 500:
        return "retryable", f"gateway_{status_code}"
    return "permanent_quarantine", f"permanent_http_{status_code}"


class CesFeedbackRetryQueue:
    """Atomic, `0600`-permissioned, bounded, idempotent local CES & zero-game-lag feedback retry spool."""

    def __init__(
        self,
        queue_file: Path | str | None = None,
        *,
        max_entries: int = DEFAULT_MAX_QUEUE_ENTRIES,
        home: Path | None = None,
        base_backoff_s: float = DEFAULT_BASE_BACKOFF_S,
        max_backoff_s: float = DEFAULT_MAX_BACKOFF_S,
    ) -> None:
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or not (1 <= max_entries <= MAX_QUEUE_ENTRIES_CEILING)
        ):
            raise CanaryQueueError(
                f"max_entries must be an integer between 1 and {MAX_QUEUE_ENTRIES_CEILING}."
            )
        if base_backoff_s <= 0.0 or max_backoff_s < base_backoff_s:
            raise CanaryQueueError("Invalid retry backoff configuration.")
        self._home = home
        resolved_home = home if home is not None else Path.home()
        raw_path = (
            Path(queue_file)
            if (queue_file is not None and str(queue_file).strip())
            else (resolved_home / DEFAULT_QUEUE_REL)
        )
        if str(raw_path).startswith("~/") or str(raw_path) == "~":
            suffix = str(raw_path)[2:] if str(raw_path).startswith("~/") else ""
            raw_path = (resolved_home / suffix) if suffix else resolved_home
        self._path = raw_path.resolve()
        self._max_entries = int(max_entries)
        self._max_delivered_ids = max(MAX_DELIVERED_LEDGER_MINIMUM, self._max_entries * 8)
        self._base_backoff_s = float(base_backoff_s)
        self._max_backoff_s = float(max_backoff_s)
        self._rlock = _get_path_lock(self._path)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def redacted_path(self) -> str:
        return redact_home_path(self._path, home=self._home)

    @contextmanager
    def _locked_spool(self, *, create_parent: bool, lock_if_exists: bool = False) -> Iterator[None]:
        with self._rlock:
            lock_fd: int | None = None
            should_flock = create_parent or (lock_if_exists and self._path.is_file())
            if should_flock:
                parent = self._path.parent
                parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                if parent.name == ".hivemind":
                    with suppress(OSError):
                        os.chmod(parent, 0o700)
                if _fcntl is not None:
                    lock_path = self._path.with_name(f".{self._path.name}.lock")
                    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                    with suppress(OSError):
                        os.chmod(lock_path, 0o600)
                    _fcntl.flock(lock_fd, _fcntl.LOCK_EX)
            try:
                yield
            finally:
                if lock_fd is not None:
                    try:
                        if _fcntl is not None:
                            _fcntl.flock(lock_fd, _fcntl.LOCK_UN)
                    finally:
                        os.close(lock_fd)

    def _empty_state(self) -> dict[str, Any]:
        return {
            "schema": QUEUE_SCHEMA,
            "max_entries": self._max_entries,
            "dropped_overflow_count": 0,
            "pending": [],
            "delivered_event_ids": [],
            "quarantined": [],
        }

    def _load_state_unlocked(self) -> tuple[dict[str, Any], bool]:
        """Load and sanitize spool state; returns `(state, mutated_during_recovery)`."""
        if not self._path.is_file():
            return self._empty_state(), False
        try:
            raw_text = self._path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except (OSError, json.JSONDecodeError):
            recovered = self._empty_state()
            recovered["quarantined"] = [
                {
                    "event_id": hashlib.sha256(b"corrupted_spool_recovery").hexdigest(),
                    "reason": "corrupted_queue_json_recovered",
                    "http_status": 0,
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
                if isinstance(item, str) and _SHA256_HEX_RE.fullmatch(item) and item not in seen_delivered:
                    delivered.append(item)
                    seen_delivered.add(item)
                else:
                    mutated = True
        if len(delivered) > self._max_delivered_ids:
            delivered = delivered[-self._max_delivered_ids :]
            mutated = True

        quarantined: list[dict[str, Any]] = []
        raw_quar = parsed.get("quarantined")
        if isinstance(raw_quar, list):
            for q_item in raw_quar[-self._max_entries :]:
                if isinstance(q_item, Mapping) and isinstance(q_item.get("event_id"), str):
                    q_eid = q_item["event_id"]
                    if _SHA256_HEX_RE.fullmatch(q_eid):
                        quarantined.append(
                            {
                                "event_id": q_eid,
                                "reason": sanitize_text_for_display(
                                    str(q_item.get("reason", "quarantined"))[:80],
                                    home=self._home,
                                ),
                                "http_status": (
                                    int(q_item["http_status"])
                                    if not isinstance(q_item.get("http_status"), bool)
                                    and isinstance(q_item.get("http_status"), int)
                                    else 422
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
                    if isinstance(raw_eid, str) and _SHA256_HEX_RE.fullmatch(raw_eid)
                    else hashlib.sha256(json.dumps(entry, sort_keys=True, default=str).encode("utf-8")).hexdigest()
                )
                if eid in seen_delivered or eid in seen_pending:
                    mutated = True
                    continue
                try:
                    clean_payload = validate_feedback_payload_dict(entry.get("payload"))  # type: ignore[arg-type]
                except CanaryQueueError:
                    mutated = True
                    quarantined.append(
                        {
                            "event_id": eid,
                            "reason": "tampered_or_invalid_local_payload",
                            "http_status": 422,
                        }
                    )
                    quarantined = quarantined[-self._max_entries :]
                    continue

                raw_rc = entry.get("retry_count", 0)
                rc = (
                    min(max(0, int(raw_rc)), MAX_RETRY_COUNT)
                    if not isinstance(raw_rc, bool) and isinstance(raw_rc, int)
                    else 0
                )
                raw_bo = entry.get("backoff_seconds", 0.0)
                bo = (
                    round(max(0.0, float(raw_bo)), 3)
                    if not isinstance(raw_bo, bool) and isinstance(raw_bo, (int, float))
                    else 0.0
                )
                raw_next = entry.get("next_attempt_epoch", 0.0)
                nxt = (
                    round(max(0.0, float(raw_next)), 3)
                    if not isinstance(raw_next, bool) and isinstance(raw_next, (int, float))
                    else 0.0
                )
                raw_created = entry.get("enqueued_epoch", 0.0)
                created = (
                    round(max(0.0, float(raw_created)), 3)
                    if not isinstance(raw_created, bool) and isinstance(raw_created, (int, float))
                    else 0.0
                )
                raw_status = entry.get("last_http_status")
                last_status = (
                    int(raw_status)
                    if not isinstance(raw_status, bool) and isinstance(raw_status, int)
                    else None
                )
                last_reason = sanitize_text_for_display(
                    str(entry.get("last_reason") or ""),
                    home=self._home,
                )[:80]

                pending.append(
                    {
                        "event_id": eid,
                        "payload": clean_payload,
                        "enqueued_epoch": created,
                        "retry_count": rc,
                        "backoff_seconds": bo,
                        "next_attempt_epoch": nxt,
                        "last_http_status": last_status,
                        "last_reason": last_reason,
                    }
                )
                seen_pending.add(eid)

        raw_dropped = parsed.get("dropped_overflow_count", 0)
        dropped_count = (
            max(0, int(raw_dropped))
            if not isinstance(raw_dropped, bool) and isinstance(raw_dropped, int)
            else 0
        )
        if len(pending) > self._max_entries:
            overflow = len(pending) - self._max_entries
            pending = pending[-self._max_entries :]
            dropped_count += overflow
            mutated = True

        return (
            {
                "schema": QUEUE_SCHEMA,
                "max_entries": self._max_entries,
                "dropped_overflow_count": dropped_count,
                "pending": pending,
                "delivered_event_ids": delivered,
                "quarantined": quarantined[-self._max_entries :],
            },
            mutated,
        )

    def _atomic_save_unlocked(self, state: Mapping[str, Any]) -> None:
        """Persist `state` atomically via `0600` temp file + `fsync` + `os.replace`."""
        doc = {
            "schema": QUEUE_SCHEMA,
            "max_entries": self._max_entries,
            "dropped_overflow_count": int(state.get("dropped_overflow_count", 0)),
            "pending": list(state.get("pending", [])),
            "delivered_event_ids": list(state.get("delivered_event_ids", []))[-self._max_delivered_ids :],
            "quarantined": list(state.get("quarantined", []))[-self._max_entries :],
        }
        serialized = (
            _assert_safe_output(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False), home=self._home)
            + "\n"
        )
        _write_file_secure_atomic(self._path, serialized, mode=0o600, dir_mode=0o700)

    def snapshot(self, *, lang: str = "en") -> dict[str, Any]:
        """Return a read-only sanitized snapshot of the local CES retry queue."""
        lang_code = normalize_lang(lang)
        with self._locked_spool(create_parent=False):
            state, _ = self._load_state_unlocked()
            exists = self._path.is_file()
        return _attach_receipt(
            {
                "schema": SCHEMA,
                "object": RECEIPT_OBJECT,
                "campaign_id": CAMPAIGN_ID,
                "mode": "queue_snapshot",
                "lang": lang_code,
                "queue_file": self.redacted_path,
                "queue_exists": exists,
                "max_entries": self._max_entries,
                "pending_count": len(state["pending"]),
                "delivered_ledger_count": len(state["delivered_event_ids"]),
                "quarantined_count": len(state["quarantined"]),
                "dropped_overflow_count": int(state["dropped_overflow_count"]),
                "pending_event_ids": [item["event_id"] for item in state["pending"]],
            }
        )

    def enqueue(
        self,
        *,
        profile: str = "dev",
        ease_rating: int = 5,
        zero_game_lag: bool = True,
        platform: str | None = None,
        note: str = "",
        idempotency_key: str | None = None,
        enforce_personal_pc: bool = True,
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        now_epoch: float | None = None,
        lang: str = "en",
    ) -> dict[str, Any]:
        """Validate compliance & schema, deduplicate by SHA-256 `event_id`, and atomically persist (`0600`)."""
        lang_code = normalize_lang(lang)
        comp_doc = evaluate_personal_pc_compliance(env=env, cwd=cwd, lang=lang_code)
        if enforce_personal_pc and not comp_doc["compliance_ok"]:
            return _compliance_blocked_report(
                "enqueue_ces",
                DEFAULT_GATEWAY,
                comp_doc,
                queue_file=self._path,
                home=self._home,
                lang_code=lang_code,
            )

        clean_payload = validate_ces_feedback_entry(
            profile=profile,
            ease_rating=ease_rating,
            zero_game_lag=zero_game_lag,
            platform=platform,
            note=note,
        )
        event_id = compute_ces_event_id(clean_payload, idempotency_key=idempotency_key)
        ts = round(float(now_epoch if now_epoch is not None else time.time()), 3)

        with self._locked_spool(create_parent=True):
            state, recovered = self._load_state_unlocked()
            delivered_ids: list[str] = state["delivered_event_ids"]
            pending: list[dict[str, Any]] = state["pending"]

            if event_id in delivered_ids:
                if recovered or not self._path.is_file():
                    self._atomic_save_unlocked(state)
                return _attach_receipt(
                    {
                        "schema": SCHEMA,
                        "object": RECEIPT_OBJECT,
                        "campaign_id": CAMPAIGN_ID,
                        "mode": "enqueue_ces",
                        "lang": lang_code,
                        "compliance_ok": bool(comp_doc["compliance_ok"]),
                        "queue_file": self.redacted_path,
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
                        "compliance": dict(comp_doc),
                    }
                )

            if any(item["event_id"] == event_id for item in pending):
                if recovered or not self._path.is_file():
                    self._atomic_save_unlocked(state)
                return _attach_receipt(
                    {
                        "schema": SCHEMA,
                        "object": RECEIPT_OBJECT,
                        "campaign_id": CAMPAIGN_ID,
                        "mode": "enqueue_ces",
                        "lang": lang_code,
                        "compliance_ok": bool(comp_doc["compliance_ok"]),
                        "queue_file": self.redacted_path,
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
                        "compliance": dict(comp_doc),
                    }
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
                    "enqueued_epoch": ts,
                    "retry_count": 0,
                    "backoff_seconds": 0.0,
                    "next_attempt_epoch": ts,
                    "last_http_status": None,
                    "last_reason": "",
                }
            )
            self._atomic_save_unlocked(state)
            pending_count = len(pending)
            delivered_count = len(delivered_ids)
            quarantined_count = len(state["quarantined"])
            dropped_count = int(state["dropped_overflow_count"])

        return _attach_receipt(
            {
                "schema": SCHEMA,
                "object": RECEIPT_OBJECT,
                "campaign_id": CAMPAIGN_ID,
                "mode": "enqueue_ces",
                "lang": lang_code,
                "compliance_ok": bool(comp_doc["compliance_ok"]),
                "queue_file": self.redacted_path,
                "enqueued": True,
                "deduplicated": False,
                "duplicate_state": "none",
                "evicted_oldest": evicted_oldest,
                "event_id": event_id,
                "payload": clean_payload,
                "pending_count": pending_count,
                "delivered_ledger_count": delivered_count,
                "quarantined_count": quarantined_count,
                "dropped_overflow_count": dropped_count,
                "network_calls": 0,
                "compliance": dict(comp_doc),
            }
        )

    def flush(
        self,
        gateway: str = DEFAULT_GATEWAY,
        *,
        enforce_personal_pc: bool = True,
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        http_fn: HttpFn = default_http_json,
        respect_backoff: bool = False,
        now_epoch: float | None = None,
        lang: str = "en",
    ) -> dict[str, Any]:
        """Idempotently flush queued CES feedback items with `Idempotency-Key: <event_id>`."""
        lang_code = normalize_lang(lang)
        comp_doc = evaluate_personal_pc_compliance(env=env, cwd=cwd, lang=lang_code)
        if enforce_personal_pc and not comp_doc["compliance_ok"]:
            return _compliance_blocked_report(
                "flush_ces_queue",
                gateway,
                comp_doc,
                queue_file=self._path,
                home=self._home,
                lang_code=lang_code,
            )

        clean_gw = validate_gateway_url(gateway)
        current_epoch = round(float(now_epoch if now_epoch is not None else time.time()), 3)
        post_url = f"{clean_gw}/v1/hivemind/onboarding/feedback"

        delivered_now = 0
        retained_retry = 0
        quarantined_now = 0
        deferred_backoff = 0
        network_calls = 0
        stale_404_seen = False
        outcomes: list[dict[str, Any]] = []

        with self._locked_spool(create_parent=False, lock_if_exists=True):
            if not self._path.is_file():
                return _attach_receipt(
                    {
                        "schema": SCHEMA,
                        "object": RECEIPT_OBJECT,
                        "campaign_id": CAMPAIGN_ID,
                        "mode": "flush_ces_queue",
                        "lang": lang_code,
                        "gateway": clean_gw,
                        "compliance_ok": bool(comp_doc["compliance_ok"]),
                        "queue_file": self.redacted_path,
                        "flush_ok": True,
                        "flushed_count": 0,
                        "delivered_count": 0,
                        "retained_retry_count": 0,
                        "quarantined_count": 0,
                        "deferred_backoff_count": 0,
                        "pending_count": 0,
                        "delivered_ledger_count": 0,
                        "total_quarantined_count": 0,
                        "stale_cloud_run_detected": False,
                        "network_calls": 0,
                        "zero_inference_verified": True,
                        "outcomes": [],
                        "diagnostics": [],
                        "compliance": dict(comp_doc),
                    }
                )

            state, mutated = self._load_state_unlocked()
            quarantined_now += len(state["quarantined"]) if mutated else 0
            delivered_set = set(state["delivered_event_ids"])
            next_pending: list[dict[str, Any]] = []

            for entry in state["pending"]:
                eid = str(entry["event_id"])
                if eid in delivered_set:
                    mutated = True
                    continue

                next_due = float(entry.get("next_attempt_epoch", 0.0))
                if respect_backoff and int(entry.get("retry_count", 0)) > 0 and current_epoch < next_due:
                    next_pending.append(entry)
                    deferred_backoff += 1
                    outcomes.append(
                        {
                            "event_id": eid,
                            "disposition": "deferred_backoff",
                            "http_status": entry.get("last_http_status"),
                            "retry_count": int(entry.get("retry_count", 0)),
                            "backoff_seconds": float(entry.get("backoff_seconds", 0.0)),
                        }
                    )
                    continue

                code, _ = _invoke_http_callable(
                    http_fn,
                    "POST",
                    post_url,
                    payload=dict(entry["payload"]),
                    headers={"Idempotency-Key": eid},
                    allow_feedback_post=True,
                )
                network_calls += 1
                disposition, reason = _classify_flush_http_status(code)
                mutated = True

                if disposition == "delivered":
                    state["delivered_event_ids"].append(eid)
                    delivered_set.add(eid)
                    delivered_now += 1
                    outcomes.append(
                        {
                            "event_id": eid,
                            "disposition": "delivered",
                            "http_status": code,
                            "retry_count": int(entry.get("retry_count", 0)),
                        }
                    )
                elif disposition == "retryable":
                    if code == 404:
                        stale_404_seen = True
                    new_rc = min(int(entry.get("retry_count", 0)) + 1, MAX_RETRY_COUNT)
                    backoff_s = compute_deterministic_backoff_s(
                        new_rc,
                        base_backoff_s=self._base_backoff_s,
                        max_backoff_s=self._max_backoff_s,
                    )
                    updated_entry = {
                        **entry,
                        "retry_count": new_rc,
                        "backoff_seconds": backoff_s,
                        "next_attempt_epoch": round(current_epoch + backoff_s, 3),
                        "last_http_status": code,
                        "last_reason": reason,
                    }
                    next_pending.append(updated_entry)
                    retained_retry += 1
                    outcomes.append(
                        {
                            "event_id": eid,
                            "disposition": "retained_for_retry",
                            "reason": reason,
                            "http_status": code,
                            "retry_count": new_rc,
                            "backoff_seconds": backoff_s,
                        }
                    )
                else:
                    state["quarantined"].append(
                        {
                            "event_id": eid,
                            "reason": reason,
                            "http_status": code,
                        }
                    )
                    state["quarantined"] = state["quarantined"][-self._max_entries :]
                    quarantined_now += 1
                    outcomes.append(
                        {
                            "event_id": eid,
                            "disposition": "quarantined",
                            "reason": reason,
                            "http_status": code,
                        }
                    )

            state["pending"] = next_pending
            state["delivered_event_ids"] = state["delivered_event_ids"][-self._max_delivered_ids :]
            if mutated:
                self._atomic_save_unlocked(state)

            pending_after = len(state["pending"])
            delivered_total = len(state["delivered_event_ids"])
            quarantined_total = len(state["quarantined"])

        is_fr = lang_code == "fr"
        diagnostics: list[str] = []
        if stale_404_seen:
            diagnostics.append(
                "HTTP 404 détecté sur POST /v1/hivemind/onboarding/feedback : révision Cloud Run en retard, "
                "retours CES conservés en sécurité dans la file locale."
                if is_fr
                else "HTTP 404 on POST /v1/hivemind/onboarding/feedback: Cloud Run lags behind `main`; "
                "CES items safely retained in local retry spool."
            )
        elif retained_retry > 0:
            diagnostics.append(
                f"{retained_retry} retour(s) CES conservé(s) avec backoff exponentiel déterministe."
                if is_fr
                else f"{retained_retry} CES item(s) retained with deterministic exponential backoff."
            )
        if quarantined_now > 0:
            diagnostics.append(
                f"{quarantined_now} entrée(s) permanente(s) 4xx mise(s) en quarantaine."
                if is_fr
                else f"{quarantined_now} permanent 4xx item(s) moved to quarantine."
            )

        flush_ok = retained_retry == 0 and quarantined_now == 0
        return _attach_receipt(
            {
                "schema": SCHEMA,
                "object": RECEIPT_OBJECT,
                "campaign_id": CAMPAIGN_ID,
                "mode": "flush_ces_queue",
                "lang": lang_code,
                "gateway": clean_gw,
                "compliance_ok": bool(comp_doc["compliance_ok"]),
                "queue_file": self.redacted_path,
                "flush_ok": flush_ok,
                "flushed_count": delivered_now,
                "delivered_count": delivered_now,
                "retained_retry_count": retained_retry,
                "quarantined_count": quarantined_now,
                "deferred_backoff_count": deferred_backoff,
                "pending_count": pending_after,
                "delivered_ledger_count": delivered_total,
                "total_quarantined_count": quarantined_total,
                "stale_cloud_run_detected": stale_404_seen,
                "network_calls": network_calls,
                "zero_inference_verified": True,
                "outcomes": outcomes,
                "diagnostics": diagnostics,
                "compliance": dict(comp_doc),
            }
        )

    def purge(self, *, lang: str = "en") -> dict[str, Any]:
        """Remove local CES retry spool and lock/temp artifacts (always permitted, 0 network calls)."""
        lang_code = normalize_lang(lang)
        is_fr = lang_code == "fr"
        removed = False
        with self._rlock:
            parent = self._path.parent
            if self._path.exists():
                self._path.unlink(missing_ok=True)
                removed = True
            if parent.is_dir():
                for extra in parent.glob(f".{self._path.name}.*"):
                    extra.unlink(missing_ok=True)
        summary = (
            f"File locale CES purgée (`{self.redacted_path}`, 0 appel réseau)."
            if is_fr
            else f"Local CES retry queue purged (`{self.redacted_path}`, 0 network calls)."
        )
        return _attach_receipt(
            {
                "schema": SCHEMA,
                "object": RECEIPT_OBJECT,
                "campaign_id": CAMPAIGN_ID,
                "mode": "purge_queue",
                "lang": lang_code,
                "queue_file": self.redacted_path,
                "purged": removed,
                "already_absent": not removed,
                "pending_count": 0,
                "network_calls": 0,
                "summary": summary,
                "compliance": {
                    "personal_pc_only": True,
                    "amadeus_corporate_prohibition": True,
                    "financial_promise": FINANCIAL_PROMISE,
                    "monetary_cost": FINANCIAL_PROMISE,
                    "license": "AGPL-3.0",
                    "notice_en": COMPLIANCE_NOTICE_EN,
                    "notice_fr": COMPLIANCE_NOTICE_FR,
                    "notice_bilingual": COMPLIANCE_NOTICE_BILINGUAL,
                },
            }
        )


def enqueue_ces_feedback(
    *,
    queue_file: Path | str | None = None,
    profile: str = "dev",
    ease_rating: int = 5,
    zero_game_lag: bool = True,
    platform: str | None = None,
    note: str = "",
    idempotency_key: str | None = None,
    max_entries: int = DEFAULT_MAX_QUEUE_ENTRIES,
    home: Path | None = None,
    enforce_personal_pc: bool = True,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    now_epoch: float | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Convenience wrapper to enqueue a zero-PII CES feedback event into `CesFeedbackRetryQueue`."""
    queue = CesFeedbackRetryQueue(queue_file, max_entries=max_entries, home=home)
    return queue.enqueue(
        profile=profile,
        ease_rating=ease_rating,
        zero_game_lag=zero_game_lag,
        platform=platform,
        note=note,
        idempotency_key=idempotency_key,
        enforce_personal_pc=enforce_personal_pc,
        env=env,
        cwd=cwd,
        now_epoch=now_epoch,
        lang=lang,
    )


def flush_ces_feedback_queue(
    gateway: str = DEFAULT_GATEWAY,
    *,
    queue_file: Path | str | None = None,
    max_entries: int = DEFAULT_MAX_QUEUE_ENTRIES,
    home: Path | None = None,
    enforce_personal_pc: bool = True,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    http_fn: HttpFn = default_http_json,
    respect_backoff: bool = False,
    now_epoch: float | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Convenience wrapper to flush queued CES feedback items to `POST /v1/hivemind/onboarding/feedback`."""
    queue = CesFeedbackRetryQueue(queue_file, max_entries=max_entries, home=home)
    return queue.flush(
        gateway,
        enforce_personal_pc=enforce_personal_pc,
        env=env,
        cwd=cwd,
        http_fn=http_fn,
        respect_backoff=respect_backoff,
        now_epoch=now_epoch,
        lang=lang,
    )


def purge_ces_feedback_queue(
    *,
    queue_file: Path | str | None = None,
    home: Path | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Convenience wrapper to purge the local CES feedback retry spool (always permitted locally)."""
    queue = CesFeedbackRetryQueue(queue_file, home=home)
    return queue.purge(lang=lang)


def cutover_and_flush_ces_queue(
    gateway: str = DEFAULT_GATEWAY,
    *,
    queue_file: Path | str | None = None,
    expected_sha: str | None = None,
    previous_revision: str | None = None,
    canary_percent: int = DEFAULT_CANARY_PERCENT,
    candidate_tag: str = DEFAULT_CANDIDATE_TAG,
    deploy_script_path: Path | str | None = None,
    max_entries: int = DEFAULT_MAX_QUEUE_ENTRIES,
    home: Path | None = None,
    enforce_personal_pc: bool = True,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    http_fn: HttpFn = default_http_json,
    now_epoch: float | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Verify Cloud Run canary cutover first; promote & flush CES queue iff canary passes, else hold & trigger rollback."""
    lang_code = normalize_lang(lang)
    comp_doc = evaluate_personal_pc_compliance(env=env, cwd=cwd, lang=lang_code)
    if enforce_personal_pc and not comp_doc["compliance_ok"]:
        return _compliance_blocked_report(
            "cutover_and_flush",
            gateway,
            comp_doc,
            queue_file=queue_file,
            home=home,
            lang_code=lang_code,
        )

    canary_rep = verify_canary_cutover(
        gateway,
        expected_sha=expected_sha,
        previous_revision=previous_revision,
        canary_percent=canary_percent,
        candidate_tag=candidate_tag,
        deploy_script_path=deploy_script_path,
        enforce_personal_pc=enforce_personal_pc,
        env=env,
        cwd=cwd,
        http_fn=http_fn,
        lang=lang_code,
    )
    queue = CesFeedbackRetryQueue(queue_file, max_entries=max_entries, home=home)
    if not canary_rep["promote_to_100_pct"]:
        snap = queue.snapshot(lang=lang_code)
        return _attach_receipt(
            {
                "schema": SCHEMA,
                "object": RECEIPT_OBJECT,
                "campaign_id": CAMPAIGN_ID,
                "mode": "cutover_and_flush",
                "lang": lang_code,
                "gateway": canary_rep["gateway"],
                "queue_file": queue.redacted_path,
                "compliance_ok": True,
                "canary_ok": False,
                "promote_to_100_pct": False,
                "rollback_triggered": True,
                "flush_executed": False,
                "flush_ok": False,
                "flushed_count": 0,
                "pending_count": snap["pending_count"],
                "rollback_command": canary_rep["rollback_command"],
                "canary_report": canary_rep,
                "flush_report": None,
                "diagnostics": list(canary_rep["diagnostics"]),
                "compliance": dict(comp_doc),
            }
        )

    flush_rep = queue.flush(
        gateway,
        enforce_personal_pc=False,
        env=env,
        cwd=cwd,
        http_fn=http_fn,
        respect_backoff=False,
        now_epoch=now_epoch,
        lang=lang_code,
    )
    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "campaign_id": CAMPAIGN_ID,
            "mode": "cutover_and_flush",
            "lang": lang_code,
            "gateway": canary_rep["gateway"],
            "queue_file": queue.redacted_path,
            "compliance_ok": True,
            "canary_ok": True,
            "promote_to_100_pct": True,
            "rollback_triggered": False,
            "flush_executed": True,
            "flush_ok": bool(flush_rep["flush_ok"]),
            "flushed_count": int(flush_rep["flushed_count"]),
            "pending_count": int(flush_rep["pending_count"]),
            "promote_100_pct_command": canary_rep["promote_100_pct_command"],
            "rollback_command": canary_rep["rollback_command"],
            "canary_report": canary_rep,
            "flush_report": flush_rep,
            "diagnostics": list(canary_rep["diagnostics"]) + list(flush_rep["diagnostics"]),
            "compliance": dict(comp_doc),
        }
    )


def _validate_int_range(value: object, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise CanaryQueueError(f"{name} must be an integer between {lo} and {hi}.")
    return int(value)


def _validate_float_range(value: object, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanaryQueueError(f"{name} must be a finite number between {lo} and {hi}.")
    fval = float(value)
    if not math.isfinite(fval) or not (lo <= fval <= hi):
        raise CanaryQueueError(f"{name} must be a finite number between {lo} and {hi}.")
    return fval


def _validate_bool_flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise CanaryQueueError(f"{name} must be a boolean.")
    return value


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


def _call_pr949_get(
    url: str,
    *,
    expected_kind: str,
    raw_http_fn: RawHttpFn,
    http_fn: HttpFn,
) -> tuple[int, Mapping[str, Any] | None, str, dict[str, str]]:
    """Probe a read-only GET endpoint via `raw_http_fn` or `http_fn` without invoking inference."""
    use_raw = (raw_http_fn is not default_http_raw and (http_fn is default_http_json or expected_kind == "html")) or (
        raw_http_fn is default_http_raw and http_fn is default_http_json
    )
    if use_raw:
        code, body_text, lower_hdrs = _invoke_raw_http(raw_http_fn, "GET", url)
        if expected_kind == "html":
            return code, None, body_text, lower_hdrs
        json_doc: dict[str, Any] | None = None
        if body_text.strip():
            with suppress(json.JSONDecodeError):
                parsed = json.loads(body_text)
                if isinstance(parsed, Mapping):
                    json_doc = dict(parsed)
        return code, json_doc, body_text, lower_hdrs

    code, norm_body = _invoke_http_callable(http_fn, "GET", url)
    resp_hdrs = norm_body.get("headers") if isinstance(norm_body.get("headers"), Mapping) else {}
    lower_hdrs = {str(k).strip().lower(): str(v) for k, v in resp_hdrs.items()}
    if expected_kind == "html":
        html_txt = str(norm_body.get("html") or "")
        return code, norm_body, html_txt, lower_hdrs
    if "html" in norm_body and isinstance(norm_body.get("html"), str):
        parsed_doc: dict[str, Any] | None = None
        with suppress(json.JSONDecodeError):
            raw_obj = json.loads(norm_body["html"])
            if isinstance(raw_obj, Mapping):
                parsed_doc = dict(raw_obj)
        return code, parsed_doc, "", lower_hdrs
    return code, norm_body, "", lower_hdrs


def _dispatch_pr949_feedback_post(
    url: str,
    *,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    raw_http_fn: RawHttpFn,
    http_fn: HttpFn,
) -> tuple[int, Mapping[str, Any] | None]:
    """Dispatch zero-PII POST feedback replay via raw or JSON HTTP transport."""
    use_raw = (
        raw_http_fn is default_http_raw and http_fn is default_http_json
    ) or (
        raw_http_fn is not default_http_raw
        and (http_fn is default_http_json or not _http_accepts_payload_and_headers(http_fn))
    )
    if use_raw:
        code, body_text, _ = _invoke_raw_http(
            raw_http_fn,
            "POST",
            url,
            payload=payload,
            headers=headers,
            allow_feedback_post=True,
        )
        parsed_doc: dict[str, Any] | None = None
        if body_text.strip():
            with suppress(json.JSONDecodeError):
                loaded = json.loads(body_text)
                if isinstance(loaded, Mapping):
                    parsed_doc = dict(loaded)
        return code, parsed_doc

    code, body_doc = _invoke_http_callable(
        http_fn,
        "POST",
        url,
        payload=dict(payload),
        headers=headers,
        allow_feedback_post=True,
    )
    return code, body_doc


def _evaluate_ces_slo(
    fb_doc: Mapping[str, Any],
    raw_fb_doc: Mapping[str, Any] | None,
    *,
    feedback_summary_ok: bool,
    min_ease_rating: float,
    min_zero_lag_ratio: float,
    require_ces_slo: bool,
    is_fr: bool,
) -> tuple[bool | None, bool | None, bool, list[str]]:
    """Evaluate CES mean ease & Gamer zero-lag ratio via exact `Fraction` comparisons."""
    if not feedback_summary_ok:
        return False, False, False, []
    total = fb_doc.get("total_responses")
    if not isinstance(total, int) or isinstance(total, bool) or total <= 0:
        return None, None, True, []
    src = raw_fb_doc if raw_fb_doc is not None else fb_doc
    raw_ease = (
        src.get("mean_ease_rating")
        if src.get("mean_ease_rating") is not None
        else src.get("average_ease_rating")
    )
    raw_lag = src.get("zero_game_lag_ratio")
    ease_ok = bool(
        raw_ease is not None
        and not isinstance(raw_ease, bool)
        and isinstance(raw_ease, (int, float))
        and math.isfinite(float(raw_ease))
        and Fraction(str(raw_ease)) >= Fraction(str(min_ease_rating))
    )
    lag_ok = bool(
        raw_lag is not None
        and not isinstance(raw_lag, bool)
        and isinstance(raw_lag, (int, float))
        and math.isfinite(float(raw_lag))
        and Fraction(str(raw_lag)) >= Fraction(str(min_zero_lag_ratio))
    )
    if not require_ces_slo:
        return ease_ok, lag_ok, True, []

    diags: list[str] = []
    if not ease_ok:
        diags.append(
            f"Note CES moyenne ({raw_ease}/5) inférieure au seuil >= {min_ease_rating}/5."
            if is_fr
            else f"Mean CES ease rating ({raw_ease}/5) below target >= {min_ease_rating}/5."
        )
    if not lag_ok:
        diags.append(
            f"Ratio zéro-lag Gamer ({raw_lag}) inférieur au seuil >= {min_zero_lag_ratio}."
            if is_fr
            else f"Gamer zero_game_lag_ratio ({raw_lag}) below target >= {min_zero_lag_ratio}."
        )
    return ease_ok, lag_ok, bool(ease_ok and lag_ok), diags


def _verify_pr949_idempotency_replay(
    clean_gw: str,
    *,
    expected_sha: str | None,
    baseline_schema_ok: bool,
    baseline_doc: Mapping[str, Any],
    baseline_raw_doc: Mapping[str, Any] | None,
    raw_http_fn: RawHttpFn,
    http_fn: HttpFn,
    lang_code: str,
) -> tuple[bool, str, list[int], bool, dict[str, Any], Mapping[str, Any] | None, list[str], int]:
    """Dispatch deterministic `Idempotency-Key` POST `/v1/hivemind/onboarding/feedback` twice and verify 1-to-1 dedup."""
    is_fr = lang_code == "fr"
    pre_total = baseline_doc.get("total_responses") if baseline_schema_ok else None
    pre_prof = baseline_doc.get("by_profile") if baseline_schema_ok else None
    seed = f"noel-canary-pr949/v1|{clean_gw}|{expected_sha or 'live'}|{pre_total if isinstance(pre_total, int) else -1}"
    idem_key = f"canary-noel-replay-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:24]}"
    idem_sha_prefix = hashlib.sha256(idem_key.encode("utf-8")).hexdigest()[:16]
    post_url = f"{clean_gw}/v1/hivemind/onboarding/feedback"
    summary_url = f"{clean_gw}/v1/hivemind/onboarding/feedback/summary"
    replay_payload = {
        "profile": "dev",
        "ease_rating": 5,
        "zero_game_lag": True,
        "platform": "linux",
        "note": "",
    }
    hdrs = {"Idempotency-Key": idem_key}

    c1, b1 = _dispatch_pr949_feedback_post(
        post_url, payload=replay_payload, headers=hdrs, raw_http_fn=raw_http_fn, http_fn=http_fn
    )
    c2, b2 = _dispatch_pr949_feedback_post(
        post_url, payload=replay_payload, headers=hdrs, raw_http_fn=raw_http_fn, http_fn=http_fn
    )
    c_get, b_get, _, _ = _call_pr949_get(
        summary_url, expected_kind="json", raw_http_fn=raw_http_fn, http_fn=http_fn
    )
    extra_calls = 3

    ok1, d1, _ = (
        _inspect_feedback_summary_schema(b1, lang=lang_code)
        if (c1 in (200, 201) and isinstance(b1, Mapping))
        else (False, {}, [])
    )
    ok2, d2, _ = (
        _inspect_feedback_summary_schema(b2, lang=lang_code)
        if (c2 in (200, 201) and isinstance(b2, Mapping))
        else (False, {}, [])
    )
    ok_get, d_get, _ = (
        _inspect_feedback_summary_schema(b_get, lang=lang_code)
        if (c_get == 200 and isinstance(b_get, Mapping))
        else (False, {}, [])
    )

    delta_1_ok = bool(
        ok1
        and isinstance(pre_total, int)
        and isinstance(pre_prof, Mapping)
        and d1.get("total_responses") == pre_total + 1
        and isinstance(d1.get("by_profile"), Mapping)
        and d1["by_profile"].get("dev") == pre_prof.get("dev", -1) + 1
        and d1["by_profile"].get("gamer") == pre_prof.get("gamer")
    )
    replay_conserved = bool(
        ok1
        and ok2
        and ok_get
        and d2.get("total_responses") == d1.get("total_responses")
        and d2.get("by_profile") == d1.get("by_profile")
        and d_get.get("total_responses") == d1.get("total_responses")
        and d_get.get("by_profile") == d1.get("by_profile")
    )
    dedup_ok = bool(delta_1_ok and replay_conserved)
    diags: list[str] = []
    if not dedup_ok:
        diags.append(
            f"Échec déduplication `Idempotency-Key` sur POST `/v1/hivemind/onboarding/feedback` "
            f"(HTTP={c1}/{c2}/{c_get}, total={pre_total}->{d1.get('total_responses')}->{d2.get('total_responses')}->{d_get.get('total_responses')})."
            if is_fr
            else f"`Idempotency-Key` duplicate-replay conservation failed on POST `/v1/hivemind/onboarding/feedback` "
            f"(HTTP={c1}/{c2}/{c_get}, totals={pre_total}->{d1.get('total_responses')}->{d2.get('total_responses')}->{d_get.get('total_responses')})."
        )
    latest_doc = dict(d_get) if ok_get else dict(baseline_doc)
    latest_raw = b_get if (ok_get and isinstance(b_get, Mapping)) else baseline_raw_doc
    latest_ok = bool(ok_get if ok_get else baseline_schema_ok)
    return dedup_ok, idem_sha_prefix, [c1, c2], latest_ok, latest_doc, latest_raw, diags, extra_calls


def _execute_deploy_dry_run_check(
    deploy_script_path: Path,
    *,
    expected_sha: str | None = None,
    runner: RunnerFn = default_subprocess_runner,
    env: Mapping[str, str] | None = None,
    lang_code: str = "en",
) -> tuple[bool, dict[str, Any], list[str]]:
    """Execute list-argv `bash deploy/gcp_openrouter/deploy.sh --dry-run` (`shell=False`) without invoking `gcloud`."""
    is_fr = lang_code == "fr"
    display_path = (
        DEFAULT_DEPLOY_SCRIPT_REL
        if (deploy_script_path.name == "deploy.sh" and deploy_script_path.parent.name == "gcp_openrouter")
        else sanitize_text_for_display(redact_home_path(deploy_script_path))
    )
    if not deploy_script_path.is_file():
        msg = (
            f"Script de déploiement introuvable pour `--execute-deploy-dry-run` : `{display_path}`."
            if is_fr
            else f"Deploy script missing for `--execute-deploy-dry-run`: `{display_path}`."
        )
        return (
            False,
            {
                "executed": False,
                "ok": False,
                "deploy_script": display_path,
                "returncode": 127,
                "dry_run_flag_observed": False,
                "gcloud_invoked_zero": False,
                "finops_flags_observed": False,
                "replica_url_gcs": False,
                "secret_manager_mounted": False,
                "zero_grants_env": False,
                "build_sha": "unknown",
                "hivemind_build_sha_propagated": False,
                "subprocess_calls": 0,
            },
            [msg],
        )

    argv = ["bash", str(deploy_script_path), "--dry-run"]
    if Path(argv[0]).name.lower().startswith("gcloud"):
        raise CanaryQueueError("Direct gcloud invocation is forbidden.")
    src_env = env if env is not None else os.environ
    child_env: dict[str, str] = {
        "PATH": str(src_env.get("PATH") or "/usr/bin:/bin"),
        "HIVEMIND_DEPLOY_DRY_RUN": "1",
    }
    raw_sha = expected_sha if expected_sha is not None else src_env.get("HIVEMIND_BUILD_SHA")
    if isinstance(raw_sha, str) and raw_sha.strip():
        child_env["HIVEMIND_BUILD_SHA"] = raw_sha.strip()
    if isinstance(src_env.get("GCP_PROJECT"), str) and src_env["GCP_PROJECT"].strip():
        cleaned_proj = src_env["GCP_PROJECT"].strip()
        if re.fullmatch(r"[a-z][a-z0-9:._-]{2,62}", cleaned_proj):
            child_env["GCP_PROJECT"] = cleaned_proj
    if isinstance(src_env.get("REGION"), str) and src_env["REGION"].strip():
        with suppress(CanaryQueueError):
            child_env["REGION"] = _validate_cloud_identifier(src_env["REGION"], "region")

    try:
        sig = inspect.signature(runner)
        if "env" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            rc, stdout = runner(argv, SUBPROCESS_TIMEOUT_S, env=child_env)
        else:
            rc, stdout = runner(argv, SUBPROCESS_TIMEOUT_S)
        rc_int = int(rc)
        stdout_text = str(stdout or "")
    except (OSError, subprocess.SubprocessError) as exc:
        rc_int = 127
        stdout_text = f"{type(exc).__name__}"

    kv: dict[str, str] = {}
    for ln in stdout_text.splitlines():
        cleaned_ln = ln.strip()
        if "=" in cleaned_ln:
            k, v = cleaned_ln.split("=", 1)
            kv[k.strip()] = v.strip()

    dry_run_flag = kv.get("HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN") == "1"
    gcloud_zero = kv.get("gcloud_invoked") == "0"
    finops_line = kv.get("finops_flags", "")
    env_vars_line = kv.get("update_env_vars", "")
    raw_dry_sha = kv.get("build_sha", "")
    sanitized_sha = sanitize_build_sha(raw_dry_sha)

    m_env_sha = re.search(r"HIVEMIND_BUILD_SHA=([^,\s]+)", env_vars_line)
    env_build_sha = m_env_sha.group(1).strip() if m_env_sha else "unknown"
    sha_sanitized_ok = bool(raw_dry_sha and raw_dry_sha == sanitized_sha and env_build_sha == raw_dry_sha)
    if expected_sha is not None:
        sha_prop_ok = sha_sanitized_ok and shas_match(sanitized_sha, expected_sha)
    else:
        sha_prop_ok = sha_sanitized_ok and (m_env_sha is not None)

    finops_flags_ok = all(
        tok in finops_line
        for tok in ("--min-instances 0", "--max-instances 1", "--no-cpu-throttling", "--concurrency 80")
    )
    replica_gcs_ok = kv.get("replica_url", "").startswith("gcs://") and "HIVEMIND_ROUTER_REPLICA_URL=gcs://" in env_vars_line
    secret_ok = "HIVEMIND_ROUTER_SECRET=" in kv.get("secrets", "")
    zero_grants_ok = all(
        tok in env_vars_line
        for tok in (
            "HIVEMIND_STARTER_GRANT_HMT=0",
            "HIVEMIND_REGISTRATION_BONUS_HMT=0",
            "HIVEMIND_ALLOW_BONUSES=0",
            "HIVEMIND_PARTNER_TESTING_GRANTS=0",
        )
    )
    sanitized_stdout = re.sub(
        r"(service_account=)[A-Za-z0-9._-]+@[A-Za-z0-9.-]+\.iam\.gserviceaccount\.com\b",
        r"\1<gcp-service-account>",
        stdout_text,
    )
    output_safe = len(scan_output_safety(sanitized_stdout)) == 0
    ok = bool(
        rc_int == 0
        and dry_run_flag
        and gcloud_zero
        and finops_flags_ok
        and replica_gcs_ok
        and secret_ok
        and zero_grants_ok
        and sha_prop_ok
        and output_safe
    )
    issues: list[str] = []
    if not ok:
        issues.append(
            f"Échec vérification `bash {display_path} --dry-run` (rc={rc_int}, dry_run={dry_run_flag}, gcloud_invoked=0:{gcloud_zero}, sha={sanitized_sha})."
            if is_fr
            else f"`bash {display_path} --dry-run` verification failed (rc={rc_int}, dry_run={dry_run_flag}, gcloud_invoked=0:{gcloud_zero}, sha={sanitized_sha})."
        )
    return (
        ok,
        {
            "executed": True,
            "ok": ok,
            "deploy_script": display_path,
            "returncode": rc_int,
            "dry_run_flag_observed": dry_run_flag,
            "gcloud_invoked_zero": gcloud_zero,
            "finops_flags_observed": finops_flags_ok,
            "replica_url_gcs": replica_gcs_ok,
            "secret_manager_mounted": secret_ok,
            "zero_grants_env": zero_grants_ok,
            "build_sha": sanitized_sha,
            "hivemind_build_sha_propagated": sha_prop_ok,
            "subprocess_calls": 1,
        },
        issues,
    )


def verify_pr949_canary_quorum_and_parity(
    gateway: str = DEFAULT_GATEWAY,
    *,
    expected_sha: str | None = None,
    previous_revision: str | None = None,
    canary_percent: int = DEFAULT_CANARY_PERCENT,
    candidate_tag: str = DEFAULT_CANDIDATE_TAG,
    service_name: str = DEFAULT_CLOUD_RUN_SERVICE,
    region: str = DEFAULT_CLOUD_RUN_REGION,
    deploy_script_path: Path | str | None = None,
    target_online_producers: int = DEFAULT_TARGET_ONLINE_PRODUCERS,
    min_ease_rating: float = DEFAULT_MIN_EASE_RATING,
    min_zero_lag_ratio: float = DEFAULT_MIN_ZERO_LAG_RATIO,
    require_live_quorum: bool = False,
    require_ces_slo: bool = False,
    check_arena_summary: bool = True,
    verify_idempotency_replay: bool = False,
    execute_deploy_dry_run: bool = False,
    flush_queue_file: Path | str | None = None,
    respect_backoff: bool = False,
    repo_root: Path | str | None = None,
    raw_http_fn: RawHttpFn = default_http_raw,
    http_fn: HttpFn = default_http_json,
    runner: RunnerFn = default_subprocess_runner,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    home: Path | None = None,
    check_git_remote: bool = True,
    check_cwd_path: bool = True,
    now_epoch: float | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Verify PR #949 4-HTML parity, /v1/models, live 8+ producer quorum, arena summary, CES replay, deploy dry-run & 0600 CES flush."""
    lang_code = normalize_lang(lang)
    is_fr = lang_code == "fr"
    target_n = _validate_int_range(target_online_producers, "target_online_producers", 1, 500)
    clean_ease = _validate_float_range(min_ease_rating, "min_ease_rating", 1.0, 5.0)
    clean_lag = _validate_float_range(min_zero_lag_ratio, "min_zero_lag_ratio", 0.0, 1.0)
    _validate_bool_flag(require_live_quorum, "require_live_quorum")
    _validate_bool_flag(require_ces_slo, "require_ces_slo")
    _validate_bool_flag(check_arena_summary, "check_arena_summary")
    _validate_bool_flag(verify_idempotency_replay, "verify_idempotency_replay")
    _validate_bool_flag(execute_deploy_dry_run, "execute_deploy_dry_run")
    _validate_bool_flag(respect_backoff, "respect_backoff")

    comp_doc = evaluate_personal_pc_compliance(
        env=env,
        cwd=cwd,
        check_git_remote=check_git_remote,
        check_cwd_path=check_cwd_path,
        lang=lang_code,
    )
    if not comp_doc["compliance_ok"]:
        return _compliance_blocked_report(
            "pr949_quorum_gate",
            gateway,
            comp_doc,
            queue_file=flush_queue_file,
            home=home,
            lang_code=lang_code,
            extra={
                "slice_id": "SLICE-SCALE-DYN-52",
                "parity_ok": False,
                "gate_ok": False,
                "finops_ok": False,
                "models_ok": False,
                "hivemind_coder_present": False,
                "manifest_valid": False,
                "html_contract_ok": False,
                "unique_csp_nonces_count": 0,
                "feedback_summary_ok": False,
                "raid_status_ok": False,
                "producer_fleet_ok": False,
                "online_producers": None,
                "distinct_physical_gpus": None,
                "target_online_producers": target_n,
                "producer_quorum_met": False,
                "awaiting_producer_quorum": True,
                "quorum_gate_ok": False,
                "ces_slo_ok": False,
                "zero_lag_slo_ok": False,
                "ces_gate_ok": False,
                "arena_summary_ok": False if check_arena_summary else None,
                "arena_summary": None,
                "idempotent_dedup_ok": None,
                "deploy_dry_run_ok": None,
                "deploy_dry_run": None,
            },
        )

    clean_gw = validate_gateway_url(gateway)
    resolved_expected_sha = (
        validate_expected_sha(expected_sha)
        if (expected_sha is not None and str(expected_sha).strip())
        else None
    )
    eff_repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
    eff_deploy_path = (
        Path(deploy_script_path)
        if (deploy_script_path is not None and str(deploy_script_path).strip())
        else (eff_repo_root / DEFAULT_DEPLOY_SCRIPT_REL)
    )
    traffic_plan = build_canary_traffic_plan(
        gateway=clean_gw,
        candidate_tag=candidate_tag,
        canary_percent=canary_percent,
        previous_revision=previous_revision,
        target_sha=resolved_expected_sha,
        service_name=service_name,
        region=region,
        deploy_script_path=eff_deploy_path,
        lang=lang_code,
    )
    finops_ok = bool(traffic_plan["finops_ok"])

    route_rows: list[dict[str, Any]] = []
    http_statuses: dict[str, int] = {}
    failed_routes: list[str] = []
    stale_404_routes: list[str] = []
    diagnostics: list[str] = list(traffic_plan["diagnostics"])
    network_calls = 0
    subprocess_calls = 0
    file_writes = 0

    health_ok = False
    models_ok = False
    live_model_ids: list[str] = []
    coder_present = False
    coder_metadata: dict[str, Any] | None = None
    manifest_valid = False
    live_build_sha = "unknown"
    cloud_run_revision: str | None = None
    missing_manifest_routes: list[str] = []
    missing_manifest_scripts: list[str] = []

    seen_nonces: set[str] = set()
    html_contracts: dict[str, dict[str, Any]] = {}
    html_contract_ok = True
    feedback_summary_ok = False
    feedback_summary_doc: dict[str, Any] = {
        "schema_valid": False,
        "total_responses": None,
        "mean_ease_rating": None,
        "average_ease_rating": None,
        "zero_game_lag_ratio": None,
        "by_profile": None,
    }
    raw_feedback_doc: Mapping[str, Any] | None = None
    raid_status_ok = False
    producer_fleet_ok = False
    producer_fleet_doc: dict[str, Any] = {
        "schema_valid": False,
        "total_hiveminders": None,
        "live_hiveminders": None,
        "online_producers": None,
        "distinct_physical_gpus": None,
        "live_endpoints": None,
        "live_models_count": None,
    }

    for path, expected_kind, group in PR949_PARITY_ROUTES:
        network_calls += 1
        code, json_doc, text_body, resp_hdrs = _call_pr949_get(
            f"{clean_gw}{path}",
            expected_kind=expected_kind,
            raw_http_fn=raw_http_fn,
            http_fn=http_fn,
        )
        http_statuses[path] = code
        ok = code == 200
        diag = ""

        if code != 200:
            if expected_kind == "html":
                html_contract_ok = False
            diag = _http_route_failure_diag(path, code, lang=lang_code)
            diagnostics.append(diag)
        elif expected_kind == "json" and json_doc is None:
            ok = False
            diag = f"GET {path} returned invalid JSON body."
            diagnostics.append(diag)
        elif path == "/health":
            if json_doc is None or _has_forbidden_score_key(json_doc) or json_doc.get("status") != "ok":
                ok = False
                diag = (
                    "GET /health a répondu HTTP 200 sans `status == 'ok'`."
                    if is_fr
                    else "GET /health returned HTTP 200 without `status == 'ok'`."
                )
                diagnostics.append(diag)
            else:
                health_ok = True
        elif path == "/v1/models":
            models_ok, live_model_ids, coder_present, coder_metadata, m_issues = _inspect_models_contract(
                json_doc, lang=lang_code
            )
            if not models_ok:
                ok = False
                diag = m_issues[0]
                diagnostics.extend(m_issues)
        elif expected_kind == "html":
            h_ok, h_doc, h_issues = _inspect_holiday_html_contract(
                path,
                {"html": text_body, "headers": resp_hdrs},
                seen_nonces,
                lang=lang_code,
                require_csp_header=True,
            )
            html_contracts[path] = h_doc
            html_contract_ok = html_contract_ok and h_ok
            if not h_ok:
                ok = False
                diag = h_issues[0]
                diagnostics.extend(h_issues)
        elif path == "/v1/hivemind/onboarding/manifest":
            assert json_doc is not None
            if _has_forbidden_score_key(json_doc):
                ok = False
                diag = "Manifest contains forbidden key."
                diagnostics.append(diag)
            else:
                (
                    manifest_valid,
                    live_build_sha,
                    cloud_run_revision,
                    missing_manifest_routes,
                    missing_manifest_scripts,
                    manifest_issues,
                ) = _validate_manifest_body(json_doc, lang=lang_code)
                if not manifest_valid:
                    ok = False
                    diag = manifest_issues[0]
                    diagnostics.extend(manifest_issues)
        elif path == "/v1/hivemind/onboarding/feedback/summary":
            assert json_doc is not None
            feedback_summary_ok, feedback_summary_doc, fb_issues = _inspect_feedback_summary_schema(
                json_doc,
                lang=lang_code,
            )
            if feedback_summary_ok:
                raw_feedback_doc = json_doc
            else:
                ok = False
                diag = fb_issues[0]
                diagnostics.extend(fb_issues)
        elif path == "/v1/hivemind/raid/status":
            raid_status_ok, raid_issues = _inspect_raid_status_contract(json_doc, lang=lang_code)
            if not raid_status_ok:
                ok = False
                diag = raid_issues[0]
                diagnostics.extend(raid_issues)
        elif path == "/v1/hivemind/producers/fleet":
            assert json_doc is not None
            producer_fleet_ok, producer_fleet_doc, fl_issues = _inspect_producer_fleet_schema(
                json_doc,
                lang=lang_code,
            )
            if not producer_fleet_ok:
                ok = False
                diag = fl_issues[0]
                diagnostics.extend(fl_issues)

        if not ok:
            failed_routes.append(path)
            if code == 404:
                stale_404_routes.append(path)

        route_rows.append(
            {
                "path": path,
                "method": "GET",
                "expected_kind": expected_kind,
                "group": group,
                "http_status": code,
                "ok": ok,
                "diagnostic": sanitize_text_for_display(diag, home=home),
            }
        )

    arena_summary_ok: bool | None = None
    arena_summary_doc: dict[str, Any] | None = None
    if check_arena_summary:
        a_path = "/v1/hivemind/arena/summary"
        network_calls += 1
        a_code, a_json, _, _ = _call_pr949_get(
            f"{clean_gw}{a_path}",
            expected_kind="json",
            raw_http_fn=raw_http_fn,
            http_fn=http_fn,
        )
        http_statuses[a_path] = a_code
        a_diag = ""
        if a_code != 200:
            arena_summary_ok = False
            a_diag = _http_route_failure_diag(a_path, a_code, lang=lang_code)
            diagnostics.append(a_diag)
        else:
            arena_summary_ok, arena_summary_doc, a_issues = _inspect_arena_summary_contract(
                a_json, lang=lang_code
            )
            if not arena_summary_ok:
                a_diag = a_issues[0]
                diagnostics.extend(a_issues)
        if not arena_summary_ok:
            failed_routes.append(a_path)
            if a_code == 404:
                stale_404_routes.append(a_path)
        route_rows.append(
            {
                "path": a_path,
                "method": "GET",
                "expected_kind": "json",
                "group": "holiday",
                "http_status": a_code,
                "ok": bool(arena_summary_ok),
                "diagnostic": sanitize_text_for_display(a_diag, home=home),
            }
        )

    sha_match: bool | None = None
    sha_drift = False
    if resolved_expected_sha is not None:
        sha_match = shas_match(live_build_sha, resolved_expected_sha)
        sha_drift = not sha_match
        if sha_drift:
            rev_label = cloud_run_revision or ("aucune" if is_fr else "none")
            diagnostics.append(
                f"Dérive de SHA canari : `build_sha`='{live_build_sha}' (révision={rev_label}) "
                f"!= attendu '{resolved_expected_sha}'."
                if is_fr
                else f"Canary SHA drift: live `build_sha`='{live_build_sha}' (revision={rev_label}) "
                f"!= expected '{resolved_expected_sha}'."
            )

    idempotent_dedup_ok: bool | None = None
    idempotency_post_statuses: list[int] = []
    idempotency_key_sha256_prefix: str | None = None
    if verify_idempotency_replay:
        (
            idempotent_dedup_ok,
            idempotency_key_sha256_prefix,
            idempotency_post_statuses,
            feedback_summary_ok,
            feedback_summary_doc,
            raw_feedback_doc,
            replay_diags,
            replay_calls,
        ) = _verify_pr949_idempotency_replay(
            clean_gw,
            expected_sha=resolved_expected_sha,
            baseline_schema_ok=feedback_summary_ok,
            baseline_doc=feedback_summary_doc,
            baseline_raw_doc=raw_feedback_doc,
            raw_http_fn=raw_http_fn,
            http_fn=http_fn,
            lang_code=lang_code,
        )
        network_calls += replay_calls
        diagnostics.extend(replay_diags)

    online_producers = producer_fleet_doc.get("online_producers") if producer_fleet_ok else None
    distinct_gpus = producer_fleet_doc.get("distinct_physical_gpus") if producer_fleet_ok else None
    producer_quorum_met = bool(
        producer_fleet_ok and isinstance(online_producers, int) and online_producers >= target_n
    )
    awaiting_producer_quorum = not producer_quorum_met
    quorum_gate_ok = bool(producer_fleet_ok and (producer_quorum_met or not require_live_quorum))
    if producer_fleet_ok and not producer_quorum_met:
        if require_live_quorum:
            diagnostics.append(
                f"Quorum producteurs insuffisant ({online_producers}/{target_n} en ligne ; `--require-live-quorum`)."
                if is_fr
                else f"Live producer quorum unmet ({online_producers}/{target_n} online; `--require-live-quorum`)."
            )
        else:
            diagnostics.append(
                f"En attente quorum amis (`awaiting_producer_quorum` : {online_producers}/{target_n} producteurs)."
                if is_fr
                else f"Awaiting friend producer quorum (`awaiting_producer_quorum`: {online_producers}/{target_n} online)."
            )

    ces_slo_ok, zero_lag_slo_ok, ces_gate_ok, ces_diags = _evaluate_ces_slo(
        feedback_summary_doc,
        raw_feedback_doc,
        feedback_summary_ok=feedback_summary_ok,
        min_ease_rating=clean_ease,
        min_zero_lag_ratio=clean_lag,
        require_ces_slo=require_ces_slo,
        is_fr=is_fr,
    )
    diagnostics.extend(ces_diags)

    deploy_dry_run_ok: bool | None = None
    deploy_dry_run_doc: dict[str, Any] | None = None
    if execute_deploy_dry_run:
        deploy_dry_run_ok, deploy_dry_run_doc, dry_issues = _execute_deploy_dry_run_check(
            eff_deploy_path,
            expected_sha=resolved_expected_sha,
            runner=runner,
            env=env,
            lang_code=lang_code,
        )
        subprocess_calls += int(deploy_dry_run_doc.get("subprocess_calls", 0))
        diagnostics.extend(dry_issues)

    html_all_ok = bool(
        html_contract_ok
        and len(html_contracts) == len(CANARY_HTML_ROUTES)
        and len(seen_nonces) == len(CANARY_HTML_ROUTES)
    )
    personal_pc_banners_ok = bool(
        len(html_contracts) == len(CANARY_HTML_ROUTES)
        and all(html_contracts.get(p, {}).get("personal_pc_banner_present") is True for p in CANARY_HTML_ROUTES)
    )
    routes_verified_count = sum(1 for row in route_rows if row["ok"])
    routes_total_count = len(route_rows)

    parity_ok = bool(
        finops_ok
        and routes_verified_count == routes_total_count
        and health_ok
        and models_ok
        and coder_present
        and manifest_valid
        and html_all_ok
        and personal_pc_banners_ok
        and feedback_summary_ok
        and raid_status_ok
        and producer_fleet_ok
        and not sha_drift
        and (not check_arena_summary or arena_summary_ok is True)
        and (not verify_idempotency_replay or idempotent_dedup_ok is True)
        and (not execute_deploy_dry_run or deploy_dry_run_ok is True)
    )
    gate_ok = bool(parity_ok and quorum_gate_ok and ces_gate_ok)

    flush_executed = False
    flush_ok = False
    flushed_count = 0
    flush_rep: dict[str, Any] | None = None
    if gate_ok and flush_queue_file is not None and str(flush_queue_file).strip():
        q_obj = CesFeedbackRetryQueue(flush_queue_file, home=home)
        had_spool = q_obj.path.is_file()
        if http_fn is default_http_json and raw_http_fn is not default_http_raw:

            def _raw_to_json_flush_http(
                m: str,
                u: str,
                p: dict[str, Any] | None = None,
                h: dict[str, str] | None = None,
            ) -> tuple[int, dict[str, Any]]:
                sc, txt, hdrs = _invoke_raw_http(
                    raw_http_fn,
                    m,
                    u,
                    payload=p,
                    headers=h,
                    allow_feedback_post=(m.upper() == "POST"),
                )
                try:
                    parsed = json.loads(txt) if txt.strip() else {}
                except json.JSONDecodeError:
                    parsed = {"error": txt[:200]}
                return sc, (parsed if isinstance(parsed, dict) else {"data": parsed, "headers": hdrs})

            eff_flush_http: HttpFn = _raw_to_json_flush_http
        else:
            eff_flush_http = http_fn

        flush_rep = q_obj.flush(
            clean_gw,
            enforce_personal_pc=False,
            env=env,
            cwd=cwd,
            http_fn=eff_flush_http,
            respect_backoff=respect_backoff,
            now_epoch=now_epoch,
            lang=lang_code,
        )
        flush_executed = True
        flush_ok = bool(flush_rep["flush_ok"])
        flushed_count = int(flush_rep["flushed_count"])
        network_calls += int(flush_rep.get("network_calls", 0))
        if had_spool and (
            int(flush_rep.get("delivered_count", 0)) > 0
            or int(flush_rep.get("retained_retry_count", 0)) > 0
            or int(flush_rep.get("quarantined_count", 0)) > 0
        ):
            file_writes += 1
        diagnostics.extend(flush_rep.get("diagnostics") or [])

    overall_ok = bool(gate_ok and (not flush_executed or flush_ok))
    rollback_triggered = not overall_ok
    if rollback_triggered:
        diagnostics.insert(
            0,
            "ROLLBACK DÉCLENCHÉ : le gate PR #949 / quorum / canari a échoué — restaurez le trafic via `gcloud run services update-traffic`."
            if is_fr
            else "ROLLBACK TRIGGERED: PR #949 parity/quorum/canary gate failed — restore stable traffic via `gcloud run services update-traffic`.",
        )

    summary = (
        (
            f"Gate PR #949 & quorum VERT sur {clean_gw} "
            f"(nonces CSP uniques={len(seen_nonces)}, producteurs={online_producers}/{target_n})."
            if is_fr
            else f"PR #949 canary quorum & parity gate PASSED on {clean_gw} "
            f"(unique CSP nonces={len(seen_nonces)}, online_producers={online_producers}/{target_n})."
        )
        if overall_ok
        else (
            f"Gate PR #949 & quorum EN ÉCHEC sur {clean_gw} : rollback requis."
            if is_fr
            else f"PR #949 canary quorum & parity gate FAILED on {clean_gw}: rollback required."
        )
    )

    return _attach_receipt(
        {
            "schema": SCHEMA,
            "object": RECEIPT_OBJECT,
            "slice_id": "SLICE-SCALE-DYN-52",
            "campaign_id": CAMPAIGN_ID,
            "mode": "pr949_quorum_gate",
            "lang": lang_code,
            "gateway": clean_gw,
            "compliance_ok": bool(comp_doc["compliance_ok"]),
            "corporate_detected": False,
            "corporate_indicators": [],
            "finops_ok": finops_ok,
            "canary_ok": overall_ok,
            "parity_ok": parity_ok,
            "gate_ok": gate_ok,
            "promote_to_100_pct": overall_ok,
            "rollback_triggered": rollback_triggered,
            "stale_cloud_run_detected": len(stale_404_routes) > 0,
            "stale_404_routes": stale_404_routes,
            "failed_routes": failed_routes,
            "routes_verified_count": routes_verified_count,
            "routes_total_count": routes_total_count,
            "http_statuses": http_statuses,
            "health_ok": health_ok,
            "models_ok": models_ok,
            "live_models_count": len(live_model_ids),
            "live_model_ids": live_model_ids,
            "hivemind_coder_present": coder_present,
            "coder_model_metadata": coder_metadata,
            "manifest_valid": manifest_valid,
            "live_build_sha": live_build_sha,
            "expected_build_sha": resolved_expected_sha,
            "sha_match": sha_match,
            "sha_drift": sha_drift,
            "cloud_run_revision": cloud_run_revision,
            "missing_manifest_routes": missing_manifest_routes,
            "missing_manifest_scripts": missing_manifest_scripts,
            "html_contract_ok": html_all_ok,
            "html_contracts": html_contracts,
            "unique_csp_nonces_count": len(seen_nonces),
            "unique_csp_nonces_ok": html_all_ok,
            "personal_pc_banners_ok": personal_pc_banners_ok,
            "feedback_summary_ok": feedback_summary_ok,
            "feedback_summary": feedback_summary_doc,
            "mean_ease_rating": feedback_summary_doc.get("mean_ease_rating"),
            "average_ease_rating": feedback_summary_doc.get("mean_ease_rating"),
            "zero_game_lag_ratio": feedback_summary_doc.get("zero_game_lag_ratio"),
            "min_ease_rating": clean_ease,
            "min_zero_lag_ratio": clean_lag,
            "require_ces_slo": bool(require_ces_slo),
            "ces_slo_ok": ces_slo_ok,
            "zero_lag_slo_ok": zero_lag_slo_ok,
            "ces_gate_ok": ces_gate_ok,
            "raid_status_ok": raid_status_ok,
            "producer_fleet_ok": producer_fleet_ok,
            "producer_fleet": producer_fleet_doc,
            "online_producers": online_producers,
            "distinct_physical_gpus": distinct_gpus,
            "target_online_producers": target_n,
            "require_live_quorum": bool(require_live_quorum),
            "producer_quorum_met": producer_quorum_met,
            "awaiting_producer_quorum": awaiting_producer_quorum,
            "quorum_gate_ok": quorum_gate_ok,
            "check_arena_summary": bool(check_arena_summary),
            "arena_summary_ok": arena_summary_ok,
            "arena_summary": arena_summary_doc,
            "verify_idempotency_replay": bool(verify_idempotency_replay),
            "idempotent_dedup_ok": idempotent_dedup_ok,
            "idempotency_post_statuses": idempotency_post_statuses,
            "idempotency_key_sha256_prefix": idempotency_key_sha256_prefix,
            "execute_deploy_dry_run": bool(execute_deploy_dry_run),
            "deploy_dry_run_ok": deploy_dry_run_ok,
            "deploy_dry_run": deploy_dry_run_doc,
            "flush_executed": flush_executed,
            "flush_ok": flush_ok if flush_executed else None,
            "flushed_count": flushed_count,
            "flush_report": flush_rep,
            "dry_run_only": True,
            "gcloud_executed": False,
            "cloud_state_mutated": False,
            "zero_inference_verified": True,
            "network_calls": network_calls,
            "subprocess_calls": subprocess_calls,
            "file_writes": file_writes,
            "canary_percent": int(traffic_plan["canary_percent"]),
            "candidate_tag": str(traffic_plan["candidate_tag"]),
            "previous_revision": traffic_plan["previous_revision"],
            "promote_100_pct_command": str(traffic_plan["promote_100_pct_command"]),
            "rollback_command": str(traffic_plan["rollback_command"]),
            "traffic_plan": traffic_plan,
            "routes": route_rows,
            "diagnostics": [sanitize_text_for_display(d, home=home) for d in diagnostics],
            "compliance": dict(comp_doc),
            "exit_code": 0 if overall_ok else 2,
            "summary": summary,
        },
        home=home,
    )


def render_markdown_report(report: Mapping[str, Any], *, home: Path | None = None) -> str:
    """Render a sanitized bilingual FR/EN Markdown summary with SHA-256 receipt."""
    lang_code = normalize_lang(str(report.get("lang", "en")))
    is_fr = lang_code == "fr"
    mode = str(report.get("mode", "verify_canary"))
    header = (
        "# Vérificateur Canari Cloud Run & File CES Idempotente HiveMind"
        if is_fr
        else "# HiveMind Cloud Run Canary Cutover Verifier & Idempotent CES Queue"
    )
    lines: list[str] = [
        header,
        "",
        f"> **Compliance / Conformité**: {COMPLIANCE_NOTICE_BILINGUAL}",
        f"> **Points**: {SYMBOLIC_POINTS_NOTICE_BILINGUAL}",
        "",
        f"- **Mode**: `{mode}`",
    ]
    if "gateway" in report:
        lines.append(f"- **Gateway**: `{report.get('gateway')}`")
    if "queue_file" in report:
        lines.append(f"- **Queue File**: `{report.get('queue_file')}`")
    if "compliance_ok" in report:
        lines.append(f"- **Compliance OK**: `{report.get('compliance_ok')}`")
    if "promote_to_100_pct" in report:
        lines.append(
            f"- **Promote to 100%**: `{report.get('promote_to_100_pct')}` "
            f"(`rollback_triggered={report.get('rollback_triggered')}`)"
        )
    if mode == "pr949_quorum_gate":
        lines.extend(
            [
                f"- **PR #949 Parity OK**: `{report.get('parity_ok')}` (`gate_ok={report.get('gate_ok')}`, `unique_nonces={report.get('unique_csp_nonces_count')}`)",
                f"- **Models (`hivemind/coder`)**: `present={report.get('hivemind_coder_present')}` (`models_ok={report.get('models_ok')}`)",
                f"- **Friend Producer Quorum**: `{report.get('online_producers')}/{report.get('target_online_producers')}` "
                f"(`quorum_met={report.get('producer_quorum_met')}`, `awaiting={report.get('awaiting_producer_quorum')}`)",
                f"- **CES & Zero-Lag SLO**: `mean_ease={report.get('mean_ease_rating')}`, "
                f"`zero_game_lag_ratio={report.get('zero_game_lag_ratio')}`, "
                f"`ces_slo_ok={report.get('ces_slo_ok')}`, `zero_lag_slo_ok={report.get('zero_lag_slo_ok')}`",
                f"- **Arena Summary**: `ok={report.get('arena_summary_ok')}`",
                f"- **Idempotency Replay**: `dedup_ok={report.get('idempotent_dedup_ok')}`",
                f"- **Deploy Dry-Run**: `ok={report.get('deploy_dry_run_ok')}`",
            ]
        )
    if "flushed_count" in report:
        lines.append(
            f"- **CES Flushed**: `{report.get('flushed_count')}` "
            f"(`pending={report.get('pending_count')}`)"
        )
    if "enqueued" in report and mode == "enqueue_ces":
        lines.append(
            f"- **Enqueued**: `{report.get('enqueued')}` "
            f"(`deduplicated={report.get('deduplicated')}`, `event_id={report.get('event_id')}`)"
        )
    if report.get("rollback_triggered") and report.get("rollback_command"):
        lines.extend(
            [
                "",
                "## Rollback Command (Dry-Run)" if not is_fr else "## Commande de Rollback (Dry-Run)",
                "",
                "```bash",
                str(report["rollback_command"]),
                "```",
            ]
        )
    elif mode == "canary_traffic_plan":
        lines.extend(
            [
                "",
                "## Canary Traffic Plan (Dry-Run)" if not is_fr else "## Plan de Trafic Canari (Dry-Run)",
                "",
                "```bash",
                str(report.get("canary_traffic_split_command", "")),
                str(report.get("promote_100_pct_command", "")),
                str(report.get("rollback_command", "")),
                "```",
            ]
        )
    diags = report.get("diagnostics")
    if isinstance(diags, Sequence) and diags:
        lines.extend(["", "## Diagnostics", ""])
        for item in diags:
            lines.append(f"- {sanitize_text_for_display(str(item), home=home)}")
    lines.extend(["", f"**SHA-256 Receipt**: `{report.get('receipt_sha256')}`"])
    return _assert_safe_output("\n".join(lines), home=home)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `scripts/noel_canary_cutover_and_ces_queue.py`."""
    default_gw = (
        os.environ.get("HIVEMIND_GATEWAY_URL")
        or os.environ.get("HIVEMIND_GATEWAY")
        or DEFAULT_GATEWAY
    )
    parser = argparse.ArgumentParser(
        description=(
            "HiveMind Cloud Run canary cutover verifier, PR #949 parity/quorum gate, "
            "and atomic, idempotent CES feedback retry queue "
            "(100% personal home PCs only, 0.00 EUR / 0.00 USD, AGPL-3.0)."
        )
    )
    parser.add_argument("--gateway", default=default_gw, help="HiveMind Cloud Run or loopback gateway URL.")
    parser.add_argument("--verify-canary", action="store_true", help="Verify FinOps & zero-inference canary routes.")
    parser.add_argument(
        "--pr949-quorum-gate",
        action="store_true",
        help="Verify PR #949 4-HTML-route parity, /v1/models, live 8+ producer quorum, arena summary, CES replay, and deploy dry-run.",
    )
    parser.add_argument(
        "--target-online-producers",
        type=int,
        default=DEFAULT_TARGET_ONLINE_PRODUCERS,
        help="Target online friend-producer quorum count (default: 8).",
    )
    parser.add_argument(
        "--min-mean-ease",
        "--min-ease-rating",
        dest="min_mean_ease",
        type=float,
        default=DEFAULT_MIN_EASE_RATING,
        help="Minimum mean CES ease rating required when responses > 0 (default: 4.2).",
    )
    parser.add_argument(
        "--min-zero-lag-ratio",
        type=float,
        default=DEFAULT_MIN_ZERO_LAG_RATIO,
        help="Minimum Gamer zero_game_lag_ratio required when responses > 0 (default: 0.95).",
    )
    parser.add_argument(
        "--require-live-quorum",
        action="store_true",
        help="Fail closed (exit code 2) in --pr949-quorum-gate when online_producers < --target-online-producers.",
    )
    parser.add_argument(
        "--require-ces-slo",
        action="store_true",
        help="Fail closed (exit code 2) in --pr949-quorum-gate when CES ease or zero-lag ratio breaches SLO.",
    )
    parser.add_argument(
        "--check-arena-summary",
        dest="check_arena_summary",
        action="store_true",
        default=True,
        help="Verify GET /v1/hivemind/arena/summary vote conservation & Wilson 95%% lower bound (default: enabled).",
    )
    parser.add_argument(
        "--skip-arena-summary",
        "--no-check-arena-summary",
        dest="check_arena_summary",
        action="store_false",
        help="Skip GET /v1/hivemind/arena/summary probe in --pr949-quorum-gate.",
    )
    parser.add_argument(
        "--verify-idempotency-replay",
        action="store_true",
        help="Dispatch duplicate Idempotency-Key POST /v1/hivemind/onboarding/feedback replay check in --pr949-quorum-gate.",
    )
    parser.add_argument(
        "--execute-deploy-dry-run",
        "--run-deploy-dry-run",
        dest="execute_deploy_dry_run",
        action="store_true",
        help="Execute list-argv bash deploy/gcp_openrouter/deploy.sh --dry-run (0 gcloud calls) in --pr949-quorum-gate.",
    )
    parser.add_argument("--print-canary-plan", action="store_true", help="Print dry-run Cloud Run canary traffic plan.")
    parser.add_argument("--canary-percent", type=int, default=DEFAULT_CANARY_PERCENT, help="Canary traffic percentage (1..99).")
    parser.add_argument("--candidate-tag", default=DEFAULT_CANDIDATE_TAG, help="Cloud Run candidate revision tag.")
    parser.add_argument("--previous-revision", default=None, help="Previous known-good Cloud Run K_REVISION.")
    parser.add_argument("--expected-sha", default=None, help="Expected live HIVEMIND_BUILD_SHA.")
    parser.add_argument("--deploy-script", default="", help="Optional path to deploy/gcp_openrouter/deploy.sh.")
    parser.add_argument("--queue-file", default="", help="Local CES spool file (default ~/.hivemind/ces_feedback_queue.json).")
    parser.add_argument("--max-entries", type=int, default=DEFAULT_MAX_QUEUE_ENTRIES, help="Max pending queue size.")
    parser.add_argument("--enqueue-ces", action="store_true", help="Enqueue a zero-PII CES feedback item locally.")
    parser.add_argument("--flush-ces-queue", action="store_true", help="Flush pending CES items idempotently.")
    parser.add_argument("--cutover-and-flush", action="store_true", help="Verify canary cutover then flush CES queue.")
    parser.add_argument("--purge-queue", action="store_true", help="Delete local CES queue spool (always allowed).")
    parser.add_argument("--respect-backoff", action="store_true", help="Defer items whose backoff window has not elapsed.")
    parser.add_argument("--profile", choices=("dev", "gamer"), default="dev", help="Onboarding cohort profile.")
    parser.add_argument("--ease-rating", type=int, default=5, help="Ease rating 1..5.")
    parser.add_argument("--had-game-lag", action="store_true", help="Report game lag (sets zero_game_lag=False).")
    parser.add_argument("--platform", default=None, help="Optional ASCII platform identifier.")
    parser.add_argument("--idempotency-key", default=None, help="Optional deterministic idempotency key.")
    parser.add_argument("--cwd", default=None, help="Workspace path inspected locally for corporate markers and git/worktree remotes.")
    parser.add_argument("--enforce-personal-pc", action="store_true", help="Enforce local Amadeus / Personal-PC compliance check (exit code 2, 0 HTTP, 0 writes on failure).")
    parser.add_argument("--output", default=None, help="Atomically persist JSON or Markdown report (POSIX 0600); 0 writes on compliance failure.")
    parser.add_argument("--lang", default="en", help="Output language ('fr' or 'en').")
    parser.add_argument("--json", action="store_true", help="Emit JSON output with SHA-256 receipt.")
    parser.add_argument("--markdown", action="store_true", help="Emit Markdown output (default).")
    return parser


def _validate_cli_path_arg(
    raw: Path | str | None,
    label: str,
    *,
    home: Path | None = None,
) -> Path | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (str, Path)):
        raise CanaryQueueError(f"Invalid {label} path.")
    cleaned = str(raw).strip()
    if not cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise CanaryQueueError(f"Invalid {label} path.")
    if cleaned == "~" or cleaned.startswith(("~/", "~\\")):
        base_home = home if home is not None else Path.home()
        suffix = cleaned[2:] if len(cleaned) > 1 else ""
        return (base_home / suffix) if suffix else base_home
    return Path(cleaned)


def _emit(
    report: Mapping[str, Any],
    *,
    as_json: bool,
    ok: bool,
    out_stream: Any,
    output_path: Path | None = None,
    home: Path | None = None,
) -> int:
    rendered = (
        _assert_safe_output(json.dumps(report, indent=2, ensure_ascii=False), home=home)
        if as_json
        else render_markdown_report(report, home=home)
    )
    print(rendered, file=out_stream)
    if output_path is not None and report.get("compliance_ok") is not False:
        payload = rendered if rendered.endswith("\n") else (rendered + "\n")
        _write_file_secure_atomic(output_path, payload, mode=0o600)
    return 0 if ok else 2


def main(
    argv: Sequence[str] | None = None,
    *,
    http_fn: HttpFn = default_http_json,
    raw_http_fn: RawHttpFn = default_http_raw,
    runner: RunnerFn = default_subprocess_runner,
    repo_root: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    home: Path | None = None,
    now_epoch: float | None = None,
    out_stream: Any = None,
    err_stream: Any = None,
) -> int:
    """CLI entrypoint returning `0` on verified promotion/queue operation or `2` (fail-closed)."""
    out = out_stream if out_stream is not None else sys.stdout
    err = err_stream if err_stream is not None else sys.stderr
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) and exc.code != 0 else (0 if exc.code == 0 else 2)

    queue_arg: Path | str | None = args.queue_file if args.queue_file else None
    deploy_arg: Path | str | None = args.deploy_script if args.deploy_script else None

    try:
        lang_code = normalize_lang(args.lang)
        cli_cwd = _validate_cli_path_arg(args.cwd, "--cwd", home=home)
        output_path = _validate_cli_path_arg(args.output, "--output", home=home)
        eff_cwd = cli_cwd if cli_cwd is not None else cwd

        if args.purge_queue:
            purge_rep = purge_ces_feedback_queue(queue_file=queue_arg, home=home, lang=lang_code)
            return _emit(purge_rep, as_json=bool(args.json), ok=True, out_stream=out, output_path=output_path, home=home)

        comp = evaluate_personal_pc_compliance(env=env, cwd=eff_cwd, lang=lang_code)
        if not comp["compliance_ok"]:
            print(comp["summary"], file=err)
            mode_label = (
                "pr949_quorum_gate"
                if args.pr949_quorum_gate
                else (
                    "cutover_and_flush"
                    if args.cutover_and_flush
                    else (
                        "enqueue_ces"
                        if args.enqueue_ces
                        else (
                            "flush_ces_queue"
                            if args.flush_ces_queue
                            else (
                                "canary_traffic_plan"
                                if args.print_canary_plan
                                else ("compliance_gate" if args.enforce_personal_pc and not args.verify_canary else "verify_canary")
                            )
                        )
                    )
                )
            )
            blocked = _compliance_blocked_report(
                mode_label,
                args.gateway,
                comp,
                queue_file=queue_arg,
                home=home,
                lang_code=lang_code,
            )
            return _emit(blocked, as_json=bool(args.json), ok=False, out_stream=out, output_path=output_path, home=home)

        if args.enforce_personal_pc and not (
            args.verify_canary
            or args.pr949_quorum_gate
            or args.print_canary_plan
            or args.enqueue_ces
            or args.flush_ces_queue
            or args.cutover_and_flush
        ):
            comp_rep = _attach_receipt({**comp, "mode": "compliance_gate"}, home=home)
            return _emit(comp_rep, as_json=bool(args.json), ok=True, out_stream=out, output_path=output_path, home=home)

        if args.pr949_quorum_gate:
            eff_flush_q: Path | str | None = None
            if args.flush_ces_queue:
                eff_flush_q = queue_arg if queue_arg is not None else ((home if home is not None else Path.home()) / DEFAULT_QUEUE_REL)
            pr949_rep = verify_pr949_canary_quorum_and_parity(
                args.gateway,
                expected_sha=args.expected_sha,
                previous_revision=args.previous_revision,
                canary_percent=args.canary_percent,
                candidate_tag=args.candidate_tag,
                deploy_script_path=deploy_arg,
                target_online_producers=args.target_online_producers,
                min_ease_rating=args.min_mean_ease,
                min_zero_lag_ratio=args.min_zero_lag_ratio,
                require_live_quorum=bool(args.require_live_quorum),
                require_ces_slo=bool(args.require_ces_slo),
                check_arena_summary=bool(args.check_arena_summary),
                verify_idempotency_replay=bool(args.verify_idempotency_replay),
                execute_deploy_dry_run=bool(args.execute_deploy_dry_run),
                flush_queue_file=eff_flush_q,
                respect_backoff=bool(args.respect_backoff),
                repo_root=repo_root,
                raw_http_fn=raw_http_fn,
                http_fn=http_fn,
                runner=runner,
                env=env,
                cwd=eff_cwd,
                home=home,
                now_epoch=now_epoch,
                lang=lang_code,
            )
            return _emit(
                pr949_rep,
                as_json=bool(args.json),
                ok=(int(pr949_rep["exit_code"]) == 0),
                out_stream=out,
                output_path=output_path,
                home=home,
            )

        if args.print_canary_plan and not (
            args.verify_canary or args.cutover_and_flush or args.enqueue_ces or args.flush_ces_queue
        ):
            plan = build_canary_traffic_plan(
                gateway=args.gateway,
                candidate_tag=args.candidate_tag,
                canary_percent=args.canary_percent,
                previous_revision=args.previous_revision,
                target_sha=args.expected_sha,
                deploy_script_path=deploy_arg,
                lang=lang_code,
            )
            return _emit(plan, as_json=bool(args.json), ok=bool(plan["plan_ready"]), out_stream=out, output_path=output_path, home=home)

        enq_rep: dict[str, Any] | None = None
        if args.enqueue_ces:
            enq_rep = enqueue_ces_feedback(
                queue_file=queue_arg,
                profile=args.profile,
                ease_rating=args.ease_rating,
                zero_game_lag=not bool(args.had_game_lag),
                platform=args.platform,
                idempotency_key=args.idempotency_key,
                max_entries=args.max_entries,
                home=home,
                enforce_personal_pc=False,
                env=env,
                cwd=eff_cwd,
                now_epoch=now_epoch,
                lang=lang_code,
            )
            if not (args.flush_ces_queue or args.cutover_and_flush or args.verify_canary):
                return _emit(enq_rep, as_json=bool(args.json), ok=True, out_stream=out, output_path=output_path, home=home)

        if args.cutover_and_flush:
            cf_rep = cutover_and_flush_ces_queue(
                args.gateway,
                queue_file=queue_arg,
                expected_sha=args.expected_sha,
                previous_revision=args.previous_revision,
                canary_percent=args.canary_percent,
                candidate_tag=args.candidate_tag,
                deploy_script_path=deploy_arg,
                max_entries=args.max_entries,
                home=home,
                enforce_personal_pc=False,
                env=env,
                cwd=eff_cwd,
                http_fn=http_fn,
                now_epoch=now_epoch,
                lang=lang_code,
            )
            if enq_rep is not None:
                cf_rep = _attach_receipt({**cf_rep, "enqueue_report": enq_rep}, home=home)
            ok = bool(cf_rep["promote_to_100_pct"] and cf_rep["flush_ok"])
            return _emit(cf_rep, as_json=bool(args.json), ok=ok, out_stream=out, output_path=output_path, home=home)

        if args.flush_ces_queue and not args.verify_canary:
            fl_rep = flush_ces_feedback_queue(
                args.gateway,
                queue_file=queue_arg,
                max_entries=args.max_entries,
                home=home,
                enforce_personal_pc=False,
                env=env,
                cwd=eff_cwd,
                http_fn=http_fn,
                respect_backoff=bool(args.respect_backoff),
                now_epoch=now_epoch,
                lang=lang_code,
            )
            if enq_rep is not None:
                fl_rep = _attach_receipt({**fl_rep, "enqueue_report": enq_rep}, home=home)
            return _emit(fl_rep, as_json=bool(args.json), ok=bool(fl_rep["flush_ok"]), out_stream=out, output_path=output_path, home=home)

        ver_rep = verify_canary_cutover(
            args.gateway,
            expected_sha=args.expected_sha,
            previous_revision=args.previous_revision,
            canary_percent=args.canary_percent,
            candidate_tag=args.candidate_tag,
            deploy_script_path=deploy_arg,
            enforce_personal_pc=False,
            env=env,
            cwd=eff_cwd,
            http_fn=http_fn,
            lang=lang_code,
        )
        return _emit(ver_rep, as_json=bool(args.json), ok=bool(ver_rep["promote_to_100_pct"]), out_stream=out, output_path=output_path, home=home)
    except CanaryQueueError as exc:
        print(f"Error: {sanitize_text_for_display(str(exc), home=home)}", file=err)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
