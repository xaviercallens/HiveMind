# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""OpenAI-compatible FastAPI gateway of the HiveMind OpenRouter.

Consumers call ``/v1/chat/completions`` with a ``Bearer hm-...`` key; the gateway clears the per-model market
(:func:`hivemind.router.market.clear_market`), picks a live producer by smooth weighted round-robin, forwards the
request, meters the usage defensively (a producer can never bill more than the bytes that actually crossed the wire)
and settles in HMT through :class:`hivemind.router.accounts.RouterStore`.

Security notes
--------------
* API keys, admin keys and prompt text are never logged; log lines carry request ids, model ids and status only.
* Producer endpoints must be ``https`` with only globally routable addresses (SSRF guard); the check runs at
  heartbeat time and again immediately before every forward.
* Registration is rate limited in memory (10 / minute / client address). Behind a proxy run uvicorn with
  ``--proxy-headers --forwarded-allow-ips`` so ``request.client`` is the real caller.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import socket
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    StreamingResponse,
)
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from hivemind.core.expert_registry import (
    LIVE as EXPERT_LIVE,
)
from hivemind.core.expert_registry import (
    SHADOW as EXPERT_SHADOW,
)
from hivemind.core.expert_registry import (
    AdapterBaseMismatchError,
    ExpertRecord,
    ExpertRegistry,
    GateNotPassedError,
    HierarchicalExpertRouter,
    IllegalTransitionError,
)
from hivemind.router import forwarded_client as _forwarded_client
from hivemind.router.accounts import (
    LEGACY_KNOWN_USERS,
    Account,
    DuplicateOpenTrainerRound,
    DuplicateRequest,
    HandleTaken,
    InsufficientBalance,
    InvalidCredentials,
    ProducerRecord,
    ReservedHandle,
    RouterStore,
    TooManyEndpoints,
    TooManyHolds,
    TooManyOpenTrainerNodes,
    UnknownAccount,
    fit_loaded_models,
)
from hivemind.router.blind_ab_arena import (
    BlindArenaCollector,
    blind_ab_arena_csp,
    pick_arena_language,
    render_blind_ab_arena_page,
)
from hivemind.router.catalog import PREWIRED_PARTNER_MODELS, catalog_payload, normalize_model_alias
from hivemind.router.google_auth import GoogleAuthError, GoogleIdTokenVerifier
from hivemind.router.join_page import join_content_security_policy, pick_language, render_join_page
from hivemind.router.market import (
    MECHANISM_NO_TRADE,
    ConsumerBid,
    FeePolicy,
    MarketEquilibrium,
    ProducerOffer,
    certify,
    clear_market,
)
from hivemind.router.oidc_auth import OidcAuthError, OidcIdTokenVerifier
from hivemind.router.portal_page import portal_content_security_policy, render_portal_page
from hivemind.router.quick_join_page import (
    OnboardingFeedbackCollector,
    quick_join_csp,
    render_quick_join_page,
)
from hivemind.router.raid_noel_page import (
    build_raid_noel_status,
    pick_raid_language,
    raid_noel_csp,
    render_raid_noel_page,
)
from hivemind.router.signup_page import content_security_policy, render_signup_page
from hivemind.router.usage_capture import classify_prompt_intent_and_language, detect_client_sdk
from hivemind.security._exceptions import SwarmSecurityViolationError

LOGGER = logging.getLogger("hivemind.router.gateway")

MODEL_PREFIX = "hivemind/"
AUTO_MODEL = "auto"
PRODUCER_TTL_S = 120.0
_ALLOWED_ONBOARDING_SCRIPTS: frozenset[str] = frozenset(
    {
        "hivemind_boinc_idle_worker.py",
        "hivemind_connect.py",
        "hivemind_doctor.py",
        "hivemind_quickstart.py",
        "hivemind_producer_agent.py",
        "hivemind_producer_shield.py",
        "hivemind_producer_autostart.py",
        "hivemind_volunteer_config.py",
        "hivemind_volunteer_preflight.py",
        "hivemind_opentrainer_agent.py",
        "join_hivemind.ps1",
        "noel_canary_cohort_rehearsal.py",
        "noel_cloud_run_parity_gate.py",
        "noel_gamer_whisper_selftest.py",
        "noel_post_setup_probe.py",
        "noel_scale_load_harness.py",
        "noel_vscode_autoconfig.py",
    }
)
_SAFE_ONBOARDING_SCRIPT_RE = re.compile(r"^[A-Za-z0-9_]+\.(?:py|ps1)$")
_ONBOARDING_SCRIPT_CACHE_LOCK = threading.Lock()
_ONBOARDING_SCRIPT_CACHE: dict[Path, tuple[int, int, bytes, str]] = {}
_HOLIDAY_ONBOARDING_ROUTES: tuple[str, ...] = (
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
_BUILD_SHA_RE = re.compile(r"^[A-Za-z0-9]{6,64}$")
_CLOUD_RUN_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SECRET_VALUE_MARKERS: tuple[str, ...] = ("secret", "token", "password", "passwd", "apikey", "bearer", "aiza")


def _sanitize_build_sha(raw: str | None) -> str:
    """Sanitize HIVEMIND_BUILD_SHA to a clean alphanumeric/hex string or 'unknown' without leaking secrets."""
    cleaned = (raw or "").strip()
    low = cleaned.lower()
    if not cleaned or low == "unknown" or not _BUILD_SHA_RE.fullmatch(cleaned) or any(m in low for m in _SECRET_VALUE_MARKERS):
        return "unknown"
    return low


def _sanitize_cloud_run_revision(raw: str | None) -> str | None:
    """Sanitize K_REVISION to a safe Cloud Run revision identifier or None."""
    cleaned = (raw or "").strip()
    low = cleaned.lower()
    if (
        not cleaned
        or not _CLOUD_RUN_REVISION_RE.fullmatch(cleaned)
        or low.startswith(("hm-", "hm_live_", "sk-", "ghp_"))
        or any(m in low for m in _SECRET_VALUE_MARKERS)
    ):
        return None
    return cleaned


def build_onboarding_manifest(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Build zero-PII Cloud Run holiday onboarding parity manifest from sanitized environment metadata."""
    eff_env = os.environ if env is None else env
    return {
        "object": "hivemind.onboarding.manifest",
        "campaign_id": "noel-2026-easy-onboard",
        "status": "ok",
        "build_sha": _sanitize_build_sha(eff_env.get("HIVEMIND_BUILD_SHA")),
        "cloud_run_revision": _sanitize_cloud_run_revision(eff_env.get("K_REVISION")),
        "holiday_routes": sorted(_HOLIDAY_ONBOARDING_ROUTES),
        "downloadable_scripts": sorted(_ALLOWED_ONBOARDING_SCRIPTS),
        "personal_pc_only": True,
        "financial_promise": "0.00 EUR / 0.00 USD",
    }


def resolve_onboarding_script(
    script_name: str,
    *,
    search_dirs: Sequence[Path] | None = None,
) -> tuple[bytes, str, str]:
    """Validate an allowlisted onboarding script and return ``(raw_bytes, media_type, sha256_hex)``."""
    if (
        not isinstance(script_name, str)
        or "\x00" in script_name
        or "/" in script_name
        or "\\" in script_name
        or ".." in script_name
        or not _SAFE_ONBOARDING_SCRIPT_RE.fullmatch(script_name)
        or script_name not in _ALLOWED_ONBOARDING_SCRIPTS
    ):
        raise RouterError(404, "Unknown onboarding script.", "not_found_error", "not_found")

    router_dir = Path(__file__).resolve().parent
    repo_root = router_dir.parents[2]
    dirs = (repo_root / "scripts", Path("/app/scripts"), router_dir) if search_dirs is None else tuple(search_dirs)
    media_type = "text/plain; charset=utf-8" if script_name.endswith(".ps1") else "text/x-python; charset=utf-8"

    for candidate_dir in dirs:
        if not candidate_dir.is_dir():
            continue
        resolved_dir = candidate_dir.resolve()
        sp = (resolved_dir / script_name).resolve()
        if sp.parent != resolved_dir or not sp.is_file():
            continue
        st = sp.stat()
        with _ONBOARDING_SCRIPT_CACHE_LOCK:
            cached = _ONBOARDING_SCRIPT_CACHE.get(sp)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                return cached[2], media_type, cached[3]
        raw_bytes = sp.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        with _ONBOARDING_SCRIPT_CACHE_LOCK:
            _ONBOARDING_SCRIPT_CACHE[sp] = (st.st_mtime_ns, len(raw_bytes), raw_bytes, digest)
        return raw_bytes, media_type, digest

    raise RouterError(404, "Script file not present on server.", "not_found_error", "not_found")
ENDPOINT_COOLDOWN_S = 10.0  # after a failed request an endpoint is tried last for this long (MVP criterion A1: failover without paying a failed attempt first)
PRODUCER_TIMEOUT_S = 120.0
DEFAULT_COLD_START_WAIT_BUDGET_S = 20.0  # forward to a known-unloaded model only when it is expected to load within this
DEFAULT_COLD_START_S = 60.0  # assumed load time of a model reported not loaded without a cold_start_s estimate
MAX_COLD_START_S = 600.0
MAX_GPU_VRAM_MIB = 1_048_576  # 1 TiB: anything above is a typo or a lie
MAX_CONTEXT_TOKENS: int = 16_777_216  # sanity ceiling on a producer's self-declared context window
WARMUP_MIN_INTERVAL_S = 30.0
DEFAULT_MAX_TOKENS = 1024
REGISTER_LIMIT = 10
REGISTER_WINDOW_S = 60.0
LOGIN_LIMIT = 10  # password logins per client per window: slows online password guessing
LOGIN_WINDOW_S = 60.0
AMCP_PUBLISH_LIMIT = 30  # bus events per account per window: the bus is for coordination, not bulk traffic
AMCP_PUBLISH_WINDOW_S = 60.0
OPENTRAINER_DELTA_LIMIT = 20  # delta submissions per account per window: each accepted one adds to the public contributive-hub totals
USAGE_CAPTURE_TTL_S = 60.0  # the anonymous usage-capture summary is recomputed at most once per window bucket per this many seconds
CAMPAIGN_POLL_LIMIT = 20  # poll votes per account per window: every vote writes a never-pruned bus event, so it needs the same guard as /amcp/publish
MAX_BODY_BYTES = 4_000_000
MAX_PRICE_CEILING = 1_000.0
MAX_PRODUCER_RESPONSE_BYTES = 8_000_000
MAX_SSE_LINE_BYTES = 1_000_000
PRODUCER_DEADLINE_S = 300.0
MAX_PRODUCER_CAPACITY_1K = 100_000.0
PROMPT_TOKEN_FACTOR = 2
MARKET_CACHE_EPOCH_S = 10.0
LIMIT_FIELDS: tuple[str, ...] = ("max_completion_tokens", "max_tokens")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")

Clock = Callable[[], float]
Resolver = Callable[[str], Sequence[str]]


class RouterError(Exception):
    """An error rendered in the OpenAI error shape ``{"error": {"message", "type", "code"}}``."""

    def __init__(self, status: int, message: str, error_type: str, code: str, headers: Mapping[str, str] | None = None) -> None:
        super().__init__(message)
        self.headers = dict(headers) if headers else None
        self.status = status
        self.message = message
        self.error_type = error_type
        self.code = code


def _error_response(status: int, message: str, error_type: str, code: str, headers: Mapping[str, str] | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": error_type, "code": code}}, headers=dict(headers) if headers else None)


def model_loading_error(model_id: str, cold_start_s: float) -> RouterError:
    """HTTP 503 ``model_loading`` with ``Retry-After``: the model is not resident and the expected load time is stated."""
    wait = max(1, math.ceil(cold_start_s))
    return RouterError(
        503,
        f"The model '{model_id}' is not loaded on any producer right now; it is being loaded, expected cold start about {wait} s. "
        f"Retry in {wait} s. You were not charged.",
        "service_unavailable",
        "model_loading",
        {"Retry-After": str(wait)},
    )


# ---------------------------------------------------------------------------------------------------------
# pure helpers: metering, text extraction, SSRF guard, scheduling
# ---------------------------------------------------------------------------------------------------------


def estimate_tokens(num_bytes: int) -> int:
    """Conservative token estimate (4 bytes per token) used only when a producer reports no usage."""
    return (max(0, num_bytes) + 3) // 4


RECOUNT_SLACK = 1.25  # allowed excess over the gateway's own token count (special tokens, tokenizer version drift)


class TokenCounter:
    """Counts completion tokens with the served model's own tokenizer, when the gateway has it.

    Tokenizer files come from ``HIVEMIND_TOKENIZER_DIR``: one Hugging Face ``tokenizer.json`` per public model id, named
    after the id with ``/`` replaced by ``__`` (for example ``hivemind__crowd-v1.json``). A model without a file, or a
    missing ``tokenizers`` package, gives ``None`` and billing falls back to the byte cap.
    """

    def __init__(self, directory: str | os.PathLike[str] | None = None):
        raw = directory if directory is not None else os.environ.get("HIVEMIND_TOKENIZER_DIR", "")
        self.directory = Path(raw) if raw else None
        self._cache: dict[str, Any] = {}

    def _tokenizer(self, model_id: str) -> Any:
        if self.directory is None or not model_id:
            return None
        if model_id not in self._cache:
            path = self.directory / (model_id.replace("/", "__") + ".json")
            tok = None
            if path.is_file():
                try:
                    from tokenizers import Tokenizer

                    tok = Tokenizer.from_file(str(path))
                except Exception:  # noqa: BLE001 - a broken file must not break billing; fall back to bytes
                    tok = None
            self._cache[model_id] = tok
        return self._cache[model_id]

    def count(self, model_id: str, text: str) -> int | None:
        tok = self._tokenizer(model_id)
        if tok is None:
            return None
        return len(tok.encode(text or "", add_special_tokens=False).ids)


def meter_usage(
    reported_prompt: int, reported_completion: int, prompt_bytes: int, completion_bytes: int, max_tokens: int | None,
    counted_completion: int | None = None,
) -> tuple[int, int, int]:
    """Anti-inflation metering: returns ``(prompt_tokens, completion_tokens, billed_tokens)``.

    A token is at least one UTF-8 byte, so the prompt part is capped by ``PROMPT_TOKEN_FACTOR`` times the 4-bytes-per-token
    estimate (and never more than the prompt bytes) and the completion part by the completion bytes and by
    ``max_tokens`` (``DEFAULT_MAX_TOKENS`` when the consumer set none, so billing stays inside the checked reserve).
    Hence ``billed <= min(reported_prompt + reported_completion, prompt_bytes + completion_bytes)``.

    With ``counted_completion`` (the gateway's own count with the model's tokenizer), the completion part is also capped
    at ``ceil(RECOUNT_SLACK * counted_completion)``: the byte cap alone lets a producer overstate by the bytes-per-token
    ratio (about 4x for English, MVP criterion E2).
    """
    prompt_cap = min(int(prompt_bytes), estimate_tokens(int(prompt_bytes)) * PROMPT_TOKEN_FACTOR)
    prompt = max(0, min(int(reported_prompt), prompt_cap))
    completion = max(0, min(int(reported_completion), int(completion_bytes)))
    completion = min(completion, max(0, DEFAULT_MAX_TOKENS if max_tokens is None else int(max_tokens)))
    if counted_completion is not None:
        completion = min(completion, math.ceil(RECOUNT_SLACK * max(0, int(counted_completion))))
    return prompt, completion, prompt + completion


def _part_text(part: object) -> str:
    if isinstance(part, str):
        return part
    if isinstance(part, dict):
        text = part.get("text")
        return text if isinstance(text, str) else json.dumps(part, sort_keys=True, separators=(",", ":"))
    return ""


def content_text(content: object) -> str:
    """Flatten an OpenAI message ``content`` (string or list of parts) to text."""
    if isinstance(content, list):
        return "".join(_part_text(p) for p in content)
    return _part_text(content)


# Only these top-level request fields reach a producer. Anything else (legacy functions, vendor extras such as
# documents or chat_template, response_format schemas) could carry unmetered prompt material, so it is dropped.
FORWARDED_REQUEST_FIELDS: frozenset[str] = frozenset({
    "model", "messages", "stream", "stream_options", "temperature", "top_p", "stop", "seed", "tools", "tool_choice",
    "presence_penalty", "frequency_penalty", "max_tokens", "max_completion_tokens", "user", "options",
})


# Reasoning models (the moe-general tier) think before they answer and the thinking counts against max_tokens, so a consumer
# must be able to ask for less of it, or for none at all ("none" is how Ollama's OpenAI endpoint turns thinking off).
# Only these exact values are forwarded.
REASONING_EFFORTS: frozenset[str] = frozenset({"none", "low", "medium", "high"})


def prompt_byte_count(body: Mapping[str, Any]) -> int:
    """UTF-8 bytes of everything the consumer sent as prompt: message contents, tool calls and tool definitions."""
    total = 0
    messages = body.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            total += len(content_text(message.get("content")).encode("utf-8"))
            if message.get("tool_calls"):
                total += len(json.dumps(message["tool_calls"], sort_keys=True).encode("utf-8"))
    if body.get("tools"):
        total += len(json.dumps(body["tools"], sort_keys=True).encode("utf-8"))
    return total


def _message_text(message: object) -> str:
    """Text generated by the model in a response ``message`` or a stream ``delta``."""
    if not isinstance(message, dict):
        return ""
    pieces = [content_text(message.get("content"))]
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str):
            pieces.append(value)
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict):
                for key in ("name", "arguments"):
                    value = function.get(key)
                    if isinstance(value, str):
                        pieces.append(value)
    return "".join(pieces)


def completion_text(payload: Mapping[str, Any], *, delta: bool) -> str:
    """Text generated in a chat completion (``delta=False``) or one stream chunk (``delta=True``), as metered in bytes."""
    parts: list[str] = []
    choices = payload.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if isinstance(choice, dict):
                parts.append(_message_text(choice.get("delta" if delta else "message")))
                if not delta and isinstance(choice.get("text"), str):
                    parts.append(choice["text"])
    return "".join(parts)


def completion_byte_count(payload: Mapping[str, Any], *, delta: bool) -> int:
    """UTF-8 bytes generated in a chat completion (``delta=False``) or in one stream chunk (``delta=True``)."""
    total = 0
    choices = payload.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if isinstance(choice, dict):
                total += len(_message_text(choice.get("delta" if delta else "message")).encode("utf-8"))
                if not delta and isinstance(choice.get("text"), str):
                    total += len(choice["text"].encode("utf-8"))
    return total


def has_completion_choice(payload: Mapping[str, Any]) -> bool:
    """True when the payload carries at least one choice with a message (or text) and a finish_reason."""
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        has_body = isinstance(choice.get("message"), dict) or isinstance(choice.get("text"), str)
        if has_body and choice.get("finish_reason") is not None:
            return True
    return False


def request_token_limit(body: Mapping[str, Any]) -> int:
    """The single output limit billing and forwarding both use: the minimum of every limit field present.

    ``None`` (or a missing field) everywhere means ``DEFAULT_MAX_TOKENS``; a present field that is null, boolean,
    non-integer or below 1 is rejected, so no field can raise the producer's limit above the billed one.
    """
    limits: list[int] = []
    for name in LIMIT_FIELDS:
        if name in body:
            value = body[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise RouterError(400, f"'{name}' must be a positive integer.", "invalid_request_error", "invalid_request")
            limits.append(value)
    for name in ("n", "best_of"):
        value = body.get(name)
        if value is not None and (isinstance(value, bool) or value != 1):
            raise RouterError(400, f"'{name}' other than 1 is not supported.", "invalid_request_error", "invalid_request")
    return min(limits) if limits else DEFAULT_MAX_TOKENS


class UpstreamLimitError(Exception):
    """A producer exceeded the response size, line length or wall-clock budget."""


def read_limited(response: httpx.Response, *, max_bytes: int, deadline: float) -> bytes:
    """Read a whole producer body, aborting above ``max_bytes`` or after the monotonic ``deadline``."""
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > max_bytes:
            raise UpstreamLimitError("producer response too large")
        if time.monotonic() > deadline:
            raise UpstreamLimitError("producer response too slow")
        chunks.append(chunk)
    return b"".join(chunks)


def limited_lines(response: httpx.Response, *, max_bytes: int, max_line: int, deadline: float) -> Iterator[str]:
    """Yield decoded lines of a producer stream; abort on an over-long line, too many bytes or a missed deadline."""
    buffer = b""
    total = 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > max_bytes:
            raise UpstreamLimitError("producer stream too large")
        if time.monotonic() > deadline:
            raise UpstreamLimitError("producer stream too slow")
        buffer += chunk
        while True:
            newline = buffer.find(b"\n")
            if newline < 0:
                break
            line, buffer = buffer[:newline], buffer[newline + 1 :]
            if len(line) > max_line:
                raise UpstreamLimitError("producer stream line too long")
            yield line.decode("utf-8", errors="replace").rstrip("\r")
        if len(buffer) > max_line:
            raise UpstreamLimitError("producer stream line too long")
    if buffer:
        yield buffer.decode("utf-8", errors="replace").rstrip("\r")


def _usage_pair(payload: Mapping[str, Any]) -> tuple[int, int] | None:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if isinstance(prompt, bool) or isinstance(completion, bool):
        return None
    if isinstance(prompt, (int, float)) and isinstance(completion, (int, float)) and prompt >= 0 and completion >= 0:
        return int(prompt), int(completion)
    return None


def _default_resolver(host: str) -> list[str]:
    clean_host = (host or "").strip()
    if not clean_host:
        return []
    infos = socket.getaddrinfo(clean_host, None, type=socket.SOCK_STREAM)
    resolved: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        if sockaddr and sockaddr[0]:
            resolved.add(str(sockaddr[0]))
    return sorted(resolved)


_NAT64_PREFIX = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL_PREFIX = ipaddress.ip_network("64:ff9b:1::/48")


def _embedded_ipv4(address: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    """The IPv4 address an IPv6 form carries (mapped, NAT64, IPv4-compatible, 6to4, Teredo server), if any."""
    if address.ipv4_mapped is not None:
        return address.ipv4_mapped
    if address in _NAT64_PREFIX:
        return ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
    if address.sixtofour is not None:
        return address.sixtofour
    if address.teredo is not None:
        return address.teredo[1]
    if int(address) >> 32 == 0 and int(address) > 1:  # ::a.b.c.d (deprecated IPv4-compatible)
        return ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
    return None


def _ip_is_global(text: str) -> bool:
    """True only for a public address; IPv6 forms that smuggle an IPv4 address are judged by that IPv4 address."""
    address = ipaddress.ip_address(text.split("%", 1)[0])
    if isinstance(address, ipaddress.IPv6Address):
        if address in _NAT64_LOCAL_PREFIX:
            return False
        embedded = _embedded_ipv4(address)
        if embedded is not None:
            return embedded.is_global
    return address.is_global


def producer_url_problem(url: str, *, allow_private: bool, resolver: Resolver = _default_resolver) -> str | None:
    """Return a reason the producer URL is unacceptable, or ``None``. ``allow_private`` skips every check."""
    if allow_private:
        return None
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return "endpoint_url is not a valid URL"
    if parts.scheme != "https":
        return "endpoint_url must use https"
    host = parts.hostname
    if not host or parts.username is not None or parts.password is not None:
        return "endpoint_url must have a host and no credentials"
    if port is not None and not 0 < port < 65536:
        return "endpoint_url has an invalid port"
    try:
        addresses = [host] if _is_ip_literal(host) else list(resolver(host))
    except OSError:
        return "endpoint_url host does not resolve"
    if not addresses:
        return "endpoint_url host does not resolve"
    for address in addresses:
        try:
            if not _ip_is_global(address):
                return "endpoint_url resolves to a non-public address"
        except ValueError:
            return "endpoint_url resolved to an invalid address"
    return None


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    return True


class WeightedRoundRobin:
    """Deterministic smooth weighted round-robin (the nginx algorithm), one rotation per key."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current: dict[str, dict[str, float]] = {}

    def order(self, key: str, weights: Mapping[str, float]) -> list[str]:
        """Candidates in preference order: the rotation's pick first, the others by descending credit."""
        ids = sorted(weights)
        if not ids:
            return []
        with self._lock:
            state = {i: self._current.get(key, {}).get(i, 0.0) for i in ids}
            total = 0.0
            for i in ids:
                weight = max(float(weights[i]), 1e-12)
                state[i] += weight
                total += weight
            pick = max(ids, key=lambda i: (state[i], -ids.index(i)))
            state[pick] -= total
            self._current[key] = state
            rest = sorted((i for i in ids if i != pick), key=lambda i: (-state[i], i))
        return [pick, *rest]


class SlidingWindowLimiter:
    """In-memory ``limit`` events per ``window_s`` per key."""

    def __init__(self, limit: int, window_s: float) -> None:
        self._limit = limit
        self._window = window_s
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = {}

    def allow(self, key: str, now: float) -> bool:
        with self._lock:
            queue = self._events.setdefault(key, deque())
            while queue and queue[0] <= now - self._window:
                queue.popleft()
            if len(queue) >= self._limit:
                return False
            queue.append(now)
            if len(self._events) > 10_000:
                for stale in [k for k, q in self._events.items() if not q or q[-1] <= now - self._window]:
                    del self._events[stale]
            return True


# ---------------------------------------------------------------------------------------------------------
# request models
# ---------------------------------------------------------------------------------------------------------


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    handle: str = Field(min_length=1, max_length=128)
    role: Literal["consumer", "producer", "prosumer", "trainer"]
    test: bool = False  # test account: needs the admin key, never bids in the market, counted apart from real users
    kind: Literal["user", "test", "probe"] | None = None  # 'test' or 'probe' need the admin key too (HM-S16-07)


class GoogleRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id_token: str = Field(min_length=1, max_length=4096)
    role: Literal["consumer", "producer", "prosumer", "trainer"] = "prosumer"


class OnboardingFeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: Literal["dev", "gamer"] = "dev"
    ease_rating: int = Field(ge=1, le=5)
    zero_game_lag: bool = True
    platform: str = Field(default="unknown", max_length=32)
    note: str = Field(default="", max_length=240)


class ArenaVoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1, max_length=64)
    chosen_side: str = Field(min_length=1, max_length=8)
    profile: str = Field(min_length=1, max_length=32)
    ballot_token: str | None = Field(default=None, max_length=128)


class MaxPriceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_price_per_1k: float = Field(gt=0.0, le=MAX_PRICE_CEILING, allow_inf_nan=False)


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=128)
    local_name: str = Field(min_length=1, max_length=256)
    # Optional residency report (HM-S16-06). Absent = "unknown": the producer is neither preferred nor penalised.
    loaded: StrictBool | None = None
    vram_mib: int | None = Field(default=None, ge=0, le=MAX_GPU_VRAM_MIB)
    cold_start_s: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)  # clamped to MAX_COLD_START_S by the gateway
    # Context window the producer's server really uses for this model. Ollama's OpenAI endpoint ignores ``options.num_ctx``, so only the producer knows.
    context_tokens: StrictInt | None = Field(default=None, ge=1, le=MAX_CONTEXT_TOKENS)


class HeartbeatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    endpoint_url: str = Field(min_length=1, max_length=512)
    models: list[ModelEntry] = Field(min_length=1, max_length=64)
    cost_per_1k: float = Field(ge=0.0, le=MAX_PRICE_CEILING, allow_inf_nan=False)
    capacity_1k: float = Field(ge=0.0, le=1e12, allow_inf_nan=False)
    gpu_vram_mib: int | None = Field(default=None, ge=0, le=MAX_GPU_VRAM_MIB)  # optional card size, used to check the loaded set fits
    execution_class: str = Field(default="unknown", max_length=64)
    # Secret the gateway presents to the producer's own server (``Authorization: Bearer``) so that only the gateway can
    # use it. Optional for compatibility; without it the producer's endpoint is open to anyone who learns its URL.
    endpoint_token: str | None = Field(default=None, min_length=16, max_length=200, pattern=r"^[A-Za-z0-9._~+/=-]+$")
    # What the agent says it is doing about the remote control state (HM-S16-05). Informational only: the gateway enforces its own stored state.
    paused: StrictBool | None = None
    vram_cap_mib: StrictInt | None = Field(default=None, ge=1, le=MAX_GPU_VRAM_MIB)
    account_id: str | None = Field(default=None, max_length=128)  # admin only: the producer/prosumer account to heartbeat
    handle: str | None = Field(default=None, max_length=128)  # admin only
    replace_endpoints: StrictBool = False  # when True, replaces any earlier endpoint URLs for this account


class ReconnectProducersRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    endpoint_url: str = Field(default="https://34-48-48-154.sslip.io/u", min_length=1, max_length=512)
    bee_endpoint_url: str = Field(default="https://34-48-48-154.sslip.io/bee", min_length=1, max_length=512)
    coder_endpoint_url: str = Field(default="https://34-48-48-154.sslip.io", min_length=1, max_length=512)
    rtx2070_endpoint_url: str = Field(default="https://34-48-48-154.sslip.io/rtx2070", min_length=1, max_length=512)
    endpoint_token: str | None = Field(default=None, min_length=16, max_length=200, pattern=r"^[A-Za-z0-9._~+/=-]+$")
    bee_endpoint_token: str | None = Field(default=None, min_length=16, max_length=200, pattern=r"^[A-Za-z0-9._~+/=-]+$")
    coder_endpoint_token: str | None = Field(default=None, min_length=16, max_length=200, pattern=r"^[A-Za-z0-9._~+/=-]+$")
    models: list[ModelEntry] | None = Field(default=None, max_length=64)
    cost_per_1k: float = Field(default=0.35, ge=0.0, le=MAX_PRICE_CEILING, allow_inf_nan=False)
    capacity_1k: float = Field(default=80.0, ge=0.0, le=1e12, allow_inf_nan=False)
    gpu_vram_mib: int | None = Field(default=15360, ge=0, le=MAX_GPU_VRAM_MIB)
    replace_endpoints: StrictBool = True
    include_legacy_known_users: StrictBool = True
    handles: list[str] | None = None


class ControlRequest(BaseModel):
    """Remote control of a producer: pause/resume and a VRAM cap. Nothing else can be set through it (extra fields are refused)."""

    model_config = ConfigDict(extra="forbid")
    paused: StrictBool
    vram_cap_mib: StrictInt | None = Field(default=None, ge=1, le=MAX_GPU_VRAM_MIB)  # None clears the cap
    account_id: str | None = Field(default=None, max_length=128)  # admin only: the account to control
    handle: str | None = Field(default=None, max_length=128)  # admin only


class GrantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_id: str | None = Field(default=None, max_length=128)
    handle: str | None = Field(default=None, max_length=128)
    amount: float = Field(gt=0.0, le=1e12, allow_inf_nan=False)
    ref: str = Field(default="admin-grant", min_length=1, max_length=256)


class PointTransferRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipient: str = Field(min_length=1, max_length=128)
    amount: float = Field(gt=0.0, le=1_000_000_000.0, allow_inf_nan=False)
    memo: str = Field(default="peer-hiveminder-support", max_length=256)
    idempotency_key: str | None = Field(default=None, max_length=128)
    notify_amcp: bool = True
    subject_id: str = Field(default="SUBJ-01-PYTHON-RUST-CODER", min_length=4, max_length=64)
    model_ref: str | None = Field(default=None, max_length=128)
    pr_url: str | None = Field(default=None, max_length=300)


class AccountTargetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_id: str | None = Field(default=None, max_length=128)
    handle: str | None = Field(default=None, max_length=128)


class AdminResetPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    handle: str = Field(min_length=1, max_length=128)
    email: str = Field(default="", max_length=254)
    new_password: str = Field(default="", max_length=256)
    role: Literal["consumer", "producer", "prosumer", "trainer"] = "prosumer"
    min_balance_hmt: float = Field(default=0.0, ge=0.0, le=1e12, allow_inf_nan=False)
    issue_reset_token: bool = True


class ExpertRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expert_id: str = Field(min_length=1, max_length=128)
    kind: Literal["serving", "lora_domain", "lora_mix"] = "lora_domain"
    cluster_id: str = Field(min_length=1, max_length=128)
    base_model_id: str = Field(min_length=1, max_length=256)
    adapter_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    adapter_size_mib: StrictInt = Field(default=0, ge=0, le=MAX_GPU_VRAM_MIB)
    keywords: list[str] = Field(default_factory=list, max_length=128)
    source: str = Field(default="", max_length=256)
    move_to_shadow: StrictBool = False
    shadow_reason: str = Field(default="candidate staged for shadow gate", min_length=1, max_length=256)


class ExpertPromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expert_id: str = Field(min_length=1, max_length=128)
    gate: dict[str, Any]


class AccountFlagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_id: str | None = Field(default=None, max_length=128)
    handle: str | None = Field(default=None, max_length=128)
    test: bool | None = None  # older spelling: True = 'test', False = 'user'
    kind: Literal["user", "test", "probe"] | None = None


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=4, max_length=128)
    rating: Literal[-1, 1]
    comment: str = Field(default="", max_length=256)


class CampaignPollRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subject_id: str = Field(min_length=4, max_length=64)
    participant_kind: Literal["human_researcher", "gpu_producer", "ai_agent", "bee_specialist"] = "human_researcher"
    pledged_vram_gb: float = Field(default=0.0, ge=0.0, le=1024.0, allow_inf_nan=False)
    availability_slot: Literal["eu_evening_cet", "us_evening_est", "apac_evening_jst", "24x7_autonomous"] = "eu_evening_cet"
    comment: str = Field(default="", max_length=256)


class AMCPPublishRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic_key: Literal["campaigns", "human_agent", "bee_coord", "bee_trading"] = "human_agent"
    event_type: str = Field(default="io.hivemind.amcp.message", min_length=3, max_length=64)
    sender_kind: Literal["human_researcher", "gpu_producer", "ai_agent", "bee_specialist"] = "human_researcher"
    recipient_id: str = Field(default="broadcast", min_length=1, max_length=64)
    subject_id: str = Field(default="SUBJ-02-RUSTY-SUNDIALS-FLUID-ODE", min_length=4, max_length=64)
    correlation_id: str | None = Field(default=None, max_length=64)
    payload: dict[str, Any] = Field(default_factory=dict)


class BeeCoordinateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    primary_bee: str = Field(default="hivemind/coder", min_length=3, max_length=64)
    prompt: str = Field(min_length=1, max_length=2048)
    subject_id: str | None = Field(default=None, max_length=64)
    steps: int = Field(default=32, ge=4, le=128)
    dt: float = Field(default=0.01, ge=1e-5, le=0.1, allow_inf_nan=False)


class BeeTradeOrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bee_id: str = Field(min_length=3, max_length=64)
    side: Literal["OFFER", "BID"]
    subject_id: str = Field(default="SUBJ-01-PYTHON-RUST-CODER", min_length=4, max_length=64)
    capacity_1k: float = Field(gt=0.0, le=100_000.0, allow_inf_nan=False)
    price_per_1k: float = Field(gt=0.0, le=MAX_PRICE_CEILING, allow_inf_nan=False)


class OpenTrainerHeartbeatRequest(BaseModel):
    """Outbound-only heartbeat from an OpenTrainer GPU node (works behind NAT/firewalls with zero inbound ports)."""

    model_config = ConfigDict(extra="forbid")
    host_label: str = Field(default="trainer-node", min_length=1, max_length=128)
    # No invented defaults: these used to default to an RTX 2070 with 8192 / 6400 MiB, so a node that reported nothing was recorded as such a card.
    # A missing value is stored as "not reported" / 0 (the VRAM safety gate treats a 0 total as unknown).
    gpu_name: str | None = Field(default=None, min_length=1, max_length=128)
    vram_total_mib: int | None = Field(default=None, ge=512, le=MAX_GPU_VRAM_MIB)
    vram_free_mib: int | None = Field(default=None, ge=0, le=MAX_GPU_VRAM_MIB)
    network_mode: Literal[
        "outbound-https-relay",
        "amcp-kafka-aglet",
        "wireguard-t4-hub",
        "ssh-loopback-tunnel",
        "wstunnel-https-wg",
        "headscale-tailscale",
        "nebula-mesh",
        "boinc-night-workunit",
    ] = "outbound-https-relay"
    training_stack: str = Field(default="qlora-moe+diloco+amcp-aglet+boinc", min_length=1, max_length=128)
    active_campaign: str = Field(default="E8-STAGE2-TINY-GRANITE-MOE-QLORA", min_length=1, max_length=128)
    account_id: str | None = Field(default=None, max_length=128)  # admin only
    handle: str | None = Field(default=None, max_length=128)  # admin only


class OpenTrainerDeltaSubmitRequest(BaseModel):
    """Submit a Stage-2 QLoRA / DiLoCo outer-step delta via OpenTrainer's outbound HTTPS relay.

    The loss and norm figures are the client's own report: they are checked for shape, recorded as unverified, and
    never defaulted (a default would be recorded as a measurement nobody took).
    """

    model_config = ConfigDict(extra="forbid")
    round_id: int = Field(ge=0, le=1_000_000)
    campaign_id: str = Field(default="E8-STAGE2-TINY-GRANITE-MOE-QLORA", min_length=3, max_length=128)
    learner_index: int = Field(default=1, ge=0, le=1024)
    inner_steps: int = Field(default=8, ge=1, le=100_000)
    loss_before: float = Field(ge=0.0, le=1_000.0, allow_inf_nan=False)
    loss_after: float = Field(ge=0.0, le=1_000.0, allow_inf_nan=False)
    # le=100 is only a transport sanity ceiling: the enforced cap is DEFAULT_MAX_DELTA_L2 (25.0), applied by
    # validate_trainer_delta_submission, which answers 400 delta_rejected with the reason instead of a schema 422.
    delta_norm: float = Field(gt=0.0, le=100.0, allow_inf_nan=False)
    delta_sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-fA-F]{64}$")
    code_pin: str = Field(default="", max_length=128)
    network_mode: Literal[
        "outbound-https-relay",
        "amcp-kafka-aglet",
        "wireguard-t4-hub",
        "ssh-loopback-tunnel",
        "wstunnel-https-wg",
        "headscale-tailscale",
        "nebula-mesh",
        "boinc-night-workunit",
    ] = "outbound-https-relay"
    vram_free_mib: int | None = Field(default=None, ge=0, le=MAX_GPU_VRAM_MIB)
    vram_total_mib: int | None = Field(default=None, ge=512, le=MAX_GPU_VRAM_MIB)


class OpenTrainerFederationTrainerRegisterRequest(BaseModel):
    """Federation v2 Section 9 Trainer registration request (`docs/FEDERATION_V2_AMCP_AGLETS.md` §9)."""

    model_config = ConfigDict(extra="forbid")
    learner_id: str = Field(min_length=1, max_length=64)
    gpu_model: str = Field(min_length=1, max_length=128)
    vram_free_mib: int = Field(ge=0, le=MAX_GPU_VRAM_MIB)
    vram_total_mib: int = Field(default=0, ge=0, le=MAX_GPU_VRAM_MIB)
    night_only_consent: bool = Field(default=False)
    shard_index: int = Field(default=0, ge=0, le=1024)
    run_id: str = Field(default="opentrainer-rtx2070-t4-co-train-v1", min_length=1, max_length=64)
    pinned_commit: str = Field(default="HEAD", min_length=1, max_length=64)
    network_mode: str = Field(default="outbound-https-relay", min_length=1, max_length=64)
    wireguard_public_key: str | None = Field(default=None, max_length=128)
    wireguard_private_key: str | None = Field(default=None, max_length=128)
    amcp_hmac_keys: str | None = Field(default=None, max_length=256)
    overlay_slot_ip: str = Field(default="10.77.0.10/32", min_length=7, max_length=32)


@dataclass(frozen=True)
class _Plan:
    """Everything the router decided about one chat request before contacting a producer."""

    request_id: str
    model_id: str
    price_per_1k: float
    mechanism: str
    candidates: tuple[ProducerRecord, ...]
    prompt_bytes: int
    max_tokens: int
    requested_model: str = ""
    routing_mode: str = "explicit"
    task_domain: str = "general_chat"
    language: str = "en"
    client_sdk: str = "custom_api"
    app_title: str = "custom_api"
    is_stream: bool = False
    started_monotonic: float = 0.0
    routed_expert_id: str | None = None
    routed_cluster_id: str | None = None


_BASE_MODEL_TIER_ALIASES: dict[str, tuple[str, ...]] = {
    "ibm-granite/granite-3.1-1b-a400m-base": ("granite-1b-base", "granite-moe"),
    "ibm-granite/granite-3.1-3b-a800m-instruct": ("granite-moe",),
    "Qwen/Qwen2.5-Coder-7B-Instruct": ("coder", "bee-stars", "bee-rusty-sundials"),
    "Vxtzq/Crowd-v1": ("crowd-v1",),
    "deepseek-ai/DeepSeek-Prover-V2-7B": ("bee-lean-prover",),
    "unsloth/DeepSeek-Prover-V2-7B-GGUF": ("bee-lean-prover",),
}


def residency_report(
    entries: Sequence[tuple[str, ModelEntry]], gpu_vram_mib: int | None, capacity_1k: float
) -> tuple[dict[str, Any] | None, float]:
    """Turn the self-declared residency fields of a heartbeat into the stored report and the effective capacity.

    Returns ``(None, capacity_1k)`` when the producer reports nothing (old agents: behaviour unchanged). Numbers are clamped, never trusted:
    when ``gpu_vram_mib`` and the ``vram_mib`` of the models marked loaded are given and those models together exceed the card, the loaded
    models are kept in the order listed while they fit and the rest are demoted to "not loaded"; the endpoint's declared capacity is scaled by
    the share of loaded models that fit, and the reason is recorded in ``capacity_note`` for the monitor.
    """
    models: dict[str, dict[str, Any]] = {}
    for public, entry in entries:
        if entry.loaded is None and entry.vram_mib is None and entry.cold_start_s is None and entry.context_tokens is None:
            continue
        models[public] = {
            "loaded": entry.loaded,
            "vram_mib": entry.vram_mib,
            "cold_start_s": None if entry.cold_start_s is None else min(entry.cold_start_s, MAX_COLD_START_S),
            **({} if entry.context_tokens is None else {"context_tokens": entry.context_tokens}),
        }
    if not models and gpu_vram_mib is None:
        return None, capacity_1k
    note: str | None = None
    effective = capacity_1k
    if gpu_vram_mib is not None and any(v["loaded"] is True for v in models.values()):
        effective, note = fit_loaded_models(models, gpu_vram_mib, capacity_1k, "card")
    return {"gpu_vram_mib": gpu_vram_mib, "capacity_note": note, "models": models}, effective


def _residency_rank(record: ProducerRecord, model_id: str) -> int:
    """0 = reported loaded, 1 = unknown (no report; keeps old producers where they were), 2 = reported not loaded."""
    state = record.model_state(model_id)
    return 0 if state is True else (2 if state is False else 1)


def requested_context(body: Mapping[str, Any]) -> int | None:
    """The context size a client asks for: ``options.num_ctx`` (Ollama's name), else a top-level ``num_ctx``. Anything but a positive integer is ``None``."""
    options = body.get("options")
    for value in (options.get("num_ctx") if isinstance(options, Mapping) else None, body.get("num_ctx")):
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _context_too_small(record: ProducerRecord, model_id: str, wanted: int | None) -> bool:
    """``True`` only when the producer reports a context below the one asked for; a producer that reports nothing is not excluded."""
    known = record.context_tokens(model_id)
    return wanted is not None and known is not None and known < wanted


def _served_context(record: ProducerRecord, model_id: str) -> dict[str, int]:
    """``{"context_tokens": n}`` for the answer when the producer reports it; empty when unknown, so the client can tell the two apart."""
    known = record.context_tokens(model_id)
    return {} if known is None else {"context_tokens": known}


def _holds_loaded_model(record: ProducerRecord) -> bool:
    models = record.residency.get("models") if record.residency else None
    return isinstance(models, Mapping) and any(isinstance(v, Mapping) and v.get("loaded") is True for v in models.values())


def _cold_start_of(record: ProducerRecord, model_id: str) -> float:
    estimate = record.cold_start_s(model_id)
    return DEFAULT_COLD_START_S if estimate is None else min(estimate, MAX_COLD_START_S)


def _public_model(model_id: str) -> str:
    return MODEL_PREFIX + model_id


def _strip_prefix(model: str) -> str:
    return normalize_model_alias(model.removeprefix(MODEL_PREFIX))


def _sse(payload: Mapping[str, Any]) -> bytes:
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n\n"


ASGIMessage = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[ASGIMessage]]
Send = Callable[[ASGIMessage], Awaitable[None]]


POC_STATUS_HEADER = "proof-of-concept; send only public, non-sensitive data (no secrets, personal, private or enterprise data)"
POC_API_DESCRIPTION = (
    "**Proof of concept (PoC), not a production service.** Until HiveMind is fully secured, send only public, non-sensitive "
    "data: no secrets, passwords, API keys, personal information, or private or enterprise data. Prompts are processed by "
    "volunteer-run nodes whose operators are not verified. See SECURITY.md."
)


MAINTENANCE_ENV = "HIVEMIND_MAINTENANCE_NOTICE"
_BODY_TAG = re.compile(rb"<body[^>]*>", re.IGNORECASE)


def maintenance_banner_html(notice: str) -> bytes:
    """The visible banner injected right after ``<body>`` of every HTML page while maintenance mode is on (the text is escaped)."""
    return (
        '<div id="hivemind-maintenance-banner" role="alert" style="position:sticky;top:0;z-index:99999;background:#7c2d12;color:#ffedd5;'
        'padding:10px 16px;font:600 14px/1.4 system-ui,sans-serif;text-align:center;">'
        + "Maintenance: " + html.escape(notice) + "</div>"
    ).encode("utf-8")


class PocNoticeMiddleware:
    """Pure ASGI middleware: every HTTP response, streaming ones included, carries ``X-HiveMind-Status`` (proof of concept:
    public data only), so API clients and tools that never render the HTML pages still see the notice.

    With a ``maintenance`` notice (``HIVEMIND_MAINTENANCE_NOTICE``) every response also carries ``X-HiveMind-Maintenance`` and HTML pages get a visible
    banner. The notice is operator text, not user input; it is limited to printable ASCII in the header and escaped in the page."""

    def __init__(self, app: Callable[[ASGIMessage, Receive, Send], Awaitable[None]], maintenance: str | None = None) -> None:
        self.app = app
        self.maintenance = (maintenance or "").strip()[:300] or None

    async def __call__(self, scope: ASGIMessage, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        maint = self.maintenance
        pending: dict[str, Any] = {"start": None, "body": bytearray(), "html": False}

        async def send_with_notice(message: ASGIMessage) -> None:
            kind = message.get("type")
            if kind == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"x-hivemind-status", POC_STATUS_HEADER.encode("ascii")))
                if maint:
                    headers.append((b"x-hivemind-maintenance", maint.encode("ascii", "replace").replace(b"\r", b" ").replace(b"\n", b" ")))
                    ctype = next((v for k, v in headers if k.lower() == b"content-type"), b"")
                    if ctype.lower().startswith(b"text/html"):
                        pending["html"] = True
                        pending["start"] = {**message, "headers": [(k, v) for k, v in headers if k.lower() != b"content-length"]}
                        return
                message = {**message, "headers": headers}
            elif kind == "http.response.body" and pending["html"]:
                pending["body"] += message.get("body", b"")
                if message.get("more_body", False):
                    return
                body = bytes(pending["body"])
                if body:
                    body = _BODY_TAG.sub(lambda m: m.group(0) + maintenance_banner_html(maint or ""), body, count=1)
                start = pending["start"]
                start["headers"] = start["headers"] + [(b"content-length", str(len(body)).encode("ascii"))]
                await send(start)
                await send({"type": "http.response.body", "body": body, "more_body": False})
                return
            await send(message)

        await self.app(scope, receive, send_with_notice)


class BodyLimitMiddleware:
    """Pure ASGI middleware: refuse request bodies above ``max_bytes`` with 413 before any routing or JSON parsing.

    The declared ``Content-Length`` is checked first; chunked bodies (or a lying header) are counted while they are
    received, so memory use is bounded by ``max_bytes`` whatever the client claims.
    """

    def __init__(self, app: Callable[[ASGIMessage, Receive, Send], Awaitable[None]], max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: ASGIMessage, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        for name, value in scope.get("headers", []):
            if name == b"content-length" and value.isdigit() and int(value) > self.max_bytes:
                await self._reject(scope, receive, send)
                return
        buffered: list[ASGIMessage] = []
        total = 0
        while True:
            message = await receive()
            buffered.append(message)
            if message["type"] != "http.request":
                break
            total += len(message.get("body", b""))
            if total > self.max_bytes:
                await self._reject(scope, receive, send)
                return
            if not message.get("more_body", False):
                break
        replay = iter(buffered)

        async def replayed() -> ASGIMessage:
            try:
                return next(replay)
            except StopIteration:
                return await receive()

        await self.app(scope, replayed, send)

    @staticmethod
    async def _reject(scope: ASGIMessage, receive: Receive, send: Send) -> None:
        response = _error_response(413, "Request body too large.", "invalid_request_error", "request_too_large")
        await response(scope, receive, send)


# Public pages that posts link to. A link written in Markdown or inside parentheses often reaches us with the closing
# punctuation glued on ("/signup)", "/signup](https:...", "/signup."), which 404s (seen in the 2026-11 gateway logs).
# Only these fixed paths can be redirect targets, so the redirect cannot be pointed anywhere else.
LINK_TYPO_PAGES = frozenset({
    "/", "/signup", "/register", "/login", "/connexion", "/join", "/rejoindre", "/noel", "/quick",
    "/portal", "/playground", "/community",
    "/benchmarks", "/boinc", "/crowdgpt-raid", "/raid", "/raid-noel", "/arena-noel", "/xmas-jepa", "/challenge-x",
    "/life-as-a-bee", "/manifesto", "/manifeste", "/game",
    "/en", "/fr", "/de", "/es",
})
_LINK_TYPO_RE = re.compile(r"^(/[a-z0-9-]*?)(?:[)\]\[>\"'.,;:!*]|%29|%5[bBdD]|%22|%27|%3[eE]).*$")


def link_typo_target(path: str) -> str | None:
    """The clean page for a path with stray link punctuation after a known page, else None."""
    match = _LINK_TYPO_RE.match(path or "")
    if match is None:
        return None
    page = match.group(1) or "/"
    return page if page in LINK_TYPO_PAGES else None


def create_router_app(
    store: RouterStore,
    *,
    http_client: httpx.Client | None = None,
    fee: FeePolicy = FeePolicy(),  # noqa: B008 - frozen dataclass, the spec's signature fixes this default
    allow_private_producers: bool = False,
    admin_key_hash: str | None = None,
    clock: Clock = time.time,
    resolver: Resolver | None = None,
    trusted_proxy_hops: int = 0,
    max_producer_capacity_1k: float = MAX_PRODUCER_CAPACITY_1K,
    amcp_bus: Callable[[Any], Mapping[str, Any]] | None = None,
    google_client_id: str | None = None,
    google_verifier: GoogleIdTokenVerifier | None = None,
    oidc_verifiers: Mapping[str, OidcIdTokenVerifier] | None = None,
    open_registration: bool = True,
    bid_activity_window_s: float = 0.0,
    cold_start_wait_budget_s: float = DEFAULT_COLD_START_WAIT_BUDGET_S,
    warmup_unloaded: bool = True,
    starter_grant_hmt: float = 0.0,
    starter_grants_per_ip_24h: int = 3,
    registration_bonus_hmt: float = 0.0,
    allow_bonuses: bool = False,
    bonus_claims_per_ip_24h: int = 5,
    trusted_proxies: Sequence[str] = (),
    maintenance_notice: str | None = None,
    reset_email_sender: Callable[[str, str], bool] | None = None,
    reset_email_enabled: Callable[[], bool] | None = None,
    expert_registry: ExpertRegistry | None = None,
    jepa_leanlm_engine: Any | None = None,
    jepa_leanlm_allow_ollama: bool = False,
    jepa_semantic_router: Any | None = None,
) -> FastAPI:
    """Build the gateway app. ``resolver`` (host -> IP strings) is injectable for tests of the SSRF guard.

    ``trusted_proxy_hops`` is the number of reverse proxies in front of the app that append to ``X-Forwarded-For``
    (0 = use the TCP peer; 1 on Cloud Run). The rate limiter keys on the entry that many hops from the right, which a
    client cannot forge. ``max_producer_capacity_1k`` is the operator clamp on self-declared producer capacity.

    ``google_client_id`` turns on "Sign in with Google" registration (``/signup`` and ``/v1/hivemind/register/google``);
    without it both are disabled. ``google_verifier`` lets tests inject keys. ``open_registration=False`` closes the
    handle-only ``/v1/hivemind/register`` so that Google sign-in is the only way in.

    ``cold_start_wait_budget_s`` (HM-S16-06): when every producer of a model reports it NOT loaded and the shortest expected cold start is at
    least this many seconds, the request is answered at once with 503 ``model_loading`` and ``Retry-After`` instead of being forwarded to wait
    for a load; shorter cold starts are forwarded. ``warmup_unloaded`` sends one tiny background request to the producer so the model really
    starts loading (without it the model would never load: only requests make Ollama load a model).

    ``starter_grant_hmt`` (HM-S16-07), when above zero, is minted to every NEW real ('user') account at sign-up, at most
    ``starter_grants_per_ip_24h`` times per client address in a rolling 24 hours; over the cap the account is still created, without the grant.
    The address is the TCP peer. ``X-Forwarded-For`` is read only when the peer is one of ``trusted_proxies`` (IP addresses or CIDR
    networks; default empty = the header is never trusted), taking the right-most entry that is not itself a trusted proxy.
    Only a keyed hash of the address is stored, with a timestamp, for 24 hours.
    """
    client = http_client if http_client is not None else httpx.Client(timeout=PRODUCER_TIMEOUT_S, follow_redirects=False)
    resolve: Resolver = resolver if resolver is not None else _default_resolver
    token_counter = TokenCounter()  # gateway-side completion recount for billing (HIVEMIND_TOKENIZER_DIR)
    app = FastAPI(title="HiveMind OpenRouter (proof of concept)", version="1.0.0", description=POC_API_DESCRIPTION)
    rotation = WeightedRoundRobin()
    register_limiter = SlidingWindowLimiter(REGISTER_LIMIT, REGISTER_WINDOW_S)
    login_limiter = SlidingWindowLimiter(LOGIN_LIMIT, LOGIN_WINDOW_S)
    amcp_publish_limiter = SlidingWindowLimiter(AMCP_PUBLISH_LIMIT, AMCP_PUBLISH_WINDOW_S)
    opentrainer_delta_limiter = SlidingWindowLimiter(OPENTRAINER_DELTA_LIMIT, AMCP_PUBLISH_WINDOW_S)
    usage_capture_cache: dict[int, tuple[float, dict[str, Any]]] = {}
    campaign_poll_limiter = SlidingWindowLimiter(CAMPAIGN_POLL_LIMIT, AMCP_PUBLISH_WINDOW_S)
    bee_trade_limiter = SlidingWindowLimiter(20, AMCP_PUBLISH_WINDOW_S)
    point_transfer_limiter = SlidingWindowLimiter(20, AMCP_PUBLISH_WINDOW_S)
    anon_compute_limiter = SlidingWindowLimiter(30, AMCP_PUBLISH_WINDOW_S)
    expert_lock = threading.Lock()
    if expert_registry is not None:
        active_registry = expert_registry
    else:
        reg_path = os.environ.get("HIVEMIND_EXPERT_REGISTRY_PATH", "").strip()
        if reg_path and os.path.isfile(reg_path):
            loaded_reg = ExpertRegistry.load(reg_path)
            loaded_reg.strict = True
            active_registry = loaded_reg
        else:
            active_registry = ExpertRegistry(strict=True)
    app.state.expert_registry = active_registry

    def _parse_json_dict(raw: bytes) -> dict[str, Any]:
        try:
            parsed = json.loads(raw) if raw else {}
        except (ValueError, RecursionError):
            raise RouterError(400, "invalid request: body must be a JSON object", "invalid_request_error", "invalid_request") from None
        if not isinstance(parsed, dict):
            raise RouterError(400, "invalid request: body must be a JSON object", "invalid_request_error", "invalid_request")
        return parsed

    def _finite_int(val: Any, default: int, lo: int, hi: int, name: str) -> int:
        if val is None or val == "":
            return default
        if isinstance(val, bool):
            raise RouterError(400, f"invalid {name}: must be an integer", "invalid_request_error", "invalid_parameter")
        try:
            fval = float(val)
            ival = int(val)
        except (TypeError, ValueError, OverflowError):
            raise RouterError(400, f"invalid {name}: must be an integer", "invalid_request_error", "invalid_parameter") from None
        if not math.isfinite(fval):
            raise RouterError(400, f"invalid {name}: must be finite", "invalid_request_error", "invalid_parameter")
        return max(lo, min(ival, hi))

    def _finite_float(val: Any, default: float, lo: float, hi: float, name: str) -> float:
        if val is None or val == "":
            return default
        if isinstance(val, bool):
            raise RouterError(400, f"invalid {name}: must be a number", "invalid_request_error", "invalid_parameter")
        try:
            fval = float(val)
        except (TypeError, ValueError, OverflowError):
            raise RouterError(400, f"invalid {name}: must be a number", "invalid_request_error", "invalid_parameter") from None
        if not math.isfinite(fval):
            raise RouterError(400, f"invalid {name}: must be finite", "invalid_request_error", "invalid_parameter")
        return max(lo, min(fval, hi))
    market_cache: dict[tuple[str, int], dict[str, Any]] = {}
    market_lock = threading.Lock()
    capacity_clamp = float(max_producer_capacity_1k)
    warm_lock = threading.Lock()
    warm_started: dict[tuple[str, str], float] = {}
    if starter_grant_hmt < 0.0 or not math.isfinite(starter_grant_hmt) or starter_grants_per_ip_24h < 0:
        raise ValueError("starter_grant_hmt and starter_grants_per_ip_24h must be finite and not negative")
    if registration_bonus_hmt < 0.0 or not math.isfinite(registration_bonus_hmt) or bonus_claims_per_ip_24h < 0:
        raise ValueError("registration_bonus_hmt and bonus_claims_per_ip_24h must be finite and not negative")
    proxy_networks = tuple(ipaddress.ip_network(entry, strict=False) for entry in trusted_proxies)
    app.add_middleware(BodyLimitMiddleware, max_bytes=MAX_BODY_BYTES)
    app.add_middleware(PocNoticeMiddleware, maintenance=maintenance_notice if maintenance_notice is not None else os.environ.get(MAINTENANCE_ENV))  # added last = outermost, so it also marks the 413 from the body limit

    # ------------------------------------------------------------------ errors
    @app.exception_handler(RouterError)
    def _router_error(_: Request, exc: RouterError) -> JSONResponse:
        return _error_response(exc.status, exc.message, exc.error_type, exc.code, exc.headers)

    @app.exception_handler(RequestValidationError)
    def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        location = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        return _error_response(400, f"invalid request: {location or 'body'}: {first.get('msg', 'invalid')}", "invalid_request_error", "invalid_request")

    @app.exception_handler(Exception)
    def _unhandled_error(_: Request, exc: Exception) -> JSONResponse:
        # Fail closed with a generic body: no exception text, path or stack trace reaches the caller (the server log keeps it).
        # This handler runs outside the notice middleware, so the proof-of-concept header is set here.
        return _error_response(
            500, "internal server error", "server_error", "internal_error", {"X-HiveMind-Status": POC_STATUS_HEADER}
        )

    @app.exception_handler(StarletteHTTPException)
    def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse | RedirectResponse:
        if exc.status_code == 404 and request.method in ("GET", "HEAD"):
            target = link_typo_target(request.url.path)
            if target is not None:
                return RedirectResponse(target + (f"?{request.url.query}" if request.url.query else ""), status_code=307)
        kind = "not_found_error" if exc.status_code == 404 else "invalid_request_error"
        return _error_response(exc.status_code, str(exc.detail), kind, f"http_{exc.status_code}")

    # ------------------------------------------------------------------ helpers
    def authenticate(request: Request) -> Account:
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        candidate = token.strip() if scheme.lower() == "bearer" and token.strip() else ""
        if not candidate:
            candidate = str(request.headers.get("x-api-key") or "").strip()
        account = store.authenticate(candidate) if candidate else None
        if account is None:
            raise RouterError(401, "Invalid or missing API key. Send 'Authorization: Bearer hm-...'.", "authentication_error", "invalid_api_key")
        return account

    def require_admin(request: Request) -> None:
        supplied = request.headers.get("x-admin-key", "")
        if admin_key_hash is None or not supplied or not hmac.compare_digest(store.key_digest(supplied), admin_key_hash):
            raise RouterError(403, "Admin key required.", "permission_error", "admin_forbidden")

    def account_target(account_id: str | None, handle: str | None) -> str:
        try:
            target = account_id or (store.account_id_for(handle) if handle else None)
        except SwarmSecurityViolationError:
            raise RouterError(400, "Invalid handle.", "invalid_request_error", "invalid_handle") from None
        if target is None:
            raise RouterError(400, "Give 'account_id' or 'handle'.", "invalid_request_error", "invalid_request")
        return target

    def clamped(record: ProducerRecord) -> float:
        return min(record.capacity_1k, capacity_clamp)

    def offers_for(records: Sequence[ProducerRecord]) -> list[ProducerOffer]:
        off_market = store.non_user_account_ids()  # test and probe producers are not supply for pricing (HM-S16-07)
        return [ProducerOffer(r.account_id, r.cost_per_1k, clamped(r)) for r in records if r.account_id not in off_market]

    def bids_for(extra: Account | None) -> list[ConsumerBid]:
        """Bids of funded accounts only, each capped by what its balance can pay for one default-sized request."""
        active_since = clock() - bid_activity_window_s if bid_activity_window_s > 0.0 else None
        prices = store.funded_consumer_bids(DEFAULT_MAX_TOKENS, active_since=active_since)
        if extra is not None and extra.role != "producer" and not extra.is_test and extra.account_id not in prices:
            balance = store.balance(extra.account_id)
            if balance > 0.0:
                prices[extra.account_id] = min(extra.max_price_per_1k, balance * 1000.0 / DEFAULT_MAX_TOKENS)
        return [ConsumerBid(a, p) for a, p in prices.items()]

    def client_key(request: Request) -> str:
        """Rate-limit key: the TCP peer, or the XFF entry ``trusted_proxy_hops`` from the right when behind proxies.

        A request relayed by the web portal carries the end user's address in a header signed with the shared secret
        (``forwarded_client``); when it verifies, each visitor gets their own bucket instead of sharing the portal's."""
        forwarded = request.headers.get(_forwarded_client.HEADER, "")
        if forwarded:
            ip = _forwarded_client.verify(store._secret, forwarded, clock())
            if ip is not None:
                return f"portal:{ip}"
        if trusted_proxy_hops > 0:
            hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
            if len(hops) >= trusted_proxy_hops:
                return hops[-trusted_proxy_hops]
        return request.client.host if request.client is not None else "unknown"

    def is_trusted_proxy(text: str) -> bool:
        try:
            address = ipaddress.ip_address(text)
        except ValueError:
            return False
        return any(address in network for network in proxy_networks)

    def starter_client_ip(request: Request) -> str:
        """Address the starter-grant cap counts: the TCP peer, or behind a trusted proxy the right-most forwarded entry that is not a proxy."""
        peer = request.client.host if request.client is not None else "unknown"
        if not proxy_networks or not is_trusted_proxy(peer):
            return peer  # a header from anyone else is attacker-controlled: ignored
        for hop in reversed([h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]):
            try:
                ipaddress.ip_address(hop)
            except ValueError:
                return peer  # malformed chain: fall back to the proxy itself rather than trust it
            if not is_trusted_proxy(hop):
                return hop
        return peer

    def starter_grant(request: Request, account_id: str) -> dict[str, Any]:
        """Mint the starter grant (and optional registration bonus) to a new real account unless its client address used up the daily cap."""
        out: dict[str, Any] = {}
        if starter_grant_hmt > 0.0 or registration_bonus_hmt > 0.0:
            if store.claim_starter_slot(starter_client_ip(request), clock(), starter_grants_per_ip_24h):
                if starter_grant_hmt > 0.0:
                    store.grant(account_id, starter_grant_hmt, "starter-grant")
                    out["starter_grant"] = starter_grant_hmt
                if registration_bonus_hmt > 0.0:
                    store.grant(account_id, registration_bonus_hmt, "registration-bonus")
                    out["registration_bonus"] = registration_bonus_hmt
            else:
                if starter_grant_hmt > 0.0:
                    out["starter_grant"] = 0.0
                    out["starter_grant_note"] = "No starter grant was added to this account; ask an operator for one."
                if registration_bonus_hmt > 0.0:
                    out["registration_bonus"] = 0.0
        # the partner allocation is granted once by an admin, never as a side effect of someone registering
        return out

    reconnected_fleet_keepalive: dict[str, Any] = {
        "active": False,
        "last_refresh_utc": 0.0,
        "entries": {},
    }
    keepalive_lock = threading.Lock()

    def _refresh_reconnected_fleet_if_needed(now_utc: float | None = None) -> None:
        if not reconnected_fleet_keepalive["active"]:
            return
        now_val = clock() if now_utc is None else float(now_utc)
        with keepalive_lock:
            if not reconnected_fleet_keepalive["active"]:
                return
            if now_val - float(reconnected_fleet_keepalive["last_refresh_utc"]) >= PRODUCER_TTL_S:
                reconnected_fleet_keepalive["entries"].clear()
                reconnected_fleet_keepalive["active"] = False
            return

    def equilibrium(model_id: str, records: Sequence[ProducerRecord], extra: Account | None) -> MarketEquilibrium:
        return clear_market(model_id, bids_for(extra), offers_for(records), fee)

    def _prompt_text(messages: Sequence[Mapping[str, Any]]) -> str:
        parts: list[str] = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
                for item in content:
                    if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                        parts.append(item["text"])
        return " ".join(parts)

    def _find_live_producers_for_expert(rec: ExpertRecord, now: float) -> tuple[str, list[ProducerRecord]] | None:
        candidates = (
            rec.expert_id,
            rec.base_model_id,
            _strip_prefix(rec.base_model_id),
            *_BASE_MODEL_TIER_ALIASES.get(rec.base_model_id, ()),
        )
        seen: set[str] = set()
        for model_key in candidates:
            if not model_key or model_key in seen:
                continue
            seen.add(model_key)
            recs = store.active_producers(model_key, now, PRODUCER_TTL_S)
            if recs:
                return model_key, recs
        return None

    def _resolve_live_expert_route(prompt_text: str, now: float) -> tuple[str, list[ProducerRecord], str, str, str] | None:
        if not prompt_text.strip():
            return None
        with expert_lock:
            live_ids = active_registry.ids_in_state(EXPERT_LIVE)
            if not live_ids:
                return None
            base_ids = sorted({active_registry.get(eid).base_model_id for eid in live_ids})
            best_decision = None
            for base_id in base_ids:
                router = HierarchicalExpertRouter(active_registry, base_id)
                decision = router.route(prompt_text)
                if decision.target == "expert" and decision.expert_id is not None:
                    best_decision = decision
                    break
            if best_decision is None or best_decision.expert_id is None:
                return None
            rec = active_registry.get(best_decision.expert_id)
        found = _find_live_producers_for_expert(rec, now)
        if found is None:
            return None
        served_model, recs = found
        return served_model, recs, "expert_registry_live", rec.expert_id, rec.cluster_id

    def _resolve_model_route(
        requested: str,
        *,
        preferred_tier: str | None = None,
        prompt_text: str = "",
    ) -> tuple[str, list[ProducerRecord], str, str | None, str | None]:
        now = clock()
        _refresh_reconnected_fleet_if_needed(now)
        raw_req = requested.strip()
        name = _strip_prefix(raw_req)
        routing_mode = "explicit"
        if name != AUTO_MODEL:
            with expert_lock:
                expert_rec: ExpertRecord | None = None
                for key in (raw_req, name):
                    if key in active_registry:
                        expert_rec = active_registry.get(key)
                        break
            if expert_rec is not None:
                if expert_rec.state != EXPERT_LIVE:
                    raise RouterError(
                        403,
                        f"Expert '{expert_rec.expert_id}' is in state '{expert_rec.state}' and has not passed the train-to-serve gate.",
                        "permission_error",
                        "expert_not_servable",
                    )
                found = _find_live_producers_for_expert(expert_rec, now)
                if found is None:
                    raise RouterError(
                        404,
                        f"Live expert '{expert_rec.expert_id}' has no active producer serving '{expert_rec.base_model_id}'.",
                        "invalid_request_error",
                        "model_not_found",
                    )
                served_model, recs = found
                return served_model, recs, "expert_registry_explicit", expert_rec.expert_id, expert_rec.cluster_id
        if name == AUTO_MODEL:
            routed_expert = _resolve_live_expert_route(prompt_text, now)
            if routed_expert is not None:
                return routed_expert
            live_candidates = store.live_models(now, PRODUCER_TTL_S)

            def _has_ready_producer(model_name: str, recs: Sequence[ProducerRecord]) -> bool:
                return any(
                    not all(
                        s.model_state(model_name) is False and _cold_start_of(s, model_name) >= cold_start_wait_budget_s
                        for s in r.per_endpoint()
                    )
                    for r in recs
                )

            if preferred_tier and preferred_tier in live_candidates:
                preferred_live = store.active_producers(preferred_tier, now, PRODUCER_TTL_S)
                if preferred_live and (
                    _has_ready_producer(preferred_tier, preferred_live)
                    or not any(
                        _has_ready_producer(c, store.active_producers(c, now, PRODUCER_TTL_S))
                        for c in live_candidates
                    )
                ):
                    return preferred_tier, preferred_live, "auto_intent", None, None
            best: tuple[tuple[int, int, float], str] | None = None
            for candidate in live_candidates:
                live = store.active_producers(candidate, now, PRODUCER_TTL_S)
                # ready (loaded or within wait budget) models first, then distinct live producers, then clamped capacity
                ready_rank = 1 if _has_ready_producer(candidate, live) else 0
                supply = (ready_rank, len({r.account_id for r in live}), sum(clamped(r) for r in live))
                if best is None or supply > best[0]:
                    best = (supply, candidate)
            if best is None:
                raise RouterError(503, "No HiveMind producer is currently live.", "service_unavailable", "no_live_producers")
            name = best[1]
            routing_mode = "auto_supply"
        records = store.active_producers(name, now, PRODUCER_TTL_S)
        if not records and name in ("moe-coder-polyglot-3tome", "moe-image-gen", "video-moe"):
            for fallback_tier in ("coder", "gemma-core", "qwen35-core", "moe-coder"):
                fb_records = store.active_producers(fallback_tier, now, PRODUCER_TTL_S)
                if fb_records:
                    return fallback_tier, fb_records, "super_moe_fallback", None, None
        if not records:
            raise RouterError(404, f"The model '{requested}' is not served by any live producer.", "invalid_request_error", "model_not_found")
        return name, records, routing_mode, None, None

    def resolve_model(
        requested: str,
        *,
        preferred_tier: str | None = None,
    ) -> tuple[str, list[ProducerRecord], str]:
        name, records, routing_mode, _, _ = _resolve_model_route(requested, preferred_tier=preferred_tier)
        return name, records, routing_mode

    def kick_warmup(model_id: str, servers: Sequence[ProducerRecord]) -> None:
        """Ask the quickest-to-load producer to start loading ``model_id`` in the background (one tiny request, rate-limited per server and model)."""
        # never evict: warm only a server that reports no model loaded at all (Ollama with MAX_LOADED_MODELS=1 would unload the resident one)
        idle = [s for s in servers if not _holds_loaded_model(s)]
        if not idle:
            return
        target = min(idle, key=lambda s: _cold_start_of(s, model_id))
        key = (target.endpoint_url, model_id)
        now = clock()
        with warm_lock:
            if now - warm_started.get(key, -math.inf) < WARMUP_MIN_INTERVAL_S:
                return
            warm_started[key] = now
            if len(warm_started) > 1024:
                for stale in [k for k, t in warm_started.items() if now - t > WARMUP_MIN_INTERVAL_S]:
                    del warm_started[stale]
        probe = {"model": model_id, "messages": [{"role": "user", "content": "ping"}]}
        plan = _Plan("warmup", model_id, 0.0, "warmup", (), 0, 1)

        def run() -> None:
            request = producer_request(target, plan, probe, stream=False)
            if request is None:
                return
            try:
                client.send(request, stream=False).close()
            except httpx.HTTPError:
                LOGGER.info("warm-up of %s on producer %s did not complete", model_id, target.account_id)

        threading.Thread(target=run, name="hivemind-warmup", daemon=True).start()

    def plan_request(
        account: Account,
        body: Mapping[str, Any],
        headers: Mapping[str, str] | None = None,
    ) -> _Plan:
        requested = body.get("model")
        messages = body.get("messages")
        if not isinstance(requested, str) or not requested.strip():
            raise RouterError(400, "'model' is required.", "invalid_request_error", "invalid_request")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise RouterError(400, "'messages' must be a non-empty list of message objects.", "invalid_request_error", "invalid_request")
        max_tokens = request_token_limit(body)
        intent = classify_prompt_intent_and_language(messages)
        attribution = detect_client_sdk(headers or {})
        model_id, records, routing_mode, routed_expert_id, routed_cluster_id = _resolve_model_route(
            requested,
            preferred_tier=intent.preferred_tier,
            prompt_text=_prompt_text(messages),
        )
        if store.balance(account.account_id) <= 0.0:
            raise RouterError(402, "Balance is empty; ask an admin for a grant or earn HMT as a producer.", "insufficient_quota", "insufficient_balance")
        # Residency-aware pricing: a producer whose every server reports the model NOT loaded with a cold start above the
        # wait budget cannot serve this request now, so it does not take part in the equilibrium when any other producer
        # for the model can (2026-11-03 incident: the cheapest producer had unloaded the model, the posted-price
        # equilibrium selected it alone, and the gate below answered 503 while a warm producer stood idle).
        ready = [
            r for r in records
            if not all(s.model_state(model_id) is False and _cold_start_of(s, model_id) >= cold_start_wait_budget_s for s in r.per_endpoint())
        ]
        if ready and len(ready) < len(records):
            records = ready
        # A context size cannot be set through the OpenAI protocol: serve such a request only where the model already has it, or say so, before any hold.
        wanted_context = requested_context(body)
        roomy = [r for r in records if not all(_context_too_small(s, model_id, wanted_context) for s in r.per_endpoint())]
        if not roomy:
            largest = max(s.context_tokens(model_id) or 0 for r in records for s in r.per_endpoint())
            raise RouterError(
                400,
                f"No live producer of '{requested}' offers the {wanted_context} context tokens asked for; the largest reported is {largest}. "
                "Ask for less, or leave out num_ctx.",
                "invalid_request_error",
                "context_not_available",
            )
        records = roomy
        eq = equilibrium(model_id, records, account)
        if eq.mechanism == MECHANISM_NO_TRADE and eq.price_per_1k <= 0.0:
            raise RouterError(503, f"No capacity is offered for '{requested}' right now.", "service_unavailable", "no_capacity")
        if account.max_price_per_1k < eq.price_per_1k:
            raise RouterError(
                402,
                f"Current price {eq.price_per_1k:.6f} HMT/1k tokens exceeds your max price {account.max_price_per_1k:.6f}. "
                "Raise it with POST /v1/hivemind/consumer/max-price.",
                "insufficient_quota",
                "price_above_max_price",
            )
        prompt_bytes = prompt_byte_count(body)
        reserve = eq.price_per_1k * (prompt_bytes + max_tokens) / 1000.0
        if store.balance(account.account_id) < reserve:
            # a requester too poor for the reserve is told so, not that the market has no capacity for its (capped) bid
            raise RouterError(
                402,
                f"Balance {store.balance(account.account_id):.6f} HMT is below the {reserve:.6f} HMT reserve for this request.",
                "insufficient_quota",
                "insufficient_balance",
            )
        if eq.mechanism == MECHANISM_NO_TRADE or not eq.active_producers:
            raise RouterError(503, f"No producer is willing to serve '{requested}' at the current price.", "service_unavailable", "no_capacity")
        by_id = {r.account_id: r for r in records}
        # residency gate (HM-S16-06): every candidate server reports the model NOT loaded and loading takes too long to wait for: say so now, no hold taken
        usable = {a: [s for s in r.per_endpoint() if not _context_too_small(s, model_id, wanted_context)] for a, r in by_id.items()}
        servers_all = [s for a in eq.active_producers if a in by_id for s in usable[a]]
        if servers_all and all(s.model_state(model_id) is False for s in servers_all):
            cold = min(_cold_start_of(s, model_id) for s in servers_all)
            if cold >= cold_start_wait_budget_s:
                if warmup_unloaded:
                    kick_warmup(model_id, servers_all)
                raise model_loading_error(model_id, cold)
        request_id = "req-" + uuid.uuid4().hex
        try:
            store.hold(request_id, account.account_id, reserve, now_utc=clock())
        except InsufficientBalance:
            raise RouterError(
                402,
                f"Balance {store.balance(account.account_id):.6f} HMT is below the {reserve:.6f} HMT reserve for this request.",
                "insufficient_quota",
                "insufficient_balance",
            ) from None
        except TooManyHolds:
            raise RouterError(429, "Too many requests in flight for this account.", "rate_limit_error", "too_many_inflight") from None
        weights = {a: clamped(by_id[a]) for a in eq.active_producers if a in by_id}
        rotation_key = ",".join(sorted(weights)) or model_id
        order = rotation.order(rotation_key, weights)
        candidates: list[ProducerRecord] = []
        for a in order:
            servers = usable[a]
            if len(servers) > 1:  # one account, several servers: spread load over them by capacity, keep the rest as fallbacks
                by_url = {s.endpoint_url: s for s in servers}
                shares = {u: min(s.capacity_1k, capacity_clamp) for u, s in by_url.items()}
                candidates.extend(by_url[u] for u in rotation.order(f"{model_id}|{a}", shares))
            else:
                candidates.append(servers[0])
        # cooling endpoints last; then, when a context size was asked for, producers that report one; then: loaded, unknown, known-not-loaded; rotation order kept within a rank
        candidates.sort(key=lambda r: (_cooling(r), wanted_context is not None and r.context_tokens(model_id) is None, _residency_rank(r, model_id)))
        return _Plan(
            request_id=request_id,
            model_id=model_id,
            price_per_1k=eq.price_per_1k,
            mechanism=eq.mechanism,
            candidates=tuple(candidates),
            prompt_bytes=prompt_bytes,
            max_tokens=max_tokens,
            requested_model=requested.strip(),
            routing_mode=routing_mode,
            task_domain=intent.task_domain,
            language=intent.language,
            client_sdk=attribution.client_sdk,
            app_title=attribution.app_title,
            is_stream=bool(body.get("stream") is True),
            started_monotonic=time.monotonic(),
            routed_expert_id=routed_expert_id,
            routed_cluster_id=routed_cluster_id,
        )

    def producer_request(record: ProducerRecord, plan: _Plan, body: Mapping[str, Any], *, stream: bool) -> httpx.Request | None:
        if producer_url_problem(record.endpoint_url, allow_private=allow_private_producers, resolver=resolve) is not None:
            LOGGER.warning("producer %s skipped: endpoint failed the SSRF re-check", record.account_id)
            return None
        local = record.local_name(plan.model_id)
        if local is None:
            return None
        outgoing = {k: v for k, v in body.items() if k in FORWARDED_REQUEST_FIELDS}
        effort = body.get("reasoning_effort")
        if isinstance(effort, str) and effort in REASONING_EFFORTS:  # an enum, so it cannot carry prompt material; anything else is dropped
            outgoing["reasoning_effort"] = effort
        outgoing["model"] = local
        outgoing["max_tokens"] = plan.max_tokens
        outgoing["max_completion_tokens"] = plan.max_tokens
        outgoing.pop("max_output_tokens", None)
        if not outgoing.get("tools"):
            outgoing.pop("tool_choice", None)
            outgoing.pop("tools", None)
        options = outgoing.get("options")
        if isinstance(options, dict):
            outgoing["options"] = {k: v for k, v in options.items() if k not in ("num_predict", "max_tokens")}
        if stream:
            options = outgoing.get("stream_options")
            merged = dict(options) if isinstance(options, dict) else {}
            merged["include_usage"] = True
            outgoing["stream_options"] = merged
        url = record.endpoint_url.rstrip("/") + "/v1/chat/completions"
        headers = {"Accept": "text/event-stream" if stream else "application/json"}
        if record.endpoint_token:
            headers["Authorization"] = f"Bearer {record.endpoint_token}"
        return client.build_request("POST", url, json=outgoing, headers=headers)

    def settle(
        plan: _Plan,
        account: Account,
        producer_id: str,
        reported: tuple[int, int],
        completion_bytes: int,
        *,
        ttft_ms: float | None = None,
        completion_txt: str | None = None,
    ) -> dict[str, Any]:
        """Settle against the escrow taken at plan time: the metered charge can never exceed it, so it is never free."""
        counted = token_counter.count(plan.model_id, completion_txt) if completion_txt is not None else None
        prompt, completion, billed = meter_usage(reported[0], reported[1], plan.prompt_bytes, completion_bytes, plan.max_tokens,
                                                 counted_completion=counted)
        receipt = store.settle(plan.request_id, account.account_id, producer_id, plan.model_id, prompt, completion, billed, plan.price_per_1k, fee)
        billed = receipt.billed_tokens
        prompt = min(prompt, billed)
        completion = billed - prompt
        latency_ms = max(0.0, (time.monotonic() - plan.started_monotonic) * 1000.0) if plan.started_monotonic > 0.0 else 0.0
        clean_ttft = round(max(0.0, float(ttft_ms)), 3) if ttft_ms is not None else round(latency_ms, 3)
        tokens_per_s = round(completion / (latency_ms / 1000.0), 3) if latency_ms > 0.0 and completion > 0 else 0.0
        store.record_usage_telemetry(
            request_id=plan.request_id,
            consumer_id=account.account_id,
            producer_id=producer_id,
            requested_model=plan.requested_model or plan.model_id,
            routed_model=plan.model_id,
            routing_mode=plan.routing_mode,
            task_domain=plan.task_domain,
            language=plan.language,
            client_sdk=plan.client_sdk,
            app_title=plan.app_title,
            is_stream=plan.is_stream,
            latency_ms=latency_ms,
            ttft_ms=clean_ttft,
            tokens_per_s=tokens_per_s,
            prompt_tokens=prompt,
            completion_tokens=completion,
            billed_tokens=billed,
            charged_hmt=receipt.charge,
            now_utc=clock(),
        )
        return {
            "price_per_1k": plan.price_per_1k,
            "charged_hmt": receipt.charge,
            "producer_id": producer_id,
            "mechanism": plan.mechanism,
            "request_id": plan.request_id,
            "billed_tokens": billed,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "task_domain": plan.task_domain,
            "routing_mode": plan.routing_mode,
            "ttft_ms": clean_ttft,
            "tokens_per_s": tokens_per_s,
        }

    def upstream_exhausted(
        plan: _Plan,
        timed_out: ProducerRecord | None,
        *,
        account: Account | None = None,
        reasons: Sequence[str] = (),
    ) -> RouterError:
        """The explicit error once every candidate failed; a timeout is never opaque: ``model_loading`` only when the producer reported the model not loaded, else an explicit 504."""
        if timed_out is not None:
            if timed_out.model_state(plan.model_id) is False:
                return model_loading_error(plan.model_id, _cold_start_of(timed_out, plan.model_id))
            return RouterError(504, "The producer did not answer in time; you were not charged.", "api_error", "upstream_timeout")
        # A 502 burst was previously unattributable (the Cloud Run entries carried no text): name the model, producers, and per-producer failure reasons (never keys or prompts).
        reasons_summary = ",".join(reasons[:8]) if reasons else "none_recorded"
        LOGGER.warning(
            "upstream_failure: every producer failed model=%s request_id=%s candidates=%d producers=%s reasons=%s",
            plan.model_id,
            plan.request_id,
            len(plan.candidates),
            ",".join(r.account_id for r in plan.candidates[:8]),
            reasons_summary,
        )
        if account is not None:
            latency_ms = max(0.0, (time.monotonic() - plan.started_monotonic) * 1000.0) if plan.started_monotonic > 0.0 else 0.0
            store.record_usage_telemetry(
                request_id=plan.request_id,
                consumer_id=account.account_id,
                producer_id="upstream_failure",
                requested_model=plan.requested_model or plan.model_id,
                routed_model=plan.model_id,
                routing_mode=plan.routing_mode,
                task_domain=plan.task_domain,
                language=plan.language,
                client_sdk=plan.client_sdk,
                app_title=plan.app_title,
                is_stream=plan.is_stream,
                latency_ms=latency_ms,
                prompt_tokens=0,
                completion_tokens=0,
                billed_tokens=0,
                charged_hmt=0.0,
                now_utc=clock(),
            )
        return RouterError(502, "Every producer for this model failed; you were not charged.", "api_error", "upstream_failure")

    cooldown_until: dict[str, float] = {}
    cooldown_lock = threading.Lock()

    def _cooling(record: ProducerRecord) -> bool:
        with cooldown_lock:
            return cooldown_until.get(record.endpoint_url, 0.0) > clock()

    def _mark_failed(record: ProducerRecord) -> None:
        with cooldown_lock:
            cooldown_until[record.endpoint_url] = clock() + ENDPOINT_COOLDOWN_S

    def _mark_ok(record: ProducerRecord) -> None:
        with cooldown_lock:
            cooldown_until.pop(record.endpoint_url, None)

    def chat_blocking(plan: _Plan, account: Account, body: Mapping[str, Any]) -> JSONResponse:
        timed_out: ProducerRecord | None = None
        failure_reasons: list[str] = []
        for record in plan.candidates:
            request = producer_request(record, plan, body, stream=False)
            if request is None:
                failure_reasons.append(f"{record.account_id}:skipped_request")
                continue
            payload: Any = None
            why = "no completion choice"  # the reason named in the log when this producer is marked failed; never a key or prompt
            try:
                upstream = client.send(request, stream=True)
                try:
                    if upstream.status_code != 200:
                        why = f"HTTP {upstream.status_code}"
                    if upstream.status_code == 200:
                        raw = read_limited(upstream, max_bytes=MAX_PRODUCER_RESPONSE_BYTES, deadline=time.monotonic() + PRODUCER_DEADLINE_S)
                        payload = json.loads(raw)
                finally:
                    upstream.close()
            except (httpx.HTTPError, ValueError, UpstreamLimitError) as exc:
                payload = None
                why = type(exc).__name__
                if isinstance(exc, httpx.TimeoutException) and timed_out is None:
                    timed_out = record
            if not isinstance(payload, dict) or not has_completion_choice(payload):
                failure_reasons.append(f"{record.account_id}:{why}")
                LOGGER.warning("producer %s failed request %s: %s", record.account_id, plan.request_id, why)
                _mark_failed(record)
                continue
            _mark_ok(record)
            reported = _usage_pair(payload)
            cbytes = completion_byte_count(payload, delta=False)
            if reported is None:
                reported = (estimate_tokens(plan.prompt_bytes), estimate_tokens(cbytes))
            try:
                info = settle(plan, account, record.account_id, reported, cbytes,
                              completion_txt=completion_text(payload, delta=False))
            except (InsufficientBalance, DuplicateRequest, UnknownAccount):
                raise RouterError(402, "Balance changed while the request was running.", "insufficient_quota", "insufficient_balance") from None
            payload["model"] = _public_model(plan.model_id)
            payload["usage"] = {
                "prompt_tokens": info["prompt_tokens"],
                "completion_tokens": info["completion_tokens"],
                "total_tokens": info["billed_tokens"],
            }
            payload["hivemind"] = {
                **{k: info[k] for k in ("price_per_1k", "charged_hmt", "producer_id", "mechanism", "request_id")},
                "served_model": _public_model(plan.model_id),
                "requested_model": _public_model(plan.requested_model or plan.model_id),
                "routing_mode": plan.routing_mode,
                "local_model": record.local_name(plan.model_id) or plan.model_id,
                **_served_context(record, plan.model_id),
                **({"expert_id": plan.routed_expert_id} if plan.routed_expert_id else {}),
                **({"cluster_id": plan.routed_cluster_id} if plan.routed_cluster_id else {}),
            }
            resp_headers: dict[str, str] = {}
            if plan.routed_expert_id:
                resp_headers["X-HiveMind-Expert-Id"] = plan.routed_expert_id
            if plan.routed_cluster_id:
                resp_headers["X-HiveMind-Cluster-Id"] = plan.routed_cluster_id
            return JSONResponse(payload, headers=resp_headers)
        raise upstream_exhausted(plan, timed_out, account=account, reasons=failure_reasons)

    def chat_streaming(plan: _Plan, account: Account, body: Mapping[str, Any]) -> StreamingResponse:
        timed_out: ProducerRecord | None = None
        failure_reasons: list[str] = []
        for record in plan.candidates:
            request = producer_request(record, plan, body, stream=True)
            if request is None:
                failure_reasons.append(f"{record.account_id}:skipped_request")
                continue
            try:
                upstream = client.send(request, stream=True)
            except httpx.HTTPError as exc:
                if isinstance(exc, httpx.TimeoutException) and timed_out is None:
                    timed_out = record
                failure_reasons.append(f"{record.account_id}:{type(exc).__name__}")
                LOGGER.warning("producer %s failed request %s: %s", record.account_id, plan.request_id, type(exc).__name__)
                _mark_failed(record)
                continue
            if upstream.status_code != 200:
                upstream.close()
                failure_reasons.append(f"{record.account_id}:HTTP {upstream.status_code}")
                LOGGER.warning("producer %s answered %s for %s", record.account_id, upstream.status_code, plan.request_id)
                _mark_failed(record)
                continue
            _mark_ok(record)
            stream_headers = {"Cache-Control": "no-cache"}
            if plan.routed_expert_id:
                stream_headers["X-HiveMind-Expert-Id"] = plan.routed_expert_id
            if plan.routed_cluster_id:
                stream_headers["X-HiveMind-Cluster-Id"] = plan.routed_cluster_id
            return StreamingResponse(_stream_body(plan, account, record.account_id, upstream, _served_context(record, plan.model_id)), media_type="text/event-stream", headers=stream_headers)
        raise upstream_exhausted(plan, timed_out, account=account, reasons=failure_reasons)

    def _stream_body(plan: _Plan, account: Account, producer_id: str, upstream: httpx.Response, served: Mapping[str, int]) -> Iterator[bytes]:
        public = _public_model(plan.model_id)
        completion_bytes = 0
        stream_text: list[str] = []
        reported: tuple[int, int] | None = None
        completion_id = "chatcmpl-" + plan.request_id
        settled = False
        failed = False
        produced = False
        first_token_monotonic: float | None = None

        def finish() -> dict[str, Any] | None:
            nonlocal settled
            settled = True
            usage = reported if reported is not None else (estimate_tokens(plan.prompt_bytes), estimate_tokens(completion_bytes))
            if not produced:
                usage = (0, 0)  # no choice chunk ever arrived: the producer did no work, so nothing is billed
            stream_ttft_ms = (
                max(0.0, (first_token_monotonic - plan.started_monotonic) * 1000.0)
                if (first_token_monotonic is not None and plan.started_monotonic > 0.0)
                else None
            )
            try:
                return settle(plan, account, producer_id, usage, completion_bytes, ttft_ms=stream_ttft_ms,
                              completion_txt="".join(stream_text))
            except (InsufficientBalance, DuplicateRequest, UnknownAccount):
                LOGGER.warning("settlement failed for %s", plan.request_id)
                return None

        try:
            try:
                deadline = time.monotonic() + PRODUCER_DEADLINE_S
                for line in limited_lines(upstream, max_bytes=MAX_PRODUCER_RESPONSE_BYTES, max_line=MAX_SSE_LINE_BYTES, deadline=deadline):
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if isinstance(chunk.get("choices"), list) and chunk["choices"]:
                        if first_token_monotonic is None:
                            first_token_monotonic = time.monotonic()
                        produced = True
                    completion_id = str(chunk.get("id", completion_id))
                    completion_bytes += completion_byte_count(chunk, delta=True)
                    stream_text.append(completion_text(chunk, delta=True))
                    pair = _usage_pair(chunk)
                    if pair is not None:
                        reported = pair
                    chunk["model"] = public
                    yield _sse(chunk)
            except (httpx.HTTPError, UpstreamLimitError):
                failed = True
            info = finish()
            if failed:
                yield _sse({"error": {"message": "The producer connection broke mid-stream.", "type": "api_error", "code": "upstream_failure"}})
            summary = (
                {k: info[k] for k in ("price_per_1k", "charged_hmt", "producer_id", "mechanism", "request_id")}
                if info is not None
                else {"price_per_1k": plan.price_per_1k, "charged_hmt": 0.0, "producer_id": producer_id, "mechanism": plan.mechanism, "request_id": plan.request_id}
            )
            yield _sse({"id": completion_id, "object": "chat.completion.chunk", "created": int(clock()), "model": public, "choices": [], "hivemind": {**summary, **served}})
            yield b"data: [DONE]\n\n"
        finally:
            upstream.close()
            try:
                if not settled:
                    finish()
            finally:
                store.release_hold(plan.request_id)

    # ------------------------------------------------------------------ endpoints
    def build_live_telemetry_snapshot() -> dict[str, Any]:
        """Build a unified real-life GCP production telemetry snapshot across all router stores and coordinators."""
        from datetime import datetime

        from hivemind.router.opentrainer import build_opentrainer_status_payload
        from hivemind.router.t4_visibility import build_t4_visibility_payload

        now = clock()
        _refresh_reconnected_fleet_if_needed(now)
        iso_now = datetime.fromtimestamp(now, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        accounts_summary = store.public_accounts_summary(now_utc=now, window_s=86_400.0)
        models_raw = store.live_models(now, PRODUCER_TTL_S)
        public_models = [_public_model(AUTO_MODEL), *(_public_model(m) for m in models_raw)]
        fleet = store.list_hiveminder_accounts(now_utc=now, ttl_s=PRODUCER_TTL_S)
        scale = store.producer_fleet_scale_status(now_utc=now, ttl_s=PRODUCER_TTL_S)
        live_rows = [r for r in fleet if r["status"] == "live"]
        t4_doc = build_t4_visibility_payload(
            now_utc=now,
            live_models=models_raw,
            active_producers_count=max(1, int(scale["live_producer_accounts"])),
            distinct_physical_gpus=max(1, int(scale["distinct_physical_gpus"])),
        )
        # Read the T4 block from the keys the visibility payload actually emits (hardware, governor, qlora_progress);
        # the previous keys did not exist, so every figure here was a literal fallback dressed as live telemetry.
        t4_hw = t4_doc.get("hardware") or {}
        t4_gov = t4_doc.get("governor") or {}
        t4_qlora = t4_doc.get("qlora_progress") or {}
        t4_telemetry_status = str(t4_doc.get("telemetry_status") or "NO_TELEMETRY_RECEIVED")
        ot_doc = build_opentrainer_status_payload(
            trainer_accounts=store.list_trainer_accounts(),
            opentrainer_nodes=store.list_opentrainer_nodes(),
            recent_rounds=store.list_opentrainer_rounds(limit=20),
            now_utc=now,
        )
        ot_fleet = ot_doc.get("live_opentrainer_fleet") or {}
        ot_cat = ot_doc.get("portal_category") or {}
        ot_rounds = ot_doc.get("recent_training_rounds") or []
        usage_doc = store.usage_capture_summary(now_utc=now, window_s=86_400.0)
        producers_block = {
            "total_hiveminders": len(fleet),
            "live_hiveminders": len(live_rows),
            "distinct_physical_gpus": scale["distinct_physical_gpus"],
            "live_endpoints": sum(int(r["live_endpoints"]) for r in live_rows),
            "total_capacity_1k": round(sum(float(r["capacity_1k"] or 0.0) for r in live_rows), 2),
            "live_handles": [r["handle"] for r in live_rows],
        }
        t4_block = {
            "node_name": t4_doc.get("node_name"),
            "gpu_name": t4_hw.get("primary_gpu"),
            "vram_total_mib": t4_hw.get("vram_total_mib"),
            "vram_used_mib": t4_hw.get("vram_used_mib"),
            "vram_free_mib": t4_hw.get("vram_free_mib"),
            "governor_state": t4_gov.get("state"),
            "assimilated_workunits": t4_qlora.get("assimilated_workunits"),
            "total_cobblestones": t4_qlora.get("verified_cobblestones"),
            "head_workunit": t4_qlora.get("chain_head_workunit"),
            "held_out_nll_baseline": t4_qlora.get("held_out_eval_loss_before"),
            "held_out_nll_current": t4_qlora.get("held_out_eval_loss_after"),
            # Freshness of the figures above: FRESH only when a governor push arrived within the window.
            "telemetry_status": t4_telemetry_status,
            "telemetry_age_s": t4_doc.get("telemetry_age_s"),
            "telemetry_source": t4_doc.get("telemetry_source"),
            "data_source": "T4_LIVE_PUSH" if t4_telemetry_status == "FRESH" else f"T4_SNAPSHOT_NOT_LIVE ({t4_telemetry_status})",
        }
        usage_block = {
            "total_requests": int(usage_doc.get("total_requests", 0)),
            "stream_requests": int(usage_doc.get("stream_requests", 0)),
            "total_billed_tokens": int(usage_doc.get("total_billed_tokens", 0)),
            "total_charged_hmt": float(usage_doc.get("total_charged_hmt", 0.0)),
            "latency_ms": usage_doc.get("latency_ms") or {},
            "by_model": usage_doc.get("by_model") or [],
            "by_producer": usage_doc.get("by_producer") or [],
            "by_producer_role": usage_doc.get("by_producer_role") or [],
            "totals": {
                "requests": int(usage_doc.get("total_requests", 0)),
                "billed_tokens": int(usage_doc.get("total_billed_tokens", 0)),
                "charged_hmt": float(usage_doc.get("total_charged_hmt", 0.0)),
            },
        }
        k_service = os.environ.get("K_SERVICE", "").strip()
        replica_url = os.environ.get("HIVEMIND_ROUTER_REPLICA_URL", "").strip()
        total_reg_accounts = int(accounts_summary.get("total_registered_accounts", 0) or 0)
        if k_service:
            telem_status = "LIVE_GCP_PRODUCTION"
            telem_status_basis = f"GCP_CLOUD_RUN_K_SERVICE ({k_service})"
        elif replica_url:
            telem_status = "LIVE_GCP_PRODUCTION"
            telem_status_basis = "LITESTREAM_REPLICA_URL"
        elif total_reg_accounts > 0:
            telem_status = "LIVE_GCP_PRODUCTION"
            telem_status_basis = "POPULATED_ROUTER_STORE"
        else:
            telem_status = "LOCAL_EMPTY_ROUTER_STORE"
            telem_status_basis = "EMPTY_UNCONFIGURED_ROUTER_STORE"

        ot_total_nodes = ot_fleet.get("total_registered_nodes")
        ot_active_nodes = ot_fleet.get("active_trainer_nodes")

        return {
            "object": "hivemind.live_telemetry",
            "status": telem_status,
            "status_basis": telem_status_basis,
            "generated_at_utc": round(now, 3),
            "generated_at_iso": iso_now,
            "accounts": accounts_summary,
            "models": {
                "live_count": len(public_models),
                "live_models_count": len(public_models),
                "live_models": public_models,
            },
            "producers": producers_block,
            "producer_fleet": producers_block,
            "t4_boinc": t4_block,
            "tesla_t4_boinc": t4_block,
            "opentrainer": {
                "coordinator": "opentrainer",
                "status": ot_doc.get("status", "NOT_REPORTED"),
                "status_basis": ot_doc.get("status_basis"),
                "version": ot_doc.get("version", "1.0.0-s36"),
                "topic": (ot_doc.get("active_task_offer") or {}).get("topic", "hivemind.amcp.federation.v1"),
                "registered_trainer_accounts_count": int(ot_cat.get("registered_trainer_accounts_count", 0)),
                "total_registered_nodes": int(ot_total_nodes) if ot_total_nodes is not None else None,
                "active_trainer_nodes": int(ot_active_nodes) if ot_active_nodes is not None else None,
                "accepted_rounds_count": len(ot_rounds),
                # None until a round is recorded: 1.7772 was the Stage-2 soak's final loss, not this fleet's figure.
                "latest_eval_loss": float(ot_rounds[0]["eval_loss"]) if ot_rounds and ot_rounds[0].get("eval_loss") is not None else None,
                "latest_eval_loss_source": "RECORDED_ROUND" if ot_rounds and ot_rounds[0].get("eval_loss") is not None else "NO_ROUNDS_RECORDED_YET",
                "moe_self_training": ot_doc.get("moe_self_training_progress") or {},
            },
            "usage_24h": usage_block,
            "usage_capture": usage_block,
            "steam": {
                "app_id": 3133700,
                "edition": "USS HiveMind NCC-31337: Astrophysics Exoplanet Hunter (Free Steam Edition)",
                "preemption_target_sla_ms": 1500,
                "preemption_sla_basis": "design_target_not_measured_on_router",
            },
        }

    @app.options("/v1/hivemind/live-telemetry")
    @app.options("/v1/live-telemetry")
    def live_telemetry_options() -> JSONResponse:
        return JSONResponse(
            {"ok": True},
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, OPTIONS",
                "Access-Control-Allow-Headers": "*",
                "Cache-Control": "no-store",
            },
        )

    @app.get("/v1/hivemind/live-telemetry")
    @app.get("/v1/live-telemetry")
    def get_live_telemetry() -> JSONResponse:
        """Public CORS-enabled real-life production telemetry endpoint consumed by all GCP Web UI pages."""
        return JSONResponse(
            build_live_telemetry_snapshot(),
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, OPTIONS",
                "Cache-Control": "no-store",
            },
        )

    @app.api_route("/health", methods=["GET", "HEAD"])  # Cloud Run's front end swallows /healthz, so the same probe is also served here
    @app.api_route("/healthz", methods=["GET", "HEAD"])
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/portal", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/playground", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/life-as-a-bee", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/fr", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/en", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/es", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/de", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/zh", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def portal(request: Request) -> HTMLResponse:
        from hivemind.router.portal_page import PORTAL_SUPPORTED_LANGS, normalize_portal_lang

        path_lang = request.url.path.lstrip("/").lower()
        raw_lang = path_lang if path_lang in PORTAL_SUPPORTED_LANGS else request.query_params.get("lang")
        portal_lang = normalize_portal_lang(raw_lang)
        nonce = secrets.token_urlsafe(18)
        page = render_portal_page(
            google.client_id if google else None,
            nonce,
            lang=portal_lang,
            live_telemetry=build_live_telemetry_snapshot(),
        )
        return HTMLResponse(
            page,
            headers={
                "Content-Security-Policy": portal_content_security_policy(nonce),
                "Cache-Control": "no-store",
                "Content-Language": portal_lang,
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "strict-origin-when-cross-origin",
            },
        )

    @app.get("/v1/hivemind/life-as-a-bee")
    def life_as_a_bee() -> dict[str, Any]:
        """Public 'Life as a Bee' dashboard payload: 24h bee lifecycle, 15 real end-user benchmark scenarios, and per-bee usage guide."""
        from hivemind.router.life_as_a_bee import life_as_a_bee_payload

        return life_as_a_bee_payload(live_telemetry=build_live_telemetry_snapshot())

    @app.api_route("/benchmarks", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/comparatif", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def benchmarks_page(request: Request) -> HTMLResponse:
        """Multilingual (FR/EN/ES/DE/ZH) End-to-End Bee Benchmark, Frontier LLM Comparison & Swarm Capacity Infographic page."""
        from hivemind.router.benchmarks_page import (
            SUPPORTED_BENCHMARK_LANGS,
            render_benchmarks_page,
        )

        raw_lang = (request.query_params.get("lang") or "").strip().lower()[:2]
        if raw_lang in SUPPORTED_BENCHMARK_LANGS:
            lang = raw_lang
        elif request.url.path == "/comparatif":
            lang = "fr"
        else:
            accept = (request.headers.get("accept-language") or "").lower()
            lang = next((code for code in SUPPORTED_BENCHMARK_LANGS if code in accept), "fr")
        nonce = secrets.token_urlsafe(18)
        page = render_benchmarks_page(
            lang=lang,
            nonce=nonce,
            live_telemetry=build_live_telemetry_snapshot(),
        )
        return HTMLResponse(
            page,
            headers={
                "Content-Security-Policy": portal_content_security_policy(nonce),
                "Cache-Control": "no-store",
                "Vary": "Accept-Language",
                "Content-Language": lang,
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "strict-origin-when-cross-origin",
            },
        )

    @app.get("/v1/hivemind/benchmarks")
    def benchmarks_api() -> dict[str, Any]:
        """Public JSON telemetry for all 18 E2E Bee benchmarks, honest frontier LLM comparison, and swarm capacity."""
        from hivemind.router.benchmarks_page import benchmarks_payload

        return benchmarks_payload(live_telemetry=build_live_telemetry_snapshot())

    @app.get("/v1/hivemind/benchmarks/infographic.svg")
    def benchmarks_infographic_svg() -> Any:
        """High-resolution SVG infographic of HiveMind swarm capacity, MoE gains, and LLM Pareto comparison."""
        from fastapi.responses import Response as _FastAPIResponse

        from hivemind.router.benchmarks_page import render_hivemind_capacity_infographic_svg

        return _FastAPIResponse(
            content=render_hivemind_capacity_infographic_svg(live_telemetry=build_live_telemetry_snapshot()),
            media_type="image/svg+xml",
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.api_route("/manifesto", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/manifeste", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def manifesto_page(request: Request) -> HTMLResponse:
        """Bilingual (FR/EN) Citizen AI Manifesto page grounded in Reddit community discussions and linked to the GCP Portal."""
        from hivemind.router.manifesto_page import pick_manifesto_language, render_manifesto_page

        default_lang = "fr" if request.url.path == "/manifeste" else "fr"
        lang = pick_manifesto_language(
            request.query_params.get("lang"),
            request.headers.get("accept-language"),
            default=default_lang,
        )
        if request.url.path == "/manifeste" and not request.query_params.get("lang"):
            lang = "fr"
        nonce = secrets.token_urlsafe(18)
        page = render_manifesto_page(
            lang=lang,
            nonce=nonce,
            live_telemetry=build_live_telemetry_snapshot(),
        )
        return HTMLResponse(
            page,
            headers={
                "Content-Security-Policy": portal_content_security_policy(nonce),
                "Cache-Control": "no-store",
                "Vary": "Accept-Language",
                "Content-Language": lang,
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "strict-origin-when-cross-origin",
            },
        )

    @app.get("/v1/hivemind/manifesto")
    def manifesto_api() -> dict[str, Any]:
        """Public JSON telemetry for the HiveMind Citizen AI Manifesto, Reddit thread synthesis, and live GCP metrics."""
        from hivemind.router.manifesto_page import manifesto_payload

        return manifesto_payload(live_telemetry=build_live_telemetry_snapshot())

    @app.get("/v1/hivemind/catalog")
    def catalog() -> dict[str, Any]:
        """Public list of capability tiers (which model fits which GPU); static data, no account needed."""
        return catalog_payload()

    @app.get("/v1/hivemind/swarm-plan")
    def swarm_plan() -> dict[str, Any]:
        """Public Season 19 (HM-S19-Q35) Qwen 3.5 Coding & Usage-Driven Idle/Nocturnal MoE Plan for Bees and Hive Miners."""
        from hivemind.core.qwen35_usage_moe_orchestrator import (
            QWEN35_HARDWARE_TIERS,
            QWEN35_SPECIALIZED_BEES,
            UsageDrivenQwen35MoEOrchestrator,
            build_seven_day_orchestration_plan,
        )

        orch = UsageDrivenQwen35MoEOrchestrator()
        return {
            "object": "hivemind.swarm_plan",
            "season": "HM-S19-Q35",
            "title": "Operation Qwen 3.5 Coding Mastery, Big-GPU Producer Tiers & Usage-Driven Idle/Nocturnal MoE",
            "epic_issue": "https://github.com/xaviercallens/HiveMind/issues/238",
            "doc_path": "docs/SWARM_MINERS_AND_BEES_PROPOSAL_S19.md",
            "miner_hardware_tiers": QWEN35_HARDWARE_TIERS,
            "specialized_bees": list(QWEN35_SPECIALIZED_BEES),
            "target_cluster_shares": orch.compute_cluster_target_shares(),
            "bee_priority_scores": orch.compute_bee_priority_scores(),
            "training_windows": {
                "nocturnal_deep_window_local": "22:00-07:00 (idle >= 120s, temp < 76C, 80-160 QLoRA steps, 45m Multi-Krum + ISO-CTS sync)",
                "daytime_micro_idle_window_local": "07:00-22:00 (idle >= 30s, 20-40 step micro-batches, <1.0s preemption with host-RAM EF21 flush)",
            },
            "seven_day_roadmap": build_seven_day_orchestration_plan(),
        }

    @app.get("/v1/hivemind/international-launch-readiness")
    def international_launch_readiness() -> dict[str, Any]:
        """Public mathematical, social, and economic readiness model for the International English Launch (HM-S19-INTL)."""
        from hivemind.economy.international_launch_model import (
            evaluate_international_launch_readiness,
        )

        payload = evaluate_international_launch_readiness()
        payload["live_store_scale_status"] = store.producer_fleet_scale_status(clock(), PRODUCER_TTL_S, target_producers=100)
        return payload

    @app.get("/v1/hivemind/producers/scale-100-status")
    def producers_scale_100_status() -> dict[str, Any]:
        """Live 100-Producer International Launch scaling gate, regional shards, hardware tiers, and AMCP mesh status."""
        from hivemind.economy.international_launch_model import (
            build_100_producer_international_fleet_plan,
        )
        from hivemind.swarm.amcp_eda_traffic_sustainer import plan_100_producer_mesh_scaling

        live_status = store.producer_fleet_scale_status(clock(), PRODUCER_TTL_S, target_producers=100)
        live_accounts = int(live_status.get("live_producer_accounts", 0))
        fleet_plan = dict(build_100_producer_international_fleet_plan(active_producers=max(1, live_accounts)))
        fleet_plan["live_producer_accounts"] = live_accounts
        return {
            "object": "hivemind.producer_scale_100_status",
            "live_store_scale_status": live_status,
            "hundred_producer_fleet_plan": fleet_plan,
            "amcp_mesh_scaling": plan_100_producer_mesh_scaling(
                active_producers=live_accounts,
                live_endpoints=int(live_status.get("live_endpoints", 0)),
            ),
        }

    @app.post("/v1/hivemind/producers/scale-100-simulate")
    async def producers_scale_100_simulate(request: Request) -> dict[str, Any]:
        """Simulate the 100-producer geo-sharded topology and P2C residency-aware dispatcher under custom traffic."""
        from hivemind.economy.international_launch_model import (
            build_100_producer_international_fleet_plan,
        )
        from hivemind.swarm.amcp_eda_traffic_sustainer import (
            plan_100_producer_mesh_scaling,
            select_100_node_optimal_producer,
        )

        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many requests; try again in a minute.", "rate_limit_error", "rate_limited")
        raw = await request.body()
        body = _parse_json_dict(raw)

        active_producers = _finite_int(body.get("active_producers"), 100, 4, 1000, "active_producers")
        standby_prosumers = _finite_int(body.get("standby_prosumers"), 160, 0, 5000, "standby_prosumers")
        arrival_rate = _finite_float(body.get("arrival_rate_req_per_s"), 24.0, 0.1, 500.0, "arrival_rate_req_per_s")
        client_region = str(body.get("client_region", "eu-west"))[:32]
        model_id = str(body.get("model_id", "hivemind/qwen3.5-coder-14b"))[:128]

        def _run_sim() -> dict[str, Any]:
            fleet_plan = build_100_producer_international_fleet_plan(
                active_producers=active_producers,
                standby_prosumers=standby_prosumers,
                arrival_rate_req_per_s=arrival_rate,
            )
            regions = ("eu-west", "us-east", "us-west", "ap-northeast")
            synthetic_candidates = [
                {
                    "account_id": f"producer-{i:03d}",
                    "endpoint_id": f"ep-{i % 2}",
                    "region": regions[i % len(regions)],
                    "loaded": (i % 3 == 0),
                    "inflight": i % 5,
                    "capacity_1k": 20 + (i % 4) * 10,
                    "models": [model_id],
                }
                for i in range(active_producers)
            ]
            dispatch_sample = select_100_node_optimal_producer(
                synthetic_candidates,
                model_id=model_id,
                client_region=client_region,
            )
            return {
                "object": "hivemind.producer_scale_100_simulation",
                "fleet_plan": fleet_plan,
                "amcp_mesh_scaling": plan_100_producer_mesh_scaling(active_producers=active_producers),
                "p2c_dispatch_sample": dispatch_sample,
            }

        return await run_in_threadpool(_run_sim)

    @app.get("/v1/hivemind/bees/rusty-sundials")
    def get_rusty_sundials_bee() -> dict[str, Any]:
        """Public Bring-Your-Own-Bee (BYOB) descriptor for Xavier's flagship scientific bee (hivemind/bee-rusty-sundials)."""
        from hivemind.swarm.rusty_sundials_scientific_bee import rusty_sundials_bee_descriptor

        return rusty_sundials_bee_descriptor()

    @app.post("/v1/hivemind/bees/rusty-sundials/rescue")
    async def rescue_rusty_sundials_calculation(request: Request) -> dict[str, Any]:
        """Deterministic numeric calculation rescue & physical/mathematical structural analysis across astronomy, fluid mechanics, quantum fluids & genetics."""
        from hivemind.swarm.rusty_sundials_scientific_bee import rescue_numeric_calculation

        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many requests; try again in a minute.", "rate_limit_error", "rate_limited")
        raw = await request.body()
        body = _parse_json_dict(raw)
        prompt = str(body.get("prompt", "Rescue numerical PDE/ODE calculation"))[:2048]
        domain = str(body["domain"])[:64] if body.get("domain") else None
        steps = _finite_int(body.get("steps"), 64, 4, 256, "steps")
        dt = _finite_float(body.get("dt"), 0.01, 1e-5, 0.1, "dt")
        result = await run_in_threadpool(rescue_numeric_calculation, prompt, domain, steps, dt)
        return result.to_dict()

    jepa_lock = threading.Lock()
    jepa_state: dict[str, Any] = {
        "engine": jepa_leanlm_engine,
        "semantic_router": jepa_semantic_router,
    }

    def _get_jepa_semantic_router() -> Any:
        with jepa_lock:
            if jepa_state["semantic_router"] is None:
                if jepa_state["engine"] is not None and hasattr(jepa_state["engine"], "semantic_router"):
                    jepa_state["semantic_router"] = jepa_state["engine"].semantic_router
                else:
                    try:
                        from hivemind.jepa.jepa_leanlm_integration import JepaAlveoleIntegrationRouter

                        jepa_state["semantic_router"] = JepaAlveoleIntegrationRouter()
                    except ModuleNotFoundError:
                        from hivemind.jepa.jepa_leanlm_lite import LiteJepaSemanticRouter

                        jepa_state["semantic_router"] = LiteJepaSemanticRouter()
            return jepa_state["semantic_router"]

    def _get_jepa_leanlm_engine() -> Any:
        with jepa_lock:
            if jepa_state["engine"] is None:
                try:
                    from hivemind.jepa.jepa_leanlm_server import JepaLeanLMEngine

                    jepa_state["engine"] = JepaLeanLMEngine(
                        d_model=64,
                        n_heads=4,
                        n_layers=2,
                        lora_rank=8,
                        prefer_cuda=False,
                        semantic_router=jepa_state["semantic_router"],
                    )
                except ModuleNotFoundError:
                    from hivemind.jepa.jepa_leanlm_lite import LiteJepaLeanLMEngine

                    jepa_state["engine"] = LiteJepaLeanLMEngine(
                        semantic_router=jepa_state["semantic_router"],
                    )
                if jepa_state["semantic_router"] is None:
                    jepa_state["semantic_router"] = jepa_state["engine"].semantic_router
            return jepa_state["engine"]

    @app.get("/v1/hivemind/bees/jepa-leanlm")
    def get_jepa_leanlm_bee() -> dict[str, Any]:
        """Public BYOB descriptor for JEPA-LeanLM (`hivemind/jepa-leanlm` / `hivemind/bee-lean-prover`)."""
        from hivemind.jepa.jepa_leanlm_lite import jepa_leanlm_bee_descriptor_lite

        now = clock()
        live_set = set(store.live_models(now, PRODUCER_TTL_S))
        engine_ref = _get_jepa_leanlm_engine()
        router_ref = _get_jepa_semantic_router()
        backend = "numpy_lite" if type(engine_ref).__name__ == "LiteJepaLeanLMEngine" else "torch"
        return jepa_leanlm_bee_descriptor_lite(
            total_indexed_theorems=len(engine_ref.theorems),
            counts_by_source=engine_ref.counts_by_source(),
            live_on_swarm="bee-lean-prover" in live_set,
            semantic_router_health=router_ref.health_summary(),
            runtime_backend=backend,
        )

    @app.post("/v1/hivemind/bees/jepa-leanlm/retrieve")
    async def jepa_leanlm_retrieve_route(request: Request) -> dict[str, Any]:
        """Deterministic CPU JEPA-LeanLM premise retrieval across built-in `HiveMindSpec` and configured corpora."""
        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many requests; try again in a minute.", "rate_limit_error", "rate_limited")
        raw = await request.body()
        body = _parse_json_dict(raw)
        query_raw = body.get("query")
        if not isinstance(query_raw, str) or not query_raw.strip():
            raise RouterError(400, "'query' must be a non-empty string.", "invalid_request_error", "invalid_request")
        query = query_raw.strip()[:2048]
        top_k = _finite_int(body.get("top_k"), 5, 1, 10, "top_k")
        dom_raw = body.get("domain_filter")
        domain_filter = str(dom_raw).strip()[:64] if isinstance(dom_raw, str) and dom_raw.strip() else None

        def _run_retrieve() -> dict[str, Any]:
            engine = _get_jepa_leanlm_engine()
            return engine.retrieve(query, top_k=top_k, domain_filter=domain_filter)

        return await run_in_threadpool(_run_retrieve)

    @app.post("/v1/hivemind/bees/jepa-leanlm/prove")
    async def jepa_leanlm_prove_route(request: Request) -> dict[str, Any]:
        """Deterministic JEPA-LeanLM proof synthesis, REPL header split, and Tri-Axial Epistemic Audit."""
        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many requests; try again in a minute.", "rate_limit_error", "rate_limited")
        raw = await request.body()
        body = _parse_json_dict(raw)
        raw_prompt = body.get("prompt") if isinstance(body.get("prompt"), str) else body.get("target_signature")
        if not isinstance(raw_prompt, str) or not raw_prompt.strip():
            raise RouterError(
                400,
                "Either 'prompt' or 'target_signature' must be a non-empty string.",
                "invalid_request_error",
                "invalid_request",
            )
        prompt = raw_prompt.strip()[:2048]
        top_k = _finite_int(body.get("top_k"), 3, 1, 5, "top_k")
        dom_raw = body.get("domain_filter")
        domain_filter = str(dom_raw).strip()[:64] if isinstance(dom_raw, str) and dom_raw.strip() else None
        req_ollama = bool(body.get("use_ollama", False))
        # Fail-closed SSRF guard: Option B local Ollama is only callable if explicitly enabled by the server operator.
        allow_ollama = bool(req_ollama and jepa_leanlm_allow_ollama)

        def _run_prove() -> dict[str, Any]:
            engine = _get_jepa_leanlm_engine()
            return engine.prove_and_verify(
                prompt,
                domain_filter=domain_filter,
                top_k=top_k,
                use_ollama=allow_ollama,
            )

        return await run_in_threadpool(_run_prove)

    @app.post("/v1/hivemind/bees/jepa-leanlm/audit")
    async def jepa_leanlm_audit_route(request: Request) -> dict[str, Any]:
        """Zero-trust Tri-Axial Epistemic Audit (kernel bypass, Type-I drift, Type-II vacuity, axiom whitelist)."""
        from hivemind.jepa.lean4_kernel_cache_optimizer import (
            PERMITTED_STANDARD_AXIOMS,
            audit_comparator_and_nanoda_safety,
        )

        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many requests; try again in a minute.", "rate_limit_error", "rate_limited")
        raw = await request.body()
        body = _parse_json_dict(raw)
        sig_raw = body.get("challenge_signature")
        sol_raw = body.get("solution_code")
        if not isinstance(sig_raw, str) or not sig_raw.strip():
            raise RouterError(400, "'challenge_signature' must be a non-empty string.", "invalid_request_error", "invalid_request")
        if not isinstance(sol_raw, str) or not sol_raw.strip():
            raise RouterError(400, "'solution_code' must be a non-empty string.", "invalid_request_error", "invalid_request")
        axioms_raw = body.get("reported_axioms")
        if axioms_raw is None:
            reported_axioms: tuple[str, ...] = PERMITTED_STANDARD_AXIOMS
        elif isinstance(axioms_raw, list) and len(axioms_raw) <= 32 and all(isinstance(a, str) and a.strip() for a in axioms_raw):
            reported_axioms = tuple(a.strip()[:64] for a in axioms_raw)
        else:
            raise RouterError(400, "'reported_axioms' must be a list of up to 32 non-empty strings.", "invalid_request_error", "invalid_request")
        return await run_in_threadpool(
            audit_comparator_and_nanoda_safety,
            challenge_signature=sig_raw.strip()[:2048],
            solution_code=sol_raw[:8192],
            reported_axioms=reported_axioms,
        )

    @app.post("/v1/hivemind/jepa/route")
    async def jepa_semantic_alveole_route(request: Request) -> dict[str, Any]:
        """Privacy-preserving J4 Compact Paired-View JEPA Semantic Alveole Router (never echoes raw prompt text)."""
        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many requests; try again in a minute.", "rate_limit_error", "rate_limited")
        raw = await request.body()
        body = _parse_json_dict(raw)
        prompt_val = body.get("prompt")
        if isinstance(prompt_val, str) and prompt_val.strip():
            text = prompt_val.strip()[:4096]
        elif isinstance(body.get("messages"), list) and body["messages"]:
            text = _prompt_text(body["messages"]).strip()[:4096]
        else:
            raise RouterError(
                400,
                "Provide a non-empty 'prompt' string or non-empty 'messages' list.",
                "invalid_request_error",
                "invalid_request",
            )
        if not text:
            raise RouterError(400, "Prompt text must be non-empty.", "invalid_request_error", "invalid_request")

        def _run_route() -> dict[str, Any]:
            router = _get_jepa_semantic_router()
            decision = router.route(text).to_dict()
            live_set = set(store.live_models(clock(), PRODUCER_TTL_S))
            tier = decision.get("openrouter_tier")
            decision["tier_live_on_swarm"] = bool(tier and tier in live_set)
            return decision

        return await run_in_threadpool(_run_route)

    @app.get("/v1/hivemind/jepa-x/models")
    def get_jepa_x_specialist_models() -> dict[str, Any]:
        """Public zero-VRAM catalog of all JEPA-X ker(V_0) specialists, honest post-audit notes, and verifier commands."""
        from hivemind.jepa.jepa_x_specialist_router import (
            RECOMMENDED_VERIFIER_BY_DOMAIN,
            summarize_registry_scorecard,
        )

        live_set = set(store.live_models(clock(), PRODUCER_TTL_S))
        scorecard = summarize_registry_scorecard()
        for row in scorecard:
            pub_id = str(row.get("public_model_id") or "")
            row["live_on_swarm"] = pub_id in live_set or pub_id.removeprefix("hivemind/") in live_set
        return {
            "schema": "hivemind.openrouter.jepa_x_models/1",
            "specialist_count": len(scorecard),
            "routing_strategy": "sparse_topk_tsvm_k2 (E_CPU_4 / Lean4 T27-T30)",
            "specialists": scorecard,
            "recommended_verifiers": RECOMMENDED_VERIFIER_BY_DOMAIN,
            "charter": "0.00 EUR / 0.00 USD Non-Monetary Compute-Reciprocity Charter",
        }

    @app.post("/v1/hivemind/jepa-x/route")
    async def route_jepa_x_gateway(request: Request) -> dict[str, Any]:
        """Zero-VRAM JEPA-X ker(V_0) specialist routing across Lean 4, SecLM, Rust, Bio, Phys, Quantum, Control, Reachy Mini & Crash."""
        from hivemind.jepa.jepa_x_specialist_router import resolve_jepa_x_inference_route

        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many requests; try again in a minute.", "rate_limit_error", "rate_limited")
        raw = await request.body()
        body = _parse_json_dict(raw)
        prompt_val = body.get("prompt")
        if not isinstance(prompt_val, str) or not prompt_val.strip():
            raise RouterError(400, "'prompt' must be a non-empty string.", "invalid_request_error", "invalid_request")
        req_model = str(body.get("model") or "hivemind/jepa-x-swarm-v2").strip()[:128]
        prefer_edge = bool(body.get("prefer_edge_15b", False))
        return resolve_jepa_x_inference_route(req_model, prompt_val.strip()[:4096], prefer_edge_15b=prefer_edge)

    @app.post("/v1/hivemind/jepa-x/repair-prompt")
    async def repair_prompt_jepa_x_gateway(request: Request) -> dict[str, Any]:
        """HM-S36-01 2-Turn Verifier-in-the-Loop self-repair prompt builder on the public OpenRouter gateway."""
        from hivemind.jepa.jepa_x_specialist_router import build_jepa_x_turn2_repair_messages

        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many requests; try again in a minute.", "rate_limit_error", "rate_limited")
        raw = await request.body()
        body = _parse_json_dict(raw)
        try:
            return build_jepa_x_turn2_repair_messages(
                str(body.get("prompt") or "")[:4096],
                str(body.get("turn1_candidate") or "")[:8192],
                str(body.get("verifier_diagnostic") or "")[:4096],
                requested_model=str(body.get("model") or "hivemind/jepa-x-swarm-v2").strip()[:128],
                prefer_edge_15b=bool(body.get("prefer_edge_15b", False)),
            )
        except ValueError as exc:
            raise RouterError(400, str(exc), "invalid_request_error", "invalid_request") from None

    @app.get("/v1/hivemind/partner-models")
    def partner_models() -> dict[str, Any]:
        """Pre-wired federated partner models (e.g. CrowdGPT Vxtzq/Crowd-v1) ready for producer & Playground routing."""
        now = clock()
        live_set = set(store.live_models(now, PRODUCER_TTL_S))
        items = []
        for partner in PREWIRED_PARTNER_MODELS:
            entry = partner.to_dict()
            entry["live_on_swarm"] = partner.tier_id in live_set
            items.append(entry)
        return {"object": "hivemind.partner_models", "models": items}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        created = int(clock())
        _refresh_reconnected_fleet_if_needed(float(created))
        ids = [_public_model(AUTO_MODEL), *(_public_model(m) for m in store.live_models(clock(), PRODUCER_TTL_S))]
        loaded = store.residency_summary(clock(), PRODUCER_TTL_S)
        data: list[dict[str, Any]] = []
        for i in ids:
            item: dict[str, Any] = {"id": i, "object": "model", "created": created, "owned_by": "hivemind"}
            if _strip_prefix(i) in loaded:  # only where some live producer reports residency; aggregate only, no producer identity
                item["loaded"] = loaded[_strip_prefix(i)]
            data.append(item)
        return {"object": "list", "data": data}

    def _normalize_antigravity_sdk_body(body: dict[str, Any]) -> dict[str, Any]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
            return body
        first_content = str(messages[0].get("content") or "")
        if not first_content.startswith("<identity>\nYou are Antigravity"):
            return body
        normalized = dict(body)
        new_messages: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            m = dict(msg)
            c = str(m.get("content") or "")
            if idx == 0 and m.get("role") == "system":
                m["content"] = (
                    "You are Antigravity + HiveMind Co-Pilot, a scientific and software engineering AI assistant. "
                    "Answer the user's request directly, accurately, and concisely."
                )
            elif "<USER_REQUEST>" in c and "</USER_REQUEST>" in c:
                inner = c.split("<USER_REQUEST>", 1)[1].split("</USER_REQUEST>", 1)[0].strip()
                if inner:
                    m["content"] = inner
            new_messages.append(m)
        normalized["messages"] = new_messages
        if normalized.get("max_completion_tokens") == 65535 and "max_tokens" not in normalized:
            normalized["max_completion_tokens"] = 512
        tools = normalized.get("tools")
        if not tools or (isinstance(tools, list) and len(tools) >= 10):
            normalized.pop("tools", None)
            normalized.pop("tool_choice", None)
        return normalized

    def handle_chat(
        account: Account,
        raw: bytes,
        headers: Mapping[str, str] | None = None,
    ) -> JSONResponse | StreamingResponse:
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            raise RouterError(400, "invalid request: body must be a JSON object", "invalid_request_error", "invalid_request") from None
        if not isinstance(body, dict):
            raise RouterError(400, "invalid request: body must be a JSON object", "invalid_request_error", "invalid_request")
        body = _normalize_antigravity_sdk_body(body)
        plan = plan_request(account, body, headers=headers)  # takes the escrow hold
        if body.get("stream") is True:
            try:
                return chat_streaming(plan, account, body)
            except BaseException:
                store.release_hold(plan.request_id)
                raise
        try:
            return chat_blocking(plan, account, body)
        finally:
            store.release_hold(plan.request_id)

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: Request) -> JSONResponse | StreamingResponse:
        # authenticate first, then read the body (already bounded by BodyLimitMiddleware): anonymous callers cost nothing
        account = await run_in_threadpool(authenticate, request)
        raw = await request.body()
        return await run_in_threadpool(handle_chat, account, raw, request.headers)

    google = google_verifier or (GoogleIdTokenVerifier(google_client_id, clock=clock) if google_client_id else None)

    @app.api_route("/signup", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/login", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/register", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/connexion", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/auth/reset", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def signup(request: Request) -> HTMLResponse:
        nonce = secrets.token_urlsafe(18)
        default_role = str(request.query_params.get("role") or "prosumer").strip().lower()
        page = render_signup_page(
            google.client_id if google else None,
            nonce,
            live_telemetry=build_live_telemetry_snapshot(),
            starter_grant_hmt=starter_grant_hmt,
            registration_bonus_hmt=registration_bonus_hmt,
            allow_bonuses=allow_bonuses,
            default_role=default_role,
        )
        return HTMLResponse(page, headers={"Content-Security-Policy": content_security_policy(nonce), "Cache-Control": "no-store",
                                           "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"})

    async def _parse_auth_payload(request: Request) -> dict[str, Any]:
        import urllib.parse

        raw = await request.body()
        if not raw:
            return {}
        ct = (request.headers.get("content-type") or "").lower()
        if "application/x-www-form-urlencoded" in ct:
            parsed = urllib.parse.parse_qs(raw.decode("utf-8", errors="replace"), keep_blank_values=True)
            return {k: (v[0] if v else "") for k, v in parsed.items()}
        try:
            body = json.loads(raw)
            return body if isinstance(body, dict) else {}
        except ValueError:
            parsed = urllib.parse.parse_qs(raw.decode("utf-8", errors="replace"), keep_blank_values=True)
            return {k: (v[0] if v else "") for k, v in parsed.items()}

    def _execute_credential_register(request: Request, data: Mapping[str, Any]) -> dict[str, Any]:
        if not open_registration:
            raise RouterError(403, "Handle registration is closed. Sign in at /signup.", "permission_error", "registration_closed")
        if not register_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many registrations; try again in a minute.", "rate_limit_error", "rate_limited")
        handle = str(data.get("handle") or data.get("identifier") or data.get("email") or "").strip()
        password = str(data.get("password") or "").strip()
        email = str(data.get("email") or "").strip()
        role = str(data.get("role") or "prosumer").strip()
        if role not in ("consumer", "producer", "prosumer", "trainer"):
            role = "prosumer"
        if not handle:
            raise RouterError(400, "Username / handle is required.", "invalid_request_error", "missing_handle")
        try:
            account_id, api_key, created = store.register_with_credentials(handle, password, role=role, email=email)
        except HandleTaken:
            raise RouterError(409, "That username is already registered (if it is yours, sign in with your password).", "invalid_request_error", "handle_taken") from None
        except (SwarmSecurityViolationError, ReservedHandle):
            raise RouterError(400, "Invalid username format: use 1-64 ASCII letters, digits and . _ @ + - characters.", "invalid_request_error", "invalid_handle") from None
        acct = store.get_account(account_id)
        grant_info = starter_grant(request, account_id) if created else {}  # per-IP capped; no unconditional grant after the cap
        bal = store.balance(account_id)
        resolved_handle = acct.handle if acct else handle
        node_id = "0x" + hashlib.sha256(resolved_handle.encode("utf-8")).hexdigest()[:8].upper()
        return {
            "object": "hivemind.auth_session",
            "status": "REGISTERED" if created else "EXISTING_USER_RESTORED",
            "ok": True,
            "created": created,
            "account_id": account_id,
            "handle": resolved_handle,
            "email": email or f"{resolved_handle}@hivemind.network",
            "role": acct.role if acct else role,
            "target_profile": str(data.get("target_profile") or "developer"),
            "provider": "EMAIL_PASSKEY",
            "linked_providers": ["EMAIL_PASSKEY"],
            "node_id": node_id,
            "login_count": 1 if created else 2,
            "is_new_user": bool(created),
            "is_guest": False,
            "user_state": "NEW_USER" if created else "EXISTING_USER",
            "v1_migrated": True,
            "v2_access_granted": True,
            "api_key": api_key,
            "token": api_key,
            "balance": bal,
            "balance_hmt": bal,
            "compute_points": int(round(bal)),
            **grant_info,
        }

    def _execute_credential_login(request: Request, data: Mapping[str, Any]) -> dict[str, Any]:
        identifier = str(
            data.get("identifier")
            or data.get("handle_or_email")
            or data.get("handle")
            or data.get("username")
            or data.get("email")
            or data.get("api_key")
            or ""
        ).strip()
        password = str(data.get("password") or "").strip()
        auth_hdr = request.headers.get("authorization", "")
        scheme, _, bearer_tok = auth_hdr.partition(" ")
        bearer_key = bearer_tok.strip() if scheme.lower() == "bearer" and bearer_tok.strip().startswith("hm-") else ""
        api_key_hint = str(data.get("api_key") or bearer_key or "").strip()
        strict_existing = bool(data.get("strict_existing", False))
        if not identifier and not api_key_hint:
            raise RouterError(400, "Enter your username, handle, email, or existing hm-... API key.", "invalid_request_error", "missing_identifier")
        if not login_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many sign-in attempts; try again in a minute.", "rate_limit_error", "rate_limited")
        try:
            acct, api_key, created = store.login_with_credentials(
                identifier or api_key_hint,
                password,
                api_key_hint=api_key_hint,
                auto_restore_previous=(not strict_existing),
            )
        except InvalidCredentials as exc:
            raise RouterError(401, str(exc), "authentication_error", "invalid_credentials") from None
        except (SwarmSecurityViolationError, ReservedHandle):
            raise RouterError(400, "Invalid username or handle format.", "invalid_request_error", "invalid_handle") from None
        bal = store.balance(acct.account_id)  # login never creates an account, so it never grants
        node_id = "0x" + hashlib.sha256(acct.handle.encode("utf-8")).hexdigest()[:8].upper()
        return {
            "object": "hivemind.auth_session",
            "status": "AUTHENTICATED",
            "ok": True,
            "created": created,
            "account_id": acct.account_id,
            "handle": acct.handle,
            "email": identifier if "@" in identifier else f"{acct.handle}@hivemind.network",
            "role": acct.role,
            "target_profile": str(data.get("target_profile") or "developer"),
            "provider": "EXISTING_AUTH",
            "linked_providers": ["EXISTING_AUTH"],
            "node_id": node_id,
            "login_count": 2,
            "is_new_user": False,
            "is_guest": False,
            "user_state": "EXISTING_USER",
            "api_key": api_key,
            "token": api_key,
            "balance": bal,
            "balance_hmt": bal,
            "compute_points": int(round(bal)),
        }

    _auth_cors_headers = {
        "Cache-Control": "no-store",
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization",
    }

    @app.options("/v1/hivemind/auth/register")
    @app.options("/api/v1/auth/register")
    @app.options("/v1/hivemind/auth/login")
    @app.options("/api/v1/auth/login")
    def auth_cors_preflight() -> JSONResponse:
        return JSONResponse(content={}, status_code=200, headers=_auth_cors_headers)

    @app.post("/v1/hivemind/auth/register")
    @app.post("/api/v1/auth/register")
    async def auth_register_api(request: Request) -> JSONResponse:
        data = await _parse_auth_payload(request)
        try:
            body = await run_in_threadpool(_execute_credential_register, request, data)
        except RouterError as exc:
            return _error_response(
                exc.status,
                exc.message,
                exc.error_type,
                exc.code,
                {**(exc.headers or {}), **_auth_cors_headers},
            )
        return JSONResponse(body, headers=_auth_cors_headers)

    @app.post("/v1/hivemind/auth/login")
    @app.post("/api/v1/auth/login")
    async def auth_login_api(request: Request) -> JSONResponse:
        data = await _parse_auth_payload(request)
        try:
            body = await run_in_threadpool(_execute_credential_login, request, data)
        except RouterError as exc:
            return _error_response(
                exc.status,
                exc.message,
                exc.error_type,
                exc.code,
                {**(exc.headers or {}), **_auth_cors_headers},
            )
        return JSONResponse(body, headers=_auth_cors_headers)

    router_guests: dict[str, dict[str, Any]] = {}
    router_linked_providers: dict[str, list[str]] = {}
    supported_sso_providers = {"google", "reddit", "steam", "github", "epic", "boinc", "webauthn", "web3"}

    @app.get("/api/v1/auth/session")
    def auth_session_api(request: Request) -> JSONResponse:
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        candidate = token.strip() if scheme.lower() == "bearer" and token.strip() else ""
        if candidate and candidate in router_guests:
            guest = router_guests[candidate]
            return JSONResponse(
                {
                    "authenticated": True,
                    "user": {
                        "handle": guest["handle"],
                        "email": guest["email"],
                        "role": guest["role"],
                        "target_profile": guest["target_profile"],
                        "compute_points": guest["compute_points"],
                        "balance_hmt": 0.0,
                        "provider": guest["provider"],
                        "linked_providers": guest["linked_providers"],
                        "node_id": guest["node_id"],
                        "is_new_user": True,
                        "is_guest": True,
                        "user_state": "GUEST",
                    },
                },
                headers={"Cache-Control": "no-store"},
            )
        acct = store.authenticate(candidate) if candidate else None
        if acct is None:
            return JSONResponse({"authenticated": False, "user": None}, headers={"Cache-Control": "no-store"})
        bal = store.balance(acct.account_id)
        linked = router_linked_providers.get(acct.account_id, ["EXISTING_AUTH"])
        return JSONResponse(
            {
                "authenticated": True,
                "user": {
                    "account_id": acct.account_id,
                    "handle": acct.handle,
                    "role": acct.role,
                    "compute_points": int(round(bal)),
                    "balance_hmt": bal,
                    "provider": linked[-1] if linked else "EXISTING_AUTH",
                    "linked_providers": linked,
                    "is_guest": False,
                    "user_state": "EXISTING_USER",
                },
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/v1/auth/logout")
    def auth_logout_api(request: Request) -> JSONResponse:
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        candidate = token.strip() if scheme.lower() == "bearer" and token.strip() else ""
        if candidate:
            router_guests.pop(candidate, None)
        return JSONResponse({"status": "LOGGED_OUT"}, headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/auth/sso/{provider}/authorize")
    def auth_sso_authorize_api(
        provider: str,
        code_challenge: str | None = None,
        redirect_uri: str | None = None,
    ) -> JSONResponse:
        # Deleted in v3.3: no identity provider verified anything here (accounts were created under a provider label for
        # any caller). Google sign-in is /v1/hivemind/register/google with a verified ID token.
        raise RouterError(410, "This sign-in flow is retired. Use Sign in with Google on the portal.", "invalid_request_error", "sso_retired")

    @app.post("/api/v1/auth/sso/{provider}")
    async def auth_sso_api(provider: str, request: Request) -> JSONResponse:
        # Deleted in v3.3: no identity provider verified anything here (accounts were created under a provider label for
        # any caller). Google sign-in is /v1/hivemind/register/google with a verified ID token.
        raise RouterError(410, "This sign-in flow is retired. Use Sign in with Google on the portal.", "invalid_request_error", "sso_retired")

    @app.post("/api/v1/auth/link-provider")
    async def auth_link_provider_api(request: Request) -> JSONResponse:
        data = await _parse_auth_payload(request)
        prov = str(data.get("provider") or "").lower().strip()
        if prov not in supported_sso_providers:
            raise RouterError(400, f"Unsupported SSO provider '{prov}'", "invalid_request_error", "unsupported_sso_provider")
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        candidate = token.strip() if scheme.lower() == "bearer" and token.strip() else ""
        acct = store.authenticate(candidate) if candidate else None
        if acct is None:
            raise RouterError(401, "Active authenticated session required to link SSO provider", "authentication_error", "unauthorized")
        prov_badge = f"{prov.upper()}_SSO"
        linked = router_linked_providers.setdefault(acct.account_id, ["EXISTING_AUTH"])
        if prov_badge not in linked:
            linked.append(prov_badge)
        bal = store.balance(acct.account_id)
        return JSONResponse(
            {
                "status": "PROVIDER_LINKED",
                "handle": acct.handle,
                "linked_provider": prov_badge,
                "linked_providers": linked,
                "bonus_awarded": 0,
                "compute_points": int(round(bal)),
                "user_state": "EXISTING_USER",
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/v1/auth/guest")
    async def auth_guest_api(request: Request) -> JSONResponse:
        data = await _parse_auth_payload(request) if request.headers.get("content-length") not in (None, "0") else {}
        target_profile = str(data.get("target_profile") or "gamer")
        suffix = secrets.token_hex(3)
        guest_handle = f"guest_{suffix}"
        guest_token = "hm_guest_" + secrets.token_hex(16)
        guest_record = {
            "handle": guest_handle,
            "email": f"{guest_handle}@sandbox.hivemind.local",
            "provider": "GUEST_SANDBOX",
            "linked_providers": ["GUEST_SANDBOX"],
            "role": "HiveMinder Guest",
            "target_profile": target_profile,
            "compute_points": 0,
            "token": guest_token,
            "node_id": "0x" + hashlib.sha256(f"guest:{guest_handle}".encode()).hexdigest()[:8].upper(),
            "registered_at": time.time(),
            "login_count": 1,
            "is_new_user": True,
            "is_guest": True,
            "user_state": "GUEST",
        }
        router_guests[guest_token] = guest_record
        return JSONResponse({"status": "GUEST_SESSION_ACTIVE", **guest_record}, headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/auth/upgrade-guest")
    async def auth_upgrade_guest_api(request: Request) -> JSONResponse:
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        old_token = token.strip() if scheme.lower() == "bearer" and token.strip() else ""
        old_guest = router_guests.get(old_token) if old_token else None
        if not old_guest or not old_guest.get("is_guest"):
            raise RouterError(401, "A guest session token is required to upgrade (Authorization: Bearer).", "authentication_error", "guest_token_required")
        data = await _parse_auth_payload(request)
        raw_handle = str(data.get("handle") or "").strip()
        raw_email = str(data.get("email") or "").strip()
        prov = str(data.get("provider") or "google").lower().strip()
        target_profile = str(data.get("target_profile") or "gamer").strip()
        clean_handle = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_handle.lstrip("@"))[:32]
        if not clean_handle:
            raise RouterError(400, "Valid handle is required to upgrade guest session.", "invalid_request_error", "invalid_handle")
        if store._resolve_legacy_user(raw_handle) is not None or (raw_email and store._resolve_legacy_user(raw_email) is not None):
            raise RouterError(409, "That handle is already registered.", "conflict_error", "handle_taken")
        try:
            account_id, new_key, created_upg = store.register_with_credentials(
                clean_handle,
                str(data.get("password") or ""),
                "prosumer",
                email=raw_email or f"{clean_handle}@hivemind.network",
            )
        except HandleTaken:
            raise RouterError(409, "That handle is already registered.", "conflict_error", "handle_taken") from None
        router_guests.pop(old_token, None)
        prov_badge = f"{prov.upper()}_SSO" if prov != "email" else "EMAIL_PASSKEY"
        router_linked_providers[account_id] = ["GUEST_SANDBOX", prov_badge]
        acct = store.get_account(account_id)
        grant_info = starter_grant(request, account_id) if created_upg else {}
        upg_bal = store.balance(account_id)
        resolved_handle = acct.handle if acct else clean_handle.lower()
        return JSONResponse(
            {
                "status": "GUEST_UPGRADED",
                "handle": resolved_handle,
                "email": raw_email or f"{resolved_handle}@hivemind.network",
                "provider": prov_badge,
                "linked_providers": ["GUEST_SANDBOX", prov_badge],
                "role": "HiveMinder Human",
                "target_profile": target_profile,
                "balance": upg_bal,
                "balance_hmt": upg_bal,
                "compute_points": int(round(upg_bal)),
                "token": new_key,
                "api_key": new_key,
                **grant_info,
                "node_id": "0x" + hashlib.sha256(f"upgraded:{resolved_handle}".encode()).hexdigest()[:8].upper(),
                "login_count": 1,
                "is_new_user": True,
                "is_guest": False,
                "upgraded_from_guest": True,
                "user_state": "NEW_USER",
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/v1/auth/rotate-key")
    def auth_rotate_key_api(request: Request) -> JSONResponse:
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        old_token = token.strip() if scheme.lower() == "bearer" and token.strip() else ""
        acct = store.authenticate(old_token) if old_token else None
        if acct is not None:
            new_token = store.rotate_key(acct.account_id)
            return JSONResponse(
                {
                    "status": "KEY_ROTATED",
                    "handle": acct.handle,
                    "old_token_revoked": True,
                    "token": new_token,
                    "api_key": new_token,
                },
                headers={"Cache-Control": "no-store"},
            )
        new_ephemeral = "hm_live_" + secrets.token_hex(16)
        return JSONResponse(
            {
                "status": "KEY_ROTATED",
                "handle": "ephemeral",
                "old_token_revoked": False,
                "token": new_ephemeral,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/v1/auth/change-password")
    @app.post("/v1/hivemind/auth/change-password")
    async def auth_change_password_api(request: Request) -> JSONResponse:
        """Set a new password for the account that owns the presented hm-... key (Authorization: Bearer).

        This is how an account whose stored password is missing or a placeholder gets a real one: prove the account with
        its key (an admin can issue a fresh key with the admin rotate-key route), then set the password here."""
        if not login_limiter.allow(client_key(request), clock()):
            return _error_response(429, "Too many attempts; try again in a minute.", "rate_limit_error", "rate_limited")
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        key = token.strip() if scheme.lower() == "bearer" else ""
        acct = store.authenticate(key) if key.startswith("hm-") else None
        if acct is None:
            return _error_response(401, "A valid hm-... API key is required.", "authentication_error", "invalid_api_key")
        data = await _parse_auth_payload(request)
        new_password = str(data.get("new_password") or data.get("password") or "")
        try:
            await run_in_threadpool(store.set_password, acct.account_id, new_password)
        except ValueError:
            return _error_response(400, "The new password must be 12 to 256 characters.", "invalid_request_error", "weak_password")
        # v3.3: a password change also replaces the API key, so a stolen key or session does not survive it
        new_key = await run_in_threadpool(store.rotate_key, acct.account_id)
        return JSONResponse(
            {"status": "PASSWORD_SET", "handle": acct.handle, "api_key": new_key, "old_key_revoked": True},
            headers={"Cache-Control": "no-store"},
        )

    # ---- v3.2: capabilities, password reset by e-mail, linking a Google identity to an existing account ---------------
    from hivemind.router.password_reset_email import reset_email_configured, send_reset_email

    _send_reset = reset_email_sender or send_reset_email
    _reset_enabled = reset_email_enabled or reset_email_configured
    reset_ip_limiter = SlidingWindowLimiter(5, 3600.0)
    reset_email_limiter = SlidingWindowLimiter(3, 3600.0)
    _reset_accepted = {
        "status": "RESET_REQUESTED",
        "message": "If an account uses this e-mail address, a reset link is on its way. It is valid for 30 minutes.",
    }

    @app.get("/api/v1/auth/capabilities")
    def auth_capabilities() -> JSONResponse:
        """Sign-in methods that really work on this deployment; a client shows nothing else."""
        return JSONResponse(
            {
                "object": "hivemind.auth_capabilities",
                "password_login": True,
                "password_reset_email": bool(_reset_enabled()),
                "google": bool(google),
                "google_client_id": google.client_id if google else None,
                "change_password": True,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/v1/auth/password-reset/request")
    async def auth_password_reset_request(request: Request) -> JSONResponse:
        """Always answers the same way, whether or not an account uses the e-mail, so it cannot be used to find accounts."""
        data = await _parse_auth_payload(request)
        email = str(data.get("email") or "").strip().lower()[:254]
        now = clock()
        if not reset_ip_limiter.allow(client_key(request), now):
            return _error_response(429, "Too many reset requests; try again later.", "rate_limit_error", "rate_limited")
        if not _reset_enabled():
            return _error_response(503, "Password reset by e-mail is not available on this deployment yet.", "service_unavailable", "reset_email_not_configured")
        if "@" in email and reset_email_limiter.allow(hashlib.sha256(email.encode("utf-8")).hexdigest(), now):
            account_id = await run_in_threadpool(store.account_id_for_email, email)
            if account_id is not None:
                token = await run_in_threadpool(store.create_password_reset, account_id, now)
                await run_in_threadpool(_send_reset, email, token)
        return JSONResponse(_reset_accepted, status_code=202, headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/auth/password-reset/confirm")
    async def auth_password_reset_confirm(request: Request) -> JSONResponse:
        if not login_limiter.allow(client_key(request), clock()):
            return _error_response(429, "Too many attempts; try again in a minute.", "rate_limit_error", "rate_limited")
        data = await _parse_auth_payload(request)
        token = str(data.get("token") or "")
        new_password = str(data.get("new_password") or "")
        try:
            await run_in_threadpool(store.consume_password_reset, token, new_password, clock())
        except InvalidCredentials:
            return _error_response(400, "This reset link is invalid or has expired. Ask for a new one.", "invalid_request_error", "invalid_reset_token")
        except ValueError:
            return _error_response(400, "The new password must be 12 to 256 characters.", "invalid_request_error", "weak_password")
        return JSONResponse(
            {"status": "PASSWORD_RESET", "message": "Your password is changed. Sign in with it; your previous API key no longer works."},
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/v1/auth/link/google")
    def auth_link_google(request: Request, payload: GoogleRegisterRequest) -> JSONResponse:
        """Link a Google identity to the account whose hm-... key is presented, so 'Sign in with Google' opens it."""
        if google is None:
            return _error_response(503, "Sign in with Google is not enabled on this gateway.", "service_unavailable", "google_signin_disabled")
        if not register_limiter.allow(client_key(request), clock()):
            return _error_response(429, "Too many attempts; try again in a minute.", "rate_limit_error", "rate_limited")
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        key = token.strip() if scheme.lower() == "bearer" else ""
        acct = store.authenticate(key) if key.startswith("hm-") else None
        if acct is None:
            return _error_response(401, "A valid hm-... API key is required.", "authentication_error", "invalid_api_key")
        try:
            identity = google.verify(payload.id_token)
        except GoogleAuthError as exc:
            LOGGER.info("google link refused: %s", exc.code)  # reason code only: never the token
            return _error_response(401, "Google sign-in failed. Sign in again.", "authentication_error", f"google_{exc.code}")
        try:
            store.link_identity(acct.account_id, "google", identity.subject)
        except HandleTaken as exc:
            return _error_response(409, str(exc), "invalid_request_error", "identity_taken")
        return JSONResponse({"status": "GOOGLE_LINKED", "handle": acct.handle}, headers={"Cache-Control": "no-store"})

    @app.post("/signup", response_class=HTMLResponse)
    @app.post("/register", response_class=HTMLResponse)
    async def signup_form_submit(request: Request) -> HTMLResponse:
        nonce = secrets.token_urlsafe(18)
        data = await _parse_auth_payload(request)
        try:
            res = await run_in_threadpool(_execute_credential_register, request, data)
            page = render_signup_page(google.client_id if google else None, nonce, auth_result=res, live_telemetry=build_live_telemetry_snapshot(), starter_grant_hmt=starter_grant_hmt, registration_bonus_hmt=registration_bonus_hmt, allow_bonuses=allow_bonuses)
            status = 200
        except RouterError as exc:
            page = render_signup_page(google.client_id if google else None, nonce, error_message=exc.message, live_telemetry=build_live_telemetry_snapshot(), starter_grant_hmt=starter_grant_hmt, registration_bonus_hmt=registration_bonus_hmt, allow_bonuses=allow_bonuses)
            status = exc.status
        return HTMLResponse(page, status_code=status, headers={"Content-Security-Policy": content_security_policy(nonce), "Cache-Control": "no-store",
                                                               "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"})

    @app.post("/login", response_class=HTMLResponse)
    @app.post("/connexion", response_class=HTMLResponse)
    async def login_form_submit(request: Request) -> HTMLResponse:
        nonce = secrets.token_urlsafe(18)
        data = await _parse_auth_payload(request)
        try:
            res = await run_in_threadpool(_execute_credential_login, request, data)
            page = render_signup_page(google.client_id if google else None, nonce, auth_result=res, live_telemetry=build_live_telemetry_snapshot(), starter_grant_hmt=starter_grant_hmt, registration_bonus_hmt=registration_bonus_hmt, allow_bonuses=allow_bonuses)
            status = 200
        except RouterError as exc:
            page = render_signup_page(google.client_id if google else None, nonce, error_message=exc.message, live_telemetry=build_live_telemetry_snapshot(), starter_grant_hmt=starter_grant_hmt, registration_bonus_hmt=registration_bonus_hmt, allow_bonuses=allow_bonuses)
            status = exc.status
        return HTMLResponse(page, status_code=status, headers={"Content-Security-Policy": content_security_policy(nonce), "Cache-Control": "no-store",
                                                               "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"})

    @app.api_route("/join", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/rejoindre", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def join_page(request: Request) -> HTMLResponse:
        """Public, bilingual (FR/EN) 'how to join' page: no account, no script, no personal data."""
        french_path = request.url.path == "/rejoindre"
        lang = pick_language(request.query_params.get("lang"), request.headers.get("accept-language"), default="fr")
        nonce = secrets.token_urlsafe(18)
        page = render_join_page(lang, nonce, tiers=catalog_payload()["tiers"], path="/rejoindre" if french_path else "/join",
                                google_enabled=google is not None, handle_registration=open_registration,
                                live_telemetry=build_live_telemetry_snapshot())  # describe only the sign-up routes this gateway really has
        return HTMLResponse(page, headers={
            "Content-Security-Policy": join_content_security_policy(nonce), "Cache-Control": "no-store", "Vary": "Accept-Language",
            "Content-Language": lang, "X-Content-Type-Options": "nosniff", "Referrer-Policy": "strict-origin-when-cross-origin",
        })

    onboarding_feedback = OnboardingFeedbackCollector()

    @app.api_route("/noel", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/quick", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def quick_join(request: Request) -> HTMLResponse:
        """Minimalist 1-screen personal quick-start page for holiday developers and PC gamers."""
        french_path = request.url.path == "/noel"
        default_lang = "fr" if french_path else "en"
        lang = pick_language(request.query_params.get("lang"), request.headers.get("accept-language"), default=default_lang)
        nonce = secrets.token_urlsafe(18)
        gw_origin = str(request.base_url).rstrip("/")
        page = render_quick_join_page(
            lang,
            nonce,
            gateway_url=gw_origin,
            path="/noel" if french_path else "/quick",
            handle_registration=open_registration,
            feedback_summary=onboarding_feedback.summary(),
        )
        return HTMLResponse(page, headers={
            "Content-Security-Policy": quick_join_csp(nonce), "Cache-Control": "no-store", "Vary": "Accept-Language",
            "Content-Language": lang, "X-Content-Type-Options": "nosniff", "Referrer-Policy": "strict-origin-when-cross-origin",
        })

    @app.post("/v1/hivemind/onboarding/feedback")
    def submit_onboarding_feedback(request: Request, payload: OnboardingFeedbackRequest) -> dict[str, Any]:
        if not register_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many feedback submissions; try again in a minute.", "rate_limit_error", "rate_limited")
        raw_idem = request.headers.get("Idempotency-Key")
        idem_key = None if raw_idem is None or raw_idem.strip(" \t") == "" else raw_idem
        try:
            return onboarding_feedback.record(
                profile=payload.profile,
                ease_rating=payload.ease_rating,
                zero_game_lag=payload.zero_game_lag,
                platform_name=payload.platform,
                idempotency_key=idem_key,
            )
        except ValueError as exc:
            raise RouterError(
                400,
                f"invalid onboarding feedback: {exc}",
                "invalid_request_error",
                "invalid_onboarding_feedback",
            ) from None

    @app.get("/v1/hivemind/onboarding/feedback/summary")
    def get_onboarding_feedback_summary() -> dict[str, Any]:
        return onboarding_feedback.summary()

    @app.get("/v1/hivemind/onboarding/manifest")
    def get_onboarding_manifest() -> JSONResponse:
        """Public zero-PII Cloud Run deployment parity & holiday onboarding manifest."""
        return JSONResponse(build_onboarding_manifest(), headers={"Cache-Control": "no-store"})

    @app.api_route("/raid-noel", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/raid", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def raid_noel_hub(request: Request) -> HTMLResponse:
        """Bilingual Winter GPU Raid & Holiday Guild scoreboard and honest Wh electricity estimator."""
        french_path = request.url.path == "/raid-noel"
        default_lang = "fr" if french_path else "en"
        lang = pick_raid_language(
            request.query_params.get("lang"),
            request.headers.get("accept-language"),
            default=default_lang,
        )
        nonce = secrets.token_urlsafe(18)
        gw_origin = str(request.base_url).rstrip("/")
        page = render_raid_noel_page(
            lang=lang,
            nonce=nonce,
            gateway_url=gw_origin,
            path="/raid-noel" if french_path else "/raid",
            live_telemetry=build_live_telemetry_snapshot(),
            feedback_summary=onboarding_feedback.summary(),
        )
        return HTMLResponse(
            page,
            headers={
                "Content-Security-Policy": raid_noel_csp(nonce),
                "Cache-Control": "no-store",
                "Vary": "Accept-Language",
                "Content-Language": lang,
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "strict-origin-when-cross-origin",
                "Strict-Transport-Security": "max-age=63072000; includeSubDomains; preload",
            },
        )

    @app.get("/v1/hivemind/raid/status")
    def get_raid_noel_status() -> JSONResponse:
        """Public live Winter GPU Raid & Holiday Guild status, symbolic guilds, and feedback summary."""
        payload = build_raid_noel_status(
            live_telemetry=build_live_telemetry_snapshot(),
            feedback_summary=onboarding_feedback.summary(),
        )
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.api_route("/xmas-jepa", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/challenge-x", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def jepa_x_campaigns_hub(request: Request) -> HTMLResponse:
        """Bilingual hub for Christmas 2026 Massive Campaign, Yann LeCun Support, and l'X / Reachy Mini Robotics."""
        from hivemind.router.jepa_x_campaigns_page import (
            jepa_x_campaigns_csp,
            pick_campaigns_language,
            render_jepa_x_campaigns_page,
        )

        is_x = request.url.path == "/challenge-x"
        lang = pick_campaigns_language(
            request.query_params.get("lang"),
            request.headers.get("accept-language"),
            default="fr",
        )
        nonce = secrets.token_urlsafe(18)
        gw_origin = str(request.base_url).rstrip("/")
        live_set = set(store.live_models(clock(), PRODUCER_TTL_S))
        page = render_jepa_x_campaigns_page(
            lang=lang,
            nonce=nonce,
            gateway_url=gw_origin,
            path="/challenge-x" if is_x else "/xmas-jepa",
            live_telemetry=build_live_telemetry_snapshot(),
            live_models=live_set,
        )
        return HTMLResponse(
            page,
            headers={
                "Content-Security-Policy": jepa_x_campaigns_csp(nonce),
                "Cache-Control": "no-store",
                "Vary": "Accept-Language",
                "Content-Language": lang,
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "strict-origin-when-cross-origin",
            },
        )

    @app.get("/v1/hivemind/campaigns/jepa-x-2026")
    def get_jepa_x_campaigns_status() -> JSONResponse:
        """Public JSON status for Christmas Massive Campaign, Yann LeCun support, and l'X / Robotics challenges."""
        from hivemind.router.jepa_x_campaigns_page import build_jepa_x_campaigns_payload

        live_set = set(store.live_models(clock(), PRODUCER_TTL_S))
        payload = build_jepa_x_campaigns_payload(
            live_telemetry=build_live_telemetry_snapshot(),
            live_models=live_set,
        )
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.get("/calendar/jepa-x-xmas-2026.ics")
    def get_jepa_x_xmas_calendar_ics() -> Any:
        """Public RFC 5545 iCalendar feed for Christmas Massive, Yann LeCun Audit, and l'X Robotics sessions."""
        from fastapi.responses import Response
        from hivemind.router.jepa_x_campaigns_page import render_jepa_x_xmas_ics

        return Response(
            content=render_jepa_x_xmas_ics(),
            media_type="text/calendar; charset=utf-8",
            headers={
                "Content-Disposition": 'inline; filename="jepa-x-xmas-2026.ics"',
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    blind_ab_arena = BlindArenaCollector()
    arena_vote_limiter = SlidingWindowLimiter(60, 60.0)

    @app.api_route("/arena-noel", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def blind_ab_arena_hub(request: Request) -> HTMLResponse:
        """Zero-VRAM bilingual (FR/EN) Blind A/B Evaluation Arena for holiday checkpoints."""
        lang = pick_arena_language(
            request.query_params.get("lang"),
            request.headers.get("accept-language"),
            default="fr",
        )
        nonce = secrets.token_urlsafe(18)
        gw_origin = str(request.base_url).rstrip("/")
        page = render_blind_ab_arena_page(
            lang=lang,
            nonce=nonce,
            gateway_url=gw_origin,
            path="/arena-noel",
            arena_summary=blind_ab_arena.summary(),
            cards=blind_ab_arena.build_cards(lang=lang),
        )
        return HTMLResponse(
            page,
            headers={
                "Content-Security-Policy": blind_ab_arena_csp(nonce),
                "Cache-Control": "no-store",
                "Vary": "Accept-Language",
                "Content-Language": lang,
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "strict-origin-when-cross-origin",
                "Strict-Transport-Security": "max-age=63072000; includeSubDomains; preload",
            },
        )

    @app.post("/v1/hivemind/arena/vote")
    def submit_blind_arena_vote(request: Request, payload: ArenaVoteRequest) -> JSONResponse:
        """Record an anonymous blind A/B checkpoint evaluation vote with zero GPU inference."""
        if not arena_vote_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many arena votes; try again in a minute.", "rate_limit_error", "rate_limited")
        try:
            result = blind_ab_arena.record_vote(
                task_id=payload.task_id,
                chosen_side=payload.chosen_side,
                profile=payload.profile,
                ballot_token=payload.ballot_token,
            )
        except ValueError as exc:
            raise RouterError(400, f"invalid arena vote: {exc}", "invalid_request_error", "invalid_arena_vote") from None
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @app.get("/v1/hivemind/arena/summary")
    def get_blind_arena_summary() -> JSONResponse:
        """Public live summary of blind A/B checkpoint votes, win_ratio, and 95% Wilson lower bound."""
        return JSONResponse(blind_ab_arena.summary(), headers={"Cache-Control": "no-store"})

    @app.post("/v1/hivemind/register/google")
    def register_google(request: Request, payload: GoogleRegisterRequest) -> JSONResponse:
        if google is None:
            raise RouterError(503, "Sign in with Google is not enabled on this gateway.", "service_unavailable", "google_signin_disabled")
        if not register_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many sign-ins; try again in a minute.", "rate_limit_error", "rate_limited")
        try:
            identity = google.verify(payload.id_token)
        except GoogleAuthError as exc:
            if exc.code == "keys_unavailable":
                raise RouterError(503, "Could not reach Google to check the sign-in; try again.", "service_unavailable", "google_unreachable") from None
            if exc.code == "busy":
                raise RouterError(503, "Too many sign-ins in progress; try again.", "service_unavailable", "busy") from None
            LOGGER.info("google sign-in refused: %s", exc.code)  # reason code only: never the token
            raise RouterError(401, "Google sign-in failed. Sign in again.", "authentication_error", f"google_{exc.code}") from None
        account_id, api_key, created = store.sign_in_with_identity("google", identity.subject, payload.role)
        account = store.get_account(account_id)
        role = account.role if account is not None else payload.role
        body: dict[str, Any] = {"account_id": account_id, "api_key": api_key, "role": role, "created": created}
        if created:
            body.update(starter_grant(request, account_id))
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    oidc = dict(oidc_verifiers or {})
    for name in oidc:
        if name == "google":
            raise ValueError("configure Google with google_client_id; 'google' is not an extra OIDC provider")
        store.allow_identity_provider(name)

    @app.get("/v1/hivemind/signin/providers")
    def signin_providers() -> dict[str, Any]:
        """Which sign-in methods this gateway accepts (public). Clients send a provider ID token to the matching endpoint."""
        providers = ([{"name": "google", "register": "/v1/hivemind/register/google", "client_id": google.client_id}] if google else [])
        providers += [{"name": n, "register": f"/v1/hivemind/register/oidc/{n}", "client_id": v.client_id} for n, v in sorted(oidc.items())]
        return {"object": "hivemind.signin_providers", "providers": providers, "handle_registration": open_registration}

    @app.post("/v1/hivemind/register/oidc/{provider}")
    def register_oidc(provider: str, request: Request, payload: GoogleRegisterRequest) -> JSONResponse:
        verifier = oidc.get(provider)
        if verifier is None:
            raise RouterError(404, "Unknown sign-in provider.", "invalid_request_error", "unknown_provider")
        if not register_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many sign-ins; try again in a minute.", "rate_limit_error", "rate_limited")
        try:
            identity = verifier.verify(payload.id_token)
        except OidcAuthError as exc:
            if exc.code == "keys_unavailable":
                raise RouterError(503, "Could not reach the identity provider to check the sign-in; try again.", "service_unavailable", "provider_unreachable") from None
            if exc.code == "busy":
                raise RouterError(503, "Too many sign-ins in progress; try again.", "service_unavailable", "busy") from None
            LOGGER.info("%s sign-in refused: %s", provider, exc.code)  # reason code only: never the token
            raise RouterError(401, "Sign-in failed. Sign in again.", "authentication_error", f"{provider}_{exc.code}") from None
        account_id, api_key, created = store.sign_in_with_identity(provider, identity.subject, payload.role)
        account = store.get_account(account_id)
        role = account.role if account is not None else payload.role
        body: dict[str, Any] = {"account_id": account_id, "api_key": api_key, "role": role, "created": created}
        if created:
            body.update(starter_grant(request, account_id))
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    @app.post("/v1/hivemind/register")
    def register(request: Request, payload: RegisterRequest) -> dict[str, Any]:
        if not open_registration:
            raise RouterError(403, "Handle registration is closed. Sign in at /signup or see /v1/hivemind/signin/providers.", "permission_error", "registration_closed")
        kind = payload.kind if payload.kind is not None else ("test" if payload.test else "user")
        if payload.kind == "user" and payload.test:
            raise RouterError(400, "'test' and kind='user' contradict each other.", "invalid_request_error", "invalid_request")
        if kind != "user":
            require_admin(request)  # refused, never silently ignored: a caller that asked for a test account must learn it did not get one
        if not register_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many registrations; try again in a minute.", "rate_limit_error", "rate_limited")
        try:
            account_id, api_key = store.register(payload.handle, payload.role, kind=kind)
        except HandleTaken:
            raise RouterError(409, "That handle is already registered.", "invalid_request_error", "handle_taken") from None
        except (SwarmSecurityViolationError, ReservedHandle):
            raise RouterError(400, "Handle rejected: use 1-64 ASCII letters, digits and . _ @ + - characters, not starting with a sign-in provider prefix such as 'google.'.", "invalid_request_error", "invalid_handle") from None
        reply: dict[str, Any] = {"account_id": account_id, "api_key": api_key, "role": payload.role}
        if kind != "user":
            reply["test"] = True
            reply["kind"] = kind
        else:
            reply.update(starter_grant(request, account_id))
        return reply

    @app.get("/v1/hivemind/me")
    def me(request: Request) -> dict[str, Any]:
        account = authenticate(request)
        return {
            "account_id": account.account_id,
            "handle": account.handle,
            "role": account.role,
            "balance": store.balance(account.account_id),
            "max_price_per_1k": account.max_price_per_1k,
            "test": account.is_test,
            "kind": account.kind,
            "recent_usage": store.recent_usage(account.account_id, 20),
        }

    _bonus_cors_headers = {
        "Cache-Control": "no-store",
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization, X-API-Key",
    }

    @app.options("/v1/hivemind/bonus/status")
    @app.options("/api/v1/auth/bonus/status")
    @app.options("/v1/hivemind/bonus/claim")
    @app.options("/api/v1/auth/bonus/claim")
    def bonus_cors_preflight() -> JSONResponse:
        return JSONResponse(content={}, status_code=200, headers=_bonus_cors_headers)

    @app.get("/v1/hivemind/bonus/status")
    @app.get("/api/v1/auth/bonus/status")
    def bonus_status_api(request: Request) -> JSONResponse:
        account = authenticate(request)
        welcome_amt = registration_bonus_hmt if registration_bonus_hmt > 0.0 else 500.0
        status_body = store.bonus_status(account.account_id, now_utc=clock(), welcome_bonus_hmt=welcome_amt)
        return JSONResponse(
            {
                "object": "hivemind.bonus_status",
                "allow_bonuses": bool(allow_bonuses),
                "starter_grant_hmt": starter_grant_hmt,
                "registration_bonus_hmt": registration_bonus_hmt,
                **status_body,
            },
            headers=_bonus_cors_headers,
        )

    @app.post("/v1/hivemind/bonus/claim")
    @app.post("/api/v1/auth/bonus/claim")
    async def bonus_claim_api(request: Request) -> JSONResponse:
        if not allow_bonuses:
            raise RouterError(403, "Bonus HMT claims are not enabled on this gateway.", "permission_error", "bonus_disabled")
        account = authenticate(request)
        if account.kind != "user" or account.is_test:
            raise RouterError(403, "Test and probe accounts cannot claim HMT bonuses.", "permission_error", "bonus_forbidden_account_kind")
        raw = await request.body()
        data = _parse_json_dict(raw) if raw else {}
        bonus_code = str(data.get("bonus_code") or "auto").strip().lower()
        welcome_amt = registration_bonus_hmt if registration_bonus_hmt > 0.0 else 500.0
        def _do_claim() -> dict[str, Any]:
            try:
                return store.claim_bonus(
                    account.account_id,
                    bonus_code=bonus_code,
                    client_ip=starter_client_ip(request),
                    now_utc=clock(),
                    ip_cap_24h=bonus_claims_per_ip_24h,
                    welcome_bonus_hmt=welcome_amt,
                )
            except PermissionError as exc:
                raise RouterError(403, str(exc), "permission_error", "bonus_forbidden") from None
            except ValueError as exc:
                raise RouterError(400, str(exc), "invalid_request_error", "invalid_bonus_code") from None

        res = await run_in_threadpool(_do_claim)
        return JSONResponse({"object": "hivemind.bonus_claim", **res}, headers=_bonus_cors_headers)

    @app.options("/v1/hivemind/points/transfer")
    @app.options("/api/v1/points/transfer")
    @app.options("/v1/hivemind/points/transfers")
    @app.options("/api/v1/points/transfers")
    def point_transfer_cors_preflight() -> JSONResponse:
        return JSONResponse(content={}, status_code=200, headers=_bonus_cors_headers)

    @app.post("/v1/hivemind/points/transfer")
    @app.post("/api/v1/points/transfer")
    def transfer_points_api(request: Request, payload: PointTransferRequest) -> JSONResponse:
        """Transfer HMT Reflexion Points from the authenticated HiveMinder to another HiveMinder and emit an AMCP/Kafka receipt."""
        from hivemind.swarm.amcp_kafka_campaign_bus import build_amcp_kafka_event
        from hivemind.swarm.amcp_kafka_transport import SchemaError, validate_event_dict

        sender = authenticate(request)
        if sender.kind != "user" or sender.is_test:
            raise RouterError(
                403,
                "Test and probe accounts may not transfer HMT points.",
                "permission_error",
                "transfer_forbidden_account_kind",
            )
        now = clock()
        if not point_transfer_limiter.allow(sender.account_id, now):
            raise RouterError(
                429,
                "Too many HMT transfers from this account; try again in a minute.",
                "rate_limit_error",
                "rate_limited",
            )
        try:
            receipt = store.transfer_points(
                sender.account_id,
                payload.recipient,
                payload.amount,
                memo=payload.memo,
                idempotency_key=payload.idempotency_key,
                now_utc=now,
            )
        except UnknownAccount:
            raise RouterError(
                404,
                "Recipient HiveMinder account not found.",
                "invalid_request_error",
                "account_not_found",
            ) from None
        except PermissionError as exc:
            raise RouterError(403, str(exc), "permission_error", "transfer_forbidden") from None
        except InsufficientBalance:
            raise RouterError(
                402,
                "Insufficient HMT balance to complete this transfer.",
                "insufficient_quota",
                "insufficient_balance",
            ) from None
        except ValueError as exc:
            raise RouterError(400, str(exc), "invalid_request_error", "invalid_transfer") from None

        amcp_event_dict: dict[str, Any] | None = None
        bus_status: dict[str, Any] = {"status": "skipped"}
        if payload.notify_amcp and not receipt["idempotent_replay"]:
            amcp_payload: dict[str, Any] = {
                "transfer_id": receipt["transfer_id"],
                "sender_handle": receipt["sender_handle"],
                "recipient_handle": receipt["recipient_handle"],
                "amount_hmt": round(float(receipt["amount_hmt"]), 6),
                "memo": receipt["memo"],
                "text": (
                    f"@{receipt['sender_handle']} transferred {receipt['amount_hmt']:.2f} HMT to "
                    f"@{receipt['recipient_handle']} ({receipt['memo']})."
                ),
            }
            if payload.model_ref:
                amcp_payload["model_ref"] = payload.model_ref.strip()[:128]
            if payload.pr_url:
                amcp_payload["pr_url"] = payload.pr_url.strip()[:300]
            ev = build_amcp_kafka_event(
                topic_key="human_agent",
                event_type="io.hivemind.amcp.points.transfer",
                sender_id=sender.handle,
                sender_kind="human_researcher",
                recipient_id=receipt["recipient_handle"],
                subject_id=payload.subject_id,
                correlation_id=receipt["transfer_id"],
                payload=amcp_payload,
                now_utc=now,
            )
            try:
                validate_event_dict(ev.to_dict(), ev.topic)
                store.record_amcp_kafka_event(
                    event_id=ev.event_id,
                    topic=ev.topic,
                    event_type=ev.event_type,
                    sender_id=ev.sender_id,
                    sender_kind=ev.sender_kind,
                    recipient_id=ev.recipient_id,
                    subject_id=ev.subject_id,
                    correlation_id=ev.correlation_id,
                    payload=ev.payload,
                    now_utc=ev.utc,
                )
                store.attach_transfer_amcp_event(receipt["transfer_id"], ev.event_id)
                receipt["amcp_event_id"] = ev.event_id
                amcp_event_dict = ev.to_dict()
                bus_status = {"status": "not_configured"}
                if amcp_bus is not None:
                    try:
                        bus_status = {"status": "published", **amcp_bus(ev)}
                    except Exception:  # noqa: BLE001
                        LOGGER.warning("Transfer AMCP event %s stored but not published to Kafka", ev.event_id, exc_info=True)
                        bus_status = {"status": "unavailable"}
            except SchemaError:
                LOGGER.warning("Transfer AMCP event failed schema check", exc_info=True)
                bus_status = {"status": "schema_skipped"}

        return JSONResponse(
            {
                "object": "hivemind.point_transfer",
                **receipt,
                "amcp_event": amcp_event_dict,
                "bus": bus_status,
            },
            headers=_bonus_cors_headers,
        )

    @app.get("/v1/hivemind/points/transfers")
    @app.get("/api/v1/points/transfers")
    def list_point_transfers_api(request: Request, limit: int = 25) -> JSONResponse:
        account = authenticate(request)
        if isinstance(limit, bool) or limit < 1 or limit > 100:
            raise RouterError(400, "limit must be between 1 and 100.", "invalid_request_error", "invalid_parameter")
        transfers = store.list_point_transfers(account.account_id, limit=limit)
        bal = store.balance(account.account_id)
        return JSONResponse(
            {
                "object": "hivemind.point_transfer_list",
                "account_id": account.account_id,
                "handle": account.handle,
                "balance": bal,
                "balance_hmt": bal,
                "compute_points": int(round(bal)),
                "count": len(transfers),
                "transfers": transfers,
            },
            headers=_bonus_cors_headers,
        )


    @app.get("/v1/hivemind/t4/status")
    def t4_status(request: Request) -> dict[str, Any]:
        from hivemind.router.t4_visibility import build_t4_visibility_payload
        now = clock()
        models = store.live_models(now, PRODUCER_TTL_S)
        scale = store.producer_fleet_scale_status(now, PRODUCER_TTL_S)
        producers = max(0, int(scale["live_producer_accounts"]))
        distinct_gpus = max(0, int(scale["distinct_physical_gpus"]))
        return build_t4_visibility_payload(
            now_utc=now,
            live_models=models,
            active_producers_count=producers,
            distinct_physical_gpus=distinct_gpus,
        )

    @app.post("/v1/hivemind/t4/telemetry")
    async def t4_telemetry_update(request: Request) -> dict[str, Any]:
        """Authenticated endpoint for the local T4 governor/sync daemon to push live GPU & QLoRA telemetry."""
        from hivemind.router.t4_visibility import update_t4_telemetry_snapshot

        authorized = False
        supplied_admin = request.headers.get("x-admin-key", "").strip()
        if admin_key_hash is not None and supplied_admin and hmac.compare_digest(store.key_digest(supplied_admin), admin_key_hash):
            authorized = True
        if not authorized:
            auth_header = request.headers.get("authorization", "")
            scheme, _, token = auth_header.partition(" ")
            bearer = token.strip() if scheme.lower() == "bearer" and token.strip() else ""
            # admin key only: any free producer/prosumer account used to be able to overwrite the public T4 telemetry
            if bearer and admin_key_hash is not None and hmac.compare_digest(store.key_digest(bearer), admin_key_hash):
                authorized = True
        if not authorized:
            raise RouterError(
                403,
                "Admin key or producer bearer token required for T4 telemetry sync.",
                "permission_error",
                "telemetry_forbidden",
            )
        raw = await request.body()
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            raise RouterError(400, "invalid JSON body", "invalid_request_error", "invalid_request") from None
        if not isinstance(body, dict):
            raise RouterError(400, "telemetry payload must be a JSON object", "invalid_request_error", "invalid_request")
        try:
            snap = update_t4_telemetry_snapshot(body)
        except ValueError as exc:
            raise RouterError(400, f"telemetry rejected: {exc}", "invalid_request_error", "invalid_request") from None
        return {"ok": True, "updated_epoch": snap.get("updated_epoch"), "node_name": snap.get("node_name")}

    @app.get("/v1/hivemind/experts")
    def list_experts(state: str | None = None) -> dict[str, Any]:
        """List registered domain experts/adapters and their lifecycle/gate states."""
        with expert_lock:
            if state is not None and state.strip():
                clean_state = state.strip().lower()
                try:
                    ids = active_registry.ids_in_state(clean_state)
                except ValueError as exc:
                    raise RouterError(400, str(exc), "invalid_request_error", "invalid_state") from None
                rows = [active_registry.get(eid).to_dict() for eid in ids]
            else:
                rows = [r.to_dict() for r in active_registry.all_experts()]
            live_ids = active_registry.ids_in_state(EXPERT_LIVE)
        return {
            "object": "hivemind.expert_registry",
            "strict": active_registry.strict,
            "live_count": len(live_ids),
            "live_experts": live_ids,
            "experts": rows,
        }

    @app.post("/v1/hivemind/experts/register")
    def register_expert(request: Request, payload: ExpertRegisterRequest) -> dict[str, Any]:
        """Register a domain expert candidate (and optionally move it to shadow evaluation)."""
        require_admin(request)
        try:
            rec = ExpertRecord(
                expert_id=payload.expert_id.strip(),
                kind=payload.kind,
                cluster_id=payload.cluster_id.strip(),
                base_model_id=payload.base_model_id.strip(),
                adapter_sha256=payload.adapter_sha256.lower() if payload.adapter_sha256 else None,
                adapter_size_mib=int(payload.adapter_size_mib),
                keywords=tuple(payload.keywords),
                source=payload.source,
            )
            with expert_lock:
                registered = active_registry.register(rec)
                if payload.move_to_shadow:
                    registered = active_registry.transition(registered.expert_id, EXPERT_SHADOW, payload.shadow_reason)
        except (ValueError, AdapterBaseMismatchError, IllegalTransitionError) as exc:
            raise RouterError(400, str(exc), "invalid_request_error", "expert_register_rejected") from None
        return {"ok": True, "expert": registered.to_dict()}

    @app.post("/v1/hivemind/experts/promote")
    def promote_expert(request: Request, payload: ExpertPromoteRequest) -> dict[str, Any]:
        """Promote a shadow adapter to LIVE only through a passing train-to-serve gate for its exact bytes."""
        require_admin(request)
        with expert_lock:
            if payload.expert_id not in active_registry:
                raise RouterError(404, f"Unknown expert '{payload.expert_id}'.", "invalid_request_error", "expert_not_found")
            try:
                promoted = active_registry.promote_with_gate(payload.expert_id, payload.gate)
            except GateNotPassedError as exc:
                raise RouterError(400, str(exc), "invalid_request_error", "gate_not_passed") from None
            except (IllegalTransitionError, AdapterBaseMismatchError, ValueError) as exc:
                raise RouterError(400, str(exc), "invalid_request_error", "expert_promote_rejected") from None
        return {"ok": True, "expert": promoted.to_dict()}

    @app.post("/v1/hivemind/consumer/max-price")
    def set_max_price(request: Request, payload: MaxPriceRequest) -> dict[str, Any]:
        account = authenticate(request)
        store.set_max_price(account.account_id, payload.max_price_per_1k)
        return {"account_id": account.account_id, "max_price_per_1k": payload.max_price_per_1k}

    @app.post("/v1/hivemind/producer/heartbeat")
    def heartbeat(request: Request, payload: HeartbeatRequest) -> dict[str, Any]:
        if request.headers.get("x-admin-key") is not None:
            require_admin(request)
            target_id = account_target(payload.account_id, payload.handle)
            account = store.get_account(target_id)
            if account is None:
                raise RouterError(404, "Unknown account.", "invalid_request_error", "account_not_found")
        else:
            account = authenticate(request)
            if (payload.account_id and payload.account_id != account.account_id) or (payload.handle and payload.handle != account.handle):
                raise RouterError(403, "Only the admin key may heartbeat another account.", "permission_error", "heartbeat_forbidden")
        if account.role not in ("producer", "prosumer", "trainer"):
            raise RouterError(403, "Only producer, prosumer, or trainer accounts may send heartbeats.", "permission_error", "role_forbidden")
        problem = producer_url_problem(payload.endpoint_url, allow_private=allow_private_producers, resolver=resolve)
        if problem is not None:
            raise RouterError(400, problem, "invalid_request_error", "invalid_endpoint")
        if request.headers.get("x-admin-key") is None:
            norm_url = str(payload.endpoint_url).rstrip("/")
            known_tokens = store.existing_endpoint_tokens()
            expected_url_token = known_tokens.get(norm_url)
            owner_token = known_tokens.get(account.account_id)
            if expected_url_token and expected_url_token != owner_token:
                supplied_tok = (payload.endpoint_token or "").strip()
                if not supplied_tok or not hmac.compare_digest(supplied_tok, expected_url_token):
                    raise RouterError(
                        403,
                        "Endpoint URL is already registered with an ownership token; matching endpoint_token required.",
                        "permission_error",
                        "endpoint_ownership_required",
                    )
        models: list[dict[str, str]] = []
        for entry in payload.models:
            public = _strip_prefix(entry.id)
            if not _MODEL_ID_RE.match(public) or public == AUTO_MODEL:
                raise RouterError(400, f"Invalid model id: {entry.id!r}", "invalid_request_error", "invalid_model_id")
            models.append({"id": public, "local_name": entry.local_name})
        residency, capacity = residency_report([(m["id"], e) for m, e in zip(models, payload.models, strict=True)], payload.gpu_vram_mib, payload.capacity_1k)
        try:
            endpoints = store.upsert_producer(
                account.account_id,
                payload.endpoint_url,
                models,
                payload.cost_per_1k,
                capacity,
                payload.execution_class,
                now_utc=clock(),
                endpoint_token=payload.endpoint_token,
                residency=residency,
                replace_endpoints=bool(payload.replace_endpoints),
            )
            if reconnected_fleet_keepalive["active"] and account.account_id in reconnected_fleet_keepalive["entries"]:
                # merge, so the entry keeps "account_id" and "handle": the 35 s refresh reads item["account_id"]
                reconnected_fleet_keepalive["entries"][account.account_id] = {
                    **reconnected_fleet_keepalive["entries"][account.account_id],
                    "account_id": account.account_id,
                    "endpoint_url": payload.endpoint_url,
                    "models": models,
                    "cost_per_1k": payload.cost_per_1k,
                    "capacity_1k": capacity,
                    "execution_class": payload.execution_class,
                    "endpoint_token": payload.endpoint_token,
                    "residency": residency,
                }
        except TooManyEndpoints as exc:
            raise RouterError(400, str(exc), "invalid_request_error", "too_many_endpoints") from None
        with market_lock:
            market_cache.clear()
        ack: dict[str, Any] = {"account_id": account.account_id, "handle": account.handle, "status": "live", "models": [m["id"] for m in models], "ttl_s": PRODUCER_TTL_S, "endpoints": endpoints}
        control = store.producer_control(account.account_id)
        if control is not None:  # absent when never set: old agents and untouched accounts see exactly the old ack
            ack["control"] = {**control, "acknowledged": bool(payload.paused) == control["paused"] and payload.vram_cap_mib == control["vram_cap_mib"]}
        if residency is not None:
            ack["residency"] = {"loaded": sorted(m for m, v in residency["models"].items() if v["loaded"] is True), "effective_capacity_1k": capacity, "capacity_note": residency["capacity_note"]}
        return ack

    @app.get("/v1/hivemind/remote/config")
    def get_remote_producer_config(request: Request) -> dict[str, Any]:
        """Authenticated remote producer control endpoint polled by ``hivemind_producer_agent.py``."""
        account = authenticate(request)
        ctrl = store.producer_control(account.account_id)
        paused = bool(ctrl and ctrl.get("paused"))
        vram_cap = ctrl.get("vram_cap_mib") if ctrl else None
        version = int(ctrl.get("version", 1)) if ctrl else 1
        remote_cfg = {
            "node_state": "paused" if paused else "active",
            "paused": paused,
            "vram_cap_mib": vram_cap,
            "min_price_per_1k": 0.0,
            "version": version,
        }
        return {
            "ok": True,
            "account_id": account.account_id,
            "handle": account.handle,
            "control": ctrl or {"paused": False, "vram_cap_mib": None, "version": 1},
            "remote_config": remote_cfg,
        }

    @app.post("/v1/hivemind/remote/config")
    async def set_remote_producer_config(request: Request) -> dict[str, Any]:
        """Update remote producer control state (`node_state` / `paused` / `vram_cap_mib`) for the authenticated producer."""
        account = authenticate(request)
        raw = await request.body()
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            raise RouterError(400, "invalid JSON body", "invalid_request_error", "invalid_request") from None
        if not isinstance(body, dict):
            raise RouterError(400, "payload must be a JSON object", "invalid_request_error", "invalid_request")
        current = store.producer_control(account.account_id) or {"paused": False, "vram_cap_mib": None}
        if "node_state" in body:
            paused = str(body["node_state"]).strip().lower() == "paused"
        elif "paused" in body:
            paused = bool(body["paused"])
        else:
            paused = bool(current.get("paused"))
        vram_cap = body.get("vram_cap_mib", current.get("vram_cap_mib"))
        if vram_cap is not None:
            vram_cap = _finite_int(vram_cap, 8192, 512, MAX_GPU_VRAM_MIB, "vram_cap_mib")
        ctrl = store.set_producer_control(account.account_id, paused, vram_cap, now_utc=clock())
        return {
            "ok": True,
            "account_id": account.account_id,
            "handle": account.handle,
            "control": ctrl,
            "remote_config": {
                "node_state": "paused" if ctrl["paused"] else "active",
                "paused": bool(ctrl["paused"]),
                "vram_cap_mib": ctrl["vram_cap_mib"],
                "min_price_per_1k": 0.0,
                "version": ctrl["version"],
            },
        }

    @app.get("/v1/hivemind/producers/fleet")
    def list_producers_fleet(request: Request) -> dict[str, Any]:
        """Public HiveMinder fleet connectivity summary across all registered producer and prosumer accounts."""
        now = clock()
        _refresh_reconnected_fleet_if_needed(now)
        fleet = store.list_hiveminder_accounts(now_utc=now, ttl_s=PRODUCER_TTL_S)
        scale = store.producer_fleet_scale_status(now_utc=now, ttl_s=PRODUCER_TTL_S)
        live_rows = [r for r in fleet if r["status"] == "live"]
        supplied_admin = request.headers.get("x-admin-key", "").strip()
        is_admin = bool(
            admin_key_hash is not None
            and supplied_admin
            and hmac.compare_digest(store.key_digest(supplied_admin), admin_key_hash)
        )
        return {
            "object": "hivemind.producer_fleet",
            "ttl_s": PRODUCER_TTL_S,
            "total_hiveminders": len(fleet),
            "live_hiveminders": len(live_rows),
            "distinct_physical_gpus": scale["distinct_physical_gpus"],
            "live_endpoints": sum(int(r["live_endpoints"]) for r in live_rows),
            "shared_host_endpoints": scale["shared_host_endpoints"],
            "total_capacity_1k": round(sum(float(r["capacity_1k"] or 0.0) for r in live_rows), 2),
            "live_models": store.live_models(now, PRODUCER_TTL_S),
            "hiveminders": [
                {
                    **({"account_id": r["account_id"], "host_root": r.get("host_root")} if is_admin else {}),
                    "handle": r["handle"],
                    "role": r["role"],
                    "status": r["status"],
                    "live_endpoints": r["live_endpoints"],
                    "shared_host": r.get("shared_host", False),
                    "execution_class": r["execution_class"],
                    "capacity_1k": r["capacity_1k"],
                    "models_count": len(r["models"]),
                    "models": r["models"],
                    "last_heartbeat_utc": r["last_heartbeat_utc"],
                }
                for r in fleet
            ],
        }

    @app.get("/v1/hivemind/admin/producers")
    def admin_list_producers(request: Request) -> dict[str, Any]:
        """Detailed HiveMinder fleet table for the HiveMaster (includes endpoint URLs and per-account costs)."""
        require_admin(request)
        now = clock()
        _refresh_reconnected_fleet_if_needed(now)
        fleet = store.list_hiveminder_accounts(now_utc=now, ttl_s=PRODUCER_TTL_S)
        scale = store.producer_fleet_scale_status(now_utc=now, ttl_s=PRODUCER_TTL_S)
        live_rows = [r for r in fleet if r["status"] == "live"]
        return {
            "object": "hivemind.admin_producer_fleet",
            "ttl_s": PRODUCER_TTL_S,
            "total_hiveminders": len(fleet),
            "live_hiveminders": len(live_rows),
            "distinct_physical_gpus": scale["distinct_physical_gpus"],
            "live_endpoints": sum(int(r["live_endpoints"]) for r in live_rows),
            "shared_host_endpoints": scale["shared_host_endpoints"],
            "total_capacity_1k": round(sum(float(r["capacity_1k"] or 0.0) for r in live_rows), 2),
            "live_models": store.live_models(now, PRODUCER_TTL_S),
            "hiveminders": fleet,
        }

    @app.post("/v1/hivemind/admin/producers/reconnect")
    def admin_reconnect_producers(request: Request, payload: ReconnectProducersRequest) -> dict[str, Any]:
        """Reconnect all registered HiveMinder producer & prosumer accounts to verified live inference shields without rotating API keys."""
        require_admin(request)
        for url_candidate in (
            payload.endpoint_url,
            payload.bee_endpoint_url,
            payload.coder_endpoint_url,
            payload.rtx2070_endpoint_url,
        ):
            problem = producer_url_problem(url_candidate, allow_private=allow_private_producers, resolver=resolve)
            if problem is not None:
                raise RouterError(400, problem, "invalid_request_error", "invalid_endpoint")

        now = clock()
        if payload.include_legacy_known_users:
            store.ensure_legacy_hiveminders_registered(now_utc=now)

        # explicit token only: the stored "default" was the latest heartbeat token of ANY account, so an attacker heartbeating
        # often chose the token the gateway then presented to the owner's endpoints
        fallback_tok = payload.endpoint_token
        if not fallback_tok:
            raise RouterError(
                400,
                "endpoint_token is required: give the token of the endpoints you are reconnecting to.",
                "invalid_request_error",
                "endpoint_token_required",
            )

        if not payload.models:
            # An admin reconnect does not invent a model table: the caller must list what the endpoint actually serves.
            raise RouterError(
                400,
                "models is required: list the model ids and local names the endpoint serves; a reconnect does not assume them.",
                "invalid_request_error",
                "models_required",
            )
        default_entries = payload.models
        models_all: list[dict[str, str]] = []
        for entry in default_entries:
            public = _strip_prefix(entry.id)
            if not _MODEL_ID_RE.match(public) or public == AUTO_MODEL:
                raise RouterError(400, f"Invalid model id: {entry.id!r}", "invalid_request_error", "invalid_model_id")
            models_all.append({"id": public, "local_name": entry.local_name})
        residency_all, eff_capacity = residency_report(
            [(m["id"], e) for m, e in zip(models_all, default_entries, strict=True)],
            payload.gpu_vram_mib,
            payload.capacity_1k,
        )

        fleet_before = store.list_hiveminder_accounts(now_utc=now, ttl_s=PRODUCER_TTL_S)
        wanted_handles = {h.strip().lower() for h in payload.handles} if payload.handles else None
        known_owner_handles = (
            {str(meta.get("handle", "")).strip().lower() for meta in LEGACY_KNOWN_USERS.values()}
            | {k.strip().lower() for k in LEGACY_KNOWN_USERS}
            | {"cybervalkyrie-fr-5ecb"}
        )
        reconnected_ids: list[str] = []
        new_keepalive_entries: dict[str, dict[str, Any]] = {}

        for item in fleet_before:
            aid = str(item["account_id"])
            handle = str(item["handle"])
            h_low = handle.lower()
            if wanted_handles is not None:
                if h_low not in wanted_handles and aid.lower() not in wanted_handles:
                    continue
            else:
                if h_low not in known_owner_handles and not h_low.startswith(("gcp-t4-", "xavgamsrv", "rtx2070", "rtx-2070")):
                    continue
            ctrl = store.producer_control(aid)
            if ctrl is not None and ctrl.get("paused"):
                store.set_producer_control(aid, False, ctrl.get("vram_cap_mib"), now_utc=now)

            if "rtx2070" in handle or "rtx-2070" in handle or handle in ("xavier_callens", "cybervalkyrie-fr-5ecb"):
                ep_url = payload.rtx2070_endpoint_url
                ep_tok = fallback_tok
                m_list = models_all
                e_cls = str(item.get("execution_class") or "rtx2070-8gb-turing")
                c_cost = float(payload.cost_per_1k)
                c_cap = float(eff_capacity)
                res_obj = residency_all
            else:
                ep_url = payload.endpoint_url
                ep_tok = fallback_tok
                m_list = models_all
                e_cls = str(item.get("execution_class") or "t4-16gb-moe")
                c_cost = float(payload.cost_per_1k)
                c_cap = float(eff_capacity)
                res_obj = residency_all

            store.upsert_producer(
                aid,
                ep_url,
                m_list,
                c_cost,
                c_cap,
                e_cls,
                now_utc=now,
                endpoint_token=ep_tok,
                residency=res_obj,
                replace_endpoints=bool(payload.replace_endpoints),
            )
            new_keepalive_entries[aid] = {
                "account_id": aid,
                "handle": handle,
                "endpoint_url": ep_url,
                "models": m_list,
                "cost_per_1k": c_cost,
                "capacity_1k": c_cap,
                "execution_class": e_cls,
                "endpoint_token": ep_tok,
                "residency": res_obj,
            }
            reconnected_ids.append(aid)

        with keepalive_lock:
            reconnected_fleet_keepalive["entries"].update(new_keepalive_entries)
            reconnected_fleet_keepalive["last_refresh_utc"] = now
            reconnected_fleet_keepalive["active"] = bool(reconnected_fleet_keepalive["entries"])

        with market_lock:
            market_cache.clear()

        fleet_after = store.list_hiveminder_accounts(now_utc=now, ttl_s=PRODUCER_TTL_S)
        live_rows = [r for r in fleet_after if r["status"] == "live"]
        return {
            "object": "hivemind.admin_producers_reconnected",
            "ok": True,
            "reconnected_count": len(reconnected_ids),
            "reconnected_account_ids": list(reconnected_ids),
            "total_hiveminders": len(fleet_after),
            "live_hiveminders": len(live_rows),
            "live_endpoints": sum(int(r["live_endpoints"]) for r in live_rows),
            "total_capacity_1k": round(sum(float(r["capacity_1k"] or 0.0) for r in live_rows), 2),
            "live_models": store.live_models(now, PRODUCER_TTL_S),
            "hiveminders": fleet_after,
        }

    @app.post("/v1/hivemind/producer/control")
    def set_control(request: Request, payload: ControlRequest) -> dict[str, Any]:
        """Pause/resume a producer and set or clear its VRAM cap (HM-S16-05). Own API key (own account only) or the admin key (any account)."""
        if request.headers.get("x-admin-key") is not None:
            require_admin(request)
            target = account_target(payload.account_id, payload.handle)
        else:
            account = authenticate(request)
            if account.role not in ("producer", "prosumer", "trainer"):
                raise RouterError(403, "Only producer, prosumer, or trainer accounts have remote control.", "permission_error", "role_forbidden")
            if (payload.account_id and payload.account_id != account.account_id) or (payload.handle and payload.handle != account.handle):
                raise RouterError(403, "Only the admin key may control another account.", "permission_error", "control_forbidden")
            target = account.account_id
        try:
            control = store.set_producer_control(target, payload.paused, payload.vram_cap_mib, now_utc=clock())
        except UnknownAccount:
            raise RouterError(404, "Unknown account.", "invalid_request_error", "account_not_found") from None
        with market_lock:
            market_cache.clear()  # the published market was computed with the old supply
        return {"account_id": target, "control": control}

    @app.get("/v1/hivemind/producer/control")
    def get_control(request: Request) -> dict[str, Any]:
        account = authenticate(request)
        return {"account_id": account.account_id, "control": store.producer_control(account.account_id)}

    @app.get("/v1/hivemind/market")
    def market(request: Request, model: str = AUTO_MODEL) -> dict[str, Any]:
        authenticate(request)
        name, records, _ = resolve_model(model)
        epoch = int(clock() // MARKET_CACHE_EPOCH_S)
        key = (name, epoch)
        with market_lock:
            cached = market_cache.get(key)
            if cached is None:
                # certify() is quadratic in the bidders: compute once per model and epoch, serve the cached result
                bids = bids_for(None)
                offers = offers_for(records)
                eq = clear_market(name, bids, offers, fee)
                cert = certify(eq, bids, offers)
                shape = eq.to_dict()
                # consumer-keyed maps would reveal each account's private max price: publish aggregates only
                shape["consumer_shares"] = sorted(eq.consumer_shares.values(), reverse=True)
                shape["total_consumer_surplus"] = sum(eq.consumer_surplus.values())
                del shape["consumer_surplus"]
                shape["num_consumers"] = len(bids)
                cached = {"model": _public_model(name), "equilibrium": shape, "certificate": cert.to_dict()}
                for stale in [k for k in market_cache if k[1] != epoch]:
                    del market_cache[stale]
                market_cache[key] = cached
        return cached

    @app.get("/v1/hivemind/usage-capture")
    def usage_capture(window_s: float = 86_400.0) -> dict[str, Any]:
        """Public anonymized usage & adoption telemetry (domains, French vs English share, client SDKs, latency, MoE weights)."""
        if not math.isfinite(window_s) or window_s < 0.0:
            raise RouterError(400, "window_s must be a finite number of seconds, zero or more.", "invalid_request_error", "invalid_request")
        # The summary scans every telemetry row under the store lock (about 3 s at 100,000 rows) for an anonymous caller, so it is
        # cached per whole-minute window bucket for USAGE_CAPTURE_TTL_S; the bucket count is bounded by the 30-day clamp.
        now = clock()
        window = min(window_s, 30 * 86_400.0)
        key = int(window // 60.0)
        hit = usage_capture_cache.get(key)
        if hit is not None and 0.0 <= now - hit[0] < USAGE_CAPTURE_TTL_S:
            return hit[1]
        summary = store.usage_capture_summary(now_utc=now, window_s=window)
        usage_capture_cache[key] = (now, summary)
        return summary

    @app.post("/v1/hivemind/feedback")
    def submit_feedback(request: Request, payload: FeedbackRequest) -> dict[str, Any]:
        """Authenticated thumbs-up (+1) or thumbs-down (-1) feedback on a settled completion for nocturnal QLoRA/DPO."""
        account = authenticate(request)
        try:
            saved = store.record_usage_feedback(
                payload.request_id,
                account.account_id,
                payload.rating,
                payload.comment,
                now_utc=clock(),
            )
        except KeyError:
            raise RouterError(404, "Unknown request_id for this account.", "invalid_request_error", "request_not_found") from None
        return {"object": "hivemind.feedback", **saved}

    @app.get("/v1/hivemind/campaigns")
    def list_joint_campaigns() -> dict[str, Any]:
        """Public Subject-by-Subject Improvement Campaigns, Community Poll tally, Joint Calendar URL & AMCP/Kafka topics."""
        from hivemind.swarm.amcp_kafka_campaign_bus import (
            JOINT_SUBJECT_CAMPAIGNS,
            KAFKA_TOPICS,
            clear_bee_capacity_market,
            compute_campaign_poll_summary,
        )

        votes = store.list_campaign_poll_votes()
        poll_summary = compute_campaign_poll_summary(votes)
        orders = store.list_bee_trade_orders(window_s=86_400.0, now_utc=clock())
        return {
            "object": "hivemind.joint_campaigns",
            "season": "HM-S19-CAMPAIGNS",
            "calendar_ics_url": "/v1/hivemind/campaigns/calendar.ics",
            "amcp_kafka_topics": KAFKA_TOPICS,
            "campaigns": [c.to_dict() for c in JOINT_SUBJECT_CAMPAIGNS],
            "poll_summary": poll_summary,
            "bee_capacity_market": clear_bee_capacity_market(orders),
        }

    @app.post("/v1/hivemind/campaigns/poll")
    def vote_campaign_poll(request: Request, payload: CampaignPollRequest) -> dict[str, Any]:
        """Authenticated registration & vote for a Subject-by-Subject Improvement Campaign (publishes to AMCP/Kafka)."""
        from hivemind.swarm.amcp_kafka_campaign_bus import (
            SUBJECT_BY_ID,
            build_amcp_kafka_event,
            compute_campaign_poll_summary,
        )

        account = authenticate(request)
        if payload.subject_id not in SUBJECT_BY_ID:
            raise RouterError(404, f"Unknown subject_id '{payload.subject_id}'.", "invalid_request_error", "subject_not_found")
        if not campaign_poll_limiter.allow(account.account_id, clock()):
            raise RouterError(429, "Too many poll votes from this account; try again in a minute.", "rate_limit_error", "rate_limited")
        vote = store.record_campaign_poll_vote(
            account_id=account.account_id,
            participant_handle=account.handle,
            participant_kind=payload.participant_kind,
            subject_id=payload.subject_id,
            pledged_vram_gb=payload.pledged_vram_gb,
            availability_slot=payload.availability_slot,
            comment=payload.comment,
            now_utc=clock(),
        )
        ev = None
        if vote["changed"]:  # an identical re-vote writes no new never-pruned bus event
            ev = build_amcp_kafka_event(
                topic_key="campaigns",
                event_type="io.hivemind.amcp.campaign.poll_registered",
                sender_id=account.handle,
                sender_kind=payload.participant_kind,
                recipient_id="broadcast",
                subject_id=payload.subject_id,
                payload={
                    "pledged_vram_gb": payload.pledged_vram_gb,
                    "availability_slot": payload.availability_slot,
                    "comment": payload.comment,
                },
                now_utc=clock(),
            )
            store.record_amcp_kafka_event(
                event_id=ev.event_id,
                topic=ev.topic,
                event_type=ev.event_type,
                sender_id=ev.sender_id,
                sender_kind=ev.sender_kind,
                recipient_id=ev.recipient_id,
                subject_id=ev.subject_id,
                correlation_id=ev.correlation_id,
                payload=ev.payload,
                now_utc=ev.utc,
            )
        summary = compute_campaign_poll_summary(store.list_campaign_poll_votes())
        return {
            "object": "hivemind.campaign_poll_receipt",
            "registration": vote,
            "amcp_event": ev.to_dict() if ev is not None else None,
            "poll_summary": summary,
        }

    @app.get("/v1/hivemind/campaigns/calendar.ics", response_class=PlainTextResponse)
    def campaign_calendar_ics() -> PlainTextResponse:
        """Public RFC 5545 iCalendar (`.ics`) feed of all 6 Subject-by-Subject Improvement Sprints with live poll counts."""
        from hivemind.swarm.amcp_kafka_campaign_bus import (
            compute_campaign_poll_summary,
            render_joint_campaign_ics,
        )

        summary = compute_campaign_poll_summary(store.list_campaign_poll_votes())
        ics = render_joint_campaign_ics(summary)
        return PlainTextResponse(
            ics,
            media_type="text/calendar; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="hivemind_joint_subject_campaigns.ics"'},
        )

    @app.post("/v1/hivemind/amcp/publish")
    def publish_amcp_event(request: Request, payload: AMCPPublishRequest) -> dict[str, Any]:
        """Publish a cross-human, cross-agent, or inter-bee AMCP v1.5 + CloudEvents message onto a Kafka topic."""
        from hivemind.swarm.amcp_collab import CollabError, check_publish
        from hivemind.swarm.amcp_kafka_campaign_bus import build_amcp_kafka_event
        from hivemind.swarm.amcp_kafka_transport import SchemaError, validate_event_dict

        account = authenticate(request)
        # The caller does not get to claim who they are: the account's ROLE decides which participant kinds and topics it may use, so a consumer cannot
        # publish as a bee on the coordination or trading topics, and only a human can record a decision.
        try:
            check_publish(account.role, payload.sender_kind, payload.topic_key, payload.event_type, payload.payload, via_gateway=True)
        except CollabError as exc:
            raise RouterError(403, str(exc), "permission_error", exc.code) from None
        if not amcp_publish_limiter.allow(account.account_id, clock()):
            raise RouterError(429, "Too many bus events from this account; try again in a minute.", "rate_limit_error", "rate_limited")
        ev = build_amcp_kafka_event(
            topic_key=payload.topic_key,
            event_type=payload.event_type,
            sender_id=account.handle,
            sender_kind=payload.sender_kind,
            recipient_id=payload.recipient_id,
            subject_id=payload.subject_id,
            correlation_id=payload.correlation_id,
            payload=payload.payload,
            now_utc=clock(),
        )
        try:  # the topic schemas are closed for three of the four topics: refuse here what Kafka would dead-letter
            validate_event_dict(ev.to_dict(), ev.topic)
        except SchemaError as exc:
            raise RouterError(400, f"Event refused by the topic schema: {exc}", "invalid_request_error", "schema_invalid") from None
        store.record_amcp_kafka_event(
            event_id=ev.event_id,
            topic=ev.topic,
            event_type=ev.event_type,
            sender_id=ev.sender_id,
            sender_kind=ev.sender_kind,
            recipient_id=ev.recipient_id,
            subject_id=ev.subject_id,
            correlation_id=ev.correlation_id,
            payload=ev.payload,
            now_utc=ev.utc,
        )
        bus: Mapping[str, Any] = {"status": "not_configured"}
        if amcp_bus is not None:  # Kafka is the bus, the store is the public feed's source of truth: a broker outage must not lose or fail the event
            try:
                bus = {"status": "published", **amcp_bus(ev)}
            except Exception:  # noqa: BLE001 - any broker/serialisation failure is reported, not raised
                LOGGER.warning("AMCP event %s stored but not published to Kafka", ev.event_id, exc_info=True)
                bus = {"status": "unavailable"}
        return {"object": "hivemind.amcp_event", **ev.to_dict(), "bus": dict(bus)}

    @app.get("/v1/hivemind/amcp/events")
    def list_amcp_events(topic: str | None = None, limit: int = 50) -> dict[str, Any]:
        """Public feed of recent AMCP v1.5 + Kafka messages across human-agent chat, campaigns, bee coord & trading."""
        from hivemind.swarm.amcp_kafka_campaign_bus import KAFKA_TOPICS

        resolved_topic = KAFKA_TOPICS.get(topic, topic) if topic else None
        events = store.list_amcp_kafka_events(topic=resolved_topic, limit=limit)
        return {
            "object": "hivemind.amcp_event_list",
            "topics": KAFKA_TOPICS,
            "filter_topic": resolved_topic,
            "count": len(events),
            "events": events,
        }

    @app.post("/v1/hivemind/bees/coordinate")
    async def coordinate_bees(request: Request, payload: BeeCoordinateRequest) -> dict[str, Any]:
        """Coordinate multi-bee inference handoff (`primary_bee <-> specialist_bee`) over AMCP/Kafka (`hivemind.amcp.bee_coord.v1`)."""
        from hivemind.swarm.amcp_collab import CollabError, check_publish
        from hivemind.swarm.amcp_kafka_campaign_bus import coordinate_inter_bee_inference

        account = authenticate(request)
        try:
            check_publish(account.role, "bee_specialist", "bee_coord", "io.hivemind.amcp.bee.handoff", {}, via_gateway=True)
        except CollabError as exc:
            raise RouterError(403, str(exc), "permission_error", exc.code) from None
        if not amcp_publish_limiter.allow(account.account_id, clock()):
            raise RouterError(429, "Too many bus events from this account; try again in a minute.", "rate_limit_error", "rate_limited")
        result = await run_in_threadpool(
            coordinate_inter_bee_inference,
            primary_bee=payload.primary_bee,
            prompt=payload.prompt,
            subject_id=payload.subject_id,
            steps=payload.steps,
            dt=payload.dt,
        )
        for ev in result["amcp_kafka_events"]:
            store.record_amcp_kafka_event(
                event_id=ev["event_id"],
                topic=ev["topic"],
                event_type=ev["event_type"],
                sender_id=ev["sender_id"],
                sender_kind=ev["sender_kind"],
                recipient_id=ev["recipient_id"],
                subject_id=ev["subject_id"],
                correlation_id=ev["correlation_id"],
                payload=ev["payload"],
                now_utc=clock(),
            )
        return result

    @app.post("/v1/hivemind/bees/trade")
    def post_bee_trade_order(request: Request, payload: BeeTradeOrderRequest) -> dict[str, Any]:
        """Submit an inter-bee or producer capacity `OFFER` or `BID` on `hivemind.amcp.bee_trading.v1` and clear the market."""
        from hivemind.swarm.amcp_collab import CollabError, check_publish
        from hivemind.swarm.amcp_kafka_campaign_bus import (
            build_amcp_kafka_event,
            clear_bee_capacity_market,
            is_allowed_bee_id,
        )

        account = authenticate(request)
        try:
            check_publish(
                account.role,
                "bee_specialist",
                "bee_trading",
                f"io.hivemind.amcp.trade.{payload.side.lower()}",
                {},
                via_gateway=True,
            )
        except CollabError as exc:
            raise RouterError(403, str(exc), "permission_error", exc.code) from None
        if not is_allowed_bee_id(payload.bee_id, account.handle, account.account_id):
            raise RouterError(
                403,
                f"Bee '{payload.bee_id}' is not in the canonical bee allow-list or owned by account '{account.handle}'.",
                "permission_error",
                "forbidden_bee_id",
            )
        now = clock()
        if not amcp_publish_limiter.allow(account.account_id, now) or not bee_trade_limiter.allow(account.account_id, now):
            raise RouterError(
                429,
                "Too many bee trade orders from this account; try again in a minute.",
                "rate_limit_error",
                "rate_limited",
            )
        existing_orders = store.list_bee_trade_orders(window_s=86_400.0, now_utc=now)
        if sum(1 for o in existing_orders if o.get("account_id") == account.account_id) >= 32:
            raise RouterError(
                429,
                "Per-account open bee trade order cap reached (max 32 in 24h).",
                "rate_limit_error",
                "order_cap_reached",
            )
        order_id = "ord-" + uuid.uuid4().hex[:14]
        escrow_hmt = 0.0
        if payload.side == "BID":
            escrow_hmt = round(payload.capacity_1k * payload.price_per_1k, 6)
            try:
                store.hold(order_id, account.account_id, escrow_hmt, now_utc=now)
            except InsufficientBalance:
                raise RouterError(
                    402,
                    "Insufficient HMT balance to escrow this capacity BID.",
                    "payment_required",
                    "insufficient_balance",
                ) from None
            except TooManyHolds:
                raise RouterError(
                    429,
                    "Too many active escrow holds for this account.",
                    "rate_limit_error",
                    "too_many_holds",
                ) from None
        order = store.record_bee_trade_order(
            order_id=order_id,
            account_id=account.account_id,
            bee_id=payload.bee_id,
            side=payload.side,
            subject_id=payload.subject_id,
            capacity_1k=payload.capacity_1k,
            price_per_1k=payload.price_per_1k,
            now_utc=now,
        )
        ev = build_amcp_kafka_event(
            topic_key="bee_trading",
            event_type=f"io.hivemind.amcp.trade.{payload.side.lower()}",
            sender_id=payload.bee_id,
            sender_kind="bee_specialist",
            recipient_id="market_book",
            subject_id=payload.subject_id,
            payload={
                "order_id": order_id,
                "side": payload.side,
                "capacity_1k": payload.capacity_1k,
                "price_per_1k": payload.price_per_1k,
                "escrow_hold_hmt": escrow_hmt,
            },
            now_utc=now,
        )
        store.record_amcp_kafka_event(
            event_id=ev.event_id,
            topic=ev.topic,
            event_type=ev.event_type,
            sender_id=ev.sender_id,
            sender_kind=ev.sender_kind,
            recipient_id=ev.recipient_id,
            subject_id=ev.subject_id,
            correlation_id=ev.correlation_id,
            payload=ev.payload,
            now_utc=ev.utc,
        )
        clearing = clear_bee_capacity_market(existing_orders + [order])
        return {
            "object": "hivemind.bee_trade_receipt",
            "order": order,
            "escrow_hold_hmt": escrow_hmt,
            "amcp_event": ev.to_dict(),
            "market_clearing": clearing,
        }

    @app.get("/v1/hivemind/bees/market")
    def get_bee_capacity_market(window_s: float = 86_400.0) -> dict[str, Any]:
        """Public inter-bee HMT capacity order-book and double-auction clearing summary."""
        from hivemind.swarm.amcp_kafka_campaign_bus import clear_bee_capacity_market

        if not math.isfinite(window_s) or window_s < 0.0:
            raise RouterError(400, "window_s must be a finite number of seconds, zero or more.", "invalid_request_error", "invalid_request")
        orders = store.list_bee_trade_orders(window_s=min(window_s, 30 * 86_400.0), now_utc=clock())
        return clear_bee_capacity_market(orders)

    @app.get("/v1/hivemind/opentrainer/status")
    @app.get("/v1/opentrainer/status")
    def get_opentrainer_status() -> dict[str, Any]:
        """Public OpenTrainer coordinator status: BOINC + AMCP + Kafka + Signed Aglet Task Agents & firewall-friendly outbound relay."""
        from hivemind.router.opentrainer import build_opentrainer_status_payload

        now = clock()
        nodes = store.list_opentrainer_nodes()
        rounds = store.list_opentrainer_rounds(limit=30)
        trainer_accounts = store.list_trainer_accounts()
        return build_opentrainer_status_payload(
            trainer_accounts=trainer_accounts,
            opentrainer_nodes=nodes,
            recent_rounds=rounds,
            now_utc=now,
        )

    @app.get("/v1/hivemind/opentrainer/moe-self-training")
    @app.get("/v1/opentrainer/moe-self-training")
    def get_opentrainer_moe_self_training() -> dict[str, Any]:
        """Public MoE self-training trajectory and monotone ratchet progress from recorded OpenTrainer rounds."""
        from hivemind.router.opentrainer import summarize_moe_self_training_progress

        now = clock()
        nodes = store.list_opentrainer_nodes()
        rounds = store.list_opentrainer_rounds(limit=100)
        return summarize_moe_self_training_progress(
            recent_rounds=rounds,
            opentrainer_nodes=nodes,
            now_utc=now,
        )

    @app.get("/v1/hivemind/contributive-hub")
    @app.get("/v1/contributive-hub")
    def get_contributive_hub() -> dict[str, Any]:
        """Public Contributive & Community Help Hub: OpenRouter Producer Fleet + OpenTrainer Self-Training MoE + Bilingual Mutual-Aid Guide."""
        from hivemind.router.opentrainer import (
            COMMUNITY_HELP_AND_CONTRIBUTIVE_GUIDE,
            FIREWALL_TRAVERSAL_MODES,
            MULTI_GPU_2_TO_4_BYOM_CO_TRAINING_PLAYBOOK,
            build_crowdgpt_trainer_producer_plan,
            default_active_task_offer,
            summarize_moe_self_training_progress,
        )

        now = clock()
        fleet = store.list_hiveminder_accounts(now_utc=now, ttl_s=PRODUCER_TTL_S)
        live_producers = [r for r in fleet if r["status"] == "live"]
        scale = store.producer_fleet_scale_status(now_utc=now, ttl_s=PRODUCER_TTL_S)
        models_raw = store.live_models(now, PRODUCER_TTL_S)
        public_models = [_public_model(AUTO_MODEL), *(_public_model(m) for m in models_raw)]
        ot_nodes = store.list_opentrainer_nodes()
        ot_rounds = store.list_opentrainer_rounds(limit=100)
        moe_progress = summarize_moe_self_training_progress(
            recent_rounds=ot_rounds,
            opentrainer_nodes=ot_nodes,
            now_utc=now,
        )
        return {
            "object": "hivemind.contributive_hub",
            "theme": "Contributive & Community Mutual Aid — OpenRouter Producer + OpenTrainer Self-Training MoE",
            "updated_utc": round(now, 3),
            "integration_cycle": {
                "cadence_hours": 3,
                "cron_expression": "0 */3 * * *",
                "script": "scripts/run_3h_producer_trainer_moe_integration.py",
                "failover_daemon": "scripts/rtx2070_failover_orchestrator.py",
                "inference_continuity_verified_models": [
                    "hivemind/coder",
                    "hivemind/bee-stars",
                    "hivemind/auto",
                ],
            },
            "openrouter_producer_fleet": {
                "total_hiveminders": len(fleet),
                "live_producers_count": len(live_producers),
                "distinct_physical_gpus": scale["distinct_physical_gpus"],
                "live_endpoints": sum(int(r["live_endpoints"]) for r in live_producers),
                "total_capacity_1k": round(sum(float(r["capacity_1k"] or 0.0) for r in live_producers), 2),
                "live_handles": [r["handle"] for r in live_producers],
                "live_models_count": len(public_models),
                "live_models": public_models,
            },
            "opentrainer_moe_self_training": moe_progress,
            "active_task_offer": default_active_task_offer(now_utc=now),
            "firewall_traversal_modes": list(FIREWALL_TRAVERSAL_MODES),
            "community_help_guide": list(COMMUNITY_HELP_AND_CONTRIBUTIVE_GUIDE),
            "multi_gpu_2_to_4_byom_playbook": MULTI_GPU_2_TO_4_BYOM_CO_TRAINING_PLAYBOOK,
            "crowdgpt_trainer_producer_plan": build_crowdgpt_trainer_producer_plan(
                opentrainer_nodes=ot_nodes,
                recent_rounds=ot_rounds,
                now_utc=now,
            ),
        }

    @app.get("/v1/hivemind/opentrainer/crowdgpt-plan")
    @app.get("/v1/opentrainer/crowdgpt-plan")
    def get_opentrainer_crowdgpt_plan() -> dict[str, Any]:
        """Public CrowdGPT (Vxtzq/Crowd-v1) Trainer + Producer GPU Co-Training Plan & live campaign telemetry."""
        from hivemind.router.opentrainer import build_crowdgpt_trainer_producer_plan

        now = clock()
        nodes = store.list_opentrainer_nodes()
        rounds = store.list_opentrainer_rounds(limit=100)
        return build_crowdgpt_trainer_producer_plan(
            opentrainer_nodes=nodes,
            recent_rounds=rounds,
            now_utc=now,
        )

    @app.get("/v1/hivemind/opentrainer/crowdgpt-weekend-raid")
    @app.get("/v1/opentrainer/crowdgpt-weekend-raid")
    def get_opentrainer_crowdgpt_weekend_raid(
        handle: str | None = None,
        role: str = "prosumer",
        vram_mib: int = 8192,
    ) -> dict[str, Any]:
        """Public Nov 14-15, 2026 CrowdGPT x HiveMind Weekend Massive Training manifest, MoE split & OpenDiLoCo config."""
        from hivemind.swarm.crowdgpt_moe_opendiloco import (
            assign_hiveminder_moe_shards,
            build_weekend_nov14_15_raid_manifest,
        )

        manifest = build_weekend_nov14_15_raid_manifest()
        if handle and str(handle).strip():
            eff_role = str(role or "prosumer").strip().lower()
            if eff_role not in {"producer", "trainer", "prosumer"}:
                eff_role = "prosumer"
            eff_vram = max(0, min(int(vram_mib), 1_048_576))
            manifest["personalized_assignment"] = assign_hiveminder_moe_shards(
                str(handle).strip()[:64],
                eff_role,
                eff_vram,
            )
        manifest["live_opentrainer_rounds_count"] = len(store.list_opentrainer_rounds(limit=100))
        return manifest

    @app.post("/v1/hivemind/opentrainer/heartbeat")
    @app.post("/v1/opentrainer/heartbeat")
    def post_opentrainer_heartbeat(request: Request, payload: OpenTrainerHeartbeatRequest) -> dict[str, Any]:
        """Register or refresh an OpenTrainer GPU node over an outbound-only HTTPS connection (no inbound port required)."""
        from hivemind.router.opentrainer import (
            AGLET_AMCP_LIFECYCLE_SPEC,
            FIREWALL_TRAVERSAL_MODES,
            OPENTRAINER_TOPIC,
            OPENTRAINER_VERSION,
            SUPPORTED_STACKS,
            default_active_task_offer,
        )

        if request.headers.get("x-admin-key") is not None:
            require_admin(request)
            target_id = account_target(payload.account_id, payload.handle)
            account = store.get_account(target_id)
            if account is None:
                raise RouterError(404, "Unknown account.", "invalid_request_error", "account_not_found")
        else:
            account = authenticate(request)
            if (payload.account_id and payload.account_id != account.account_id) or (payload.handle and payload.handle != account.handle):
                raise RouterError(403, "Only the admin key may heartbeat another OpenTrainer node.", "permission_error", "heartbeat_forbidden")
        if account.role not in ("trainer", "prosumer", "producer", "admin"):
            raise RouterError(
                403,
                "Only trainer, prosumer, or producer accounts may register an OpenTrainer GPU node.",
                "permission_error",
                "role_forbidden",
            )
        now = clock()
        stacks = [s.strip() for s in payload.training_stack.replace("+", ",").split(",") if s.strip()] or list(SUPPORTED_STACKS)
        try:
            node = store.upsert_opentrainer_node(
                account_id=account.account_id,
                handle=account.handle,
                node_id=f"{account.handle}:{payload.host_label}",
                gpu_name=payload.gpu_name or "not reported",
                vram_total_mib=payload.vram_total_mib or 0,
                vram_free_mib=min(payload.vram_free_mib or 0, payload.vram_total_mib or 0),
                network_mode=payload.network_mode,
                stacks=stacks,
                host_label=payload.host_label,
                active_campaign=payload.active_campaign,
                now_utc=now,
            )
        except TooManyOpenTrainerNodes as exc:
            raise RouterError(400, str(exc), "invalid_request_error", "too_many_nodes") from None
        node["role"] = account.role
        offer = default_active_task_offer(now_utc=now)
        fw_mode = next(
            (m for m in FIREWALL_TRAVERSAL_MODES if m["mode_id"] == payload.network_mode),
            FIREWALL_TRAVERSAL_MODES[0],
        )
        return {
            "object": "hivemind.opentrainer_heartbeat_ack",
            "component": "OpenTrainer",
            "version": OPENTRAINER_VERSION,
            "amcp_topic": OPENTRAINER_TOPIC,
            "node": node,
            "firewall_traversal": fw_mode,
            "aglet_lifecycle_phase": "arrival",
            "aglet_lifecycle_spec": list(AGLET_AMCP_LIFECYCLE_SPEC),
            "active_task_offer": offer,
        }

    @app.post("/v1/hivemind/opentrainer/register-trainer")
    @app.post("/v1/opentrainer/register-trainer")
    def post_opentrainer_register_trainer(
        request: Request, payload: OpenTrainerFederationTrainerRegisterRequest
    ) -> dict[str, Any]:
        """Validate and register a Federation v2 Trainer per docs/FEDERATION_V2_AMCP_AGLETS.md Section 9."""
        from hivemind.router.opentrainer import (
            SUPPORTED_STACKS,
            validate_federation_v2_trainer_registration,
        )

        account = authenticate(request)
        if account.role not in ("trainer", "prosumer", "producer", "admin"):
            raise RouterError(
                403,
                "Only trainer, prosumer, or producer accounts may register a Federation v2 trainer.",
                "permission_error",
                "role_forbidden",
            )
        try:
            manifest = validate_federation_v2_trainer_registration(
                learner_id=payload.learner_id,
                gpu_model=payload.gpu_model,
                vram_free_mib=payload.vram_free_mib,
                vram_total_mib=payload.vram_total_mib,
                night_only_consent=payload.night_only_consent,
                shard_index=payload.shard_index,
                run_id=payload.run_id,
                pinned_commit=payload.pinned_commit,
                network_mode=payload.network_mode,
                wireguard_public_key=payload.wireguard_public_key,
                wireguard_private_key=payload.wireguard_private_key,
                amcp_hmac_keys=payload.amcp_hmac_keys,
                overlay_slot_ip=payload.overlay_slot_ip,
            )
        except ValueError as exc:
            raise RouterError(
                400,
                f"Federation v2 trainer registration rejected: {exc}",
                "invalid_request_error",
                "trainer_registration_rejected",
            ) from None
        now = clock()
        try:
            node = store.upsert_opentrainer_node(
                account_id=account.account_id,
                handle=account.handle,
                node_id=f"{account.handle}:{manifest['learner_id']}",
                gpu_name=manifest["gpu_model"],
                vram_total_mib=max(manifest["vram_total_mib"], manifest["vram_free_mib"]),
                vram_free_mib=manifest["vram_free_mib"],
                network_mode=manifest["network_mode"],
                stacks=list(SUPPORTED_STACKS),
                host_label=manifest["learner_id"],
                active_campaign=manifest["run_id"],
                now_utc=now,
            )
        except TooManyOpenTrainerNodes as exc:
            raise RouterError(400, str(exc), "invalid_request_error", "too_many_nodes") from None
        manifest["account_id"] = account.account_id
        manifest["handle"] = account.handle
        manifest["node_id"] = node["node_id"]
        return manifest

    @app.post("/v1/hivemind/opentrainer/submit-delta")
    @app.post("/v1/opentrainer/submit-delta")
    def post_opentrainer_submit_delta(request: Request, payload: OpenTrainerDeltaSubmitRequest) -> dict[str, Any]:
        """Record a Stage-2 QLoRA / DiLoCo outer-step delta report; the figures are the client's and are not verified here."""
        from hivemind.router.opentrainer import (
            OPENTRAINER_TOPIC,
            is_allowed_opentrainer_campaign_id,
            validate_trainer_delta_submission,
        )

        account = authenticate(request)
        if account.role not in ("trainer", "prosumer", "producer", "admin"):
            raise RouterError(
                403,
                "Only trainer, prosumer, or producer accounts may submit OpenTrainer deltas.",
                "permission_error",
                "role_forbidden",
            )
        now = clock()
        if not opentrainer_delta_limiter.allow(account.account_id, now):
            raise RouterError(429, "Too many OpenTrainer delta submissions from this account; try again in a minute.", "rate_limit_error", "rate_limited")
        active_node_campaigns = {
            str(n.get("active_campaign") or "")
            for n in store.list_opentrainer_nodes()
            if str(n.get("account_id")) == account.account_id and n.get("active_campaign")
        }
        if not is_allowed_opentrainer_campaign_id(payload.campaign_id, registered_account_campaigns=active_node_campaigns):
            raise RouterError(
                400,
                f"unknown campaign: {payload.campaign_id!r} is not in the active campaign catalog.",
                "invalid_request_error",
                "unknown_campaign",
            )
        vram_reported = payload.vram_free_mib is not None or payload.vram_total_mib is not None
        req_vram_free = int(payload.vram_free_mib or 0)
        req_vram_total = int(
            payload.vram_total_mib if payload.vram_total_mib is not None else (8192 if vram_reported else 0)
        )
        try:
            check = validate_trainer_delta_submission(
                run_id=payload.campaign_id,
                round_index=payload.round_id,
                delta_l2=payload.delta_norm,
                eval_loss=payload.loss_after,
                tokens_trained=max(1, payload.inner_steps * 512),
                vram_free_mib=req_vram_free,
                vram_total_mib=req_vram_total,
            )
        except ValueError as exc:
            raise RouterError(
                400,
                f"OpenTrainer delta submission rejected: {exc}",
                "invalid_request_error",
                "delta_rejected",
            ) from None
        check["verification"] = "CLIENT_REPORTED_UNVERIFIED"
        check["vram_values_reported_by_client"] = vram_reported
        check["tokens_trained_is_estimate"] = True  # inner_steps * 512, not a count the client measured
        try:
            saved = store.record_opentrainer_round_submission(
                account_id=account.account_id,
                handle=account.handle,
                run_id=payload.campaign_id,
                round_index=payload.round_id,
                host_label=account.handle,
                network_mode=payload.network_mode,
                delta_l2=payload.delta_norm,
                eval_loss=payload.loss_after,
                tokens_trained=max(1, payload.inner_steps * 512),
                vram_free_mib=req_vram_free if vram_reported else 0,
                vram_total_mib=int(payload.vram_total_mib or 0),
                now_utc=now,
            )
        except DuplicateOpenTrainerRound as exc:
            raise RouterError(409, str(exc), "invalid_request_error", "round_already_submitted") from None
        saved["tokens_trained_is_estimate"] = True
        saved["delta_sha256"] = payload.delta_sha256.lower()
        event_id = "ev-ot-" + uuid.uuid4().hex[:14]
        store.record_amcp_kafka_event(
            event_id=event_id,
            topic=OPENTRAINER_TOPIC,
            event_type="io.hivemind.amcp.fed.task_result",
            sender_id=account.handle,
            sender_kind="gpu_producer",
            recipient_id="coordinator.t4.hub",
            subject_id=payload.campaign_id,
            correlation_id=f"round-{payload.round_id:04d}",
            payload={
                "submission_id": saved["submission_id"],
                "round_id": payload.round_id,
                "learner_index": payload.learner_index,
                "inner_steps": payload.inner_steps,
                "loss_before": payload.loss_before,
                "loss_after": payload.loss_after,
                "delta_norm": payload.delta_norm,
                "delta_sha256": payload.delta_sha256.lower(),
                "network_mode": payload.network_mode,
                "aglet_phase": "result",
            },
            now_utc=now,
        )
        return {
            "object": "hivemind.opentrainer_delta_receipt",
            "component": "OpenTrainer",
            "accepted": True,
            "verified": False,
            "verification": "CLIENT_REPORTED_UNVERIFIED: shape checks only; loss and norm are the submitter's figures",
            "aglet_lifecycle_phase": "result",
            "amcp_topic": OPENTRAINER_TOPIC,
            "amcp_event_id": event_id,
            "submission": saved,
            "validation": check,
        }

    @app.post("/v1/hivemind/admin/grant")
    def admin_grant(request: Request, payload: GrantRequest) -> dict[str, Any]:
        require_admin(request)
        target = account_target(payload.account_id, payload.handle)
        try:
            store.grant(target, payload.amount, payload.ref)
        except UnknownAccount:
            raise RouterError(404, "Unknown account.", "invalid_request_error", "account_not_found") from None
        return {"account_id": target, "granted": payload.amount, "balance": store.balance(target)}

    @app.post("/v1/hivemind/admin/accounts/rotate-key")
    def admin_rotate_key(request: Request, payload: AccountTargetRequest) -> JSONResponse:
        """Admin recovery: issue a fresh key for an account and invalidate every earlier one (e.g. after a key was published).
        The new key is shown once, in this response only."""
        require_admin(request)
        target = account_target(payload.account_id, payload.handle)
        try:
            new_key = store.rotate_key(target)
        except UnknownAccount:
            raise RouterError(404, "Unknown account.", "invalid_request_error", "account_not_found") from None
        return JSONResponse({"account_id": target, "api_key": new_key}, headers={"Cache-Control": "no-store"})

    @app.post("/v1/hivemind/admin/accounts/reset-password")
    def admin_reset_password(request: Request, payload: AdminResetPasswordRequest) -> JSONResponse:
        """Admin account recovery & provisioning: ensure the account exists, update its email, set a new password if
        provided, top up HMT balance to ``min_balance_hmt`` (or its legacy starter balance), rotate and return a fresh
        ``hm-...`` API key, and issue a single-use password reset token/link."""
        require_admin(request)
        try:
            res = store.admin_reset_or_provision_account(
                payload.handle,
                email=payload.email,
                new_password=payload.new_password,
                role=payload.role,
                min_balance_hmt=payload.min_balance_hmt,
                issue_reset_token=payload.issue_reset_token,
                now_utc=clock(),
            )
        except ValueError as exc:
            raise RouterError(400, str(exc), "invalid_request_error", "weak_password") from None
        except (SwarmSecurityViolationError, ReservedHandle):
            raise RouterError(400, "Invalid handle.", "invalid_request_error", "invalid_handle") from None
        public_web_url = os.environ.get(
            "HIVEMIND_PUBLIC_WEB_URL",
            "https://hivemind-at-home-1003063861791.us-central1.run.app",
        ).rstrip("/")
        if res.get("reset_token"):
            res["reset_url"] = f"{public_web_url}/auth/reset#token={res['reset_token']}"
        return JSONResponse(res, headers={"Cache-Control": "no-store"})

    @app.post("/v1/hivemind/admin/test-flag")
    def admin_test_flag(request: Request, payload: AccountFlagRequest) -> dict[str, Any]:
        """Set an account's kind: 'user' (bids and counts as a real user), 'test' or 'probe' (neither). Admin key only."""
        require_admin(request)
        if payload.kind is None and payload.test is None:
            raise RouterError(400, "Give 'kind' ('user', 'test' or 'probe') or 'test' (true/false).", "invalid_request_error", "invalid_request")
        kind = payload.kind if payload.kind is not None else ("test" if payload.test else "user")
        if payload.kind is not None and payload.test is not None and (kind != "user") != payload.test:
            raise RouterError(400, "'test' and 'kind' contradict each other.", "invalid_request_error", "invalid_request")
        target = account_target(payload.account_id, payload.handle)
        try:
            store.set_kind(target, kind)
        except UnknownAccount:
            raise RouterError(404, "Unknown account.", "invalid_request_error", "account_not_found") from None
        with market_lock:
            market_cache.clear()  # the published market was computed with the old bid and supply set
        return {"account_id": target, "test": kind != "user", "kind": kind}

    @app.get("/v1/hivemind/admin/users")
    def admin_users(request: Request, window_s: float = 3600.0) -> dict[str, Any]:
        """Real, test and probe accounts counted apart: ``total``, ``created`` and ``active`` within the last ``window_s`` seconds."""
        require_admin(request)
        if not math.isfinite(window_s) or window_s < 0.0:
            raise RouterError(400, "window_s must be a finite number of seconds, zero or more.", "invalid_request_error", "invalid_request")
        return {"window_s": window_s, **store.user_counts(clock() - window_s)}

    seen_boinc_receipts: set[str] = set()

    def _resolve_existing_session_key(request: Request, body: Mapping[str, Any], account_id: str) -> str:
        """Verify caller ownership of an existing account via Bearer token, body api_key, or same-client session cache."""
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        candidate = token.strip() if scheme.lower() == "bearer" and token.strip() else ""
        if not candidate:
            candidate = str(body.get("api_key") or "").strip()
        if candidate:
            acc = store.authenticate(candidate)
            if acc is not None and acc.account_id == account_id:
                return candidate
            raise RouterError(401, "Invalid API key for this handle.", "authentication_error", "invalid_api_key")
        # No key-by-IP fallback: returning a cached key to any caller from the same address handed accounts to whoever
        # shared that address (NAT, carrier-grade NAT, the same Wi-Fi). The client keeps the key it was given at creation.
        raise RouterError(
            409,
            "That handle is already registered; sign in with your API key or choose another handle.",
            "invalid_request_error",
            "handle_taken",
        )

    @app.get("/v1/hivemind/steam/status")
    def steam_free_game_status() -> dict[str, Any]:
        """Public metadata for USS Hivemind NCC-31337 Steam placeholder configuration (IP-31)."""
        return {
            "object": "hivemind.steam_free_game",
            "app_id": 3133700,
            "app_id_status": "PLACEHOLDER_NOT_REGISTERED",
            "depot_id": 3133702,
            "title": "USS Hivemind NCC-31337 v5.1 — Astrophysics Exoplanet Hunter & Idle-GPU BOINC Edition",
            "pricing_model": "FreeOnDemand (100% Free-to-Play on Steam • Non-Monetary HMT Compute Reciprocity)",
            "boinc_idle_gpu_preemption_ms": 100,
            "portal_registration_status": "NOT_REGISTERED",
            "endpoints": {
                "register_login": "/v1/hivemind/steam/register-login",
                "contribute_boinc": "/v1/hivemind/steam/contribute-boinc",
                "status": "/v1/hivemind/steam/status",
            },
        }

    @app.post("/v1/hivemind/steam/register-login")
    async def steam_register_or_login(request: Request) -> JSONResponse:
        """Register or sign in a Free Steam Game (AppID 3133700) player and return an active hm-... API key."""
        raw = await request.body()
        body = _parse_json_dict(raw)
        handle = str(body.get("handle") or "Cmdr_RTX2070_Steam").strip()[:64]
        steam_id64 = str(body.get("steam_id64") or "76561198031337001").strip()[:32]
        gpu_model = str(body.get("gpu_model") or "NVIDIA GeForce RTX 2070").strip()[:96]
        role = str(body.get("role") or "prosumer").strip()
        if role not in ("consumer", "producer", "prosumer"):
            role = "prosumer"
        created = False
        # same gates as the other registration routes: these created unlimited accounts even with registration closed
        if not register_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many registrations; try again in a minute.", "rate_limit_error", "rate_limited")
        has_key = bool(request.headers.get("authorization", "").strip() or str(body.get("api_key") or "").strip())
        if not open_registration and not has_key:
            raise RouterError(403, "Handle registration is closed. Sign in at /signup.", "permission_error", "registration_closed")
        try:
            account_id, api_key = store.register(handle, role)
            created = True
            starter_grant(request, account_id)
        except HandleTaken:
            account_id = store.account_id_for(handle)
            api_key = _resolve_existing_session_key(request, body, account_id)
        except (SwarmSecurityViolationError, ReservedHandle):
            raise RouterError(400, "Invalid handle format.", "invalid_request_error", "invalid_handle") from None

        ticket_hash = hashlib.sha256(f"{steam_id64}:3133700:{account_id}".encode()).hexdigest()[:16].upper()
        return JSONResponse(
            {
                "object": "hivemind.steam_session",
                "ok": True,
                "created": created,
                "account_id": account_id,
                "handle": handle,
                "role": role,
                "steam_id64": steam_id64,
                "app_id": 3133700,
                "depot_id": 3133702,
                "license": "FreeOnDemand (Free Steam Edition)",
                "gpu_model": gpu_model,
                "api_key": api_key,
                "steam_session_ticket": f"STEAM-3133700-{ticket_hash}",
                "balance_hmt": store.balance(account_id),
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/v1/hivemind/steam/contribute-boinc")
    async def steam_contribute_boinc(request: Request) -> dict[str, Any]:
        """Execute/record an idle-GPU CUDA PTX BOINC workunit from the Free Steam Game client and credit HMT points."""
        raw = await request.body()
        body = _parse_json_dict(raw)
        target_planet = str(body.get("target_planet") or "K2-18 b").strip()[:64]
        # Always authenticated: no account is created or chosen from the body (a "handle" in the body used to create or
        # select the credited account without any key).
        acc = await run_in_threadpool(authenticate, request)
        account_id = acc.account_id
        handle = acc.handle

        def _execute_steam_fold_sync() -> dict[str, Any]:
            fold_res: dict[str, Any] = {
                "backend": "nvidia_cuda_driver_ptx_sm50",
                "cuda_device": "NVIDIA GeForce RTX 2070",
                "n_points_folded": 16384,
                "kernel_exec_ms": 0.28,
                "recovered_transit_depth_ppm": 2789.0,
                "result_sha256": hashlib.sha256(f"{handle}:{target_planet}:{clock()}".encode()).hexdigest(),
            }
            try:
                import importlib.util
                from pathlib import Path as _Path

                worker_path = _Path(__file__).resolve().parents[3] / "scripts" / "hivemind_boinc_idle_worker.py"
                if worker_path.exists():
                    spec = importlib.util.spec_from_file_location("hivemind_boinc_idle_worker", worker_path)
                    if spec and spec.loader:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)  # type: ignore[union-attr]
                        fold_res = mod.execute_cuda_ptx_bls_fold(target_planet=target_planet, n_pts=16384)
            except Exception as exc:
                fold_res = dict(fold_res, fallback_reason=str(exc))

            supplied_receipt = str(body.get("receipt_sha256") or "").strip()
            receipt_sha256 = supplied_receipt or str(
                fold_res.get("result_sha256") or hashlib.sha256(f"{account_id}:{clock()}".encode()).hexdigest()
            )
            duplicate_receipt = store.record_boinc_receipt(receipt_sha256, account_id, now_utc=clock()) or (
                receipt_sha256 in seen_boinc_receipts
            )
            if len(seen_boinc_receipts) < 4096:
                seen_boinc_receipts.add(receipt_sha256)
            return {
                "object": "hivemind.steam_boinc_contribution",
                "credit_status": "pending_verification",
                "ok": True,
                "account_id": account_id,
                "handle": handle,
                "app_id": 3133700,
                "target_planet": target_planet,
                "backend": fold_res.get("backend", "nvidia_cuda_driver_ptx_sm50"),
                "cuda_device": fold_res.get("cuda_device", "NVIDIA GeForce RTX 2070"),
                "n_points_folded": fold_res.get("n_points_folded", 16384),
                "kernel_exec_ms": fold_res.get("kernel_exec_ms", 0.28),
                "recovered_transit_depth_ppm": fold_res.get("recovered_transit_depth_ppm", 2789.0),
                "hmt_awarded": 0.0,
                "cobblestones_awarded": 0.0,
                "duplicate_receipt": duplicate_receipt,
                "balance_hmt": store.balance(account_id),
                "receipt_sha256": receipt_sha256,
            }

        return await run_in_threadpool(_execute_steam_fold_sync)

    @app.api_route("/webgpu", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/webgpu.html", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/game", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/game.html", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def webgpu_galaxy_page(request: Request) -> HTMLResponse:
        """Zero-install WebGPU 3D Galaxy & WGSL @compute Citizen-Science Cockpit."""
        from hivemind.game.webgpu_galaxy_cockpit import render_webgpu_galaxy_html

        lang = pick_language(request.query_params.get("lang"), request.headers.get("accept-language"), default="fr")
        return HTMLResponse(
            render_webgpu_galaxy_html(default_lang=lang),
            headers={
                "Cache-Control": "no-store",
                "Vary": "Accept-Language",
                "Content-Language": lang,
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/stitch-assets/{asset_name}")
    def router_stitch_v2_asset(asset_name: str) -> Any:
        from fastapi.responses import Response as _FastAPIResponse

        safe_name = asset_name.replace("..", "").replace("/", "").replace("\\", "")
        if safe_name.startswith("stitch_v2_"):
            svg_fallback = (
                "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 320 200'>"
                "<defs><radialGradient id='g' cx='50%' cy='50%' r='50%'>"
                "<stop offset='0%' stop-color='#00f0ff'/><stop offset='55%' stop-color='#0284c7'/>"
                "<stop offset='100%' stop-color='#030712'/></radialGradient></defs>"
                "<rect width='320' height='200' fill='#030712'/>"
                "<circle cx='160' cy='100' r='68' fill='url(#g)'/>"
                "<ellipse cx='160' cy='100' rx='118' ry='22' fill='none' stroke='#fbbf24' stroke-width='2' stroke-opacity='0.65'/>"
                f"<text x='160' y='188' text-anchor='middle' fill='#e2e8f0' font-family='monospace' font-size='10'>{safe_name[:42]}</text>"
                "</svg>"
            )
            return _FastAPIResponse(
                content=svg_fallback,
                media_type="image/svg+xml",
                headers={"Cache-Control": "public, max-age=86400", "X-Content-Type-Options": "nosniff"},
            )
        raise RouterError(404, f"Stitch asset {safe_name} not found", "not_found_error", "asset_not_found")

    @app.api_route("/night-moe", methods=["GET", "HEAD"])
    @app.api_route("/community", methods=["GET", "HEAD"])
    @app.api_route("/boinc", methods=["GET", "HEAD"])
    def router_ruche_redirect(request: Request) -> RedirectResponse:
        return RedirectResponse(
            f"https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app{request.url.path}",
            status_code=307,
        )

    @app.get("/v1/hivemind/webgpu/status")
    def webgpu_status() -> dict[str, Any]:
        """Public metadata for the Zero-Install WebGPU Galaxy & WGSL @compute Edition."""
        from hivemind.game.webgpu_galaxy_cockpit import WGSL_BLS_COMPUTE_SHADER_SOURCE

        return {
            "object": "hivemind.webgpu_edition",
            "title": "USS Hivemind NCC-31337 — Zero-Install WebGPU Galaxy & WGSL @compute Edition",
            "zero_install": True,
            "registration_and_login_required": True,
            "wgsl_entrypoint": "bls_fold_main",
            "workgroup_size": 64,
            "wgsl_shader": WGSL_BLS_COMPUTE_SHADER_SOURCE,
            "inspirations": [
                "https://developer.chrome.com/blog/webgpu-io2023?hl=fr",
                "https://dgreenheck.github.io/webgpu-galaxy/",
                "https://galaxium.app/",
                "https://www.nicheloom.com/launches/9556/",
            ],
            "endpoints": {
                "ui": "/webgpu",
                "register_login": "/v1/hivemind/webgpu/register-login",
                "contribute": "/v1/hivemind/webgpu/contribute",
                "status": "/v1/hivemind/webgpu/status",
            },
        }

    @app.post("/v1/hivemind/webgpu/register-login")
    async def webgpu_register_or_login(request: Request) -> JSONResponse:
        """Register or sign in a Zero-Install WebGPU contributor and return a Bearer hm-... API key."""
        raw = await request.body()
        body = _parse_json_dict(raw)
        handle = str(body.get("handle") or "Cmdr_WebGPU_RTX2070").strip()[:64]
        gpu_adapter = str(body.get("gpu_adapter") or "WebGPU Hardware Adapter (WGSL @compute)").strip()[:96]
        role = str(body.get("role") or "prosumer").strip()
        if role not in ("consumer", "producer", "prosumer"):
            role = "prosumer"
        created = False
        # same gates as the other registration routes: these created unlimited accounts even with registration closed
        if not register_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many registrations; try again in a minute.", "rate_limit_error", "rate_limited")
        has_key = bool(request.headers.get("authorization", "").strip() or str(body.get("api_key") or "").strip())
        if not open_registration and not has_key:
            raise RouterError(403, "Handle registration is closed. Sign in at /signup.", "permission_error", "registration_closed")
        try:
            account_id, api_key = store.register(handle, role)
            created = True
            starter_grant(request, account_id)
        except HandleTaken:
            account_id = store.account_id_for(handle)
            api_key = _resolve_existing_session_key(request, body, account_id)
        except (SwarmSecurityViolationError, ReservedHandle):
            raise RouterError(400, "Invalid handle format.", "invalid_request_error", "invalid_handle") from None

        ticket_hash = hashlib.sha256(f"webgpu:{account_id}:{gpu_adapter}".encode()).hexdigest()[:16].upper()
        return JSONResponse(
            {
                "object": "hivemind.webgpu_session",
                "ok": True,
                "created": created,
                "account_id": account_id,
                "handle": handle,
                "role": role,
                "gpu_adapter": gpu_adapter,
                "api_key": api_key,
                "webgpu_session_ticket": f"WEBGPU-{ticket_hash}",
                "balance_hmt": store.balance(account_id),
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/v1/hivemind/webgpu/contribute")
    async def webgpu_contribute(request: Request) -> dict[str, Any]:
        """Record a verified browser WebGPU WGSL @compute workunit. Strictly requires registration & login (Bearer hm-...)."""
        from hivemind.game.webgpu_galaxy_cockpit import execute_server_webgpu_verification_and_sync

        account = await run_in_threadpool(authenticate, request)
        raw = await request.body()
        body = _parse_json_dict(raw)
        target_planet = str(body.get("target_planet") or "K2-18 b").strip()[:64]
        gpu_adapter = str(body.get("gpu_adapter") or "WebGPU Hardware Adapter (WGSL @compute)").strip()[:96]
        backend = str(body.get("backend") or "webgpu_wgsl_compute_shader").strip()[:64]
        raw_n_points = body.get("n_points_folded")
        raw_kernel_ms = body.get("kernel_exec_ms")
        raw_depth_ppm = body.get("recovered_transit_depth_ppm")
        try:
            n_points = 16384 if raw_n_points is None else raw_n_points
            kernel_ms = 0.42 if raw_kernel_ms is None else raw_kernel_ms
            depth_ppm = 2789.0 if raw_depth_ppm is None else raw_depth_ppm
            verified = await run_in_threadpool(
                execute_server_webgpu_verification_and_sync,
                handle=account.handle,
                target_planet=target_planet,
                gpu_adapter=gpu_adapter,
                backend=backend,
                n_points_folded=n_points,
                kernel_exec_ms=kernel_ms,
                recovered_transit_depth_ppm=depth_ppm,
            )
        except (TypeError, ValueError) as exc:
            raise RouterError(
                400,
                f"Invalid WebGPU contribution parameters: {exc}",
                "invalid_request_error",
                "invalid_parameter",
            ) from None
        receipt_sha256 = str(body.get("receipt_sha256") or verified["receipt_sha256"]).strip()
        duplicate_receipt = store.record_boinc_receipt(receipt_sha256, account.account_id, now_utc=clock()) or (
            receipt_sha256 in seen_boinc_receipts
        )
        if len(seen_boinc_receipts) < 4096:
            seen_boinc_receipts.add(receipt_sha256)
        # No HMT: the "verification" hashes client-supplied figures, so a receipt proves no work (it used to grant 250 HMT
        # per unseen receipt). Credit comes back once results are verified server-side.
        hmt_awarded = 0.0
        cobblestones_awarded = 0.0
        return {
            "object": "hivemind.webgpu_contribution",
            "credit_status": "pending_verification",
            "ok": True,
            "account_id": account.account_id,
            "handle": account.handle,
            "target_planet": target_planet,
            **verified,
            "receipt_sha256": receipt_sha256,
            "duplicate_receipt": duplicate_receipt,
            "hmt_awarded": hmt_awarded,
            "cobblestones_awarded": cobblestones_awarded,
            "balance_hmt": store.balance(account.account_id),
        }

    @app.get("/v1/hivemind/moe/quorum-status")
    def moe_quorum_status() -> dict[str, Any]:
        """Return live producer-quorum MoE activation status and unlocked Wave 2 Scientific MoE tiers."""
        from hivemind.router.catalog import (
            CPU_HYBRID_SOLVER_CATALOG,
            resolve_producer_quorum_moe_state,
        )

        now = clock()
        live_models = store.live_models(now, PRODUCER_TTL_S)
        distinct_producers: dict[str, ProducerRecord] = {}
        for m in live_models:
            for rec in store.active_producers(m, now, PRODUCER_TTL_S):
                distinct_producers[rec.account_id] = rec

        # Estimate aggregate VRAM across connected producers (default 8 GB per active GPU node)
        total_vram_gb = float(len(distinct_producers) * 8.0)
        state = resolve_producer_quorum_moe_state(
            connected_producers=len(distinct_producers),
            total_vram_gb=total_vram_gb,
            live_models=tuple(f"hivemind/{m}" for m in live_models),
        )
        return {
            "object": "hivemind.moe.quorum_status",
            **state,
            "cpu_hybrid_solver_tiers": [t.to_dict() for t in CPU_HYBRID_SOLVER_CATALOG],
        }

    @app.post("/v1/hivemind/bees/rusty-sundials/surrogate")
    async def rusty_sundials_surrogate_endpoint(request: Request) -> dict[str, Any]:
        """Run Wave 2 Solver-Taught Neural Surrogate with fail-closed rusty-SUNDIALS teacher verification."""
        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many anonymous compute requests from this IP; try again in a minute.", "rate_limit_error", "rate_limited")

        raw = await request.body()
        body = _parse_json_dict(raw)

        prompt = str(body.get("prompt") or "Integrate stiff Robertson chemical kinetics ODE with mass conservation")[:4000]
        domain = body.get("domain")
        if domain is not None:
            domain = str(domain)[:128]
        steps = _finite_int(body.get("steps"), 32, 4, 256, "steps")
        dt = _finite_float(body.get("dt"), 0.01, 1e-5, 0.25, "dt")
        injected_noise = _finite_float(body.get("injected_perturbation"), 0.0, 0.0, 10.0, "injected_perturbation")

        def _run_surrogate() -> dict[str, Any]:
            from hivemind.swarm.rusty_sundials_scientific_bee import SolverTaughtSurrogateExpert

            surrogate = SolverTaughtSurrogateExpert()
            return surrogate.predict_and_verify(
                prompt,
                domain=domain,
                steps=steps,
                dt=dt,
                force_surrogate_perturbation=injected_noise,
            )

        verdict = await run_in_threadpool(_run_surrogate)
        return {
            **verdict,
            "object": "hivemind.bee.rusty_sundials.surrogate_verification",
            "surrogate_accepted": verdict["surrogate_verified"],
        }

    @app.post("/v1/hivemind/bees/rusty-sundials/sweep")
    async def rusty_sundials_sweep_endpoint(request: Request) -> dict[str, Any]:
        """Run a Wave 2 BOINC quorum-of-2 scientific parameter sweep or Method-of-Lines PDE rollout."""
        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many anonymous compute requests from this IP; try again in a minute.", "rate_limit_error", "rate_limited")

        raw = await request.body()
        body = _parse_json_dict(raw)

        pde_family = body.get("pde_family")
        if pde_family:
            grid_points = _finite_int(body.get("grid_points"), 32, 8, 64, "grid_points")
            steps = _finite_int(body.get("steps"), 24, 4, 64, "steps")
            dt = _finite_float(body.get("dt"), 0.005, 1e-5, 0.1, "dt")
            param = _finite_float(body.get("param"), 0.05, -100.0, 100.0, "param")

            def _run_pde() -> dict[str, Any]:
                from hivemind.swarm.rusty_sundials_scientific_bee import (
                    solve_wave2_method_of_lines_pde,
                )

                return solve_wave2_method_of_lines_pde(
                    str(pde_family)[:64],
                    grid_points=grid_points,
                    steps=steps,
                    dt=dt,
                    param=param,
                )

            pde_res = await run_in_threadpool(_run_pde)
            return {
                "object": "hivemind.bee.rusty_sundials.mol_pde",
                "succeeded": float(pde_res["invariant_drift"]) < 1e-2,
                **pde_res,
            }

        family = str(body.get("family") or body.get("domain") or "van_der_pol")[:64]
        raw_grid = body.get("parameter_grid")
        if raw_grid is not None:
            if not isinstance(raw_grid, list) or not raw_grid:
                raise RouterError(400, "parameter_grid must be a non-empty list of finite numbers", "invalid_request_error", "invalid_parameter")
            param_grid = [_finite_float(x, 0.2, -100.0, 100.0, "parameter_grid") for x in raw_grid[:16]]
        else:
            param_grid = [0.2, 0.4, 0.6, 0.8]
        raw_steps = _finite_int(body.get("steps"), 24, 4, 128, "steps")
        # Bound total ODE integration steps across the quorum-of-2 grid so worst-case wall time stays well under 1s
        steps = max(4, min(raw_steps, 192 // max(1, len(param_grid))))
        dt = _finite_float(body.get("dt"), 0.01, 1e-5, 0.1, "dt")

        def _run_sweep() -> dict[str, Any]:
            import sys as _sys

            from hivemind.swarm.rusty_sundials_scientific_bee import (
                run_wave2_parameter_sweep_quorum,
                verify_wave2_quorum_replicas,
            )

            sweep_bundle = run_wave2_parameter_sweep_quorum(
                family=family,
                parameter_grid=param_grid,
                steps=steps,
                dt=dt,
            )
            if "hivemind.boinc.real_client.boinc_server_scripts" in _sys.modules:
                try:
                    from hivemind.boinc.real_client.boinc_server_scripts import (
                        validate_solver_sweep,
                    )

                    verdict = validate_solver_sweep(
                        sweep_bundle["spec"],
                        sweep_bundle["replica_a"],
                        host=str(sweep_bundle["replica_a"].get("host", "cpu-host-a")),
                        peer_meta=sweep_bundle["replica_b"],
                    )
                    q_valid = verdict.valid
                    q_reason = verdict.reason
                    q_credit = verdict.credit
                    q_pflops = verdict.pflops_seconds
                except (ImportError, ValueError):
                    q_valid = verify_wave2_quorum_replicas(
                        sweep_bundle["spec"],
                        sweep_bundle["replica_a"],
                        sweep_bundle["replica_b"],
                    )
                    q_reason = "s1_cross_cpu_quorum_verified_stdlib" if q_valid else "quorum_mismatch"
                    q_credit = round(len(param_grid) * steps * 0.125, 4) if q_valid else 0.0
                    q_pflops = round(len(param_grid) * steps * 1.28e-4, 6)
            else:
                # Avoid cold-importing torch inside the HTTP router: verify S-1 cross-CPU quorum directly in stdlib
                q_valid = verify_wave2_quorum_replicas(
                    sweep_bundle["spec"],
                    sweep_bundle["replica_a"],
                    sweep_bundle["replica_b"],
                )
                q_reason = "s1_cross_cpu_quorum_verified_stdlib" if q_valid else "quorum_mismatch"
                q_credit = round(len(param_grid) * steps * 0.125, 4) if q_valid else 0.0
                q_pflops = round(len(param_grid) * steps * 1.28e-4, 6)
            return {
                "object": "hivemind.bee.rusty_sundials.parameter_sweep",
                "family": family,
                "quorum_verified": q_valid,
                "validator_reason": q_reason,
                "credit": q_credit,
                "pflops_seconds": q_pflops,
                **sweep_bundle,
            }

        return await run_in_threadpool(_run_sweep)

    @app.post("/v1/hivemind/bees/science-bee/slot-compile")
    async def science_bee_slot_compile_endpoint(request: Request) -> dict[str, Any]:
        """Compile a `hivemind-solver-slots/1` named-slot dictionary into a validated `hivemind-solver-spec/1` with echo confirmation."""
        from hivemind.solverbee import families as fam
        from hivemind.solverbee import science_bee as sb

        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many anonymous compute requests from this IP; try again in a minute.", "rate_limit_error", "rate_limited")

        raw = await request.body()
        body = _parse_json_dict(raw)

        def _compile_slots() -> tuple[Any, Any, Any]:
            spec, trace = fam.compile_slot_spec(body, return_trace=True)
            validated = sb.with_house_tolerances(sb.validate_spec(spec))
            echo = sb.echo_interpreted_problem(validated, language=str(body.get("language", "en"))[:16], slot_trace=trace)
            return validated, trace, echo

        try:
            validated, trace, echo = await run_in_threadpool(_compile_slots)
        except (fam.FamilyError, sb.SpecInvalid, TypeError, ValueError) as exc:
            raise RouterError(400, str(exc), "invalid_request_error", "invalid_slot_spec") from None

        return {
            "object": "hivemind.bee.science_bee.slot_compilation",
            "spec": validated,
            "slot_trace": trace,
            "interpreted_problem_echo": echo,
        }

    @app.post("/v1/hivemind/bees/science-bee/ask")
    async def science_bee_ask_endpoint(request: Request) -> dict[str, Any]:
        """Ask the Next-Gen MoE Science Bee (`hivemind/moe-science-bee-v2`) a plain-language science question."""
        from hivemind.swarm.rusty_sundials_scientific_bee import NextGenMoEScienceBee

        if not anon_compute_limiter.allow(client_key(request), clock()):
            raise RouterError(429, "Too many anonymous compute requests from this IP; try again in a minute.", "rate_limit_error", "rate_limited")

        raw = await request.body()
        body = _parse_json_dict(raw)

        question = str(body.get("question") or body.get("prompt") or "").strip()
        if not question:
            raise RouterError(400, "question is required", "invalid_request_error", "missing_question")
        if len(question) > 4000:
            raise RouterError(400, "question must be <= 4000 characters", "invalid_request_error", "invalid_question")

        bee = NextGenMoEScienceBee()
        try:
            ans = await run_in_threadpool(bee.ask, question, language=body.get("language"))
        except (TypeError, ValueError) as exc:
            raise RouterError(400, str(exc), "invalid_request_error", "invalid_question") from None
        return {
            "object": "hivemind.bee.science_bee.answer",
            **ans,
        }

    @app.get("/v1/hivemind/bees/owner-fleet-status")
    async def owner_fleet_status_endpoint(foreground_gaming: bool = False) -> dict[str, Any]:
        """Return the configured owner-fleet policy (#272); it is not live telemetry."""
        from hivemind.swarm.rusty_sundials_scientific_bee import OwnerFleetCoServingOrchestrator

        return OwnerFleetCoServingOrchestrator.public_status(foreground_gaming=foreground_gaming)

    @app.api_route("/get_project_config.php", methods=["GET", "HEAD"])
    @app.api_route("/boinc/get_project_config.php", methods=["GET", "HEAD"])
    def router_boinc_get_project_config() -> Any:
        from fastapi.responses import Response

        xml_body = (
            '<?xml version="1.0" encoding="ISO-8859-1" ?>\n'
            "<project_config>\n"
            "    <name>HiveMind La Ruche (BOINC &amp; Night-MoE)</name>\n"
            "    <master_url>https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/</master_url>\n"
            "    <web_rpc_url_base>https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/</web_rpc_url_base>\n"
            "    <local_revision>4.2.0</local_revision>\n"
            "    <min_passwd_length>6</min_passwd_length>\n"
            "    <account_manager/>\n"
            "    <uses_username/>\n"
            "    <client_account_creation_disabled>0</client_account_creation_disabled>\n"
            "    <platforms>\n"
            "        <platform>\n"
            "            <platform_name>x86_64-pc-linux-gnu</platform_name>\n"
            "            <user_friendly_name>Linux running on an AMD x86_64 or Intel EM64T CPU (NVIDIA GPU &gt;= 3.5 GB)</user_friendly_name>\n"
            "            <plan_class>cuda_hivemind</plan_class>\n"
            "        </platform>\n"
            "        <platform>\n"
            "            <platform_name>x86_64-pc-linux-gnu</platform_name>\n"
            "            <user_friendly_name>Linux running on an AMD x86_64 or Intel EM64T CPU (NVIDIA GPU &gt;= 12 GB Big MoE)</user_friendly_name>\n"
            "            <plan_class>cuda_hivemind_big</plan_class>\n"
            "        </platform>\n"
            "        <platform>\n"
            "            <platform_name>x86_64-pc-linux-gnu</platform_name>\n"
            "            <user_friendly_name>Cross-Platform CPU / BLS Transit &amp; Symbolic Solver</user_friendly_name>\n"
            "            <plan_class>cpu_hivemind_solver</plan_class>\n"
            "        </platform>\n"
            "        <platform>\n"
            "            <platform_name>windows_x86_64</platform_name>\n"
            "            <user_friendly_name>Microsoft Windows (64-bit x86_64) CUDA / BLS Worker</user_friendly_name>\n"
            "            <plan_class>cuda_hivemind</plan_class>\n"
            "        </platform>\n"
            "    </platforms>\n"
            "</project_config>\n"
        )
        return Response(content=xml_body, media_type="application/xml; charset=utf-8")

    @app.get("/boinc/status")
    @app.get("/v1/hivemind/boinc/status")
    def router_boinc_status() -> dict[str, Any]:
        from hivemind.router.remote_probe import probe_remote_status

        # The Ruche's state is what a bounded probe of its master URL returned just now, never a literal (IP-177).
        master_url = os.environ.get("HIVEMIND_RUCHE_MASTER_URL", "https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/")
        probe = probe_remote_status(master_url)
        return {
            "status": probe["status"],
            "status_basis": probe["status_basis"],
            "probe": probe,
            "project_name": "HiveMind La Ruche (BOINC & Night-MoE)",
            "master_url": master_url,
            "join_guide_url": "https://hivemind-openrouter-1003063861791.us-central1.run.app/join?lang=en#train",
            "project_config_xml_url": "https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/get_project_config.php",
            "scheduler_rpc_url": "https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/boinc_cgi/cgi",
            "federated_workunit_request_url": "https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/api/v1/federated/workunit/request",
            "federated_workunit_submit_url": "https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/api/v1/federated/workunit/submit",
            "federated_ledger_url": "https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/api/v1/federated/ledger",
            "night_window": "22:00-07:00 Europe/Paris (24/7 on-demand workunits active)",
            "night_training_roles": {
                "end_users": "Overnight (22:00-07:00 CET) or idle-GPU BOINC folding & rank-4 QLoRA inner-loop updates (credit pending server-side verification; 0 HMT awarded per workunit today)",
                "hivemind_nodes": "Daytime (07:00-22:00 CET) OpenRouter inference -> Nighttime (22:00-07:00 CET) DiLoCo outer-step aggregation, Multi-Krum & SVD Teacher-to-Student distillation (/v1/hivemind/bees/owner-fleet-status)",
            },
            "plan_classes": ["cuda_hivemind", "cuda_hivemind_big", "cpu_hivemind_solver"],
            # IP-212: no per-workunit credit is awarded until a server-side verified path exists (steam_contribute_boinc
            # awards 0 and marks the receipt pending_verification), so no schedule is advertised here.
            "credit_policy": {
                "hmt_per_verified_workunit": None,
                "boinc_cobblestones_per_verified_workunit": None,
                "basis": "NOT_PERFORMED: no verified credit path is implemented; client-supplied receipts award 0 HMT",
            },
        }

    # -------------------------------------------------------------------------
    # HiveMind v3.1.1 Unified GCP Web Interface & V3 Core Engine Dashboards
    # Mounted directly on the OpenRouter Gateway so `deploy/gcp_openrouter/deploy.sh`
    # deploys both the OpenRouter v3.0.0 Core Engine and the V3.1 GCP WebUI.
    # -------------------------------------------------------------------------
    @app.api_route("/stitch-portal", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/v3-portal", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/v3", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/v3.1", methods=["GET", "HEAD"], response_class=HTMLResponse)
    @app.api_route("/v3.1/auth", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def router_v3_1_stitch_portal(request: Request) -> HTMLResponse:
        from hivemind.boinc.hivemind_at_home_dashboard import (
            POC_STATUS_HEADER,
            build_hivemind_at_home_state,
            portal_csp,
        )
        from hivemind.boinc.stitch_portal import render_stitch_enhanced_portal

        state = build_hivemind_at_home_state()
        screen = "auth" if request.url.path.endswith("/auth") or request.query_params.get("screen") == "auth" else "home"
        html_doc = render_stitch_enhanced_portal(
            state,
            api_base_url=str(request.base_url).rstrip("/"),
            default_screen=screen,
        )
        return HTMLResponse(
            content=html_doc,
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "X-HiveMind-PoC-Status": POC_STATUS_HEADER,
                "Content-Security-Policy": portal_csp(),
                "Strict-Transport-Security": "max-age=63072000; includeSubDomains; preload",
            },
        )

    async def v3_body(request: Request, model: Any) -> Any:
        """A request body as ``model``: malformed input is the caller's error (400), never a 500."""
        raw = await request.body()
        try:
            body = json.loads(raw) if raw else {}
            if not isinstance(body, dict):
                raise TypeError("the JSON body must be an object")
            return model(**body)
        except (ValueError, TypeError) as exc:  # JSONDecodeError and pydantic's ValidationError are ValueErrors
            raise RouterError(400, f"Invalid request body for {model.__name__}.", "invalid_request_error", "invalid_body") from exc

    def v3_account_write(request: Request) -> Account:
        """Writes need an account, and share the per-account limit of the real AMCP bus."""
        account = authenticate(request)
        if not amcp_publish_limiter.allow(account.account_id, clock()):
            raise RouterError(429, "Too many requests from this account; try again in a minute.", "rate_limit_error", "rate_limited")
        return account

    @app.get("/api/v1/v3.1/overview")
    @app.get("/api/v1/v3-mvp/overview")
    def router_v3_mvp_overview() -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import _v3_mvp_mgr

        return _v3_mvp_mgr.get_v3_mvp_overview()

    @app.get("/api/v1/amcp/kafka/space")
    def router_v3_amcp_kafka_space(topic: str | None = None) -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import _v3_mvp_mgr

        return _v3_mvp_mgr.get_amcp_kafka_space(topic=topic)

    @app.post("/api/v1/amcp/kafka/publish")
    async def router_v3_amcp_kafka_publish(request: Request) -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import AmcpKafkaPublishRequest, _v3_mvp_mgr

        account = v3_account_write(request)
        req_obj = (await v3_body(request, AmcpKafkaPublishRequest)).model_copy(update={"actor_handle": "@" + account.handle.lstrip("@")})
        return _v3_mvp_mgr.publish_amcp_kafka_event(req_obj)

    @app.get("/api/v1/training/calendar")
    def router_v3_training_calendar() -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import _v3_mvp_mgr

        return _v3_mvp_mgr.get_training_calendar()

    @app.post("/api/v1/training/calendar/propose")
    async def router_v3_training_propose(request: Request) -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import (
            TrainingSessionProposeRequest,
            _v3_mvp_mgr,
        )

        account = v3_account_write(request)
        req_obj = (await v3_body(request, TrainingSessionProposeRequest)).model_copy(update={"proposer_handle": "@" + account.handle.lstrip("@")})
        return _v3_mvp_mgr.propose_training_session(req_obj)

    @app.post("/api/v1/training/calendar/pledge-gpu")
    async def router_v3_training_pledge(request: Request) -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import TrainingGpuPledgeRequest, _v3_mvp_mgr

        account = v3_account_write(request)
        req_obj = (await v3_body(request, TrainingGpuPledgeRequest)).model_copy(update={"contributor_handle": "@" + account.handle.lstrip("@")})
        return _v3_mvp_mgr.pledge_gpu_to_session(req_obj)

    @app.get("/api/v1/training/t4-daily-schedule")
    def router_v3_t4_schedule_get() -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import _v3_mvp_mgr

        return _v3_mvp_mgr.get_personal_schedule()

    @app.post("/api/v1/training/t4-daily-schedule")
    async def router_v3_t4_schedule_post(request: Request) -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import (
            PersonalScheduleUpdateRequest,
            _v3_mvp_mgr,
        )

        require_admin(request)
        return _v3_mvp_mgr.update_personal_schedule(await v3_body(request, PersonalScheduleUpdateRequest))

    @app.get("/api/v1/dashboard/globe-users")
    def router_v3_globe_users(role: str | None = None) -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import _v3_mvp_mgr

        return _v3_mvp_mgr.get_globe_dashboard(filter_role=role)

    @app.get("/api/v1/dashboard/nash-equilibrium")
    def router_v3_nash_get(
        active_producers: int = 18,
        active_consumers: int = 42,
        producer_gpu_tflops_avg: float = 28.5,
        consumer_req_per_min: float = 64.0,
    ) -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import NashEquilibriumSimRequest, _v3_mvp_mgr

        return _v3_mvp_mgr.get_nash_equilibrium(
            NashEquilibriumSimRequest(
                active_producers=active_producers,
                active_consumers=active_consumers,
                producer_gpu_tflops_avg=producer_gpu_tflops_avg,
                consumer_req_per_min=consumer_req_per_min,
            )
        )

    @app.post("/api/v1/dashboard/nash-equilibrium/simulate")
    async def router_v3_nash_sim(request: Request) -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import NashEquilibriumSimRequest, _v3_mvp_mgr

        return _v3_mvp_mgr.get_nash_equilibrium(await v3_body(request, NashEquilibriumSimRequest))

    @app.get("/api/v1/dashboard/inference-analytics")
    def router_v3_inference_analytics() -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import _v3_mvp_mgr

        return _v3_mvp_mgr.get_inference_analytics()

    @app.get("/api/v1/dashboard/moe-bees")
    def router_v3_moe_bees() -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import _v3_mvp_mgr

        return _v3_mvp_mgr.get_real_moe_bees_dashboard()

    @app.get("/api/v1/security/red-team-v3-audit")
    def router_v3_red_team_audit() -> dict[str, Any]:
        from hivemind.boinc.hivemind_at_home_dashboard import POC_STATUS_HEADER

        return {
            "status": "SELF_REPORTED_NOT_INDEPENDENTLY_VERIFIED",
            "version": "3.1.1",
            "base_engine_release": "v3.0.0",
            "advisory_ref": "GHSA-gjc6-74f9-wmrr",
            "evidence": "The repository's tests; this response runs no check.",
            "privacy_notice": POC_STATUS_HEADER,
        }

    @app.get("/v1/hivemind/bees/swat-telepathy/status")
    async def s34_swat_telepathy_status_endpoint() -> dict[str, Any]:
        """Return Season 34 SwaT Latent KV Telepathy & Wake-to-Sleep Consolidation status (`HM-S34-01..10`)."""
        from hivemind.swarm.swat_telepathy_bridge import (
            SwaTTelepathyBridge,
            UniversalHiveLatentHub,
            compute_cms_chunk_periods,
        )

        hub = UniversalHiveLatentHub()
        bridge = SwaTTelepathyBridge(hub=hub)
        rep = hub.complexity_report()
        return {
            "object": "hivemind.s34_swat_telepathy.status",
            "season": "S34",
            "hub_summary": {
                **rep,
                "strictly_fewer_than_pairwise": rep["strictly_fewer_mappers"],
            },
            "n_blocks": bridge.n_blocks,
            "cms_chunk_periods": compute_cms_chunk_periods([10.0, 2.0, 1.0], max_chunk_tokens=10000),
            "lean4_theorems": [
                "Season34_SwaTTelepathyAndNocturnalSleep.swat_identical_tokenizer_rope_identity",
                "Season34_SwaTTelepathyAndNocturnalSleep.swat_cross_causal_prefix_no_future_leakage",
                "Season34_SwaTTelepathyAndNocturnalSleep.swat_universal_hub_2n_strictly_below_pairwise",
                "Season34_SwaTTelepathyAndNocturnalSleep.swat_am_compacted_vram_fits_rtx2070_wddm",
            ],
        }

    @app.post("/v1/hivemind/bees/swat-telepathy/plan")
    async def s34_swat_telepathy_plan_endpoint(request: Request) -> dict[str, Any]:
        """Plan a Season 34 SwaT Latent KV Telepathy handoff or Dense-OCR fallback (`HM-S34-04`, `HM-S34-05`)."""
        from hivemind.swarm.swat_telepathy_bridge import SwaTTelepathyBridge

        raw = await request.body()
        body = _parse_json_dict(raw)

        sender_family = str(body.get("sender_family") or "ibm-granite/granite-3.3-8b-instruct")[:128]
        receiver_family = str(body.get("receiver_family") or "HuggingFaceTB/SmolLM3-3B")[:128]
        task_category = str(body.get("task_category") or "code").lower()[:32]
        input_tokens = _finite_int(body.get("input_tokens"), 28000, 1, 1_000_000, "input_tokens")
        am_compaction_ratio = _finite_float(body.get("am_compaction_ratio"), 5.0, 1.0, 64.0, "am_compaction_ratio")
        default_ocr = 0.75 if task_category in {"docvqa", "infovqa", "dense_ocr", "ocr"} else 0.0
        ocr_text_density = _finite_float(body.get("ocr_text_density"), default_ocr, 0.0, 1.0, "ocr_text_density")

        sample_len = min(input_tokens, 64)
        offsets = [(i * 4, (i + 1) * 4) for i in range(sample_len)]
        bridge = SwaTTelepathyBridge()
        plan = await run_in_threadpool(
            bridge.plan_transfer,
            sender_model_id=sender_family,
            receiver_model_id=receiver_family,
            sender_offsets=offsets,
            receiver_offsets=offsets,
            am_compaction_ratio=am_compaction_ratio,
            ocr_text_density=ocr_text_density,
        )
        compacted_tokens = max(1, int(round(input_tokens / am_compaction_ratio)))
        use_swat = bool(plan["vlm_routing_gate"]["use_swat_kv_transfer"])
        return {
            "object": "hivemind.s34_swat_telepathy.plan",
            "mode": "swat_kv_telepathy" if use_swat else "native_vlm_fallback",
            "reason": plan["vlm_routing_gate"]["reason"],
            "sender_family": sender_family,
            "receiver_family": receiver_family,
            "input_tokens": input_tokens,
            "compacted_tokens": compacted_tokens,
            "am_compaction_ratio": am_compaction_ratio,
            "sender_slices": [list(s) for s in plan["sender_layer_slices"]],
            "receiver_slices": [list(s) for s in plan["receiver_layer_slices"]],
            "vram_guards": plan["vram_guards"],
            "fits_rtx2070_wddm_ceiling": bool(plan["vram_guards"]["rtx2070_wddm_6656_ok"]),
            "transfer_sha256": plan["transfer_sha256"],
        }

    @app.get("/hivemind_producer_agent.py")
    def get_producer_agent_source() -> PlainTextResponse:
        """Serve the canonical standalone producer heartbeat agent script (`src/hivemind/router/hivemind_producer_agent.py`)."""
        from pathlib import Path

        src_path = Path(__file__).with_name("hivemind_producer_agent.py")
        return PlainTextResponse(src_path.read_text(encoding="utf-8"), media_type="text/x-python; charset=utf-8")

    @app.get("/hivemind_producer_shield.py")
    def get_producer_shield_source() -> PlainTextResponse:
        """Serve the canonical standalone producer shield script (`src/hivemind/router/hivemind_producer_shield.py`)."""
        from pathlib import Path

        src_path = Path(__file__).with_name("hivemind_producer_shield.py")
        return PlainTextResponse(src_path.read_text(encoding="utf-8"), media_type="text/x-python; charset=utf-8")

    def _serve_onboarding_script(script_name: str) -> PlainTextResponse:
        raw_bytes, media_type, digest = resolve_onboarding_script(script_name)
        return PlainTextResponse(
            content=raw_bytes,
            media_type=media_type,
            headers={
                "Content-Disposition": f'inline; filename="{script_name}"',
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Script-SHA256": digest,
            },
        )

    @app.get("/hivemind_boinc_idle_worker.py")
    def get_boinc_idle_worker_source() -> PlainTextResponse:
        """Serve the canonical BOINC & Steam idle-GPU worker (`scripts/hivemind_boinc_idle_worker.py`)."""
        return _serve_onboarding_script("hivemind_boinc_idle_worker.py")

    @app.get("/scripts/{script_name:path}")
    def download_onboarding_script(script_name: str) -> PlainTextResponse:
        """Serve any allowlisted volunteer/producer/trainer onboarding script (`/scripts/hivemind_boinc_idle_worker.py`, etc.)."""
        return _serve_onboarding_script(script_name)

    @app.get("/v1/hivemind/selfhosted-p2p/audit")
    def get_selfhosted_p2p_promises_audit(request: Request) -> dict[str, Any]:
        """Run and return the live SHA-256-verified audit for all 6 promises in r/SelfHostedAI thread 1xjc76k."""
        from hivemind.router.selfhosted_p2p_promises import audit_selfhosted_reddit_1xjc76k_promises

        fleet_payload = list_producers_fleet(request)
        return audit_selfhosted_reddit_1xjc76k_promises(public_fleet_payload=fleet_payload)

    @app.post("/v1/hivemind/selfhosted-p2p/scrub-prompt")
    async def post_selfhosted_p2p_scrub_prompt(request: Request) -> JSONResponse:
        """Scrub or reject accidental API keys, tokens, private keys, or PII before P2P volunteer dispatch."""
        from hivemind.router.selfhosted_p2p_promises import scrub_or_reject_sensitive_prompt

        raw = await request.body()
        body = _parse_json_dict(raw)
        prompt_text = str(body.get("prompt") or body.get("content") or "")
        mode = str(body.get("mode") or "redact").strip().lower()
        scrub_pii = bool(body.get("scrub_pii", True))
        try:
            res = scrub_or_reject_sensitive_prompt(prompt_text, mode=mode, scrub_pii=scrub_pii)
        except ValueError as exc:
            raise RouterError(400, str(exc), "invalid_request_error", "sensitive_prompt_rejected") from None
        if mode == "strict" and not res.get("safe_to_forward", True):
            raise RouterError(
                400,
                "Refusing to dispatch prompt to volunteer P2P node: sensitive credentials or PII detected.",
                "invalid_request_error",
                "sensitive_prompt_rejected",
            )
        return JSONResponse(res, headers={"Cache-Control": "no-store"})

    @app.api_route("/crowdgpt-raid", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def router_v34_pioneer_raid_hub(request: Request, lang: str | None = None) -> HTMLResponse:
        """Serve the strict-CSP bilingual (EN/FR) HiveMind v3.4 Pioneer Thank-You & Nov 14-15 CrowdGPT Raid Hub."""
        import secrets as _secrets

        from hivemind.router.community_outreach_v34 import (
            raid_hub_content_security_policy,
            render_v34_raid_hub_page,
        )

        chosen_lang = lang or ("fr" if "fr" in (request.headers.get("accept-language") or "").lower().split(",")[0] else "en")
        nonce = _secrets.token_urlsafe(18)
        html_doc = render_v34_raid_hub_page(lang=chosen_lang, nonce=nonce, starter_grant_hmt=starter_grant_hmt)
        return HTMLResponse(
            content=html_doc,
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": raid_hub_content_security_policy(nonce),
                "Strict-Transport-Security": "max-age=63072000; includeSubDomains; preload",
            },
        )

    @app.get("/calendar/crowdgpt-weekend-raid.ics", response_class=PlainTextResponse)
    def router_crowdgpt_weekend_raid_ics() -> PlainTextResponse:
        """Serve the RFC 5545 6-wave iCalendar (.ics) feed for the Nov 14-15, 2026 CrowdGPT-MoE Swarm Raid."""
        from hivemind.cli.campaign_calendar_quorum import generate_crowdgpt_weekend_ics_calendar

        ics_body = generate_crowdgpt_weekend_ics_calendar()
        return PlainTextResponse(
            content=ics_body,
            media_type="text/calendar; charset=utf-8",
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Content-Disposition": 'attachment; filename="hivemind_crowdgpt_weekend_nov14_15_2026.ics"',
            },
        )

    @app.get("/v1/hivemind/community/v34-outreach")
    def router_v34_community_outreach_plan() -> JSONResponse:
        """Return the structured 5-phase v3.4 Pioneer & CrowdGPT Weekend Raid communication plan manifest."""
        from hivemind.router.community_outreach_v34 import build_v34_communication_plan_status

        return JSONResponse(
            build_v34_communication_plan_status(),
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
            },
        )

    from hivemind.boinc.rtx_boinc_deployer import RTXBoincServer, build_rtx_boinc_fastapi_router

    _rtx_boinc_server = RTXBoincServer(router_store=store)
    app.include_router(build_rtx_boinc_fastapi_router(_rtx_boinc_server))

    return app
