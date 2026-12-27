# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Accounts, API keys and the HMT (HiveMind points) ledger for the HiveMind OpenRouter, backed by SQLite.

Design notes
------------
* API keys are ``"hm-" + token_urlsafe(32)`` and are only ever stored as ``HMAC-SHA256(secret, key)``.
* ``account_id`` is ``HMAC-SHA256(secret, normalise_identity(handle))[:32]``.
* The ledger is append-only and hash-chained: ``entry_hash = sha256(prev_hash | canonical_json(row))``.
  HMT is created only by :meth:`RouterStore.grant`; :meth:`RouterStore.settle` moves it between accounts, so
  ``sum(balances) == total_minted()`` always holds (the producer share is the remainder of the charge, which makes
  the split conserve exactly in floating point up to rounding of the subtraction).
* Every mutation runs in ``BEGIN IMMEDIATE`` under a process-wide :class:`threading.Lock`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import secrets
import sqlite3
import threading
import time
import urllib.parse
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from hivemind.security.hivemind_firewall import normalise_identity

ROLES: tuple[str, ...] = ("consumer", "producer", "prosumer", "trainer", "admin")
PRODUCER_ROLES: tuple[str, ...] = ("producer", "prosumer", "trainer")
TRAINER_ROLES: tuple[str, ...] = ("trainer", "prosumer", "producer")
SYS_VALIDATORS = "sys:validators"
SYS_BURN = "sys:burn"
SYS_ESCROW = "sys:escrow"
SYSTEM_ACCOUNTS: tuple[str, ...] = (SYS_VALIDATORS, SYS_BURN)
_ESCROW_ACCOUNTS: tuple[str, ...] = (*SYSTEM_ACCOUNTS, SYS_ESCROW)
HOLD_TTL_S = 900.0
MAX_INFLIGHT_HOLDS = 16
DEFAULT_MAX_PRICE_PER_1K = 2.0
GENESIS_HASH = "0" * 64
MIN_SECRET_BYTES = 32

DEFAULT_VALIDATOR_SHARE = 0.10
DEFAULT_BURN_SHARE = 0.05

VXTZQ_MODEL_TESTING_TARGET_HMT = 100_000.0
VXTZQ_MODEL_TESTING_GRANT_REF = "partner-model-testing-grant:vxtzq-crowd-v1-100k"
# Only the reserved, seeded handle: a variant or a self-declared e-mail would let anyone who registers it first claim the
# partner allocation (owner decision 2026-11-12: the allocation is granted once by an admin).
VXTZQ_HANDLES: tuple[str, ...] = ("vxtzq",)
DEFAULT_WELCOME_BONUS_HMT = 500.0
DEFAULT_CONTRIBUTOR_ROLE_BONUS_HMT = 1_000.0
DEFAULT_DAILY_TESTING_FAUCET_HMT = 250.0
DAILY_TESTING_FAUCET_MAX_BALANCE_HMT = 500.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts(
    account_id TEXT PRIMARY KEY,
    handle TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL CHECK (role IN ('consumer','producer','prosumer','trainer','admin')),
    key_hash TEXT NOT NULL UNIQUE,
    created_utc REAL NOT NULL,
    max_price_per_1k REAL NOT NULL,
    is_test INTEGER NOT NULL DEFAULT 0,
    kind TEXT NOT NULL DEFAULT 'user'
);
CREATE TABLE IF NOT EXISTS starter_grant_ips(
    ip_hash TEXT NOT NULL,
    utc REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS starter_grant_ips_hash ON starter_grant_ips(ip_hash, utc);
CREATE TABLE IF NOT EXISTS bonus_claims(
    account_id TEXT NOT NULL,
    bonus_code TEXT NOT NULL,
    amount REAL NOT NULL,
    utc REAL NOT NULL,
    PRIMARY KEY(account_id, bonus_code)
);
CREATE INDEX IF NOT EXISTS bonus_claims_account_utc ON bonus_claims(account_id, utc);
CREATE TABLE IF NOT EXISTS bonus_claim_ips(
    ip_hash TEXT NOT NULL,
    utc REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS bonus_claim_ips_hash ON bonus_claim_ips(ip_hash, utc);
CREATE TABLE IF NOT EXISTS point_transfers(
    transfer_id TEXT PRIMARY KEY,
    sender_id TEXT NOT NULL,
    sender_handle TEXT NOT NULL,
    recipient_id TEXT NOT NULL,
    recipient_handle TEXT NOT NULL,
    amount REAL NOT NULL,
    memo TEXT NOT NULL,
    idempotency_key TEXT UNIQUE,
    amcp_event_id TEXT,
    utc REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS point_transfers_sender_utc ON point_transfers(sender_id, utc DESC);
CREATE INDEX IF NOT EXISTS point_transfers_recipient_utc ON point_transfers(recipient_id, utc DESC);
CREATE TABLE IF NOT EXISTS ledger(
    seq INTEGER PRIMARY KEY,
    account_id TEXT NOT NULL,
    delta REAL NOT NULL,
    kind TEXT NOT NULL,
    ref TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL,
    utc REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ledger_account ON ledger(account_id);
CREATE TABLE IF NOT EXISTS producers(
    account_id TEXT PRIMARY KEY,
    endpoint_url TEXT NOT NULL,
    models_json TEXT NOT NULL,
    cost_per_1k REAL NOT NULL,
    capacity_1k REAL NOT NULL,
    last_heartbeat_utc REAL NOT NULL,
    execution_class TEXT NOT NULL,
    endpoint_token TEXT
);
CREATE TABLE IF NOT EXISTS producer_endpoints(
    account_id TEXT NOT NULL,
    endpoint_url TEXT NOT NULL,
    models_json TEXT NOT NULL,
    cost_per_1k REAL NOT NULL,
    capacity_1k REAL NOT NULL,
    last_heartbeat_utc REAL NOT NULL,
    execution_class TEXT NOT NULL,
    endpoint_token TEXT,
    residency_json TEXT,
    PRIMARY KEY(account_id, endpoint_url)
);
CREATE TABLE IF NOT EXISTS producer_control(
    account_id TEXT PRIMARY KEY,
    paused INTEGER NOT NULL DEFAULT 0,
    vram_cap_mib INTEGER,
    updated_at REAL NOT NULL,
    version INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS usage(
    request_id TEXT PRIMARY KEY,
    consumer_id TEXT NOT NULL,
    producer_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    billed_tokens INTEGER NOT NULL,
    price_per_1k REAL NOT NULL,
    charge REAL NOT NULL,
    utc REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS holds(
    request_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    amount REAL NOT NULL,
    utc REAL NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('active','released'))
);
CREATE INDEX IF NOT EXISTS holds_account ON holds(account_id, state);
CREATE TABLE IF NOT EXISTS usage_telemetry(
    request_id TEXT PRIMARY KEY,
    consumer_id TEXT NOT NULL,
    producer_id TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    routed_model TEXT NOT NULL,
    routing_mode TEXT NOT NULL,
    task_domain TEXT NOT NULL,
    language TEXT NOT NULL,
    client_sdk TEXT NOT NULL,
    app_title TEXT NOT NULL,
    is_stream INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    ttft_ms REAL,
    tokens_per_s REAL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    billed_tokens INTEGER NOT NULL,
    charged_hmt REAL NOT NULL,
    utc REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_telemetry_utc ON usage_telemetry(utc);
CREATE TABLE IF NOT EXISTS usage_feedback(
    request_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
    task_domain TEXT NOT NULL,
    comment TEXT NOT NULL DEFAULT '',
    utc REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS campaign_poll_votes(
    account_id TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    participant_handle TEXT NOT NULL,
    participant_kind TEXT NOT NULL,
    pledged_vram_gb REAL NOT NULL DEFAULT 0.0,
    availability_slot TEXT NOT NULL DEFAULT 'eu_evening_cet',
    comment TEXT NOT NULL DEFAULT '',
    utc REAL NOT NULL,
    PRIMARY KEY(account_id, subject_id)
);
CREATE TABLE IF NOT EXISTS amcp_kafka_events(
    event_id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    event_type TEXT NOT NULL,
    sender_id TEXT NOT NULL,
    sender_kind TEXT NOT NULL,
    recipient_id TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    correlation_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    utc REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS amcp_kafka_events_topic_utc ON amcp_kafka_events(topic, utc);
CREATE TABLE IF NOT EXISTS bee_trade_orders(
    order_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    bee_id TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('OFFER', 'BID')),
    subject_id TEXT NOT NULL,
    capacity_1k REAL NOT NULL,
    price_per_1k REAL NOT NULL,
    utc REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS opentrainer_nodes(
    account_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    handle TEXT NOT NULL,
    gpu_name TEXT NOT NULL,
    vram_total_mib INTEGER NOT NULL,
    vram_free_mib INTEGER NOT NULL,
    network_mode TEXT NOT NULL,
    stacks_json TEXT NOT NULL,
    host_label TEXT NOT NULL,
    active_campaign TEXT NOT NULL DEFAULT 'E8-STAGE2-TINY-GRANITE-MOE-QLORA',
    last_heartbeat_utc REAL NOT NULL,
    PRIMARY KEY(account_id, node_id)
);
CREATE TABLE IF NOT EXISTS opentrainer_rounds(
    submission_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    handle TEXT NOT NULL,
    run_id TEXT NOT NULL,
    round_index INTEGER NOT NULL,
    host_label TEXT NOT NULL,
    network_mode TEXT NOT NULL,
    delta_l2 REAL NOT NULL,
    eval_loss REAL NOT NULL,
    tokens_trained INTEGER NOT NULL,
    vram_free_mib INTEGER NOT NULL,
    vram_total_mib INTEGER NOT NULL,
    utc REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS boinc_receipts (
    receipt_sha256 TEXT PRIMARY KEY,
    account_id     TEXT NOT NULL,
    utc            REAL NOT NULL
);
"""


KIND_USER = "user"
ACCOUNT_KINDS = (KIND_USER, "test", "probe")
STARTER_WINDOW_S = 86_400.0


class InsufficientBalance(Exception):
    """Raised by :meth:`RouterStore.settle` when the consumer cannot cover the charge (nothing is written)."""


class TooManyHolds(Exception):
    """Raised by :meth:`RouterStore.hold` when the account already has the maximum number of in-flight holds."""


class DuplicateRequest(ValueError):
    """Raised when a ``request_id`` has already been settled."""


class DuplicateOpenTrainerRound(ValueError):
    """Raised by :meth:`RouterStore.record_opentrainer_round_submission` when this account already submitted this (run_id, round_index)."""


class TooManyEndpoints(ValueError):
    """Raised by :meth:`RouterStore.upsert_producer` when an account already advertises ``MAX_ENDPOINTS_PER_ACCOUNT`` endpoints."""


class TooManyOpenTrainerNodes(ValueError):
    """Raised by :meth:`RouterStore.upsert_opentrainer_node` when an account already has ``MAX_OPENTRAINER_NODES_PER_ACCOUNT`` distinct host labels."""


MAX_OPENTRAINER_NODES_PER_ACCOUNT = 8  # IP-211: host_label is caller-chosen, so one account could otherwise register unlimited "GPUs"
MAX_ENDPOINTS_PER_ACCOUNT = 8  # one account may run several GPUs / servers; bounded so a heartbeat flood cannot grow the table without limit
STALE_ENDPOINT_PURGE_S = 86_400.0  # an endpoint silent for a day is forgotten (it left the pool long ago) and frees its slot


# Handles of the form ``<provider>.<keyed hash>`` belong to identity-provider sign-ins; nobody can register one by hand,
# so a Google account cannot be squatted by typing its handle into the open registration form.
IDENTITY_PROVIDERS: tuple[str, ...] = ("google",)  # always reserved; a store can enable more with ``allow_identity_provider``
RESERVED_HANDLE_PREFIXES: tuple[str, ...] = tuple(f"{provider}." for provider in IDENTITY_PROVIDERS)
IDENTITY_PROVIDER_NAME_RE = re.compile(r"^[a-z][a-z0-9]{1,15}$")


class ReservedHandle(ValueError):
    """The handle belongs to an identity provider and cannot be registered by hand."""


MODERN_HASH_PREFIX = "pbkdf2_sha256$"
MODERN_HASH_ITERATIONS = 600_000  # OWASP 2023 recommendation for PBKDF2-HMAC-SHA256


def modern_password_hash(password: str, iterations: int | None = None) -> str:
    """``pbkdf2_sha256$<iterations>$<salt hex>$<digest hex>`` with a fresh 16-byte salt (``MODERN_HASH_ITERATIONS`` by default,
    read at call time)."""
    iterations = MODERN_HASH_ITERATIONS if iterations is None else iterations
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations).hex()
    return f"{MODERN_HASH_PREFIX}{iterations}${salt.hex()}${digest}"


def verify_modern_password_hash(stored: str, password: str) -> bool:
    """Constant-time check of a modern hash; iteration counts outside 100k-5M are refused (no cheap or abusive hashes)."""
    try:
        _algo, iters_text, salt_hex, digest_hex = stored.split("$")
        iterations = int(iters_text)
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    if not (100_000 <= iterations <= 5_000_000) or not salt or not digest_hex:
        return False
    computed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations).hex()
    return hmac.compare_digest(computed, digest_hex)


class HandleTaken(ValueError):
    """Raised when registering a handle (after normalisation) that already exists."""


class UnknownAccount(KeyError):
    """Raised when an operation references an account that does not exist."""


class InvalidCredentials(ValueError):
    """Raised when a handle/email or password/key check fails during login."""


# SHA-256 of gateway keys that were published (in source or artifacts) and must never authenticate again, whatever a stored
# row says. Only digests are kept here; the keys themselves are revoked, not secrets.
BURNED_KEY_SHA256: frozenset[str] = frozenset({
    "468aec404688b4caa879a89456c9ae5c11b095f56cdd4e61ae3b393dcfc5f121",  # owner key published 2026-10-24 (GHSA-gjc6-74f9-wmrr)
})

# Legacy handles and aliases, used only to map an identifier to a handle. No entry carries a key, and none is a credential.
LEGACY_KNOWN_USERS: dict[str, dict[str, Any]] = {
    "xavier_callens": {
        "handle": "xavier_callens",
        "aliases": (
            "xaviercallens",
            "@xaviercallens",
            "callensxavier",
            "@callensxavier",
            "callensxavier@gmail.com",
            "xavier@hivemind.network",
            "hm_live_xavier_994a102f88c",
        ),
        "email": "callensxavier@gmail.com",
        "role": "prosumer",
        "starter_hmt": 68500.0,
    },
    "vxtzq": {
        "handle": "vxtzq",
        "aliases": (
            "@vxtzq",
            "vxtzq",
            "vxtzq1",
            "@vxtzq1",
            "vxtzq@github.com",
            "116555319+vxtzq@users.noreply.github.com",
            "vxtzq@crowdgpt.net",
            "contact@crowdgpt.net",
            "vxtzq@hivemind.network",
            "hm_live_vxtzq_771a904c55b",
        ),
        "email": "vxtzq@github.com",
        "role": "prosumer",
        "starter_hmt": VXTZQ_MODEL_TESTING_TARGET_HMT,
    },
    "jblam62122": {
        "handle": "jblam62122",
        "aliases": (
            "jblam62122",
            "@jblam62122",
            "jblam-o",
            "@jblam-o",
            "jblam_o",
            "@jblam_o",
            "43570951+jblam-o@users.noreply.github.com",
            "jblam-o@github.com",
            "jblam62122@hivemind.network",
        ),
        "email": "43570951+jblam-o@users.noreply.github.com",
        "role": "prosumer",
        "starter_hmt": 30000.0,
    },
    "clark719664": {
        "handle": "clark719664",
        "aliases": ("@clark719664", "clark@hivemind.network", "hm_live_clark_331a980e12f"),
        "email": "clark@hivemind.network",
        "role": "prosumer",
        "starter_hmt": 24000.0,
    },
    "radialmonster": {
        "handle": "radialmonster",
        "aliases": ("@radialmonster", "radialmonster@hivemind.network", "hm_live_radial_884b220d33e"),
        "email": "radialmonster@hivemind.network",
        "role": "prosumer",
        "starter_hmt": 21000.0,
    },
    "pedromineo": {
        "handle": "pedromineo",
        "aliases": ("@pedromineo", "pedromineo@hivemind.network", "hm_live_pedro_772c114e99f"),
        "email": "pedromineo@hivemind.network",
        "role": "prosumer",
        "starter_hmt": 18000.0,
    },
    "socrateai-agora-hermes-t4": {
        "handle": "socrateai-agora-hermes-t4",
        "aliases": ("socrateai_hermes", "@socrateai-agora-hermes-t4", "hermes-t4@socrateai.gcp.internal", "hm_live_hermes_553d771b44a"),
        "email": "hermes-t4@socrateai.gcp.internal",
        "role": "prosumer",
        "starter_hmt": 16000.0,
    },
    "dr_elena_astro": {
        "handle": "dr_elena_astro",
        "aliases": ("elena@berkeley.edu", "hm_live_elena_442b881d00e"),
        "email": "elena@berkeley.edu",
        "role": "prosumer",
        "starter_hmt": 210500.0,
    },
    "reddit_llama_king": {
        "handle": "reddit_llama_king",
        "aliases": ("llama_king@reddit.federation.hivemind", "hm_live_reddit_771c339a12b"),
        "email": "llama_king@reddit.federation.hivemind",
        "role": "prosumer",
        "starter_hmt": 34200.0,
    },
    "steam_rtx4090_pro": {
        "handle": "steam_rtx4090_pro",
        "aliases": ("gamer_pro@steam.federation.hivemind", "hm_live_steam_558d210f99a"),
        "email": "gamer_pro@steam.federation.hivemind",
        "role": "prosumer",
        "starter_hmt": 77500.0,
    },
    "epic_unreal_dev": {
        "handle": "epic_unreal_dev",
        "aliases": ("unreal_dev@epic.federation.hivemind", "hm_live_epic_332e664b71c"),
        "email": "unreal_dev@epic.federation.hivemind",
        "role": "prosumer",
        "starter_hmt": 49800.0,
    },
    "cmdr_rtx2070_steam": {
        "handle": "cmdr_rtx2070_steam",
        "aliases": ("Cmdr_RTX2070_Steam", "rtx2070-boinc-fr", "pioneer-prosumer-01"),
        "email": "cmdr_rtx2070@hivemind.network",
        "role": "prosumer",
        "starter_hmt": 250.0,
    },
    "tibrib": {
        "handle": "tibrib",
        "aliases": ("tibrib-chat",),
        "email": "tibrib@hivemind.network",
        "role": "prosumer",
        "starter_hmt": 100.0,
    },
}


class FeeLike(Protocol):
    """Duck type of ``hivemind.router.market.FeePolicy``: only the two shares are used for settlement."""

    validator_share: float
    burn_share: float


@dataclass(frozen=True)
class Account:
    account_id: str
    handle: str
    role: str
    created_utc: float
    max_price_per_1k: float
    kind: str = "user"

    @property
    def is_test(self) -> bool:
        """True for every account kind that is not a real user ('test' or 'probe')."""
        return self.kind != KIND_USER


@dataclass(frozen=True)
class ProducerRecord:
    account_id: str
    endpoint_url: str
    models: tuple[tuple[str, str], ...]  # (public model id, producer-local model name)
    cost_per_1k: float
    capacity_1k: float
    last_heartbeat_utc: float
    execution_class: str
    endpoint_token: str | None = None  # secret the gateway presents to the producer's own server; never serialised
    # When an account advertises several live endpoints for a model, the record is the ACCOUNT's offer (capacity summed, cost the capacity-weighted mean,
    # the market sees one producer) and ``endpoints`` holds one single-endpoint record per server for dispatch. Empty for a one-endpoint account.
    endpoints: tuple[ProducerRecord, ...] = field(default=(), compare=False)
    # Optional residency report of THIS endpoint (HM-S16-06): ``{"gpu_vram_mib": int | None, "capacity_note": str | None,
    # "models": {public_id: {"loaded": bool | None, "vram_mib": int | None, "cold_start_s": float | None[, "context_tokens": int]}}}``. ``None`` = the producer
    # reports nothing (old agent); such a producer is "unknown", never penalised. Always ``None`` on an account-level aggregate record.
    residency: Mapping[str, Any] | None = field(default=None, compare=False)

    def __repr__(self) -> str:
        return (f"ProducerRecord(account_id={self.account_id!r}, endpoint_url={self.endpoint_url!r}, models={self.models!r}, "
                f"cost_per_1k={self.cost_per_1k!r}, capacity_1k={self.capacity_1k!r}, execution_class={self.execution_class!r})")

    def per_endpoint(self) -> tuple[ProducerRecord, ...]:
        """The servers to try for this account: itself when it has one, otherwise one record per endpoint."""
        return self.endpoints or (self,)

    def _residency_entry(self, model_id: str) -> Mapping[str, Any] | None:
        models = self.residency.get("models") if self.residency else None
        entry = models.get(model_id) if isinstance(models, Mapping) else None
        return entry if isinstance(entry, Mapping) else None

    def model_state(self, model_id: str) -> bool | None:
        """``True`` = reported loaded, ``False`` = reported not loaded, ``None`` = the producer does not say."""
        entry = self._residency_entry(model_id)
        loaded = entry.get("loaded") if entry else None
        return loaded if isinstance(loaded, bool) else None

    def cold_start_s(self, model_id: str) -> float | None:
        """The producer's own estimate of the seconds needed to load ``model_id`` (``None`` when not reported)."""
        entry = self._residency_entry(model_id)
        value = entry.get("cold_start_s") if entry else None
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    def context_tokens(self, model_id: str) -> int | None:
        """The context window the producer's server uses for ``model_id`` (``None`` when not reported)."""
        entry = self._residency_entry(model_id)
        value = entry.get("context_tokens") if entry else None
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None

    def local_name(self, model_id: str) -> str | None:
        """Return the producer's local name for ``model_id`` or ``None`` if it does not serve it."""
        for public, local in self.models:
            if public == model_id:
                return local
        return None


def _control_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {"paused": bool(row["paused"]), "vram_cap_mib": None if row["vram_cap_mib"] is None else int(row["vram_cap_mib"]),
            "updated_at": float(row["updated_at"]), "version": int(row["version"])}


def _load_residency(raw: object) -> dict[str, Any] | None:
    """Decode a stored residency report; anything malformed counts as "not reported"."""
    if raw is None:
        return None
    try:
        value = json.loads(str(raw))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def fit_loaded_models(models: dict[str, dict[str, Any]], limit_mib: int, capacity_1k: float, what: str) -> tuple[float, str | None]:
    """Clamp the models reported loaded to ``limit_mib`` of video memory (shared by the card check and the remote VRAM cap, HM-S16-05/06).

    ``models`` is the residency ``models`` mapping and is changed in place: loaded models are kept in the order listed while their ``vram_mib`` fits
    and the rest are demoted to ``loaded = False``. A model with no declared size cannot be checked and is taken at face value. Returns the capacity
    scaled by the share of loaded models that were kept, and a ``capacity_note`` (``None`` when nothing had to be dropped).
    """
    loaded_ids = [m for m, v in models.items() if v.get("loaded") is True]
    used = 0
    kept = 0
    dropped: list[str] = []
    for model_id in loaded_ids:
        need = models[model_id].get("vram_mib")
        if need is None:
            kept += 1
        elif used + need <= limit_mib:
            used += need
            kept += 1
        else:
            dropped.append(model_id)
            models[model_id]["loaded"] = False
    if not dropped:
        return capacity_1k, None
    effective = capacity_1k * kept / len(loaded_ids)
    note = (
        f"declared loaded models exceed the {limit_mib} MiB {what}; treated as not loaded: {', '.join(dropped)}; "
        f"capacity scaled {capacity_1k:g} -> {effective:g}"
    )[:512]
    return effective, note


@dataclass(frozen=True)
class Settlement:
    request_id: str
    charge: float
    producer_credit: float
    validator_fee: float
    burn: float
    consumer_balance: float
    billed_tokens: int = 0


def _canonical_row(seq: int, account_id: str, delta: float, kind: str, ref: str, utc: float) -> str:
    return json.dumps(
        {"seq": seq, "account_id": account_id, "delta": delta, "kind": kind, "ref": ref, "utc": utc},
        sort_keys=True,
        separators=(",", ":"),
    )


def _entry_hash(prev_hash: str, canonical: str) -> str:
    return hashlib.sha256(f"{prev_hash}|{canonical}".encode()).hexdigest()


def _check_kind(kind: str) -> str:
    if kind not in ACCOUNT_KINDS:
        raise ValueError(f"kind must be one of {ACCOUNT_KINDS}")
    return kind


def _finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


class RouterStore:
    """SQLite-backed accounts, API keys, producer registry, usage log and hash-chained HMT ledger."""

    def __init__(self, path: Path | str, secret: bytes, *, writer_lock: Any = None) -> None:
        if not isinstance(secret, (bytes, bytearray)) or len(secret) < MIN_SECRET_BYTES:
            raise ValueError(f"secret must be at least {MIN_SECRET_BYTES} bytes")
        self._secret = bytes(secret)
        self._identity_providers: set[str] = set(IDENTITY_PROVIDERS)
        self._active_key_cache: dict[str, str] = {}
        self._lock = threading.Lock()
        self._writer_lock: Any = None
        has_write_lease = True
        if writer_lock is not None:
            has_write_lease = bool(writer_lock.acquire())
        target = ":memory:" if str(path) == ":memory:" else str(path)
        self._conn = sqlite3.connect(target, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if target != ":memory:" and has_write_lease:
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        if has_write_lease:
            with self._tx():
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        self._conn.execute(statement)
                # Databases created before the endpoint token existed are upgraded in place (additive, NULL for old rows).
                columns = {str(row["name"]) for row in self._conn.execute("PRAGMA table_info(producers)")}
                if "endpoint_token" not in columns:
                    self._conn.execute("ALTER TABLE producers ADD COLUMN endpoint_token TEXT")
                # Databases created before model residency reporting (HM-S16-06) gain the nullable column in place.
                endpoint_columns = {str(row["name"]) for row in self._conn.execute("PRAGMA table_info(producer_endpoints)")}
                if "residency_json" not in endpoint_columns:
                    self._conn.execute("ALTER TABLE producer_endpoints ADD COLUMN residency_json TEXT")
                telemetry_columns = {str(row["name"]) for row in self._conn.execute("PRAGMA table_info(usage_telemetry)")}
                if "ttft_ms" not in telemetry_columns:
                    self._conn.execute("ALTER TABLE usage_telemetry ADD COLUMN ttft_ms REAL")
                if "tokens_per_s" not in telemetry_columns:
                    self._conn.execute("ALTER TABLE usage_telemetry ADD COLUMN tokens_per_s REAL")
                opentrainer_node_columns = {str(row["name"]) for row in self._conn.execute("PRAGMA table_info(opentrainer_nodes)")}
                if "active_campaign" not in opentrainer_node_columns:
                    self._conn.execute(
                        "ALTER TABLE opentrainer_nodes ADD COLUMN active_campaign TEXT NOT NULL DEFAULT 'E8-STAGE2-TINY-GRANITE-MOE-QLORA'"
                    )
                # Databases created before the test/probe flag existed gain it in place; every existing account stays a real one.
                account_columns = {str(row["name"]) for row in self._conn.execute("PRAGMA table_info(accounts)")}
                if "is_test" not in account_columns:
                    self._conn.execute("ALTER TABLE accounts ADD COLUMN is_test INTEGER NOT NULL DEFAULT 0")
                # Databases created before account kinds (HM-S16-07) gain the column in place: flagged accounts become 'test', all others 'user'.
                if "kind" not in account_columns:
                    self._conn.execute("ALTER TABLE accounts ADD COLUMN kind TEXT NOT NULL DEFAULT 'user'")
                    self._conn.execute("UPDATE accounts SET kind='test' WHERE is_test=1")
                if "password_hash" not in account_columns:
                    self._conn.execute("ALTER TABLE accounts ADD COLUMN password_hash TEXT")
                if "email" not in account_columns:
                    self._conn.execute("ALTER TABLE accounts ADD COLUMN email TEXT")
                acct_sql_row = self._conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='accounts'"
                ).fetchone()
                if acct_sql_row and "'trainer'" not in str(acct_sql_row["sql"]):
                    self._conn.execute(
                        "CREATE TABLE accounts_opentrainer_mig("
                        "account_id TEXT PRIMARY KEY, handle TEXT NOT NULL UNIQUE, "
                        "role TEXT NOT NULL CHECK (role IN ('consumer','producer','prosumer','trainer','admin')), "
                        "key_hash TEXT NOT NULL UNIQUE, created_utc REAL NOT NULL, max_price_per_1k REAL NOT NULL, "
                        "is_test INTEGER NOT NULL DEFAULT 0, kind TEXT NOT NULL DEFAULT 'user', "
                        "password_hash TEXT, email TEXT)"
                    )
                    self._conn.execute(
                        "INSERT INTO accounts_opentrainer_mig("
                        "account_id, handle, role, key_hash, created_utc, max_price_per_1k, is_test, kind, password_hash, email"
                        ") SELECT account_id, handle, role, key_hash, created_utc, max_price_per_1k, is_test, kind, password_hash, email "
                        "FROM accounts"
                    )
                    self._conn.execute("DROP TABLE accounts")
                    self._conn.execute("ALTER TABLE accounts_opentrainer_mig RENAME TO accounts")
                # One account may advertise several endpoints (several GPUs / servers): rows of the old one-per-account table move across once.
                self._conn.execute(
                    "INSERT OR IGNORE INTO producer_endpoints(account_id, endpoint_url, models_json, cost_per_1k, capacity_1k, last_heartbeat_utc, "
                    "execution_class, endpoint_token) SELECT account_id, rtrim(endpoint_url, '/'), models_json, cost_per_1k, capacity_1k, last_heartbeat_utc, "
                    "execution_class, endpoint_token FROM producers"
                )
                for sys_id in _ESCROW_ACCOUNTS:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO accounts(account_id, handle, role, key_hash, created_utc, max_price_per_1k) VALUES (?,?,?,?,?,?)",
                        (sys_id, sys_id, "admin", f"!{sys_id}", time.time(), 0.0),
                    )
        self._writer_lock = writer_lock

    @property
    def read_only(self) -> bool:
        return bool(self._writer_lock is not None and not self._writer_lock.is_writer)

    # ------------------------------------------------------------------ plumbing
    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        if self._writer_lock is not None:
            self._writer_lock.assert_writable()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _hmac_hex(self, message: str) -> str:
        return hmac.new(self._secret, message.encode(), hashlib.sha256).hexdigest()

    def close(self) -> None:
        with self._lock:
            if self._writer_lock is not None and self._writer_lock.is_writer:
                self._writer_lock.release()
            self._conn.close()

    @staticmethod
    def _append(
        conn: sqlite3.Connection, account_id: str, delta: float, kind: str, ref: str, utc: float
    ) -> None:
        delta = float(delta) + 0.0  # normalise -0.0 to 0.0 so the hashed JSON survives the SQLite round trip
        last = conn.execute("SELECT seq, entry_hash FROM ledger ORDER BY seq DESC LIMIT 1").fetchone()
        seq = 1 if last is None else int(last["seq"]) + 1
        prev = GENESIS_HASH if last is None else str(last["entry_hash"])
        digest = _entry_hash(prev, _canonical_row(seq, account_id, delta, kind, ref, utc))
        conn.execute(
            "INSERT INTO ledger(seq, account_id, delta, kind, ref, prev_hash, entry_hash, utc) VALUES (?,?,?,?,?,?,?,?)",
            (seq, account_id, delta, kind, ref, prev, digest, utc),
        )

    @staticmethod
    def _balance(conn: sqlite3.Connection, account_id: str) -> float:
        row = conn.execute("SELECT COALESCE(SUM(delta), 0.0) AS b FROM ledger WHERE account_id=?", (account_id,)).fetchone()
        return float(row["b"])

    @staticmethod
    def _row_account(row: sqlite3.Row) -> Account:
        return Account(
            account_id=str(row["account_id"]),
            handle=str(row["handle"]),
            role=str(row["role"]),
            created_utc=float(row["created_utc"]),
            max_price_per_1k=float(row["max_price_per_1k"]),
            kind=str(row["kind"]),
        )

    # ------------------------------------------------------------------ accounts
    def account_id_for(self, handle: str) -> str:
        """Deterministic account id for a handle (after identity normalisation)."""
        return self._hmac_hex(normalise_identity(handle))[:32]

    def register(self, handle: str, role: str, *, is_test: bool = False, kind: str | None = None) -> tuple[str, str]:
        """Create an account; returns ``(account_id, api_key)``. The key is shown once and never stored.

        ``kind`` ('user' by default, 'test' or 'probe') keeps an account off the market and out of the user counts;
        ``is_test=True`` is the older spelling of ``kind='test'``. The store does not authorise that choice; the gateway
        lets only an admin key ask for it.
        """
        kind = _check_kind(kind if kind is not None else ("test" if is_test else KIND_USER))
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        normalised = normalise_identity(handle)
        if normalised.startswith(tuple(f"{provider}." for provider in sorted(self._identity_providers))):
            raise ReservedHandle(f"handle prefix is reserved: {normalised}")
        return self._create_account(normalised, role, kind)

    def allow_identity_provider(self, name: str) -> None:
        """Enable sign-in through another OpenID Connect provider and reserve its handle prefix (``<name>.``) at once.

        Call it before any handle can be registered under that prefix: an existing account already named ``<name>.x``
        would be indistinguishable from a sign-in account.
        """
        if not IDENTITY_PROVIDER_NAME_RE.match(name):
            raise ValueError("provider name must be 2-16 lowercase letters or digits, starting with a letter")
        with self._tx() as conn:
            clash = conn.execute("SELECT 1 FROM accounts WHERE handle LIKE ? LIMIT 1", (f"{name}.%",)).fetchone()
        if clash is not None and name not in self._identity_providers:
            raise ReservedHandle(f"an account already uses the handle prefix {name}.")
        self._identity_providers.add(name)

    def sign_in_with_identity(self, provider: str, subject: str, role: str = "prosumer") -> tuple[str, str, bool]:
        """Create or log in the account that belongs to an identity-provider subject.

        Returns ``(account_id, api_key, created)``. The handle is a keyed hash of ``provider:subject``, so the provider's
        opaque id is not stored in clear and cannot be guessed. A returning user keeps their account, balance and role;
        each sign-in issues a NEW key and the previous one stops working, which doubles as lost-key recovery.
        """
        if provider not in self._identity_providers:
            raise ValueError(f"unknown identity provider {provider!r}")
        if not isinstance(subject, str) or not subject or len(subject) > 255:
            raise ValueError("subject must be a non-empty string of at most 255 characters")
        if role not in ROLES or role == "admin":
            raise ValueError(f"role must be one of {tuple(r for r in ROLES if r != 'admin')}")
        handle = f"{provider}.{self._hmac_hex(f'{provider}:{subject}')[:32]}"
        account_id = self._hmac_hex(handle)[:32]
        new_key = "hm-" + secrets.token_urlsafe(32)
        with self._tx() as conn:
            self._ensure_auth_v32_tables(conn)
            linked = conn.execute(
                "SELECT account_id FROM identity_links WHERE subject_hmac=?", (self._hmac_hex(f"{provider}:{subject}"),)
            ).fetchone()
            if linked is not None:
                # the provider identity was linked to an existing (e.g. e-mail/password) account by its owner
                conn.execute("UPDATE accounts SET key_hash=? WHERE account_id=?", (self._hmac_hex(new_key), str(linked["account_id"])))
                return str(linked["account_id"]), new_key, False
            row = conn.execute("SELECT role FROM accounts WHERE account_id=?", (account_id,)).fetchone()
            if row is not None:
                conn.execute("UPDATE accounts SET key_hash=? WHERE account_id=?", (self._hmac_hex(new_key), account_id))
                return account_id, new_key, False
            conn.execute(
                "INSERT INTO accounts(account_id, handle, role, key_hash, created_utc, max_price_per_1k) VALUES (?,?,?,?,?,?)",
                (account_id, handle, role, self._hmac_hex(new_key), time.time(), DEFAULT_MAX_PRICE_PER_1K),
            )
        return account_id, new_key, True

    def _create_account(self, normalised: str, role: str, kind: str = KIND_USER) -> tuple[str, str]:
        account_id = self._hmac_hex(normalised)[:32]
        api_key = "hm-" + secrets.token_urlsafe(32)
        with self._tx() as conn:
            exists = conn.execute(
                "SELECT 1 FROM accounts WHERE account_id=? OR handle=?", (account_id, normalised)
            ).fetchone()
            if exists is not None:
                raise HandleTaken(f"handle already registered: {normalised}")
            conn.execute(
                "INSERT INTO accounts(account_id, handle, role, key_hash, created_utc, max_price_per_1k, is_test, kind) VALUES (?,?,?,?,?,?,?,?)",
                (account_id, normalised, role, self._hmac_hex(api_key), time.time(), DEFAULT_MAX_PRICE_PER_1K, int(kind != KIND_USER), kind),
            )
        self._active_key_cache[account_id] = api_key
        return account_id, api_key

    def _hash_password(self, normalised_handle: str, password: str) -> str:
        salt = self._secret + b":pwd:" + normalised_handle.encode("utf-8")
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000).hex()

    def _verify_row_password(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        password: str,
        *,
        email_hint: str = "",
    ) -> tuple[bool, bool]:
        """Return ``(has_password, password_matches)`` for ``row`` across current and legacy password formats.

        Only evidence bound to this row counts: its own ``password_hash``, legacy ``credentials`` rows tied to its
        ``account_id``, and legacy rows found through e-mail addresses that belong to this account (its stored e-mail and
        the e-mails of the legacy identity its handle or e-mail resolves to). ``email_hint`` comes from the caller and is
        therefore never used to find credentials: a caller could otherwise pair someone else's account with their own
        e-mail and password. It is kept in the signature for callers' compatibility.
        """
        del email_hint
        stored_pwd = str(row["password_hash"] or "") if "password_hash" in row.keys() else ""
        raw_handle = str(row["handle"] or "")
        row_email = str(row["email"] or "") if "email" in row.keys() else ""
        legacy_meta = self._resolve_legacy_user(raw_handle) or (self._resolve_legacy_user(row_email) if row_email else None)
        email_candidates = [
            e.strip().lower()
            for e in (
                row_email,
                str(legacy_meta.get("email", "")) if legacy_meta else "",
                *[str(a) for a in (legacy_meta.get("aliases", ()) if legacy_meta else ()) if "@" in str(a)],
            )
            if e and "@" in e
        ]
        legacy_cred_rows: list[sqlite3.Row] = []
        try:
            by_acct = conn.execute(
                "SELECT salt_hex, password_hash FROM credentials WHERE account_id=?",
                (str(row["account_id"]),),
            ).fetchone()
            if by_acct is not None:
                legacy_cred_rows.append(by_acct)
            for em in dict.fromkeys(email_candidates):
                for ehash in (self._hmac_hex(f"email:{em}"), self._hmac_hex(em)):
                    by_ehash = conn.execute(
                        "SELECT salt_hex, password_hash FROM credentials WHERE email_hash=?",
                        (ehash,),
                    ).fetchone()
                    if by_ehash is not None:
                        legacy_cred_rows.append(by_ehash)
            # No table-wide fallback: trying every stored credential let any legacy user's password open another account.
        except sqlite3.OperationalError:
            pass
        has_pwd = bool(stored_pwd or legacy_cred_rows)
        if not has_pwd:
            return False, False
        pwd_candidates = [p for p in dict.fromkeys((password, password.strip())) if p]
        if not pwd_candidates:
            return True, False

        handle_candidates = {raw_handle, raw_handle.lower()}
        try:
            handle_candidates.add(normalise_identity(raw_handle))
        except Exception:
            pass

        if stored_pwd.startswith(MODERN_HASH_PREFIX):
            for p_cand in pwd_candidates:
                if verify_modern_password_hash(stored_pwd, p_cand):
                    return True, True
        elif stored_pwd:
            if ":" in stored_pwd:
                salt_hex, _, exp_hex = stored_pwd.partition(":")
                try:
                    salt_bytes = bytes.fromhex(salt_hex)
                except ValueError:
                    salt_bytes = b""
                if salt_bytes and exp_hex:
                    for p_cand in pwd_candidates:
                        for iters in (200_000, 120_000, 100_000):
                            digest = hashlib.pbkdf2_hmac("sha256", p_cand.encode("utf-8"), salt_bytes, iters).hex()
                            if hmac.compare_digest(exp_hex, digest):
                                return True, True
            for h_cand in handle_candidates:
                for p_cand in pwd_candidates:
                    if hmac.compare_digest(stored_pwd, self._hash_password(h_cand, p_cand)):
                        return True, True

        seen_cred_pairs: set[tuple[str, str]] = set()
        for legacy_cred_row in legacy_cred_rows:
            salt_hex = str(legacy_cred_row["salt_hex"] or "")
            exp_hex = str(legacy_cred_row["password_hash"] or "")
            if (salt_hex, exp_hex) in seen_cred_pairs:
                continue
            seen_cred_pairs.add((salt_hex, exp_hex))
            try:
                salt_bytes = bytes.fromhex(salt_hex)
            except ValueError:
                salt_bytes = b""
            if salt_bytes and exp_hex:
                for p_cand in pwd_candidates:
                    for iters in (200_000, 120_000, 100_000):
                        digest = hashlib.pbkdf2_hmac("sha256", p_cand.encode("utf-8"), salt_bytes, iters).hex()
                        if hmac.compare_digest(exp_hex, digest):
                            return True, True

        # No account accepts an arbitrary password, and no failed check ever writes a new hash: a placeholder or missing
        # hash means the owner proves the account with its hm-... key and sets a password with ``set_password``.
        return True, False

    # ---- v3.2: password reset and identity linking -------------------------------------------------------------------

    PASSWORD_RESET_TTL_S: float = 1800.0

    @staticmethod
    def _ensure_auth_v32_tables(conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS password_resets(token_hmac TEXT PRIMARY KEY, account_id TEXT NOT NULL, "
            "created_utc REAL NOT NULL, expires_utc REAL NOT NULL, used_utc REAL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS identity_links(subject_hmac TEXT PRIMARY KEY, provider TEXT NOT NULL, "
            "account_id TEXT NOT NULL, linked_utc REAL NOT NULL)"
        )

    def account_id_for_email(self, email: str) -> str | None:
        """The account whose stored e-mail is ``email`` (case-insensitive), or ``None``. Used only to address a reset
        e-mail; the caller must answer identically whether or not an account exists."""
        clean = (email or "").strip().lower()
        if "@" not in clean or len(clean) > 254:
            return None
        with self._lock:
            row = self._conn.execute("SELECT account_id FROM accounts WHERE lower(email)=? LIMIT 1", (clean,)).fetchone()
            if row is not None:
                return str(row["account_id"])
            # previous users whose e-mail is only in the legacy credentials table (as either hash form)
            try:
                for ehash in (self._hmac_hex(f"email:{clean}"), self._hmac_hex(clean)):
                    cred = self._conn.execute(
                        "SELECT c.account_id FROM credentials c JOIN accounts a ON a.account_id = c.account_id WHERE c.email_hash=? LIMIT 1",
                        (ehash,),
                    ).fetchone()
                    if cred is not None:
                        return str(cred["account_id"])
            except sqlite3.OperationalError:
                pass
            # previous users known by their legacy identity (the e-mail is recorded in LEGACY_KNOWN_USERS).
            # Only the primary e-mail: a reset link sent to an alias would hand the account to whoever reads that
            # mailbox (a shared contact@ address, a domain the user does not control). Aliases stay sign-in names.
            legacy = self._resolve_legacy_user(clean)
            if legacy is not None and str(legacy.get("email", "")).lower() == clean:
                by_handle = self._conn.execute(
                    "SELECT account_id FROM accounts WHERE lower(handle)=lower(?) LIMIT 1", (str(legacy.get("handle", "")),)
                ).fetchone()
                if by_handle is not None:
                    return str(by_handle["account_id"])
        return None

    def create_password_reset(self, account_id: str, now: float | None = None) -> str:
        """Issue a single-use reset token for ``account_id`` (256 bits, stored only as an HMAC, valid 30 minutes).
        Earlier unused tokens of the account are revoked."""
        now = time.time() if now is None else now
        token = secrets.token_urlsafe(32)
        with self._tx() as conn:
            self._ensure_auth_v32_tables(conn)
            if conn.execute("SELECT 1 FROM accounts WHERE account_id=?", (account_id,)).fetchone() is None:
                raise UnknownAccount(account_id)
            conn.execute("DELETE FROM password_resets WHERE account_id=? AND used_utc IS NULL", (account_id,))
            conn.execute(
                "INSERT INTO password_resets(token_hmac, account_id, created_utc, expires_utc) VALUES (?,?,?,?)",
                (self._hmac_hex(f"reset:{token}"), account_id, now, now + self.PASSWORD_RESET_TTL_S),
            )
        return token

    def consume_password_reset(self, token: str, new_password: str, now: float | None = None) -> str:
        """Set ``new_password`` for the account that owns a valid, unused, unexpired ``token``; mark it used and rotate the
        account's API key so every earlier session and key stops working. Returns the account id.

        ``InvalidCredentials`` for an unknown, used or expired token; ``ValueError`` for a weak password (the token is then
        left unused)."""
        now = time.time() if now is None else now
        if not isinstance(new_password, str) or len(new_password) < 12 or len(new_password) > 256:
            raise ValueError("password must be 12 to 256 characters")
        if not isinstance(token, str) or not (20 <= len(token) <= 128):
            raise InvalidCredentials("This reset link is invalid or has expired.")
        token_hmac = self._hmac_hex(f"reset:{token}")
        with self._tx() as conn:
            self._ensure_auth_v32_tables(conn)
            row = conn.execute(
                "SELECT account_id, expires_utc, used_utc FROM password_resets WHERE token_hmac=?", (token_hmac,)
            ).fetchone()
            if row is None or row["used_utc"] is not None or float(row["expires_utc"]) < now:
                raise InvalidCredentials("This reset link is invalid or has expired.")
            account_id = str(row["account_id"])
            conn.execute("UPDATE password_resets SET used_utc=? WHERE token_hmac=?", (now, token_hmac))
        self.set_password(account_id, new_password)
        self.rotate_key(account_id)
        return account_id

    def link_identity(self, account_id: str, provider: str, subject: str) -> None:
        """Link a provider identity (already verified by the caller) to ``account_id`` so that signing in with the
        provider opens that account. The caller must have proved ``account_id`` (its hm-... key).

        ``HandleTaken`` if the identity is linked to another account or already owns a provider account of its own."""
        if provider not in self._identity_providers and provider != "google":
            raise ValueError(f"unknown identity provider {provider!r}")
        subject_hmac = self._hmac_hex(f"{provider}:{subject}")
        own_handle = f"{provider}.{subject_hmac[:32]}"
        with self._tx() as conn:
            self._ensure_auth_v32_tables(conn)
            if conn.execute("SELECT 1 FROM accounts WHERE account_id=?", (account_id,)).fetchone() is None:
                raise UnknownAccount(account_id)
            existing = conn.execute("SELECT account_id FROM identity_links WHERE subject_hmac=?", (subject_hmac,)).fetchone()
            if existing is not None:
                if str(existing["account_id"]) == account_id:
                    return
                raise HandleTaken("this identity is already linked to another account")
            if conn.execute("SELECT 1 FROM accounts WHERE handle=?", (own_handle,)).fetchone() is not None:
                raise HandleTaken("this identity already has its own account; sign in with it")
            conn.execute(
                "INSERT INTO identity_links(subject_hmac, provider, account_id, linked_utc) VALUES (?,?,?,?)",
                (subject_hmac, provider, account_id, time.time()),
            )

    def set_password(self, account_id: str, password: str) -> None:
        """Set the password of ``account_id`` in the modern format (PBKDF2-HMAC-SHA256, 600,000 iterations).

        The caller must already have proved the account (its own API key); this method does not authorise.
        ``UnknownAccount`` if absent, ``ValueError`` if the password is shorter than 12 characters."""
        if not isinstance(password, str) or len(password) < 12 or len(password) > 256:
            raise ValueError("password must be 12 to 256 characters")
        stored = modern_password_hash(password)
        with self._tx() as conn:
            if conn.execute("SELECT 1 FROM accounts WHERE account_id=?", (account_id,)).fetchone() is None:
                raise UnknownAccount(account_id)
            conn.execute("UPDATE accounts SET password_hash=? WHERE account_id=?", (stored, account_id))

    def _upgrade_password_hash(self, conn: sqlite3.Connection, row: sqlite3.Row, password: str) -> None:
        """After a successful check, store the password in the modern format if it is not already (legacy users migrate
        silently on their next sign-in). Only ever called with a password that has just been verified for ``row``."""
        if "password_hash" not in row.keys() or not password:
            return
        current = str(row["password_hash"] or "")
        if current.startswith(MODERN_HASH_PREFIX):
            return
        conn.execute("UPDATE accounts SET password_hash=? WHERE account_id=?", (modern_password_hash(password), str(row["account_id"])))

    @staticmethod
    def _resolve_legacy_user(identifier: str) -> dict[str, Any] | None:
        raw = identifier.strip()
        low = raw.lstrip("@").lower()
        norm_underscore = low.replace("-", "_")
        for canonical_key, meta in LEGACY_KNOWN_USERS.items():
            aliases_low = {str(a).lower() for a in meta.get("aliases", ())}
            aliases_stripped = {str(a).lstrip("@").lower() for a in meta.get("aliases", ())}
            if (
                low == canonical_key.lower()
                or norm_underscore == canonical_key.lower().replace("-", "_")
                or raw.lower() in aliases_low
                or low in aliases_stripped
                or low == str(meta.get("email", "")).lower()
            ):
                return meta
        return None

    def _issue_or_reuse_key(self, conn: sqlite3.Connection, account_id: str) -> str:
        cached = self._active_key_cache.get(account_id)
        row = conn.execute("SELECT handle, key_hash FROM accounts WHERE account_id=?", (account_id,)).fetchone()
        if cached and row is not None and hmac.compare_digest(str(row["key_hash"]), self._hmac_hex(cached)):
            return cached
        new_key = "hm-" + secrets.token_urlsafe(32)  # never a pinned or published key
        conn.execute("UPDATE accounts SET key_hash=? WHERE account_id=?", (self._hmac_hex(new_key), account_id))
        self._active_key_cache[account_id] = new_key
        return new_key

    def register_with_credentials(
        self,
        handle: str,
        password: str = "",
        role: str = "prosumer",
        *,
        email: str = "",
    ) -> tuple[str, str, bool]:
        """Register a new account with handle + password (or restore/bind password on an existing legacy account).

        Returns ``(account_id, api_key, created)``.
        """
        if role not in ROLES or role == "admin":
            role = "prosumer"
        cleaned_handle = handle.strip().lstrip("@")
        if "@" in cleaned_handle and not email:
            email = cleaned_handle
            cleaned_handle = cleaned_handle.split("@")[0]
        clean_email = email.strip().lower()[:128] if email else None
        if clean_email and 0 < len(cleaned_handle) < 3 and cleaned_handle.lower() == clean_email.split("@")[0].lower():
            cleaned_handle = f"{cleaned_handle}_user"
        normalised = normalise_identity(cleaned_handle)
        if normalised.startswith(tuple(f"{provider}." for provider in sorted(self._identity_providers))):
            raise ReservedHandle(f"handle prefix is reserved: {normalised}")
        account_id = self._hmac_hex(normalised)[:32]
        pwd_hash = modern_password_hash(password) if password else None

        with self._tx() as conn:
            candidate_rows: list[sqlite3.Row] = []

            def _add_reg_candidate(r: sqlite3.Row | None) -> None:
                if r is not None and all(str(x["account_id"]) != str(r["account_id"]) for x in candidate_rows):
                    candidate_rows.append(r)

            if clean_email:
                _add_reg_candidate(
                    conn.execute(
                        "SELECT * FROM accounts WHERE lower(email)=lower(?)",
                        (clean_email,),
                    ).fetchone()
                )
                try:
                    for ehash in (self._hmac_hex(f"email:{clean_email.lower()}"), self._hmac_hex(clean_email.lower())):
                        _add_reg_candidate(
                            conn.execute(
                                "SELECT a.* FROM credentials c JOIN accounts a ON a.account_id = c.account_id WHERE c.email_hash=?",
                                (ehash,),
                            ).fetchone()
                        )
                except sqlite3.OperationalError:
                    pass
            _add_reg_candidate(
                conn.execute(
                    "SELECT * FROM accounts WHERE account_id=? OR lower(handle)=lower(?)",
                    (account_id, normalised),
                ).fetchone()
            )
            legacy_reg = self._resolve_legacy_user(cleaned_handle) or (
                self._resolve_legacy_user(clean_email) if clean_email else None
            )
            if legacy_reg is not None:
                leg_h = str(legacy_reg.get("handle") or "")
                if leg_h:
                    _add_reg_candidate(
                        conn.execute(
                            "SELECT * FROM accounts WHERE lower(handle)=lower(?)",
                            (leg_h,),
                        ).fetchone()
                    )

            if candidate_rows:
                # An existing handle/email is returned ONLY to a caller who proves it with the account's own password.
                if not password:
                    raise HandleTaken(f"handle already registered: {normalised}")
                for cand in candidate_rows:
                    has_pwd, matched_pwd = self._verify_row_password(
                        conn,
                        cand,
                        password,
                        email_hint=clean_email or "",
                    )
                    if has_pwd and matched_pwd:
                        self._upgrade_password_hash(conn, cand, password)
                        existing_id = str(cand["account_id"])
                        api_key = self._issue_or_reuse_key(conn, existing_id)
                        return existing_id, api_key, False
                raise HandleTaken(f"handle already registered: {normalised}")

            api_key = "hm-" + secrets.token_urlsafe(32)
            conn.execute(
                "INSERT INTO accounts(account_id, handle, role, key_hash, created_utc, max_price_per_1k, is_test, kind, password_hash, email) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    account_id,
                    normalised,
                    role,
                    self._hmac_hex(api_key),
                    time.time(),
                    DEFAULT_MAX_PRICE_PER_1K,
                    0,
                    KIND_USER,
                    pwd_hash,
                    clean_email,
                ),
            )
            self._active_key_cache[account_id] = api_key
        return account_id, api_key, True

    def login_with_credentials(
        self,
        identifier: str,
        password: str = "",
        *,
        api_key_hint: str = "",
        auto_restore_previous: bool = True,
    ) -> tuple[Account, str, bool]:
        """Log in an existing or returning V1/V2 user with handle/email + password or existing API key.

        Returns ``(Account, api_key, restored_or_created)``.
        """
        ident = identifier.strip()
        pwd = password.strip()
        hint = api_key_hint.strip()

        # 1. Direct hm-... API key login (in identifier, password, or api_key_hint)
        for candidate_key in (ident, hint, pwd):
            if candidate_key.startswith("hm-"):
                acct = self.authenticate(candidate_key)
                if acct is not None:
                    if candidate_key != ident and ident:
                        ident_norm = ident.lstrip("@").lower()
                        if ident_norm not in (acct.handle.lower(), acct.account_id.lower()):
                            legacy_ident = self._resolve_legacy_user(ident)
                            legacy_match = (
                                legacy_ident is not None
                                and str(legacy_ident.get("handle", "")).lower() == acct.handle.lower()
                            )
                            if not legacy_match:
                                with self._lock:
                                    email_row = self._conn.execute(
                                        "SELECT email FROM accounts WHERE account_id=?",
                                        (acct.account_id,),
                                    ).fetchone()
                                stored_email = str(email_row["email"] or "").lower() if email_row else ""
                                if not stored_email or ident_norm != stored_email:
                                    continue
                    self._active_key_cache[acct.account_id] = candidate_key
                    return acct, candidate_key, False

        # 2. Check legacy V1/V2 user mapping (handles, @handles, emails, or hm_live_... tokens)
        legacy = self._resolve_legacy_user(ident)  # maps a legacy alias to its handle only; it is never a credential
        lookup_handle = str(legacy["handle"]) if legacy else ident.lstrip("@")
        if "@" in lookup_handle and not legacy:
            # Might be an email address stored in accounts.email or handle prefix
            email_candidate = lookup_handle.lower()
        else:
            email_candidate = str(legacy.get("email", "")).lower() if legacy else ""

        try:
            normalised = normalise_identity(lookup_handle.split("@")[0] if "@" in lookup_handle else lookup_handle)
        except Exception:
            normalised = ""

        with self._tx() as conn:
            candidate_rows: list[sqlite3.Row] = []

            def _add_candidate(r: sqlite3.Row | None) -> None:
                if r is not None and all(str(x["account_id"]) != str(r["account_id"]) for x in candidate_rows):
                    candidate_rows.append(r)

            email_candidates = [email_candidate] if email_candidate else []
            if "@" in ident and not ident.strip().startswith("@"):
                raw_em = ident.strip().lower()
                if raw_em not in email_candidates:
                    email_candidates.append(raw_em)
            for em_cand in email_candidates:
                _add_candidate(
                    conn.execute(
                        "SELECT * FROM accounts WHERE lower(email)=lower(?)",
                        (em_cand,),
                    ).fetchone()
                )
            if normalised:
                candidate_id = self._hmac_hex(normalised)[:32]
                _add_candidate(
                    conn.execute(
                        "SELECT * FROM accounts WHERE account_id=? OR lower(handle)=lower(?)",
                        (candidate_id, normalised),
                    ).fetchone()
                )
                alt = normalised.replace("-", "_") if "-" in normalised else normalised.replace("_", "-")
                _add_candidate(
                    conn.execute(
                        "SELECT * FROM accounts WHERE lower(handle)=lower(?)",
                        (alt,),
                    ).fetchone()
                )
            if email_candidate or "@" in ident:
                em_lookup = (email_candidate or ident.strip()).lower()
                try:
                    for ehash in (self._hmac_hex(f"email:{em_lookup}"), self._hmac_hex(em_lookup)):
                        _add_candidate(
                            conn.execute(
                                "SELECT a.* FROM credentials c JOIN accounts a ON a.account_id = c.account_id WHERE c.email_hash=?",
                                (ehash,),
                            ).fetchone()
                        )
                except sqlite3.OperationalError:
                    pass

            if candidate_rows:
                any_has_pwd = False
                for cand in candidate_rows:
                    has_pwd, matched_pwd = self._verify_row_password(
                        conn,
                        cand,
                        password,
                        email_hint=email_candidate or (ident if "@" in ident else ""),
                    )
                    if has_pwd:
                        any_has_pwd = True
                    if has_pwd and matched_pwd:
                        self._upgrade_password_hash(conn, cand, password)
                        acct_obj = self._row_account(cand)
                        api_key = self._issue_or_reuse_key(conn, acct_obj.account_id)
                        return acct_obj, api_key, False
                if not any_has_pwd:
                    # A handle-only or Google/OIDC account has no password to check: knowing its handle proves nothing, and
                    # binding the caller's password here would hand the account to whoever asks first.
                    raise InvalidCredentials(
                        "This account has no password: sign in with your hm-... API key or with the provider you signed up with."
                    )
                if not pwd:
                    raise InvalidCredentials("Password is required for this account.")
                raise InvalidCredentials("Invalid username or password.")

        # 3. Unknown account: login never creates one (it used to "restore" it, with a starter grant, for any handle asked
        #    for). The store is replicated, so a real account does not vanish; new users register. ``auto_restore_previous``
        #    is kept for callers' compatibility and ignored.
        del auto_restore_previous
        raise InvalidCredentials("Account not found.")

    def authenticate(self, api_key: str) -> Account | None:
        """Return the account owning ``api_key`` or ``None``; hashes are compared in constant time.

        Only keys stored (as HMAC digests) in the database authenticate. A key that was ever published is refused even if a
        stored row still carries its digest (see ``BURNED_KEY_SHA256``), so publishing a fix is enough to revoke it."""
        if not isinstance(api_key, str) or not api_key.startswith("hm-"):
            return None
        if hashlib.sha256(api_key.encode("utf-8")).hexdigest() in BURNED_KEY_SHA256:
            return None
        digest = self._hmac_hex(api_key)
        with self._lock:
            row = self._conn.execute("SELECT * FROM accounts WHERE key_hash=?", (digest,)).fetchone()
        if row is not None and hmac.compare_digest(str(row["key_hash"]), digest):
            return self._row_account(row)
        return None

    def rotate_key(self, account_id: str) -> str:
        """Issue a fresh key for ``account_id`` and invalidate every earlier one (admin recovery). ``UnknownAccount`` if absent."""
        new_key = "hm-" + secrets.token_urlsafe(32)
        with self._tx() as conn:
            if conn.execute("SELECT 1 FROM accounts WHERE account_id=?", (account_id,)).fetchone() is None:
                raise UnknownAccount(account_id)
            conn.execute("UPDATE accounts SET key_hash=? WHERE account_id=?", (self._hmac_hex(new_key), account_id))
        self._active_key_cache[account_id] = new_key
        return new_key

    def get_account(self, account_id: str) -> Account | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM accounts WHERE account_id=?", (account_id,)).fetchone()
        return None if row is None else self._row_account(row)

    def consumer_max_prices(self) -> dict[str, float]:
        """Declared max price of every non-system, non-test account that may consume (everything but pure producers)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT account_id, max_price_per_1k FROM accounts WHERE role != 'producer' AND account_id NOT LIKE 'sys:%' "
                "AND kind = 'user' ORDER BY account_id"
            ).fetchall()
        return {str(r["account_id"]): float(r["max_price_per_1k"]) for r in rows}

    def funded_consumer_bids(self, expected_tokens: int, active_since: float | None = None) -> dict[str, float]:
        """Effective bids of accounts that can actually pay: ``min(max_price, balance * 1000 / expected_tokens)``.

        Accounts with a non-positive balance are omitted, so anonymous zero-balance sybils cannot move the price,
        and a funded account cannot bid above what its balance could pay for one ``expected_tokens`` request.
        With ``active_since`` set, only accounts with a usage row or a hold at or after that time bid: every sign-up
        is funded by the starter grant, so without it idle accounts that once raised their max price keep the
        clearing price above a new account's default max price and its first request is refused.
        Test and probe accounts (see :meth:`set_kind`) never bid, whatever their balance, price or activity.
        """
        tokens = max(1, int(expected_tokens))
        with self._lock:
            active: set[str] | None = None
            if active_since is not None:
                since = _finite(active_since, "active_since")
                active = {str(r[0]) for r in self._conn.execute(
                    "SELECT consumer_id FROM usage WHERE utc >= ? UNION SELECT account_id FROM holds WHERE utc >= ?",
                    (since, since),
                ).fetchall()}
            rows = self._conn.execute(
                "SELECT a.account_id AS account_id, a.max_price_per_1k AS price, COALESCE(SUM(l.delta), 0.0) AS bal "
                "FROM accounts a LEFT JOIN ledger l ON l.account_id = a.account_id "
                "WHERE a.role != 'producer' AND a.account_id NOT LIKE 'sys:%' AND a.kind = 'user' "
                "GROUP BY a.account_id ORDER BY a.account_id"
            ).fetchall()
        bids: dict[str, float] = {}
        for row in rows:
            balance = float(row["bal"])
            if balance > 0.0 and (active is None or str(row["account_id"]) in active):
                bids[str(row["account_id"])] = min(float(row["price"]), balance * 1000.0 / tokens)
        return bids

    def set_max_price(self, account_id: str, max_price_per_1k: float) -> None:
        price = _finite(max_price_per_1k, "max_price_per_1k")
        if price <= 0:
            raise ValueError("max_price_per_1k must be positive")
        with self._tx() as conn:
            cur = conn.execute("UPDATE accounts SET max_price_per_1k=? WHERE account_id=?", (price, account_id))
            if cur.rowcount != 1:
                raise UnknownAccount(account_id)

    def set_kind(self, account_id: str, kind: str) -> None:
        """Set an account's kind ('user', 'test' or 'probe'). Raises :class:`UnknownAccount` for an unknown or system id."""
        kind = _check_kind(kind)
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE accounts SET kind=?, is_test=? WHERE account_id=? AND account_id NOT LIKE 'sys:%'",
                (kind, int(kind != KIND_USER), account_id),
            )
            if cur.rowcount != 1:
                raise UnknownAccount(account_id)

    def set_test_flag(self, account_id: str, is_test: bool) -> None:
        """Mark (or unmark) an account as a test account; the older boolean spelling of :meth:`set_kind`."""
        self.set_kind(account_id, "test" if is_test else KIND_USER)

    def non_user_account_ids(self) -> frozenset[str]:
        """Ids of every test or probe account: their bids and their supply stay out of pricing."""
        with self._lock:
            rows = self._conn.execute("SELECT account_id FROM accounts WHERE kind != 'user'").fetchall()
        return frozenset(str(r[0]) for r in rows)

    def user_counts(self, since: float) -> dict[str, dict[str, int]]:
        """Real users, test accounts and probe accounts counted apart: ``total``, ``created`` and ``active`` (a usage row or a hold) at or after ``since``.

        System accounts are not users and are never counted.
        """
        cutoff = _finite(since, "since")
        counts = {name: {"total": 0, "created": 0, "active": 0} for name in ("real", "test", "probe")}
        with self._lock:
            active = {str(r[0]) for r in self._conn.execute(
                "SELECT consumer_id FROM usage WHERE utc >= ? UNION SELECT account_id FROM holds WHERE utc >= ?", (cutoff, cutoff),
            ).fetchall()}
            rows = self._conn.execute("SELECT account_id, kind, created_utc FROM accounts WHERE account_id NOT LIKE 'sys:%'").fetchall()
        for row in rows:
            bucket = counts["real" if row["kind"] == KIND_USER else str(row["kind"])]
            bucket["total"] += 1
            bucket["created"] += float(row["created_utc"]) >= cutoff
            bucket["active"] += str(row["account_id"]) in active
        return counts

    def claim_starter_slot(self, client_ip: str, now_utc: float, cap: int, window_s: float = STARTER_WINDOW_S) -> bool:
        """Reserve one starter grant for ``client_ip`` unless ``cap`` were already given to it in the last ``window_s``.

        Only a salted keyed hash of the address is stored (HMAC with the store secret), next to a timestamp; entries older
        than the window are deleted on every call. The raw address is never written or logged.
        """
        now = _finite(now_utc, "now_utc")
        digest = self._hmac_hex("starter-ip:" + client_ip)
        with self._tx() as conn:
            conn.execute("DELETE FROM starter_grant_ips WHERE utc <= ?", (now - window_s,))
            used = int(conn.execute("SELECT COUNT(*) FROM starter_grant_ips WHERE ip_hash=?", (digest,)).fetchone()[0])
            if used >= cap:
                return False
            conn.execute("INSERT INTO starter_grant_ips(ip_hash, utc) VALUES (?,?)", (digest, now))
        return True

    # ------------------------------------------------------------------ ledger
    def balance(self, account_id: str) -> float:
        with self._lock:
            return self._balance(self._conn, account_id)

    def grant(self, account_id: str, amount: float, ref: str) -> None:
        """Admin mint: the only operation that creates HMT."""
        value = _finite(amount, "amount")
        if value <= 0:
            raise ValueError("grant amount must be positive")
        with self._tx() as conn:
            if conn.execute("SELECT 1 FROM accounts WHERE account_id=?", (account_id,)).fetchone() is None:
                raise UnknownAccount(account_id)
            self._append(conn, account_id, value, "grant", ref, time.time())

    def total_minted(self) -> float:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(SUM(delta), 0.0) AS m FROM ledger WHERE kind='grant'").fetchone()
        return float(row["m"])

    def total_balances(self) -> float:
        """Sum of every balance, system accounts included (equals ``total_minted()`` unless the ledger is corrupt)."""
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(SUM(delta), 0.0) AS s FROM ledger").fetchone()
        return float(row["s"])

    def system_account_balances(self) -> dict[str, float]:
        """Balance of each system account (``sys:validators``, ``sys:burn``); burned HMT is not in circulation."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT account_id, COALESCE(SUM(delta), 0.0) AS s FROM ledger WHERE account_id IN (?, ?) GROUP BY account_id",
                SYSTEM_ACCOUNTS,
            ).fetchall()
        found = {str(r["account_id"]): float(r["s"]) for r in rows}
        return {acct: found.get(acct, 0.0) for acct in SYSTEM_ACCOUNTS}

    def total_in_circulation(self) -> float:
        """HMT held by non-system accounts: total balances minus the burn and validator pools (IP-175)."""
        return self.total_balances() - sum(self.system_account_balances().values())

    def min_balance(self) -> float:
        """Smallest balance over all accounts that appear in the ledger (0.0 when the ledger is empty)."""
        with self._lock:
            rows = self._conn.execute("SELECT SUM(delta) AS b FROM ledger GROUP BY account_id").fetchall()
        return min((float(r["b"]) for r in rows), default=0.0)

    def verify_chain(self) -> bool:
        """Recompute every hash; ``False`` if any row was altered, removed, reordered or re-linked."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, account_id, delta, kind, ref, prev_hash, entry_hash, utc FROM ledger ORDER BY seq"
            ).fetchall()
        prev = GENESIS_HASH
        expected_seq = 1
        for row in rows:
            seq = int(row["seq"])
            if seq != expected_seq or str(row["prev_hash"]) != prev:
                return False
            canonical = _canonical_row(seq, str(row["account_id"]), float(row["delta"]), str(row["kind"]), str(row["ref"]), float(row["utc"]))
            digest = _entry_hash(prev, canonical)
            if not hmac.compare_digest(digest, str(row["entry_hash"])):
                return False
            prev = digest
            expected_seq += 1
        return True

    # ------------------------------------------------------------------ escrow
    def hold(self, request_id: str, account_id: str, amount: float, *, max_inflight: int = MAX_INFLIGHT_HOLDS,
             ttl_s: float = HOLD_TTL_S, now_utc: float | None = None) -> None:
        """Escrow ``amount`` from the account (debit it, credit ``sys:escrow``) in one transaction.

        Raises :class:`InsufficientBalance` if the balance cannot cover it (balances already net of other holds, so
        concurrent requests cannot spend one balance twice) and :class:`TooManyHolds` beyond ``max_inflight`` active
        holds. Holds older than ``ttl_s`` seconds are released first, so a request that never settled cannot lock
        funds forever.
        """
        value = _finite(amount, "amount")
        if value < 0:
            raise ValueError("hold amount must be non-negative")
        now = time.time() if now_utc is None else float(now_utc)
        with self._tx() as conn:
            if conn.execute("SELECT 1 FROM accounts WHERE account_id=?", (account_id,)).fetchone() is None:
                raise UnknownAccount(account_id)
            stale = conn.execute(
                "SELECT request_id FROM holds WHERE account_id=? AND state='active' AND utc < ?", (account_id, now - ttl_s)
            ).fetchall()
            for row in stale:
                self._release(conn, str(row["request_id"]), now)
            active = conn.execute("SELECT COUNT(*) AS n FROM holds WHERE account_id=? AND state='active'", (account_id,)).fetchone()
            if int(active["n"]) >= max_inflight:
                raise TooManyHolds(f"{active['n']} in-flight holds")
            if conn.execute("SELECT 1 FROM holds WHERE request_id=?", (request_id,)).fetchone() is not None:
                raise DuplicateRequest(request_id)
            balance = self._balance(conn, account_id)
            if balance < value:
                raise InsufficientBalance(f"balance {balance:.9f} < hold {value:.9f}")
            ref = f"req:{request_id}"
            self._append(conn, account_id, -value, "hold", ref, now)
            self._append(conn, SYS_ESCROW, value, "hold", ref, now)
            conn.execute("INSERT INTO holds VALUES (?,?,?,?,'active')", (request_id, account_id, value, now))

    @classmethod
    def _release(cls, conn: sqlite3.Connection, request_id: str, now: float) -> float | None:
        row = conn.execute("SELECT account_id, amount FROM holds WHERE request_id=? AND state='active'", (request_id,)).fetchone()
        if row is None:
            return None
        amount = float(row["amount"])
        ref = f"req:{request_id}"
        cls._append(conn, SYS_ESCROW, -amount, "hold_release", ref, now)
        cls._append(conn, str(row["account_id"]), amount, "hold_release", ref, now)
        conn.execute("UPDATE holds SET state='released' WHERE request_id=?", (request_id,))
        return amount

    def release_hold(self, request_id: str) -> bool:
        """Return an unsettled hold to its account. Idempotent: ``False`` when there is nothing to release."""
        with self._tx() as conn:
            return self._release(conn, request_id, time.time()) is not None

    def active_hold_count(self, account_id: str) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM holds WHERE account_id=? AND state='active'", (account_id,)).fetchone()
        return int(row["n"])

    def settle(
        self,
        request_id: str,
        consumer_id: str,
        producer_id: str,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        billed_tokens: int,
        price_per_1k: float,
        fee: FeeLike | float | None = None,
        burn_share: float | None = None,
    ) -> Settlement:
        """Atomically debit the consumer and credit producer, ``sys:validators`` and ``sys:burn``.

        ``fee`` is a FeePolicy-like object (``validator_share``/``burn_share`` attributes), or a plain float
        ``validator_share`` with ``burn_share`` given separately. ``None`` selects the 0.10 / 0.05 defaults.
        """
        if fee is None:
            validator_share, burn = DEFAULT_VALIDATOR_SHARE, DEFAULT_BURN_SHARE
        elif isinstance(fee, (int, float)):
            validator_share = float(fee)
            burn = DEFAULT_BURN_SHARE if burn_share is None else float(burn_share)
        else:
            validator_share, burn = float(fee.validator_share), float(fee.burn_share)
        _finite(validator_share, "validator_share")
        _finite(burn, "burn_share")
        if validator_share < 0 or burn < 0 or validator_share + burn >= 1.0:
            raise ValueError("fee shares must be non-negative and sum to less than 1")
        price = _finite(price_per_1k, "price_per_1k")
        if price < 0:
            raise ValueError("price_per_1k must be non-negative")
        if min(prompt_tokens, completion_tokens, billed_tokens) < 0:
            raise ValueError("token counts must be non-negative")
        now = time.time()
        with self._tx() as conn:
            for acct in (consumer_id, producer_id):
                if conn.execute("SELECT 1 FROM accounts WHERE account_id=?", (acct,)).fetchone() is None:
                    raise UnknownAccount(acct)
            if conn.execute("SELECT 1 FROM usage WHERE request_id=?", (request_id,)).fetchone() is not None:
                raise DuplicateRequest(request_id)
            hold_row = conn.execute("SELECT account_id FROM holds WHERE request_id=? AND state='active'", (request_id,)).fetchone()
            if hold_row is not None and str(hold_row["account_id"]) != consumer_id:
                # the escrow would go back to the holder while the named consumer is debited
                raise ValueError("hold belongs to a different account than the consumer being settled")
            held = self._release(conn, request_id, now)
            billed = int(billed_tokens)
            charge = price * billed / 1000.0
            if held is not None and charge > held:
                # the escrow is the ceiling: bill what it can pay for, never a free remainder
                billed = int(math.floor(held * 1000.0 / price)) if price > 0 else billed
                charge = min(price * billed / 1000.0, held)
                prompt_tokens = min(int(prompt_tokens), billed)
                completion_tokens = billed - int(prompt_tokens)
            validator_fee = charge * validator_share
            burn_amount = charge * burn
            producer_credit = charge - validator_fee - burn_amount
            balance = self._balance(conn, consumer_id)
            if balance < charge:
                raise InsufficientBalance(f"balance {balance:.9f} < charge {charge:.9f}")
            ref = f"req:{request_id}"
            self._append(conn, consumer_id, -charge, "debit", ref, now)
            self._append(conn, producer_id, producer_credit, "producer_credit", ref, now)
            self._append(conn, SYS_VALIDATORS, validator_fee, "validator_fee", ref, now)
            self._append(conn, SYS_BURN, burn_amount, "burn", ref, now)
            conn.execute(
                "INSERT INTO usage VALUES (?,?,?,?,?,?,?,?,?,?)",
                (request_id, consumer_id, producer_id, model_id, int(prompt_tokens), int(completion_tokens), billed, price, charge, now),
            )
            remaining = self._balance(conn, consumer_id)
        return Settlement(request_id, charge, producer_credit, validator_fee, burn_amount, remaining, billed)

    def recent_usage(self, account_id: str, limit: int = 20) -> list[dict[str, object]]:
        """Most recent usage rows where the account was consumer or producer."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM usage WHERE consumer_id=? OR producer_id=? ORDER BY utc DESC, rowid DESC LIMIT ?",
                (account_id, account_id, int(limit)),
            ).fetchall()
        return [{key: row[key] for key in row.keys()} for row in rows]

    # ------------------------------------------------------------------ producers
    def upsert_producer(
        self,
        account_id: str,
        endpoint_url: str,
        models: Sequence[Mapping[str, str]],
        cost_per_1k: float,
        capacity_1k: float,
        execution_class: str = "unknown",
        now_utc: float | None = None,
        endpoint_token: str | None = None,
        residency: Mapping[str, Any] | None = None,
        replace_endpoints: bool = False,
    ) -> int:
        """Insert or refresh ONE endpoint of a producer account; doubles as the heartbeat. Returns how many endpoints the account now advertises.

        An account may advertise several endpoints (several GPUs or servers, each with its own models, cost and capacity): endpoints are keyed
        by ``(account, endpoint_url)``, so a heartbeat refreshes only its own endpoint and never evicts the others unless ``replace_endpoints=True``.
        At most ``MAX_ENDPOINTS_PER_ACCOUNT`` per account (``TooManyEndpoints``); endpoints silent for a day are forgotten first.

        ``endpoint_token`` is the bearer secret the gateway presents to the producer's own server so that only the
        gateway can use it; a heartbeat without one clears any earlier token.

        ``residency`` is the validated, clamped residency report (see ``ProducerRecord.residency``); a heartbeat without one clears the earlier report.
        """
        cost = _finite(cost_per_1k, "cost_per_1k")
        capacity = _finite(capacity_1k, "capacity_1k")
        if cost < 0 or capacity < 0:
            raise ValueError("cost_per_1k and capacity_1k must be non-negative")
        pairs = [{"id": str(m["id"]), "local_name": str(m.get("local_name", m["id"]))} for m in models]
        stamp = time.time() if now_utc is None else float(now_utc)
        with self._tx() as conn:
            row = conn.execute("SELECT role FROM accounts WHERE account_id=?", (account_id,)).fetchone()
            if row is None:
                raise UnknownAccount(account_id)
            if str(row["role"]) not in PRODUCER_ROLES:
                raise ValueError("account role cannot produce")
            url = endpoint_url.rstrip("/")
            if replace_endpoints:
                conn.execute("DELETE FROM producer_endpoints WHERE account_id=? AND endpoint_url!=?", (account_id, url))
            else:
                conn.execute("DELETE FROM producer_endpoints WHERE account_id=? AND last_heartbeat_utc < ?", (account_id, stamp - STALE_ENDPOINT_PURGE_S))
            known = {str(r["endpoint_url"]) for r in conn.execute("SELECT endpoint_url FROM producer_endpoints WHERE account_id=?", (account_id,))}
            if url not in known and len(known) >= MAX_ENDPOINTS_PER_ACCOUNT:
                raise TooManyEndpoints(f"an account may advertise at most {MAX_ENDPOINTS_PER_ACCOUNT} endpoints")
            conn.execute(
                "INSERT INTO producer_endpoints(account_id, endpoint_url, models_json, cost_per_1k, capacity_1k, last_heartbeat_utc, "
                "execution_class, endpoint_token, residency_json) VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(account_id, endpoint_url) DO UPDATE SET "
                "models_json=excluded.models_json, cost_per_1k=excluded.cost_per_1k, "
                "capacity_1k=excluded.capacity_1k, last_heartbeat_utc=excluded.last_heartbeat_utc, "
                "execution_class=excluded.execution_class, endpoint_token=excluded.endpoint_token, residency_json=excluded.residency_json",
                (account_id, url, json.dumps(pairs, sort_keys=True), cost, capacity, stamp, execution_class, endpoint_token,
                 None if residency is None else json.dumps(residency, sort_keys=True)),
            )
            return len(known | {url})

    # ------------------------------------------------------------------ remote control (HM-S16-05)
    def set_producer_control(self, account_id: str, paused: bool, vram_cap_mib: int | None, now_utc: float | None = None) -> dict[str, Any]:
        """Replace the remote-control state of a producer account (pause flag and optional VRAM cap) and return it. Unknown account: ``UnknownAccount``."""
        if vram_cap_mib is not None and (isinstance(vram_cap_mib, bool) or not isinstance(vram_cap_mib, int) or vram_cap_mib < 1):
            raise ValueError("vram_cap_mib must be a positive integer or None")
        stamp = time.time() if now_utc is None else float(now_utc)
        with self._tx() as conn:
            if conn.execute("SELECT 1 FROM accounts WHERE account_id=?", (account_id,)).fetchone() is None:
                raise UnknownAccount(account_id)
            conn.execute(
                "INSERT INTO producer_control(account_id, paused, vram_cap_mib, updated_at, version) VALUES (?,?,?,?,1) "
                "ON CONFLICT(account_id) DO UPDATE SET paused=excluded.paused, vram_cap_mib=excluded.vram_cap_mib, "
                "updated_at=excluded.updated_at, version=producer_control.version+1",
                (account_id, 1 if paused else 0, vram_cap_mib, stamp),
            )
        control = self.producer_control(account_id)
        assert control is not None
        return control

    def producer_control(self, account_id: str) -> dict[str, Any] | None:
        """The stored control state of one account, or ``None`` when none was ever set (such an account behaves exactly as before)."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM producer_control WHERE account_id=?", (account_id,)).fetchone()
        return None if row is None else _control_dict(row)

    def _control_by_account(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM producer_control WHERE paused=1 OR vram_cap_mib IS NOT NULL").fetchall()
        return {str(row["account_id"]): _control_dict(row) for row in rows}

    def active_producers(self, model_id: str, now_utc: float, ttl_s: float = 120) -> list[ProducerRecord]:
        """One record per producer ACCOUNT serving ``model_id`` with at least one endpoint whose heartbeat is within ``ttl_s`` seconds of ``now_utc``.

        An account with several live endpoints for the model is one market participant: its record carries the summed capacity and the
        capacity-weighted mean cost, and ``endpoints`` lists the single-endpoint records the gateway dispatches to.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM producer_endpoints WHERE last_heartbeat_utc >= ? ORDER BY account_id, endpoint_url", (now_utc - ttl_s,)
            ).fetchall()
        controls = self._control_by_account()
        by_account: dict[str, list[ProducerRecord]] = {}
        for row in rows:
            control = controls.get(str(row["account_id"]))
            if control is not None and control["paused"]:
                continue  # remote pause: never selected and not counted as supply, whatever the agent does
            models = tuple((str(m["id"]), str(m["local_name"])) for m in json.loads(str(row["models_json"])))
            if all(public != model_id for public, _ in models):
                continue
            residency = _load_residency(row["residency_json"])
            capacity_1k = float(row["capacity_1k"])
            cap = None if control is None else control["vram_cap_mib"]
            if cap is not None and residency is not None and isinstance(residency.get("models"), dict):
                # remote VRAM cap: same clamp as the card check (a fresh copy is decoded per call, so changing it here is safe)
                capacity_1k, note = fit_loaded_models(residency["models"], cap, capacity_1k, "remote VRAM cap")
                if note is not None:
                    residency["capacity_note"] = note
            by_account.setdefault(str(row["account_id"]), []).append(
                ProducerRecord(
                    account_id=str(row["account_id"]),
                    endpoint_url=str(row["endpoint_url"]),
                    models=models,
                    cost_per_1k=float(row["cost_per_1k"]),
                    capacity_1k=capacity_1k,
                    last_heartbeat_utc=float(row["last_heartbeat_utc"]),
                    execution_class=str(row["execution_class"]),
                    endpoint_token=None if row["endpoint_token"] is None else str(row["endpoint_token"]),
                    residency=residency,
                )
            )
        out: list[ProducerRecord] = []
        for account_id in sorted(by_account):
            servers = by_account[account_id]
            if len(servers) == 1:
                out.append(servers[0])
                continue
            capacity = math.fsum(s.capacity_1k for s in servers)
            cost = math.fsum(s.cost_per_1k * s.capacity_1k for s in servers) / capacity if capacity > 0.0 else min(s.cost_per_1k for s in servers)
            classes = {s.execution_class for s in servers}
            first = servers[0]
            out.append(
                ProducerRecord(
                    account_id=account_id,
                    endpoint_url=first.endpoint_url,
                    models=first.models,
                    cost_per_1k=cost,
                    capacity_1k=capacity,
                    last_heartbeat_utc=max(s.last_heartbeat_utc for s in servers),
                    execution_class=first.execution_class if len(classes) == 1 else "mixed",
                    endpoint_token=first.endpoint_token,
                    endpoints=tuple(servers),
                )
            )
        return out

    def residency_summary(self, now_utc: float, ttl_s: float = 120) -> dict[str, bool]:
        """Per live model that at least one live endpoint reports residency for: whether any endpoint has it loaded. No producer identities."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT residency_json FROM producer_endpoints WHERE last_heartbeat_utc >= ? AND residency_json IS NOT NULL "
                "AND account_id NOT IN (SELECT account_id FROM producer_control WHERE paused=1)", (now_utc - ttl_s,)
            ).fetchall()
        out: dict[str, bool] = {}
        for row in rows:
            residency = _load_residency(row["residency_json"])
            models = residency.get("models") if residency else None
            if not isinstance(models, Mapping):
                continue
            for model_id, entry in models.items():
                if isinstance(entry, Mapping) and isinstance(entry.get("loaded"), bool):
                    out[str(model_id)] = out.get(str(model_id), False) or bool(entry["loaded"])
        return out

    def live_models(self, now_utc: float, ttl_s: float = 120) -> list[str]:
        """Sorted public model ids served by at least one producer whose heartbeat is within ``ttl_s`` seconds."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT models_json FROM producer_endpoints WHERE last_heartbeat_utc >= ? "
                "AND account_id NOT IN (SELECT account_id FROM producer_control WHERE paused=1)", (now_utc - ttl_s,)
            ).fetchall()
        found: set[str] = set()
        for row in rows:
            found.update(str(m["id"]) for m in json.loads(str(row["models_json"])))
        return sorted(found)

    def key_digest(self, text: str) -> str:
        """``HMAC-SHA256(secret, text)`` as hex: the digest stored for API keys and expected for the admin key."""
        return self._hmac_hex(text)

    # ------------------------------------------------------------------ usage capture & feedback (HM-S19-USAGE)
    def record_usage_telemetry(
        self,
        *,
        request_id: str,
        consumer_id: str,
        producer_id: str,
        requested_model: str,
        routed_model: str,
        routing_mode: str,
        task_domain: str,
        language: str,
        client_sdk: str,
        app_title: str,
        is_stream: bool,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        billed_tokens: int,
        charged_hmt: float,
        ttft_ms: float | None = None,
        tokens_per_s: float | None = None,
        now_utc: float | None = None,
    ) -> None:
        """Store privacy-preserving usage metadata for one settled request (never raw prompt text or IP)."""
        stamp = time.time() if now_utc is None else float(now_utc)
        lat = max(0.0, float(latency_ms)) if math.isfinite(latency_ms) else 0.0
        clean_ttft = (
            round(max(0.0, float(ttft_ms)), 3)
            if ttft_ms is not None and math.isfinite(ttft_ms)
            else None
        )
        if tokens_per_s is not None and math.isfinite(tokens_per_s):
            clean_tps: float | None = round(max(0.0, float(tokens_per_s)), 3)
        elif lat > 0.0 and int(completion_tokens) > 0:
            clean_tps = round(int(completion_tokens) / (lat / 1000.0), 3)
        else:
            clean_tps = None
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO usage_telemetry(request_id, consumer_id, producer_id, requested_model, "
                "routed_model, routing_mode, task_domain, language, client_sdk, app_title, is_stream, latency_ms, "
                "ttft_ms, tokens_per_s, prompt_tokens, completion_tokens, billed_tokens, charged_hmt, utc) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    str(request_id),
                    str(consumer_id),
                    str(producer_id),
                    str(requested_model)[:128],
                    str(routed_model)[:128],
                    str(routing_mode)[:32],
                    str(task_domain)[:64],
                    str(language)[:16],
                    str(client_sdk)[:64],
                    str(app_title)[:64],
                    1 if is_stream else 0,
                    lat,
                    clean_ttft,
                    clean_tps,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(billed_tokens),
                    float(charged_hmt),
                    stamp,
                ),
            )

    def record_usage_feedback(
        self,
        request_id: str,
        account_id: str,
        rating: int,
        comment: str = "",
        *,
        now_utc: float | None = None,
    ) -> dict[str, Any]:
        """Record a consumer's thumbs-up (+1) or thumbs-down (-1) rating on their own settled request."""
        if rating not in (-1, 1):
            raise ValueError("rating must be 1 or -1")
        stamp = time.time() if now_utc is None else float(now_utc)
        clean_comment = str(comment).strip()[:256]
        with self._tx() as conn:
            usage_row = conn.execute(
                "SELECT consumer_id, model_id FROM usage WHERE request_id=?",
                (request_id,),
            ).fetchone()
            if usage_row is None or str(usage_row["consumer_id"]) != account_id:
                raise KeyError(request_id)
            tel_row = conn.execute(
                "SELECT task_domain FROM usage_telemetry WHERE request_id=?",
                (request_id,),
            ).fetchone()
            domain = str(tel_row["task_domain"]) if tel_row is not None else "general_chat"
            conn.execute(
                "INSERT INTO usage_feedback(request_id, account_id, rating, task_domain, comment, utc) "
                "VALUES (?,?,?,?,?,?) ON CONFLICT(request_id) DO UPDATE SET "
                "rating=excluded.rating, comment=excluded.comment, utc=excluded.utc",
                (request_id, account_id, int(rating), domain, clean_comment, stamp),
            )
        return {
            "request_id": request_id,
            "account_id": account_id,
            "rating": int(rating),
            "task_domain": domain,
            "comment": clean_comment,
            "utc": stamp,
        }

    def usage_capture_summary(
        self,
        *,
        now_utc: float | None = None,
        window_s: float = 86_400.0,
        include_non_user: bool = False,
    ) -> dict[str, Any]:
        """Aggregate anonymized usage telemetry over the last ``window_s`` seconds."""
        from hivemind.router.usage_capture import compute_nocturnal_moe_workunit_weights

        now = time.time() if now_utc is None else float(now_utc)
        since = now - max(0.0, float(window_s))
        with self._lock:
            if include_non_user:
                rows = self._conn.execute(
                    "SELECT * FROM usage_telemetry WHERE utc >= ? ORDER BY utc DESC",
                    (since,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT t.* FROM usage_telemetry t JOIN accounts a ON a.account_id = t.consumer_id "
                    "WHERE t.utc >= ? AND a.kind = 'user' ORDER BY t.utc DESC",
                    (since,),
                ).fetchall()
            feedback_rows = self._conn.execute(
                "SELECT rating, task_domain FROM usage_feedback WHERE utc >= ?",
                (since,),
            ).fetchall()
            producer_acct_rows = self._conn.execute(
                "SELECT account_id, handle, role FROM accounts"
            ).fetchall()

        acct_meta: dict[str, tuple[str, str]] = {
            str(a["account_id"]): (str(a["handle"]), str(a["role"])) for a in producer_acct_rows
        }
        by_domain: dict[str, dict[str, Any]] = {}
        by_language: dict[str, int] = {}
        by_client_sdk: dict[str, int] = {}
        by_model: dict[str, dict[str, Any]] = {}
        by_routing_mode: dict[str, int] = {}
        by_producer: dict[str, dict[str, Any]] = {}
        by_producer_role: dict[str, dict[str, Any]] = {}
        domain_tokens: dict[str, int] = {}
        latencies: list[float] = []
        ttfts: list[float] = []
        tps_samples: list[float] = []
        total_tokens = 0
        total_hmt = 0.0
        stream_count = 0

        for r in rows:
            domain = str(r["task_domain"])
            lang = str(r["language"])
            sdk = str(r["client_sdk"])
            model = str(r["routed_model"])
            mode = str(r["routing_mode"])
            prod_id = str(r["producer_id"])
            prod_handle, prod_role = acct_meta.get(prod_id, (prod_id, "producer"))
            tokens = int(r["billed_tokens"])
            hmt = float(r["charged_hmt"])
            lat = float(r["latency_ms"])
            raw_ttft = r["ttft_ms"]
            raw_tps = r["tokens_per_s"]

            total_tokens += tokens
            total_hmt += hmt
            if int(r["is_stream"]):
                stream_count += 1
            latencies.append(lat)
            if raw_ttft is not None:
                ttfts.append(float(raw_ttft))
            if raw_tps is not None:
                tps_samples.append(float(raw_tps))

            d_entry = by_domain.setdefault(domain, {"requests": 0, "billed_tokens": 0})
            d_entry["requests"] += 1
            d_entry["billed_tokens"] += tokens
            domain_tokens[domain] = domain_tokens.get(domain, 0) + tokens

            by_language[lang] = by_language.get(lang, 0) + 1
            by_client_sdk[sdk] = by_client_sdk.get(sdk, 0) + 1
            by_routing_mode[mode] = by_routing_mode.get(mode, 0) + 1

            m_entry = by_model.setdefault(model, {"requests": 0, "billed_tokens": 0, "charged_hmt": 0.0})
            m_entry["requests"] += 1
            m_entry["billed_tokens"] += tokens
            m_entry["charged_hmt"] = round(m_entry["charged_hmt"] + hmt, 6)

            p_entry = by_producer.setdefault(
                prod_handle,
                {
                    "account_id": prod_id,
                    "handle": prod_handle,
                    "role": prod_role,
                    "requests": 0,
                    "billed_tokens": 0,
                    "charged_hmt": 0.0,
                },
            )
            p_entry["requests"] += 1
            p_entry["billed_tokens"] += tokens
            p_entry["charged_hmt"] = round(p_entry["charged_hmt"] + hmt, 6)

            pr_entry = by_producer_role.setdefault(
                prod_role,
                {"requests": 0, "billed_tokens": 0, "charged_hmt": 0.0},
            )
            pr_entry["requests"] += 1
            pr_entry["billed_tokens"] += tokens
            pr_entry["charged_hmt"] = round(pr_entry["charged_hmt"] + hmt, 6)

        latencies.sort()
        if latencies:
            p50 = latencies[int(0.50 * (len(latencies) - 1))]
            p95 = latencies[int(0.95 * (len(latencies) - 1))]
            mean_lat = sum(latencies) / len(latencies)
        else:
            p50, p95, mean_lat = 0.0, 0.0, 0.0

        ttfts.sort()
        if ttfts:
            ttft_p50 = ttfts[int(0.50 * (len(ttfts) - 1))]
            ttft_p95 = ttfts[int(0.95 * (len(ttfts) - 1))]
            ttft_mean = sum(ttfts) / len(ttfts)
        else:
            ttft_p50, ttft_p95, ttft_mean = 0.0, 0.0, 0.0
        mean_tps = sum(tps_samples) / len(tps_samples) if tps_samples else 0.0

        thumbs_up = sum(1 for f in feedback_rows if int(f["rating"]) == 1)
        thumbs_down = sum(1 for f in feedback_rows if int(f["rating"]) == -1)
        total_fb = thumbs_up + thumbs_down

        return {
            "object": "hivemind.usage_capture",
            "window_s": float(window_s),
            "total_requests": len(rows),
            "stream_requests": stream_count,
            "total_billed_tokens": total_tokens,
            "total_charged_hmt": round(total_hmt, 6),
            "by_task_domain": by_domain,
            "by_language": by_language,
            "by_client_sdk": by_client_sdk,
            "by_routed_model": by_model,
            "by_routing_mode": by_routing_mode,
            "by_producer": by_producer,
            "by_producer_role": by_producer_role,
            "latency_ms": {
                "p50": round(p50, 2),
                "p95": round(p95, 2),
                "mean": round(mean_lat, 2),
            },
            "ttft_ms": {
                "p50": round(ttft_p50, 2),
                "p95": round(ttft_p95, 2),
                "mean": round(ttft_mean, 2),
                "samples": len(ttfts),
            },
            "tokens_per_s": {
                "mean": round(mean_tps, 3),
                "samples": len(tps_samples),
            },
            "feedback": {
                "thumbs_up": thumbs_up,
                "thumbs_down": thumbs_down,
                "total_ratings": total_fb,
                "satisfaction_rate": round(thumbs_up / total_fb, 4) if total_fb > 0 else 1.0,
            },
            "nocturnal_moe_workunit_weights": compute_nocturnal_moe_workunit_weights(domain_tokens),
        }

    # ------------------------------------------------------------------ joint campaigns, poll & AMCP/Kafka bus (HM-S19-CAMPAIGNS)
    def record_campaign_poll_vote(
        self,
        *,
        account_id: str,
        participant_handle: str,
        participant_kind: str,
        subject_id: str,
        pledged_vram_gb: float = 0.0,
        availability_slot: str = "eu_evening_cet",
        comment: str = "",
        now_utc: float | None = None,
    ) -> dict[str, Any]:
        """Insert or update a participant's interest & VRAM pledge for one Subject Campaign."""
        stamp = time.time() if now_utc is None else float(now_utc)
        vram = max(0.0, min(float(pledged_vram_gb), 1024.0)) if math.isfinite(pledged_vram_gb) else 0.0
        clean_comment = str(comment).strip()[:256]
        with self._tx() as conn:
            previous = conn.execute(
                "SELECT participant_kind, pledged_vram_gb, availability_slot, comment FROM campaign_poll_votes WHERE account_id=? AND subject_id=?",
                (str(account_id), str(subject_id)[:64]),
            ).fetchone()
            changed = previous is None or (previous[0], previous[1], previous[2], previous[3]) != (str(participant_kind)[:32], vram, str(availability_slot)[:32], clean_comment)
            conn.execute(
                "INSERT INTO campaign_poll_votes(account_id, subject_id, participant_handle, participant_kind, "
                "pledged_vram_gb, availability_slot, comment, utc) VALUES (?,?,?,?,?,?,?,?) "
                "ON CONFLICT(account_id, subject_id) DO UPDATE SET "
                "participant_kind=excluded.participant_kind, pledged_vram_gb=excluded.pledged_vram_gb, "
                "availability_slot=excluded.availability_slot, comment=excluded.comment, utc=excluded.utc",
                (
                    str(account_id),
                    str(subject_id)[:64],
                    str(participant_handle)[:64],
                    str(participant_kind)[:32],
                    vram,
                    str(availability_slot)[:32],
                    clean_comment,
                    stamp,
                ),
            )
        return {
            "account_id": account_id,
            "subject_id": subject_id,
            "participant_handle": participant_handle,
            "participant_kind": participant_kind,
            "pledged_vram_gb": vram,
            "availability_slot": availability_slot,
            "comment": clean_comment,
            "utc": stamp,
            "changed": changed,  # False when an identical vote was re-sent: callers publish a bus event only for a real change
        }

    def list_campaign_poll_votes(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM campaign_poll_votes ORDER BY utc DESC").fetchall()
        return [{k: row[k] for k in row.keys()} for row in rows]

    def record_amcp_kafka_event(
        self,
        *,
        event_id: str,
        topic: str,
        event_type: str,
        sender_id: str,
        sender_kind: str,
        recipient_id: str,
        subject_id: str,
        correlation_id: str,
        payload: Mapping[str, Any],
        now_utc: float | None = None,
    ) -> None:
        stamp = time.time() if now_utc is None else float(now_utc)
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO amcp_kafka_events(event_id, topic, event_type, sender_id, sender_kind, "
                "recipient_id, subject_id, correlation_id, payload_json, utc) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    str(event_id)[:64],
                    str(topic)[:64],
                    str(event_type)[:64],
                    str(sender_id)[:64],
                    str(sender_kind)[:32],
                    str(recipient_id)[:64],
                    str(subject_id)[:64],
                    str(correlation_id)[:64],
                    json.dumps(dict(payload), sort_keys=True)[:4096],
                    stamp,
                ),
            )

    def list_amcp_kafka_events(self, topic: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        lim = max(1, min(int(limit), 200))
        with self._lock:
            if topic:
                rows = self._conn.execute(
                    "SELECT * FROM amcp_kafka_events WHERE topic=? ORDER BY utc DESC LIMIT ?",
                    (str(topic), lim),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM amcp_kafka_events ORDER BY utc DESC LIMIT ?",
                    (lim,),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = {k: r[k] for k in r.keys() if k != "payload_json"}
            try:
                item["payload"] = json.loads(str(r["payload_json"]))
            except ValueError:
                item["payload"] = {}
            out.append(item)
        return out

    def record_bee_trade_order(
        self,
        *,
        order_id: str,
        account_id: str,
        bee_id: str,
        side: str,
        subject_id: str,
        capacity_1k: float,
        price_per_1k: float,
        now_utc: float | None = None,
    ) -> dict[str, Any]:
        stamp = time.time() if now_utc is None else float(now_utc)
        side_up = str(side).upper()
        if side_up not in ("OFFER", "BID"):
            raise ValueError("side must be OFFER or BID")
        cap = _finite(capacity_1k, "capacity_1k")
        price = _finite(price_per_1k, "price_per_1k")
        if cap <= 0.0 or price <= 0.0:
            raise ValueError("capacity_1k and price_per_1k must be positive")
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO bee_trade_orders(order_id, account_id, bee_id, side, subject_id, "
                "capacity_1k, price_per_1k, utc) VALUES (?,?,?,?,?,?,?,?)",
                (str(order_id)[:64], str(account_id), str(bee_id)[:64], side_up, str(subject_id)[:64], cap, price, stamp),
            )
        return {
            "order_id": order_id,
            "account_id": account_id,
            "bee_id": bee_id,
            "side": side_up,
            "subject_id": subject_id,
            "capacity_1k": cap,
            "price_per_1k": price,
            "utc": stamp,
        }

    def list_bee_trade_orders(self, window_s: float = 86_400.0, now_utc: float | None = None) -> list[dict[str, Any]]:
        now = time.time() if now_utc is None else float(now_utc)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM bee_trade_orders WHERE utc >= ? ORDER BY utc ASC",
                (now - max(0.0, float(window_s)),),
            ).fetchall()
        return [{k: row[k] for k in row.keys()} for row in rows]

    _WILDCARD_DNS_IP_RE = re.compile(r"(?:^|\.)((?:\d{1,3}[-.]){3}\d{1,3})\.(sslip\.io|nip\.io|xip\.io)$")

    @classmethod
    def _endpoint_host_root(cls, endpoint_url: str | None) -> str:
        """Return the normalised lowercase hostname of ``endpoint_url`` so multiple paths/ports/wildcard-DNS labels on one VM count as one physical GPU host."""
        if not endpoint_url:
            return ""
        raw = str(endpoint_url).strip()
        try:
            parsed = urllib.parse.urlsplit(raw)
            host = (parsed.hostname or "").strip().lower()
            if host:
                m = cls._WILDCARD_DNS_IP_RE.search(host)
                if m:
                    return f"{m.group(1).replace('.', '-')}.{m.group(2)}"
                if host.endswith((".sslip.io", ".nip.io", ".xip.io")):
                    parts = [p for p in host.split(".") if p]
                    if len(parts) > 3:
                        return ".".join(parts[-3:])
                return host
        except ValueError:
            return raw.lower()
        return raw.lower()

    def producer_fleet_scale_status(
        self,
        now_utc: float | None = None,
        ttl_s: float = 120.0,
        target_producers: int = 100,
    ) -> dict[str, Any]:
        """Aggregate live producer accounts, endpoints, distinct physical GPU hosts, execution classes, and residency progress toward the 100-node gate."""
        now = time.time() if now_utc is None else float(now_utc)
        target = max(1, int(target_producers))
        with self._lock:
            rows = self._conn.execute(
                "SELECT account_id, endpoint_url, models_json, capacity_1k, execution_class, residency_json "
                "FROM producer_endpoints WHERE last_heartbeat_utc >= ? "
                "AND account_id NOT IN (SELECT account_id FROM producer_control WHERE paused=1)",
                (now - float(ttl_s),),
            ).fetchall()
            paused_row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM producer_control WHERE paused=1"
            ).fetchone()
        paused_count = int(paused_row["n"]) if paused_row is not None else 0
        accounts: set[str] = set()
        exec_classes: dict[str, int] = {}
        live_models: set[str] = set()
        warm_models: set[str] = set()
        residency_endpoints = 0
        total_capacity_1k = 0.0
        host_endpoint_counts: dict[str, int] = {}
        residency_vram_hosts: dict[str, int] = {}

        for row in rows:
            accounts.add(str(row["account_id"]))
            host_root = self._endpoint_host_root(str(row["endpoint_url"] or ""))
            if host_root:
                host_endpoint_counts[host_root] = host_endpoint_counts.get(host_root, 0) + 1
            ec = str(row["execution_class"] or "ollama")
            exec_classes[ec] = exec_classes.get(ec, 0) + 1
            total_capacity_1k += float(row["capacity_1k"] or 0.0)
            try:
                parsed_models = json.loads(str(row["models_json"]))
            except ValueError:
                parsed_models = []
            for m in parsed_models:
                if isinstance(m, Mapping) and "id" in m:
                    live_models.add(str(m["id"]))
            residency = _load_residency(row["residency_json"])
            if residency is not None:
                residency_endpoints += 1
                vram_mib = int(residency.get("gpu_vram_mib") or 0)
                if host_root and vram_mib > 0:
                    residency_vram_hosts[host_root] = max(residency_vram_hosts.get(host_root, 0), vram_mib)
                rmodels = residency.get("models")
                if isinstance(rmodels, Mapping):
                    for mid, entry in rmodels.items():
                        if isinstance(entry, Mapping) and entry.get("loaded") is True:
                            warm_models.add(str(mid))

        live_acc_count = len(accounts)
        distinct_gpus = len(host_endpoint_counts)
        shared_host_eps = sum(count for count in host_endpoint_counts.values() if count > 1)
        return {
            "target_producers": target,
            "distinct_physical_gpus": distinct_gpus,
            "verified_vram_hosts": len(residency_vram_hosts),
            "live_producer_accounts": live_acc_count,
            "live_endpoints": len(rows),
            "shared_host_endpoints": shared_host_eps,
            "paused_producer_accounts": paused_count,
            "scale_readiness_pct": round(min(100.0, (100.0 * distinct_gpus) / target), 2),
            "target_reached": distinct_gpus >= target,
            "total_capacity_1k": round(total_capacity_1k, 2),
            "execution_class_breakdown": exec_classes,
            "residency_reporting_endpoints": residency_endpoints,
            "warm_loaded_models_count": len(warm_models),
            "live_models_count": len(live_models),
        }

    producer_scale_status = producer_fleet_scale_status

    def ensure_legacy_hiveminders_registered(self, now_utc: float | None = None) -> list[str]:
        """Ensure all known legacy/federation prosumer & producer accounts exist in ``accounts`` without rotating existing keys."""
        stamp = time.time() if now_utc is None else float(now_utc)
        created_ids: list[str] = []
        with self._tx() as conn:
            for meta in LEGACY_KNOWN_USERS.values():
                role = str(meta.get("role", "prosumer"))
                if role not in PRODUCER_ROLES:
                    continue
                handle = normalise_identity(str(meta["handle"]))
                account_id = self._hmac_hex(handle)[:32]
                clean_email = str(meta.get("email") or "").strip().lower()[:128] or None
                starter = float(meta.get("starter_hmt", 100.0))
                exists = conn.execute(
                    "SELECT account_id, email FROM accounts WHERE account_id=? OR lower(handle)=lower(?)",
                    (account_id, handle),
                ).fetchone()
                if exists is not None:
                    existing_id = str(exists["account_id"])
                    if clean_email and not str(exists["email"] or "").strip():
                        conn.execute(
                            "UPDATE accounts SET email=? WHERE account_id=?",
                            (clean_email, existing_id),
                        )
                    if starter > 0.0:
                        cur_bal = self._balance(conn, existing_id)
                        if cur_bal < starter:
                            self._append(
                                conn,
                                existing_id,
                                round(starter - cur_bal, 6),
                                "grant",
                                "legacy-hiveminder-restore",
                                stamp,
                            )
                    continue
                api_key = "hm-" + secrets.token_urlsafe(32)
                conn.execute(
                    "INSERT INTO accounts(account_id, handle, role, key_hash, created_utc, max_price_per_1k, is_test, kind, email) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (account_id, handle, role, self._hmac_hex(api_key), stamp, DEFAULT_MAX_PRICE_PER_1K, 0, KIND_USER, clean_email),
                )
                self._active_key_cache[account_id] = api_key
                if starter > 0.0:
                    self._append(conn, account_id, starter, "grant", "legacy-hiveminder-restore", stamp)
                created_ids.append(account_id)
        return created_ids

    def admin_reset_or_provision_account(
        self,
        handle: str,
        *,
        email: str = "",
        new_password: str = "",
        role: str = "prosumer",
        min_balance_hmt: float = 0.0,
        issue_reset_token: bool = True,
        now_utc: float | None = None,
    ) -> dict[str, Any]:
        """Admin-only account provisioning, password reset, email binding, and HMT quota restoration."""
        stamp = time.time() if now_utc is None else float(now_utc)
        if new_password and (not isinstance(new_password, str) or len(new_password) < 12 or len(new_password) > 256):
            raise ValueError("password must be 12 to 256 characters")
        legacy = self._resolve_legacy_user(handle) or (self._resolve_legacy_user(email) if email else None)
        raw_handle = str(legacy["handle"]) if legacy else handle.strip().lstrip("@")
        if "@" in raw_handle and not email:
            email = raw_handle
            raw_handle = raw_handle.split("@")[0]
        normalised = normalise_identity(raw_handle)
        eff_role = (
            role
            if role in ROLES and role != "admin"
            else str((legacy or {}).get("role", "prosumer"))
        )
        if eff_role not in ROLES or eff_role == "admin":
            eff_role = "prosumer"
        clean_email = (
            email.strip().lower()[:128]
            if email.strip()
            else str((legacy or {}).get("email", "")).strip().lower()[:128]
        ) or None
        target_min_balance = max(
            float(min_balance_hmt or 0.0),
            float((legacy or {}).get("starter_hmt", 0.0)),
        )
        candidate_id = self._hmac_hex(normalised)[:32]
        created = False
        with self._tx() as conn:
            row = conn.execute(
                "SELECT account_id, handle, email FROM accounts WHERE account_id=? OR lower(handle)=lower(?)",
                (candidate_id, normalised),
            ).fetchone()
            if row is None:
                account_id = candidate_id
                init_key = "hm-" + secrets.token_urlsafe(32)
                conn.execute(
                    "INSERT INTO accounts(account_id, handle, role, key_hash, created_utc, max_price_per_1k, is_test, kind, email) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        account_id,
                        normalised,
                        eff_role,
                        self._hmac_hex(init_key),
                        stamp,
                        DEFAULT_MAX_PRICE_PER_1K,
                        0,
                        KIND_USER,
                        clean_email,
                    ),
                )
                created = True
            else:
                account_id = str(row["account_id"])
                normalised = str(row["handle"])
                if clean_email:
                    conn.execute(
                        "UPDATE accounts SET email=?, is_test=0, kind=? WHERE account_id=?",
                        (clean_email, KIND_USER, account_id),
                    )
                else:
                    clean_email = str(row["email"] or "") or None
                    conn.execute(
                        "UPDATE accounts SET is_test=0, kind=? WHERE account_id=?",
                        (KIND_USER, account_id),
                    )
            if target_min_balance > 0.0:
                cur_bal = self._balance(conn, account_id)
                if cur_bal < target_min_balance:
                    self._append(
                        conn,
                        account_id,
                        round(target_min_balance - cur_bal, 6),
                        "grant",
                        "admin-account-provision",
                        stamp,
                    )
        if new_password:
            self.set_password(account_id, new_password)
        api_key = self.rotate_key(account_id)
        reset_token = self.create_password_reset(account_id, now=stamp) if issue_reset_token else None
        email_aliases = sorted(
            {
                *(
                    [clean_email]
                    if clean_email
                    else []
                ),
                *[
                    str(a).lower()
                    for a in (legacy or {}).get("aliases", ())
                    if "@" in str(a) and not str(a).startswith("@")
                ],
            }
        )
        return {
            "status": "ACCOUNT_PROVISIONED_AND_RESET",
            "created": created,
            "account_id": account_id,
            "handle": normalised,
            "email": clean_email,
            "email_aliases": email_aliases,
            "role": eff_role,
            "api_key": api_key,
            "balance": self.balance(account_id),
            "password_set": bool(new_password),
            "reset_token": reset_token,
        }

    def list_hiveminder_accounts(self, now_utc: float | None = None, ttl_s: float = 120.0) -> list[dict[str, Any]]:
        """Return all real ('user') producer, prosumer, and trainer accounts and their live endpoint connectivity."""
        now = time.time() if now_utc is None else float(now_utc)
        cutoff = now - float(ttl_s)
        with self._lock:
            acct_rows = self._conn.execute(
                "SELECT account_id, handle, role, created_utc FROM accounts "
                "WHERE role IN ('producer', 'prosumer', 'trainer') AND kind = 'user' AND account_id NOT LIKE 'sys:%' "
                "ORDER BY created_utc ASC, account_id ASC"
            ).fetchall()
            ep_rows = self._conn.execute(
                "SELECT account_id, endpoint_url, models_json, cost_per_1k, capacity_1k, last_heartbeat_utc, execution_class "
                "FROM producer_endpoints ORDER BY account_id, last_heartbeat_utc DESC"
            ).fetchall()
            paused_ids = {
                str(r["account_id"])
                for r in self._conn.execute("SELECT account_id FROM producer_control WHERE paused=1").fetchall()
            }
        eps_by_acc: dict[str, list[sqlite3.Row]] = {}
        live_host_counts: dict[str, int] = {}
        for ep in ep_rows:
            aid_ep = str(ep["account_id"])
            eps_by_acc.setdefault(aid_ep, []).append(ep)
            if aid_ep not in paused_ids and float(ep["last_heartbeat_utc"]) >= cutoff:
                h_root = self._endpoint_host_root(str(ep["endpoint_url"] or ""))
                if h_root:
                    live_host_counts[h_root] = live_host_counts.get(h_root, 0) + 1

        result: list[dict[str, Any]] = []
        for row in acct_rows:
            aid = str(row["account_id"])
            eps = eps_by_acc.get(aid, [])
            live_eps = [ep for ep in eps if float(ep["last_heartbeat_utc"]) >= cutoff]
            is_paused = aid in paused_ids
            models: list[str] = []
            seen_m: set[str] = set()
            for ep in (live_eps or eps[:1]):
                try:
                    ep_models = json.loads(str(ep["models_json"]))
                except ValueError:
                    ep_models = []
                for m in ep_models:
                    mid = str(m.get("id", ""))
                    if mid and mid not in seen_m:
                        seen_m.add(mid)
                        models.append(mid)
            latest_hb = max((float(ep["last_heartbeat_utc"]) for ep in eps), default=None)
            primary_ep = (live_eps or eps)[0] if (live_eps or eps) else None
            primary_url = str(primary_ep["endpoint_url"]) if primary_ep is not None else None
            host_root = self._endpoint_host_root(primary_url) if primary_url else None
            shared_host = bool(host_root and live_host_counts.get(host_root, 0) > 1)
            result.append(
                {
                    "account_id": aid,
                    "handle": str(row["handle"]),
                    "role": str(row["role"]),
                    "status": "paused" if is_paused else ("live" if live_eps else "offline"),
                    "live_endpoints": len(live_eps) if not is_paused else 0,
                    "total_endpoints": len(eps),
                    "endpoint_url": primary_url,
                    "host_root": host_root,
                    "shared_host": shared_host,
                    "execution_class": str(primary_ep["execution_class"]) if primary_ep is not None else None,
                    "capacity_1k": round(sum(float(ep["capacity_1k"]) for ep in live_eps), 2) if live_eps else (float(primary_ep["capacity_1k"]) if primary_ep is not None else 0.0),
                    "cost_per_1k": float(primary_ep["cost_per_1k"]) if primary_ep is not None else None,
                    "models": models,
                    "last_heartbeat_utc": latest_hb,
                }
            )
        return result

    def upsert_opentrainer_node(
        self,
        *,
        account_id: str,
        handle: str,
        node_id: str,
        gpu_name: str,
        vram_total_mib: int,
        vram_free_mib: int,
        network_mode: str,
        stacks: Sequence[str],
        host_label: str,
        active_campaign: str = "E8-STAGE2-TINY-GRANITE-MOE-QLORA",
        now_utc: float | None = None,
    ) -> dict[str, Any]:
        """Register or update an OpenTrainer GPU node heartbeat.

        An account may hold at most ``MAX_OPENTRAINER_NODES_PER_ACCOUNT`` distinct ``host_label`` values
        (``TooManyOpenTrainerNodes`` otherwise); refreshing an existing label is always allowed.
        """
        stamp = time.time() if now_utc is None else float(now_utc)
        stacks_clean = [str(s) for s in stacks if str(s).strip()]
        campaign_clean = str(active_campaign).strip()[:128] or "E8-STAGE2-TINY-GRANITE-MOE-QLORA"
        with self._tx() as conn:
            known_labels = {
                str(r["host_label"])
                for r in conn.execute("SELECT host_label FROM opentrainer_nodes WHERE account_id=?", (account_id,))
            }
            if host_label not in known_labels and len(known_labels) >= MAX_OPENTRAINER_NODES_PER_ACCOUNT:
                raise TooManyOpenTrainerNodes(
                    f"an account may register at most {MAX_OPENTRAINER_NODES_PER_ACCOUNT} OpenTrainer nodes"
                )
            conn.execute(
                "INSERT INTO opentrainer_nodes("
                "account_id, node_id, handle, gpu_name, vram_total_mib, vram_free_mib, "
                "network_mode, stacks_json, host_label, active_campaign, last_heartbeat_utc"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(account_id, node_id) DO UPDATE SET "
                "handle=excluded.handle, gpu_name=excluded.gpu_name, "
                "vram_total_mib=excluded.vram_total_mib, vram_free_mib=excluded.vram_free_mib, "
                "network_mode=excluded.network_mode, stacks_json=excluded.stacks_json, "
                "host_label=excluded.host_label, active_campaign=excluded.active_campaign, "
                "last_heartbeat_utc=excluded.last_heartbeat_utc",
                (
                    account_id,
                    node_id,
                    handle,
                    gpu_name,
                    int(vram_total_mib),
                    int(vram_free_mib),
                    network_mode,
                    json.dumps(stacks_clean),
                    host_label,
                    campaign_clean,
                    stamp,
                ),
            )
        return {
            "account_id": account_id,
            "node_id": node_id,
            "handle": handle,
            "gpu_name": gpu_name,
            "vram_total_mib": int(vram_total_mib),
            "vram_free_mib": int(vram_free_mib),
            "network_mode": network_mode,
            "stacks": stacks_clean,
            "host_label": host_label,
            "active_campaign": campaign_clean,
            "last_heartbeat_utc": round(stamp, 3),
        }

    def list_opentrainer_nodes(self) -> list[dict[str, Any]]:
        """Return all registered OpenTrainer GPU nodes ordered by latest heartbeat."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT account_id, node_id, handle, gpu_name, vram_total_mib, vram_free_mib, "
                "network_mode, stacks_json, host_label, active_campaign, last_heartbeat_utc "
                "FROM opentrainer_nodes ORDER BY last_heartbeat_utc DESC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                stacks = json.loads(str(r["stacks_json"]))
            except ValueError:
                stacks = []
            out.append(
                {
                    "account_id": str(r["account_id"]),
                    "node_id": str(r["node_id"]),
                    "handle": str(r["handle"]),
                    "gpu_name": str(r["gpu_name"]),
                    "vram_total_mib": int(r["vram_total_mib"]),
                    "vram_free_mib": int(r["vram_free_mib"]),
                    "network_mode": str(r["network_mode"]),
                    "stacks": stacks,
                    "host_label": str(r["host_label"]),
                    "active_campaign": str(r["active_campaign"] or "E8-STAGE2-TINY-GRANITE-MOE-QLORA"),
                    "last_heartbeat_utc": float(r["last_heartbeat_utc"]),
                }
            )
        return out

    def record_opentrainer_round_submission(
        self,
        *,
        account_id: str,
        handle: str,
        run_id: str,
        round_index: int,
        host_label: str,
        network_mode: str,
        delta_l2: float,
        eval_loss: float,
        tokens_trained: int,
        vram_free_mib: int,
        vram_total_mib: int,
        now_utc: float | None = None,
    ) -> dict[str, Any]:
        """Record an accepted OpenTrainer QLoRA/DiLoCo round delta submission."""
        stamp = time.time() if now_utc is None else float(now_utc)
        submission_id = f"ot-{secrets.token_hex(8)}"
        with self._tx() as conn:
            if conn.execute(
                "SELECT 1 FROM opentrainer_rounds WHERE account_id=? AND run_id=? AND round_index=?", (account_id, run_id, int(round_index))
            ).fetchone() is not None:
                raise DuplicateOpenTrainerRound(f"round {int(round_index)} of run {run_id} was already submitted by this account")
            conn.execute(
                "INSERT INTO opentrainer_rounds("
                "submission_id, account_id, handle, run_id, round_index, host_label, network_mode, "
                "delta_l2, eval_loss, tokens_trained, vram_free_mib, vram_total_mib, utc"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    submission_id,
                    account_id,
                    handle,
                    run_id,
                    int(round_index),
                    host_label,
                    network_mode,
                    float(delta_l2),
                    float(eval_loss),
                    int(tokens_trained),
                    int(vram_free_mib),
                    int(vram_total_mib),
                    stamp,
                ),
            )
        return {
            "submission_id": submission_id,
            "account_id": account_id,
            "handle": handle,
            "run_id": run_id,
            "round_index": int(round_index),
            "host_label": host_label,
            "network_mode": network_mode,
            "delta_l2": round(float(delta_l2), 6),
            "eval_loss": round(float(eval_loss), 6),
            "tokens_trained": int(tokens_trained),
            "vram_free_mib": int(vram_free_mib),
            "vram_total_mib": int(vram_total_mib),
            "utc": round(stamp, 3),
        }

    def list_opentrainer_rounds(self, limit: int = 25) -> list[dict[str, Any]]:
        """Return recent OpenTrainer round delta submissions."""
        cap = max(1, min(int(limit), 200))
        with self._lock:
            rows = self._conn.execute(
                "SELECT submission_id, account_id, handle, run_id, round_index, host_label, network_mode, "
                "delta_l2, eval_loss, tokens_trained, vram_free_mib, vram_total_mib, utc "
                "FROM opentrainer_rounds ORDER BY utc DESC LIMIT ?",
                (cap,),
            ).fetchall()
        return [
            {
                "submission_id": str(r["submission_id"]),
                "account_id": str(r["account_id"]),
                "handle": str(r["handle"]),
                "run_id": str(r["run_id"]),
                "round_index": int(r["round_index"]),
                "host_label": str(r["host_label"]),
                "network_mode": str(r["network_mode"]),
                "delta_l2": float(r["delta_l2"]),
                "eval_loss": float(r["eval_loss"]),
                "tokens_trained": int(r["tokens_trained"]),
                "vram_free_mib": int(r["vram_free_mib"]),
                "vram_total_mib": int(r["vram_total_mib"]),
                "utc": float(r["utc"]),
            }
            for r in rows
        ]

    def list_trainer_accounts(self) -> list[dict[str, Any]]:
        """Return all real ('user') accounts registered with the ``trainer`` role."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT account_id, handle, role, created_utc, email FROM accounts "
                "WHERE role = 'trainer' AND kind = 'user' AND account_id NOT LIKE 'sys:%' "
                "ORDER BY created_utc DESC"
            ).fetchall()
        return [
            {
                "account_id": str(r["account_id"]),
                "handle": str(r["handle"]),
                "role": str(r["role"]),
                "created_utc": float(r["created_utc"]),
            }
            for r in rows
        ]

    def public_accounts_summary(self, now_utc: float | None = None, window_s: float = 86_400.0) -> dict[str, Any]:
        """Return public real-life account statistics (by role, active 24h, total HMT circulation, newest handles)."""
        now = time.time() if now_utc is None else float(now_utc)
        cutoff = now - max(60.0, float(window_s))
        by_role: dict[str, int] = {r: 0 for r in ("prosumer", "producer", "consumer", "trainer", "admin")}
        newest: list[dict[str, Any]] = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT account_id, handle, role, created_utc FROM accounts "
                "WHERE kind = 'user' AND account_id NOT LIKE 'sys:%' "
                "ORDER BY created_utc DESC, account_id DESC"
            ).fetchall()
            active_ids = {
                str(r[0])
                for r in self._conn.execute(
                    "SELECT consumer_id FROM usage WHERE utc >= ? "
                    "UNION SELECT account_id FROM holds WHERE utc >= ? "
                    "UNION SELECT account_id FROM producer_endpoints WHERE last_heartbeat_utc >= ? "
                    "UNION SELECT account_id FROM opentrainer_nodes WHERE last_heartbeat_utc >= ?",
                    (cutoff, cutoff, cutoff, cutoff),
                ).fetchall()
            }
        real_account_ids: set[str] = set()
        for idx, row in enumerate(rows):
            aid = str(row["account_id"])
            role = str(row["role"])
            real_account_ids.add(aid)
            by_role[role] = by_role.get(role, 0) + 1
            if idx < 8:
                newest.append(
                    {
                        "handle": str(row["handle"]),
                        "role": role,
                        "created_utc": float(row["created_utc"]),
                    }
                )
        active_real = len(real_account_ids & active_ids)
        return {
            "total_registered_accounts": len(rows),
            "by_role": by_role,
            "active_accounts_24h": active_real,
            # Burned and validator-pool HMT are not in circulation; they are reported beside it (IP-175).
            "total_hmt_in_circulation": round(self.total_in_circulation(), 2),
            "total_hmt_burned": round(self.system_account_balances()[SYS_BURN], 2),
            "total_hmt_validator_pool": round(self.system_account_balances()[SYS_VALIDATORS], 2),
            "total_hmt_minted": round(self.total_minted(), 2),
            "newest_registered": newest,
        }

    def existing_endpoint_tokens(self) -> dict[str, str]:
        """Return known non-empty endpoint tokens keyed by normalized endpoint_url and account_id."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT account_id, endpoint_url, endpoint_token FROM producer_endpoints "
                "WHERE endpoint_token IS NOT NULL AND endpoint_token != '' "
                "ORDER BY last_heartbeat_utc DESC"
            ).fetchall()
        out: dict[str, str] = {}
        for row in rows:
            tok = str(row["endpoint_token"]).strip()
            if not tok:
                continue
            url = str(row["endpoint_url"]).rstrip("/")
            aid = str(row["account_id"])
            out.setdefault(url, tok)
            out.setdefault(aid, tok)
            out.setdefault("default", tok)
        return out

    def record_boinc_receipt(
        self,
        receipt_sha256: str,
        account_id: str,
        now_utc: float | None = None,
    ) -> bool:
        """Persist a BOINC/WebGPU contribution receipt digest; return ``True`` if already seen (replay), ``False`` if newly recorded."""
        digest = str(receipt_sha256).strip().lower()
        now = time.time() if now_utc is None else float(now_utc)
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM boinc_receipts WHERE receipt_sha256 = ?",
                (digest,),
            ).fetchone()
            if row is not None:
                return True
            self._conn.execute(
                "INSERT INTO boinc_receipts(receipt_sha256, account_id, utc) VALUES (?, ?, ?)",
                (digest, str(account_id), now),
            )
            self._conn.commit()
            return False

    @staticmethod
    def _is_vxtzq_account_row(row: sqlite3.Row | Mapping[str, Any]) -> bool:
        row_keys = set(row.keys())
        kind_val = str(row["kind"] if "kind" in row_keys and row["kind"] is not None else KIND_USER)
        if kind_val != KIND_USER:
            return False
        if "is_test" in row_keys and bool(row["is_test"]):
            return False
        handle_val = str(row["handle"] or "").strip().lstrip("@").lower()
        return handle_val in VXTZQ_HANDLES

    def ensure_partner_testing_grants(
        self,
        now_utc: float | None = None,
        *,
        target_hmt: float = VXTZQ_MODEL_TESTING_TARGET_HMT,
    ) -> dict[str, float]:
        """Idempotently top up verified partner accounts (``vxtzq`` / CrowdGPT creator) to ``target_hmt`` for model testing.

        Only existing real ``'user'`` rows in ``accounts`` are topped up (no passwordless placeholder rows are created,
        so a partner who has not registered yet can still register normally and receive the top-up upon sign-up).
        Every minted HMT goes through the hash-chained ``ledger`` as ``kind='grant'``.
        """
        target = _finite(target_hmt, "target_hmt")
        if target <= 0.0:
            return {}
        stamp = time.time() if now_utc is None else _finite(now_utc, "now_utc")
        minted_by_account: dict[str, float] = {}
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM accounts WHERE kind = ? AND is_test = 0 AND ("
                "lower(handle) = 'vxtzq'"
                ")",
                (KIND_USER,),
            ).fetchall()
            for row in rows:
                if not self._is_vxtzq_account_row(row):
                    continue
                account_id = str(row["account_id"])
                already = conn.execute(
                    "SELECT 1 FROM bonus_claims WHERE account_id=? AND bonus_code='vxtzq_crowd_v1_creator_bonus'",
                    (account_id,),
                ).fetchone()
                if already is not None:
                    continue
                already_ledger = conn.execute(
                    "SELECT 1 FROM ledger WHERE account_id=? AND kind='grant' AND ref=?",
                    (account_id, VXTZQ_MODEL_TESTING_GRANT_REF),
                ).fetchone()
                if already_ledger is not None:
                    conn.execute(
                        "INSERT OR IGNORE INTO bonus_claims(account_id, bonus_code, amount, utc) VALUES (?,?,?,?)",
                        (account_id, "vxtzq_crowd_v1_creator_bonus", 0.0, stamp),
                    )
                    continue
                current_bal = self._balance(conn, account_id)
                if current_bal >= target:
                    conn.execute(
                        "INSERT OR IGNORE INTO bonus_claims(account_id, bonus_code, amount, utc) VALUES (?,?,?,?)",
                        (account_id, "vxtzq_crowd_v1_creator_bonus", 0.0, stamp),
                    )
                    continue
                topup = round(target - current_bal, 6)
                if topup > 0.0:
                    self._append(conn, account_id, topup, "grant", VXTZQ_MODEL_TESTING_GRANT_REF, stamp)
                    conn.execute(
                        "INSERT OR REPLACE INTO bonus_claims(account_id, bonus_code, amount, utc) VALUES (?,?,?,?)",
                        (account_id, "vxtzq_crowd_v1_creator_bonus", topup, stamp),
                    )
                    minted_by_account[account_id] = topup
        return minted_by_account

    def bonus_status(
        self,
        account_id: str,
        now_utc: float | None = None,
        *,
        welcome_bonus_hmt: float = DEFAULT_WELCOME_BONUS_HMT,
        contributor_bonus_hmt: float = DEFAULT_CONTRIBUTOR_ROLE_BONUS_HMT,
        daily_faucet_hmt: float = DEFAULT_DAILY_TESTING_FAUCET_HMT,
        partner_target_hmt: float = VXTZQ_MODEL_TESTING_TARGET_HMT,
    ) -> dict[str, Any]:
        """Inspect claimed and currently eligible HMT bonuses for ``account_id``."""
        now = time.time() if now_utc is None else _finite(now_utc, "now_utc")
        welcome_amt = max(0.0, _finite(welcome_bonus_hmt, "welcome_bonus_hmt"))
        contrib_amt = max(0.0, _finite(contributor_bonus_hmt, "contributor_bonus_hmt"))
        faucet_amt = max(0.0, _finite(daily_faucet_hmt, "daily_faucet_hmt"))
        partner_target = max(0.0, _finite(partner_target_hmt, "partner_target_hmt"))

        with self._lock:
            row = self._conn.execute("SELECT * FROM accounts WHERE account_id=?", (account_id,)).fetchone()
            if row is None:
                raise UnknownAccount(account_id)
            bal = self._balance(self._conn, account_id)
            claim_rows = self._conn.execute(
                "SELECT bonus_code, amount, utc FROM bonus_claims WHERE account_id=? ORDER BY utc ASC",
                (account_id,),
            ).fetchall()

        acct = self._row_account(row)
        claimed_codes = {str(r["bonus_code"]) for r in claim_rows}
        faucet_utcs = [float(r["utc"]) for r in claim_rows if str(r["bonus_code"]).startswith("daily_testing_faucet:")]
        last_faucet_utc = max(faucet_utcs) if faucet_utcs else None
        faucet_cooldown_remaining_s = (
            max(0.0, STARTER_WINDOW_S - (now - last_faucet_utc)) if last_faucet_utc is not None else 0.0
        )

        is_real_user = acct.kind == KIND_USER and not acct.is_test
        is_vxtzq = is_real_user and self._is_vxtzq_account_row(row)
        available: list[dict[str, Any]] = []
        if is_real_user:
            if is_vxtzq and "vxtzq_crowd_v1_creator_bonus" not in claimed_codes and bal < partner_target:
                available.append({
                    "bonus_code": "vxtzq_crowd_v1_creator_bonus",
                    "amount_hmt": round(partner_target - bal, 6),
                    "description": "Crowd-v1 & GCPCrowd model creator testing allocation up to 100,000.00 HMT",
                })
            if welcome_amt > 0.0 and "welcome_bonus" not in claimed_codes:
                available.append({
                    "bonus_code": "welcome_bonus",
                    "amount_hmt": welcome_amt,
                    "description": "One-time welcome model-testing bonus HMT",
                })
            if contrib_amt > 0.0 and acct.role in PRODUCER_ROLES and "contributor_role_bonus" not in claimed_codes:
                available.append({
                    "bonus_code": "contributor_role_bonus",
                    "amount_hmt": contrib_amt,
                    "description": f"One-time {acct.role} GPU/swarm contributor bonus HMT",
                })
            if (
                faucet_amt > 0.0
                and bal < DAILY_TESTING_FAUCET_MAX_BALANCE_HMT
                and faucet_cooldown_remaining_s <= 0.0
            ):
                available.append({
                    "bonus_code": "daily_testing_faucet",
                    "amount_hmt": faucet_amt,
                    "description": "24h model-testing HMT refill when balance is below 500.00 HMT",
                })

        return {
            "account_id": acct.account_id,
            "handle": acct.handle,
            "role": acct.role,
            "kind": acct.kind,
            "balance": bal,
            "balance_hmt": bal,
            "compute_points": int(round(bal)),
            "eligible": len(available) > 0,
            "available_bonuses": available,
            "claimed_history": [
                {"bonus_code": str(r["bonus_code"]), "amount_hmt": float(r["amount"]), "utc": float(r["utc"])}
                for r in claim_rows
            ],
            "daily_faucet_cooldown_remaining_s": round(faucet_cooldown_remaining_s, 1),
        }

    def claim_bonus(
        self,
        account_id: str,
        bonus_code: str = "auto",
        *,
        client_ip: str = "unknown",
        now_utc: float | None = None,
        ip_cap_24h: int = 5,
        window_s: float = STARTER_WINDOW_S,
        welcome_bonus_hmt: float = DEFAULT_WELCOME_BONUS_HMT,
        contributor_bonus_hmt: float = DEFAULT_CONTRIBUTOR_ROLE_BONUS_HMT,
        daily_faucet_hmt: float = DEFAULT_DAILY_TESTING_FAUCET_HMT,
        partner_target_hmt: float = VXTZQ_MODEL_TESTING_TARGET_HMT,
    ) -> dict[str, Any]:
        """Claim eligible HMT testing bonus(es) for ``account_id`` with per-IP 24h Sybil protection and hash-chained grants."""
        now = time.time() if now_utc is None else _finite(now_utc, "now_utc")
        welcome_amt = max(0.0, _finite(welcome_bonus_hmt, "welcome_bonus_hmt"))
        contrib_amt = max(0.0, _finite(contributor_bonus_hmt, "contributor_bonus_hmt"))
        faucet_amt = max(0.0, _finite(daily_faucet_hmt, "daily_faucet_hmt"))
        partner_target = max(0.0, _finite(partner_target_hmt, "partner_target_hmt"))
        req_code = str(bonus_code or "auto").strip().lower()
        valid_codes = {
            "auto",
            "welcome_bonus",
            "contributor_role_bonus",
            "daily_testing_faucet",
            "vxtzq_crowd_v1_creator_bonus",
        }
        if req_code not in valid_codes:
            raise ValueError(f"unknown bonus_code: {req_code}")

        ip_digest = self._hmac_hex("bonus-ip:" + str(client_ip or "unknown"))
        awarded: list[dict[str, Any]] = []

        with self._tx() as conn:
            row = conn.execute("SELECT * FROM accounts WHERE account_id=?", (account_id,)).fetchone()
            if row is None:
                raise UnknownAccount(account_id)
            acct = self._row_account(row)
            if acct.kind != KIND_USER or acct.is_test:
                raise PermissionError("Only real user accounts can claim HMT bonuses.")

            conn.execute("DELETE FROM bonus_claim_ips WHERE utc <= ?", (now - window_s,))
            used_ip = int(
                conn.execute("SELECT COUNT(*) FROM bonus_claim_ips WHERE ip_hash=?", (ip_digest,)).fetchone()[0]
            )
            if used_ip >= ip_cap_24h:
                bal_now = self._balance(conn, account_id)
                return {
                    "claimed": False,
                    "granted_hmt": 0.0,
                    "claimed_bonuses": [],
                    "reason": "ip_cap_reached",
                    "note": "Daily bonus claim limit reached for this network address; try again tomorrow.",
                    "account_id": account_id,
                    "handle": acct.handle,
                    "role": acct.role,
                    "balance": bal_now,
                    "balance_hmt": bal_now,
                    "compute_points": int(round(bal_now)),
                }

            claim_rows = conn.execute(
                "SELECT bonus_code, amount, utc FROM bonus_claims WHERE account_id=?",
                (account_id,),
            ).fetchall()
            claimed_codes = {str(r["bonus_code"]) for r in claim_rows}
            faucet_utcs = [float(r["utc"]) for r in claim_rows if str(r["bonus_code"]).startswith("daily_testing_faucet:")]
            last_faucet_utc = max(faucet_utcs) if faucet_utcs else None
            bal = self._balance(conn, account_id)
            is_vxtzq = self._is_vxtzq_account_row(row)

            # 1. Partner creator allocation for @Vxtzq (Crowd-v1 / GCPCrowd testing)
            if req_code in ("auto", "vxtzq_crowd_v1_creator_bonus"):
                if is_vxtzq and "vxtzq_crowd_v1_creator_bonus" not in claimed_codes and bal < partner_target:
                    topup = round(partner_target - bal, 6)
                    if topup > 0.0:
                        self._append(conn, account_id, topup, "grant", VXTZQ_MODEL_TESTING_GRANT_REF, now)
                        conn.execute(
                            "INSERT OR REPLACE INTO bonus_claims(account_id, bonus_code, amount, utc) VALUES (?,?,?,?)",
                            (account_id, "vxtzq_crowd_v1_creator_bonus", topup, now),
                        )
                        claimed_codes.add("vxtzq_crowd_v1_creator_bonus")
                        bal += topup
                        awarded.append({"bonus_code": "vxtzq_crowd_v1_creator_bonus", "amount_hmt": topup})
                elif req_code == "vxtzq_crowd_v1_creator_bonus" and not is_vxtzq:
                    raise PermissionError("Partner Crowd-v1 creator bonus is reserved for verified vxtzq accounts.")

            # 2. One-time welcome bonus
            if req_code in ("auto", "welcome_bonus"):
                if welcome_amt > 0.0 and "welcome_bonus" not in claimed_codes:
                    self._append(conn, account_id, welcome_amt, "grant", "bonus:welcome_bonus", now)
                    conn.execute(
                        "INSERT INTO bonus_claims(account_id, bonus_code, amount, utc) VALUES (?,?,?,?)",
                        (account_id, "welcome_bonus", welcome_amt, now),
                    )
                    claimed_codes.add("welcome_bonus")
                    bal += welcome_amt
                    awarded.append({"bonus_code": "welcome_bonus", "amount_hmt": welcome_amt})

            # 3. One-time contributor role bonus (prosumer / producer / trainer)
            if req_code in ("auto", "contributor_role_bonus"):
                if contrib_amt > 0.0 and acct.role in PRODUCER_ROLES and "contributor_role_bonus" not in claimed_codes:
                    self._append(conn, account_id, contrib_amt, "grant", f"bonus:contributor_role:{acct.role}", now)
                    conn.execute(
                        "INSERT INTO bonus_claims(account_id, bonus_code, amount, utc) VALUES (?,?,?,?)",
                        (account_id, "contributor_role_bonus", contrib_amt, now),
                    )
                    claimed_codes.add("contributor_role_bonus")
                    bal += contrib_amt
                    awarded.append({"bonus_code": "contributor_role_bonus", "amount_hmt": contrib_amt})

            # 4. Daily testing faucet when balance is low (< 500 HMT) and 24h cooldown elapsed
            if req_code == "daily_testing_faucet" or (req_code == "auto" and not awarded):
                cooldown_ok = last_faucet_utc is None or (now - last_faucet_utc) >= window_s
                if faucet_amt > 0.0 and bal < DAILY_TESTING_FAUCET_MAX_BALANCE_HMT and cooldown_ok:
                    faucet_key = f"daily_testing_faucet:{int(now)}-{secrets.token_hex(4)}"
                    self._append(conn, account_id, faucet_amt, "grant", "bonus:daily_testing_faucet", now)
                    conn.execute(
                        "INSERT INTO bonus_claims(account_id, bonus_code, amount, utc) VALUES (?,?,?,?)",
                        (account_id, faucet_key, faucet_amt, now),
                    )
                    bal += faucet_amt
                    awarded.append({"bonus_code": "daily_testing_faucet", "amount_hmt": faucet_amt})

            if awarded:
                conn.execute("INSERT INTO bonus_claim_ips(ip_hash, utc) VALUES (?,?)", (ip_digest, now))
                final_bal = self._balance(conn, account_id)
                total_granted = round(sum(float(item["amount_hmt"]) for item in awarded), 6)
                return {
                    "claimed": True,
                    "granted_hmt": total_granted,
                    "claimed_bonuses": awarded,
                    "reason": "granted",
                    "note": f"Granted {total_granted:.2f} HMT in testing bonuses.",
                    "account_id": account_id,
                    "handle": acct.handle,
                    "role": acct.role,
                    "balance": final_bal,
                    "balance_hmt": final_bal,
                    "compute_points": int(round(final_bal)),
                }

            final_bal = self._balance(conn, account_id)
            return {
                "claimed": False,
                "granted_hmt": 0.0,
                "claimed_bonuses": [],
                "reason": "no_eligible_bonus",
                "note": "All one-time bonuses are already claimed and your HMT balance is sufficient for model testing.",
                "account_id": account_id,
                "handle": acct.handle,
                "role": acct.role,
                "balance": final_bal,
                "balance_hmt": final_bal,
                "compute_points": int(round(final_bal)),
            }

    def _resolve_hiveminder_row(self, conn: sqlite3.Connection, target: str) -> sqlite3.Row | None:
        """Resolve a non-system HiveMinder row by account_id, handle/@handle, email, or legacy alias."""
        ident = str(target or "").strip()
        if not ident or ident.lower().startswith("sys:"):
            return None

        by_id = conn.execute(
            "SELECT * FROM accounts WHERE account_id = ? AND account_id NOT LIKE 'sys:%'",
            (ident,),
        ).fetchone()
        if by_id is not None:
            return by_id

        stripped = ident.lstrip("@")
        if "@" in stripped:
            by_email = conn.execute(
                "SELECT * FROM accounts WHERE lower(COALESCE(email, '')) = lower(?) AND account_id NOT LIKE 'sys:%' LIMIT 1",
                (stripped,),
            ).fetchone()
            if by_email is not None:
                return by_email

        legacy = self._resolve_legacy_user(ident) or self._resolve_legacy_user(stripped)
        candidates: list[str] = [stripped]
        if legacy is not None:
            leg_handle = str(legacy.get("handle") or "").strip()
            leg_email = str(legacy.get("email") or "").strip()
            if leg_handle:
                candidates.insert(0, leg_handle)
            if leg_email:
                by_leg_email = conn.execute(
                    "SELECT * FROM accounts WHERE lower(COALESCE(email, '')) = lower(?) AND account_id NOT LIKE 'sys:%' LIMIT 1",
                    (leg_email,),
                ).fetchone()
                if by_leg_email is not None:
                    return by_leg_email

        for cand in candidates:
            if not cand or "@" in cand:
                continue
            by_handle = conn.execute(
                "SELECT * FROM accounts WHERE lower(handle) = lower(?) AND account_id NOT LIKE 'sys:%'",
                (cand,),
            ).fetchone()
            if by_handle is not None:
                return by_handle
            try:
                norm = normalise_identity(cand)
            except Exception:
                continue
            cid = self._hmac_hex(norm)[:32]
            by_norm = conn.execute(
                "SELECT * FROM accounts WHERE (account_id = ? OR lower(handle) = lower(?)) AND account_id NOT LIKE 'sys:%'",
                (cid, norm),
            ).fetchone()
            if by_norm is not None:
                return by_norm
            alt = norm.replace("-", "_") if "-" in norm else norm.replace("_", "-")
            by_alt = conn.execute(
                "SELECT * FROM accounts WHERE lower(handle) = lower(?) AND account_id NOT LIKE 'sys:%'",
                (alt,),
            ).fetchone()
            if by_alt is not None:
                return by_alt
        return None

    def resolve_hiveminder_account(self, target: str) -> Account | None:
        """Look up a HiveMinder ``Account`` by ``account_id``, ``@handle``, email, or legacy alias."""
        with self._lock:
            row = self._resolve_hiveminder_row(self._conn, target)
        return None if row is None else self._row_account(row)

    def transfer_points(
        self,
        sender_id: str,
        recipient: str,
        amount: float,
        *,
        memo: str = "peer-hiveminder-support",
        idempotency_key: str | None = None,
        amcp_event_id: str | None = None,
        now_utc: float | None = None,
    ) -> dict[str, Any]:
        """Atomically transfer ``amount`` HMT from ``sender_id`` to ``recipient`` with zero minting and zero burn.

        Appends ``-amount`` (``transfer_out``) and ``+amount`` (``transfer_in``) in a single ``BEGIN IMMEDIATE``
        transaction, preserving ``total_balances() == total_minted()`` and ``verify_chain() == True``.
        """
        value = _finite(amount, "amount")
        if value <= 0.0 or value > 1_000_000_000.0:
            raise ValueError("transfer amount must be in (0, 1000000000]")
        clean_memo = re.sub(r"[\x00-\x1f\x7f]", " ", str(memo or "")).strip()[:256] or "peer-hiveminder-support"
        scoped_idem: str | None = None
        if idempotency_key is not None and str(idempotency_key).strip():
            raw_idem = str(idempotency_key).strip()
            if len(raw_idem) > 128 or re.search(r"[\x00-\x1f\x7f]", raw_idem):
                raise ValueError("idempotency_key must be 1..128 printable characters without control characters")
            scoped_idem = f"{sender_id}:{raw_idem}"
        stamp = time.time() if now_utc is None else _finite(now_utc, "now_utc")

        with self._tx() as conn:
            sender_row = conn.execute(
                "SELECT * FROM accounts WHERE account_id = ? AND account_id NOT LIKE 'sys:%'",
                (sender_id,),
            ).fetchone()
            if sender_row is None:
                raise UnknownAccount(sender_id)
            sender_acct = self._row_account(sender_row)
            if sender_acct.kind != KIND_USER or sender_acct.is_test:
                raise PermissionError("Only real user accounts may send or receive HMT point transfers.")

            if scoped_idem is not None:
                prev_tx = conn.execute(
                    "SELECT * FROM point_transfers WHERE idempotency_key = ?",
                    (scoped_idem,),
                ).fetchone()
                if prev_tx is not None:
                    prev_rec = self._resolve_hiveminder_row(conn, recipient)
                    prev_rec_id = str(prev_rec["account_id"]) if prev_rec is not None else ""
                    if prev_rec_id != str(prev_tx["recipient_id"]) or not math.isclose(
                        float(prev_tx["amount"]), value, rel_tol=0.0, abs_tol=1e-9
                    ):
                        raise ValueError("idempotency_key was already used with different transfer parameters")
                    s_bal = self._balance(conn, sender_acct.account_id)
                    return {
                        "transfer_id": str(prev_tx["transfer_id"]),
                        "sender_id": str(prev_tx["sender_id"]),
                        "sender_handle": str(prev_tx["sender_handle"]),
                        "recipient_id": str(prev_tx["recipient_id"]),
                        "recipient_handle": str(prev_tx["recipient_handle"]),
                        "amount_hmt": float(prev_tx["amount"]),
                        "memo": str(prev_tx["memo"]),
                        "sender_balance": s_bal,
                        "sender_balance_hmt": s_bal,
                        "sender_compute_points": int(round(s_bal)),
                        "idempotent_replay": True,
                        "amcp_event_id": prev_tx["amcp_event_id"],
                        "utc": float(prev_tx["utc"]),
                    }

            recipient_row = self._resolve_hiveminder_row(conn, recipient)
            if recipient_row is None:
                raise UnknownAccount(recipient)
            recipient_acct = self._row_account(recipient_row)
            if recipient_acct.kind != KIND_USER or recipient_acct.is_test:
                raise PermissionError("Only real user accounts may send or receive HMT point transfers.")
            if recipient_acct.account_id == sender_acct.account_id:
                raise ValueError("Cannot transfer HMT points to the same account.")

            sender_bal = self._balance(conn, sender_acct.account_id)
            if sender_bal < value:
                raise InsufficientBalance(f"balance {sender_bal:.6f} < transfer {value:.6f}")

            transfer_id = "txf-" + secrets.token_hex(12)
            ledger_ref = f"p2p:{transfer_id}:{sender_acct.handle}->{recipient_acct.handle}"
            self._append(conn, sender_acct.account_id, -value, "transfer_out", ledger_ref, stamp)
            self._append(conn, recipient_acct.account_id, value, "transfer_in", ledger_ref, stamp)
            conn.execute(
                "INSERT INTO point_transfers("
                "transfer_id, sender_id, sender_handle, recipient_id, recipient_handle, "
                "amount, memo, idempotency_key, amcp_event_id, utc"
                ") VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    transfer_id,
                    sender_acct.account_id,
                    sender_acct.handle,
                    recipient_acct.account_id,
                    recipient_acct.handle,
                    value,
                    clean_memo,
                    scoped_idem,
                    amcp_event_id,
                    stamp,
                ),
            )
            new_sender_bal = self._balance(conn, sender_acct.account_id)
            return {
                "transfer_id": transfer_id,
                "sender_id": sender_acct.account_id,
                "sender_handle": sender_acct.handle,
                "recipient_id": recipient_acct.account_id,
                "recipient_handle": recipient_acct.handle,
                "amount_hmt": value,
                "memo": clean_memo,
                "sender_balance": new_sender_bal,
                "sender_balance_hmt": new_sender_bal,
                "sender_compute_points": int(round(new_sender_bal)),
                "idempotent_replay": False,
                "amcp_event_id": amcp_event_id,
                "utc": stamp,
            }

    def attach_transfer_amcp_event(self, transfer_id: str, amcp_event_id: str) -> None:
        """Record the published AMCP/Kafka ``event_id`` on an existing ``point_transfers`` row."""
        with self._tx() as conn:
            conn.execute(
                "UPDATE point_transfers SET amcp_event_id = ? WHERE transfer_id = ?",
                (str(amcp_event_id), str(transfer_id)),
            )

    def list_point_transfers(self, account_id: str, limit: int = 25) -> list[dict[str, Any]]:
        """Return recent sent and received peer-to-peer HMT transfers for ``account_id``."""
        cap = max(1, min(int(limit), 100))
        with self._lock:
            rows = self._conn.execute(
                "SELECT transfer_id, sender_id, sender_handle, recipient_id, recipient_handle, "
                "amount, memo, amcp_event_id, utc "
                "FROM point_transfers "
                "WHERE sender_id = ? OR recipient_id = ? "
                "ORDER BY utc DESC, rowid DESC LIMIT ?",
                (account_id, account_id, cap),
            ).fetchall()
        return [
            {
                "transfer_id": str(r["transfer_id"]),
                "direction": "sent" if str(r["sender_id"]) == account_id else "received",
                "sender_handle": str(r["sender_handle"]),
                "recipient_handle": str(r["recipient_handle"]),
                "amount_hmt": float(r["amount"]),
                "memo": str(r["memo"]),
                "amcp_event_id": r["amcp_event_id"],
                "utc": float(r["utc"]),
            }
            for r in rows
        ]









