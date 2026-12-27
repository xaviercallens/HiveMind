# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-trust secret & PII scrubber enforcing AgoraSpec.SecondBrainWiki Theorem 3.5."""

from __future__ import annotations

from dataclasses import dataclass
import re


_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}\b")),
    ("openai_anthropic_key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("gcp_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("hivemind_key", re.compile(r"\bhm-[A-Za-z0-9_-]{16,}\b")),
    ("bearer_secret", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{20,}")),
    ("hmac_hex_env", re.compile(r"(?i)(?:HMAC_KEYS|API_KEY|SECRET|TOKEN|PASSWORD|PrivateKey)\s*[:=]\s*['\"]?[A-Za-z0-9+/=_-]{16,}['\"]?")),
    ("email_pii", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)


@dataclass(frozen=True)
class ScrubResult:
    """Result of deterministic secret scrubbing."""

    scrubbed_text: str
    redacted_kinds: tuple[str, ...]
    remaining_secret_hits: int

    @property
    def persistence_allowed(self) -> bool:
        """Mirrors Lean 4 Theorem 3.5: allowStmPersistence(hits) = (hits == 0)."""
        return self.remaining_secret_hits == 0


def scrub_text(text: str) -> ScrubResult:
    """Deterministically redact secrets and private e-mails, then re-verify 0 hits remain."""
    current = text
    redacted: list[str] = []
    for name, pattern in _SECRET_PATTERNS:
        if pattern.search(current):
            redacted.append(name)
            current = pattern.sub(f"[REDACTED:{name}]", current)

    # Re-scan scrubbed output to guarantee Theorem 3.5 (remaining_secret_hits == 0)
    remaining = 0
    for _name, pattern in _SECRET_PATTERNS:
        if pattern.search(current):
            remaining += 1

    return ScrubResult(
        scrubbed_text=current,
        redacted_kinds=tuple(redacted),
        remaining_secret_hits=remaining,
    )


def assert_zero_secrets(text: str) -> str:
    """Scrub text and fail closed if any secret pattern persists."""
    res = scrub_text(text)
    if not res.persistence_allowed:
        raise ValueError(f"Zero-trust scrubber failed closed: {res.remaining_secret_hits} residual secret hits")
    return res.scrubbed_text
