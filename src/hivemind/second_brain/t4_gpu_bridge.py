# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""GCP Tesla T4 GPU First-Priority Bridge & Embedding Client (socreateai-agora-hermes-node1).

Connects over private VPC (us-east4-b, 10.150.0.6) to:
  1. Leased vLLM Pooling endpoint (:8099, --runner pooling --dtype float16)
  2. JEPA-LeanLM v2 CPU 1536-dim embedder (:8096, 0 MiB VRAM) & daemon (:8094)
  3. Ollama on T4 (:11434, keep_alive=2m, respecting 07:00-16:59 UTC daytime window)

Falls back deterministically to CPU embedding on the Second Brain VM whenever the T4
is outside the daytime window, leased by another job, or unreachable, so live queries
never stall and the >= 4,300 MiB T4 VRAM floor is never violated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime
import hashlib
import math
import re
from typing import Any

import httpx

from hivemind.second_brain.config import SecondBrainConfig


_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]{2,}")


@dataclass(frozen=True)
class T4ProbeStatus:
    """Live connectivity and policy readiness report for the GCP T4 GPU node."""

    vpc_host: str
    utc_hour: int
    in_daytime_window: bool
    vllm_pooling_ok: bool
    jepa_embed_ok: bool
    jepa_daemon_ok: bool
    ollama_ok: bool
    ollama_models: tuple[str, ...]
    active_embed_backend: str
    min_free_vram_guard_mib: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def deterministic_cpu_embed(text: str, dim: int = 384) -> list[float]:
    """Fast, zero-VRAM deterministic feature-hashing dense embedding (L2-normalized).

    Used as the fail-safe CPU fallback when neither T4 vLLM pooling nor a local ONNX
    encoder is reachable, ensuring hybrid Qdrant + BM25 search always remains online.
    """
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    # Unigrams + bigrams for code/Lean identifier sensitivity
    grams = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for gram in grams:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        bucket = val % dim
        vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [round(v / norm, 6) for v in vec]
    return vec


def _fit_dim(vec: list[float], target_dim: int) -> list[float]:
    """Matryoshka-compatible truncation or zero-pad + L2 re-normalization."""
    if len(vec) == target_dim:
        out = vec
    elif len(vec) > target_dim:
        out = vec[:target_dim]
    else:
        out = vec + [0.0] * (target_dim - len(vec))
    norm = math.sqrt(sum(v * v for v in out))
    if norm > 0.0:
        return [round(v / norm, 6) for v in out]
    return out


class T4GpuBridge:
    """Lease-aware, VPC-first client for the GCP Tesla T4 GPU node with CPU fallback."""

    def __init__(self, config: SecondBrainConfig, *, timeout_s: float = 2.5) -> None:
        self.config = config
        self.timeout_s = timeout_s

    def is_daytime_window(self, now_utc: datetime.datetime | None = None) -> bool:
        now = now_utc or datetime.datetime.now(datetime.timezone.utc)
        return self.config.t4_daytime_start_utc <= now.hour < self.config.t4_daytime_end_utc

    def probe(self, now_utc: datetime.datetime | None = None) -> T4ProbeStatus:
        """Read-only probe of all endpoints on socreateai-agora-hermes-node1 (10.150.0.6)."""
        now = now_utc or datetime.datetime.now(datetime.timezone.utc)
        in_window = self.is_daytime_window(now)
        vllm_ok = False
        jepa_embed_ok = False
        jepa_daemon_ok = False
        ollama_ok = False
        ollama_models: list[str] = []

        with httpx.Client(timeout=self.timeout_s) as client:
            try:
                r = client.get(f"{self.config.t4_vllm_pooling_url}/health")
                vllm_ok = r.status_code == 200
            except Exception:
                vllm_ok = False
            try:
                r = client.get(f"{self.config.t4_jepa_embed_url}/health")
                jepa_embed_ok = r.status_code == 200
            except Exception:
                jepa_embed_ok = False
            try:
                r = client.get(f"{self.config.t4_jepa_daemon_url}/v2/health")
                jepa_daemon_ok = r.status_code == 200
            except Exception:
                jepa_daemon_ok = False
            try:
                r = client.get(f"{self.config.t4_ollama_url}/api/tags")
                if r.status_code == 200:
                    ollama_ok = True
                    tags = r.json().get("models", [])
                    ollama_models = [str(m.get("name", "")) for m in tags if m.get("name")]
            except Exception:
                ollama_ok = False

        if vllm_ok and in_window:
            backend = "t4_vllm_pooling_fp16"
        elif jepa_embed_ok:
            backend = "t4_node1_jepa_leanlm_cpu_0vram"
        elif ollama_ok and in_window:
            backend = "t4_ollama_leased"
        else:
            backend = "local_cpu_fallback_0vram"

        return T4ProbeStatus(
            vpc_host=self.config.t4_vpc_host,
            utc_hour=now.hour,
            in_daytime_window=in_window,
            vllm_pooling_ok=vllm_ok,
            jepa_embed_ok=jepa_embed_ok,
            jepa_daemon_ok=jepa_daemon_ok,
            ollama_ok=ollama_ok,
            ollama_models=tuple(ollama_models[:20]),
            active_embed_backend=backend,
            min_free_vram_guard_mib=self.config.t4_min_free_vram_mib,
        )

    def embed_texts(
        self,
        texts: list[str],
        *,
        domain: str = "general",
        allow_t4_gpu: bool = True,
        now_utc: datetime.datetime | None = None,
    ) -> tuple[list[list[float]], str]:
        """Embed texts using T4 GPU first (when healthy & in window), else CPU fallback."""
        if not texts:
            return [], "empty"

        in_window = self.is_daytime_window(now_utc)
        target_dim = self.config.embedding_dim

        # 1. Lean 4 domain prefers 0-VRAM JEPA-LeanLM v2 Run 6F embedder on node1:8096
        if domain == "lean4":
            try:
                with httpx.Client(timeout=self.timeout_s * 2) as client:
                    r = client.post(
                        f"{self.config.t4_jepa_embed_url}/v1/embeddings",
                        json={"model": "jepa-leanlm-v2-infonce:latest", "input": texts},
                    )
                    if r.status_code == 200:
                        data = r.json().get("data", [])
                        vecs = [_fit_dim(list(row["embedding"]), target_dim) for row in data]
                        if len(vecs) == len(texts):
                            return vecs, "t4_node1_jepa_leanlm_cpu_0vram"
            except Exception:
                pass

        # 2. First priority GPU: leased vLLM pooling endpoint on T4 (:8099, FP16)
        if allow_t4_gpu and in_window:
            try:
                with httpx.Client(timeout=self.timeout_s * 3) as client:
                    r = client.post(
                        f"{self.config.t4_vllm_pooling_url}/v1/embeddings",
                        json={"model": self.config.embedding_model, "input": texts},
                    )
                    if r.status_code == 200:
                        data = r.json().get("data", [])
                        vecs = [_fit_dim(list(row["embedding"]), target_dim) for row in data]
                        if len(vecs) == len(texts):
                            return vecs, "t4_vllm_pooling_fp16"
            except Exception:
                pass

        # 3. Deterministic 0-VRAM CPU fallback
        return [deterministic_cpu_embed(t, dim=target_dim) for t in texts], "local_cpu_fallback_0vram"
