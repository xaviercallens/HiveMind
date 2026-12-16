# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Compact Paired-View JEPA Semantic Alveole Router with Temperature Calibration and OOD Guard.

Implements Paper v4.4.0 Section 15.4 Opportunity J4 (``JEPA MoE Router``, DOI
``10.5281/zenodo.24553269``) strictly on CPU (``0 MiB`` GPU VRAM, ``0`` external network
calls, ``0`` subprocess invocations, ``0`` backpropagation steps):

1. **Deterministic CPU Feature Extraction & Compact Paired-View JEPA Encoder:**
   Maps prompt text (via SHA-256 signed word/stem/bigram/char-ngram hashing) or numeric
   prompt feature vectors into a compact unit-normalized latent space via closed-form
   ridge alignment against paired ``(user prompt <-> winning Alveole)`` views under a
   versioned, SHA-256-bound :class:`hivemind.jepa.spec.JepaSpec` (including hash-replayable
   ``sha256(seed, step, row, k)`` dropout and prototype RankMe/isotropy verification).
2. **Cosine Prototype Routing with Calibrated Softmax Temperature:**
   Scores unit-normalized prompt embeddings against unit-normalized Alveole specialist
   prototypes via exact cosine similarity, converts similarities to a probability simplex
   ``softmax(cos / tau)``, and calibrates ``tau > 0`` deterministically on CPU to reduce
   NLL/ECE while strictly preserving argmax ranking (Theorem 15.1(3)).
3. **Out-of-Distribution (OOD) Entropy & Similarity Fallback Guard:**
   Projects out-of-span prompt energy into an orthogonal residual subspace inside the
   compact encoder and falls back safely to ``general_chat`` whenever normalized Shannon
   entropy exceeds ``max_normalized_entropy``, maximum cosine similarity drops below
   ``min_cosine_similarity``, top-2 margin falls below ``min_top2_margin``, or input norm
   vanishes.
4. **Deterministic Privacy-Preserving SHA-256 Routing Receipts:**
   Emits canonical SHA-256 routing receipts carrying ``prompt_sha256`` (never raw prompt
   text), ``router_sha256``, ``jepa_spec_sha256``, simplex-verified ``routing_weights``
   and ``dispatch_weights``, and independent provenance verification.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from hivemind.jepa.nullspace_jepa_rescuer import (
    NullspaceJepaRescueConfig,
    compute_payload_sha256,
    compute_state_sha256,
    measure_rankme_and_cosine_isotropy,
)
from hivemind.jepa.spec import JepaSpec, step_uniform
from hivemind.verification.bee_energy import exact_mcnemar_p

SEMANTIC_ROUTER_SCHEMA: str = "hivemind.jepa.semantic_alveole_router/1"
SEMANTIC_ROUTING_RECEIPT_OBJECT: str = "hivemind.jepa.semantic_alveole_routing_receipt"
SEMANTIC_BENCHMARK_RECEIPT_OBJECT: str = "hivemind.jepa.semantic_router_benchmark_receipt"

DEFAULT_ALVEOLE_DOMAINS: tuple[str, ...] = (
    "code_python",
    "math_reasoning",
    "physics_sim",
    "systems_rust",
    "cyber_sec",
    "bio_med",
    "general_chat",
    "formal_lean4",
)
DEFAULT_FALLBACK_ALVEOLE: str = "general_chat"

DEFAULT_FEATURE_DIM: int = 256
DEFAULT_TEMPERATURE: float = 0.15
DEFAULT_RIDGE_LAMBDA: float = 0.25
DEFAULT_RESIDUAL_DIM: int = 24
DEFAULT_RESIDUAL_SCALE: float = 1.0
DEFAULT_MAX_NORMALIZED_ENTROPY: float = 0.85
DEFAULT_MIN_COSINE_SIMILARITY: float = 0.20
DEFAULT_MIN_TOP2_MARGIN: float = 0.0
DEFAULT_TOP_K: int = 2
DEFAULT_ECE_BINS: int = 10
DEFAULT_MIN_NORMALIZED_RANKME: float = 0.25
DEFAULT_MIN_PROTOTYPE_ONE_MINUS_COS: float = 0.15
DEFAULT_EPS: float = 1e-8

DEFAULT_KEYWORD_ALVEOLE_RULES: dict[str, tuple[str, ...]] = {
    "code_python": (
        "python",
        "pytest",
        "pytorch",
        "fastapi",
        "pydantic",
        "numpy",
        "scipy",
        "pandas",
        "asyncio",
        "qlora",
    ),
    "math_reasoning": (
        "eigenvalue",
        "integral",
        "matrix",
        "determinant",
        "polynomial",
        "calculus",
        "fourier",
        "laplacian",
        "topology",
    ),
    "physics_sim": (
        "navier-stokes",
        "symplectic",
        "hamiltonian",
        "kepler",
        "exoplanet",
        "superfluid",
        "schwarzschild",
        "kerr",
        "reynolds",
        "lagrangian",
    ),
    "systems_rust": (
        "rust",
        "cargo",
        "tokio",
        "borrow checker",
        "rustc",
        "crate",
        "rayon",
        "serde",
    ),
    "cyber_sec": (
        "cve",
        "sql injection",
        "xss",
        "privilege escalation",
        "ed25519",
        "tls",
        "firewall",
        "malware",
        "exploit",
    ),
    "bio_med": (
        "protein",
        "genome",
        "dna",
        "rna",
        "crispr",
        "clinical trial",
        "pharmacology",
        "enzyme",
        "antibody",
        "mrna",
    ),
    "formal_lean4": (
        "lean4",
        "lean 4",
        "mathlib",
        "theorem",
        "lemma",
        "sorry",
        "tactic",
        "omega",
        "rfl",
    ),
}

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_GOLDEN_RATIO = 0.5 * (math.sqrt(5.0) - 1.0)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "best",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "over",
        "should",
        "that",
        "the",
        "their",
        "this",
        "to",
        "using",
        "via",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "pour",
        "avec",
        "dans",
        "des",
        "les",
        "une",
        "sur",
        "par",
        "est",
        "sont",
    }
)


# ---------------------------------------------------------------------------
# 1. Validation Helpers & Configuration
# ---------------------------------------------------------------------------


def _require_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return int(value)


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if (strict_min and out <= min_value) or (not strict_min and out < min_value):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _to_cpu_f64_tensor(data: Any, name: str, *, ndim: int) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        if not data.is_floating_point():
            raise TypeError(f"{name} tensor must be floating-point, got {data.dtype}")
        out = data.detach().to(device="cpu", dtype=torch.float64).contiguous()
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        try:
            out = torch.tensor(data, dtype=torch.float64, device="cpu").contiguous()
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} could not be converted to float64 tensor") from exc
    else:
        raise TypeError(f"{name} must be a torch.Tensor or numeric sequence, got {type(data).__name__}")
    if out.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    if out.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {tuple(out.shape)}")
    if not bool(torch.isfinite(out).all().item()):
        raise ValueError(f"{name} contains non-finite values")
    return out


def _normalize_alveole_names(names: Sequence[str], fallback_alveole: str) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence) or len(names) < 2:
        raise ValueError("alveole_names must be a sequence of at least 2 unique non-empty names")
    cleaned = tuple(_require_nonempty_str(n, f"alveole_names[{i}]") for i, n in enumerate(names))
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("alveole_names must not contain duplicates")
    if fallback_alveole not in cleaned:
        raise ValueError(f"fallback_alveole {fallback_alveole!r} must be present in alveole_names")
    return cleaned


def _stable_softmax_1d(logits: torch.Tensor) -> torch.Tensor:
    shifted = logits - torch.max(logits)
    exps = torch.exp(shifted)
    return exps / torch.sum(exps)


def _stable_softmax_2d(logits: torch.Tensor) -> torch.Tensor:
    shifted = logits - torch.max(logits, dim=1, keepdim=True).values
    exps = torch.exp(shifted)
    return exps / torch.sum(exps, dim=1, keepdim=True)


def _default_jepa_pairs_spec() -> JepaSpec:
    return JepaSpec(mode="pairs", lam=1.0, stopgrad=True, center=True, dropout=0.0, seed=42)


@dataclass(frozen=True)
class SemanticAlveoleRouterConfig:
    """Validated configuration governing the compact paired-view JEPA semantic Alveole router."""

    fallback_alveole: str = DEFAULT_FALLBACK_ALVEOLE
    temperature: float = DEFAULT_TEMPERATURE
    max_normalized_entropy: float = DEFAULT_MAX_NORMALIZED_ENTROPY
    min_cosine_similarity: float = DEFAULT_MIN_COSINE_SIMILARITY
    min_top2_margin: float = DEFAULT_MIN_TOP2_MARGIN
    top_k: int = DEFAULT_TOP_K
    ridge_lambda: float = DEFAULT_RIDGE_LAMBDA
    feature_dim: int = DEFAULT_FEATURE_DIM
    char_ngram_range: tuple[int, int] = (3, 5)
    ece_bins: int = DEFAULT_ECE_BINS
    min_normalized_rankme: float = DEFAULT_MIN_NORMALIZED_RANKME
    min_prototype_one_minus_cos: float = DEFAULT_MIN_PROTOTYPE_ONE_MINUS_COS
    jepa_spec: JepaSpec = field(default_factory=_default_jepa_pairs_spec)
    eps: float = DEFAULT_EPS

    def __post_init__(self) -> None:
        cleaned_fb = _require_nonempty_str(self.fallback_alveole, "fallback_alveole")
        object.__setattr__(self, "fallback_alveole", cleaned_fb)
        _require_finite_float(self.temperature, "temperature", min_value=0.0, strict_min=True)
        _require_finite_float(
            self.max_normalized_entropy,
            "max_normalized_entropy",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
        )
        _require_finite_float(self.min_cosine_similarity, "min_cosine_similarity", min_value=-1.0, max_value=1.0)
        _require_finite_float(self.min_top2_margin, "min_top2_margin", min_value=0.0, max_value=2.0)
        _require_int(self.top_k, "top_k", min_value=1)
        _require_finite_float(self.ridge_lambda, "ridge_lambda", min_value=0.0, strict_min=True)
        _require_int(self.feature_dim, "feature_dim", min_value=8)
        if not isinstance(self.char_ngram_range, Sequence) or len(self.char_ngram_range) != 2:
            raise ValueError("char_ngram_range must be a 2-tuple (min_n, max_n)")
        n_lo = _require_int(self.char_ngram_range[0], "char_ngram_range[0]", min_value=2)
        n_hi = _require_int(self.char_ngram_range[1], "char_ngram_range[1]", min_value=n_lo)
        object.__setattr__(self, "char_ngram_range", (n_lo, n_hi))
        _require_int(self.ece_bins, "ece_bins", min_value=1)
        _require_finite_float(
            self.min_normalized_rankme,
            "min_normalized_rankme",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
        )
        _require_finite_float(
            self.min_prototype_one_minus_cos,
            "min_prototype_one_minus_cos",
            min_value=0.0,
            max_value=2.0,
            strict_min=True,
        )
        if not isinstance(self.jepa_spec, JepaSpec):
            raise TypeError(f"jepa_spec must be a JepaSpec, got {type(self.jepa_spec).__name__}")
        if self.jepa_spec.mode != "pairs":
            raise ValueError(f"SemanticAlveoleRouterConfig requires jepa_spec.mode == 'pairs', got {self.jepa_spec.mode!r}")
        _require_finite_float(self.eps, "eps", min_value=0.0, strict_min=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fallback_alveole": self.fallback_alveole,
            "temperature": self.temperature,
            "max_normalized_entropy": self.max_normalized_entropy,
            "min_cosine_similarity": self.min_cosine_similarity,
            "min_top2_margin": self.min_top2_margin,
            "top_k": self.top_k,
            "ridge_lambda": self.ridge_lambda,
            "feature_dim": self.feature_dim,
            "char_ngram_range": list(self.char_ngram_range),
            "ece_bins": self.ece_bins,
            "min_normalized_rankme": self.min_normalized_rankme,
            "min_prototype_one_minus_cos": self.min_prototype_one_minus_cos,
            "jepa_spec": asdict(self.jepa_spec),
            "jepa_spec_sha256": self.jepa_spec.spec_sha256(),
            "eps": self.eps,
        }


# ---------------------------------------------------------------------------
# 2. Deterministic CPU Prompt Feature Extractor (Zero External Downloads)
# ---------------------------------------------------------------------------


def _fold_ascii_lower(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def _signed_hash_slot(feature_key: str, feature_dim: int) -> tuple[int, float]:
    digest = hashlib.sha256(feature_key.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % feature_dim
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return idx, sign


def extract_prompt_features(
    prompt: str,
    *,
    feature_dim: int = DEFAULT_FEATURE_DIM,
    char_ngram_range: tuple[int, int] = (3, 5),
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """Deterministically hash prompt text into a unit-normalized CPU ``float64`` feature vector."""
    if not isinstance(prompt, str):
        raise TypeError(f"prompt must be a str, got {type(prompt).__name__}")
    dim = _require_int(feature_dim, "feature_dim", min_value=8)
    if not isinstance(char_ngram_range, Sequence) or len(char_ngram_range) != 2:
        raise ValueError("char_ngram_range must be a 2-tuple (min_n, max_n)")
    n_lo = _require_int(char_ngram_range[0], "char_ngram_range[0]", min_value=2)
    n_hi = _require_int(char_ngram_range[1], "char_ngram_range[1]", min_value=n_lo)
    eps_f = _require_finite_float(eps, "eps", min_value=0.0, strict_min=True)

    raw_tokens = _TOKEN_RE.findall(_fold_ascii_lower(prompt))
    tokens = [tok for tok in raw_tokens if len(tok) >= 2 and tok not in _STOPWORDS]
    if not tokens:
        return torch.zeros(dim, dtype=torch.float64, device="cpu")

    counts: dict[str, float] = {}
    for tok in tokens:
        counts[f"w:{tok}"] = counts.get(f"w:{tok}", 0.0) + 1.5
        if len(tok) >= 5:
            stem = tok[:5]
            counts[f"s:{stem}"] = counts.get(f"s:{stem}", 0.0) + 1.0
        padded = f"<{tok}>"
        p_len = len(padded)
        for n_len in range(n_lo, min(n_hi, p_len) + 1):
            for start in range(p_len - n_len + 1):
                gram = padded[start : start + n_len]
                counts[f"c{n_len}:{gram}"] = counts.get(f"c{n_len}:{gram}", 0.0) + 0.5

    for idx in range(len(tokens) - 1):
        bg = f"b:{tokens[idx]}_{tokens[idx + 1]}"
        counts[bg] = counts.get(bg, 0.0) + 1.0

    buf = [0.0] * dim
    for feat_key, raw_weight in counts.items():
        slot, sign = _signed_hash_slot(feat_key, dim)
        buf[slot] += sign * (1.0 + math.log(raw_weight))

    norm = math.sqrt(sum(v * v for v in buf))
    if norm <= eps_f:
        return torch.zeros(dim, dtype=torch.float64, device="cpu")
    inv_norm = 1.0 / norm
    return torch.tensor([v * inv_norm for v in buf], dtype=torch.float64, device="cpu")


def extract_prompt_feature_matrix(
    prompts: Sequence[str],
    *,
    feature_dim: int = DEFAULT_FEATURE_DIM,
    char_ngram_range: tuple[int, int] = (3, 5),
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """Extract a ``[N, feature_dim]`` CPU ``float64`` feature matrix from a prompt sequence."""
    if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence) or not prompts:
        raise ValueError("prompts must be a non-empty sequence of strings")
    rows = [
        extract_prompt_features(p, feature_dim=feature_dim, char_ngram_range=char_ngram_range, eps=eps)
        for p in prompts
    ]
    return torch.stack(rows, dim=0).contiguous()


# ---------------------------------------------------------------------------
# 3. Entropy, Calibration Metrics & Provenance Receipts
# ---------------------------------------------------------------------------


def compute_routing_entropy(
    weights: torch.Tensor | Sequence[float],
    *,
    eps: float = DEFAULT_EPS,
) -> tuple[float, float]:
    """Return ``(shannon_entropy_nats, normalized_entropy)`` for a probability simplex."""
    eps_f = _require_finite_float(eps, "eps", min_value=0.0, strict_min=True)
    w = _to_cpu_f64_tensor(weights, "weights", ndim=1)
    if bool((w < -1e-12).any().item()):
        raise ValueError("weights must be non-negative")
    total = float(w.sum().item())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"weights must sum to 1.0, got {total}")
    k_dim = int(w.shape[0])
    if k_dim == 1:
        return 0.0, 0.0
    w_safe = torch.clamp(w, min=eps_f)
    entropy = max(0.0, float(-(w * torch.log(w_safe)).sum().item()))
    max_ent = math.log(float(k_dim))
    norm_ent = min(1.0, max(0.0, entropy / max_ent))
    return entropy, norm_ent


def compute_calibration_metrics(
    cosines: torch.Tensor | Sequence[Sequence[float]],
    targets: Sequence[int],
    *,
    temperature: float,
    ece_bins: int = DEFAULT_ECE_BINS,
    eps: float = DEFAULT_EPS,
) -> dict[str, float]:
    """Compute NLL, ECE, Brier loss, and top-1 accuracy on CPU for cosine scores at ``temperature``."""
    cos_mat = _to_cpu_f64_tensor(cosines, "cosines", ndim=2)
    tau = _require_finite_float(temperature, "temperature", min_value=0.0, strict_min=True)
    bins = _require_int(ece_bins, "ece_bins", min_value=1)
    eps_f = _require_finite_float(eps, "eps", min_value=0.0, strict_min=True)
    n_samples, k_classes = int(cos_mat.shape[0]), int(cos_mat.shape[1])
    if isinstance(targets, (str, bytes)) or not isinstance(targets, Sequence) or len(targets) != n_samples:
        raise ValueError(f"targets must be a sequence of length {n_samples}")
    tgt_list = [_require_int(t, f"targets[{i}]", min_value=0) for i, t in enumerate(targets)]
    if any(t >= k_classes for t in tgt_list):
        raise ValueError(f"target index out of range [0, {k_classes})")

    tgt_tensor = torch.tensor(tgt_list, dtype=torch.long, device="cpu")
    probs = _stable_softmax_2d(cos_mat / tau)
    row_idx = torch.arange(n_samples, dtype=torch.long, device="cpu")
    true_probs = torch.clamp(probs[row_idx, tgt_tensor], min=eps_f, max=1.0)
    nll = float(-torch.log(true_probs).mean().item())

    one_hot = torch.zeros_like(probs)
    one_hot[row_idx, tgt_tensor] = 1.0
    brier = float(((probs - one_hot) ** 2).sum(dim=1).mean().item())

    conf, preds = torch.max(probs, dim=1)
    correct = (preds == tgt_tensor).to(dtype=torch.float64)
    accuracy = float(correct.mean().item())

    ece = 0.0
    for b_idx in range(bins):
        lo = float(b_idx) / float(bins)
        hi = float(b_idx + 1) / float(bins)
        mask = (conf >= lo) & (conf <= hi) if b_idx == 0 else (conf > lo) & (conf <= hi)
        cnt = int(mask.sum().item())
        if cnt > 0:
            avg_conf = float(conf[mask].mean().item())
            avg_acc = float(correct[mask].mean().item())
            ece += (float(cnt) / float(n_samples)) * abs(avg_acc - avg_conf)

    return {
        "nll": nll,
        "ece": float(ece),
        "brier": brier,
        "accuracy": accuracy,
    }


@dataclass(frozen=True)
class TemperatureCalibrationReport:
    """Deterministic report summarizing post-fit softmax temperature calibration."""

    initial_temperature: float
    calibrated_temperature: float
    n_samples: int
    pre_nll: float
    post_nll: float
    pre_ece: float
    post_ece: float
    pre_brier: float
    post_brier: float
    pre_accuracy: float
    post_accuracy: float
    rank_preserved: bool
    calibration_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SemanticRoutingReceipt:
    """Canonical SHA-256-attested semantic routing decision for one prompt or feature vector."""

    object: str
    schema: str
    router_sha256: str
    jepa_spec_sha256: str
    prompt_sha256: str
    selected_alveole: str
    raw_top_alveole: str
    fallback_triggered: bool
    fallback_reasons: tuple[str, ...]
    temperature: float
    cosine_similarities: dict[str, float]
    routing_weights: dict[str, float]
    dispatch_weights: dict[str, float]
    top1_cosine: float
    top2_margin: float
    shannon_entropy_nats: float
    normalized_entropy: float
    top_k_candidates: tuple[dict[str, Any], ...]
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["fallback_reasons"] = list(self.fallback_reasons)
        data["top_k_candidates"] = [dict(row) for row in self.top_k_candidates]
        return data


def _simplex_map_valid(weights: Any, expected_keys: set[str]) -> bool:
    if not isinstance(weights, Mapping) or set(weights.keys()) != expected_keys:
        return False
    total = 0.0
    for val in weights.values():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        f_val = float(val)
        if not math.isfinite(f_val) or f_val < -1e-12:
            return False
        total += f_val
    return math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9)


def verify_routing_receipt_provenance(receipt: SemanticRoutingReceipt | Mapping[str, Any]) -> bool:
    """Verify canonical SHA-256 provenance, simplex conservation, and fallback invariants."""
    if isinstance(receipt, SemanticRoutingReceipt):
        payload: Mapping[str, Any] = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        payload = receipt
    else:
        return False

    if payload.get("object") != SEMANTIC_ROUTING_RECEIPT_OBJECT:
        return False
    if payload.get("schema") != SEMANTIC_ROUTER_SCHEMA:
        return False

    for hex_key in ("receipt_sha256", "router_sha256", "jepa_spec_sha256", "prompt_sha256"):
        hex_val = payload.get(hex_key)
        if not isinstance(hex_val, str) or not _SHA256_HEX_RE.match(hex_val):
            return False

    core = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    try:
        if payload["receipt_sha256"] != compute_payload_sha256(core):
            return False
    except (TypeError, ValueError):
        return False

    cosines = payload.get("cosine_similarities")
    if not isinstance(cosines, Mapping) or len(cosines) < 2:
        return False
    alveole_keys = set(cosines.keys())
    if not _simplex_map_valid(payload.get("routing_weights"), alveole_keys):
        return False
    if not _simplex_map_valid(payload.get("dispatch_weights"), alveole_keys):
        return False

    temp = payload.get("temperature")
    norm_ent = payload.get("normalized_entropy")
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(float(temp)) or float(temp) <= 0.0:
        return False
    if (
        isinstance(norm_ent, bool)
        or not isinstance(norm_ent, (int, float))
        or not math.isfinite(float(norm_ent))
        or float(norm_ent) < -1e-9
        or float(norm_ent) > 1.0 + 1e-9
    ):
        return False

    fb_trig = payload.get("fallback_triggered")
    fb_reasons = payload.get("fallback_reasons")
    sel = payload.get("selected_alveole")
    raw_top = payload.get("raw_top_alveole")
    if not isinstance(fb_trig, bool) or not isinstance(fb_reasons, Sequence) or isinstance(fb_reasons, (str, bytes)):
        return False
    if sel not in alveole_keys or raw_top not in alveole_keys:
        return False
    if fb_trig and len(fb_reasons) == 0:
        return False
    if (not fb_trig) and (len(fb_reasons) > 0 or sel != raw_top):
        return False
    return True


# ---------------------------------------------------------------------------
# 4. Compact Paired-View JEPA Semantic Alveole Router
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompactPairedViewJepaRouter:
    """Frozen CPU ``float64`` compact paired-view JEPA semantic Alveole router."""

    alveole_names: tuple[str, ...]
    prompt_proj: torch.Tensor
    prompt_bias: torch.Tensor
    alveole_prototypes: torch.Tensor
    latent_center: torch.Tensor
    config: SemanticAlveoleRouterConfig = field(default_factory=SemanticAlveoleRouterConfig)
    prototype_isotropy: dict[str, Any] = field(default_factory=dict)
    router_sha256: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.config, SemanticAlveoleRouterConfig):
            raise TypeError(f"config must be SemanticAlveoleRouterConfig, got {type(self.config).__name__}")
        names = _normalize_alveole_names(self.alveole_names, self.config.fallback_alveole)
        object.__setattr__(self, "alveole_names", names)

        proj = _to_cpu_f64_tensor(self.prompt_proj, "prompt_proj", ndim=2)
        bias = _to_cpu_f64_tensor(self.prompt_bias, "prompt_bias", ndim=1)
        protos_raw = _to_cpu_f64_tensor(self.alveole_prototypes, "alveole_prototypes", ndim=2)
        center = _to_cpu_f64_tensor(self.latent_center, "latent_center", ndim=1)

        latent_dim = int(proj.shape[0])
        if int(bias.shape[0]) != latent_dim:
            raise ValueError(f"prompt_bias dim {int(bias.shape[0])} != latent_dim {latent_dim}")
        if int(center.shape[0]) != latent_dim:
            raise ValueError(f"latent_center dim {int(center.shape[0])} != latent_dim {latent_dim}")
        if int(protos_raw.shape[0]) != len(names) or int(protos_raw.shape[1]) != latent_dim:
            raise ValueError(
                f"alveole_prototypes shape {tuple(protos_raw.shape)} != ({len(names)}, {latent_dim})"
            )

        proto_norms = torch.linalg.vector_norm(protos_raw, dim=1, keepdim=True)
        if bool((proto_norms <= self.config.eps).any().item()):
            raise ValueError("alveole_prototypes must have strictly positive L2 norm per row")
        protos = (protos_raw / proto_norms).contiguous()

        for tensor_val in (proj, bias, protos, center):
            tensor_val.requires_grad_(False)
        object.__setattr__(self, "prompt_proj", proj)
        object.__setattr__(self, "prompt_bias", bias)
        object.__setattr__(self, "alveole_prototypes", protos)
        object.__setattr__(self, "latent_center", center)

        iso_cfg = NullspaceJepaRescueConfig(
            min_normalized_rankme=self.config.min_normalized_rankme,
            min_one_minus_cos=self.config.min_prototype_one_minus_cos,
        )
        iso_rep = measure_rankme_and_cosine_isotropy(protos, config=iso_cfg)
        iso_dict = {
            "rankme": iso_rep.rankme,
            "normalized_rankme": iso_rep.normalized_rankme,
            "mean_pairwise_cosine": iso_rep.mean_pairwise_cosine,
            "one_minus_cosine": iso_rep.one_minus_cosine,
            "collapse_reasons": list(iso_rep.collapse_reasons),
            "passed": iso_rep.passed,
        }
        object.__setattr__(self, "prototype_isotropy", iso_dict)

        state_hash = compute_state_sha256(
            {
                "prompt_proj": proj,
                "prompt_bias": bias,
                "alveole_prototypes": protos,
                "latent_center": center,
            }
        )
        router_hash = compute_payload_sha256(
            {
                "schema": SEMANTIC_ROUTER_SCHEMA,
                "alveole_names": list(names),
                "config": self.config.to_dict(),
                "state_sha256": state_hash,
            }
        )
        object.__setattr__(self, "router_sha256", router_hash)

    @property
    def input_dim(self) -> int:
        return int(self.prompt_proj.shape[1])

    @property
    def latent_dim(self) -> int:
        return int(self.prompt_proj.shape[0])

    @property
    def num_alveoles(self) -> int:
        return len(self.alveole_names)

    @property
    def is_frozen(self) -> bool:
        tensors = (self.prompt_proj, self.prompt_bias, self.alveole_prototypes, self.latent_center)
        return all((not t.requires_grad) and t.device.type == "cpu" for t in tensors)

    def with_temperature(self, new_temperature: float) -> CompactPairedViewJepaRouter:
        """Return a new frozen router instance with updated calibrated softmax temperature."""
        tau = _require_finite_float(new_temperature, "new_temperature", min_value=0.0, strict_min=True)
        new_cfg = SemanticAlveoleRouterConfig(
            fallback_alveole=self.config.fallback_alveole,
            temperature=tau,
            max_normalized_entropy=self.config.max_normalized_entropy,
            min_cosine_similarity=self.config.min_cosine_similarity,
            min_top2_margin=self.config.min_top2_margin,
            top_k=self.config.top_k,
            ridge_lambda=self.config.ridge_lambda,
            feature_dim=self.config.feature_dim,
            char_ngram_range=self.config.char_ngram_range,
            ece_bins=self.config.ece_bins,
            min_normalized_rankme=self.config.min_normalized_rankme,
            min_prototype_one_minus_cos=self.config.min_prototype_one_minus_cos,
            jepa_spec=self.config.jepa_spec,
            eps=self.config.eps,
        )
        return CompactPairedViewJepaRouter(
            alveole_names=self.alveole_names,
            prompt_proj=self.prompt_proj.clone(),
            prompt_bias=self.prompt_bias.clone(),
            alveole_prototypes=self.alveole_prototypes.clone(),
            latent_center=self.latent_center.clone(),
            config=new_cfg,
        )

    @torch.no_grad()
    def encode_prompt_features(self, features: torch.Tensor | Sequence[float]) -> tuple[torch.Tensor, bool]:
        """Encode one prompt feature vector into a unit-norm latent vector (plus zero-norm flag)."""
        x = _to_cpu_f64_tensor(features, "features", ndim=1)
        if int(x.shape[0]) != self.input_dim:
            raise ValueError(f"features dim {int(x.shape[0])} != router input_dim {self.input_dim}")
        x_norm = float(torch.linalg.vector_norm(x).item())
        if x_norm <= self.config.eps:
            return torch.zeros(self.latent_dim, dtype=torch.float64, device="cpu"), True
        z_raw = (self.prompt_proj @ x) + self.prompt_bias - self.latent_center
        z_norm = float(torch.linalg.vector_norm(z_raw).item())
        if z_norm <= self.config.eps:
            return torch.zeros(self.latent_dim, dtype=torch.float64, device="cpu"), True
        return (z_raw / z_norm).detach(), False

    @torch.no_grad()
    def score_prompt_features(
        self,
        features: torch.Tensor | Sequence[float],
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Return ``(cosine_similarities, softmax_weights, is_zero_norm)`` for one feature vector."""
        z_unit, is_zero_norm = self.encode_prompt_features(features)
        if is_zero_norm:
            cosines = torch.zeros(self.num_alveoles, dtype=torch.float64, device="cpu")
        else:
            cosines = torch.clamp(self.alveole_prototypes @ z_unit, min=-1.0, max=1.0)
        weights = _stable_softmax_1d(cosines / self.config.temperature)
        return cosines.detach(), weights.detach(), is_zero_norm

    @torch.no_grad()
    def route_features(
        self,
        features: torch.Tensor | Sequence[float],
        *,
        prompt_sha256: str | None = None,
    ) -> SemanticRoutingReceipt:
        """Route one numeric prompt feature vector with OOD guard and SHA-256 receipt."""
        x = _to_cpu_f64_tensor(features, "features", ndim=1)
        if prompt_sha256 is None:
            prompt_hash = compute_state_sha256({"prompt_features": x})
        else:
            if not isinstance(prompt_sha256, str) or not _SHA256_HEX_RE.match(prompt_sha256):
                raise ValueError("prompt_sha256 must be a 64-character lowercase hex SHA-256 digest")
            prompt_hash = prompt_sha256

        cosines, weights, is_zero_norm = self.score_prompt_features(x)
        ent_nats, norm_ent = compute_routing_entropy(weights, eps=self.config.eps)

        cos_list = [float(v) for v in cosines.tolist()]
        w_list = [float(v) for v in weights.tolist()]
        ranked_indices = sorted(range(self.num_alveoles), key=lambda idx: (-cos_list[idx], idx))
        raw_top_idx = ranked_indices[0]
        second_idx = ranked_indices[1]
        raw_top_alveole = self.alveole_names[raw_top_idx]
        top1_cos = cos_list[raw_top_idx]
        top2_margin = top1_cos - cos_list[second_idx]

        reasons: list[str] = []
        if is_zero_norm:
            reasons.append("zero_norm_input")
        if norm_ent > self.config.max_normalized_entropy:
            reasons.append("high_routing_entropy")
        if top1_cos < self.config.min_cosine_similarity:
            reasons.append("low_max_cosine_similarity")
        if self.config.min_top2_margin > 0.0 and top2_margin < self.config.min_top2_margin:
            reasons.append("low_top2_margin")

        fallback_triggered = len(reasons) > 0
        selected_alveole = self.config.fallback_alveole if fallback_triggered else raw_top_alveole

        cos_map = {name: cos_list[i] for i, name in enumerate(self.alveole_names)}
        weight_map = {name: w_list[i] for i, name in enumerate(self.alveole_names)}
        if fallback_triggered:
            dispatch_map = {name: (1.0 if name == selected_alveole else 0.0) for name in self.alveole_names}
        else:
            dispatch_map = dict(weight_map)

        k_take = min(self.config.top_k, self.num_alveoles)
        top_k_candidates = tuple(
            {
                "alveole": self.alveole_names[idx],
                "cosine": cos_list[idx],
                "weight": w_list[idx],
            }
            for idx in ranked_indices[:k_take]
        )

        core_payload = {
            "object": SEMANTIC_ROUTING_RECEIPT_OBJECT,
            "schema": SEMANTIC_ROUTER_SCHEMA,
            "router_sha256": self.router_sha256,
            "jepa_spec_sha256": self.config.jepa_spec.spec_sha256(),
            "prompt_sha256": prompt_hash,
            "selected_alveole": selected_alveole,
            "raw_top_alveole": raw_top_alveole,
            "fallback_triggered": fallback_triggered,
            "fallback_reasons": list(reasons),
            "temperature": self.config.temperature,
            "cosine_similarities": cos_map,
            "routing_weights": weight_map,
            "dispatch_weights": dispatch_map,
            "top1_cosine": top1_cos,
            "top2_margin": top2_margin,
            "shannon_entropy_nats": ent_nats,
            "normalized_entropy": norm_ent,
            "top_k_candidates": [dict(c) for c in top_k_candidates],
        }
        receipt_hash = compute_payload_sha256(core_payload)
        return SemanticRoutingReceipt(
            object=SEMANTIC_ROUTING_RECEIPT_OBJECT,
            schema=SEMANTIC_ROUTER_SCHEMA,
            router_sha256=self.router_sha256,
            jepa_spec_sha256=self.config.jepa_spec.spec_sha256(),
            prompt_sha256=prompt_hash,
            selected_alveole=selected_alveole,
            raw_top_alveole=raw_top_alveole,
            fallback_triggered=fallback_triggered,
            fallback_reasons=tuple(reasons),
            temperature=self.config.temperature,
            cosine_similarities=cos_map,
            routing_weights=weight_map,
            dispatch_weights=dispatch_map,
            top1_cosine=top1_cos,
            top2_margin=top2_margin,
            shannon_entropy_nats=ent_nats,
            normalized_entropy=norm_ent,
            top_k_candidates=top_k_candidates,
            receipt_sha256=receipt_hash,
        )

    def route_prompt(self, prompt: str) -> SemanticRoutingReceipt:
        """Hash prompt text into features and route with privacy-preserving SHA-256 receipt."""
        if not isinstance(prompt, str):
            raise TypeError(f"prompt must be a str, got {type(prompt).__name__}")
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        feats = extract_prompt_features(
            prompt,
            feature_dim=self.input_dim,
            char_ngram_range=self.config.char_ngram_range,
            eps=self.config.eps,
        )
        return self.route_features(feats, prompt_sha256=prompt_hash)

    def route_batch_features(
        self,
        feature_matrix: torch.Tensor | Sequence[Sequence[float]],
    ) -> tuple[SemanticRoutingReceipt, ...]:
        """Deterministically route a 2D batch ``[N, input_dim]`` of prompt feature vectors."""
        mat = _to_cpu_f64_tensor(feature_matrix, "feature_matrix", ndim=2)
        if int(mat.shape[1]) != self.input_dim:
            raise ValueError(f"feature_matrix width {int(mat.shape[1])} != router input_dim {self.input_dim}")
        return tuple(self.route_features(mat[i]) for i in range(int(mat.shape[0])))

    def route_batch_prompts(self, prompts: Sequence[str]) -> tuple[SemanticRoutingReceipt, ...]:
        """Deterministically route a non-empty sequence of text prompts."""
        if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence) or not prompts:
            raise ValueError("prompts must be a non-empty sequence of strings")
        return tuple(self.route_prompt(p) for p in prompts)

    @torch.no_grad()
    def certify_router_lipschitz(self) -> dict[str, float]:
        """Compute outward-rounded L2 spectral norm upper bound on ``prompt_proj``."""
        smax = float(torch.linalg.svdvals(self.prompt_proj).max().item())
        upper = math.nextafter(math.nextafter(smax * (1.0 + 1e-12), math.inf), math.inf)
        return {
            "prompt_proj_spectral_norm_upper": float(upper),
            "temperature": float(self.config.temperature),
            "normalized_entropy_cosine_lipschitz_upper": float(
                math.nextafter(2.0 / self.config.temperature, math.inf)
            ),
        }

    @torch.no_grad()
    def route_features_e8_certified(
        self,
        features: torch.Tensor | Sequence[float],
        *,
        scale: float = 0.03,
        prompt_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Route an E8-compressed prompt feature vector with mathematically certified zero-misroute guard.

        Quantizes ``features`` (padded to a multiple of 8 if needed; exact 32 x 8 E8 blocks for
        default ``input_dim=256``) onto ``scale * E8^k``, propagates outward-rounded Cauchy-Schwarz
        and normalized-entropy Lipschitz bounds (``|Delta H_norm| <= 2 * eps_cos / tau``), and emits
        a certified decision directly from E8 codewords ONLY when top-1 winner AND all OOD triggers
        are provably invariant; otherwise escalates cleanly to exact ``route_features``.
        """
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or float(scale) <= 0.0:
            raise ValueError("scale must be a positive finite float")
        x = _to_cpu_f64_tensor(features, "features", ndim=1)
        if int(x.shape[0]) != self.input_dim:
            raise ValueError(f"features dim {int(x.shape[0])} != router input_dim {self.input_dim}")

        from hivemind.compress.lattice_quantizer import factorised_rate_bits_per_dim, nearest_e8

        s = float(scale)
        pad = (-self.input_dim) % 8
        x_pad = torch.cat([x, torch.zeros(pad, dtype=torch.float64)]) if pad else x
        rows = x_pad.numpy().reshape(-1, 8) / s
        cw = nearest_e8(rows)
        x_hat_np = (cw * s).reshape(-1)[: self.input_dim]
        x_hat = torch.from_numpy(x_hat_np.copy())
        rate_bpd = float(factorised_rate_bits_per_dim("E8", cw))

        eps_x = math.nextafter(
            math.nextafter(float(torch.linalg.vector_norm(x - x_hat).item()) * (1.0 + 1e-13), math.inf),
            math.inf,
        )
        lip = self.certify_router_lipschitz()
        l_proj = lip["prompt_proj_spectral_norm_upper"]
        eps_raw = math.nextafter(math.nextafter(l_proj * eps_x * (1.0 + 1e-13), math.inf), math.inf)

        # Evaluate router on E8-compressed prompt vector
        z_raw_hat = (self.prompt_proj @ x_hat) + self.prompt_bias - self.latent_center
        z_norm_hat = float(torch.linalg.vector_norm(z_raw_hat).item())
        x_norm_hat = float(torch.linalg.vector_norm(x_hat).item())

        # Can certify directly only when neither x nor z_raw can cross the zero-norm floor
        certified_direct = False
        eps_cos = 2.0
        eps_norm_ent = 1.0
        if (
            x_norm_hat > self.config.eps + eps_x
            and z_norm_hat > self.config.eps + eps_raw
        ):
            eps_cos = min(
                2.0,
                math.nextafter(math.nextafter((2.0 * eps_raw) / z_norm_hat * (1.0 + 1e-13), math.inf), math.inf),
            )
            eps_norm_ent = math.nextafter(
                math.nextafter((2.0 * eps_cos) / self.config.temperature * (1.0 + 1e-13), math.inf),
                math.inf,
            )
            z_unit_hat = z_raw_hat / z_norm_hat
            cos_hat = torch.clamp(self.alveole_prototypes @ z_unit_hat, min=-1.0, max=1.0)
            w_hat = _stable_softmax_1d(cos_hat / self.config.temperature)
            _, norm_ent_hat = compute_routing_entropy(w_hat, eps=self.config.eps)

            # Exact sound interval for normalized Shannon entropy via per-class softmax bounds [w_lo, w_hi]
            c_lo = torch.clamp(cos_hat - eps_cos, min=-1.0, max=1.0) / self.config.temperature
            c_hi = torch.clamp(cos_hat + eps_cos, min=-1.0, max=1.0) / self.config.temperature
            shift = float(c_hi.max().item())
            e_lo_vec = torch.exp(c_lo - shift)
            e_hi_vec = torch.exp(c_hi - shift)
            sum_hi = float(e_hi_vec.sum().item())
            sum_lo = float(e_lo_vec.sum().item())
            h_lo_acc = 0.0
            h_hi_acc = 0.0
            inv_e = 1.0 / math.e
            for k_i in range(self.num_alveoles):
                el_k = float(e_lo_vec[k_i].item())
                eh_k = float(e_hi_vec[k_i].item())
                w_lo_k = max(self.config.eps, min(1.0, el_k / max(el_k + (sum_hi - eh_k), self.config.eps)))
                w_hi_k = max(w_lo_k, min(1.0, eh_k / max(eh_k + (sum_lo - el_k), self.config.eps)))
                hl_k = -w_lo_k * math.log(w_lo_k)
                hh_k = -w_hi_k * math.log(w_hi_k)
                h_lo_acc += min(hl_k, hh_k)
                if w_lo_k <= inv_e <= w_hi_k:
                    h_hi_acc += inv_e
                else:
                    h_hi_acc += max(hl_k, hh_k)
            log_k = math.log(float(self.num_alveoles))
            norm_ent_lo = max(0.0, math.nextafter(h_lo_acc / log_k, -math.inf), norm_ent_hat - eps_norm_ent)
            norm_ent_hi = min(1.0, math.nextafter(h_hi_acc / log_k, math.inf), norm_ent_hat + eps_norm_ent)

            cos_list = [float(v) for v in cos_hat.tolist()]
            ranked = sorted(range(self.num_alveoles), key=lambda idx: (-cos_list[idx], idx))
            top1_cos_hat = cos_list[ranked[0]]
            margin_hat = top1_cos_hat - cos_list[ranked[1]]

            top1_stable = margin_hat > 2.0 * eps_cos
            ent_stable = (norm_ent_hi < self.config.max_normalized_entropy) or (
                norm_ent_lo > self.config.max_normalized_entropy
            )
            cos_thresh_stable = abs(top1_cos_hat - self.config.min_cosine_similarity) > eps_cos
            margin_thresh_stable = (
                True
                if self.config.min_top2_margin <= 0.0
                else abs(margin_hat - self.config.min_top2_margin) > 2.0 * eps_cos
            )

            if top1_stable and ent_stable and cos_thresh_stable and margin_thresh_stable:
                certified_direct = True
                receipt = self.route_features(x_hat, prompt_sha256=prompt_sha256)
            else:
                receipt = self.route_features(x, prompt_sha256=prompt_sha256)
        else:
            receipt = self.route_features(x, prompt_sha256=prompt_sha256)

        return {
            "receipt": receipt,
            "certified_from_e8": certified_direct,
            "escalated_to_exact": not certified_direct,
            "scale": s,
            "rate_bits_per_dim": rate_bpd,
            "compression_ratio_vs_fp32": float((32.0 * self.input_dim) / max(rate_bpd * self.input_dim + 32.0, 1.0)),
            "eps_x_upper": eps_x,
            "eps_cos_upper": eps_cos,
            "eps_norm_entropy_upper": eps_norm_ent,
        }

    def route_prompt_e8_certified(self, prompt: str, *, scale: float = 0.03) -> dict[str, Any]:
        """Hash prompt text, quantize features on E8, and route with certified zero-misroute guard."""
        if not isinstance(prompt, str):
            raise TypeError(f"prompt must be a str, got {type(prompt).__name__}")
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        feats = extract_prompt_features(
            prompt,
            feature_dim=self.input_dim,
            char_ngram_range=self.config.char_ngram_range,
            eps=self.config.eps,
        )
        return self.route_features_e8_certified(feats, scale=scale, prompt_sha256=prompt_hash)


# ---------------------------------------------------------------------------
# 5. Closed-Form Paired-View JEPA Fitting & Temperature Calibration
# ---------------------------------------------------------------------------


def _build_orthogonal_residual_block(
    x_act: torch.Tensor,
    w_proto: torch.Tensor,
    *,
    residual_dim: int,
    residual_scale: float,
    seed: int,
) -> torch.Tensor:
    d_in = int(w_proto.shape[1])
    if residual_dim == 0 or residual_scale == 0.0:
        return torch.zeros((0, d_in), dtype=torch.float64, device="cpu")

    _, sv_x, vh_x = torch.linalg.svd(x_act, full_matrices=False)
    sv_x_max = float(sv_x[0].item()) if sv_x.numel() > 0 else 0.0
    rank_x = int((sv_x > 1e-10 * max(sv_x_max, 1e-12)).sum().item())
    if rank_x < d_in:
        basis = vh_x[:rank_x]
        null_dim = d_in - rank_x
    else:
        _, sv_w, vh_w = torch.linalg.svd(w_proto, full_matrices=False)
        sv_w_max = float(sv_w[0].item()) if sv_w.numel() > 0 else 0.0
        rank_w = int((sv_w > 1e-10 * max(sv_w_max, 1e-12)).sum().item())
        basis = vh_w[:rank_w]
        null_dim = d_in - rank_w

    r_dim = min(residual_dim, null_dim)
    if r_dim <= 0:
        return torch.zeros((0, d_in), dtype=torch.float64, device="cpu")
    gen = torch.Generator(device="cpu").manual_seed(seed + 7919)
    probe = torch.randn((r_dim, d_in), generator=gen, dtype=torch.float64, device="cpu")
    projected = probe - (probe @ basis.T) @ basis
    q_mat, _ = torch.linalg.qr(projected.T, mode="reduced")
    u_res = q_mat.T[:r_dim, :].contiguous()
    jl_scale = residual_scale * math.sqrt(float(null_dim) / float(r_dim))
    return (jl_scale * u_res).contiguous()


def fit_paired_view_jepa_router(
    prompt_features: torch.Tensor | Sequence[Sequence[float]],
    winning_alveoles: Sequence[str],
    *,
    alveole_names: Sequence[str] | None = None,
    target_view_features: torch.Tensor | Sequence[Sequence[float]] | None = None,
    residual_dim: int = DEFAULT_RESIDUAL_DIM,
    residual_scale: float = DEFAULT_RESIDUAL_SCALE,
    config: SemanticAlveoleRouterConfig | None = None,
    step: int = 0,
) -> CompactPairedViewJepaRouter:
    """Fit a compact paired-view JEPA semantic Alveole router in deterministic CPU closed form."""
    cfg = config if config is not None else SemanticAlveoleRouterConfig()
    if not isinstance(cfg, SemanticAlveoleRouterConfig):
        raise TypeError(f"config must be SemanticAlveoleRouterConfig, got {type(cfg).__name__}")
    x_all = _to_cpu_f64_tensor(prompt_features, "prompt_features", ndim=2)
    n_samples, d_in = int(x_all.shape[0]), int(x_all.shape[1])
    if n_samples < 2:
        raise ValueError("fit_paired_view_jepa_router requires at least 2 paired samples")
    if (
        isinstance(winning_alveoles, (str, bytes))
        or not isinstance(winning_alveoles, Sequence)
        or len(winning_alveoles) != n_samples
    ):
        raise ValueError(f"winning_alveoles must be a sequence of length {n_samples}")
    labels_clean = tuple(_require_nonempty_str(lbl, f"winning_alveoles[{i}]") for i, lbl in enumerate(winning_alveoles))

    r_dim_req = _require_int(residual_dim, "residual_dim", min_value=0)
    r_scale = _require_finite_float(residual_scale, "residual_scale", min_value=0.0)
    step_i = _require_int(step, "step", min_value=0)

    if alveole_names is None:
        inferred = tuple(sorted(set(labels_clean) | {cfg.fallback_alveole}))
        names = _normalize_alveole_names(inferred, cfg.fallback_alveole)
    else:
        names = _normalize_alveole_names(alveole_names, cfg.fallback_alveole)
        unknown = sorted(set(labels_clean) - set(names))
        if unknown:
            raise ValueError(f"winning_alveoles contains unregistered Alveoles: {unknown}")

    name_to_idx = {name: i for i, name in enumerate(names)}
    label_ids = [name_to_idx[lbl] for lbl in labels_clean]
    k_alveoles = len(names)

    keep_indices = [
        row
        for row in range(n_samples)
        if cfg.jepa_spec.dropout == 0.0
        or step_uniform(cfg.jepa_spec.seed, step_i, row, 0, salt="dropout") >= cfg.jepa_spec.dropout
    ]
    if len(keep_indices) < 2:
        raise ValueError(
            f"JepaSpec dropout={cfg.jepa_spec.dropout} left fewer than 2 active pairs ({len(keep_indices)})"
        )

    keep_t = torch.tensor(keep_indices, dtype=torch.long, device="cpu")
    x_act = x_all.index_select(0, keep_t)
    lbl_act = [label_ids[i] for i in keep_indices]
    lbl_t = torch.tensor(lbl_act, dtype=torch.long, device="cpu")

    q_base = torch.eye(k_alveoles, dtype=torch.float64, device="cpu")
    z_target = q_base.index_select(0, lbl_t).clone()
    proto_core = q_base.clone()

    if target_view_features is not None:
        y_all = _to_cpu_f64_tensor(target_view_features, "target_view_features", ndim=2)
        if int(y_all.shape[0]) != n_samples:
            raise ValueError(f"target_view_features row count {int(y_all.shape[0])} != {n_samples}")
        y_act = y_all.index_select(0, keep_t)
        if cfg.jepa_spec.center:
            y_act = y_act - y_act.mean(dim=0, keepdim=True)
        u_y, s_y, _ = torch.linalg.svd(y_act, full_matrices=False)
        take = min(k_alveoles, int(u_y.shape[1]))
        y_proj = torch.zeros((len(keep_indices), k_alveoles), dtype=torch.float64, device="cpu")
        if take > 0:
            y_proj[:, :take] = u_y[:, :take] * s_y[:take].unsqueeze(0)
        y_norms = torch.linalg.vector_norm(y_proj, dim=1, keepdim=True)
        y_unit = torch.where(y_norms > cfg.eps, y_proj / torch.clamp(y_norms, min=cfg.eps), torch.zeros_like(y_proj))
        blended = 0.85 * z_target + 0.15 * y_unit
        b_norms = torch.linalg.vector_norm(blended, dim=1, keepdim=True)
        z_target = blended / torch.clamp(b_norms, min=cfg.eps)
        for cls_idx in range(k_alveoles):
            cls_mask = lbl_t == cls_idx
            if bool(cls_mask.any().item()):
                cls_mean = z_target[cls_mask].mean(dim=0)
                c_norm = float(torch.linalg.vector_norm(cls_mean).item())
                if c_norm > cfg.eps:
                    proto_core[cls_idx] = cls_mean / c_norm

    n_act = int(x_act.shape[0])
    if n_act < d_in:
        gram = (x_act @ x_act.T) + (cfg.ridge_lambda * torch.eye(n_act, dtype=torch.float64, device="cpu"))
        dual_alpha = torch.linalg.solve(gram, z_target)
        w_proto = (x_act.T @ dual_alpha).T.contiguous()
    else:
        xtx = (x_act.T @ x_act) + (cfg.ridge_lambda * torch.eye(d_in, dtype=torch.float64, device="cpu"))
        w_proto = torch.linalg.solve(xtx, x_act.T @ z_target).T.contiguous()

    res_block = _build_orthogonal_residual_block(
        x_act,
        w_proto,
        residual_dim=r_dim_req,
        residual_scale=r_scale,
        seed=cfg.jepa_spec.seed,
    )
    r_actual = int(res_block.shape[0])
    if r_actual > 0:
        prompt_proj = torch.cat([w_proto, res_block], dim=0).contiguous()
        prototypes = torch.cat(
            [proto_core, torch.zeros((k_alveoles, r_actual), dtype=torch.float64, device="cpu")],
            dim=1,
        ).contiguous()
    else:
        prompt_proj = w_proto
        prototypes = proto_core

    latent_dim = int(prompt_proj.shape[0])
    return CompactPairedViewJepaRouter(
        alveole_names=names,
        prompt_proj=prompt_proj,
        prompt_bias=torch.zeros(latent_dim, dtype=torch.float64, device="cpu"),
        alveole_prototypes=prototypes,
        latent_center=torch.zeros(latent_dim, dtype=torch.float64, device="cpu"),
        config=cfg,
    )


def fit_paired_view_jepa_router_from_prompts(
    prompts: Sequence[str],
    winning_alveoles: Sequence[str],
    *,
    alveole_names: Sequence[str] | None = None,
    target_descriptions: Sequence[str] | None = None,
    residual_dim: int = DEFAULT_RESIDUAL_DIM,
    residual_scale: float = DEFAULT_RESIDUAL_SCALE,
    config: SemanticAlveoleRouterConfig | None = None,
    step: int = 0,
) -> CompactPairedViewJepaRouter:
    """Extract deterministic CPU prompt features and fit a paired-view JEPA semantic router."""
    cfg = config if config is not None else SemanticAlveoleRouterConfig()
    if not isinstance(cfg, SemanticAlveoleRouterConfig):
        raise TypeError(f"config must be SemanticAlveoleRouterConfig, got {type(cfg).__name__}")
    x_mat = extract_prompt_feature_matrix(
        prompts,
        feature_dim=cfg.feature_dim,
        char_ngram_range=cfg.char_ngram_range,
        eps=cfg.eps,
    )
    y_mat: torch.Tensor | None = None
    if target_descriptions is not None:
        y_mat = extract_prompt_feature_matrix(
            target_descriptions,
            feature_dim=cfg.feature_dim,
            char_ngram_range=cfg.char_ngram_range,
            eps=cfg.eps,
        )
    return fit_paired_view_jepa_router(
        x_mat,
        winning_alveoles,
        alveole_names=alveole_names,
        target_view_features=y_mat,
        residual_dim=residual_dim,
        residual_scale=residual_scale,
        config=cfg,
        step=step,
    )


def calibrate_router_temperature(
    router: CompactPairedViewJepaRouter,
    calibration_features: torch.Tensor | Sequence[Sequence[float]],
    calibration_alveoles: Sequence[str],
    *,
    tau_min: float = 0.02,
    tau_max: float = 5.0,
    grid_points: int = 32,
    refine_iters: int = 16,
    ece_weight: float = 0.25,
) -> tuple[CompactPairedViewJepaRouter, TemperatureCalibrationReport]:
    """Deterministically calibrate softmax temperature ``tau > 0`` on CPU minimizing NLL + ECE."""
    if not isinstance(router, CompactPairedViewJepaRouter):
        raise TypeError(f"router must be CompactPairedViewJepaRouter, got {type(router).__name__}")
    x_cal = _to_cpu_f64_tensor(calibration_features, "calibration_features", ndim=2)
    n_cal, d_in = int(x_cal.shape[0]), int(x_cal.shape[1])
    if d_in != router.input_dim:
        raise ValueError(f"calibration_features width {d_in} != router input_dim {router.input_dim}")
    if (
        isinstance(calibration_alveoles, (str, bytes))
        or not isinstance(calibration_alveoles, Sequence)
        or len(calibration_alveoles) != n_cal
    ):
        raise ValueError(f"calibration_alveoles must be a sequence of length {n_cal}")

    t_lo = _require_finite_float(tau_min, "tau_min", min_value=0.0, strict_min=True)
    t_hi = _require_finite_float(tau_max, "tau_max", min_value=t_lo, strict_min=True)
    n_grid = _require_int(grid_points, "grid_points", min_value=3)
    n_ref = _require_int(refine_iters, "refine_iters", min_value=1)
    w_ece = _require_finite_float(ece_weight, "ece_weight", min_value=0.0)

    name_to_idx = {name: i for i, name in enumerate(router.alveole_names)}
    targets: list[int] = []
    for idx, lbl in enumerate(calibration_alveoles):
        clean_lbl = _require_nonempty_str(lbl, f"calibration_alveoles[{idx}]")
        if clean_lbl not in name_to_idx:
            raise ValueError(f"Unknown Alveole {clean_lbl!r} in calibration_alveoles")
        targets.append(name_to_idx[clean_lbl])

    cos_rows = [router.score_prompt_features(x_cal[i])[0] for i in range(n_cal)]
    cos_mat = torch.stack(cos_rows, dim=0)

    def _objective(tau_val: float) -> float:
        m = compute_calibration_metrics(
            cos_mat,
            targets,
            temperature=tau_val,
            ece_bins=router.config.ece_bins,
            eps=router.config.eps,
        )
        return m["nll"] + w_ece * m["ece"]

    log_lo, log_hi = math.log(t_lo), math.log(t_hi)
    log_grid = [log_lo + (log_hi - log_lo) * (float(i) / float(n_grid - 1)) for i in range(n_grid)]
    grid_vals = [_objective(math.exp(lt)) for lt in log_grid]
    best_i = min(range(n_grid), key=lambda i: grid_vals[i])

    a = log_grid[max(0, best_i - 1)]
    b = log_grid[min(n_grid - 1, best_i + 1)]
    c = b - _GOLDEN_RATIO * (b - a)
    d = a + _GOLDEN_RATIO * (b - a)
    fc = _objective(math.exp(c))
    fd = _objective(math.exp(d))
    for _ in range(n_ref):
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN_RATIO * (b - a)
            fc = _objective(math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN_RATIO * (b - a)
            fd = _objective(math.exp(d))

    refined_tau = math.exp(0.5 * (a + b))
    grid_best_tau = math.exp(log_grid[best_i])
    candidates = [grid_best_tau, refined_tau]
    if t_lo <= router.config.temperature <= t_hi:
        candidates.append(router.config.temperature)
    best_tau = min(candidates, key=_objective)
    pre_m = compute_calibration_metrics(
        cos_mat,
        targets,
        temperature=router.config.temperature,
        ece_bins=router.config.ece_bins,
        eps=router.config.eps,
    )
    post_m = compute_calibration_metrics(
        cos_mat,
        targets,
        temperature=best_tau,
        ece_bins=router.config.ece_bins,
        eps=router.config.eps,
    )

    pre_preds = torch.argmax(cos_mat / router.config.temperature, dim=1)
    post_preds = torch.argmax(cos_mat / best_tau, dim=1)
    rank_preserved = bool(torch.equal(pre_preds, post_preds))

    calibrated_router = router.with_temperature(best_tau)
    report_core = {
        "initial_temperature": router.config.temperature,
        "calibrated_temperature": best_tau,
        "n_samples": n_cal,
        "pre_nll": pre_m["nll"],
        "post_nll": post_m["nll"],
        "pre_ece": pre_m["ece"],
        "post_ece": post_m["ece"],
        "pre_brier": pre_m["brier"],
        "post_brier": post_m["brier"],
        "pre_accuracy": pre_m["accuracy"],
        "post_accuracy": post_m["accuracy"],
        "rank_preserved": rank_preserved,
    }
    cal_hash = compute_payload_sha256(report_core)
    report = TemperatureCalibrationReport(calibration_sha256=cal_hash, **report_core)
    return calibrated_router, report


def calibrate_router_temperature_from_prompts(
    router: CompactPairedViewJepaRouter,
    calibration_prompts: Sequence[str],
    calibration_alveoles: Sequence[str],
    *,
    tau_min: float = 0.02,
    tau_max: float = 5.0,
    grid_points: int = 32,
    refine_iters: int = 16,
    ece_weight: float = 0.25,
) -> tuple[CompactPairedViewJepaRouter, TemperatureCalibrationReport]:
    """Calibrate a semantic Alveole router's softmax temperature from raw calibration prompts."""
    if not isinstance(router, CompactPairedViewJepaRouter):
        raise TypeError(f"router must be CompactPairedViewJepaRouter, got {type(router).__name__}")
    x_cal = extract_prompt_feature_matrix(
        calibration_prompts,
        feature_dim=router.input_dim,
        char_ngram_range=router.config.char_ngram_range,
        eps=router.config.eps,
    )
    return calibrate_router_temperature(
        router,
        x_cal,
        calibration_alveoles,
        tau_min=tau_min,
        tau_max=tau_max,
        grid_points=grid_points,
        refine_iters=refine_iters,
        ece_weight=ece_weight,
    )


# ---------------------------------------------------------------------------
# 6. Brittle Keyword Baseline & Paired JEPA vs Keyword Benchmark
# ---------------------------------------------------------------------------


def keyword_route_alveole(
    prompt: str,
    *,
    keyword_rules: Mapping[str, Sequence[str]] | None = None,
    fallback_alveole: str = DEFAULT_FALLBACK_ALVEOLE,
) -> str:
    """Deterministic brittle keyword baseline mirroring exact whole-word keyword routing."""
    if not isinstance(prompt, str):
        raise TypeError(f"prompt must be a str, got {type(prompt).__name__}")
    fb = _require_nonempty_str(fallback_alveole, "fallback_alveole")
    rules = keyword_rules if keyword_rules is not None else DEFAULT_KEYWORD_ALVEOLE_RULES
    if not isinstance(rules, Mapping) or not rules:
        raise ValueError("keyword_rules must be a non-empty mapping")

    folded = _fold_ascii_lower(prompt)
    best_alveole = fb
    best_hits = 0
    for alveole in sorted(rules.keys()):
        terms = rules[alveole]
        hits = 0
        for term in terms:
            pat = r"\b" + re.escape(_fold_ascii_lower(term)) + r"\b"
            if re.search(pat, folded):
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_alveole = alveole
    return best_alveole


def benchmark_jepa_vs_keyword_router(
    router: CompactPairedViewJepaRouter,
    eval_prompts: Sequence[str],
    expected_alveoles: Sequence[str],
    *,
    ood_prompts: Sequence[str] | None = None,
    keyword_rules: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Benchmark paired-view JEPA semantic routing against brittle keyword routing on CPU."""
    if not isinstance(router, CompactPairedViewJepaRouter):
        raise TypeError(f"router must be CompactPairedViewJepaRouter, got {type(router).__name__}")
    if isinstance(eval_prompts, (str, bytes)) or not isinstance(eval_prompts, Sequence) or not eval_prompts:
        raise ValueError("eval_prompts must be a non-empty sequence of strings")
    if (
        isinstance(expected_alveoles, (str, bytes))
        or not isinstance(expected_alveoles, Sequence)
        or len(expected_alveoles) != len(eval_prompts)
    ):
        raise ValueError(f"expected_alveoles must be a sequence of length {len(eval_prompts)}")

    jepa_receipts = router.route_batch_prompts(eval_prompts)
    kw_preds = [
        keyword_route_alveole(p, keyword_rules=keyword_rules, fallback_alveole=router.config.fallback_alveole)
        for p in eval_prompts
    ]

    n_eval = len(eval_prompts)
    jepa_hits = [r.selected_alveole == exp for r, exp in zip(jepa_receipts, expected_alveoles, strict=True)]
    kw_hits = [pred == exp for pred, exp in zip(kw_preds, expected_alveoles, strict=True)]
    jepa_only = sum(1 for jh, kh in zip(jepa_hits, kw_hits, strict=True) if jh and not kh)
    kw_only = sum(1 for jh, kh in zip(jepa_hits, kw_hits, strict=True) if kh and not jh)

    jepa_acc = float(sum(jepa_hits)) / float(n_eval)
    kw_acc = float(sum(kw_hits)) / float(n_eval)
    mcnemar_p = float(exact_mcnemar_p(jepa_only, kw_only))
    mean_ent_in = sum(r.normalized_entropy for r in jepa_receipts) / float(n_eval)
    in_domain_fb = sum(1 for r in jepa_receipts if r.fallback_triggered) / float(n_eval)

    ood_fallback_rate: float | None = None
    mean_ent_ood: float | None = None
    n_ood = 0
    if ood_prompts is not None:
        if isinstance(ood_prompts, (str, bytes)) or not isinstance(ood_prompts, Sequence) or not ood_prompts:
            raise ValueError("ood_prompts must be None or a non-empty sequence of strings")
        ood_receipts = router.route_batch_prompts(ood_prompts)
        n_ood = len(ood_receipts)
        ood_fallback_rate = (
            sum(1 for r in ood_receipts if r.fallback_triggered and r.selected_alveole == router.config.fallback_alveole)
            / float(n_ood)
        )
        mean_ent_ood = sum(r.normalized_entropy for r in ood_receipts) / float(n_ood)

    summary_core = {
        "object": SEMANTIC_BENCHMARK_RECEIPT_OBJECT,
        "schema": SEMANTIC_ROUTER_SCHEMA,
        "router_sha256": router.router_sha256,
        "jepa_spec_sha256": router.config.jepa_spec.spec_sha256(),
        "n_eval": n_eval,
        "jepa_accuracy": jepa_acc,
        "keyword_accuracy": kw_acc,
        "accuracy_gain_pts": (jepa_acc - kw_acc) * 100.0,
        "jepa_only_wins": jepa_only,
        "keyword_only_wins": kw_only,
        "exact_mcnemar_p": mcnemar_p,
        "in_domain_fallback_rate": in_domain_fb,
        "mean_entropy_in_domain": mean_ent_in,
        "n_ood": n_ood,
        "ood_fallback_rate": ood_fallback_rate,
        "mean_entropy_ood": mean_ent_ood,
        "prototype_isotropy_passed": bool(router.prototype_isotropy.get("passed", False)),
    }
    return {**summary_core, "benchmark_sha256": compute_payload_sha256(summary_core)}
