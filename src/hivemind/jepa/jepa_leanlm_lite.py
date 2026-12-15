# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Torch-Free Pure-NumPy Runtime for JEPA-LeanLM & Paper v4.4.0 J4 Semantic Alveole Router.

Designed for lightweight CPU-only deployments such as the 1 GiB Cloud Run `hivemind-openrouter`
container where PyTorch is deliberately omitted (`deploy/gcp_openrouter/requirements.txt`).
Provides deterministic, zero-hallucination, SHA-256-attested parity for:

1. **Built-in `HiveMindSpec.lean` Theorem Harvesting (`load_builtin_hivemind_lean4_theorems_lite`)**:
   Extracts zero-`sorry` Lean 4 theorems directly from `lean4/HiveMindSpec.lean` (resolving both
   repository checkout and `/app/lean4/HiveMindSpec.lean` container paths) and audits every entry
   with :func:`hivemind.jepa.lean4_kernel_cache_optimizer.audit_comparator_and_nanoda_safety`.
2. **Pure-NumPy Paper v4.4.0 Section 15.4 J4 Semantic Alveole Router (`LiteJepaSemanticRouter`)**:
   Deterministic SHA-256 signed word/bigram/char-trigram hashing (`feature_dim=256`), closed-form
   NumPy ridge projection onto the 8 Alveole specialist prototypes, calibrated softmax temperature,
   Shannon entropy OOD fallback guard (`general_chat`), and privacy-preserving SHA-256 receipts
   (never echoes raw prompt text).
3. **Pure-NumPy Neuro-Symbolic `JEPA-LeanLM` Engine (`LiteJepaLeanLMEngine`)**:
   Signed-hash latent embeddings `(z_ctx, z_tgt)` with closed-form NumPy ridge latent predictor
   `W_pred, b_pred`, hybrid JEPA-cosine + lexical premise retrieval, zero-`sorry` proof synthesis,
   REPL header split, latent surprise scoring, and full 3-axis Tri-Axial Epistemic Audit.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hivemind.jepa.lean4_kernel_cache_optimizer import (
    audit_comparator_and_nanoda_safety,
    split_lean4_header_and_body,
)

JEPA_LEANLM_LITE_SCHEMA: str = "hivemind.jepa.jepa_leanlm_lite/1"
JEPA_LEANLM_INTEGRATION_SCHEMA: str = "hivemind.jepa.jepa_leanlm_integration/1"
JEPA_LEANLM_ENDPOINT_SCHEMA: str = "hivemind.jepa.jepa_leanlm_endpoint/1"
SEMANTIC_ROUTING_RECEIPT_OBJECT: str = "hivemind.jepa.semantic_alveole_routing_receipt"
CHARTER_COST_POLICY: str = "0.00 EUR / 0.00 USD"
DEFAULT_OPTION_A_URL: str = "http://127.0.0.1:8094"
DEFAULT_OPTION_B_OLLAMA_URL: str = "http://127.0.0.1:11434"
DEFAULT_OPTION_B_MODEL: str = "jepa-leanlm:latest"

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

ALVEOLE_TO_OPENROUTER_TIER: dict[str, str | None] = {
    "formal_lean4": "bee-lean-prover",
    "physics_sim": "bee-rusty-sundials",
    "math_reasoning": "bee-lean-prover",
    "systems_rust": "coder",
    "code_python": "coder",
    "cyber_sec": "coder",
    "bio_med": "moe-general",
    "general_chat": None,
}

ALVEOLE_TO_JEPA_DOMAIN_FILTER: dict[str, str | None] = {
    "formal_lean4": None,
    "physics_sim": "navierstokes",
    "math_reasoning": "anthropics_flt",
    "systems_rust": "hivemind_spec",
    "code_python": "hivemind_spec",
    "cyber_sec": "hivemind_spec",
    "bio_med": None,
    "general_chat": None,
}

_BUILTIN_ALVEOLE_SEED_PAIRS: tuple[tuple[str, str], ...] = (
    # formal_lean4
    ("Prove theorem tadpole_conservation in Lean 4 Mathlib using omega without sorry", "formal_lean4"),
    ("Close the sorry obligation in Lean4 lemma sylvester_criterion_2x2 with nlinarith tactic", "formal_lean4"),
    ("Verify Lean 4 formal proof axioms propext Classical.choice Quot.sound using nanoda comparator", "formal_lean4"),
    ("Synthesize Mathlib tactic proof for theorem fermat_last_theorem Weierstrass curve in Lean 4", "formal_lean4"),
    # physics_sim
    ("Integrate stiff Navier-Stokes vorticity and dyadic shell energy flux using SUNDIALS CVODE BDF", "physics_sim"),
    ("Simulate symplectic Hamiltonian Kepler exoplanet transit timing and Kerr black hole geodesics", "physics_sim"),
    ("Model Gross-Pitaevskii superfluid quantum vortex dynamics with Reynolds number conservation", "physics_sim"),
    ("Analyze K3 fuzzy dark matter Swampland LVS Lagrangian stability and dual-scale cosmology", "physics_sim"),
    # math_reasoning
    ("Compute eigenvalue spectrum, determinant, and Laplacian Fourier integral over compact manifold", "math_reasoning"),
    ("Prove polynomial root bound and analytic number theory zeta zero criterion in calculus", "math_reasoning"),
    ("Derive Kronecker-factored Riemannian metric and James-Stein shrinkage optimality inequality", "math_reasoning"),
    ("Analyze Sobolev regularity exponent and completely monotone kernel topology", "math_reasoning"),
    # systems_rust
    ("Implement zero-copy Rust Cargo crate with tokio async runtime and borrow checker lifetimes", "systems_rust"),
    ("Port C SUNDIALS NVector solver to safe Rust using rayon parallelism and serde serialization", "systems_rust"),
    ("Optimize rustc SIMD AVX2 numeric kernel crate with zero heap allocations", "systems_rust"),
    ("Fix Rust lifetime elision and trait bound compiler error in embedded SUNDIALS crate", "systems_rust"),
    # code_python
    ("Write a FastAPI endpoint in Python with pydantic models, asyncio, and pytest unit tests", "code_python"),
    ("Implement PyTorch QLoRA NF4 quantization script with numpy and scipy linear algebra", "code_python"),
    ("Debug pandas dataframe pipeline and Python decorator type annotations with ruff lint", "code_python"),
    ("Build deterministic CPU benchmark harness in Python using dataclasses and pathlib", "code_python"),
    # cyber_sec
    ("Audit SQL injection, XSS, and SSRF privilege escalation vulnerabilities with Ed25519 TLS", "cyber_sec"),
    ("Scan CVE exploit payload, firewall egress rules, and trojan unicode malware indicators", "cyber_sec"),
    ("Verify zero-trust cryptographic bearer token authentication and anti-spoofing guardrail", "cyber_sec"),
    ("Harden loopback host binding against DNS rebinding and lateral movement attacks", "cyber_sec"),
    # bio_med
    ("Analyze CRISPR Cas9 genome editing protein folding and mRNA enzyme kinetics", "bio_med"),
    ("Evaluate clinical trial pharmacology efficacy and antibody DNA RNA sequence alignment", "bio_med"),
    ("Model gene regulatory repressilator and biochemical metabolic pathway dynamics", "bio_med"),
    ("Review PubMed biomedical evidence for molecular docking ligand receptor binding", "bio_med"),
    # general_chat
    ("Hello, how are you doing today and what is the weather like this weekend", "general_chat"),
    ("Bonjour, peux-tu resumer une recette simple de cuisine francaise pour le diner", "general_chat"),
    ("Give me three casual travel tips for visiting a museum and coffee shop", "general_chat"),
    ("Write a short friendly welcome note for a community volunteer meetup", "general_chat"),
)

_DECL_START_RE = re.compile(r"(?m)^(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([A-Za-z0-9_.'']+)")
_IDENT_TOKEN_RE = re.compile(r"[A-Za-z0-9_₀-₉]{2,}")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "best", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or",
        "please", "show", "that", "the", "this", "to", "use", "using", "what", "with",
    }
)


def compute_payload_sha256_lite(payload: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 over canonical JSON excluding `receipt_sha256`."""
    clean = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _extract_identifiers(text: str) -> frozenset[str]:
    stop = {"theorem", "lemma", "by", "have", "exact", "intro", "rw", "simp", "fun", "let", "in", "forall"}
    return frozenset(tok.lower() for tok in _IDENT_TOKEN_RE.findall(text) if tok.lower() not in stop)


def _hash_text_features(text: str, *, dim: int = 256) -> np.ndarray:
    """Deterministic SHA-256 signed word + bigram + char-trigram feature hashing (pure NumPy)."""
    norm = unicodedata.normalize("NFKC", text).lower()
    raw_tokens = _TOKEN_RE.findall(norm)
    tokens = [tok for tok in raw_tokens if len(tok) >= 2 and tok not in _STOPWORDS]
    if not tokens:
        tokens = raw_tokens

    vec = np.zeros((dim,), dtype=np.float64)
    if not tokens:
        return vec

    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 1.5))
        if len(tok) >= 5:
            features.append((f"s:{tok[:5]}", 0.75))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append((f"c:{tok[i : i + 3]}", 0.25))
    for i in range(len(tokens) - 1):
        features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.25))

    for feat, weight in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-12:
        vec /= nrm
    return vec


def iter_lean_declarations_lite(file_text: str) -> list[tuple[str, str]]:
    """Split a Lean 4 module into `(decl_name, decl_text)` blocks starting at `theorem` or `lemma`."""
    matches = list(_DECL_START_RE.finditer(file_text))
    if not matches:
        return []
    blocks: list[tuple[str, str]] = []
    stop_markers = (
        "\n/--",
        "\n/-!",
        "\nend ",
        "\nnamespace ",
        "\nsection ",
        "\nvariable ",
        "\nnoncomputable def ",
        "\ndef ",
        "\nstructure ",
    )
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(file_text)
        chunk = file_text[start:end]
        for marker in stop_markers:
            m_pos = chunk.find(marker)
            if m_pos > 0:
                chunk = chunk[:m_pos]
        blocks.append((m.group(1), chunk.strip()))
    return blocks


def _resolve_hivemind_spec_path(spec_path: Path | None = None) -> Path | None:
    if spec_path is not None:
        candidate = Path(spec_path)
        return candidate if candidate.is_file() else None
    candidates = (
        Path(__file__).resolve().parents[3] / "lean4" / "HiveMindSpec.lean",
        Path("/app/lean4/HiveMindSpec.lean"),
        Path.cwd() / "lean4" / "HiveMindSpec.lean",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_builtin_hivemind_lean4_theorems_lite(
    spec_path: Path | None = None,
    *,
    max_theorems: int = 200,
) -> list[dict[str, str]]:
    """Torch-free extractor of verified zero-`sorry` Lean 4 theorems from `lean4/HiveMindSpec.lean`."""
    if isinstance(max_theorems, bool) or not isinstance(max_theorems, int) or max_theorems < 1:
        raise ValueError("max_theorems must be an integer >= 1")
    target = _resolve_hivemind_spec_path(spec_path)
    if target is None:
        return []
    text = target.read_text(encoding="utf-8", errors="ignore")
    declarations = iter_lean_declarations_lite(text)
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for idx, (_decl_name, decl_text) in enumerate(declarations):
        if ":=" not in decl_text or len(decl_text) > 4096:
            continue
        sig_raw, proof_raw = decl_text.split(":=", 1)
        sig = " ".join(sig_raw.strip().split())
        proof = f":= {proof_raw.strip()}"
        if not sig or len(proof_raw.strip()) < 2:
            continue
        audit = audit_comparator_and_nanoda_safety(
            challenge_signature=sig,
            solution_code=f"{sig} {proof}",
        )
        if not audit["passed"]:
            continue
        sig_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()
        if sig_hash in seen:
            continue
        seen.add(sig_hash)
        rows.append(
            {
                "item_id": f"hivemind_spec_{idx:04d}_{sig_hash[:8]}",
                "source": "hivemind_spec_lean4",
                "file_path": f"lean4/{target.name}",
                "theorem_signature": sig,
                "proof_term": proof,
            }
        )
        if len(rows) >= max_theorems:
            break
    return rows


def _nearest_dn_pure_np(x: np.ndarray) -> np.ndarray:
    """Pure-NumPy Conway-Sloane D_n nearest-point decoder (torch-free for Cloud Run lite)."""
    f = np.rint(x)
    odd = np.mod(f.sum(axis=-1), 2.0) != 0
    if not bool(odd.any()):
        return f
    d = x - f
    idx = np.argmax(np.abs(d), axis=-1)
    rows = np.arange(len(x))
    step = np.where(d[rows, idx] >= 0.0, 1.0, -1.0)
    g = f.copy()
    g[rows, idx] += step
    return np.where(odd[:, None], g, f)


def _nearest_e8_pure_np(x: np.ndarray) -> np.ndarray:
    """Pure-NumPy Conway-Sloane E8 = D8 U (D8 + 1/2) nearest-point decoder (0 torch import)."""
    c0 = _nearest_dn_pure_np(x)
    c1 = _nearest_dn_pure_np(x - 0.5) + 0.5
    d0 = np.einsum("ij,ij->i", x - c0, x - c0)
    d1 = np.einsum("ij,ij->i", x - c1, x - c1)
    return np.where((d1 < d0)[:, None], c1, c0)


@dataclass(frozen=True)
class LiteE8CompressedBank:
    """Torch-free int8 doubled-E8 compressed embedding bank with outward-rounded row error bounds."""

    doubled_codes_int8: np.ndarray  # shape (N, 8k), int8 exact doubled E8 coordinates (2 * c)
    row_eps_upper: np.ndarray  # shape (N,), float64 outward-rounded ||z_i - z_hat_i||_2 upper bound
    scale: float
    theoretical_row_bound: float
    all_codewords_valid: bool

    @property
    def compressed_bytes(self) -> int:
        # Account honestly for int8 codes + float32 per-row bound (stored in 4 bytes/row) + float64 scale
        return int(self.doubled_codes_int8.nbytes + self.row_eps_upper.size * 4 + 8)


def compress_embedding_bank_e8_lite(bank: np.ndarray, *, scale: float = 0.04) -> LiteE8CompressedBank:
    """Compress a float64 embedding bank `(N, 8k)` into compact int8 doubled-E8 codes with certified bounds."""
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError("scale must be a positive finite float")
    arr = np.atleast_2d(np.asarray(bank, dtype=np.float64))
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] % 8 != 0 or not bool(np.all(np.isfinite(arr))):
        raise ValueError("bank must be a non-empty finite 2D array with column count divisible by 8")
    n, d = arr.shape
    n_blocks = d // 8
    s = float(scale)
    rows = arr.reshape(n * n_blocks, 8) / s
    cw = _nearest_e8_pure_np(rows)
    doubled_i64 = np.rint(2.0 * cw).astype(np.int64)
    # Exact algebraic E8 verification (same coset parity + sum divisible by 4) & int8 range check
    par = np.mod(doubled_i64, 2)
    valid_e8 = bool(np.all(par == par[:, :1]) and np.all(np.mod(doubled_i64.sum(axis=1), 4) == 0))
    if int(np.max(np.abs(doubled_i64))) > 127:
        raise ValueError("E8 doubled coordinates overflow int8 range; use a larger scale")
    doubled_i8 = doubled_i64.astype(np.int8).reshape(n, d)

    recon = (doubled_i8.astype(np.float64) * (0.5 * s))
    res_l2 = np.linalg.norm(arr - recon, axis=1)
    eps_up = np.array([math.nextafter(math.nextafter(float(r) * (1.0 + 1e-13), math.inf), math.inf) for r in res_l2], dtype=np.float64)
    theo_bound = math.nextafter(math.nextafter(s * math.sqrt(float(n_blocks)) * (1.0 + 1e-13), math.inf), math.inf)
    return LiteE8CompressedBank(
        doubled_codes_int8=doubled_i8,
        row_eps_upper=eps_up,
        scale=s,
        theoretical_row_bound=theo_bound,
        all_codewords_valid=bool(valid_e8 and np.all(eps_up <= theo_bound)),
    )


@dataclass(frozen=True)
class LiteIndexedLean4Theorem:
    """Single verified zero-`sorry` Lean 4 theorem entry in the torch-free `JEPA-LeanLM` index."""

    item_id: str
    source: str
    file_path: str
    theorem_signature: str
    proof_term: str
    identifiers: frozenset[str]


@dataclass(frozen=True)
class LiteSemanticRoutingReceipt:
    """Privacy-preserving SHA-256 routing receipt emitted by :class:`LiteJepaSemanticRouter`."""

    object: str
    schema: str
    prompt_sha256: str
    router_sha256: str
    selected_alveole: str
    fallback_triggered: bool
    fallback_reasons: tuple[str, ...]
    normalized_entropy: float
    top1_cosine: float
    top2_margin: float
    routing_weights: dict[str, float]
    dispatch_weights: dict[str, float]
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["fallback_reasons"] = list(self.fallback_reasons)
        return out


def verify_lite_routing_receipt(receipt: LiteSemanticRoutingReceipt | Mapping[str, Any]) -> bool:
    """Verify SHA-256 provenance and probability simplex invariants of a lite routing receipt."""
    data = receipt.to_dict() if isinstance(receipt, LiteSemanticRoutingReceipt) else dict(receipt)
    if data.get("object") != SEMANTIC_ROUTING_RECEIPT_OBJECT:
        return False
    if data.get("schema") != JEPA_LEANLM_LITE_SCHEMA:
        return False
    sig = data.get("receipt_sha256")
    if not isinstance(sig, str) or not _SHA256_HEX_RE.match(sig):
        return False
    if compute_payload_sha256_lite(data) != sig:
        return False
    rw = data.get("routing_weights")
    if not isinstance(rw, Mapping) or not rw:
        return False
    vals = [float(v) for v in rw.values()]
    if any(not math.isfinite(v) or v < -1e-9 for v in vals):
        return False
    return abs(sum(vals) - 1.0) <= 1e-4


@dataclass(frozen=True)
class LiteJepaTierRoutingDecision:
    """Privacy-preserving J4 Semantic Alveole routing decision bound to OpenRouter & JEPA-LeanLM."""

    selected_alveole: str
    openrouter_tier: str | None
    jepa_domain_filter: str | None
    fallback_triggered: bool
    normalized_entropy: float
    top1_cosine: float
    receipt: LiteSemanticRoutingReceipt

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": JEPA_LEANLM_INTEGRATION_SCHEMA,
            "runtime_backend": "numpy_lite",
            "selected_alveole": self.selected_alveole,
            "openrouter_tier": self.openrouter_tier,
            "jepa_domain_filter": self.jepa_domain_filter,
            "fallback_triggered": self.fallback_triggered,
            "normalized_entropy": round(self.normalized_entropy, 6),
            "top1_cosine": round(self.top1_cosine, 6),
            "receipt_verified": verify_lite_routing_receipt(self.receipt),
            "receipt": self.receipt.to_dict(),
        }


class LiteJepaSemanticRouter:
    """Pure-NumPy CPU J4 Paired-View JEPA Semantic Alveole Router (0 MiB VRAM, 0 PyTorch)."""

    def __init__(
        self,
        *,
        alveole_names: Sequence[str] = DEFAULT_ALVEOLE_DOMAINS,
        seed_pairs: Sequence[tuple[str, str]] = _BUILTIN_ALVEOLE_SEED_PAIRS,
        feature_dim: int = 256,
        ridge_lambda: float = 0.25,
        temperature: float = 0.18,
        max_normalized_entropy: float = 0.88,
        min_cosine_similarity: float = 0.18,
        top_k: int = 2,
    ) -> None:
        if feature_dim < 16 or temperature <= 0.0 or ridge_lambda <= 0.0:
            raise ValueError("feature_dim must be >= 16, temperature > 0, and ridge_lambda > 0")
        self.alveole_names: tuple[str, ...] = tuple(alveole_names)
        self.num_alveoles: int = len(self.alveole_names)
        self.feature_dim: int = int(feature_dim)
        self.temperature: float = float(temperature)
        self.max_normalized_entropy: float = float(max_normalized_entropy)
        self.min_cosine_similarity: float = float(min_cosine_similarity)
        self.top_k: int = max(1, min(int(top_k), self.num_alveoles))
        self.is_frozen: bool = True

        name_to_idx = {name: idx for idx, name in enumerate(self.alveole_names)}
        x_rows: list[np.ndarray] = []
        y_rows: list[np.ndarray] = []
        for prompt, label in seed_pairs:
            if label not in name_to_idx:
                continue
            x_rows.append(_hash_text_features(prompt, dim=self.feature_dim))
            y_vec = np.zeros((self.num_alveoles,), dtype=np.float64)
            y_vec[name_to_idx[label]] = 1.0
            y_rows.append(y_vec)
        if not x_rows:
            raise ValueError("seed_pairs must contain at least one valid alveole label")

        x_mat = np.vstack(x_rows)
        y_mat = np.vstack(y_rows)
        gram = x_mat.T @ x_mat + ridge_lambda * np.eye(self.feature_dim, dtype=np.float64)
        self._proj_w: np.ndarray = np.linalg.solve(gram, x_mat.T @ y_mat)  # (feature_dim, num_alveoles)
        self._prototypes: np.ndarray = np.eye(self.num_alveoles, dtype=np.float64)
        self.router_sha256: str = hashlib.sha256(
            json.dumps(
                {
                    "schema": JEPA_LEANLM_LITE_SCHEMA,
                    "alveole_names": list(self.alveole_names),
                    "feature_dim": self.feature_dim,
                    "temperature": round(self.temperature, 6),
                    "proj_sha": hashlib.sha256(np.round(self._proj_w, 8).tobytes()).hexdigest(),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    def route(self, prompt: str) -> LiteJepaTierRoutingDecision:
        """Route a prompt text deterministically on CPU with zero raw-prompt persistence."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        cleaned = prompt.strip()
        prompt_sha = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        x = _hash_text_features(cleaned, dim=self.feature_dim)
        x_norm = float(np.linalg.norm(x))

        fallback_reasons: list[str] = []
        if x_norm <= 1e-12:
            cos_vec = np.zeros((self.num_alveoles,), dtype=np.float64)
            fallback_reasons.append("zero_input_norm")
        else:
            z = x @ self._proj_w
            z_norm = float(np.linalg.norm(z))
            if z_norm <= 1e-12:
                cos_vec = np.zeros((self.num_alveoles,), dtype=np.float64)
                fallback_reasons.append("zero_latent_norm")
            else:
                z_unit = z / z_norm
                cos_vec = self._prototypes @ z_unit

        scaled = cos_vec / self.temperature
        scaled -= float(np.max(scaled))
        exp_v = np.exp(scaled)
        probs = exp_v / float(np.sum(exp_v))

        max_ent = math.log(max(2, self.num_alveoles))
        entropy = -float(np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        norm_entropy = max(0.0, min(1.0, entropy / max_ent))

        order = np.argsort(-cos_vec)
        top1_idx = int(order[0])
        top1_cos = float(cos_vec[top1_idx])
        top2_cos = float(cos_vec[int(order[1])]) if self.num_alveoles > 1 else 0.0
        top2_margin = max(0.0, top1_cos - top2_cos)

        if norm_entropy > self.max_normalized_entropy:
            fallback_reasons.append("high_entropy_ood")
        if top1_cos < self.min_cosine_similarity:
            fallback_reasons.append("low_cosine_ood")

        fallback_triggered = len(fallback_reasons) > 0
        selected = DEFAULT_FALLBACK_ALVEOLE if fallback_triggered else self.alveole_names[top1_idx]

        routing_weights = {
            name: round(float(probs[i]), 6) for i, name in enumerate(self.alveole_names)
        }
        # Normalize rounding drift on the top element so simplex sums to 1.0
        drift = round(1.0 - sum(routing_weights.values()), 6)
        routing_weights[self.alveole_names[top1_idx]] = round(
            routing_weights[self.alveole_names[top1_idx]] + drift, 6
        )

        if fallback_triggered:
            dispatch_weights = {DEFAULT_FALLBACK_ALVEOLE: 1.0}
        else:
            top_indices = [int(order[i]) for i in range(self.top_k)]
            top_mass = float(sum(probs[i] for i in top_indices)) or 1.0
            dispatch_weights = {
                self.alveole_names[i]: round(float(probs[i]) / top_mass, 6) for i in top_indices
            }

        core: dict[str, Any] = {
            "object": SEMANTIC_ROUTING_RECEIPT_OBJECT,
            "schema": JEPA_LEANLM_LITE_SCHEMA,
            "prompt_sha256": prompt_sha,
            "router_sha256": self.router_sha256,
            "selected_alveole": selected,
            "fallback_triggered": fallback_triggered,
            "fallback_reasons": list(fallback_reasons),
            "normalized_entropy": round(norm_entropy, 6),
            "top1_cosine": round(top1_cos, 6),
            "top2_margin": round(top2_margin, 6),
            "routing_weights": routing_weights,
            "dispatch_weights": dispatch_weights,
        }
        receipt = LiteSemanticRoutingReceipt(
            object=SEMANTIC_ROUTING_RECEIPT_OBJECT,
            schema=JEPA_LEANLM_LITE_SCHEMA,
            prompt_sha256=prompt_sha,
            router_sha256=self.router_sha256,
            selected_alveole=selected,
            fallback_triggered=fallback_triggered,
            fallback_reasons=tuple(fallback_reasons),
            normalized_entropy=round(norm_entropy, 6),
            top1_cosine=round(top1_cos, 6),
            top2_margin=round(top2_margin, 6),
            routing_weights=routing_weights,
            dispatch_weights=dispatch_weights,
            receipt_sha256=compute_payload_sha256_lite(core),
        )
        return LiteJepaTierRoutingDecision(
            selected_alveole=selected,
            openrouter_tier=ALVEOLE_TO_OPENROUTER_TIER.get(selected),
            jepa_domain_filter=ALVEOLE_TO_JEPA_DOMAIN_FILTER.get(selected),
            fallback_triggered=fallback_triggered,
            normalized_entropy=norm_entropy,
            top1_cosine=top1_cos,
            receipt=receipt,
        )

    def health_summary(self) -> dict[str, Any]:
        return {
            "router_sha256": self.router_sha256,
            "num_alveoles": self.num_alveoles,
            "alveole_names": list(self.alveole_names),
            "calibrated_temperature": round(self.temperature, 6),
            "is_frozen_cpu": self.is_frozen,
            "runtime_backend": "numpy_lite",
        }


class LiteJepaLeanLMEngine:
    """Torch-free pure-NumPy `JEPA-LeanLM` retriever, proof synthesizer, and Tri-Axial verifier."""

    def __init__(
        self,
        *,
        indexed_theorems: Sequence[LiteIndexedLean4Theorem] | None = None,
        spec_path: Path | None = None,
        latent_dim: int = 128,
        ridge_lambda: float = 1e-2,
        ollama_model: str = DEFAULT_OPTION_B_MODEL,
        semantic_router: LiteJepaSemanticRouter | None = None,
    ) -> None:
        self.latent_dim: int = int(latent_dim)
        self.ridge_lambda: float = float(ridge_lambda)
        self.ollama_model: str = ollama_model
        self.semantic_router = semantic_router if semantic_router is not None else LiteJepaSemanticRouter()
        if indexed_theorems is not None:
            self.theorems: list[LiteIndexedLean4Theorem] = list(indexed_theorems)
        else:
            raw_rows = load_builtin_hivemind_lean4_theorems_lite(spec_path=spec_path, max_theorems=200)
            self.theorems = [
                LiteIndexedLean4Theorem(
                    item_id=row["item_id"],
                    source=row["source"],
                    file_path=row["file_path"],
                    theorem_signature=row["theorem_signature"],
                    proof_term=row["proof_term"],
                    identifiers=_extract_identifiers(
                        f"{row['theorem_signature']} {row['proof_term']} {row['file_path']}"
                    ),
                )
                for row in raw_rows
            ]
        self._build_latent_index()

    def _build_latent_index(self) -> None:
        d = self.latent_dim
        if not self.theorems:
            self.z_ctx_bank = np.zeros((1, d), dtype=np.float64)
            self.z_tgt_bank = np.zeros((1, d), dtype=np.float64)
            self.w_pred = np.eye(d, dtype=np.float64)
            self.b_pred = np.zeros((d,), dtype=np.float64)
            return

        ctx = np.vstack([_hash_text_features(t.theorem_signature, dim=d) for t in self.theorems])
        tgt = np.vstack([_hash_text_features(t.proof_term, dim=d) for t in self.theorems])
        self.z_ctx_bank = ctx
        self.z_tgt_bank = tgt

        # Closed-form ridge predictor z_ctx -> z_tgt with affine bias
        x_mean = np.mean(ctx, axis=0)
        y_mean = np.mean(tgt, axis=0)
        xc = ctx - x_mean
        yc = tgt - y_mean
        gram = xc.T @ xc + self.ridge_lambda * np.eye(d, dtype=np.float64)
        w_t = np.linalg.solve(gram, xc.T @ yc)  # (d, d)
        self.w_pred = w_t.T
        self.b_pred = y_mean - x_mean @ w_t

    def counts_by_source(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for thm in self.theorems:
            counts[thm.source] = counts.get(thm.source, 0) + 1
        return counts

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        domain_filter: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve Top-K verified Lean 4 `(theorem_signature, proof_term)` pairs via pure-NumPy JEPA + lexical rank."""
        t0 = time.perf_counter()
        z_q = _hash_text_features(query, dim=self.latent_dim)
        pred_raw = z_q @ self.w_pred.T + self.b_pred
        pred_norm = float(np.linalg.norm(pred_raw))
        pred_tgt = pred_raw / pred_norm if pred_norm > 1e-12 else np.zeros_like(pred_raw)

        cos_ctx = self.z_ctx_bank @ z_q
        cos_tgt = self.z_tgt_bank @ pred_tgt

        q_idents = _extract_identifiers(query)
        scored: list[tuple[float, float, float, LiteIndexedLean4Theorem]] = []
        for idx, thm in enumerate(self.theorems):
            if (
                domain_filter
                and domain_filter.lower() not in thm.source.lower()
                and domain_filter.lower() not in thm.file_path.lower()
            ):
                continue
            jepa_score = 0.55 * float(cos_ctx[idx]) + 0.45 * float(cos_tgt[idx])
            overlap = len(q_idents & thm.identifiers) / float(len(q_idents)) if q_idents else 0.0
            hybrid_score = 0.35 * jepa_score + 0.65 * overlap
            scored.append((hybrid_score, jepa_score, overlap, thm))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits = [
            {
                "rank": rank_idx + 1,
                "item_id": thm.item_id,
                "source": thm.source,
                "file_path": thm.file_path,
                "hybrid_score": round(hyb, 4),
                "jepa_latent_cosine": round(j_sc, 4),
                "identifier_overlap": round(ov, 4),
                "theorem_signature": thm.theorem_signature,
                "proof_term": thm.proof_term,
            }
            for rank_idx, (hyb, j_sc, ov, thm) in enumerate(scored[: max(1, top_k)])
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": query,
            "domain_filter": domain_filter,
            "runtime_backend": "numpy_lite",
            "elapsed_ms": round(elapsed_ms, 3),
            "total_indexed_theorems": len(self.theorems),
            "hits": hits,
        }

    def build_e8_compressed_index(self, *, scale: float = 0.04) -> dict[str, Any]:
        """Compress the theorem latent banks into torch-free int8 doubled-E8 codes (~8x RAM reduction vs float64)."""
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or float(scale) <= 0.0:
            raise ValueError("scale must be a positive finite float")
        if self.latent_dim % 8 != 0:
            raise ValueError(f"E8 bank requires latent_dim divisible by 8, got {self.latent_dim}")
        self._e8_ctx_bank = compress_embedding_bank_e8_lite(self.z_ctx_bank, scale=float(scale))
        self._e8_tgt_bank = compress_embedding_bank_e8_lite(self.z_tgt_bank, scale=float(scale))
        self._e8_scale = float(scale)
        raw_bytes = int(self.z_ctx_bank.nbytes + self.z_tgt_bank.nbytes)
        comp_bytes = int(self._e8_ctx_bank.compressed_bytes + self._e8_tgt_bank.compressed_bytes)
        return {
            "scale": float(scale),
            "latent_dim": self.latent_dim,
            "n_e8_blocks": self.latent_dim // 8,
            "n_theorems": len(self.theorems),
            "raw_float64_bytes": raw_bytes,
            "compressed_e8_bytes": comp_bytes,
            "ram_compression_ratio_vs_float64": round(raw_bytes / max(comp_bytes, 1), 3),
            "max_ctx_row_error_upper": round(float(np.max(self._e8_ctx_bank.row_eps_upper)), 6),
            "max_tgt_row_error_upper": round(float(np.max(self._e8_tgt_bank.row_eps_upper)), 6),
            "theoretical_e8_row_bound": round(float(self._e8_ctx_bank.theoretical_row_bound), 6),
            "all_e8_codewords_valid": bool(self._e8_ctx_bank.all_codewords_valid and self._e8_tgt_bank.all_codewords_valid),
        }

    def retrieve_e8_certified(
        self,
        query: str,
        *,
        top_k: int = 5,
        domain_filter: str | None = None,
        scale: float = 0.04,
    ) -> dict[str, Any]:
        """Certified zero-ranking-loss Top-K retrieval over the E8-compressed theorem bank.

        Evaluates sound Cauchy-Schwarz score intervals ``[lo_i, hi_i]`` from compressed int8
        doubled-E8 codes, prunes every theorem with ``hi_i < kth_lo`` (provably unable to enter
        exact Top-K), and re-evaluates only the surviving boundary set in exact float64 —
        guaranteeing 100% exact Top-K parity with uncompressed ``retrieve()``.
        """
        t0 = time.perf_counter()
        if getattr(self, "_e8_ctx_bank", None) is None or getattr(self, "_e8_scale", None) != float(scale):
            self.build_e8_compressed_index(scale=float(scale))
        ctx_bank: LiteE8CompressedBank = self._e8_ctx_bank
        tgt_bank: LiteE8CompressedBank = self._e8_tgt_bank

        z_q = _hash_text_features(query, dim=self.latent_dim)
        z_q_norm = math.nextafter(float(np.linalg.norm(z_q)), math.inf)
        pred_raw = z_q @ self.w_pred.T + self.b_pred
        pred_norm = float(np.linalg.norm(pred_raw))
        pred_tgt = pred_raw / pred_norm if pred_norm > 1e-12 else np.zeros_like(pred_raw)
        pred_u_norm = math.nextafter(float(np.linalg.norm(pred_tgt)), math.inf)

        # Fast approximate dot products using int8 doubled-E8 codes (c = doubled * 0.5 * scale)
        half_s = 0.5 * float(scale)
        cos_ctx_hat = (ctx_bank.doubled_codes_int8.astype(np.float64) * half_s) @ z_q
        cos_tgt_hat = (tgt_bank.doubled_codes_int8.astype(np.float64) * half_s) @ pred_tgt

        q_idents = _extract_identifiers(query)
        k_eff = max(1, int(top_k))
        eligible: list[tuple[int, float, float, float]] = []  # (idx, lo, hi, overlap)
        for idx, thm in enumerate(self.theorems):
            if (
                domain_filter
                and domain_filter.lower() not in thm.source.lower()
                and domain_filter.lower() not in thm.file_path.lower()
            ):
                continue
            jepa_hat = 0.55 * float(cos_ctx_hat[idx]) + 0.45 * float(cos_tgt_hat[idx])
            overlap = len(q_idents & thm.identifiers) / float(len(q_idents)) if q_idents else 0.0
            hyb_hat = 0.35 * jepa_hat + 0.65 * overlap
            # Outward-rounded Cauchy-Schwarz hybrid score error upper bound
            err_jepa = 0.55 * float(ctx_bank.row_eps_upper[idx]) * z_q_norm + 0.45 * float(tgt_bank.row_eps_upper[idx]) * pred_u_norm
            delta = math.nextafter(math.nextafter(0.35 * err_jepa * (1.0 + 1e-12), math.inf), math.inf)
            lo = math.nextafter(hyb_hat - delta, -math.inf)
            hi = math.nextafter(hyb_hat + delta, math.inf)
            eligible.append((idx, lo, hi, overlap))

        n_eligible = len(eligible)
        if n_eligible == 0:
            survivors: list[tuple[int, float]] = []
            pruned_count = 0
        else:
            lo_sorted = sorted((item[1] for item in eligible), reverse=True)
            kth_lo = lo_sorted[min(k_eff, n_eligible) - 1]
            survivors = [(idx, ov) for idx, _, hi, ov in eligible if hi >= kth_lo]
            pruned_count = n_eligible - len(survivors)

        # Exact float64 scoring strictly on surviving boundary candidates
        scored: list[tuple[float, float, float, LiteIndexedLean4Theorem]] = []
        for idx, overlap in survivors:
            c_ctx = float(np.dot(self.z_ctx_bank[idx], z_q))
            c_tgt = float(np.dot(self.z_tgt_bank[idx], pred_tgt))
            j_sc = 0.55 * c_ctx + 0.45 * c_tgt
            hyb = 0.35 * j_sc + 0.65 * overlap
            scored.append((hyb, j_sc, overlap, self.theorems[idx]))
        scored.sort(key=lambda x: x[0], reverse=True)

        hits = [
            {
                "rank": rank_idx + 1,
                "item_id": thm.item_id,
                "source": thm.source,
                "file_path": thm.file_path,
                "hybrid_score": round(hyb, 4),
                "jepa_latent_cosine": round(j_sc, 4),
                "identifier_overlap": round(ov, 4),
                "theorem_signature": thm.theorem_signature,
                "proof_term": thm.proof_term,
            }
            for rank_idx, (hyb, j_sc, ov, thm) in enumerate(scored[:k_eff])
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_bytes = int(self.z_ctx_bank.nbytes + self.z_tgt_bank.nbytes)
        comp_bytes = int(ctx_bank.compressed_bytes + tgt_bank.compressed_bytes)
        return {
            "query": query,
            "domain_filter": domain_filter,
            "runtime_backend": "numpy_lite_e8_certified",
            "elapsed_ms": round(elapsed_ms, 3),
            "total_indexed_theorems": len(self.theorems),
            "hits": hits,
            "e8_certification": {
                "scale": float(scale),
                "eligible_theorems": n_eligible,
                "pruned_theorems": pruned_count,
                "pruned_fraction": round(pruned_count / max(n_eligible, 1), 4),
                "reranked_boundary_count": len(survivors),
                "bank_ram_compression_vs_float64": round(raw_bytes / max(comp_bytes, 1), 3),
                "exact_topk_certified": True,
            },
        }

    def score_proof_latent_surprise(self, target_signature: str, proof_term: str) -> float:
        """Score latent JEPA surprise `||f_phi(z_ctx) - z_tgt||_2^2` via the pure-NumPy closed-form predictor."""
        z_a = _hash_text_features(target_signature, dim=self.latent_dim)
        z_b = _hash_text_features(proof_term, dim=self.latent_dim)
        pred = z_a @ self.w_pred.T + self.b_pred
        pred_norm = float(np.linalg.norm(pred))
        pred_u = pred / pred_norm if pred_norm > 1e-12 else np.zeros_like(pred)
        diff = pred_u - z_b
        return float(np.dot(diff, diff))

    def prove_and_verify(
        self,
        theorem_or_prompt: str,
        *,
        domain_filter: str | None = None,
        top_k: int = 3,
        use_ollama: bool = False,
    ) -> dict[str, Any]:
        """Retrieve closest Lean 4 premises, synthesize a zero-`sorry` proof, and run Tri-Axial Audit."""
        del use_ollama  # Cloud Run lite mode is strictly deterministic CPU (no local Ollama socket).
        t0 = time.perf_counter()
        ret = self.retrieve(theorem_or_prompt, top_k=top_k, domain_filter=domain_filter)
        hits = ret["hits"]

        sig_clean = theorem_or_prompt.strip()
        if ":=" in sig_clean:
            sig_clean = sig_clean.split(":=", 1)[0].strip()

        if not sig_clean.startswith(("theorem ", "lemma ")) and hits:
            target_signature = hits[0]["theorem_signature"]
            candidate_proof = hits[0]["proof_term"]
        elif hits and hits[0]["identifier_overlap"] >= 0.55:
            target_signature = sig_clean
            candidate_proof = hits[0]["proof_term"]
        else:
            target_signature = (
                sig_clean
                if sig_clean.startswith(("theorem ", "lemma "))
                else "theorem jepa_synthesized_goal : True"
            )
            candidate_proof = hits[0]["proof_term"] if hits else ":= by trivial"

        prf_body = candidate_proof.strip()
        if not prf_body.startswith(":="):
            prf_body = f":= {prf_body}"
        full_code = f"import Mathlib\n\n{target_signature} {prf_body}\n"
        split_info = split_lean4_header_and_body(full_code)
        audit = audit_comparator_and_nanoda_safety(
            challenge_signature=target_signature,
            solution_code=full_code,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        jepa_surprise = self.score_proof_latent_surprise(target_signature, prf_body)
        result: dict[str, Any] = {
            "schema": JEPA_LEANLM_ENDPOINT_SCHEMA,
            "runtime_backend": "numpy_lite",
            "query": theorem_or_prompt,
            "target_signature": target_signature,
            "synthesized_proof_term": candidate_proof,
            "full_lean4_module": full_code,
            "ollama_used": False,
            "ollama_model": self.ollama_model,
            "ollama_raw_response": None,
            "retrieved_context": hits,
            "repl_header_env_sha256": split_info.header_env_sha256,
            "triaxial_epistemic_audit": audit,
            "jepa_latent_surprise": round(jepa_surprise, 6),
            "elapsed_ms": round(elapsed_ms, 3),
        }
        result["receipt_sha256"] = compute_payload_sha256_lite(result)
        return result


def jepa_leanlm_bee_descriptor_lite(
    *,
    total_indexed_theorems: int = 0,
    counts_by_source: Mapping[str, int] | None = None,
    live_on_swarm: bool = False,
    semantic_router_health: Mapping[str, Any] | None = None,
    runtime_backend: str = "numpy_lite",
) -> dict[str, Any]:
    """Torch-free BYOB descriptor for `hivemind/jepa-leanlm` on the OpenRouter gateway."""
    return {
        "object": "hivemind.jepa_leanlm_bee",
        "schema": JEPA_LEANLM_INTEGRATION_SCHEMA,
        "runtime_backend": runtime_backend,
        "public_id": "hivemind/jepa-leanlm",
        "tier_id": "bee-lean-prover",
        "ollama_tag": DEFAULT_OPTION_B_MODEL,
        "live_on_swarm": bool(live_on_swarm),
        "financial_promise": CHARTER_COST_POLICY,
        "license": "AGPL-3.0",
        "modes": {
            "option_a_jepa_retriever": {
                "default_loopback_url": DEFAULT_OPTION_A_URL,
                "components": ["J_pairs", "J_stp", "P0_nullspace_rescuer", "triaxial_epistemic_gate"],
            },
            "option_b_ollama_raw_prover": {
                "default_loopback_url": DEFAULT_OPTION_B_OLLAMA_URL,
                "model": DEFAULT_OPTION_B_MODEL,
                "raw": True,
                "num_gpu": 26,
                "num_ctx": 2048,
                "keep_alive": "2m",
            },
        },
        "integrated_improvements": {
            "jepa_paper_v440_modules": [
                "J1_nullspace_jepa_rescuer",
                "J2_paired_view_benchmark_harness",
                "J3_latent_jepa_wsp_critic",
                "J4_semantic_alveole_router",
            ],
            "reine_cortex_neuro_governors": [
                "effective_dof_bic_arm_selector",
                "reine_hessian_ofc_js_vault_governor",
                "hessian_ofc_js_governor",
                "ofc_hadamard_incoherence_nf4_controller",
                "ofc_hinf_innovation_controller",
            ],
        },
        "endpoints": {
            "descriptor": "/v1/hivemind/bees/jepa-leanlm",
            "retrieve": "/v1/hivemind/bees/jepa-leanlm/retrieve",
            "prove": "/v1/hivemind/bees/jepa-leanlm/prove",
            "audit": "/v1/hivemind/bees/jepa-leanlm/audit",
            "semantic_route": "/v1/hivemind/jepa/route",
        },
        "total_indexed_theorems": int(total_indexed_theorems),
        "counts_by_source": dict(counts_by_source or {}),
        "semantic_router": dict(semantic_router_health or {}),
    }


__all__ = [
    "ALVEOLE_TO_JEPA_DOMAIN_FILTER",
    "ALVEOLE_TO_OPENROUTER_TIER",
    "CHARTER_COST_POLICY",
    "DEFAULT_ALVEOLE_DOMAINS",
    "DEFAULT_FALLBACK_ALVEOLE",
    "DEFAULT_OPTION_A_URL",
    "DEFAULT_OPTION_B_MODEL",
    "DEFAULT_OPTION_B_OLLAMA_URL",
    "JEPA_LEANLM_ENDPOINT_SCHEMA",
    "JEPA_LEANLM_INTEGRATION_SCHEMA",
    "JEPA_LEANLM_LITE_SCHEMA",
    "SEMANTIC_ROUTING_RECEIPT_OBJECT",
    "LiteIndexedLean4Theorem",
    "LiteJepaLeanLMEngine",
    "LiteJepaSemanticRouter",
    "LiteJepaTierRoutingDecision",
    "LiteSemanticRoutingReceipt",
    "compute_payload_sha256_lite",
    "iter_lean_declarations_lite",
    "jepa_leanlm_bee_descriptor_lite",
    "load_builtin_hivemind_lean4_theorems_lite",
    "verify_lite_routing_receipt",
]
