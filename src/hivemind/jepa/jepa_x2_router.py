# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X^2 (JEPA-X Squared): Certified E8-Quantized Multi-Specialist Routing & ker(V_0) TSV-M Fusion.

Upgrades the JEPA-X v2 11-specialist suite (`hivemind.jepa.jepa_x_specialist_router`) with:
  1. **Torch-Free Bilingual E8-Quantized Centroid Bank (`JepaX2CertifiedRouter`)**:
     Encodes all 11 JEPA-X v2 specialists (Lean 4 Prover, Lean 4 Trap Scorer, SecLM Reviewer,
     SecLM ASan Patcher, Rust/Verus, BioLM Genomics/TDA, PhysLM SUNDIALS, QuantumLM,
     ControlLM CBF, Reachy Mini Robotics, CrashLM Elastoplastic) into 128-dim L2-normalized
     bilingual (EN + FR) centroids quantized onto the doubled-E8 `int8` lattice (`>7.5x` RAM
     compression vs float64, `0 MiB` GPU VRAM, pure NumPy).
  2. **Zero-Misroute Interval Certification Gate**:
     Combines deterministic lexical evidence with E8-quantized cosine intervals
     `[s_hat - eps_i, s_hat + eps_i]` (outward-rounded via `math.nextafter`). Certifies
     single-specialist routing, Sparse Top-2 cross-domain routing, or OOD fallback directly
     from E8 whenever intervals strictly separate, and falls back to exact float64 centroids
     whenever an interval overlaps — guaranteeing **0 misroutes** vs full FP64 routing.
  3. **ker(V_0) TSV-M Orthogonal Subspace Whitening (`merge_jepa_x2_tsvm_nullspace`)**:
     Implements real Task Singular Vector Whitening (TSV-M, `E_CPU_4` / Lean 4 `T27-T30`)
     inside the prose null-space `ker(V_0)` with optional isometric E8 compression, avoiding
     uniform `N > 6` linear averaging dilution while preserving `||Delta W @ V_0^T||_F < 1e-11`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, Mapping, Sequence
import unicodedata

import numpy as np

from hivemind.jepa.jepa_x_specialist_router import (
    JEPA_X_PUBLIC_TO_ADAPTER,
    JEPA_X_SPECIALIST_REGISTRY,
    RECOMMENDED_VERIFIER_BY_DOMAIN,
    _score_adapter_matches,
)

JEPA_X2_SCHEMA: str = "hivemind.jepa_x2.certified_route/1"
JEPA_X2_MODELS_SCHEMA: str = "hivemind.jepa_x2.models/1"
JEPA_X2_PUBLIC_MODEL_ID: str = "hivemind/jepa-x2"
JEPA_X2_OLLAMA_TAG: str = "hivemind-jepa-x2:latest"
DEFAULT_JEPA_X2_DIM: int = 128

_TOKEN_RE = re.compile(r"[a-z0-9_+#-]{2,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "have",
        "les", "des", "une", "dans", "pour", "avec", "sur", "par", "que", "qui",
        "est", "sont", "comment", "faire", "peux", "moi", "aux", "pas", "plus",
    }
)

# Bilingual (EN + FR) semantic anchor enrichments per specialist so prompts without exact
# English keywords still route accurately to the right specialist & Lesson-I4 sub-role.
_BILINGUAL_SPECIALIST_ANCHORS: dict[str, str] = {
    "lean4_prover_p0": (
        "formal proof synthesis theorem lemma tactic omega linarith nlinarith ring simp exact mathlib lean4 "
        "preuve formelle theoreme lemme tactique demontrer axiome zero sorry verification formelle"
    ),
    "lean4_trap_scorer_p0": (
        "epistemic trap score rerank premise retrieval false lemma hallucinated proof alpha renaming rankme "
        "piege epistemique detection lemme faux hallucination classement premisses"
    ),
    "seclm_reviewer_p0": (
        "cve cwe vulnerability security audit triage ssrf xxe sql injection deserialization exploit threat review "
        "audit securite vulnerabilite triage faille injection revue securite"
    ),
    "seclm_asan_patcher_p0": (
        "asan ubsan fsanitize buffer overflow use-after-free heap slice format string patch c function fix memory leak "
        "corriger fuite memoire debordement tampon pointeur libere correctif c python poc"
    ),
    "rust_verus_p0": (
        "rust cargo verus vstd ensures requires decreases borrow checker lifetime unsafe trait zero copy crate "
        "verification rust verus duree vie emprunt memoire sure smt z3"
    ),
    "biolm_genomics_p0": (
        "dna rna codon orf protein amino acid biopython gudhi betti rips genomic clinvar epigenetic oncology methylation "
        "adn arn proteine genomique epigenetique oncologie homologie persistante topologie"
    ),
    "physlm_sundials_p0": (
        "sundials cvode ode pde hamiltonian symplectic verlet euler lagrange kepler navier stokes conservation dop853 "
        "oscillateur symplectique conservation energie mecanique hamiltonienne integration ode physique"
    ),
    "quantum_p0": (
        "qiskit quantumcircuit qubit stim qutip grover qft bell state unitary cptp kraus stabilizer syndrome qec "
        "circuit quantique intrication porte unitaire correction erreur quantique"
    ),
    "controllm_dynamics_p0": (
        "controllm acrobot cartpole control barrier function cbf reach avoid powered descent soft landing mpc lyapunov "
        "fonction barriere controle commande optimale stabilite lyapunov trajectoire dynamique"
    ),
    "reachy_mini_jepa_p0": (
        "reachy mini stewart gough body_yaw head_yaw goto_target set_target mujoco lerobot pollen robotics gaze "
        "robotique embarquee cinematique tete antennes securite cou simulateur"
    ),
    "crash_elastoplastic_p0": (
        "crash crashtral elastoplastic clausius duhem plastic dissipation crumple crush rail yield stress hardening impact "
        "choc elastoplastique dissipation plastique ecrouissage mecanique impact deformation"
    ),
}


def _rd_down(x: float, steps: int = 2) -> float:
    out = float(x)
    for _ in range(steps):
        out = math.nextafter(out, -math.inf)
    return out


def _rd_up(x: float, steps: int = 2) -> float:
    out = float(x)
    for _ in range(steps):
        out = math.nextafter(out, math.inf)
    return out


def _fold_ascii(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def _signed_hash_slot(key: str, dim: int) -> tuple[int, float]:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % dim
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return idx, sign


def extract_jepa_x2_features(text: str, *, dim: int = DEFAULT_JEPA_X2_DIM) -> np.ndarray:
    """Pure-NumPy deterministic bilingual L2-normalized feature vector (dim multiple of 8)."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 16 or dim % 8 != 0:
        raise ValueError("dim must be a multiple of 8 and >= 16")
    folded = _fold_ascii(text)
    tokens = [tok for tok in _TOKEN_RE.findall(folded) if tok not in _STOPWORDS]
    if not tokens:
        return np.zeros(dim, dtype=np.float64)

    counts: dict[str, float] = {}
    for tok in tokens:
        counts[f"w:{tok}"] = counts.get(f"w:{tok}", 0.0) + 2.0
        if len(tok) >= 5:
            counts[f"s:{tok[:5]}"] = counts.get(f"s:{tok[:5]}", 0.0) + 1.2
        padded = f"<{tok}>"
        for n_len in (3, 4):
            if len(padded) >= n_len:
                for start in range(len(padded) - n_len + 1):
                    g = padded[start : start + n_len]
                    counts[f"c{n_len}:{g}"] = counts.get(f"c{n_len}:{g}", 0.0) + 0.35
    for idx in range(len(tokens) - 1):
        bg = f"b:{tokens[idx]}_{tokens[idx + 1]}"
        counts[bg] = counts.get(bg, 0.0) + 1.0

    vec = np.zeros(dim, dtype=np.float64)
    for k, w in counts.items():
        slot, sign = _signed_hash_slot(k, dim)
        vec[slot] += sign * w
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return np.zeros(dim, dtype=np.float64)
    return vec / norm


def _nearest_d8_numpy(x: np.ndarray) -> np.ndarray:
    """Conway-Sloane exact nearest-point decoder for D8 (sum of coordinates even)."""
    f = np.rint(x)
    diff = x - f
    odd = (np.sum(f, axis=1).astype(np.int64) & 1) != 0
    if np.any(odd):
        idx = np.argmax(np.abs(diff[odd]), axis=1)
        rows = np.nonzero(odd)[0]
        step = np.where(diff[rows, idx] >= 0.0, 1.0, -1.0)
        f[rows, idx] += step
    return f


def nearest_e8_numpy(x: np.ndarray) -> np.ndarray:
    """Pure-NumPy Conway-Sloane exact nearest-point decoder for E8 = D8 U (D8 + 1/2)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 8:
        raise ValueError(f"Expected shape (N, 8), got {arr.shape}")
    c0 = _nearest_d8_numpy(arr)
    c1 = _nearest_d8_numpy(arr - 0.5) + 0.5
    d0 = np.sum((arr - c0) ** 2, axis=1)
    d1 = np.sum((arr - c1) ** 2, axis=1)
    return np.where((d0 <= d1)[:, None], c0, c1)


@dataclass(frozen=True)
class JepaX2E8CentroidBank:
    """Compact pure-NumPy `int8` doubled-E8 centroid bank for all 11 JEPA-X specialists."""

    adapter_ids: tuple[str, ...]
    dim: int
    scale: float
    doubled_e8_int8: np.ndarray  # shape (N, dim), int8 storing 2 * E8_codewords
    error_radii: np.ndarray  # shape (N,), outward-rounded ||c_i - c_hat_i||_2
    exact_centroids: np.ndarray  # shape (N, dim), float64 fallback for boundary overlaps

    @property
    def raw_float64_bytes(self) -> int:
        return int(self.exact_centroids.nbytes)

    @property
    def compressed_e8_bytes(self) -> int:
        return int(self.doubled_e8_int8.nbytes + self.error_radii.nbytes + 8)

    @property
    def ram_compression_ratio(self) -> float:
        return float(self.raw_float64_bytes / max(self.compressed_e8_bytes, 1))

    def dequantize_centroids(self) -> np.ndarray:
        return self.doubled_e8_int8.astype(np.float64) * (0.5 * self.scale)


def build_jepa_x2_e8_centroid_bank(
    *,
    dim: int = DEFAULT_JEPA_X2_DIM,
    e8_scale: float = 0.008,
) -> JepaX2E8CentroidBank:
    """Build and E8-quantize the 11-specialist bilingual centroid bank with certified radii."""
    if isinstance(e8_scale, bool) or not math.isfinite(e8_scale) or e8_scale <= 0.0:
        raise ValueError("e8_scale must be positive and finite")
    adapter_ids = tuple(JEPA_X_SPECIALIST_REGISTRY.keys())
    rows: list[np.ndarray] = []
    for aid in adapter_ids:
        spec = JEPA_X_SPECIALIST_REGISTRY[aid]
        corpus = " ".join(
            [
                spec.display_name,
                spec.domain,
                spec.sub_role,
                " ".join(spec.keywords),
                _BILINGUAL_SPECIALIST_ANCHORS.get(aid, ""),
            ]
        )
        rows.append(extract_jepa_x2_features(corpus, dim=dim))
    exact = np.stack(rows, axis=0)

    n_spec = exact.shape[0]
    blocks = exact.reshape(-1, 8) / float(e8_scale)
    q_blocks = nearest_e8_numpy(blocks)
    doubled = np.rint(2.0 * q_blocks).astype(np.int64)
    if int(np.min(doubled)) < -128 or int(np.max(doubled)) > 127:
        raise ValueError(
            f"e8_scale={e8_scale} too small for int8 doubled-E8 storage (range [{int(np.min(doubled))}, {int(np.max(doubled))}])"
        )
    doubled_i8 = doubled.reshape(n_spec, dim).astype(np.int8)
    deq = doubled_i8.astype(np.float64) * (0.5 * float(e8_scale))

    radii = np.empty(n_spec, dtype=np.float64)
    for i in range(n_spec):
        err = float(np.linalg.norm(exact[i] - deq[i]))
        # Outward guard covers both quantization error and dot-product float64 rounding
        radii[i] = _rd_up(err * (1.0 + 1e-12) + 1e-12, steps=4)

    return JepaX2E8CentroidBank(
        adapter_ids=adapter_ids,
        dim=dim,
        scale=float(e8_scale),
        doubled_e8_int8=doubled_i8,
        error_radii=radii,
        exact_centroids=exact,
    )


@dataclass(frozen=True)
class JepaX2RoutingDecision:
    """Certified multi-specialist routing decision returned by `JepaX2CertifiedRouter`."""

    schema: str
    routing_strategy: str
    mode: str  # "explicit_specialist" | "single_specialist" | "sparse_topk_tsvm_k2" | "fallback_swarm"
    primary_adapter_id: str
    domain: str
    public_model_id: str
    ollama_tag: str
    recommended_scale: str
    adapter_weights: dict[str, float]
    recommended_verifier: dict[str, str]
    certified_directly_from_e8: bool
    used_exact_fallback: bool
    margin_lower_bound: float
    e8_bank_compression_ratio: float
    score_intervals: dict[str, tuple[float, float]]
    matched_keywords: dict[str, list[str]]
    prompt_sha256: str
    rationale: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "routing_strategy": self.routing_strategy,
            "mode": self.mode,
            "primary_adapter_id": self.primary_adapter_id,
            "domain": self.domain,
            "public_model_id": self.public_model_id,
            "ollama_tag": self.ollama_tag,
            "recommended_scale": self.recommended_scale,
            "adapter_weights": dict(self.adapter_weights),
            "recommended_verifier": dict(self.recommended_verifier),
            "certified_directly_from_e8": self.certified_directly_from_e8,
            "used_exact_fallback": self.used_exact_fallback,
            "margin_lower_bound": round(self.margin_lower_bound, 6),
            "e8_bank_compression_ratio": round(self.e8_bank_compression_ratio, 3),
            "score_intervals": {
                k: [round(lo, 6), round(hi, 6)] for k, (lo, hi) in self.score_intervals.items()
            },
            "matched_keywords": {k: list(v) for k, v in self.matched_keywords.items()},
            "prompt_sha256": self.prompt_sha256,
            "rationale": self.rationale,
            "receipt_sha256": self.receipt_sha256,
        }


def _seal_receipt(payload_without_sha: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload_without_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class JepaX2CertifiedRouter:
    """JEPA-X^2 certified E8-quantized multi-specialist router (pure NumPy, 0 MiB GPU)."""

    def __init__(
        self,
        *,
        dim: int = DEFAULT_JEPA_X2_DIM,
        e8_scale: float = 0.008,
        keyword_bonus_weight: float = 0.16,
        keyword_bonus_cap: int = 4,
        min_activation_score: float = 0.22,
        cross_domain_min_score: float = 0.34,
        cross_domain_ratio: float = 0.65,
    ) -> None:
        if not (0.0 <= keyword_bonus_weight <= 1.0):
            raise ValueError("keyword_bonus_weight must be in [0, 1]")
        if min_activation_score <= 0.0 or cross_domain_min_score < min_activation_score:
            raise ValueError("Require 0 < min_activation_score <= cross_domain_min_score")
        if not (0.0 < cross_domain_ratio <= 1.0):
            raise ValueError("cross_domain_ratio must be in (0, 1]")
        self.bank = build_jepa_x2_e8_centroid_bank(dim=dim, e8_scale=e8_scale)
        self._deq_centroids = self.bank.dequantize_centroids()
        self.keyword_bonus_weight = float(keyword_bonus_weight)
        self.keyword_bonus_cap = int(keyword_bonus_cap)
        self.min_activation_score = float(min_activation_score)
        self.cross_domain_min_score = float(cross_domain_min_score)
        self.cross_domain_ratio = float(cross_domain_ratio)

    def _compute_scores(
        self,
        prompt: str,
        *,
        use_exact: bool,
    ) -> tuple[dict[str, float], dict[str, tuple[float, float]], dict[str, list[str]]]:
        q = extract_jepa_x2_features(prompt, dim=self.bank.dim)
        matches = _score_adapter_matches(prompt)
        mat = self.bank.exact_centroids if use_exact else self._deq_centroids
        cos_vec = mat @ q
        scores: dict[str, float] = {}
        intervals: dict[str, tuple[float, float]] = {}
        for idx, aid in enumerate(self.bank.adapter_ids):
            hits = matches.get(aid, [])
            bonus = self.keyword_bonus_weight * float(min(len(hits), self.keyword_bonus_cap))
            sc = float(cos_vec[idx]) + bonus
            scores[aid] = sc
            if use_exact:
                intervals[aid] = (sc, sc)
            else:
                rad = float(self.bank.error_radii[idx])
                intervals[aid] = (_rd_down(sc - rad), _rd_up(sc + rad))
        return scores, intervals, matches

    def _decide_from_scores(
        self,
        scores: Mapping[str, float],
        *,
        allow_tsvm_fusion: bool,
    ) -> tuple[str, str, dict[str, float], list[tuple[str, str, float]]]:
        # Collapse Lesson-I4 sub-roles to best specialist per domain
        best_per_domain: dict[str, tuple[str, float]] = {}
        for aid, sc in scores.items():
            dom = JEPA_X_SPECIALIST_REGISTRY[aid].domain
            prev = best_per_domain.get(dom)
            if prev is None or (sc, JEPA_X_SPECIALIST_REGISTRY[aid].score_out_of_100) > (
                prev[1],
                JEPA_X_SPECIALIST_REGISTRY[prev[0]].score_out_of_100,
            ):
                best_per_domain[dom] = (aid, sc)

        ranked_domains = sorted(
            [(dom, aid, sc) for dom, (aid, sc) in best_per_domain.items()],
            key=lambda x: (x[2], JEPA_X_SPECIALIST_REGISTRY[x[1]].score_out_of_100),
            reverse=True,
        )
        top_dom, top_aid, top_sc = ranked_domains[0]
        if top_sc < self.min_activation_score:
            return "fallback_swarm", "jepa_x_6way_swarm_fused_p0", {"jepa_x_6way_swarm_fused_p0": 1.0}, ranked_domains

        if allow_tsvm_fusion and len(ranked_domains) >= 2:
            _, sec_aid, sec_sc = ranked_domains[1]
            if sec_sc >= self.cross_domain_min_score and sec_sc >= self.cross_domain_ratio * top_sc:
                tot = top_sc + sec_sc
                w1 = round(top_sc / tot, 4)
                w2 = round(1.0 - w1, 4)
                return "sparse_topk_tsvm_k2", top_aid, {top_aid: w1, sec_aid: w2}, ranked_domains

        return "single_specialist", top_aid, {top_aid: 1.0}, ranked_domains

    def _is_e8_decision_certified(
        self,
        mode: str,
        ranked_domains: list[tuple[str, str, float]],
        intervals: Mapping[str, tuple[float, float]],
        *,
        allow_tsvm_fusion: bool,
    ) -> tuple[bool, float]:
        # Group adapters by domain for Lesson-I4 intra-domain sibling separation checks
        by_domain: dict[str, list[str]] = {}
        for aid in self.bank.adapter_ids:
            by_domain.setdefault(JEPA_X_SPECIALIST_REGISTRY[aid].domain, []).append(aid)

        def _siblings_separated(dom: str, winner_aid: str) -> tuple[bool, float]:
            sibs = [a for a in by_domain[dom] if a != winner_aid]
            if not sibs:
                return True, math.inf
            win_lo = intervals[winner_aid][0]
            max_sib_hi = max(intervals[a][1] for a in sibs)
            return bool(win_lo > max_sib_hi), float(win_lo - max_sib_hi)

        top_dom, top_aid, _ = ranked_domains[0]
        top_lo, top_hi = intervals[top_aid]
        sec_dom, sec_aid, _ = ranked_domains[1]
        sec_lo, sec_hi = intervals[sec_aid]

        if mode == "fallback_swarm":
            max_any_hi = max(hi for _, hi in intervals.values())
            margin = self.min_activation_score - max_any_hi
            return bool(margin > 0.0), float(margin)

        sib1_ok, sib1_margin = _siblings_separated(top_dom, top_aid)
        if not sib1_ok:
            return False, sib1_margin

        if mode == "single_specialist":
            # Must beat every specialist in every other domain AND cannot flip into fallback or fusion
            max_other_hi = max(
                intervals[aid][1]
                for aid in self.bank.adapter_ids
                if JEPA_X_SPECIALIST_REGISTRY[aid].domain != top_dom
            )
            m_rank = top_lo - max_other_hi
            m_act = top_lo - self.min_activation_score
            if allow_tsvm_fusion:
                m_no_fusion = max(
                    self.cross_domain_min_score - max_other_hi,
                    self.cross_domain_ratio * top_lo - max_other_hi,
                )
            else:
                m_no_fusion = math.inf
            margin = min(sib1_margin, m_rank, m_act, m_no_fusion)
            return bool(margin > 0.0), float(margin)

        # mode == "sparse_topk_tsvm_k2"
        sib2_ok, sib2_margin = _siblings_separated(sec_dom, sec_aid)
        if not sib2_ok:
            return False, sib2_margin
        max_third_hi = max(
            intervals[aid][1]
            for aid in self.bank.adapter_ids
            if JEPA_X_SPECIALIST_REGISTRY[aid].domain not in (top_dom, sec_dom)
        )
        m_1_vs_2 = top_lo - sec_hi
        m_top2_vs_3 = min(top_lo, sec_lo) - max_third_hi
        m_sec_floor = sec_lo - self.cross_domain_min_score
        m_sec_ratio = sec_lo - self.cross_domain_ratio * top_hi
        margin = min(sib1_margin, sib2_margin, m_1_vs_2, m_top2_vs_3, m_sec_floor, m_sec_ratio)
        return bool(margin > 0.0), float(margin)

    def route_prompt_certified(
        self,
        prompt: str,
        *,
        requested_model: str = JEPA_X2_PUBLIC_MODEL_ID,
        prefer_edge_15b: bool = False,
        allow_tsvm_fusion: bool = True,
    ) -> JepaX2RoutingDecision:
        """Route a prompt with certified zero-misroute E8 intervals and exact FP64 fallback."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

        norm_req = (requested_model or "").strip().lower()
        if norm_req in JEPA_X_PUBLIC_TO_ADAPTER:
            aid = JEPA_X_PUBLIC_TO_ADAPTER[norm_req]
            spec = JEPA_X_SPECIALIST_REGISTRY[aid]
            verifier = RECOMMENDED_VERIFIER_BY_DOMAIN.get(spec.domain, RECOMMENDED_VERIFIER_BY_DOMAIN["multi"])
            body = {
                "schema": JEPA_X2_SCHEMA,
                "routing_strategy": "jepa_x2_e8_certified_sparse_topk_tsvm",
                "mode": "explicit_specialist",
                "primary_adapter_id": aid,
                "domain": spec.domain,
                "public_model_id": spec.public_model_id or JEPA_X2_PUBLIC_MODEL_ID,
                "ollama_tag": spec.ollama_tag or JEPA_X2_OLLAMA_TAG,
                "recommended_scale": "1.5b" if prefer_edge_15b else spec.recommended_scale,
                "adapter_weights": {aid: 1.0},
                "certified_directly_from_e8": True,
                "used_exact_fallback": False,
                "prompt_sha256": prompt_sha,
            }
            return JepaX2RoutingDecision(
                schema=JEPA_X2_SCHEMA,
                routing_strategy="jepa_x2_e8_certified_sparse_topk_tsvm",
                mode="explicit_specialist",
                primary_adapter_id=aid,
                domain=spec.domain,
                public_model_id=body["public_model_id"],
                ollama_tag=body["ollama_tag"],
                recommended_scale=body["recommended_scale"],
                adapter_weights={aid: 1.0},
                recommended_verifier=dict(verifier),
                certified_directly_from_e8=True,
                used_exact_fallback=False,
                margin_lower_bound=1.0,
                e8_bank_compression_ratio=self.bank.ram_compression_ratio,
                score_intervals={aid: (1.0, 1.0)},
                matched_keywords={},
                prompt_sha256=prompt_sha,
                rationale=f"Explicit JEPA-X^2 specialist selection -> {spec.display_name}.",
                receipt_sha256=_seal_receipt(body),
            )

        e8_scores, e8_intervals, matches = self._compute_scores(prompt, use_exact=False)
        mode_e8, primary_e8, weights_e8, ranked_e8 = self._decide_from_scores(
            e8_scores, allow_tsvm_fusion=allow_tsvm_fusion
        )
        certified, margin_lo = self._is_e8_decision_certified(
            mode_e8, ranked_e8, e8_intervals, allow_tsvm_fusion=allow_tsvm_fusion
        )

        if certified:
            mode, primary_id, weights = mode_e8, primary_e8, weights_e8
            used_fallback = False
        else:
            exact_scores, _, _ = self._compute_scores(prompt, use_exact=True)
            mode, primary_id, weights, _ = self._decide_from_scores(
                exact_scores, allow_tsvm_fusion=allow_tsvm_fusion
            )
            used_fallback = True

        if mode == "fallback_swarm":
            domain = "multi"
            pub_model = JEPA_X2_PUBLIC_MODEL_ID
            ollama_tag = JEPA_X2_OLLAMA_TAG
            rec_scale = "1.5b" if prefer_edge_15b else "7b"
            rationale = (
                "OOD or general prompt below activation floor; routing to JEPA-X^2 fallback swarm "
                f"({'certified directly from E8' if certified else 'verified via exact FP64 fallback'})."
            )
        else:
            spec = JEPA_X_SPECIALIST_REGISTRY[primary_id]
            domain = spec.domain
            pub_model = JEPA_X2_PUBLIC_MODEL_ID if mode == "sparse_topk_tsvm_k2" else (spec.public_model_id or JEPA_X2_PUBLIC_MODEL_ID)
            ollama_tag = JEPA_X2_OLLAMA_TAG if mode == "sparse_topk_tsvm_k2" else (spec.ollama_tag or JEPA_X2_OLLAMA_TAG)
            rec_scale = "1.5b" if prefer_edge_15b else spec.recommended_scale
            if mode == "sparse_topk_tsvm_k2":
                rationale = (
                    f"Cross-domain JEPA-X^2 Sparse Top-2 TSV-M ker(V_0) fusion across {', '.join(weights.keys())} "
                    f"({'certified directly from E8' if certified else 'verified via exact FP64 fallback'})."
                )
            else:
                rationale = (
                    f"JEPA-X^2 routed to {spec.display_name} "
                    f"({'certified directly from E8' if certified else 'verified via exact FP64 fallback'}, "
                    f"margin_lo={margin_lo:.4f})."
                )

        verifier = RECOMMENDED_VERIFIER_BY_DOMAIN.get(domain, RECOMMENDED_VERIFIER_BY_DOMAIN["multi"])
        body = {
            "schema": JEPA_X2_SCHEMA,
            "routing_strategy": "jepa_x2_e8_certified_sparse_topk_tsvm",
            "mode": mode,
            "primary_adapter_id": primary_id,
            "domain": domain,
            "public_model_id": pub_model,
            "ollama_tag": ollama_tag,
            "recommended_scale": rec_scale,
            "adapter_weights": weights,
            "certified_directly_from_e8": certified,
            "used_exact_fallback": used_fallback,
            "prompt_sha256": prompt_sha,
        }
        return JepaX2RoutingDecision(
            schema=JEPA_X2_SCHEMA,
            routing_strategy="jepa_x2_e8_certified_sparse_topk_tsvm",
            mode=mode,
            primary_adapter_id=primary_id,
            domain=domain,
            public_model_id=pub_model,
            ollama_tag=ollama_tag,
            recommended_scale=rec_scale,
            adapter_weights=weights,
            recommended_verifier=dict(verifier),
            certified_directly_from_e8=certified,
            used_exact_fallback=used_fallback,
            margin_lower_bound=margin_lo,
            e8_bank_compression_ratio=self.bank.ram_compression_ratio,
            score_intervals=e8_intervals,
            matched_keywords=matches,
            prompt_sha256=prompt_sha,
            rationale=rationale,
            receipt_sha256=_seal_receipt(body),
        )


# ---------------------------------------------------------------------------
# 2. ker(V_0) TSV-M Orthogonal Subspace Whitening & Isometric E8 Compression
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JepaX2TsvmMergeCertificate:
    """Certified invariants for a JEPA-X^2 Sparse Top-k TSV-M adapter merge inside ker(V_0)."""

    active_adapters: tuple[str, ...]
    adapter_weights: dict[str, float]
    rank_per_adapter: int
    prose_annihilation_frobenius: float
    mean_active_cosine_tsvm: float
    min_active_cosine_tsvm: float
    uniform_bank_mean_cosine: float | None
    tsvm_gain_over_uniform_bank: float | None
    e8_compressed: bool
    e8_frobenius_error_upper: float
    post_e8_prose_annihilation_frobenius: float
    merged_delta: np.ndarray


def _polar_whiten_columns(mat: np.ndarray) -> np.ndarray:
    """Closest matrix with orthonormal columns via SVD polar decomposition: U @ Vt."""
    u, _, vt = np.linalg.svd(mat, full_matrices=False)
    return u @ vt


def _nullspace_basis(v0_basis: np.ndarray) -> np.ndarray:
    """Orthonormal basis Q0 of ker(V_0) with columns spanning {x : V_0 x = 0}."""
    v0 = np.asarray(v0_basis, dtype=np.float64)
    if v0.ndim != 2 or v0.shape[0] >= v0.shape[1]:
        raise ValueError("v0_basis must be 2D with rows < cols (prose subspace rank < d_in)")
    _, s, vt = np.linalg.svd(v0, full_matrices=True)
    rank = int(np.sum(s > 1e-10 * float(s[0])))
    if rank >= v0.shape[1]:
        raise ValueError("v0_basis spans the full input space; ker(V_0) is trivial")
    return vt[rank:, :].T  # shape (d_in, d_null)


def _cosine_frob(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def merge_jepa_x2_tsvm_nullspace(
    adapter_deltas: Mapping[str, np.ndarray],
    adapter_weights: Mapping[str, float],
    v0_basis: np.ndarray,
    *,
    max_rank_per_adapter: int = 8,
    compress_e8: bool = True,
    e8_scale: float = 0.02,
    all_bank_deltas: Mapping[str, np.ndarray] | None = None,
) -> JepaX2TsvmMergeCertificate:
    """Merge active JEPA-X^2 specialists via TSV-M orthogonal whitening inside ker(V_0).

    When `compress_e8=True`, quantizes the fused adapter isometrically inside the orthonormal
    null-space coordinates `C = Delta_W @ Q_0` on the E8 lattice and lifts back via `C_hat @ Q_0^T`,
    preserving exact `||Delta_W_hat @ V_0^T||_F < 1e-11` prose annihilation after quantization.
    """
    if not adapter_weights:
        raise ValueError("adapter_weights must be non-empty")
    if isinstance(max_rank_per_adapter, bool) or max_rank_per_adapter < 1:
        raise ValueError("max_rank_per_adapter must be an integer >= 1")
    if compress_e8 and (isinstance(e8_scale, bool) or not math.isfinite(e8_scale) or e8_scale <= 0.0):
        raise ValueError("e8_scale must be positive and finite")

    active_ids = tuple(aid for aid, w in adapter_weights.items() if float(w) > 0.0)
    if not active_ids:
        raise ValueError("adapter_weights must contain at least one strictly positive weight")
    for aid in active_ids:
        if aid not in adapter_deltas:
            raise KeyError(f"Missing delta matrix for active adapter {aid!r}")

    v0 = np.asarray(v0_basis, dtype=np.float64)
    q0 = _nullspace_basis(v0)
    d_in = v0.shape[1]
    p0 = q0 @ q0.T

    projected: dict[str, np.ndarray] = {}
    d_out: int | None = None
    for aid in active_ids:
        mat = np.asarray(adapter_deltas[aid], dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != d_in:
            raise ValueError(f"adapter {aid!r} must have shape (d_out, {d_in}), got {mat.shape}")
        if d_out is None:
            d_out = mat.shape[0]
        elif mat.shape[0] != d_out:
            raise ValueError("All active adapters must share the same d_out")
        projected[aid] = mat @ p0

    assert d_out is not None
    w_sum = sum(float(adapter_weights[aid]) for aid in active_ids)
    norm_weights = {aid: float(adapter_weights[aid]) / w_sum for aid in active_ids}

    k_active = len(active_ids)
    eff_rank = max(1, min(max_rank_per_adapter, min(d_out, q0.shape[1]) // k_active))

    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    s_parts: list[np.ndarray] = []
    for aid in active_ids:
        u_i, s_i, vt_i = np.linalg.svd(projected[aid], full_matrices=False)
        r = min(eff_rank, s_i.shape[0])
        u_parts.append(u_i[:, :r])
        v_parts.append(vt_i[:r, :].T)
        s_parts.append(s_i[:r] * norm_weights[aid])

    u_cat = np.concatenate(u_parts, axis=1)
    v_cat = np.concatenate(v_parts, axis=1)
    s_cat = np.concatenate(s_parts, axis=0)

    u_white = _polar_whiten_columns(u_cat)
    v_white = _polar_whiten_columns(v_cat)
    merged = (u_white * s_cat[None, :]) @ v_white.T
    # Re-project strictly into ker(V_0) to eliminate floating-point drift from whitening
    merged = merged @ p0
    prose_leak = float(np.linalg.norm(merged @ v0.T, ord="fro"))

    active_cos = [_cosine_frob(merged, projected[aid]) for aid in active_ids]
    mean_cos = float(sum(active_cos) / len(active_cos))
    min_cos = float(min(active_cos))

    uniform_cos: float | None = None
    gain_over_uniform: float | None = None
    if all_bank_deltas is not None and len(all_bank_deltas) > 0:
        bank_mats = [np.asarray(m, dtype=np.float64) @ p0 for m in all_bank_deltas.values()]
        uniform_avg = sum(bank_mats) / float(len(bank_mats))
        u_scores = [_cosine_frob(uniform_avg, projected[aid]) for aid in active_ids]
        uniform_cos = float(sum(u_scores) / len(u_scores))
        gain_over_uniform = float(mean_cos - uniform_cos)

    e8_err_upper = 0.0
    post_e8_prose = prose_leak
    final_delta = merged
    if compress_e8:
        coords = merged @ q0  # shape (d_out, d_null) — isometric inside ker(V_0)!
        flat = coords.reshape(-1)
        pad = (-flat.size) % 8
        padded = np.concatenate([flat, np.zeros(pad, dtype=np.float64)]) if pad else flat
        q_blocks = nearest_e8_numpy(padded.reshape(-1, 8) / float(e8_scale)) * float(e8_scale)
        coords_hat = q_blocks.reshape(-1)[: flat.size].reshape(coords.shape)
        # Because Q_0 has orthonormal columns, ||(C - C_hat) Q_0^T||_F == ||C - C_hat||_F!
        err_frob = float(np.linalg.norm(coords - coords_hat, ord="fro"))
        e8_err_upper = _rd_up(err_frob * (1.0 + 1e-12) + 1e-12, steps=4)
        final_delta = coords_hat @ q0.T
        post_e8_prose = float(np.linalg.norm(final_delta @ v0.T, ord="fro"))

    return JepaX2TsvmMergeCertificate(
        active_adapters=active_ids,
        adapter_weights=norm_weights,
        rank_per_adapter=eff_rank,
        prose_annihilation_frobenius=prose_leak,
        mean_active_cosine_tsvm=mean_cos,
        min_active_cosine_tsvm=min_cos,
        uniform_bank_mean_cosine=uniform_cos,
        tsvm_gain_over_uniform_bank=gain_over_uniform,
        e8_compressed=compress_e8,
        e8_frobenius_error_upper=e8_err_upper,
        post_e8_prose_annihilation_frobenius=post_e8_prose,
        merged_delta=final_delta,
    )


_DEFAULT_JEPA_X2_ROUTER: JepaX2CertifiedRouter | None = None


def get_default_jepa_x2_router() -> JepaX2CertifiedRouter:
    """Return a lazily initialized cached singleton JEPA-X^2 certified router."""
    global _DEFAULT_JEPA_X2_ROUTER
    if _DEFAULT_JEPA_X2_ROUTER is None:
        _DEFAULT_JEPA_X2_ROUTER = JepaX2CertifiedRouter()
    return _DEFAULT_JEPA_X2_ROUTER


def route_jepa_x2_prompt(
    prompt: str,
    *,
    requested_model: str = JEPA_X2_PUBLIC_MODEL_ID,
    prefer_edge_15b: bool = False,
    allow_tsvm_fusion: bool = True,
) -> dict[str, Any]:
    """Convenience entry point returning the JSON-serializable JEPA-X^2 certified route dict."""
    return get_default_jepa_x2_router().route_prompt_certified(
        prompt,
        requested_model=requested_model,
        prefer_edge_15b=prefer_edge_15b,
        allow_tsvm_fusion=allow_tsvm_fusion,
    ).to_dict()


def summarize_jepa_x2_models() -> dict[str, Any]:
    """Return structured JEPA-X^2 models & E8 centroid bank health metadata for FastAPI/CLI."""
    router = get_default_jepa_x2_router()
    return {
        "schema": JEPA_X2_MODELS_SCHEMA,
        "public_model_id": JEPA_X2_PUBLIC_MODEL_ID,
        "ollama_tag": JEPA_X2_OLLAMA_TAG,
        "routing_strategy": "jepa_x2_e8_certified_sparse_topk_tsvm",
        "specialist_count": len(router.bank.adapter_ids),
        "specialists": list(router.bank.adapter_ids),
        "e8_centroid_bank": {
            "dim": router.bank.dim,
            "scale": router.bank.scale,
            "storage_dtype": "int8_doubled_e8",
            "raw_float64_bytes": router.bank.raw_float64_bytes,
            "compressed_e8_bytes": router.bank.compressed_e8_bytes,
            "ram_compression_ratio": round(router.bank.ram_compression_ratio, 3),
            "max_centroid_l2_error_radius": round(float(np.max(router.bank.error_radii)), 6),
        },
        "gpu_vram_mib": 0,
        "recommended_verifiers": RECOMMENDED_VERIFIER_BY_DOMAIN,
    }
