# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unified Runtime Integration for JEPA-LeanLM + Paper v4.4.0 J1-J4 + Reine-Cortex Governors.

Connects Xavier's `JEPA-LeanLM` Option A/B prover stack (`jepa_leanlm_server.py`,
`lean4_kernel_cache_optimizer.py`, `lean4_corpus_jepa_pipeline.py`) with HiveMind's
latest merged runtime improvements:

1. **Built-in HiveMind Formal Theorem Bank (`load_builtin_hivemind_lean4_theorems`)**:
   Harvests zero-`sorry` theorems directly from HiveMind's own `lean4/HiveMindSpec.lean`
   so `JEPA-LeanLM` works immediately on any host without requiring T4 Disk-2 mounts.
2. **Paper v4.4.0 Section 15.4 J4 Semantic Alveole Router (`JepaAlveoleIntegrationRouter`)**:
   Wires :class:`hivemind.jepa.semantic_alveole_router.CompactPairedViewJepaRouter`
   (calibrated on CPU with OOD entropy guard and SHA-256 receipts) into HiveMind's
   OpenRouter tier mapping (`formal_lean4 -> bee-lean-prover`, `physics_sim -> bee-rusty-sundials`,
   `code_python / systems_rust -> coder`, etc.) and `JEPA-LeanLM` domain filtering.
3. **Latest Reine-Cortex NeuroController Governors (`evaluate_jepa_leanlm_governor_promotion`)**:
   Couples **PR #1088** (`effective_dof_bic_arm_selector.py`, BIC/MDL complexity-penalized
   variance-guarded arm selection) and **PR #1110** (`reine_hessian_ofc_js_vault_governor.py`,
   bounded Jensen-Shannon trust-region & 4-domain conjunctive guard across
   `D0_general_prose` .. `D3_computational_physics`) into a single deterministic,
   SHA-256-attested promotion gate for `JEPA-LeanLM` adapter candidates.
4. **Loopback-Hardened Option A / Option B Client (`JepaLeanLMClient`)**:
   Provides safe, SSRF-hardened loopback HTTP access to Option A (`127.0.0.1:8094`) and
   Option B (`127.0.0.1:11434`, `jepa-leanlm:latest` with mandatory `"raw": True`,
   `"num_gpu": 26`, `"num_ctx": 2048`, `"keep_alive": "2m"`, plus `release_vram()`).
"""

from __future__ import annotations

import hashlib
import ipaddress
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from hivemind.jepa.latent_jepa_wsp_critic import compute_payload_sha256
from hivemind.jepa.lean4_corpus_jepa_pipeline import _iter_lean_declarations
from hivemind.jepa.lean4_kernel_cache_optimizer import (
    audit_comparator_and_nanoda_safety,
)
from hivemind.jepa.semantic_alveole_router import (
    DEFAULT_ALVEOLE_DOMAINS,
    CompactPairedViewJepaRouter,
    SemanticAlveoleRouterConfig,
    SemanticRoutingReceipt,
    calibrate_router_temperature_from_prompts,
    fit_paired_view_jepa_router_from_prompts,
    verify_routing_receipt_provenance,
)
from hivemind.swarm.effective_dof_bic_arm_selector import (
    select_variance_guarded_champion,
)
from hivemind.swarm.reine_hessian_ofc_js_vault_governor import (
    PILOT18_CANONICAL_DOMAINS,
    DomainTelemetry,
    HessianOFCJSConfig,
    compute_js_divergence_norm,
    evaluate_multi_domain_guard,
)

JEPA_LEANLM_INTEGRATION_SCHEMA: str = "hivemind.jepa.jepa_leanlm_integration/1"
JEPA_LEANLM_PROMOTION_RECEIPT_OBJECT: str = "hivemind.jepa.jepa_leanlm_governor_promotion_receipt"
CHARTER_COST_POLICY: str = "0.00 EUR / 0.00 USD"

DEFAULT_OPTION_A_URL: str = "http://127.0.0.1:8094"
DEFAULT_OPTION_B_OLLAMA_URL: str = "http://127.0.0.1:11434"
DEFAULT_OPTION_B_MODEL: str = "jepa-leanlm:latest"
DEFAULT_OLLAMA_STOP_SEQUENCES: tuple[str, ...] = ("```", "\n\ntheorem ", "\n\nlemma ", "\n#")

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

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

# Compact deterministic seed corpus for fitting the CPU J4 SemanticAlveoleRouter across all 8 Alveoles.
_BUILTIN_ALVEOLE_SEED_PAIRS: tuple[tuple[str, str], ...] = (
    # formal_lean4
    (
        "Prove theorem tadpole_conservation in Lean 4 Mathlib using omega without sorry",
        "formal_lean4",
    ),
    (
        "Close the sorry obligation in Lean4 lemma sylvester_criterion_2x2 with nlinarith tactic",
        "formal_lean4",
    ),
    (
        "Verify Lean 4 formal proof axioms propext Classical.choice Quot.sound using nanoda comparator",
        "formal_lean4",
    ),
    (
        "Synthesize Mathlib tactic proof for theorem fermat_last_theorem Weierstrass curve in Lean 4",
        "formal_lean4",
    ),
    # physics_sim
    (
        "Integrate stiff Navier-Stokes vorticity and dyadic shell energy flux using SUNDIALS CVODE BDF",
        "physics_sim",
    ),
    (
        "Simulate symplectic Hamiltonian Kepler exoplanet transit timing and Kerr black hole geodesics",
        "physics_sim",
    ),
    (
        "Model Gross-Pitaevskii superfluid quantum vortex dynamics with Reynolds number conservation",
        "physics_sim",
    ),
    (
        "Analyze K3 fuzzy dark matter Swampland LVS Lagrangian stability and dual-scale cosmology",
        "physics_sim",
    ),
    # math_reasoning
    (
        "Compute eigenvalue spectrum, determinant, and Laplacian Fourier integral over compact manifold",
        "math_reasoning",
    ),
    (
        "Prove polynomial root bound and analytic number theory zeta zero criterion in calculus",
        "math_reasoning",
    ),
    (
        "Derive Kronecker-factored Riemannian metric and James-Stein shrinkage optimality inequality",
        "math_reasoning",
    ),
    (
        "Analyze Sobolev regularity exponent and completely monotone kernel topology",
        "math_reasoning",
    ),
    # systems_rust
    (
        "Implement zero-copy Rust Cargo crate with tokio async runtime and borrow checker lifetimes",
        "systems_rust",
    ),
    (
        "Port C SUNDIALS NVector solver to safe Rust using rayon parallelism and serde serialization",
        "systems_rust",
    ),
    (
        "Optimize rustc SIMD AVX2 numeric kernel crate with zero heap allocations",
        "systems_rust",
    ),
    (
        "Fix Rust lifetime elision and trait bound compiler error in embedded SUNDIALS crate",
        "systems_rust",
    ),
    # code_python
    (
        "Write a FastAPI endpoint in Python with pydantic models, asyncio, and pytest unit tests",
        "code_python",
    ),
    (
        "Implement PyTorch QLoRA NF4 quantization script with numpy and scipy linear algebra",
        "code_python",
    ),
    (
        "Debug pandas dataframe pipeline and Python decorator type annotations with ruff lint",
        "code_python",
    ),
    (
        "Build deterministic CPU benchmark harness in Python using dataclasses and pathlib",
        "code_python",
    ),
    # cyber_sec
    (
        "Audit SQL injection, XSS, and SSRF privilege escalation vulnerabilities with Ed25519 TLS",
        "cyber_sec",
    ),
    (
        "Scan CVE exploit payload, firewall egress rules, and trojan unicode malware indicators",
        "cyber_sec",
    ),
    (
        "Verify zero-trust cryptographic bearer token authentication and anti-spoofing guardrail",
        "cyber_sec",
    ),
    (
        "Harden loopback host binding against DNS rebinding and lateral movement attacks",
        "cyber_sec",
    ),
    # bio_med
    (
        "Analyze CRISPR Cas9 genome editing protein folding and mRNA enzyme kinetics",
        "bio_med",
    ),
    (
        "Evaluate clinical trial pharmacology efficacy and antibody DNA RNA sequence alignment",
        "bio_med",
    ),
    (
        "Model gene regulatory repressilator and biochemical metabolic pathway dynamics",
        "bio_med",
    ),
    (
        "Review PubMed biomedical evidence for molecular docking ligand receptor binding",
        "bio_med",
    ),
    # general_chat
    (
        "Hello, how are you doing today and what is the weather like this weekend",
        "general_chat",
    ),
    (
        "Bonjour, peux-tu resumer une recette simple de cuisine francaise pour le diner",
        "general_chat",
    ),
    (
        "Give me three casual travel tips for visiting a museum and coffee shop",
        "general_chat",
    ),
    (
        "Write a short friendly welcome note for a community volunteer meetup",
        "general_chat",
    ),
)

_BUILTIN_CALIBRATION_PAIRS: tuple[tuple[str, str], ...] = (
    ("Prove Lean 4 theorem with Mathlib omega tactic and zero sorry", "formal_lean4"),
    ("Simulate Navier-Stokes symplectic Hamiltonian fluid vorticity ODE", "physics_sim"),
    ("Compute Fourier Laplacian eigenvalue integral and polynomial determinant", "math_reasoning"),
    ("Write safe Rust Cargo crate with tokio and borrow checker lifetimes", "systems_rust"),
    ("Build Python FastAPI pydantic endpoint with PyTorch and pytest", "code_python"),
    ("Check CVE SQL injection XSS firewall and Ed25519 TLS security", "cyber_sec"),
    ("Examine CRISPR protein DNA RNA enzyme clinical trial pharmacology", "bio_med"),
    ("Hello friend, suggest a nice weekend recipe and casual greeting", "general_chat"),
)


def validate_loopback_http_url(
    url: str,
    *,
    allow_non_loopback: bool = False,
    label: str = "url",
) -> str:
    """Validate an HTTP(S) endpoint URL, enforcing loopback-only by default (anti-SSRF guard)."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"{label} must be a non-empty URL string")
    cleaned = url.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"{label} must use http or https scheme, got {parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"{label} must include a hostname")

    is_loopback = host == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False

    if not allow_non_loopback and not is_loopback:
        raise ValueError(
            f"{label} refused non-loopback host {host!r} (only 127.0.0.1 / localhost / ::1 permitted)"
        )
    if allow_non_loopback and not is_loopback and parsed.scheme != "https":
        raise ValueError(f"{label} non-loopback endpoints must use https://")
    return cleaned


def load_builtin_hivemind_lean4_theorems(
    spec_path: Path | None = None,
    *,
    max_theorems: int = 200,
) -> list[dict[str, str]]:
    """Extract verified zero-`sorry` Lean 4 theorems directly from HiveMind's own `lean4/HiveMindSpec.lean`.

    Returns canonical theorem dicts (`item_id`, `source`, `file_path`, `theorem_signature`,
    `proof_term`) so `JEPA-LeanLM` operates out-of-the-box on any machine even without Disk-2 mounts.
    """
    if isinstance(max_theorems, bool) or not isinstance(max_theorems, int) or max_theorems < 1:
        raise ValueError("max_theorems must be an integer >= 1")
    target = (
        Path(spec_path)
        if spec_path is not None
        else Path(__file__).resolve().parents[3] / "lean4" / "HiveMindSpec.lean"
    )
    if not target.is_file():
        return []
    text = target.read_text(encoding="utf-8", errors="ignore")
    declarations = _iter_lean_declarations(text)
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


@dataclass(frozen=True)
class JepaTierRoutingDecision:
    """Privacy-preserving J4 Semantic Alveole routing decision bound to OpenRouter & JEPA-LeanLM."""

    selected_alveole: str
    openrouter_tier: str | None
    jepa_domain_filter: str | None
    fallback_triggered: bool
    normalized_entropy: float
    top1_cosine: float
    receipt: SemanticRoutingReceipt

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": JEPA_LEANLM_INTEGRATION_SCHEMA,
            "selected_alveole": self.selected_alveole,
            "openrouter_tier": self.openrouter_tier,
            "jepa_domain_filter": self.jepa_domain_filter,
            "fallback_triggered": self.fallback_triggered,
            "normalized_entropy": round(self.normalized_entropy, 6),
            "top1_cosine": round(self.top1_cosine, 6),
            "receipt_verified": verify_routing_receipt_provenance(self.receipt),
            "receipt": self.receipt.to_dict(),
        }


class JepaAlveoleIntegrationRouter:
    """Frozen CPU J4 `CompactPairedViewJepaRouter` wired to HiveMind OpenRouter & JEPA-LeanLM."""

    def __init__(
        self,
        *,
        router: CompactPairedViewJepaRouter | None = None,
        config: SemanticAlveoleRouterConfig | None = None,
    ) -> None:
        if router is not None:
            self.router = router
            self.calibration_report: dict[str, Any] | None = None
        else:
            cfg = config if config is not None else SemanticAlveoleRouterConfig(
                feature_dim=256,
                temperature=0.18,
                max_normalized_entropy=0.88,
                min_cosine_similarity=0.18,
            )
            seed_prompts = [p for p, _ in _BUILTIN_ALVEOLE_SEED_PAIRS]
            seed_labels = [lbl for _, lbl in _BUILTIN_ALVEOLE_SEED_PAIRS]
            fitted = fit_paired_view_jepa_router_from_prompts(
                seed_prompts,
                seed_labels,
                alveole_names=DEFAULT_ALVEOLE_DOMAINS,
                config=cfg,
            )
            cal_prompts = [p for p, _ in _BUILTIN_CALIBRATION_PAIRS]
            cal_labels = [lbl for _, lbl in _BUILTIN_CALIBRATION_PAIRS]
            calibrated, report = calibrate_router_temperature_from_prompts(
                fitted,
                cal_prompts,
                cal_labels,
            )
            self.router = calibrated
            self.calibration_report = report.to_dict()

    def route(self, prompt: str) -> JepaTierRoutingDecision:
        """Route a prompt text deterministically on CPU with zero raw-prompt persistence."""
        receipt = self.router.route_prompt(prompt)
        selected = receipt.selected_alveole
        tier = ALVEOLE_TO_OPENROUTER_TIER.get(selected)
        domain_filter = ALVEOLE_TO_JEPA_DOMAIN_FILTER.get(selected)
        return JepaTierRoutingDecision(
            selected_alveole=selected,
            openrouter_tier=tier,
            jepa_domain_filter=domain_filter,
            fallback_triggered=receipt.fallback_triggered,
            normalized_entropy=receipt.normalized_entropy,
            top1_cosine=receipt.top1_cosine,
            receipt=receipt,
        )

    def health_summary(self) -> dict[str, Any]:
        return {
            "router_sha256": self.router.router_sha256,
            "jepa_spec_sha256": self.router.config.jepa_spec.spec_sha256(),
            "num_alveoles": self.router.num_alveoles,
            "alveole_names": list(self.router.alveole_names),
            "calibrated_temperature": round(self.router.config.temperature, 6),
            "prototype_isotropy": dict(self.router.prototype_isotropy),
            "is_frozen_cpu": self.router.is_frozen,
        }


def evaluate_jepa_leanlm_governor_promotion(
    *,
    arm_selection_metrics: Mapping[str, Mapping[str, Any]],
    base_domain_nll: Mapping[str, float],
    candidate_domain_nll: Mapping[str, float],
    base_domain_ece: Mapping[str, float] | None = None,
    candidate_domain_ece: Mapping[str, float] | None = None,
    base_routing_simplex: Sequence[float] | None = None,
    candidate_routing_simplex: Sequence[float] | None = None,
    js_budget: float = 0.05,
    max_d0_drift_pct: float = 1.0,
    ece_weight: float = 0.05,
    bootstrap_margin_z: float = 1.0,
) -> dict[str, Any]:
    """Adjudicate a JEPA-LeanLM adapter promotion via PR #1088 (BIC/MDL) + PR #1110 (JS Trust Region).

    Combines:
    1. **Effective-DOF BIC/MDL Variance-Guarded Champion Selection** (`effective_dof_bic_arm_selector`)
       to prevent high-DOF overfitting on small Lean 4 theorem banks.
    2. **4-Domain Conjunctive Hessian-OFC Jensen-Shannon Governor** (`reine_hessian_ofc_js_vault_governor`)
       across `PILOT18_CANONICAL_DOMAINS` (`D0_general_prose`, `D1_python_systems_code`,
       `D2_formal_math_lean4`, `D3_computational_physics`) ensuring `D0_general_prose` stays within
       `max_d0_drift_pct` while `D2_formal_math_lean4` strictly improves.
    3. **Bounded Jensen-Shannon Trust-Region Damping** (`compute_js_divergence_norm`) on routing
       probability distributions (`base_routing_simplex` vs `candidate_routing_simplex`).
    """
    bic_result = select_variance_guarded_champion(
        arm_selection_metrics,
        ece_weight=ece_weight,
        general_guard_rel=max_d0_drift_pct / 100.0,
        bootstrap_margin_z=bootstrap_margin_z,
    )

    domains = PILOT18_CANONICAL_DOMAINS
    base_ece_map = base_domain_ece or {}
    cand_ece_map = candidate_domain_ece or {}
    base_telemetry: list[DomainTelemetry] = []
    cand_telemetry: list[DomainTelemetry] = []
    for dom in domains:
        if dom not in base_domain_nll or dom not in candidate_domain_nll:
            raise ValueError(f"Missing canonical domain {dom!r} in base_domain_nll / candidate_domain_nll")
        base_telemetry.append(
            DomainTelemetry(
                domain_id=dom,
                nll=float(base_domain_nll[dom]),
                ece=float(base_ece_map.get(dom, 0.02)),
            )
        )
        cand_telemetry.append(
            DomainTelemetry(
                domain_id=dom,
                nll=float(candidate_domain_nll[dom]),
                ece=float(cand_ece_map.get(dom, 0.02)),
            )
        )

    js_cfg = HessianOFCJSConfig(
        num_domains=len(domains),
        js_budget=js_budget,
        max_d0_drift_pct=max_d0_drift_pct,
        margin_nll=0.0,
    )
    multi_domain_decision = evaluate_multi_domain_guard(
        base_telemetry,
        cand_telemetry,
        js_cfg,
    )

    p_base = list(base_routing_simplex) if base_routing_simplex is not None else [0.25, 0.25, 0.25, 0.25]
    p_cand = list(candidate_routing_simplex) if candidate_routing_simplex is not None else [0.25, 0.25, 0.25, 0.25]
    js_norm = compute_js_divergence_norm(p_base, p_cand, js_budget=js_budget)

    lean4_nll_delta = float(candidate_domain_nll["D2_formal_math_lean4"]) - float(
        base_domain_nll["D2_formal_math_lean4"]
    )
    bic_selected = bic_result.get("selected_arm")
    promoted = bool(
        bic_selected is not None
        and multi_domain_decision.guard_ok
        and js_norm.within_budget
        and lean4_nll_delta < 0.0
    )

    core: dict[str, Any] = {
        "object": JEPA_LEANLM_PROMOTION_RECEIPT_OBJECT,
        "schema": JEPA_LEANLM_INTEGRATION_SCHEMA,
        "financial_promise": CHARTER_COST_POLICY,
        "promoted": promoted,
        "selected_arm": bic_selected,
        "selected_arm_kind": bic_result.get("selected_arm_kind"),
        "bic_status": bic_result.get("status"),
        "bic_effective_dof": bic_result.get("effective_dof"),
        "bic_penalized_objective": bic_result.get("bic_penalized_objective"),
        "multi_domain_guard_ok": bool(multi_domain_decision.guard_ok),
        "multi_domain_d0_drift_pct": round(float(multi_domain_decision.d0_drift_pct), 6),
        "multi_domain_pareto_pass": bool(multi_domain_decision.pareto_pass),
        "lean4_domain_nll_delta": round(lean4_nll_delta, 6),
        "js_divergence": round(float(js_norm.js_divergence), 8),
        "js_trust_region_alpha": round(float(js_norm.alpha), 6),
        "js_within_budget": bool(js_norm.within_budget),
        "anse_energy": float(
            bic_result.get("anse_energy", 0.0) if promoted else multi_domain_decision.anse_energy
        ),
    }
    return {**core, "receipt_sha256": compute_payload_sha256(core)}


def verify_jepa_leanlm_integration_receipt(receipt: Mapping[str, Any]) -> bool:
    """Verify canonical SHA-256 provenance and consistency of a JEPA-LeanLM governor promotion receipt."""
    if not isinstance(receipt, Mapping):
        return False
    if receipt.get("object") != JEPA_LEANLM_PROMOTION_RECEIPT_OBJECT:
        return False
    if receipt.get("schema") != JEPA_LEANLM_INTEGRATION_SCHEMA:
        return False
    digest = receipt.get("receipt_sha256")
    if not isinstance(digest, str) or not _SHA256_HEX_RE.match(digest):
        return False
    core = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    try:
        if compute_payload_sha256(core) != digest:
            return False
    except (TypeError, ValueError):
        return False
    if bool(receipt.get("promoted")):
        if receipt.get("selected_arm") is None:
            return False
        if not bool(receipt.get("multi_domain_guard_ok")) or not bool(receipt.get("js_within_budget")):
            return False
        if float(receipt.get("lean4_domain_nll_delta", 0.0)) >= 0.0:
            return False
    return True


@dataclass(frozen=True)
class JepaLeanLMClientConfig:
    """Validated loopback-first configuration for Option A (`8094`) and Option B (`11434`) endpoints."""

    option_a_url: str = DEFAULT_OPTION_A_URL
    ollama_url: str = DEFAULT_OPTION_B_OLLAMA_URL
    ollama_model: str = DEFAULT_OPTION_B_MODEL
    timeout_s: float = 45.0
    num_gpu: int = 26
    num_ctx: int = 2048
    num_predict: int = 96
    temperature: float = 0.05
    keep_alive: str = "2m"
    allow_non_loopback: bool = False

    def __post_init__(self) -> None:
        a_url = validate_loopback_http_url(
            self.option_a_url,
            allow_non_loopback=self.allow_non_loopback,
            label="option_a_url",
        )
        o_url = validate_loopback_http_url(
            self.ollama_url,
            allow_non_loopback=self.allow_non_loopback,
            label="ollama_url",
        )
        object.__setattr__(self, "option_a_url", a_url)
        object.__setattr__(self, "ollama_url", o_url)
        if not isinstance(self.ollama_model, str) or not self.ollama_model.strip():
            raise ValueError("ollama_model must be a non-empty string")
        if isinstance(self.timeout_s, bool) or not isinstance(self.timeout_s, (int, float)) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if isinstance(self.num_gpu, bool) or not isinstance(self.num_gpu, int) or self.num_gpu < 0:
            raise ValueError("num_gpu must be an integer >= 0")
        if isinstance(self.num_ctx, bool) or not isinstance(self.num_ctx, int) or self.num_ctx < 128:
            raise ValueError("num_ctx must be an integer >= 128")
        if isinstance(self.num_predict, bool) or not isinstance(self.num_predict, int) or self.num_predict < 1:
            raise ValueError("num_predict must be an integer >= 1")


class JepaLeanLMClient:
    """Loopback-hardened HTTP client for JEPA-LeanLM Option A (`:8094`) and Option B Ollama (`:11434`)."""

    def __init__(
        self,
        config: JepaLeanLMClientConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config if config is not None else JepaLeanLMClientConfig()
        self._transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(timeout=self.config.timeout_s, transport=self._transport)

    def health(self) -> dict[str, Any]:
        with self._client() as client:
            resp = client.get(f"{self.config.option_a_url}/health")
            resp.raise_for_status()
            return dict(resp.json())

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        domain_filter: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "top_k": int(top_k)}
        if domain_filter is not None:
            payload["domain_filter"] = domain_filter
        with self._client() as client:
            resp = client.post(f"{self.config.option_a_url}/v1/jepa/retrieve", json=payload)
            resp.raise_for_status()
            return dict(resp.json())

    def prove(
        self,
        theorem_or_prompt: str,
        *,
        domain_filter: str | None = None,
        top_k: int = 3,
        use_ollama: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": theorem_or_prompt,
            "target_signature": theorem_or_prompt,
            "top_k": int(top_k),
            "use_ollama": bool(use_ollama),
        }
        if domain_filter is not None:
            payload["domain_filter"] = domain_filter
        with self._client() as client:
            resp = client.post(f"{self.config.option_a_url}/v1/jepa/prove", json=payload)
            resp.raise_for_status()
            return dict(resp.json())

    def audit(self, *, challenge_signature: str, solution_code: str) -> dict[str, Any]:
        with self._client() as client:
            resp = client.post(
                f"{self.config.option_a_url}/v1/jepa/audit",
                json={
                    "challenge_signature": challenge_signature,
                    "solution_code": solution_code,
                },
            )
            resp.raise_for_status()
            return dict(resp.json())

    def complete_tactics_ollama_raw(
        self,
        target_signature: str,
        *,
        premise_context: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Call Option B Ollama `/api/generate` in strict `raw=True` tactic-completion mode and audit result."""
        sig = target_signature.strip()
        if ":=" in sig:
            sig = sig.split(":=", 1)[0].strip()
        header_comments = "\n".join(f"-- [{idx + 1}] {p.strip()}" for idx, p in enumerate(premise_context[:3]) if p.strip())
        prompt_parts = [
            "Complete the following Lean 4 proof using only valid Lean 4 tactics (no sorry, no admit).",
        ]
        if header_comments:
            prompt_parts.append(header_comments)
        prompt_parts.append(f"```lean4\nimport Mathlib\n\n{sig} := by\n  ")
        prompt = "\n\n".join(prompt_parts)

        req_body = {
            "model": self.config.ollama_model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": {
                "temperature": self.config.temperature,
                "num_ctx": self.config.num_ctx,
                "num_gpu": self.config.num_gpu,
                "num_predict": self.config.num_predict,
                "stop": list(DEFAULT_OLLAMA_STOP_SEQUENCES),
            },
        }
        with self._client() as client:
            resp = client.post(f"{self.config.ollama_url}/api/generate", json=req_body)
            resp.raise_for_status()
            data = dict(resp.json())

        raw_tactics = str(data.get("response", "")).strip()
        if "```" in raw_tactics:
            raw_tactics = raw_tactics.split("```", 1)[0].strip()
        if raw_tactics.startswith(":="):
            proof_term = raw_tactics
        elif raw_tactics.startswith("by"):
            proof_term = f":= {raw_tactics}"
        elif raw_tactics:
            proof_term = f":= by\n  {raw_tactics}"
        else:
            proof_term = ":= by sorry"

        full_code = f"import Mathlib\n\n{sig} {proof_term}\n"
        audit = audit_comparator_and_nanoda_safety(
            challenge_signature=sig,
            solution_code=full_code,
        )
        return {
            "model": self.config.ollama_model,
            "raw_mode": True,
            "target_signature": sig,
            "raw_tactics": raw_tactics,
            "full_lean4_module": full_code,
            "triaxial_epistemic_audit": audit,
        }

    def release_vram(self) -> dict[str, Any]:
        """Request immediate Ollama VRAM eviction (`keep_alive: 0`) to preserve GPU headroom."""
        with self._client() as client:
            resp = client.post(
                f"{self.config.ollama_url}/api/generate",
                json={"model": self.config.ollama_model, "keep_alive": 0},
            )
            resp.raise_for_status()
            return {"status": "vram_released", "model": self.config.ollama_model}


def jepa_leanlm_bee_descriptor(
    *,
    total_indexed_theorems: int = 0,
    counts_by_source: Mapping[str, int] | None = None,
    live_on_swarm: bool = False,
    semantic_router_health: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Public Bring-Your-Own-Bee (BYOB) descriptor for `hivemind/jepa-leanlm` on the OpenRouter gateway."""
    return {
        "object": "hivemind.jepa_leanlm_bee",
        "schema": JEPA_LEANLM_INTEGRATION_SCHEMA,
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
    "DEFAULT_OLLAMA_STOP_SEQUENCES",
    "DEFAULT_OPTION_A_URL",
    "DEFAULT_OPTION_B_MODEL",
    "DEFAULT_OPTION_B_OLLAMA_URL",
    "JEPA_LEANLM_INTEGRATION_SCHEMA",
    "JEPA_LEANLM_PROMOTION_RECEIPT_OBJECT",
    "JepaAlveoleIntegrationRouter",
    "JepaLeanLMClient",
    "JepaLeanLMClientConfig",
    "JepaTierRoutingDecision",
    "evaluate_jepa_leanlm_governor_promotion",
    "jepa_leanlm_bee_descriptor",
    "load_builtin_hivemind_lean4_theorems",
    "validate_loopback_http_url",
    "verify_jepa_leanlm_integration_receipt",
]
