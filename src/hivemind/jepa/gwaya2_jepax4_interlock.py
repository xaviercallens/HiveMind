# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Interlocked next-generation architecture for GWAYA^2 and JEPA-X^4.

Unifies all audited hypotheses and verified foundations into a single fail-closed
interlock while preserving strict verification-first epistemic honesty:
  - JEPA-X^4 is a representation core + compact calibrated 11-specialist router
    (JX-H4) + latent critic; it NEVER generates code alone.
  - GWAYA^2 supplies the fail-closed deterministic verification gate (untouched
    vendored AST auditor + read-only HiveMind comment-marker wrapper + sandbox +
    Math PoT + Lean 4.33) and E16-grounded inference budget allocation (diverse
    initial k-sampling replacing wasted round-1..3 repair loops, plus
    uncertainty/AST-gated escalation).
  - Looped fixed-point backbone (Huginn sandwich + learned depth prior +
    OrthoInj + real terminal KV sharing, E7b / Lean 4 Season 36 Theorems
    169-175) and oracle-verified good views (E17 / arXiv:2610.39302) stay
    strictly behind fail-closed convergence gates until their pre-registered
    GPU receipts report ``MET``.
  - Domain-aware OrthoInj guard disables prelude injection on math/formal routes
    (``lean4``, ``physics``) per Part I (arXiv:2610.23036) where prelude
    injection improved code (+5.49 HumanEval+) but hurt math (-3.60 MATH500).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from hivemind.jepa.gwaya_jepa_x2_bridge import (
    T4_MIN_FREE_VRAM_MIB,
    evaluate_gwaya_stage0_gate,
    run_gwaya_ast_audit,
    select_gwaya_jepa_x2_plan,
)
from hivemind.jepa.jepa_x_specialist_router import (
    JEPA_X_SPECIALIST_REGISTRY,
    route_jepa_x_prompt,
)

GWAYA2_VERSION = "2.0.0-alpha.1"
JEPA_X4_VERSION = "4.0.0-alpha.1"
INTERLOCK_SCHEMA = "hivemind.gwaya2_jepax4_interlock.v1"
EXPECTED_SPECIALIST_COUNT = 11

# Domains where Part I (arXiv:2610.23036) showed prelude input injection can hurt
# mathematical/symbolic computation (MATH500 -3.60, GSM8K -2.51).
MATH_INJECTION_GUARD_DOMAINS: frozenset[str] = frozenset({"lean4", "physics", "math"})

# Read-only HiveMind comment-marker pattern layered ABOVE untouched
# third_party/gwaya/ast_audit.py (closes the py_todo_marker gap found on CPU).
_COMMENT_MARKER_RE = re.compile(r"(?im)(?:#|//|--)\s*(?:TODO|FIXME|XXX|HACK)\b")


class EpistemicGateStatus(str, Enum):
    """Honest verification status for every hypothesis in GWAYA^2 x JEPA-X^4."""

    VERIFIED_CPU = "VERIFIED_CPU"
    VERIFIED_LEAN4 = "VERIFIED_LEAN4"
    PREREGISTERED_PENDING_GPU = "PREREGISTERED_PENDING_GPU"
    DEFERRED_UNVERIFIED = "DEFERRED_UNVERIFIED"


@dataclass(frozen=True)
class InterlockHypothesisSpec:
    """Single audited hypothesis or pillar participating in GWAYA^2 x JEPA-X^4."""

    hypothesis_id: str
    subsystem: str  # "GWAYA2" | "JEPA-X4" | "INTERLOCK"
    title: str
    status: EpistemicGateStatus
    source_reference: str
    required_gate: str
    lean4_anchor: str | None = None
    honest_caveat: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["status"] = self.status.value
        return out


INTERLOCK_HYPOTHESIS_CATALOG: tuple[InterlockHypothesisSpec, ...] = (
    InterlockHypothesisSpec(
        hypothesis_id="E17_JX_H1",
        subsystem="JEPA-X4",
        title="Oracle-verified good views + weighted positive graph (Quantum first)",
        status=EpistemicGateStatus.PREREGISTERED_PENDING_GPU,
        source_reference="arXiv:2610.39302; PR #1207 (docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md)",
        required_gate="G0 spectral gap delta>=0.05; G1 A-B>=+0.10; G2 A-C>=+0.05; G3 RankMe; G4 3-seed sign",
        lean4_anchor=None,
        honest_caveat="Alignment is not generation; theorem assumes finite world and conditionally independent views.",
    ),
    InterlockHypothesisSpec(
        hypothesis_id="E7B_JX_H3",
        subsystem="JEPA-X4",
        title="Huginn looped backbone + learned depth prior + OrthoInj + real terminal KV sharing",
        status=EpistemicGateStatus.PREREGISTERED_PENDING_GPU,
        source_reference="arXiv:2610.23036 & arXiv:2610.06833; PR #1213 (HiveMind #66)",
        required_gate="G0 real cached KV decode; G1 learned prior beats fixed depth; G2 beats Untied-4; G3 >=2.5x KV VRAM cut",
        lean4_anchor="HiveMindSpec.Season36_LoopedFixedPointAndOrthoInjMath (Theorems 169-175)",
        honest_caveat="LoopedExpertBackbone currently runs without a KV cache; sequential latency per token grows with depth.",
    ),
    InterlockHypothesisSpec(
        hypothesis_id="ORTHO_INJ_KER_V0",
        subsystem="INTERLOCK",
        title="Geometric compatibility of OrthoInj with ker(V_0) / P_0 = I - V_0^T V_0",
        status=EpistemicGateStatus.VERIFIED_LEAN4,
        source_reference="PR #1213 (HiveMindSpec.lean Theorem 172)",
        required_gate="dot(e, v0) = 0 preserves ker(v0) under OrthoInj; runtime projection verified on CPU",
        lean4_anchor="HiveMindSpec.Season36_LoopedFixedPointAndOrthoInjMath.ortho_inj_ker_v0_exact_compatibility",
        honest_caveat="Exact algebra proved in Lean 4; finite-precision fp16/bf16 drift still checked empirically in E7b.",
    ),
    InterlockHypothesisSpec(
        hypothesis_id="JX_H4",
        subsystem="JEPA-X4",
        title="Compact calibrated 11-specialist routing head (CPU, < 2 ms/query)",
        status=EpistemicGateStatus.VERIFIED_CPU,
        source_reference="PR #1215 (E_AUTORESEARCH_JXH4_CPU_SCREEN_2026-12-20.json)",
        required_gate="dev1 + dev2 + SingleShotHiddenVault MET with 0% OOD false-route rate and len(registry)==11",
        lean4_anchor="HiveMindSpec.Season35_AutoOpenWeightAndWeightSpaceProgramming.single_shot_vault_lock_blocks_second_eval",
        honest_caveat="Curated 192-prompt CPU benchmark; live --cascade-log traffic calibration required before global default.",
    ),
    InterlockHypothesisSpec(
        hypothesis_id="GW_H1_H2",
        subsystem="GWAYA2",
        title="Cut wasted repair rounds (E16: 1/115 wins) -> diverse k-sampling + calibrated escalation ladder",
        status=EpistemicGateStatus.PREREGISTERED_PENDING_GPU,
        source_reference="E16_gwaya_lite_t4_report.json; PR #1215 (E_AUTORESEARCH_GWH12_CPU_ANALYSIS_2026-12-20.json)",
        required_gate="Live T4 screen (--owner-t4-go, >=4,300 MiB free VRAM) + hidden false-VERIFIED <= E16 baseline",
        lean4_anchor=None,
        honest_caveat="612.6 s saved is a CPU projection from E16 timings (projection_only=True); live T4 Pass@1 pending.",
    ),
    InterlockHypothesisSpec(
        hypothesis_id="GW_H4_WRAPPER",
        subsystem="GWAYA2",
        title="Read-only HiveMind comment-marker wrapper over untouched vendored ast_audit.py",
        status=EpistemicGateStatus.VERIFIED_CPU,
        source_reference="PR #1215 (6/6 hostile cases blocked vs 5/6 raw vendored AST)",
        required_gate="100% block rate on frozen hostile suite; third_party/gwaya/ast_audit.py byte-identical to v3.13.1",
        lean4_anchor=None,
        honest_caveat="Catches TODO/FIXME/XXX/HACK comments stripped by Python AST; does not replace runtime sandbox tests.",
    ),
    InterlockHypothesisSpec(
        hypothesis_id="JX_H2_ORTHO_Q",
        subsystem="JEPA-X4",
        title="Cross-specialist orthogonal rotation Q in O(k) for shared latent routing/critique",
        status=EpistemicGateStatus.DEFERRED_UNVERIFIED,
        source_reference="arXiv:2610.39302 Theorem 1; PR #1207 Phase X3-3/X3-4",
        required_gate="Blocked until E17=MET and N>=48 deduplicated benchmarks exist for Quantum and Security",
        lean4_anchor=None,
        honest_caveat="For routing and latent critique only, not weight fusion; current domain banks (114-131 items) are too small.",
    ),
    InterlockHypothesisSpec(
        hypothesis_id="GW_H3_RL_ROLLOUT",
        subsystem="GWAYA2",
        title="Rollout-state RL gradients (~2x scoring+backward vs full BPTT) on looped coder backbone",
        status=EpistemicGateStatus.DEFERRED_UNVERIFIED,
        source_reference="arXiv:2610.06833 §3.1; GWAYA #20; Lean 4 Theorem 175 Amdahl bound",
        required_gate="Blocked until E7b=MET and a real looped coder backbone exists; E15 RFT on 1.5B was inconclusive",
        lean4_anchor="HiveMindSpec.Season36_LoopedFixedPointAndOrthoInjMath.truncated_bptt_and_rl_rollout_amdahl_bound",
        honest_caveat="Speedup applies to scoring+backward only; Theorem 175 proves end-to-end RL is strictly < 2x when G > 0.",
    ),
    InterlockHypothesisSpec(
        hypothesis_id="DISTILLED_PREFILL_179X",
        subsystem="GWAYA2",
        title="Distilled non-recurrent prefill student (up to 1.79x faster on 8K prompts)",
        status=EpistemicGateStatus.DEFERRED_UNVERIFIED,
        source_reference="arXiv:2610.06833 §5.5",
        required_gate="Deferred: trades -1.0 to -4.5 downstream points and costs 25% of teacher pretraining tokens",
        lean4_anchor=None,
        honest_caveat="Accuracy drop grows with model scale; unsuitable for fail-closed GWAYA^2 default serving.",
    ),
    InterlockHypothesisSpec(
        hypothesis_id="POLARQUANT_TERMINAL_KV",
        subsystem="INTERLOCK",
        title="Terminal KV sharing stacked on PolarQuant 3-bit (runux-ai-runtime #14) & TPU 14B (xavuntu #1)",
        status=EpistemicGateStatus.DEFERRED_UNVERIFIED,
        source_reference="runux-ai-runtime #14; xavuntu-AIRustLinux #1",
        required_gate="Strictly downstream of E7b=MET on T4 / RTX 2070",
        lean4_anchor=None,
        honest_caveat="Unverified integer-attention contraction under 3-bit quantization.",
    ),
)


@dataclass(frozen=True)
class ConvergenceGateInput:
    """Measured upstream verdicts required before unlocking full GWAYA^2 x JEPA-X^4 convergence."""

    e17_good_views_status: str = "NOT_RUN"
    e7b_looped_kv_status: str = "NOT_RUN"
    gw_h1_h2_t4_status: str = "NOT_RUN"
    jx_h4_cpu_status: str = "MET"
    hostile_ast_block_rate: float = 1.0
    vram_free_mib: int = 10_500
    min_free_vram_mib: int = T4_MIN_FREE_VRAM_MIB


@dataclass(frozen=True)
class ConvergenceGateDecision:
    """Fail-closed interlock mode decision."""

    interlock_mode: str  # "STAGE0_SAFE_INTERLOCK" | "STAGE1_FULL_CONVERGENCE"
    full_convergence_unlocked: bool
    specialist_registry_count: int
    blocking_gates: tuple[str, ...]
    active_capabilities: tuple[str, ...]
    locked_capabilities: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assert_interlock_registry_invariant() -> int:
    """Enforce the 11-specialist registry invariant across GWAYA^2 x JEPA-X^4."""
    count = len(JEPA_X_SPECIALIST_REGISTRY)
    if count != EXPECTED_SPECIALIST_COUNT:
        raise RuntimeError(
            f"JEPA_X_SPECIALIST_REGISTRY invariant violated: expected {EXPECTED_SPECIALIST_COUNT}, got {count}"
        )
    return count


def evaluate_jepax4_convergence_gate(gate_input: ConvergenceGateInput) -> ConvergenceGateDecision:
    """Fail-closed gate controlling progression from Stage-0 safe interlock to full JEPA-X^4 convergence."""
    spec_count = assert_interlock_registry_invariant()
    blocking: list[str] = []

    if gate_input.e17_good_views_status != "MET":
        blocking.append(f"E17_good_views={gate_input.e17_good_views_status} (requires MET)")
    if gate_input.e7b_looped_kv_status != "MET":
        blocking.append(f"E7b_looped_terminal_kv={gate_input.e7b_looped_kv_status} (requires MET)")
    if gate_input.gw_h1_h2_t4_status != "MET":
        blocking.append(f"GW_H1_H2_T4={gate_input.gw_h1_h2_t4_status} (requires MET)")
    if gate_input.jx_h4_cpu_status != "MET":
        blocking.append(f"JX_H4_CPU={gate_input.jx_h4_cpu_status} (requires MET)")
    if gate_input.hostile_ast_block_rate < 1.0 - 1e-12:
        blocking.append(f"hostile_ast_block_rate={gate_input.hostile_ast_block_rate:.4f} (< 1.0)")
    if gate_input.vram_free_mib < gate_input.min_free_vram_mib:
        blocking.append(
            f"vram_free_mib={gate_input.vram_free_mib} (< {gate_input.min_free_vram_mib} AGENTS.md floor)"
        )

    unlocked = len(blocking) == 0
    active = (
        "11_specialist_ker_v0_router",
        "gwaya2_vendored_ast_plus_readonly_comment_wrapper",
        "gwaya2_e16_diverse_k_sampling_budget",
        "part1_math_domain_ortho_inj_guard",
        "vram_4300mib_headroom_enforcer",
        "single_shot_hidden_vault_discipline",
    )
    if unlocked:
        active = active + (
            "jepax4_good_view_latent_critic",
            "jepax4_looped_backbone_terminal_kv_sharing",
            "gwaya2_live_calibrated_escalation_ladder",
        )
        locked: tuple[str, ...] = (
            "distilled_prefill_student_deferred",
            "rollout_state_rl_gradients_deferred",
            "polarquant_3bit_terminal_kv_downstream",
        )
    else:
        locked = (
            "jepax4_good_view_latent_critic",
            "jepax4_looped_backbone_terminal_kv_sharing",
            "gwaya2_live_calibrated_escalation_ladder",
            "distilled_prefill_student_deferred",
            "rollout_state_rl_gradients_deferred",
            "polarquant_3bit_terminal_kv_downstream",
        )

    return ConvergenceGateDecision(
        interlock_mode="STAGE1_FULL_CONVERGENCE" if unlocked else "STAGE0_SAFE_INTERLOCK",
        full_convergence_unlocked=unlocked,
        specialist_registry_count=spec_count,
        blocking_gates=tuple(blocking),
        active_capabilities=active,
        locked_capabilities=locked,
    )


def verify_ortho_inj_ker_v0_leakage(
    state_h: Sequence[float],
    prelude_e: Sequence[float],
    preserved_v0: Sequence[float],
    *,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Numerically verify Lean 4 Season 36 Theorem 171 & Theorem 172 on real vectors.

    Computes cleared-denominator orthogonal carryover ``c = ||e||^2 * h - <h, e> * e``
    and verifies:
      1. Exact collinearity removal ``<c, e> == 0``;
      2. Exact ker(v0) leakage identity ``<c, v0> == ||e||^2 * <h, v0> - <h, e> * <e, v0>``;
      3. Invariance inside ``ker(v0)`` whenever both ``|<h, v0>| <= tol`` and ``|<e, v0>| <= tol``.
    """
    h = np.asarray(state_h, dtype=np.float64)
    e = np.asarray(prelude_e, dtype=np.float64)
    v0 = np.asarray(preserved_v0, dtype=np.float64)
    if h.ndim != 1 or e.ndim != 1 or v0.ndim != 1 or not (h.shape == e.shape == v0.shape):
        raise ValueError("state_h, prelude_e, and preserved_v0 must be 1-D vectors of equal length")
    if h.size == 0:
        raise ValueError("Vectors must be non-empty")
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(e)) and np.all(np.isfinite(v0))):
        raise ValueError("Vectors must contain finite values only")

    e_norm_sq = float(np.dot(e, e))
    dot_he = float(np.dot(h, e))
    dot_hv0 = float(np.dot(h, v0))
    dot_ev0 = float(np.dot(e, v0))

    carry = e_norm_sq * h - dot_he * e
    dot_ce = float(np.dot(carry, e))
    dot_cv0 = float(np.dot(carry, v0))
    expected_leak = e_norm_sq * dot_hv0 - dot_he * dot_ev0
    identity_err = abs(dot_cv0 - expected_leak)
    in_ker_v0_inputs = (abs(dot_hv0) <= tol) and (abs(dot_ev0) <= tol)
    ker_v0_preserved = (not in_ker_v0_inputs) or (abs(dot_cv0) <= tol * max(1.0, e_norm_sq))

    return {
        "dim": int(h.size),
        "dot_carry_e": dot_ce,
        "ortho_inj_exact": abs(dot_ce) <= tol * max(1.0, e_norm_sq * float(np.linalg.norm(h))),
        "dot_carry_v0": dot_cv0,
        "expected_leakage_thm172": expected_leak,
        "thm172_identity_error": identity_err,
        "thm172_identity_holds": identity_err <= tol * max(1.0, abs(expected_leak) + e_norm_sq),
        "inputs_in_ker_v0": in_ker_v0_inputs,
        "ker_v0_preserved": ker_v0_preserved,
    }


@dataclass(frozen=True)
class Gwaya2JepaX4Plan:
    """Interlocked execution plan pairing JEPA-X^4 routing with GWAYA^2 fail-closed controls."""

    schema: str
    gwaya2_version: str
    jepa_x4_version: str
    interlock_mode: str
    primary_adapter_id: str
    domain: str
    routing_mode: str
    selected_tier_id: str
    selected_ollama_tag: str
    est_vram_mib_4096: int
    vram_headroom_after_load_mib: int
    k_initial_diverse_samples: int
    max_repair_rounds: int
    ast_prefilter_with_readonly_wrapper: bool
    enable_prelude_ortho_inj: bool
    prelude_ortho_inj_reason: str
    use_looped_terminal_kv: bool
    use_good_view_latent_critic: bool
    escalate_on_ast_or_visible_fail: bool
    escalation_ladder_order: tuple[str, ...]
    false_verified_rate_ceiling: float
    blocking_gates: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_gwaya2_jepax4_interlock(
    prompt: str,
    *,
    vram_free_mib: int = 10_500,
    min_reserve_vram_mib: int = T4_MIN_FREE_VRAM_MIB,
    prefer_edge_15b: bool = False,
    gate_input: ConvergenceGateInput | None = None,
) -> Gwaya2JepaX4Plan:
    """Build a VRAM-safe, domain-aware GWAYA^2 x JEPA-X^4 execution plan."""
    assert_interlock_registry_invariant()
    g_in = gate_input or ConvergenceGateInput(
        vram_free_mib=vram_free_mib,
        min_free_vram_mib=min_reserve_vram_mib,
    )
    gate_decision = evaluate_jepax4_convergence_gate(g_in)

    route = route_jepa_x_prompt(prompt, prefer_edge_15b=prefer_edge_15b)
    base_plan = select_gwaya_jepa_x2_plan(
        prompt,
        vram_free_mib=vram_free_mib,
        min_reserve_vram_mib=min_reserve_vram_mib,
        prefer_edge_15b=prefer_edge_15b,
        max_repair_rounds=1,
    )

    domain = base_plan.domain
    tier_id = base_plan.selected_tier_id

    # E16-grounded GWAYA^2 budget allocation: cut wasted repair rounds on 1.5b/7b (0% rescue)
    # and invest in diverse initial sampling + AST wrapper pre-filter.
    if tier_id == "gwaya-lite-1.5b":
        k_samples, max_repairs, fp_cap = 4, 0, 0.075
        ladder = ("gwaya-lite-1.5b", "gwaya-lite-3b", "gwaya-lite-7b")
    elif tier_id == "gwaya-lite-3b":
        k_samples, max_repairs, fp_cap = 3, 1, 0.075
        ladder = ("gwaya-lite-3b", "gwaya-lite-7b")
    else:
        k_samples, max_repairs, fp_cap = 2, 0, 0.055
        ladder = (tier_id,)

    # Part I (arXiv:2610.23036) domain-aware OrthoInj toggle: OFF on math/formal routes
    if domain in MATH_INJECTION_GUARD_DOMAINS:
        enable_ortho_inj = False
        ortho_reason = (
            f"Disabled on domain='{domain}' per Part I (arXiv:2610.23036: prelude injection "
            "dropped MATH500 -3.60 / GSM8K -2.51)."
        )
    elif gate_decision.full_convergence_unlocked:
        enable_ortho_inj = True
        ortho_reason = f"Enabled on code/context domain='{domain}' after E7b=MET convergence unlock."
    else:
        enable_ortho_inj = False
        ortho_reason = (
            f"Deferred on domain='{domain}' until E7b=MET (Stage-0 safe interlock active)."
        )

    return Gwaya2JepaX4Plan(
        schema=INTERLOCK_SCHEMA,
        gwaya2_version=GWAYA2_VERSION,
        jepa_x4_version=JEPA_X4_VERSION,
        interlock_mode=gate_decision.interlock_mode,
        primary_adapter_id=route.primary_adapter_id,
        domain=domain,
        routing_mode=route.mode,
        selected_tier_id=tier_id,
        selected_ollama_tag=base_plan.selected_ollama_tag,
        est_vram_mib_4096=base_plan.est_vram_mib_4096,
        vram_headroom_after_load_mib=base_plan.vram_headroom_after_load_mib,
        k_initial_diverse_samples=k_samples,
        max_repair_rounds=max_repairs,
        ast_prefilter_with_readonly_wrapper=True,
        enable_prelude_ortho_inj=enable_ortho_inj,
        prelude_ortho_inj_reason=ortho_reason,
        use_looped_terminal_kv=gate_decision.full_convergence_unlocked,
        use_good_view_latent_critic=gate_decision.full_convergence_unlocked,
        escalate_on_ast_or_visible_fail=True,
        escalation_ladder_order=ladder,
        false_verified_rate_ceiling=fp_cap,
        blocking_gates=gate_decision.blocking_gates,
    )


def evaluate_gwaya2_candidate_gate(
    code: str,
    language: str,
    *,
    expected_signature: str | None = None,
    oracle_passed: bool | None = None,
    energy_score: float | None = None,
    confidence: float | None = None,
) -> dict[str, Any]:
    """Fail-closed GWAYA^2 candidate gate: read-only comment wrapper + untouched vendored Stage-0 gate."""
    stage0 = evaluate_gwaya_stage0_gate(
        code,
        language,
        expected_signature=expected_signature,
        oracle_passed=oracle_passed,
        energy_score=energy_score,
        confidence=confidence,
    )
    vendored_ast_clean, _ = run_gwaya_ast_audit(code, language)
    wrapper_violations: list[str] = []
    if _COMMENT_MARKER_RE.search(code or ""):
        wrapper_violations.append("GWAYA^2 read-only wrapper: unresolved TODO/FIXME/XXX/HACK marker.")

    all_violations = list(stage0.violations) + wrapper_violations
    accepted = bool(stage0.accepted and len(wrapper_violations) == 0)
    verdict = stage0.verdict if len(wrapper_violations) == 0 else "REJECTED_WRAPPER_COMMENT_MARKER"
    return {
        "schema": "hivemind.gwaya2.candidate_gate.v1",
        "gwaya2_version": GWAYA2_VERSION,
        "language": stage0.language,
        "verdict": verdict,
        "accepted": accepted,
        "vendored_ast_clean": vendored_ast_clean,
        "wrapper_clean": len(wrapper_violations) == 0,
        "statement_locked": stage0.statement_locked,
        "oracle_passed": stage0.oracle_passed,
        "violations": all_violations,
        "candidate_sha256": stage0.candidate_sha256,
    }


def build_gwaya2_jepax4_manifest(
    gate_input: ConvergenceGateInput | None = None,
) -> dict[str, Any]:
    """Return canonical, SHA-256-signed manifest of the GWAYA^2 x JEPA-X^4 interlocked architecture."""
    decision = evaluate_jepax4_convergence_gate(gate_input or ConvergenceGateInput())
    counts: dict[str, int] = {}
    for item in INTERLOCK_HYPOTHESIS_CATALOG:
        key = item.status.value
        counts[key] = counts.get(key, 0) + 1

    manifest: dict[str, Any] = {
        "schema": INTERLOCK_SCHEMA,
        "gwaya2_version": GWAYA2_VERSION,
        "jepa_x4_version": JEPA_X4_VERSION,
        "specialist_registry_count": decision.specialist_registry_count,
        "t4_min_free_vram_mib": T4_MIN_FREE_VRAM_MIB,
        "math_injection_guard_domains": sorted(MATH_INJECTION_GUARD_DOMAINS),
        "convergence_decision": decision.to_dict(),
        "hypothesis_status_counts": counts,
        "hypotheses": [h.to_dict() for h in INTERLOCK_HYPOTHESIS_CATALOG],
    }
    blob = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(blob).hexdigest()
    return manifest
