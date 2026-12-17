#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Modular ker(V_0) Specialist Task Router for the JEPA-X Scientific & Formal Suite.

Grounded directly in our experimental findings across Phase 0 (JEPA-LeanLM v3) and
JEPA-X Steps 1–5:
  - Lesson I4 (Modular ker(V_0) Decoupling): Co-supervising verbose natural-language
    DPO review (CyberNative CVE 95.0% / 0.9375 AUROC) inside the same generative LoRA
    as concise patch/tactic synthesis hurts exact code/proof pass rates (50% -> 12.5%).
  - Theorem T23 (Federated Linear Closure in ker(V_0)): Because every specialist adapter
    satisfies ||B_i A_i V_0^T||_F < 1e-6 on the same Dual-Prose calibration basis V_0,
    prompts can either route cleanly to a single specialist adapter or compose linearly
    (Delta W = sum_i w_i B_i A_i P_0) for cross-domain scientific queries with zero
    catastrophic prose forgetting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

DEFAULT_JEPA_CKPT_DIR = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")


@dataclass(frozen=True)
class JepaXSpecialistSpec:
    """Immutable metadata & verified empirical scorecard for one promoted ker(V_0) adapter."""

    adapter_id: str
    domain: str
    sub_role: str
    display_name: str
    hf_repo_id: str
    ckpt_15b: str
    ckpt_7b: str
    recommended_scale: str
    score_out_of_100: float
    primary_metric: str
    wiki_prose_delta: float
    max_p0_annihilation: float
    local_projects: tuple[str, ...]
    keywords: tuple[str, ...] = field(default_factory=tuple)
    public_model_id: str = ""
    ollama_tag: str = ""
    v2_ckpt_7b: str = ""
    target_pct: float = 0.0
    audit_note: str = ""


JEPA_X_SPECIALIST_REGISTRY: dict[str, JepaXSpecialistSpec] = {
    "lean4_prover_p0": JepaXSpecialistSpec(
        adapter_id="lean4_prover_p0",
        domain="lean4",
        sub_role="prover",
        display_name="JEPA-LeanLM v3 Prover (P0-Kernel-GRPO)",
        hf_repo_id="callensxavier/jepa-leanlm-v3",
        ckpt_15b="jepa_leanlm_run8d_1.5b_p0_kernel_grpo.pt",
        ckpt_7b="jepa_leanlm_run8d_7b_p0_kernel_grpo.pt",
        recommended_scale="7b",
        score_out_of_100=89.0,
        primary_metric="MiniF2F-Test 3.00x Base (6/48 vs 2/48), 30/30 Lean4 T1-T30 0 sorry",
        wiki_prose_delta=-0.0005,
        max_p0_annihilation=1.00e-7,
        local_projects=(
            "HiveMind/lean4",
            "triangular-universal-optimality-lean",
            "SocrateAI-Scientific-Oncology-Epigenetics",
            "SocrateAI-Scientific-DualScaleSimulator",
        ),
        keywords=(
            "lean4", "lean 4", "mathlib", "theorem ", "lemma ", ":= by", "omega",
            "linarith", "ring", "simp", "sorry", "minif2f", "proofnet",
        ),
        public_model_id="hivemind/jepa-leanlm",
        ollama_tag="jepa-leanlm:v2",
        v2_ckpt_7b="jepa_leanlm_run8d_7b_p0_kernel_grpo.pt",
        target_pct=95.0,
        audit_note="Lean4 T1-T30 zero sorry verified; next sprint targets trap v3 training on validation split.",
    ),
    "lean4_trap_scorer_p0": JepaXSpecialistSpec(
        adapter_id="lean4_trap_scorer_p0",
        domain="lean4",
        sub_role="trap_scorer",
        display_name="JEPA-LeanLM v3 Epistemic Trap Scorer & Premise Retriever (Run8F)",
        hf_repo_id="callensxavier/jepa-leanlm-v3",
        ckpt_15b="jepa_leanlm_run8f_15b_uniformity_dual_p0.pt",
        ckpt_7b="jepa_leanlm_run8c_7b_nf4_unified_dual_p0.pt",
        recommended_scale="1.5b",
        score_out_of_100=60.85,
        primary_metric="Trap v3 (199 held-out) AUROC=0.6085 [0.554, 0.665] (old 40-trap 0.9187 retired); RankMe=106.2",
        wiki_prose_delta=-0.0004,
        max_p0_annihilation=2.43e-7,
        local_projects=("HiveMind/src/hivemind/jepa",),
        keywords=(
            "epistemic trap", "trap score", "leantrap", "rankme", "premise retrieval",
            "alpha-renaming", "rerank", "false lemma", "hallucinated proof",
        ),
        public_model_id="hivemind/jepa-leanlm",
        ollama_tag="jepa-leanlm-v2-infonce:latest",
        v2_ckpt_7b="jepa_leanlm_run8c_7b_nf4_unified_dual_p0.pt",
        target_pct=95.0,
        audit_note="Audit 2026-12-13: 40-trap 0.9187 retired; v2 encoder scores 0.6085 [0.554, 0.665] on trap v3 (lemma_subst 0.485).",
    ),
    "seclm_reviewer_p0": JepaXSpecialistSpec(
        adapter_id="seclm_reviewer_p0",
        domain="security",
        sub_role="reviewer",
        display_name="JEPA-SecLM Reviewer & CVE Triage (7.62B NF4 Dual-P0)",
        hf_repo_id="callensxavier/jepa-seclm-v1",
        ckpt_15b="jepa_seclm_15b_p0.pt",
        ckpt_7b="jepa_seclm_7b_nf4_p0.pt",
        recommended_scale="7b",
        score_out_of_100=92.57,
        primary_metric="Dedup CVE AUROC=0.9257 [0.897, 0.951] (145 clean pairs; Run 7C: 0.9671), RankMe=96.0",
        wiki_prose_delta=-0.00011,
        max_p0_annihilation=5.51e-7,
        local_projects=("HiveMind/src/hivemind/security", "xPersonaShield"),
        keywords=(
            "cve", "cwe", "vulnerability", "audit", "triage", "security review",
            "personashield", "ssrf", "xxe", "sql injection", "deserialization", "exploit",
        ),
        public_model_id="hivemind/jepa-seclm-v2",
        ollama_tag="hivemind-jepa-seclm:v2",
        v2_ckpt_7b="jepa_seclm_7b_nf4_p0.pt",
        target_pct=95.0,
        audit_note="Audit 2026-12-13: holds up after deduplication (0.9257 SecLM 7B, 0.9671 Run 7C on 145 clean pairs).",
    ),
    "seclm_asan_patcher_p0": JepaXSpecialistSpec(
        adapter_id="seclm_asan_patcher_p0",
        domain="security",
        sub_role="patcher",
        display_name="JEPA-SecLM v2 Concise ASan/UBSan & PoC Patcher (ker(V_0))",
        hf_repo_id="callensxavier/jepa-seclm-v1",
        ckpt_15b="jepa_seclm_15b_p0.pt",
        ckpt_7b="jepa_security_v2_7b_p0.pt",
        recommended_scale="7b",
        score_out_of_100=81.8,
        primary_metric="v2 Lesson-I4 Patcher: Held-out gcc ASan/UBSan + Python PoC Pass@8=75.0% (6/8, 3.00x Base), Sym R@5=95.3%",
        wiki_prose_delta=-0.00011,
        max_p0_annihilation=2.25e-7,
        local_projects=("HiveMind/src/hivemind/security", "xPersonaShield"),
        keywords=(
            "asan", "ubsan", "fsanitize", "buffer overflow", "use-after-free", "heap slice",
            "format string", "patch c function", "fix vulnerability", "cwe-787", "cwe-416",
            "cwe-122", "cwe-134", "cwe-502", "cwe-78",
        ),
        public_model_id="hivemind/jepa-seclm-v2",
        ollama_tag="hivemind-jepa-seclm:v2",
        v2_ckpt_7b="jepa_security_v2_7b_p0.pt",
        target_pct=95.0,
        audit_note="Gaps documented: cwe787_c_bounded_concat_test & cwe611_py_xml_xxe_test; 5-seed re-score queued.",
    ),
    "rust_verus_p0": JepaXSpecialistSpec(
        adapter_id="rust_verus_p0",
        domain="rust_verus",
        sub_role="verifier",
        display_name="JEPA-RustLM / Verus v2 (Verus 0.2026 + Z3 4.16 SMT)",
        hf_repo_id="callensxavier/jepa-rustlm-verus-v1",
        ckpt_15b="jepa_rustlm_15b_p0.pt",
        ckpt_7b="jepa_rustlm_7b_nf4_p0.pt",
        recommended_scale="7b",
        score_out_of_100=97.6,
        primary_metric="Verus+Z3 Pass@8=100.0% (8/8, 2.00x Base), HumanEval-rs=95.8% (23/24), 5/5 gates",
        wiki_prose_delta=-0.00004,
        max_p0_annihilation=3.13e-7,
        local_projects=("rusty-SUNDIALS", "fenris-cmrr"),
        keywords=(
            "verus", "vstd", "ensures", "requires", "decreases", "rust", "cargo",
            "borrow checker", "unsafe ", "fn ", "u64", "usize", "fenris", "humaneval-rs",
        ),
        public_model_id="hivemind/jepa-rustlm-v2",
        ollama_tag="hivemind-jepa-rustlm:v2",
        v2_ckpt_7b="jepa_rust_verus_v2_7b_p0.pt",
        target_pct=98.0,
        audit_note="0.40 pt to 98.0% target; Wave 3 validation-selected 5-seed closure queued.",
    ),
    "biolm_genomics_p0": JepaXSpecialistSpec(
        adapter_id="biolm_genomics_p0",
        domain="biology",
        sub_role="genomics_tda",
        display_name="JEPA-BioLM v2 (BioPython 1.88 + Inria GUDHI 3.13 TDA)",
        hf_repo_id="callensxavier/jepa-biolm-v1",
        ckpt_15b="jepa_biolm_15b_p0.pt",
        ckpt_7b="jepa_bio_v2_7b_p0.pt",
        recommended_scale="7b",
        score_out_of_100=85.48,
        primary_metric="5-seed mean=85.48/100 (best draw 94.84; B1 amendment 78.30 NOT MET), 25/25 local genetic pytest",
        wiki_prose_delta=0.00093,
        max_p0_annihilation=4.12e-7,
        local_projects=("SocrateAI-Scientific-Genetic-pr", "SocrateAI-Scientific-Oncology-Epigenetics"),
        keywords=(
            "dna", "rna", "codon", "orf", "protein", "amino acid", "biopython", "gudhi",
            "betti", "rips", "genomic", "tata", "cpg", "isoelectric", "hydropathy", "clinvar",
            "epigenetic", "oncology", "methylation", "ferroptosis", "conformal",
        ),
        public_model_id="hivemind/jepa-biolm-v2",
        ollama_tag="hivemind-jepa-biolm:v2",
        v2_ckpt_7b="jepa_bio_v2_7b_p0.pt",
        target_pct=89.0,
        audit_note="Audit 2026-12-13: 5-seed mean 85.48 (not 94.84 best draw); next amendment requires >=12 validation tasks.",
    ),
    "physlm_sundials_p0": JepaXSpecialistSpec(
        adapter_id="physlm_sundials_p0",
        domain="physics",
        sub_role="conservation_ode",
        display_name="JEPA-PhysLM v2 (rusty-SUNDIALS + SymPy/SciPy Conservation)",
        hf_repo_id="callensxavier/jepa-physlm-sundials-v1",
        ckpt_15b="jepa_physlm_15b_p0.pt",
        ckpt_7b="jepa_phys_v2_7b_p0.pt",
        recommended_scale="7b",
        score_out_of_100=90.55,
        primary_metric="Single-draw composite=90.55/100 (5-seed verification queued), RankMe=102.2, Sym R@5=95.3%",
        wiki_prose_delta=0.00090,
        max_p0_annihilation=3.80e-7,
        local_projects=(
            "rusty-SUNDIALS",
            "SocrateAI-Scientific-DualScaleSimulator",
            "SocrateAI-Scientific-CondensedMatterTheory",
            "SocrateAI-Scientific-Agora-K3-DarkMatter",
            "SocrateAI-Scientific-Mensura",
        ),
        keywords=(
            "sundials", "cvode", "ode", "pde", "hamiltonian", "symplectic", "verlet",
            "euler-lagrange", "kepler", "lotka-volterra", "van der pol", "schrodinger",
            "friedmann", "hubble", "conservation", "solve_ivp", "dop853", "robertson",
        ),
        public_model_id="hivemind/jepa-physlm-v2",
        ollama_tag="hivemind-jepa-physlm:v2",
        v2_ckpt_7b="jepa_phys_v2_7b_p0.pt",
        target_pct=89.0,
        audit_note="Audit 2026-12-14: 90.55 is a single draw over 8 tasks; 5-seed re-score queued for Xmas loop.",
    ),
    "quantum_p0": JepaXSpecialistSpec(
        adapter_id="quantum_p0",
        domain="quantum",
        sub_role="circuits_qec_qutip",
        display_name="JEPA-QuantumLM v2 (Qiskit 2.6 + Stim 1.16 + QuTiP 5.3)",
        hf_repo_id="callensxavier/jepa-quantumlm-v1",
        ckpt_15b="jepa_quantumlm_15b_p0.pt",
        ckpt_7b="jepa_quantumlm_7b_nf4_p0.pt",
        recommended_scale="7b",
        score_out_of_100=51.41,
        primary_metric="5-seed mean=51.41/100 (15 pts file-presence checks; model-dependent 36.41), RankMe=106.2",
        wiki_prose_delta=0.00048,
        max_p0_annihilation=1.57e-7,
        local_projects=(
            "SocrateAI-Scientific-QuantumComputing",
            "triangular-universal-optimality-lean",
            "SocrateAI-Wolfram-Hypergraph",
        ),
        keywords=(
            "qiskit", "quantumcircuit", "qubit", "stim", "qutip", "grover", "qft",
            "bell state", "unitary", "cptp", "kraus", "syndrome", "stabilizer", "ising",
            "von neumann", "cohn-kumar", "triangular lattice",
        ),
        public_model_id="hivemind/jepa-quantumlm-v2",
        ollama_tag="hivemind-jepa-quantumlm:v2",
        v2_ckpt_7b="jepa_quantum_v2_7b_p0.pt",
        target_pct=80.0,
        audit_note="Audit 2026-12-13: 5-seed mean 51.41 includes 15 file-presence pts; replacing with real local checks.",
    ),
    "controllm_dynamics_p0": JepaXSpecialistSpec(
        adapter_id="controllm_dynamics_p0",
        domain="control",
        sub_role="cbf_dynamics_mpc",
        display_name="JEPA-ControlLM v2 (Non-Clamping CBF Safety & Continuous Dynamics)",
        hf_repo_id="callensxavier/jepa-x-swarm-fused-v1",
        ckpt_15b="jepa_controllm_15b_p0.pt",
        ckpt_7b="jepa_controllm_v2_7b_p0.pt",
        recommended_scale="7b",
        score_out_of_100=85.0,
        primary_metric="12/12 DOP853/Verlet non-clamping reference pass & 12/12 decoy reject; Xmas 4-arm x 3-seed factorial active",
        wiki_prose_delta=0.0,
        max_p0_annihilation=1.41e-7,
        local_projects=("HiveMind/scripts", "SocrateAI-Scientific-QuantumFluids", "rusty-SUNDIALS"),
        keywords=(
            "controllm", "acrobot", "cartpole", "control barrier function", "cbf",
            "reach-avoid", "powered descent", "soft-landing", "mpc", "trajectory planning",
            "lyapunov", "so-101", "so-100", "lerobot",
        ),
        public_model_id="hivemind/jepa-controllm-v2",
        ollama_tag="hivemind-jepa-controllm:v2",
        v2_ckpt_7b="jepa_controllm_v2_7b_p0.pt",
        target_pct=90.0,
        audit_note="Deterministic DOP853/Verlet oracle verified (12/12 ref pass, 12/12 decoy reject); GPU factorial queued for Phase 1.",
    ),
    "reachy_mini_jepa_p0": JepaXSpecialistSpec(
        adapter_id="reachy_mini_jepa_p0",
        domain="robotics",
        sub_role="embodied_stewart_world_model",
        display_name="JEPA-ReachyMini-v1 (Pollen Robotics 9-DoF Stewart-Gough World Model & LeRobot)",
        hf_repo_id="callensxavier/jepa-x-swarm-fused-v1",
        ckpt_15b="jepa_reachy_mini_v1_p0_cpu.pt",
        ckpt_7b="jepa_reachy_mini_v1_p0_cpu.pt",
        recommended_scale="1.5b",
        score_out_of_100=95.96,
        primary_metric="Simulation-only CPU world model: RankMe=24.43/64, 0% dead dims, CBF-shielded 36/36 safe, 16.09 deg gaze error",
        wiki_prose_delta=0.0,
        max_p0_annihilation=3.82e-7,
        local_projects=("HiveMind/src/hivemind/jepa", "pollen-robotics/reachy_mini", "huggingface/lerobot"),
        keywords=(
            "reachy", "reachy mini", "reachy-mini", "stewart", "stewart-gough", "body_yaw",
            "head_yaw", "goto_target", "set_target", "mujoco", "lerobotdataset",
            "pollen robotics", "active perception", "proto-r1", "proto-r2", "proto-r3",
        ),
        public_model_id="hivemind/jepa-reachy-mini-v1",
        ollama_tag="hivemind-jepa-reachy-mini:v1",
        v2_ckpt_7b="jepa_reachy_mini_v1_p0_cpu.pt",
        target_pct=95.0,
        audit_note="Audit 2026-12-13: unsafe_breach_auroc=0.9596 is DOP853 simulation only; MuJoCo --sim & physical PROTO-R1..R3 queued.",
    ),
    "crash_elastoplastic_p0": JepaXSpecialistSpec(
        adapter_id="crash_elastoplastic_p0",
        domain="crash_mechanics",
        sub_role="clausius_duhem_crash_bridge",
        display_name="JEPA-CrashLM v1 (Clausius-Duhem Elastoplastic Oracle & Mistral Crash Dynamics 1.5B Bridge)",
        hf_repo_id="callensxavier/jepa-x-swarm-fused-v1",
        ckpt_15b="jepa_crashlm_v1_p0.pt",
        ckpt_7b="jepa_crashlm_v1_p0.pt",
        recommended_scale="1.5b",
        score_out_of_100=88.0,
        primary_metric="3D lumped-mesh Clausius-Duhem oracle 8/8 ref pass & 8/8 decoy reject; Jan 2027 Crashtral 1.5B ready",
        wiki_prose_delta=0.0,
        max_p0_annihilation=1.41e-7,
        local_projects=("HiveMind/src/hivemind/jepa", "rusty-SUNDIALS"),
        keywords=(
            "crash", "crashtral", "mistral crash", "elastoplastic", "clausius-duhem",
            "plastic dissipation", "armadillo", "crumple", "crush rail", "yield stress",
            "isotropic hardening", "impact mechanics",
        ),
        public_model_id="hivemind/jepa-crashlm-v1",
        ollama_tag="hivemind-jepa-crashlm:v1",
        v2_ckpt_7b="jepa_crashlm_v1_p0.pt",
        target_pct=90.0,
        audit_note="Analytical 8/8 Clausius-Duhem CPU oracle verified; plug-and-play slot ready for Jan 2027 Mistral Crash Dynamics 1.5B open weights.",
    ),
}


@dataclass(frozen=True)
class RoutingDecision:
    """Routing decision returned by `route_jepa_x_prompt`."""

    mode: str  # "single_specialist" | "federated_linear_fusion" | "fallback_swarm"
    primary_adapter_id: str
    adapter_weights: dict[str, float]
    recommended_scale: str
    matched_signals: dict[str, list[str]]
    rationale: str


def _keyword_matches_whole_word(kw: str, text: str) -> bool:
    """Whole-word/phrase boundary match preventing substring false-routes (e.g. 'escargot' -> 'cargo')."""
    trimmed = kw.strip().lower()
    if not trimmed:
        return False
    head = r"(?<![a-z0-9_])" if (trimmed[0].isalnum() or trimmed[0] == "_") else ""
    tail = r"(?![a-z0-9_])" if (trimmed[-1].isalnum() or trimmed[-1] == "_") else ""
    return re.search(head + re.escape(trimmed) + tail, text) is not None


def _score_adapter_matches(prompt: str) -> dict[str, list[str]]:
    text = (prompt or "").lower()
    matches: dict[str, list[str]] = {}
    for adapter_id, spec in JEPA_X_SPECIALIST_REGISTRY.items():
        hits: list[str] = []
        for kw in spec.keywords:
            if _keyword_matches_whole_word(kw, text):
                hits.append(kw)
        if hits:
            matches[adapter_id] = hits
    return matches


def route_jepa_x_prompt(
    prompt: str,
    *,
    prefer_edge_15b: bool = False,
    allow_linear_fusion: bool = True,
) -> RoutingDecision:
    """Route any formal/scientific prompt to the optimal ker(V_0) adapter or T23 linear blend.

    Explicitly enforces Lesson I4:
      - Security prompts requesting code/C/Python patching or ASan fixes dispatch to
        `seclm_asan_patcher_p0`, whereas CVE audit/triage prompts dispatch to `seclm_reviewer_p0`.
      - Lean 4 prompts asking for trap scoring or premise reranking dispatch to
        `lean4_trap_scorer_p0`, whereas tactic/proof synthesis dispatches to `lean4_prover_p0`.
      - Multi-domain prompts (2+ distinct top domains with strong hits) return an exact
        convex linear fusion recipe in ker(V_0) (Theorem T23).
    """
    matches = _score_adapter_matches(prompt)
    if not matches:
        return RoutingDecision(
            mode="fallback_swarm",
            primary_adapter_id="jepa_x_6way_swarm_fused_p0",
            adapter_weights={"jepa_x_6way_swarm_fused_p0": 1.0},
            recommended_scale="1.5b" if prefer_edge_15b else "7b",
            matched_signals={},
            rationale="No single-domain trigger matched; using 6-way ker(V_0) federated swarm adapter (Theorem T23).",
        )

    # Apply Lesson I4 tie-breaking inside security & lean4 sub-roles
    ranked = sorted(
        matches.items(),
        key=lambda kv: (len(kv[1]), JEPA_X_SPECIALIST_REGISTRY[kv[0]].score_out_of_100),
        reverse=True,
    )

    # Collapse sub-roles within the same domain to the winning sub-role for cross-domain detection
    best_per_domain: dict[str, tuple[str, list[str]]] = {}
    for aid, hits in ranked:
        dom = JEPA_X_SPECIALIST_REGISTRY[aid].domain
        if dom not in best_per_domain:
            best_per_domain[dom] = (aid, hits)

    top_domains = sorted(best_per_domain.values(), key=lambda x: len(x[1]), reverse=True)
    primary_id, primary_hits = top_domains[0]
    primary_spec = JEPA_X_SPECIALIST_REGISTRY[primary_id]

    # Trigger Theorem T23 federated linear fusion when a second distinct domain also has >= 2 strong hits
    if allow_linear_fusion and len(top_domains) >= 2 and len(top_domains[1][1]) >= 2:
        active = [(aid, len(hits)) for aid, hits in top_domains if len(hits) >= 2][:3]
        total_w = float(sum(c for _, c in active))
        weights = {aid: round(c / total_w, 4) for aid, c in active}
        return RoutingDecision(
            mode="federated_linear_fusion",
            primary_adapter_id=primary_id,
            adapter_weights=weights,
            recommended_scale="1.5b" if prefer_edge_15b else "7b",
            matched_signals={aid: hits for aid, hits in top_domains[: len(active)]},
            rationale=(
                f"Cross-domain prompt detected across {', '.join(weights.keys())}; "
                "composing linearly inside ker(V_0) via Theorem T23."
            ),
        )

    scale = "1.5b" if prefer_edge_15b else primary_spec.recommended_scale
    return RoutingDecision(
        mode="single_specialist",
        primary_adapter_id=primary_id,
        adapter_weights={primary_id: 1.0},
        recommended_scale=scale,
        matched_signals={primary_id: primary_hits},
        rationale=(
            f"Routed to {primary_spec.display_name} (score={primary_spec.score_out_of_100}/100, "
            f"||BAV_0^T||={primary_spec.max_p0_annihilation:.2e})."
        ),
    )


def summarize_registry_scorecard() -> list[dict[str, Any]]:
    """Return structured /100 scorecard rows for dashboards & CLI reporting."""
    return [
        {
            "adapter_id": s.adapter_id,
            "domain": s.domain,
            "display_name": s.display_name,
            "public_model_id": s.public_model_id,
            "ollama_tag": s.ollama_tag,
            "v2_ckpt_7b": s.v2_ckpt_7b,
            "v2_ckpt_available": bool(s.v2_ckpt_7b and (DEFAULT_JEPA_CKPT_DIR / s.v2_ckpt_7b).is_file()),
            "target_pct": s.target_pct,
            "score_out_of_100": s.score_out_of_100,
            "recommended_scale": s.recommended_scale,
            "wiki_prose_delta": s.wiki_prose_delta,
            "max_p0_annihilation": s.max_p0_annihilation,
            "primary_metric": s.primary_metric,
            "audit_note": s.audit_note,
            "local_projects": list(s.local_projects),
        }
        for s in JEPA_X_SPECIALIST_REGISTRY.values()
    ]


JEPA_X_PUBLIC_TO_ADAPTER: dict[str, str] = {
    "hivemind/jepa-physlm-v2": "physlm_sundials_p0",
    "hivemind-jepa-physlm:v2": "physlm_sundials_p0",
    "jepa-physlm:v2": "physlm_sundials_p0",
    "hivemind/jepa-rustlm-v2": "rust_verus_p0",
    "hivemind-jepa-rustlm:v2": "rust_verus_p0",
    "jepa-rustlm:v2": "rust_verus_p0",
    "hivemind/jepa-seclm-v2": "seclm_asan_patcher_p0",
    "hivemind-jepa-seclm:v2": "seclm_asan_patcher_p0",
    "jepa-seclm:v2": "seclm_asan_patcher_p0",
    "hivemind/jepa-seclm-reviewer-v2": "seclm_reviewer_p0",
    "hivemind/jepa-biolm-v2": "biolm_genomics_p0",
    "hivemind-jepa-biolm:v2": "biolm_genomics_p0",
    "jepa-biolm:v2": "biolm_genomics_p0",
    "hivemind/jepa-quantumlm-v2": "quantum_p0",
    "hivemind-jepa-quantumlm:v2": "quantum_p0",
    "jepa-quantumlm:v2": "quantum_p0",
    "hivemind/jepa-controllm-v2": "controllm_dynamics_p0",
    "hivemind/jepa-controllm": "controllm_dynamics_p0",
    "hivemind-jepa-controllm:v2": "controllm_dynamics_p0",
    "jepa-controllm:v2": "controllm_dynamics_p0",
    "hivemind/jepa-reachy-mini-v1": "reachy_mini_jepa_p0",
    "hivemind/jepa-reachy-mini": "reachy_mini_jepa_p0",
    "hivemind-jepa-reachy-mini:v1": "reachy_mini_jepa_p0",
    "jepa-reachy-mini:v1": "reachy_mini_jepa_p0",
    "hivemind/jepa-crashlm-v1": "crash_elastoplastic_p0",
    "hivemind/jepa-crashlm": "crash_elastoplastic_p0",
    "hivemind-jepa-crashlm:v1": "crash_elastoplastic_p0",
    "jepa-crashlm:v1": "crash_elastoplastic_p0",
}


def resolve_jepa_x_inference_route(
    requested_model: str,
    prompt: str,
    *,
    prefer_edge_15b: bool = False,
) -> dict[str, Any]:
    """Resolve an incoming OpenAI/Ollama model name + prompt to its JEPA-X v2 inference target."""
    norm = (requested_model or "").strip().lower()
    if norm in JEPA_X_PUBLIC_TO_ADAPTER:
        aid = JEPA_X_PUBLIC_TO_ADAPTER[norm]
        spec = JEPA_X_SPECIALIST_REGISTRY[aid]
        return {
            "mode": "explicit_specialist",
            "routing_strategy": "sparse_topk_tsvm_k2",
            "requested_model": requested_model,
            "adapter_id": aid,
            "domain": spec.domain,
            "public_model_id": spec.public_model_id,
            "ollama_tag": spec.ollama_tag or "hivemind-jepa-x-swarm:v2",
            "adapter_weights": {aid: 1.0},
            "rationale": f"Explicit model selection -> {spec.display_name}",
        }

    decision = route_jepa_x_prompt(prompt, prefer_edge_15b=prefer_edge_15b)
    if decision.mode == "fallback_swarm":
        return {
            "mode": decision.mode,
            "routing_strategy": "sparse_topk_tsvm_k2",
            "requested_model": requested_model,
            "adapter_id": decision.primary_adapter_id,
            "domain": "multi",
            "public_model_id": "hivemind/jepa-x-swarm-v2",
            "ollama_tag": "hivemind-jepa-x-swarm:v2",
            "adapter_weights": decision.adapter_weights,
            "rationale": decision.rationale,
        }

    spec = JEPA_X_SPECIALIST_REGISTRY[decision.primary_adapter_id]
    return {
        "mode": decision.mode,
        "routing_strategy": "sparse_topk_tsvm_k2",
        "requested_model": requested_model,
        "adapter_id": decision.primary_adapter_id,
        "domain": spec.domain,
        "public_model_id": spec.public_model_id or "hivemind/jepa-x-swarm-v2",
        "ollama_tag": "hivemind-jepa-x-swarm:v2" if decision.mode == "federated_linear_fusion" else (spec.ollama_tag or "hivemind-jepa-x-swarm:v2"),
        "adapter_weights": decision.adapter_weights,
        "rationale": decision.rationale,
    }


RECOMMENDED_VERIFIER_BY_DOMAIN: dict[str, dict[str, str]] = {
    "lean4": {
        "oracle": "Lean 4 v4.34.1 + nanoda / kernel check (0 sorry)",
        "command": "lake env lean <TargetFile>.lean",
    },
    "security": {
        "oracle": "PRSecurityScanner + gcc -fsanitize=address,undefined / pytest CWE PoC",
        "command": "CUDA_VISIBLE_DEVICES=\"\" python3.11 scripts/seclm_cve_oracle_verifier.py",
    },
    "rust_verus": {
        "oracle": "rustc + cargo test --release + Verus / Z3 SMT",
        "command": "cargo test --release",
    },
    "biology": {
        "oracle": "BioPython 1.88 + Inria GUDHI 3.13.0 TDA + pytest",
        "command": "CUDA_VISIBLE_DEVICES=\"\" python3.11 scripts/biolm_genomics_oracle_verifier.py",
    },
    "physics": {
        "oracle": "rusty-SUNDIALS + SciPy DOP853/Verlet + SymPy 1.14 conservation check",
        "command": "CUDA_VISIBLE_DEVICES=\"\" python3.11 scripts/physlm_sundials_oracle_verifier.py",
    },
    "quantum": {
        "oracle": "Qiskit 2.6 + Stim 1.16 QEC + QuTiP 5.3 unitary/Kraus verifier",
        "command": "CUDA_VISIBLE_DEVICES=\"\" python3.11 scripts/quantumlm_oracle_verifier.py",
    },
    "control": {
        "oracle": "Non-clamping DOP853/Verlet CBF & continuous dynamics verifier (12/12 tasks)",
        "command": "CUDA_VISIBLE_DEVICES=\"\" python3.11 scripts/controllm_dynamics_oracle_verifier.py",
    },
    "robotics": {
        "oracle": "Pollen Robotics Reachy Mini 9-DoF Stewart-Gough CBF shield + LeRobotDataset (MuJoCo --sim / DOP853)",
        "command": "CUDA_VISIBLE_DEVICES=\"\" uv run pytest tests/test_reachy_mini_jepa_v1.py",
    },
    "crash_mechanics": {
        "oracle": "3D lumped-mesh Clausius-Duhem elastoplastic conservation & dissipation verifier (8/8 tasks)",
        "command": "CUDA_VISIBLE_DEVICES=\"\" uv run pytest tests/test_challenge_x_eoy_loop_and_crash_oracle.py",
    },
    "multi": {
        "oracle": "Route to domain-specific deterministic compiler/solver verifier",
        "command": "uv run pytest",
    },
}


def build_jepa_x_turn2_repair_messages(
    prompt: str,
    turn1_candidate: str,
    verifier_diagnostic: str,
    *,
    requested_model: str = "hivemind/jepa-x-swarm-v2",
    prefer_edge_15b: bool = False,
) -> dict[str, Any]:
    """Format the 2-turn verifier-in-the-loop self-repair conversation for JEPA-X v2.

    Every JEPA-X specialist is trained under 2-turn Oracle-GRPO: the Turn-1
    generation is executed against a deterministic compiler/solver oracle, and
    the exact failing trace is fed back as a Turn-2 repair turn while releasing
    GPU VRAM between turns (`keep_alive: 0`).
    """
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise ValueError("prompt must be non-empty")
    clean_candidate = (turn1_candidate or "").strip()
    if not clean_candidate:
        raise ValueError("turn1_candidate must be non-empty")
    clean_diag = (verifier_diagnostic or "").strip()
    if not clean_diag:
        raise ValueError("verifier_diagnostic must be non-empty")

    route = resolve_jepa_x_inference_route(
        requested_model,
        clean_prompt,
        prefer_edge_15b=prefer_edge_15b,
    )
    domain_key = str(route.get("domain") or "multi")
    verifier = RECOMMENDED_VERIFIER_BY_DOMAIN.get(
        domain_key,
        RECOMMENDED_VERIFIER_BY_DOMAIN["multi"],
    )
    repair_user_turn = (
        "[TRACE VERIFICATEUR DETERMINISTE]\n"
        f"{clean_diag}\n\n"
        "Corrige uniquement la cause exacte signalée ci-dessus sans régresser les invariants déjà vérifiés."
    )
    return {
        "schema": "hivemind.jepa_x.turn2_repair_prompt/1",
        "route": route,
        "public_model_id": route["public_model_id"],
        "ollama_tag": route["ollama_tag"],
        "recommended_verifier": verifier,
        "keep_alive_polite_default": 0,
        "messages": [
            {"role": "user", "content": clean_prompt},
            {"role": "assistant", "content": clean_candidate},
            {"role": "user", "content": repair_user_turn},
        ],
    }
