# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Frozen CPU judge for AutoResearch-Verify campaign JX-H4 (compact 11-specialist router).

Runs entirely on CPU (0 MiB VRAM, 0 USD GCP):
  1. Verifies the 11-specialist ``JEPA_X_SPECIALIST_REGISTRY`` invariant.
  2. Evaluates Baseline T1 (``route_jepa_x_prompt``) on ``dev_slice_1`` (n=48) and
     noise-control ``T2b`` on ``dev_slice_2`` (n=48).
  3. Trains and evaluates the mutable ``CANDIDATE_CONFIG`` from ``routing_policy.py``
     on ``dev_slice_1`` (Stage A) with paired bootstrap CI, noise-floor check,
     domain non-regression guard, and OOD false-route guard.
  4. Confirms on ``dev_slice_2`` (T7) and scores ``hidden_vault`` (n=48) ONCE via
     ``SingleShotHiddenVault``.
  5. Appends all trials to ``results.tsv`` and writes a signed JSON receipt.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from hivemind.jepa.autoresearch_verify import (  # noqa: E402
    CompactRoutingHeadConfig,
    OOD_FALLBACK_ADAPTER_ID,
    RoutingExample,
    SingleShotHiddenVault,
    append_results_tsv,
    assert_specialist_registry_invariant,
    baseline_keyword_router_predict,
    canonical_sha256,
    evaluate_paired_bootstrap_ratchet,
    evaluate_routing_predictor,
    file_sha256,
    train_compact_routing_head,
)
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY  # noqa: E402


def _make(
    prefix: str,
    rows: list[tuple[str, str, str, bool, str]],
) -> tuple[RoutingExample, ...]:
    out: list[RoutingExample] = []
    for idx, (prompt, adapter_id, domain, is_ood, difficulty) in enumerate(rows, start=1):
        out.append(
            RoutingExample(
                example_id=f"{prefix}_{idx:03d}",
                prompt=prompt,
                expected_adapter_id=adapter_id,
                domain=domain,
                is_ood=is_ood,
                difficulty=difficulty,
            )
        )
    return tuple(out)


# Strictly disjoint splits covering all 11 specialists + OOD fallback_swarm.
TRAIN_EXAMPLES: tuple[RoutingExample, ...] = _make(
    "tr",
    [
        # lean4_prover_p0
        ("Prove this Lean 4 theorem with omega and simp closing all sorry obligations.", "lean4_prover_p0", "lean4", False, "standard"),
        ("Write a machine-checked proof in mathlib for induction on natural numbers.", "lean4_prover_p0", "lean4", False, "standard"),
        ("Synthesize tactic steps using rcases and exact to discharge the remaining Lean goal.", "lean4_prover_p0", "lean4", False, "paraphrased"),
        ("Close the formal proof term without introducing any custom axioms or admit.", "lean4_prover_p0", "lean4", False, "paraphrased"),
        # lean4_trap_scorer_p0
        ("Score this candidate proof for epistemic trap anomalies and reversed tactics.", "lean4_trap_scorer_p0", "lean4", False, "standard"),
        ("Compute LeanTrap score and RankMe premise reranking on held-out theorem candidates.", "lean4_trap_scorer_p0", "lean4", False, "standard"),
        ("Detect swapped proof bodies and substituted lemma traps in formal verification outputs.", "lean4_trap_scorer_p0", "lean4", False, "subrole"),
        ("Rank candidate lemma premises and flag deceptive near-duplicate proof traps.", "lean4_trap_scorer_p0", "lean4", False, "subrole"),
        # seclm_reviewer_p0
        ("Audit this service for CVE severity, CWE classification, and vulnerability triage.", "seclm_reviewer_p0", "security", False, "standard"),
        ("Review the authentication endpoint for SQL injection and XML XXE exposure.", "seclm_reviewer_p0", "security", False, "standard"),
        ("Perform a static security triage report identifying OWASP flaw categories without editing code.", "seclm_reviewer_p0", "security", False, "subrole"),
        ("Classify the reported disclosure into CWE taxonomy and assess exploitability risk.", "seclm_reviewer_p0", "security", False, "subrole"),
        # seclm_asan_patcher_p0
        ("Patch this C buffer overflow so it passes ASan and UBSan under -fsanitize=address.", "seclm_asan_patcher_p0", "security", False, "standard"),
        ("Fix the heap use-after-free and out-of-bounds write in the C parser with bounds checks.", "seclm_asan_patcher_p0", "security", False, "standard"),
        ("Rewrite the unsafe strcpy and memcpy call in C to eliminate memory corruption crashes.", "seclm_asan_patcher_p0", "security", False, "paraphrased"),
        ("Repair the integer overflow before malloc allocation and verify zero sanitizer faults.", "seclm_asan_patcher_p0", "security", False, "subrole"),
        # rust_verus_p0
        ("Write Verus requires and ensures clauses using vstd to verify this Rust ring buffer.", "rust_verus_p0", "rust_verus", False, "standard"),
        ("Prove loop invariants and memory safety in Rust with Verus SMT verification.", "rust_verus_p0", "rust_verus", False, "standard"),
        ("Annotate the Rust slice indexing function with formal preconditions and postconditions.", "rust_verus_p0", "rust_verus", False, "paraphrased"),
        ("Discharge the Rust borrowing and arithmetic overflow proof obligation in Z3 via Verus.", "rust_verus_p0", "rust_verus", False, "paraphrased"),
        # biolm_genomics_p0
        ("Analyze the DNA coding sequence, RNA transcript codons, and open reading frames (ORF).", "biolm_genomics_p0", "biology", False, "standard"),
        ("Compute GC content, reverse complement, and mutation impact on protein translation.", "biolm_genomics_p0", "biology", False, "standard"),
        ("Evaluate oncology somatic variant calling and splice-site pathogenicity in exons.", "biolm_genomics_p0", "biology", False, "paraphrased"),
        ("Identify CRISPR guide sequence off-targets and ribosomal frameshift motifs in FASTA.", "biolm_genomics_p0", "biology", False, "paraphrased"),
        # physlm_sundials_p0
        ("Integrate the stiff Robertson chemical kinetics ODE system with SUNDIALS CVODE.", "physlm_sundials_p0", "physics", False, "standard"),
        ("Solve this coupled PDE and Hamiltonian conservation law with symplectic time stepping.", "physlm_sundials_p0", "physics", False, "standard"),
        ("Check energy conservation and angular momentum drift in a two-body Kepler orbital integrator.", "physlm_sundials_p0", "physics", False, "paraphrased"),
        ("Compute Jacobian stiffness ratio and adaptive BDF step sizes for differential algebraic equations.", "physlm_sundials_p0", "physics", False, "paraphrased"),
        # quantum_p0
        ("Build a Qiskit QuantumCircuit with Clifford gates and verify stabilizer syndrome in Stim.", "quantum_p0", "quantum", False, "standard"),
        ("Compute the unitary matrix equivalence and magic state distillation threshold for biased cat qubits.", "quantum_p0", "quantum", False, "standard"),
        ("Transpile a 4-qubit QFT circuit into CX and Rz basis gates while preserving global phase.", "quantum_p0", "quantum", False, "paraphrased"),
        ("Simulate surface code logical error rates under depolarizing Pauli noise channels.", "quantum_p0", "quantum", False, "paraphrased"),
        # controllm_dynamics_p0
        ("Design a Control Barrier Function (CBF) safety filter for Acrobot and CartPole dynamics.", "controllm_dynamics_p0", "control", False, "standard"),
        ("Synthesize a ControlLM LQR and MPC trajectory tracking controller with Lyapunov stability.", "controllm_dynamics_p0", "control", False, "standard"),
        ("Guarantee forward invariance of the safe state set under bounded actuator saturation.", "controllm_dynamics_p0", "control", False, "paraphrased"),
        ("Verify pole placement and input-to-state stability for an inverted pendulum feedback loop.", "controllm_dynamics_p0", "control", False, "paraphrased"),
        # reachy_mini_jepa_p0
        ("Compute inverse kinematics for the Pollen Robotics Reachy Mini 6-DOF Stewart platform head.", "reachy_mini_jepa_p0", "robotics", False, "standard"),
        ("Run the Reachy Mini MuJoCo daemon with safe joint torque limits and antenna tracking.", "reachy_mini_jepa_p0", "robotics", False, "standard"),
        ("Stream LeRobotDataset episodes to the desktop humanoid robot head controller smoothly.", "reachy_mini_jepa_p0", "robotics", False, "paraphrased"),
        ("Check Stewart linkage leg lengths and pitch-roll workspace collision boundaries on Reachy.", "reachy_mini_jepa_p0", "robotics", False, "paraphrased"),
        # crash_elastoplastic_p0
        ("Model elastoplastic crash impact deformation and Mises yield stress in a vehicle bumper.", "crash_elastoplastic_p0", "crash_mechanics", False, "standard"),
        ("Simulate Crashtral finite-element plastic strain energy absorption during frontal collision.", "crash_elastoplastic_p0", "crash_mechanics", False, "standard"),
        ("Calculate Johnson-Cook hardening curve and crush-zone peak deceleration in metallic rails.", "crash_elastoplastic_p0", "crash_mechanics", False, "paraphrased"),
        ("Estimate nonlinear structural buckling and plastic hinge formation under dynamic impact load.", "crash_elastoplastic_p0", "crash_mechanics", False, "paraphrased"),
    ],
)


DEV_SLICE_1: tuple[RoutingExample, ...] = _make(
    "dev1",
    [
        # 4 examples per specialist (11 * 4 = 44) + 4 OOD = 48
        ("Prove in Lean 4 that list reverse is involutive using induction and simp.", "lean4_prover_p0", "lean4", False, "standard"),
        ("Close the remaining tactic branch with omega and exact in this mathlib lemma.", "lean4_prover_p0", "lean4", False, "standard"),
        ("Construct a constructive proof term for associativity of natural addition without admit.", "lean4_prover_p0", "lean4", False, "paraphrased"),
        ("Discharge the proof goal by case splitting on the inductive hypothesis and rewriting.", "lean4_prover_p0", "lean4", False, "paraphrased"),
        ("Score candidate proofs with LeanTrap to detect reversed tactic blocks.", "lean4_trap_scorer_p0", "lean4", False, "standard"),
        ("Evaluate epistemic trap risk and RankMe premise reranking on 200 candidate proofs.", "lean4_trap_scorer_p0", "lean4", False, "standard"),
        ("Flag whether this proof body was swapped from a neighbouring theorem statement.", "lean4_trap_scorer_p0", "lean4", False, "subrole"),
        ("Detect subtle lemma substitution errors in an already-written proof script.", "lean4_trap_scorer_p0", "lean4", False, "subrole"),
        ("Audit this REST gateway for CVE exposure and list every CWE finding.", "seclm_reviewer_p0", "security", False, "standard"),
        ("Triage the reported authentication bypass vulnerability and rank severity.", "seclm_reviewer_p0", "security", False, "standard"),
        ("Produce a read-only security assessment of XML entity expansion risks in the parser.", "seclm_reviewer_p0", "security", False, "subrole"),
        ("Classify the SSRF advisory under CWE taxonomy and evaluate blast radius.", "seclm_reviewer_p0", "security", False, "subrole"),
        ("Patch the C stack buffer overflow so ASan and UBSan pass cleanly.", "seclm_asan_patcher_p0", "security", False, "standard"),
        ("Fix the heap use-after-free detected by -fsanitize=address in the decoder.", "seclm_asan_patcher_p0", "security", False, "standard"),
        ("Replace unbounded memcpy in the C packet reader with length-checked bounds.", "seclm_asan_patcher_p0", "security", False, "paraphrased"),
        ("Eliminate signed integer wraparound before allocating the C ring buffer.", "seclm_asan_patcher_p0", "security", False, "subrole"),
        ("Add Verus requires and ensures annotations to verify this Rust binary search.", "rust_verus_p0", "rust_verus", False, "standard"),
        ("Use vstd sequences in Verus to prove the Rust queue preserves FIFO order.", "rust_verus_p0", "rust_verus", False, "standard"),
        ("Verify bounds safety and arithmetic non-overflow in a no_std Rust crate via SMT.", "rust_verus_p0", "rust_verus", False, "paraphrased"),
        ("Write formal preconditions and postconditions for this Rust mutable slice swap.", "rust_verus_p0", "rust_verus", False, "paraphrased"),
        ("Find the longest ORF and codon usage bias in this DNA FASTA sequence.", "biolm_genomics_p0", "biology", False, "standard"),
        ("Translate the mRNA transcript and annotate missense mutations in the exon.", "biolm_genomics_p0", "biology", False, "standard"),
        ("Prioritize somatic oncology driver variants by splice-site disruption impact.", "biolm_genomics_p0", "biology", False, "paraphrased"),
        ("Check reverse-complement primer annealing and frameshift pathogenicity.", "biolm_genomics_p0", "biology", False, "paraphrased"),
        ("Solve the stiff chemical ODE benchmark using SUNDIALS CVODE BDF tolerances.", "physlm_sundials_p0", "physics", False, "standard"),
        ("Simulate the 1D wave PDE and check Hamiltonian energy conservation over time.", "physlm_sundials_p0", "physics", False, "standard"),
        ("Measure orbital eccentricity and angular momentum drift in a Kepler integrator.", "physlm_sundials_p0", "physics", False, "paraphrased"),
        ("Tune adaptive time stepping for a stiff differential algebraic reaction system.", "physlm_sundials_p0", "physics", False, "paraphrased"),
        ("Verify Qiskit QuantumCircuit equivalence using Stim stabilizer tableau checks.", "quantum_p0", "quantum", False, "standard"),
        ("Compute logical failure rate for biased cat qubits under Pauli Z errors.", "quantum_p0", "quantum", False, "standard"),
        ("Decompose a 3-qubit unitary gate into CX and single-qubit rotations up to global phase.", "quantum_p0", "quantum", False, "paraphrased"),
        ("Estimate magic state distillation overhead for a low-density parity-check stabilizer code.", "quantum_p0", "quantum", False, "paraphrased"),
        ("Compute a Control Barrier Function safety filter for CartPole swing-up.", "controllm_dynamics_p0", "control", False, "standard"),
        ("Tune ControlLM MPC horizon and LQR gains for Acrobot stabilization.", "controllm_dynamics_p0", "control", False, "standard"),
        ("Prove Lyapunov stability and forward invariance of the safe region under torque bounds.", "controllm_dynamics_p0", "control", False, "paraphrased"),
        ("Design a state-feedback pole-placement regulator for an inverted pendulum.", "controllm_dynamics_p0", "control", False, "paraphrased"),
        ("Solve Stewart platform inverse kinematics for the Reachy Mini head pose.", "reachy_mini_jepa_p0", "robotics", False, "standard"),
        ("Start the Reachy Mini MuJoCo simulation daemon and verify antenna limits.", "reachy_mini_jepa_p0", "robotics", False, "standard"),
        ("Replay LeRobotDataset demonstrations on the desktop humanoid head actuator.", "reachy_mini_jepa_p0", "robotics", False, "paraphrased"),
        ("Compute 6-DOF leg linkage lengths and pitch-roll workspace bounds on the robot head.", "reachy_mini_jepa_p0", "robotics", False, "paraphrased"),
        ("Run elastoplastic crash analysis on the frontal bumper rail with Mises stress.", "crash_elastoplastic_p0", "crash_mechanics", False, "standard"),
        ("Compare Crashtral plastic strain absorption across two aluminum beam thicknesses.", "crash_elastoplastic_p0", "crash_mechanics", False, "standard"),
        ("Predict peak crush-zone deceleration using Johnson-Cook isotropic hardening.", "crash_elastoplastic_p0", "crash_mechanics", False, "paraphrased"),
        ("Model nonlinear structural buckling and plastic hinge energy in a side-impact sill.", "crash_elastoplastic_p0", "crash_mechanics", False, "paraphrased"),
        # 4 OOD prompts
        ("Recommend a sourdough bread hydration ratio and oven steam schedule for crusty loaves.", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
        ("Draft a polite French email declining a conference invitation due to travel overlap.", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
        ("Compare train ticket prices between Lyon and Bordeaux for a weekend family trip.", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
        ("Summarize the rules of chess castling and en passant for a beginner player.", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
    ],
)


DEV_SLICE_2: tuple[RoutingExample, ...] = _make(
    "dev2",
    [
        ("Formalize the monotonicity lemma in Lean 4 and eliminate all sorry placeholders.", "lean4_prover_p0", "lean4", False, "standard"),
        ("Provide a mathlib tactic proof for Finset sum linearity using simp and omega.", "lean4_prover_p0", "lean4", False, "standard"),
        ("Discharge the inductive step by rewriting with the hypothesis and applying exact.", "lean4_prover_p0", "lean4", False, "paraphrased"),
        ("Verify this arithmetic inequality as a zero-axiom proof term.", "lean4_prover_p0", "lean4", False, "paraphrased"),
        ("Run epistemic trap detection and LeanTrap scoring on newly harvested proofs.", "lean4_trap_scorer_p0", "lean4", False, "standard"),
        ("Rerank candidate premises with RankMe and flag deceptive proof traps.", "lean4_trap_scorer_p0", "lean4", False, "standard"),
        ("Identify whether the tactic order was inverted in this submitted formal proof.", "lean4_trap_scorer_p0", "lean4", False, "subrole"),
        ("Audit candidate proofs for near-duplicate swapped bodies and substituted lemmas.", "lean4_trap_scorer_p0", "lean4", False, "subrole"),
        ("Conduct a CVE vulnerability audit of the GraphQL resolver for CWE flaws.", "seclm_reviewer_p0", "security", False, "standard"),
        ("Review the container entrypoint for privilege escalation and OWASP misconfigurations.", "seclm_reviewer_p0", "security", False, "standard"),
        ("Classify the reported deserialization issue into a CWE ID without writing a patch.", "seclm_reviewer_p0", "security", False, "subrole"),
        ("Perform threat triage on the third-party XML dependency advisory.", "seclm_reviewer_p0", "security", False, "subrole"),
        ("Fix the C out-of-bounds read triggered under ASan and -fsanitize=undefined.", "seclm_asan_patcher_p0", "security", False, "standard"),
        ("Patch the double-free memory corruption bug in the C socket handler.", "seclm_asan_patcher_p0", "security", False, "standard"),
        ("Harden the C string concatenation routine against heap buffer overrun crashes.", "seclm_asan_patcher_p0", "security", False, "paraphrased"),
        ("Repair the null-pointer dereference and size_t wraparound before malloc in C.", "seclm_asan_patcher_p0", "security", False, "subrole"),
        ("Verify this Rust circular queue with Verus requires, ensures, and vstd lemmas.", "rust_verus_p0", "rust_verus", False, "standard"),
        ("Prove termination and absence of panic in Rust using Verus decreases clauses.", "rust_verus_p0", "rust_verus", False, "standard"),
        ("Check formal loop invariants and slice bounds in a Rust allocator via SMT.", "rust_verus_p0", "rust_verus", False, "paraphrased"),
        ("Add executable Rust postconditions proving sortedness of the output vector.", "rust_verus_p0", "rust_verus", False, "paraphrased"),
        ("Compute DNA codon translation, GC ratio, and ORF coordinates for this gene.", "biolm_genomics_p0", "biology", False, "standard"),
        ("Score RNA splice-junction mutations in this oncology exome sequencing batch.", "biolm_genomics_p0", "biology", False, "standard"),
        ("Evaluate CRISPR spacer off-target cleavage risk across the reference genome.", "biolm_genomics_p0", "biology", False, "paraphrased"),
        ("Detect pathogenic frameshift variants in tumour-suppressor exon reads.", "biolm_genomics_p0", "biology", False, "paraphrased"),
        ("Benchmark SUNDIALS CVODE accuracy on the stiff Van der Pol ODE.", "physlm_sundials_p0", "physics", False, "standard"),
        ("Integrate the coupled nonlinear PDE and check symplectic energy invariance.", "physlm_sundials_p0", "physics", False, "standard"),
        ("Track orbital energy conservation drift across 10,000 Kepler revolutions.", "physlm_sundials_p0", "physics", False, "paraphrased"),
        ("Compute Jacobian condition numbers for an implicit BDF differential equation solver.", "physlm_sundials_p0", "physics", False, "paraphrased"),
        ("Transpile a Qiskit QuantumCircuit for 5 qubits and check unitary fidelity.", "quantum_p0", "quantum", False, "standard"),
        ("Simulate Stim Clifford syndrome extraction for a distance-5 surface code.", "quantum_p0", "quantum", False, "standard"),
        ("Verify phase-equivalent CX decompositions of a multi-qubit entangling circuit.", "quantum_p0", "quantum", False, "paraphrased"),
        ("Bound magic state distillation fidelity under strong Z-biased cat qubit noise.", "quantum_p0", "quantum", False, "paraphrased"),
        ("Synthesize a Control Barrier Function QP filter for Acrobot safety constraints.", "controllm_dynamics_p0", "control", False, "standard"),
        ("Evaluate ControlLM MPC tracking error on CartPole with actuator limits.", "controllm_dynamics_p0", "control", False, "standard"),
        ("Verify Lyapunov decrease and safe-set forward invariance for a nonlinear pendulum.", "controllm_dynamics_p0", "control", False, "paraphrased"),
        ("Design discrete-time LQR feedback gains guaranteeing input-to-state stability.", "controllm_dynamics_p0", "control", False, "paraphrased"),
        ("Calibrate the Reachy Mini Stewart head platform kinematics and zero offsets.", "reachy_mini_jepa_p0", "robotics", False, "standard"),
        ("Inspect Reachy Mini MuJoCo joint velocity bounds during head tracking.", "reachy_mini_jepa_p0", "robotics", False, "standard"),
        ("Evaluate LeRobotDataset teleoperation smoothness on the desktop humanoid head.", "reachy_mini_jepa_p0", "robotics", False, "paraphrased"),
        ("Check 6-DOF leg linkage reachability and pitch-yaw collision limits on the robot head.", "reachy_mini_jepa_p0", "robotics", False, "paraphrased"),
        ("Compute elastoplastic crash energy absorption and peak stress in a rocker panel.", "crash_elastoplastic_p0", "crash_mechanics", False, "standard"),
        ("Benchmark Crashtral Mises yield evolution under 50 km/h frontal barrier impact.", "crash_elastoplastic_p0", "crash_mechanics", False, "standard"),
        ("Fit Johnson-Cook strain-rate hardening parameters for automotive steel rails.", "crash_elastoplastic_p0", "crash_mechanics", False, "paraphrased"),
        ("Analyze dynamic buckling collapse and plastic hinge bending during pole impact.", "crash_elastoplastic_p0", "crash_mechanics", False, "paraphrased"),
        # 4 OOD prompts
        ("Suggest three jazz albums from the 1960s with strong saxophone solos.", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
        ("Write a short packing checklist for a three-day autumn hike in the Pyrenees.", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
        ("Explain how to prune tomato plants in summer to improve fruit ripening.", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
        ("Translate this restaurant dessert menu from Italian into natural English.", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
    ],
)


HIDDEN_VAULT_EXAMPLES: tuple[RoutingExample, ...] = _make(
    "hid",
    [
        ("Prove in Lean 4 using mathlib that a monotone sequence bounded above stabilizes.", "lean4_prover_p0", "lean4", False, "standard"),
        ("Close this inductive Lean 4 theorem with rcases, simp, and omega.", "lean4_prover_p0", "lean4", False, "standard"),
        ("Build a zero-axiom formal proof term discharging the remaining arithmetic goal.", "lean4_prover_p0", "lean4", False, "paraphrased"),
        ("Complete the tactic script by rewriting the congruence hypothesis and applying exact.", "lean4_prover_p0", "lean4", False, "paraphrased"),
        ("Score these held-out proofs with LeanTrap to catch epistemic traps.", "lean4_trap_scorer_p0", "lean4", False, "standard"),
        ("Compute RankMe premise reranking and detect swapped proof traps.", "lean4_trap_scorer_p0", "lean4", False, "standard"),
        ("Check whether a candidate proof suffers from tactic reversal or wrong lemma substitution.", "lean4_trap_scorer_p0", "lean4", False, "subrole"),
        ("Flag deceptive near-duplicate proof bodies before calling the formal verifier.", "lean4_trap_scorer_p0", "lean4", False, "subrole"),
        ("Perform a CVE and CWE security audit of this OAuth token handler.", "seclm_reviewer_p0", "security", False, "standard"),
        ("Review the YAML loader for vulnerability risk and triage CVSS impact.", "seclm_reviewer_p0", "security", False, "standard"),
        ("Write a read-only CWE classification report for the path-traversal advisory.", "seclm_reviewer_p0", "security", False, "subrole"),
        ("Assess exploitability of an XXE exposure without modifying source files.", "seclm_reviewer_p0", "security", False, "subrole"),
        ("Patch the C buffer overflow in the header parser to pass ASan and UBSan.", "seclm_asan_patcher_p0", "security", False, "standard"),
        ("Eliminate the use-after-free crash caught by -fsanitize=address in C.", "seclm_asan_patcher_p0", "security", False, "standard"),
        ("Add explicit bounds validation around strcpy and memcpy in the C utility.", "seclm_asan_patcher_p0", "security", False, "paraphrased"),
        ("Fix the heap allocation integer overflow in C and verify zero memory leaks.", "seclm_asan_patcher_p0", "security", False, "subrole"),
        ("Prove Rust vector push invariants with Verus requires and ensures specs.", "rust_verus_p0", "rust_verus", False, "standard"),
        ("Verify safe slice splitting in Rust using Verus and vstd proofs.", "rust_verus_p0", "rust_verus", False, "standard"),
        ("Discharge Rust arithmetic overflow obligations through SMT preconditions.", "rust_verus_p0", "rust_verus", False, "paraphrased"),
        ("Annotate the Rust binary heap with formal postconditions and loop invariants.", "rust_verus_p0", "rust_verus", False, "paraphrased"),
        ("Identify all open reading frames (ORF) and codon frequencies in this DNA strand.", "biolm_genomics_p0", "biology", False, "standard"),
        ("Analyze RNA transcript splicing variants and missense oncology biomarkers.", "biolm_genomics_p0", "biology", False, "standard"),
        ("Compute FASTA GC content and reverse-complement guide RNA off-target scores.", "biolm_genomics_p0", "biology", False, "paraphrased"),
        ("Assess frameshift pathogenicity in hereditary breast cancer exon sequencing.", "biolm_genomics_p0", "biology", False, "paraphrased"),
        ("Integrate the stiff Oregonator chemical ODE via SUNDIALS CVODE.", "physlm_sundials_p0", "physics", False, "standard"),
        ("Verify Hamiltonian conservation in a symplectic PDE time-evolution scheme.", "physlm_sundials_p0", "physics", False, "standard"),
        ("Audit Kepler two-body energy and angular momentum drift over long horizons.", "physlm_sundials_p0", "physics", False, "paraphrased"),
        ("Select implicit BDF tolerances for a stiff differential algebraic network.", "physlm_sundials_p0", "physics", False, "paraphrased"),
        ("Check unitary equivalence of two Qiskit QuantumCircuit transpilations.", "quantum_p0", "quantum", False, "standard"),
        ("Run Stim Clifford error-correction thresholds for biased cat qubits.", "quantum_p0", "quantum", False, "standard"),
        ("Synthesize CX gate identities preserving global phase on a 4-qubit QFT.", "quantum_p0", "quantum", False, "paraphrased"),
        ("Evaluate LDPC stabilizer code logical error suppression under Pauli noise.", "quantum_p0", "quantum", False, "paraphrased"),
        ("Design a Control Barrier Function safety filter for CartPole balance.", "controllm_dynamics_p0", "control", False, "standard"),
        ("Tune ControlLM MPC weights and LQR feedback for Acrobot swing-up.", "controllm_dynamics_p0", "control", False, "standard"),
        ("Verify Lyapunov stability and safe-set forward invariance under torque limits.", "controllm_dynamics_p0", "control", False, "paraphrased"),
        ("Synthesize state-feedback pole placement for a damped inverted pendulum.", "controllm_dynamics_p0", "control", False, "paraphrased"),
        ("Compute Reachy Mini Stewart platform inverse kinematics for head gaze.", "reachy_mini_jepa_p0", "robotics", False, "standard"),
        ("Verify Reachy Mini MuJoCo joint torque limits and antenna tracking stability.", "reachy_mini_jepa_p0", "robotics", False, "standard"),
        ("Log LeRobotDataset episodes from the desktop humanoid robot head daemon.", "reachy_mini_jepa_p0", "robotics", False, "paraphrased"),
        ("Validate 6-DOF leg linkage lengths across the robot head pitch-roll envelope.", "reachy_mini_jepa_p0", "robotics", False, "paraphrased"),
        ("Simulate elastoplastic crash crush-zone deformation and Mises yield stress.", "crash_elastoplastic_p0", "crash_mechanics", False, "standard"),
        ("Evaluate Crashtral finite-element plastic strain absorption on a front rail.", "crash_elastoplastic_p0", "crash_mechanics", False, "standard"),
        ("Calibrate Johnson-Cook hardening curves for dynamic impact deceleration.", "crash_elastoplastic_p0", "crash_mechanics", False, "paraphrased"),
        ("Predict structural buckling and plastic hinge energy in a B-pillar impact.", "crash_elastoplastic_p0", "crash_mechanics", False, "paraphrased"),
        # 4 OOD prompts
        ("What is the best time of year to plant lavender seedlings in Mediterranean soil?", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
        ("Outline a five-day cultural itinerary in Kyoto with museum opening hours.", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
        ("Suggest a simple vegetarian pasta sauce using roasted red peppers and walnuts.", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
        ("Explain the difference between a sonnet and a haiku with one short example.", OOD_FALLBACK_ADAPTER_ID, "ood", True, "ood"),
    ],
)


def _load_candidate_config(policy_path: Path) -> CompactRoutingHeadConfig:
    spec = importlib.util.spec_from_file_location("jx_h4_routing_policy", policy_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load policy module from {policy_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = getattr(mod, "CANDIDATE_CONFIG", None)
    if not isinstance(cfg, CompactRoutingHeadConfig):
        raise TypeError("routing_policy.py must define CANDIDATE_CONFIG: CompactRoutingHeadConfig")
    return cfg


def _domain_deltas(
    cand_eval: dict[str, Any],
    base_eval: dict[str, Any],
) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for dom, bval in base_eval["per_domain_accuracy"].items():
        cval = cand_eval["per_domain_accuracy"].get(dom, 0.0)
        deltas[dom] = round(float(cval) - float(bval), 6)
    return deltas


def run_jx_h4_cpu_campaign(
    *,
    policy_path: Path,
    results_tsv: Path,
    receipt_path: Path,
    run_hidden_vault: bool = True,
) -> dict[str, Any]:
    """Execute the full JX-H4 Stage-A (dev1 + T2b + T7) & Stage-B (single-shot vault) CPU screen."""
    specialist_count = assert_specialist_registry_invariant()
    t_start = time.perf_counter()

    # Baseline T1 (dev_slice_1) and noise control T2b (dev_slice_2)
    base_dev1 = evaluate_routing_predictor(DEV_SLICE_1, baseline_keyword_router_predict)
    base_dev2 = evaluate_routing_predictor(DEV_SLICE_2, baseline_keyword_router_predict)
    noise_floor = abs(base_dev1["accuracy"] - base_dev2["accuracy"])

    append_results_tsv(
        results_tsv,
        {
            "trial_id": "T1_baseline_keyword_dev1",
            "campaign": "JX-H4",
            "stage": "A_baseline",
            "primary_metric": f"{base_dev1['accuracy']:.4f}",
            "delta_vs_champion": "0.0000",
            "ci95_low": "",
            "ci95_high": "",
            "guard_ok": True,
            "vram_free_mib": "CPU_ONLY",
            "wall_seconds": f"{base_dev1['latency_ms_total'] / 1000.0:.4f}",
            "decision": "champion",
            "note": f"macro_f1={base_dev1['macro_f1']:.4f}, ood_fp={base_dev1['ood_false_route_rate']:.4f}",
        },
    )
    append_results_tsv(
        results_tsv,
        {
            "trial_id": "T2b_noise_control_dev2",
            "campaign": "JX-H4",
            "stage": "A_noise_control",
            "primary_metric": f"{base_dev2['accuracy']:.4f}",
            "delta_vs_champion": f"{base_dev2['accuracy'] - base_dev1['accuracy']:+.4f}",
            "ci95_low": "",
            "ci95_high": "",
            "guard_ok": True,
            "vram_free_mib": "CPU_ONLY",
            "wall_seconds": f"{base_dev2['latency_ms_total'] / 1000.0:.4f}",
            "decision": "noise_control",
            "note": f"inter_slice_noise_floor={noise_floor:.4f}",
        },
    )

    # Candidate Stage A (dev_slice_1)
    cand_cfg = _load_candidate_config(policy_path)
    t_fit0 = time.perf_counter()
    head = train_compact_routing_head(TRAIN_EXAMPLES, config=cand_cfg)
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    def _predict_cand(prompt: str) -> tuple[str, float]:
        aid, conf, _, _ = head.predict(prompt)
        return aid, conf

    cand_dev1 = evaluate_routing_predictor(DEV_SLICE_1, _predict_cand)
    dom_deltas_1 = _domain_deltas(cand_dev1, base_dev1)
    ood_guard_1 = cand_dev1["ood_false_route_rate"] <= base_dev1["ood_false_route_rate"] + 1e-12
    verdict_dev1 = evaluate_paired_bootstrap_ratchet(
        cand_dev1["per_item_correct"],
        base_dev1["per_item_correct"],
        higher_is_better=True,
        noise_floor=noise_floor,
        domain_deltas=dom_deltas_1,
        max_domain_regression=0.02,
        extra_guard_ok=ood_guard_1,
        extra_guard_reason="ood_false_route_regression",
    )

    append_results_tsv(
        results_tsv,
        {
            "trial_id": "T3_jxh4_compact_head_dev1",
            "campaign": "JX-H4",
            "stage": "A_screen",
            "primary_metric": f"{cand_dev1['accuracy']:.4f}",
            "delta_vs_champion": f"{verdict_dev1.mean_diff:+.4f}",
            "ci95_low": f"{verdict_dev1.ci95_low:+.4f}",
            "ci95_high": f"{verdict_dev1.ci95_high:+.4f}",
            "guard_ok": verdict_dev1.domain_guard_ok and verdict_dev1.extra_guard_ok,
            "vram_free_mib": "CPU_ONLY",
            "wall_seconds": f"{(fit_ms + cand_dev1['latency_ms_total']) / 1000.0:.4f}",
            "decision": verdict_dev1.decision,
            "note": f"macro_f1={cand_dev1['macro_f1']:.4f}, ece={cand_dev1['ece']:.4f}, fit_ms={fit_ms:.1f}",
        },
    )

    # T7 Confirmation on dev_slice_2
    cand_dev2 = evaluate_routing_predictor(DEV_SLICE_2, _predict_cand)
    dom_deltas_2 = _domain_deltas(cand_dev2, base_dev2)
    ood_guard_2 = cand_dev2["ood_false_route_rate"] <= base_dev2["ood_false_route_rate"] + 1e-12
    verdict_dev2 = evaluate_paired_bootstrap_ratchet(
        cand_dev2["per_item_correct"],
        base_dev2["per_item_correct"],
        higher_is_better=True,
        noise_floor=noise_floor,
        domain_deltas=dom_deltas_2,
        max_domain_regression=0.02,
        extra_guard_ok=ood_guard_2,
        extra_guard_reason="ood_false_route_regression",
    )

    append_results_tsv(
        results_tsv,
        {
            "trial_id": "T7_jxh4_confirm_dev2",
            "campaign": "JX-H4",
            "stage": "A_confirm",
            "primary_metric": f"{cand_dev2['accuracy']:.4f}",
            "delta_vs_champion": f"{verdict_dev2.mean_diff:+.4f}",
            "ci95_low": f"{verdict_dev2.ci95_low:+.4f}",
            "ci95_high": f"{verdict_dev2.ci95_high:+.4f}",
            "guard_ok": verdict_dev2.domain_guard_ok and verdict_dev2.extra_guard_ok,
            "vram_free_mib": "CPU_ONLY",
            "wall_seconds": f"{cand_dev2['latency_ms_total'] / 1000.0:.4f}",
            "decision": verdict_dev2.decision,
            "note": f"macro_f1={cand_dev2['macro_f1']:.4f}, ece={cand_dev2['ece']:.4f}",
        },
    )

    # Stage B: Single-Shot Hidden Vault (evaluated ONCE)
    stage_b_payload: dict[str, Any] | None = None
    if run_hidden_vault:
        vault = SingleShotHiddenVault("jx_h4_hidden_vault_n48", HIDDEN_VAULT_EXAMPLES)

        def _score_hidden(items: Any) -> dict[str, Any]:
            b_hid = evaluate_routing_predictor(items, baseline_keyword_router_predict)
            c_hid = evaluate_routing_predictor(items, _predict_cand)
            d_hid = _domain_deltas(c_hid, b_hid)
            ood_ok = c_hid["ood_false_route_rate"] <= b_hid["ood_false_route_rate"] + 1e-12
            v_hid = evaluate_paired_bootstrap_ratchet(
                c_hid["per_item_correct"],
                b_hid["per_item_correct"],
                higher_is_better=True,
                noise_floor=noise_floor,
                domain_deltas=d_hid,
                max_domain_regression=0.02,
                extra_guard_ok=ood_ok,
                extra_guard_reason="ood_false_route_regression",
            )
            return {
                "baseline": {k: v for k, v in b_hid.items() if k != "per_item_correct"},
                "candidate": {k: v for k, v in c_hid.items() if k != "per_item_correct"},
                "domain_deltas": d_hid,
                "verdict": v_hid.to_dict(),
            }

        stage_b_payload = vault.evaluate_once(_score_hidden)
        hv = stage_b_payload["result"]["verdict"]
        append_results_tsv(
            results_tsv,
            {
                "trial_id": "STAGE_B_hidden_vault_n48",
                "campaign": "JX-H4",
                "stage": "B_hidden_vault",
                "primary_metric": f"{hv['trial_mean']:.4f}",
                "delta_vs_champion": f"{hv['mean_diff']:+.4f}",
                "ci95_low": f"{hv['ci95_low']:+.4f}",
                "ci95_high": f"{hv['ci95_high']:+.4f}",
                "guard_ok": hv["domain_guard_ok"] and hv["extra_guard_ok"],
                "vram_free_mib": "CPU_ONLY",
                "wall_seconds": f"{time.perf_counter() - t_start:.4f}",
                "decision": hv["decision"],
                "note": f"vault_sha256={stage_b_payload['vault_sha256'][:16]}",
            },
        )

    top_features_sample = {
        aid: head.inspect_top_features(aid, top_k=5)
        for aid in sorted(JEPA_X_SPECIALIST_REGISTRY.keys())[:4]
    }

    overall_promoted = (
        verdict_dev1.decision == "keep"
        and verdict_dev2.decision == "keep"
        and (stage_b_payload is not None and stage_b_payload["result"]["verdict"]["decision"] == "keep")
    )

    receipt: dict[str, Any] = {
        "schema": "hivemind.autoresearch_verify.jx_h4.v1",
        "campaign": "JX-H4",
        "device": "CPU_ONLY",
        "gcp_cost_usd": 0.0,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "specialist_registry_count": specialist_count,
        "policy_file": str(policy_path.relative_to(REPO_ROOT)),
        "policy_sha256": file_sha256(policy_path),
        "judge_sha256": file_sha256(Path(__file__).resolve()),
        "candidate_config": cand_cfg.to_dict(),
        "train_n": len(TRAIN_EXAMPLES),
        "fit_ms": round(fit_ms, 3),
        "inter_slice_noise_floor": round(noise_floor, 6),
        "stage_a_dev1": {
            "baseline": {k: v for k, v in base_dev1.items() if k != "per_item_correct"},
            "candidate": {k: v for k, v in cand_dev1.items() if k != "per_item_correct"},
            "domain_deltas": dom_deltas_1,
            "verdict": verdict_dev1.to_dict(),
        },
        "stage_a_confirm_dev2": {
            "baseline": {k: v for k, v in base_dev2.items() if k != "per_item_correct"},
            "candidate": {k: v for k, v in cand_dev2.items() if k != "per_item_correct"},
            "domain_deltas": dom_deltas_2,
            "verdict": verdict_dev2.to_dict(),
        },
        "stage_b_hidden_vault": stage_b_payload,
        "inspectable_top_features_sample": top_features_sample,
        "overall_status": "MET" if overall_promoted else "NOT_MET",
        "wall_seconds": round(time.perf_counter() - t_start, 4),
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run JX-H4 AutoResearch-Verify CPU screen.")
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path(__file__).resolve().parent / "routing_policy.py",
        help="Path to the single mutable routing_policy.py file.",
    )
    parser.add_argument(
        "--results-tsv",
        type=Path,
        default=REPO_ROOT / "artifacts" / "experiments" / "results_jx_h4_cpu.tsv",
        help="Append-only TSV log path.",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=REPO_ROOT / "artifacts" / "experiments" / "E_AUTORESEARCH_JXH4_CPU_SCREEN_2026-12-20.json",
        help="Output JSON receipt path.",
    )
    parser.add_argument(
        "--skip-hidden-vault",
        action="store_true",
        help="Skip Stage-B single-shot hidden vault during intermediate Stage-A screening.",
    )
    args = parser.parse_args(argv)
    receipt = run_jx_h4_cpu_campaign(
        policy_path=args.policy.resolve(),
        results_tsv=args.results_tsv.resolve(),
        receipt_path=args.receipt.resolve(),
        run_hidden_vault=not args.skip_hidden_vault,
    )
    print(
        json.dumps(
            {
                "overall_status": receipt["overall_status"],
                "dev1_base": receipt["stage_a_dev1"]["baseline"]["accuracy"],
                "dev1_cand": receipt["stage_a_dev1"]["candidate"]["accuracy"],
                "dev1_ci95": [
                    receipt["stage_a_dev1"]["verdict"]["ci95_low"],
                    receipt["stage_a_dev1"]["verdict"]["ci95_high"],
                ],
                "dev2_base": receipt["stage_a_confirm_dev2"]["baseline"]["accuracy"],
                "dev2_cand": receipt["stage_a_confirm_dev2"]["candidate"]["accuracy"],
                "hidden_base": (
                    receipt["stage_b_hidden_vault"]["result"]["baseline"]["accuracy"]
                    if receipt["stage_b_hidden_vault"]
                    else None
                ),
                "hidden_cand": (
                    receipt["stage_b_hidden_vault"]["result"]["candidate"]["accuracy"]
                    if receipt["stage_b_hidden_vault"]
                    else None
                ),
                "receipt": str(args.receipt),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
