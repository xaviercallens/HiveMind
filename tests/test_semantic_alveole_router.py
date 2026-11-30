# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Deterministic CPU tests for DAILY-C1-S4: compact paired-view JEPA semantic Alveole router."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from hivemind.jepa.nullspace_jepa_rescuer import compute_payload_sha256
from hivemind.jepa.semantic_alveole_router import (
    DEFAULT_ALVEOLE_DOMAINS,
    DEFAULT_FALLBACK_ALVEOLE,
    SEMANTIC_BENCHMARK_RECEIPT_OBJECT,
    SEMANTIC_ROUTER_SCHEMA,
    SEMANTIC_ROUTING_RECEIPT_OBJECT,
    CompactPairedViewJepaRouter,
    SemanticAlveoleRouterConfig,
    benchmark_jepa_vs_keyword_router,
    calibrate_router_temperature,
    calibrate_router_temperature_from_prompts,
    compute_calibration_metrics,
    compute_routing_entropy,
    extract_prompt_feature_matrix,
    extract_prompt_features,
    fit_paired_view_jepa_router,
    fit_paired_view_jepa_router_from_prompts,
    keyword_route_alveole,
    verify_routing_receipt_provenance,
)
from hivemind.jepa.spec import JepaSpec
from hivemind.security.owner_order_guardrail import (
    RequestIntentCategory,
    classify_request_intent,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

try:
    from gwaya.ast_audit import ZeroStubAudit
except ImportError:
    ZeroStubAudit = None


class _FallbackAuditResult:
    """CI-safe AST stub audit outcome when optional ``gwaya`` is absent."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = tuple(violations)
        self.is_clean = len(violations) == 0


class _FallbackZeroStubAudit:
    """CI-safe AST stub checker mirroring ``ZeroStubAudit.audit_python_code``."""

    def audit_python_code(self, code: str) -> _FallbackAuditResult:
        tree = ast.parse(code)
        violations: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stmts = [
                    s
                    for s in node.body
                    if not (
                        isinstance(s, ast.Expr)
                        and isinstance(s.value, ast.Constant)
                        and isinstance(s.value.value, str)
                    )
                ]
                if not stmts or (len(stmts) == 1 and isinstance(stmts[0], ast.Pass)):
                    violations.append(f"stub function: {node.name}")
        return _FallbackAuditResult(violations)


REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_PATH = REPO_ROOT / "src" / "hivemind" / "jepa" / "semantic_alveole_router.py"
TEST_PATH = Path(__file__).resolve()
LEDGER_DOC_PATH = REPO_ROOT / "docs" / "DAILY_ROADMAP_PAPER_LEDGER.md"
EXPECTED_AGPL_HEADER = "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
STATIC_MS_RE = re.compile(r"\d[\d.,]*\s?ms\b")


@pytest.fixture(autouse=True, scope="module")
def _cpu_single_thread() -> Any:
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def _load_gatekeeper() -> Any:
    spec = importlib.util.spec_from_file_location("pr_gatekeeper", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_training_pairs() -> tuple[list[str], list[str], list[str]]:
    """Deterministic paired (user prompt, winning Alveole, specialist view description) training set."""
    rows: list[tuple[str, str, str]] = [
        (
            "Write a Python decorator and lazy generator function to stream CSV rows with list comprehensions",
            "code_python",
            "Specialist software engineering in Python generators, decorators, iterators, and typed collections",
        ),
        (
            "Refactor a recursive dictionary flattening routine and add unit fixtures for edge cases",
            "code_python",
            "Clean recursive data structure refactoring, dictionary traversal, and deterministic unit fixtures",
        ),
        (
            "Implement an asynchronous coroutine queue worker with type hints and context manager cleanup",
            "code_python",
            "Async coroutine worker pools, strict type annotations, and safe context manager resource release",
        ),
        (
            "Debug a mutable default list argument bug in a class method returning nested iterators",
            "code_python",
            "Fixing mutable default arguments, iterator state isolation, and class method debugging",
        ),
        (
            "Compute the eigenvalues and spectral decomposition of a symmetric real matrix",
            "math_reasoning",
            "Linear algebra spectral decomposition, orthogonal eigenvectors, and symmetric operators",
        ),
        (
            "Evaluate a definite contour integral by residue calculus and Cauchy bounds",
            "math_reasoning",
            "Complex contour integration, residue analysis, and rigorous analytic upper bounds",
        ),
        (
            "Prove convergence of a geometric recurrence series and bound the truncation remainder",
            "math_reasoning",
            "Infinite series convergence proofs, recurrence asymptotics, and truncation remainder bounds",
        ),
        (
            "Solve a coupled linear recurrence relation using diagonalization and characteristic roots",
            "math_reasoning",
            "Diagonalization of linear recurrences, characteristic polynomial roots, and closed-form solutions",
        ),
        (
            "Integrate an N-body planetary orbit with a symplectic velocity-Verlet integrator conserving energy",
            "physics_sim",
            "Symplectic orbital mechanics, N-body trajectory integration, and Hamiltonian energy conservation",
        ),
        (
            "Simulate incompressible fluid vorticity and boundary layer shear via Navier-Stokes conservation",
            "physics_sim",
            "Computational fluid dynamics, vorticity transport, boundary shear, and momentum conservation",
        ),
        (
            "Calculate orbital transit timing variations and gravitational angular momentum conservation",
            "physics_sim",
            "Astrophysical transit timing dynamics, orbital perturbation, and conserved angular momentum",
        ),
        (
            "Model relativistic geodesic trajectories and conserved phase-space energy around compact stars",
            "physics_sim",
            "Relativistic geodesic simulation, compact-star curvature, and phase-space energy invariants",
        ),
        (
            "Resolve a Rust borrow checker lifetime conflict when mutating slices behind smart pointers",
            "systems_rust",
            "Systems programming ownership lifetimes, mutable slice borrowing, and zero-cost memory safety",
        ),
        (
            "Design a zero-copy lock-free ring buffer with ownership transfer and Send Sync bounds",
            "systems_rust",
            "Lock-free zero-copy ring buffers, ownership transfer semantics, and thread-safe concurrency bounds",
        ),
        (
            "Eliminate multi-thread data races using atomic compare-exchange and Arc mutex guards",
            "systems_rust",
            "Atomic compare-exchange synchronization, thread race prevention, and safe mutex guards",
        ),
        (
            "Write a memory-safe zero-allocation SIMD parser with explicit slice lifetimes and Result errors",
            "systems_rust",
            "Zero-allocation SIMD parsing, explicit slice lifetime annotations, and exhaustive error handling",
        ),
        (
            "Audit an authentication gateway against SQL injection, credential replay, and SSRF bypasses",
            "cyber_sec",
            "Application security auditing, credential replay defense, and strict gateway egress filtering",
        ),
        (
            "Harden asymmetric signature verification and constant-time HMAC digests against timing side-channels",
            "cyber_sec",
            "Cryptographic signature verification, constant-time digest comparison, and side-channel hardening",
        ),
        (
            "Detect unauthorized sandbox escape probes, lateral movement, and secret exfiltration beacons",
            "cyber_sec",
            "Sandbox boundary enforcement, lateral movement detection, and exfiltration beacon prevention",
        ),
        (
            "Validate untrusted webhook headers and enforce strict allowlist isolation against spoofing",
            "cyber_sec",
            "Untrusted header validation, anti-spoofing normalization, and strict allowlist isolation",
        ),
        (
            "Analyze protein folding confidence and residue binding pockets across homologous enzymes",
            "bio_med",
            "Structural biology folding confidence, homologous residue pockets, and macromolecular binding",
        ),
        (
            "Compare clinical cohort dosage pharmacokinetics and adverse event biomarkers in oncology",
            "bio_med",
            "Clinical pharmacology dosage curves, pharmacokinetics modeling, and patient cohort biomarkers",
        ),
        (
            "Evaluate genetic variant pathogenicity and allele frequency expression across tissue biopsies",
            "bio_med",
            "Genomic variant pathogenicity scoring, allele expression profiling, and tissue biopsy curation",
        ),
        (
            "Predict ligand receptor affinity and metabolic clearance in cellular signaling pathways",
            "bio_med",
            "Cellular receptor-ligand binding affinity, metabolic clearance, and biomedical signaling pathways",
        ),
        (
            "Formalize an inductive Lean 4 theorem proving commutativity of natural addition with zero sorry holes",
            "formal_lean4",
            "Machine-checked formal theorem proving, inductive commutativity, and complete kernel proofs",
        ),
        (
            "Discharge an arithmetic inequality goal in Mathlib using linear decidability and rewriting rules",
            "formal_lean4",
            "Automated proof goal discharge, linear arithmetic decidability, and equational rewriting",
        ),
        (
            "Construct a dependent type soundness proof verifying idempotent matrix projection without axioms",
            "formal_lean4",
            "Dependent type soundness verification, idempotent algebraic projections, and axiom-free proofs",
        ),
        (
            "Verify structural induction over finite lists with explicit term-mode witness elimination",
            "formal_lean4",
            "Structural induction over finite lists, term-mode witness construction, and formal verification",
        ),
    ]
    prompts = [r[0] for r in rows]
    labels = [r[1] for r in rows]
    descs = [r[2] for r in rows]
    return prompts, labels, descs


def _build_paraphrased_eval_set() -> tuple[list[str], list[str]]:
    """Held-out paraphrased prompts containing ZERO literal keywords from DEFAULT_KEYWORD_ALVEOLE_RULES."""
    pairs: list[tuple[str, str]] = [
        (
            "Build a lazy generator decorator that flattens nested dictionaries with clean type hints",
            "code_python",
        ),
        (
            "Fix a mutable default list argument bug inside a recursive coroutine context manager",
            "code_python",
        ),
        (
            "Find the spectral decomposition and characteristic roots of a symmetric linear operator",
            "math_reasoning",
        ),
        (
            "Bound the truncation remainder of a convergent geometric recurrence series",
            "math_reasoning",
        ),
        (
            "Conserve total orbital energy and angular momentum in an N-body velocity-Verlet trajectory simulation",
            "physics_sim",
        ),
        (
            "Compute fluid vorticity shear and geodesic phase-space conservation around compact stars",
            "physics_sim",
        ),
        (
            "Fix a slice lifetime ownership conflict in a memory-safe zero-copy ring buffer parser",
            "systems_rust",
        ),
        (
            "Prevent multi-thread data races using atomic compare-exchange and Send Sync mutex guards",
            "systems_rust",
        ),
        (
            "Prevent timing side-channels in constant-time HMAC signature verification and credential replay",
            "cyber_sec",
        ),
        (
            "Block sandbox escape probes, header spoofing, and secret exfiltration with strict allowlist isolation",
            "cyber_sec",
        ),
        (
            "Assess residue binding pocket affinity and folding confidence across homologous cellular receptors",
            "bio_med",
        ),
        (
            "Quantify dosage pharmacokinetics, adverse biomarkers, and variant pathogenicity in tissue cohorts",
            "bio_med",
        ),
        (
            "Formalize a structural induction soundness proof over finite lists with explicit term-mode witnesses",
            "formal_lean4",
        ),
        (
            "Verify idempotent projection commutativity via dependent type rewriting with zero unfinished holes",
            "formal_lean4",
        ),
    ]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _build_ood_prompts() -> list[str]:
    return [
        "Suggest a slow-fermented sourdough loaf schedule for Sunday breakfast with warm butter",
        "Which scenic coastal hiking trail in Provence has shade and picnic tables in June",
        "Recommend acoustic guitar chord progressions for a calm campfire ballad",
        "How should I prune tomato vines and basil leaves on a sunny balcony planter",
        "Pick a lighthearted comedy movie and homemade popcorn seasoning for Friday evening",
        "What luggage packing checklist works best for a rainy weekend train trip",
    ]


def test_s1_paired_view_jepa_beats_brittle_keyword_routing_on_paraphrases() -> None:
    """S1: Paired-view JEPA router significantly beats brittle keyword routing on paraphrased prompts."""
    train_prompts, train_labels, train_descs = _build_training_pairs()
    eval_prompts, eval_labels = _build_paraphrased_eval_set()
    ood_prompts = _build_ood_prompts()

    cfg = SemanticAlveoleRouterConfig(
        feature_dim=256,
        temperature=0.15,
        ridge_lambda=0.25,
        max_normalized_entropy=0.85,
        min_cosine_similarity=0.20,
    )
    router = fit_paired_view_jepa_router_from_prompts(
        train_prompts,
        train_labels,
        alveole_names=DEFAULT_ALVEOLE_DOMAINS,
        target_descriptions=train_descs,
        config=cfg,
    )
    router_replay = fit_paired_view_jepa_router_from_prompts(
        train_prompts,
        train_labels,
        alveole_names=DEFAULT_ALVEOLE_DOMAINS,
        target_descriptions=train_descs,
        config=cfg,
    )
    assert router.is_frozen is True
    assert router.input_dim == 256
    assert router.num_alveoles == len(DEFAULT_ALVEOLE_DOMAINS)
    assert router.latent_dim == len(DEFAULT_ALVEOLE_DOMAINS) + 24
    assert router.router_sha256 == router_replay.router_sha256
    assert router.prototype_isotropy["passed"] is True
    assert router.prototype_isotropy["normalized_rankme"] > 0.80
    assert router.prototype_isotropy["one_minus_cosine"] > 0.80

    # Also exercise inferred alveole_names, center=False target view, and hash-deterministic JepaSpec dropout
    cfg_drop = SemanticAlveoleRouterConfig(
        feature_dim=128,
        jepa_spec=JepaSpec(mode="pairs", lam=1.0, stopgrad=True, center=False, dropout=0.25, seed=19),
    )
    r_drop_a = fit_paired_view_jepa_router_from_prompts(
        train_prompts, train_labels, target_descriptions=train_descs, config=cfg_drop, step=3
    )
    r_drop_b = fit_paired_view_jepa_router_from_prompts(
        train_prompts, train_labels, target_descriptions=train_descs, config=cfg_drop, step=3
    )
    assert r_drop_a.router_sha256 == r_drop_b.router_sha256
    assert DEFAULT_FALLBACK_ALVEOLE in r_drop_a.alveole_names

    # Benchmark against brittle keyword routing on paraphrased prompts
    bench = benchmark_jepa_vs_keyword_router(router, eval_prompts, eval_labels, ood_prompts=ood_prompts)
    bench_replay = benchmark_jepa_vs_keyword_router(router, eval_prompts, eval_labels, ood_prompts=ood_prompts)
    assert bench["object"] == SEMANTIC_BENCHMARK_RECEIPT_OBJECT
    assert bench["schema"] == SEMANTIC_ROUTER_SCHEMA
    assert bench["benchmark_sha256"] == bench_replay["benchmark_sha256"]
    assert bench["keyword_accuracy"] == 0.0
    assert bench["jepa_accuracy"] >= 0.85
    assert bench["accuracy_gain_pts"] >= 85.0
    assert bench["jepa_only_wins"] >= 12
    assert bench["keyword_only_wins"] == 0
    assert bench["exact_mcnemar_p"] < 0.001
    assert bench["ood_fallback_rate"] == 1.0
    assert bench["mean_entropy_ood"] is not None
    assert bench["mean_entropy_in_domain"] < bench["mean_entropy_ood"]
    assert bench["prototype_isotropy_passed"] is True

    # Confirm literal keyword prompts still work on keyword_route_alveole and benchmark without OOD
    assert keyword_route_alveole("Run pytest on pytorch code") == "code_python"
    assert keyword_route_alveole("Unrelated weekend travel plan") == DEFAULT_FALLBACK_ALVEOLE
    bench_no_ood = benchmark_jepa_vs_keyword_router(router, eval_prompts, eval_labels)
    assert bench_no_ood["n_ood"] == 0 and bench_no_ood["ood_fallback_rate"] is None


def test_s2_temperature_calibration_improves_nll_ece_and_preserves_ranking() -> None:
    """S2: Deterministic CPU softmax temperature calibration improves NLL/ECE while preserving ranking."""
    train_prompts, train_labels, _ = _build_training_pairs()
    cal_prompts, cal_labels = _build_paraphrased_eval_set()

    # Overconfident uncalibrated router (tau = 0.01) calibrated from prompts
    cfg_hot = SemanticAlveoleRouterConfig(feature_dim=256, temperature=0.01)
    router_hot = fit_paired_view_jepa_router_from_prompts(
        train_prompts, train_labels, alveole_names=DEFAULT_ALVEOLE_DOMAINS, config=cfg_hot
    )
    cal_router_hot, rep_hot = calibrate_router_temperature_from_prompts(router_hot, cal_prompts, cal_labels)
    cal_router_hot_2, rep_hot_2 = calibrate_router_temperature_from_prompts(router_hot, cal_prompts, cal_labels)
    assert rep_hot.calibration_sha256 == rep_hot_2.calibration_sha256
    assert cal_router_hot.router_sha256 == cal_router_hot_2.router_sha256
    assert cal_router_hot.router_sha256 != router_hot.router_sha256
    assert rep_hot.rank_preserved is True
    assert rep_hot.post_accuracy == rep_hot.pre_accuracy
    assert isinstance(rep_hot.to_dict()["calibrated_temperature"], float)

    # Underconfident uncalibrated router (tau = 3.5) calibrated on numeric feature vectors
    cfg_cold = SemanticAlveoleRouterConfig(feature_dim=256, temperature=3.5)
    router_cold = fit_paired_view_jepa_router_from_prompts(
        train_prompts, train_labels, alveole_names=DEFAULT_ALVEOLE_DOMAINS, config=cfg_cold
    )
    cal_feats = extract_prompt_feature_matrix(cal_prompts, feature_dim=256)
    cal_router_cold, rep_cold = calibrate_router_temperature(router_cold, cal_feats, cal_labels)
    assert rep_cold.rank_preserved is True
    assert rep_cold.post_accuracy == rep_cold.pre_accuracy
    assert rep_cold.calibrated_temperature < 1.0
    assert rep_cold.post_nll < rep_cold.pre_nll - 0.5
    assert rep_cold.post_ece < rep_cold.pre_ece
    assert rep_cold.post_brier < rep_cold.pre_brier
    assert cal_router_cold.config.temperature == pytest.approx(rep_cold.calibrated_temperature)

    # Synthetic numeric calibration with mixed-correctness logits proving interior optimum beats overconfident tau=0.02
    gen = torch.Generator(device="cpu").manual_seed(2026)
    d_in = 24
    domains = ("code_python", "math_reasoning", "physics_sim", "general_chat")
    centers = torch.linalg.qr(torch.randn((d_in, len(domains)), generator=gen, dtype=torch.float64))[0].T
    x_tr_list, y_tr_list = [], []
    x_cal_list, y_cal_list = [], []
    for idx, dom in enumerate(domains):
        for _ in range(8):
            v = centers[idx] + 0.15 * torch.randn(d_in, generator=gen, dtype=torch.float64)
            x_tr_list.append(v / torch.linalg.vector_norm(v))
            y_tr_list.append(dom)
        for j in range(6):
            # Include one ambiguous/noisy calibration sample per class so tau=0.02 incurs severe overconfidence NLL
            other = (idx + 1) % len(domains)
            v = (0.45 * centers[idx] + 0.55 * centers[other]) if j == 0 else (centers[idx] + 0.35 * torch.randn(d_in, generator=gen, dtype=torch.float64))
            x_cal_list.append(v / torch.linalg.vector_norm(v))
            y_cal_list.append(dom)
    r_num = fit_paired_view_jepa_router(
        torch.stack(x_tr_list),
        y_tr_list,
        alveole_names=domains,
        config=SemanticAlveoleRouterConfig(temperature=0.02),
    )
    _, rep_num = calibrate_router_temperature(r_num, torch.stack(x_cal_list), y_cal_list)
    assert rep_num.rank_preserved is True
    assert rep_num.calibrated_temperature > 0.05
    assert rep_num.post_nll < rep_num.pre_nll
    assert rep_num.post_ece < rep_num.pre_ece


def test_s3_ood_entropy_and_similarity_fallback_safety_to_general_chat() -> None:
    """S3: OOD prompts, kernel-orthogonal vectors, zero-norm inputs, and low margins fall back safely."""
    train_prompts, train_labels, _ = _build_training_pairs()
    ood_prompts = _build_ood_prompts()
    router = fit_paired_view_jepa_router_from_prompts(
        train_prompts,
        train_labels,
        alveole_names=DEFAULT_ALVEOLE_DOMAINS,
        config=SemanticAlveoleRouterConfig(
            feature_dim=256,
            temperature=0.15,
            max_normalized_entropy=0.85,
            min_cosine_similarity=0.20,
        ),
    )

    # 3a. Unrelated OOD text prompts fall back to general_chat with high entropy / low similarity
    ood_receipts = router.route_batch_prompts(ood_prompts)
    for rec in ood_receipts:
        assert rec.fallback_triggered is True
        assert rec.selected_alveole == DEFAULT_FALLBACK_ALVEOLE
        assert len(rec.fallback_reasons) >= 1
        assert rec.dispatch_weights[DEFAULT_FALLBACK_ALVEOLE] == 1.0
        assert verify_routing_receipt_provenance(rec) is True

    # 3b. Empty / punctuation-only prompts and zero-norm numeric vectors trigger zero_norm_input safely
    for empty_prompt in ("", "   ", "!!! ??? ... ---"):
        rec_empty = router.route_prompt(empty_prompt)
        assert rec_empty.fallback_triggered is True
        assert "zero_norm_input" in rec_empty.fallback_reasons
        assert "high_routing_entropy" in rec_empty.fallback_reasons
        assert rec_empty.selected_alveole == DEFAULT_FALLBACK_ALVEOLE
        assert rec_empty.normalized_entropy == pytest.approx(1.0, abs=1e-9)
        assert verify_routing_receipt_provenance(rec_empty) is True

    rec_zero_vec = router.route_features(torch.zeros(256, dtype=torch.float64))
    assert rec_zero_vec.fallback_triggered is True
    assert "zero_norm_input" in rec_zero_vec.fallback_reasons
    assert rec_zero_vec.selected_alveole == DEFAULT_FALLBACK_ALVEOLE

    # 3c. Vector strictly orthogonal to specialist prototype weights triggers OOD fallback
    w_proto = router.prompt_proj[: router.num_alveoles]
    _, _, vh = torch.linalg.svd(w_proto, full_matrices=True)
    ker_vec = vh[-1]  # strictly in ker(W_proto), unit norm
    rec_ker = router.route_features(ker_vec)
    assert rec_ker.fallback_triggered is True
    assert rec_ker.selected_alveole == DEFAULT_FALLBACK_ALVEOLE
    assert rec_ker.top1_cosine < 0.05
    assert rec_ker.normalized_entropy > 0.99

    # 3d. Zero-output encoder projection triggers zero_norm_input gracefully
    zero_proj_router = CompactPairedViewJepaRouter(
        alveole_names=("code_python", "general_chat"),
        prompt_proj=torch.zeros((2, 8), dtype=torch.float64),
        prompt_bias=torch.zeros(2, dtype=torch.float64),
        alveole_prototypes=torch.eye(2, dtype=torch.float64),
        latent_center=torch.zeros(2, dtype=torch.float64),
    )
    rec_zproj = zero_proj_router.route_features([1.0] + [0.0] * 7)
    assert rec_zproj.fallback_triggered is True
    assert "zero_norm_input" in rec_zproj.fallback_reasons
    assert rec_zproj.selected_alveole == "general_chat"

    # 3e. Low top-2 margin guard on ambiguous equal blend of two prototypes
    ambig_router = CompactPairedViewJepaRouter(
        alveole_names=("code_python", "math_reasoning", "general_chat"),
        prompt_proj=torch.eye(3, dtype=torch.float64),
        prompt_bias=torch.zeros(3, dtype=torch.float64),
        alveole_prototypes=torch.eye(3, dtype=torch.float64),
        latent_center=torch.zeros(3, dtype=torch.float64),
        config=SemanticAlveoleRouterConfig(
            temperature=0.10,
            max_normalized_entropy=0.99,
            min_cosine_similarity=0.10,
            min_top2_margin=0.15,
        ),
    )
    rec_ambig = ambig_router.route_features([0.71, 0.70, 0.0])
    assert rec_ambig.fallback_triggered is True
    assert "low_top2_margin" in rec_ambig.fallback_reasons
    assert rec_ambig.selected_alveole == "general_chat"
    assert verify_routing_receipt_provenance(rec_ambig) is True


def test_s4_simplex_routing_weights_and_deterministic_sha256_receipts() -> None:
    """S4: Exact simplex conservation, order preservation, privacy-preserving hashes, and receipt tamper checks."""
    # Exact D_in == K case (residual_dim=0 and residual_scale=0.0 paths)
    x_small = torch.eye(4, dtype=torch.float64).repeat(2, 1)
    y_small = ["code_python", "math_reasoning", "formal_lean4", "general_chat"] * 2
    r_small = fit_paired_view_jepa_router(
        x_small,
        y_small,
        alveole_names=("code_python", "math_reasoning", "formal_lean4", "general_chat"),
        residual_dim=0,
        residual_scale=0.0,
    )
    assert r_small.latent_dim == 4
    # Also cover residual_dim > 0 when null_dim == 0 (D_in == K == rank_w)
    r_fullrank = fit_paired_view_jepa_router(
        x_small,
        y_small,
        alveole_names=("code_python", "math_reasoning", "formal_lean4", "general_chat"),
        residual_dim=8,
        residual_scale=0.5,
    )
    assert r_fullrank.latent_dim == 4

    batch_receipts = r_small.route_batch_features(x_small[:4])
    assert len(batch_receipts) == 4
    for expected_dom, rec in zip(y_small[:4], batch_receipts, strict=True):
        assert rec.selected_alveole == expected_dom
        assert rec.fallback_triggered is False
        assert sum(rec.routing_weights.values()) == pytest.approx(1.0, abs=1e-12)
        assert sum(rec.dispatch_weights.values()) == pytest.approx(1.0, abs=1e-12)
        assert all(w >= 0.0 for w in rec.routing_weights.values())
        assert all(w >= 0.0 for w in rec.dispatch_weights.values())
        assert rec.dispatch_weights == rec.routing_weights
        assert len(rec.top_k_candidates) == 2
        assert rec.top_k_candidates[0]["alveole"] == expected_dom
        assert verify_routing_receipt_provenance(rec) is True
        assert verify_routing_receipt_provenance(rec.to_dict()) is True

    # Strict order preservation between cosine similarity and routing probability weights
    rec_skew = r_small.route_features([0.80, 0.50, 0.25, 0.05])
    ordered_by_cos = sorted(rec_skew.cosine_similarities.items(), key=lambda kv: -kv[1])
    ordered_by_w = sorted(rec_skew.routing_weights.items(), key=lambda kv: -kv[1])
    assert [k for k, _ in ordered_by_cos] == [k for k, _ in ordered_by_w]
    assert rec_skew.routing_weights["code_python"] > rec_skew.routing_weights["math_reasoning"]
    assert rec_skew.routing_weights["math_reasoning"] > rec_skew.routing_weights["formal_lean4"]
    assert rec_skew.routing_weights["formal_lean4"] > rec_skew.routing_weights["general_chat"]

    # Privacy-preserving prompt_sha256: raw prompt never appears in receipt JSON
    secret_prompt = "Formalize structural induction soundness proof over finite lists for private audit"
    train_prompts, train_labels, _ = _build_training_pairs()
    text_router = fit_paired_view_jepa_router_from_prompts(
        train_prompts, train_labels, alveole_names=DEFAULT_ALVEOLE_DOMAINS
    )
    r_p1 = text_router.route_prompt(secret_prompt)
    r_p2 = text_router.route_prompt(secret_prompt)
    assert r_p1.receipt_sha256 == r_p2.receipt_sha256
    assert r_p1.prompt_sha256 == hashlib.sha256(secret_prompt.encode("utf-8")).hexdigest()
    assert "private audit" not in str(r_p1.to_dict())
    assert r_p1.object == SEMANTIC_ROUTING_RECEIPT_OBJECT
    assert r_p1.schema == SEMANTIC_ROUTER_SCHEMA
    assert verify_routing_receipt_provenance(r_p1) is True

    # Entropy edge case for singleton simplex
    assert compute_routing_entropy([1.0]) == (0.0, 0.0)

    # Provenance verification tamper & schema rejection checks
    base_dict = r_p1.to_dict()

    def _resign(patch: dict[str, Any]) -> dict[str, Any]:
        obj = {k: v for k, v in base_dict.items() if k != "receipt_sha256"}
        obj.update(patch)
        obj["receipt_sha256"] = compute_payload_sha256(obj)
        return obj

    assert verify_routing_receipt_provenance("not_a_receipt") is False  # type: ignore[arg-type]
    assert verify_routing_receipt_provenance(dict(base_dict, object="wrong")) is False
    assert verify_routing_receipt_provenance(dict(base_dict, schema="wrong")) is False
    assert verify_routing_receipt_provenance(dict(base_dict, receipt_sha256="short")) is False
    assert verify_routing_receipt_provenance(dict(base_dict, selected_alveole="code_python")) is False
    assert verify_routing_receipt_provenance(dict(base_dict, temperature=float("nan"))) is False
    assert verify_routing_receipt_provenance(_resign({"cosine_similarities": {"only_one": 0.9}})) is False
    assert verify_routing_receipt_provenance(_resign({"routing_weights": {"bad": 1.0}})) is False
    bad_w_bool = dict(base_dict["routing_weights"], code_python=True)
    assert verify_routing_receipt_provenance(_resign({"routing_weights": bad_w_bool})) is False
    bad_w_neg = dict(base_dict["routing_weights"], code_python=-0.5)
    assert verify_routing_receipt_provenance(_resign({"routing_weights": bad_w_neg})) is False
    bad_w_sum = {k: 0.5 for k in base_dict["routing_weights"]}
    assert verify_routing_receipt_provenance(_resign({"routing_weights": bad_w_sum})) is False
    assert verify_routing_receipt_provenance(_resign({"dispatch_weights": bad_w_sum})) is False
    assert verify_routing_receipt_provenance(_resign({"temperature": -0.1})) is False
    assert verify_routing_receipt_provenance(_resign({"normalized_entropy": 1.5})) is False
    assert verify_routing_receipt_provenance(_resign({"fallback_triggered": "yes"})) is False
    assert verify_routing_receipt_provenance(_resign({"selected_alveole": "unknown_dom"})) is False
    assert verify_routing_receipt_provenance(_resign({"fallback_triggered": True, "fallback_reasons": []})) is False
    assert (
        verify_routing_receipt_provenance(
            _resign({"fallback_triggered": False, "fallback_reasons": ["high_routing_entropy"]})
        )
        is False
    )


def test_s5_validation_boundaries_and_repository_compliance_gates() -> None:
    """S5: Exhaustive input/boundary validation and full HiveMind compliance gates."""
    # Config validation
    with pytest.raises(ValueError):
        SemanticAlveoleRouterConfig(fallback_alveole="   ")
    with pytest.raises(TypeError):
        SemanticAlveoleRouterConfig(temperature=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SemanticAlveoleRouterConfig(temperature=0.0)
    with pytest.raises(ValueError):
        SemanticAlveoleRouterConfig(temperature=float("nan"))
    with pytest.raises(ValueError):
        SemanticAlveoleRouterConfig(max_normalized_entropy=1.5)
    with pytest.raises(ValueError):
        SemanticAlveoleRouterConfig(min_top2_margin=-0.1)
    with pytest.raises(TypeError):
        SemanticAlveoleRouterConfig(top_k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SemanticAlveoleRouterConfig(top_k=0)
    with pytest.raises(ValueError):
        SemanticAlveoleRouterConfig(char_ngram_range=(3,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SemanticAlveoleRouterConfig(char_ngram_range=(5, 3))
    with pytest.raises(TypeError):
        SemanticAlveoleRouterConfig(jepa_spec="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SemanticAlveoleRouterConfig(jepa_spec=JepaSpec(mode="stp"))

    # Feature extraction validation
    with pytest.raises(TypeError):
        extract_prompt_features(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        extract_prompt_features("hello", char_ngram_range=(2,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        extract_prompt_feature_matrix([])
    with pytest.raises(ValueError):
        extract_prompt_feature_matrix("not_a_list")  # type: ignore[arg-type]

    # Entropy & calibration metrics validation
    with pytest.raises(TypeError):
        compute_routing_entropy("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_routing_entropy(["bad"])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        compute_routing_entropy(torch.ones(2, dtype=torch.long))
    with pytest.raises(ValueError):
        compute_routing_entropy(torch.empty(0, dtype=torch.float64))
    with pytest.raises(ValueError):
        compute_routing_entropy(torch.ones((2, 2), dtype=torch.float64))
    with pytest.raises(ValueError):
        compute_routing_entropy([float("nan"), 1.0])
    with pytest.raises(ValueError):
        compute_routing_entropy([-0.2, 1.2])
    with pytest.raises(ValueError):
        compute_routing_entropy([0.4, 0.4])

    with pytest.raises(ValueError):
        compute_calibration_metrics([[0.8, 0.2]], [0, 1], temperature=0.5)
    with pytest.raises(ValueError):
        compute_calibration_metrics([[0.8, 0.2]], [5], temperature=0.5)

    # Router constructor & routing validation
    with pytest.raises(TypeError):
        CompactPairedViewJepaRouter(
            alveole_names=("code_python", "general_chat"),
            prompt_proj=torch.eye(2),
            prompt_bias=torch.zeros(2),
            alveole_prototypes=torch.eye(2),
            latent_center=torch.zeros(2),
            config="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        CompactPairedViewJepaRouter(
            alveole_names=("general_chat",),
            prompt_proj=torch.eye(1),
            prompt_bias=torch.zeros(1),
            alveole_prototypes=torch.eye(1),
            latent_center=torch.zeros(1),
        )
    with pytest.raises(ValueError):
        CompactPairedViewJepaRouter(
            alveole_names=("general_chat", "general_chat"),
            prompt_proj=torch.eye(2),
            prompt_bias=torch.zeros(2),
            alveole_prototypes=torch.eye(2),
            latent_center=torch.zeros(2),
        )
    with pytest.raises(ValueError):
        CompactPairedViewJepaRouter(
            alveole_names=("code_python", "math_reasoning"),
            prompt_proj=torch.eye(2),
            prompt_bias=torch.zeros(2),
            alveole_prototypes=torch.eye(2),
            latent_center=torch.zeros(2),
        )
    with pytest.raises(ValueError):
        CompactPairedViewJepaRouter(
            alveole_names=("code_python", "general_chat"),
            prompt_proj=torch.eye(2),
            prompt_bias=torch.zeros(3),
            alveole_prototypes=torch.eye(2),
            latent_center=torch.zeros(2),
        )
    with pytest.raises(ValueError):
        CompactPairedViewJepaRouter(
            alveole_names=("code_python", "general_chat"),
            prompt_proj=torch.eye(2),
            prompt_bias=torch.zeros(2),
            alveole_prototypes=torch.eye(2),
            latent_center=torch.zeros(3),
        )
    with pytest.raises(ValueError):
        CompactPairedViewJepaRouter(
            alveole_names=("code_python", "general_chat"),
            prompt_proj=torch.eye(2),
            prompt_bias=torch.zeros(2),
            alveole_prototypes=torch.eye(3),
            latent_center=torch.zeros(2),
        )
    with pytest.raises(ValueError):
        CompactPairedViewJepaRouter(
            alveole_names=("code_python", "general_chat"),
            prompt_proj=torch.eye(2),
            prompt_bias=torch.zeros(2),
            alveole_prototypes=torch.tensor([[1.0, 0.0], [0.0, 0.0]]),
            latent_center=torch.zeros(2),
        )

    valid_router = CompactPairedViewJepaRouter(
        alveole_names=("code_python", "general_chat"),
        prompt_proj=torch.eye(2, 8, dtype=torch.float64),
        prompt_bias=torch.zeros(2, dtype=torch.float64),
        alveole_prototypes=torch.eye(2, dtype=torch.float64),
        latent_center=torch.zeros(2, dtype=torch.float64),
    )
    with pytest.raises(ValueError):
        valid_router.encode_prompt_features(torch.ones(4, dtype=torch.float64))
    with pytest.raises(ValueError):
        valid_router.route_features(torch.ones(8, dtype=torch.float64), prompt_sha256="bad_hex")
    with pytest.raises(TypeError):
        valid_router.route_prompt(42)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        valid_router.route_batch_features(torch.ones((2, 4), dtype=torch.float64))
    with pytest.raises(ValueError):
        valid_router.route_batch_prompts([])

    # Fit, calibration, keyword, and benchmark validation
    with pytest.raises(TypeError):
        fit_paired_view_jepa_router(torch.eye(2), ["code_python", "general_chat"], config="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fit_paired_view_jepa_router(torch.ones((1, 4)), ["code_python"])
    with pytest.raises(ValueError):
        fit_paired_view_jepa_router(torch.eye(2), ["code_python"])
    with pytest.raises(ValueError):
        fit_paired_view_jepa_router(
            torch.eye(2), ["unknown_dom", "general_chat"], alveole_names=("code_python", "general_chat")
        )
    with pytest.raises(ValueError):
        fit_paired_view_jepa_router(
            torch.eye(2),
            ["code_python", "general_chat"],
            config=SemanticAlveoleRouterConfig(jepa_spec=JepaSpec(mode="pairs", dropout=1.0)),
        )
    with pytest.raises(ValueError):
        fit_paired_view_jepa_router(
            torch.eye(2), ["code_python", "general_chat"], target_view_features=torch.eye(3)
        )
    with pytest.raises(TypeError):
        fit_paired_view_jepa_router_from_prompts(["a", "b"], ["code_python", "general_chat"], config="bad")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        calibrate_router_temperature("bad", torch.ones((2, 8)), ["code_python", "general_chat"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calibrate_router_temperature(valid_router, torch.ones((2, 4)), ["code_python", "general_chat"])
    with pytest.raises(ValueError):
        calibrate_router_temperature(valid_router, torch.ones((2, 8)), ["code_python"])
    with pytest.raises(ValueError):
        calibrate_router_temperature(valid_router, torch.ones((2, 8)), ["unknown_dom", "general_chat"])
    with pytest.raises(TypeError):
        calibrate_router_temperature_from_prompts("bad", ["a", "b"], ["code_python", "general_chat"])  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        keyword_route_alveole(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        keyword_route_alveole("hello", keyword_rules={})

    with pytest.raises(TypeError):
        benchmark_jepa_vs_keyword_router("bad", ["a"], ["code_python"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        benchmark_jepa_vs_keyword_router(valid_router, [], [])
    with pytest.raises(ValueError):
        benchmark_jepa_vs_keyword_router(valid_router, ["a", "b"], ["code_python"])
    with pytest.raises(ValueError):
        benchmark_jepa_vs_keyword_router(valid_router, ["a"], ["code_python"], ood_prompts=[])

    # Repository compliance gates: AGPL-3.0, ZeroStubAudit, PRSecurityScanner, FORBIDDEN_ADDED, OwnerOrderGuardrail
    scanner = PRSecurityScanner()
    gk = _load_gatekeeper()
    auditor = ZeroStubAudit() if ZeroStubAudit is not None else _FallbackZeroStubAudit()

    changed_files: list[dict[str, Any]] = []
    for rel, path in (
        ("src/hivemind/jepa/semantic_alveole_router.py", TARGET_PATH),
        ("tests/test_semantic_alveole_router.py", TEST_PATH),
    ):
        src = path.read_text(encoding="utf-8")
        assert EXPECTED_AGPL_HEADER in src[:300]
        audit_res = auditor.audit_python_code(src)
        assert audit_res.is_clean is True, f"Stub audit failed on {rel}: {audit_res.violations}"
        assert scanner.scan_python_ast_security(rel, src) == []
        added_diff = "\n".join("+" + ln for ln in src.splitlines())
        assert gk.forbidden_scan(added_diff) == []
        changed_files.append(
            {"filename": rel, "status": "added", "additions": len(src.splitlines()), "patch": "", "content": src}
        )

    doc_text = LEDGER_DOC_PATH.read_text(encoding="utf-8")
    assert "10.5281/zenodo.24553269" in doc_text
    assert "0.00 EUR / 0.00 USD" in doc_text
    assert "AGPL-3.0" in doc_text
    assert "DAILY-C1-S4" in doc_text
    assert "src/hivemind/jepa/semantic_alveole_router.py" in doc_text
    assert "tests/test_semantic_alveole_router.py" in doc_text
    assert STATIC_MS_RE.search(doc_text) is None
    assert scanner.scan_text_for_payment_solicitation(doc_text, "docs/DAILY_ROADMAP_PAPER_LEDGER.md") == []
    assert scanner.scan_text_for_secrets_and_exfiltration(doc_text, "docs/DAILY_ROADMAP_PAPER_LEDGER.md") == []
    assert scanner.scan_unicode_trojan_source(doc_text, "docs/DAILY_ROADMAP_PAPER_LEDGER.md") == []
    assert gk.forbidden_scan("\n".join("+" + ln for ln in doc_text.splitlines())) == []
    doc_intent = classify_request_intent(
        doc_text,
        source_channel="pull_request",
        changed_files=("docs/DAILY_ROADMAP_PAPER_LEDGER.md",),
    )
    assert doc_intent.intent_category == RequestIntentCategory.STANDARD_CONTRIBUTION
    assert doc_intent.is_directive_order is False
    assert doc_intent.protected_paths_touched == ()

    changed_files.append(
        {
            "filename": "docs/DAILY_ROADMAP_PAPER_LEDGER.md",
            "status": "modified",
            "additions": len(doc_text.splitlines()),
            "patch": "",
            "content": doc_text,
        }
    )
    scan = scanner.audit_pull_request(
        pr_number=1088,
        pr_title="feat(jepa): compact paired-view JEPA semantic Alveole router with temperature calibration and fallback guard",
        pr_body=(
            "Implements DAILY-C1-S4 (Paper v4.4.0 section 15.4 Opportunity J4, JEPA MoE Router) "
            "under the 0.00 EUR / 0.00 USD AGPL-3.0 charter."
        ),
        author="xaviercallens",
        changed_files=changed_files,
        commit_messages=[
            "feat(jepa): compact paired-view JEPA semantic Alveole router with temperature calibration and fallback guard"
        ],
        author_email=None,
    )
    assert scan.passed is True
    assert scan.blocked_merge is False
    assert scan.findings == []
