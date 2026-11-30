# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic CPU 5-scenario tests for NEURAL-CTRL-DYN-63: Reine-Cortex Rank-4 NF4
Hessian Optimal Feedback Controller with Multi-Domain James-Stein Shrinkage Governor
and Honest-FAIL Vault Gate (PILOT14 & PILOT18).
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from hivemind.security.owner_order_guardrail import (
    RequestIntentCategory,
    classify_request_intent,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner
from hivemind.swarm.hessian_ofc_js_governor import (
    ADMISSIBILITY_RECEIPT_OBJECT,
    ANSE_MAXIMUM_PAIN,
    CHARTER_COST_POLICY,
    DEFAULT_NUM_DOMAINS,
    DEFAULT_SUBSPACE_RANK,
    MIN_JS_DOMAINS,
    MIN_JS_EFFECTIVE_DIM,
    PILOT14_LOCK_FILENAME,
    PILOT18_CANONICAL_DOMAINS,
    PILOT18_LOCK_FILENAME,
    PILOT18_WINNER_ARM,
    SCHEMA_VERSION,
    STEP_RECEIPT_OBJECT,
    SUMMARY_RECEIPT_OBJECT,
    TRAJECTORY_RECEIPT_OBJECT,
    DomainCurvatureReceipt,
    HessianOFCConfig,
    HessianOFCStepReceipt,
    VaultAdmissibilityReceipt,
    canonical_json_bytes,
    compute_canonical_sha256,
    compute_hessian_quadratic_risk,
    compute_james_stein_hessian_norm_step,
    evaluate_vault_admissibility,
    make_diagonal_matrix,
    rollout_ofc_trajectory,
    solve_infinite_horizon_riccati,
    synthesize_vault_summary_receipt,
    verify_receipt_digest,
)

try:
    from gwaya.ast_audit import ZeroStubAudit
except ImportError:  # pragma: no cover - optional in lightweight CI runners
    ZeroStubAudit = None  # type: ignore[assignment,misc]


class _FallbackStubResult:
    """CI-safe stub audit result when optional ``gwaya`` is absent."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = tuple(violations)
        self.is_clean = len(violations) == 0
        self.penalty_energy = 0.0 if self.is_clean else 1e6


class _FallbackZeroStubAudit:
    """CI-safe AST fallback implementing both ``check_file`` and ``audit_python_code``."""

    def check_file(self, path: str | Path) -> list[str]:
        text = Path(path).read_text(encoding="utf-8")
        return list(self.audit_python_code(text).violations)

    def audit_python_code(self, code: str) -> _FallbackStubResult:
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
                if (
                    len(stmts) == 1
                    and isinstance(stmts[0], ast.Raise)
                    and isinstance(stmts[0].exc, ast.Call)
                    and isinstance(stmts[0].exc.func, ast.Name)
                    and stmts[0].exc.func.id == "NotImplementedError"
                ):
                    violations.append(f"NotImplementedError in {node.name}")
        return _FallbackStubResult(violations)


REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_MODULE_PATH = REPO_ROOT / "src" / "hivemind" / "swarm" / "hessian_ofc_js_governor.py"
TEST_FILE_PATH = Path(__file__).resolve()
ROADMAP_DOC_PATH = REPO_ROOT / "docs" / "NEURO_CONTROLLER_ROADMAP.md"
PLAN_DOC_PATH = REPO_ROOT / "docs" / "NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md"
EXPECTED_AGPL_HEADER = (
    "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
)


def _load_module_from_path(name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_pilot18_domain_receipts() -> tuple[DomainCurvatureReceipt, ...]:
    """Build exact PILOT18 Qwen2.5-1.5B ARM5_NF4_D4_HESSIAN_OFC_JS_NORM 4-domain receipts."""
    nll_fp16 = (3.7753965616226197, 2.0830505013465883, 1.9497119724750518, 1.9827456951141358)
    nll_nf4 = (3.8908626079559325, 2.172698771953583, 2.070964568853378, 2.0529021620750427)
    nll_arm5 = (3.7819293260574343, 2.1018350422382355, 2.013126289844513, 1.995772361755371)
    gradients = (
        (-0.24, 0.18, -0.14, 0.11),
        (-0.21, 0.16, -0.13, 0.09),
        (-0.26, 0.20, -0.15, 0.12),
        (-0.22, 0.17, -0.12, 0.10),
    )
    hessians = (
        (2.4, 1.8, 1.5, 1.2),
        (2.1, 1.9, 1.4, 1.1),
        (2.6, 1.7, 1.6, 1.3),
        (2.2, 2.0, 1.3, 1.15),
    )
    return tuple(
        DomainCurvatureReceipt(
            domain_id=dom,
            gradient=gradients[i],
            hessian_diag=hessians[i],
            nll_nf4=nll_nf4[i],
            nll_arm5=nll_arm5[i],
            nll_fp16=nll_fp16[i],
            min_eigenvalue_probe=0.05 + 0.02 * i,
            observed_rank=4,
        )
        for i, dom in enumerate(PILOT18_CANONICAL_DOMAINS)
    )


def _make_pilot14_domain_receipts() -> tuple[DomainCurvatureReceipt, ...]:
    """Build exact PILOT14 ModernBERT MLM Honest-FAIL receipts (D0 +1.0252%, dNLL +0.000155)."""
    base_nll = (1.4000, 1.2500, 1.24952, 1.2000)
    cand_nll = (
        1.4000 * 1.010252,
        1.2500 * (1.0 - 0.01502),
        1.2584502,
        1.2000 * (1.0 - 0.00324),
    )
    gradients = (
        (0.30, -0.22, 0.18, -0.12),
        (-0.18, 0.14, -0.11, 0.09),
        (0.25, 0.16, -0.08, 0.13),
        (-0.15, 0.11, -0.09, 0.07),
    )
    hessians = (
        (1.6, 1.2, 0.9, 0.8),
        (1.4, 1.1, 1.0, 0.7),
        (1.5, 1.3, 0.85, 0.75),
        (1.3, 1.0, 0.95, 0.85),
    )
    return tuple(
        DomainCurvatureReceipt(
            domain_id=dom,
            gradient=gradients[i],
            hessian_diag=hessians[i],
            nll_nf4=base_nll[i],
            nll_arm5=cand_nll[i],
            nll_fp16=None,
        )
        for i, dom in enumerate(PILOT18_CANONICAL_DOMAINS)
    )


# ---------------------------------------------------------------------------
# S1: PILOT18 Exact Calibration Replay & In-Memory Summary Receipt Synthesis
# ---------------------------------------------------------------------------


def test_s1_pilot18_exact_calibration_replay() -> None:
    """S1: Replay PILOT18 ARM5_NF4_D4_HESSIAN_OFC_JS_NORM exact metrics (delta_nll=-0.073691,
    ppl_rel_pct=-7.104%, 74.34% NF4 recovery, 4/4 domains PASS) and synthesize in-memory
    SHA-256 summary receipts remediating absent pilot18*summary.json without disk mutation.
    """
    receipts = _make_pilot18_domain_receipts()
    cfg = HessianOFCConfig(
        subspace_rank=DEFAULT_SUBSPACE_RANK,
        num_domains=DEFAULT_NUM_DOMAINS,
        tikhonov_lambda=1e-3,
        noise_variance_sigma2=1e-2,
        max_step_norm=2.0,
    )
    assert cfg.effective_js_dimension == 16
    assert cfg.effective_js_dimension >= MIN_JS_EFFECTIVE_DIM
    assert cfg.to_dict()["effective_js_dimension"] == 16
    assert receipts[0].to_dict()["domain_id"] == "D0_general_prose"

    step = compute_james_stein_hessian_norm_step(receipts, cfg)
    assert step.schema == SCHEMA_VERSION
    assert step.object_type == STEP_RECEIPT_OBJECT
    assert step.subspace_rank == 4
    assert step.num_domains == 4
    assert step.effective_js_dimension == 16
    assert step.riccati_residual < 1e-11
    assert step.closed_loop_spectral_norm < 1.0
    assert step.step_clipped is False
    assert step.clip_scale == 1.0
    assert step.lyapunov_certified is True
    assert step.lyapunov_delta < 0.0
    assert math.isclose(step.lyapunov_delta, step.lyapunov_exact_rhs, rel_tol=1e-11, abs_tol=1e-12)
    assert verify_receipt_digest(step) is True

    admissibility = evaluate_vault_admissibility(
        receipts,
        step,
        cfg,
        experiment_id="PILOT18-QWEN25-15B-NF4-D4-OFC",
        arm_name=PILOT18_WINNER_ARM,
        lock_filename=PILOT18_LOCK_FILENAME,
    )
    assert admissibility.object_type == ADMISSIBILITY_RECEIPT_OBJECT
    assert admissibility.verdict == "PASS"
    assert admissibility.admissible is True
    assert admissibility.rollback_triggered is False
    assert admissibility.rollback_max_err == 0.0
    assert admissibility.applied_control_u == step.clipped_control_u
    assert admissibility.domains_improved == 4
    assert admissibility.domains_total == 4
    assert admissibility.pareto_unanimous is True
    assert admissibility.curvature_definite is True
    assert admissibility.min_observed_rank == 4
    assert admissibility.failure_reasons == ()

    # Exact PILOT18 NLL, perplexity, and NF4 quantization recovery identities
    assert round(admissibility.delta_nll, 6) == -0.073691
    expected_ppl_rel = 100.0 * (math.exp(admissibility.delta_nll) - 1.0)
    assert math.isclose(admissibility.ppl_rel_pct, expected_ppl_rel, rel_tol=1e-12, abs_tol=1e-12)
    assert round(admissibility.ppl_rel_pct, 3) == -7.104

    assert admissibility.nll_fp16_mean is not None
    expected_rho = (admissibility.nll_nf4_mean - admissibility.nll_mean) / (
        admissibility.nll_nf4_mean - admissibility.nll_fp16_mean
    )
    assert math.isclose(admissibility.recovery_ratio, expected_rho, rel_tol=1e-12, abs_tol=1e-12)
    assert round(admissibility.recovery_ratio * 100.0, 2) == 74.34
    assert admissibility.d0_drift_pct < 0.0
    assert admissibility.anse_energy == admissibility.delta_nll
    assert admissibility.anse_energy < 0.0
    assert verify_receipt_digest(admissibility) is True

    # Deterministic in-memory summary receipt synthesis (remediating absent pilot18*summary.json)
    summary_default = synthesize_vault_summary_receipt(admissibility, step, summary_file_absent=True)
    summary_explicit = synthesize_vault_summary_receipt(
        admissibility,
        step,
        vault_lock_sha256="bb37147757ec031a" * 4,
        summary_file_absent=True,
    )
    assert summary_default.object_type == SUMMARY_RECEIPT_OBJECT
    assert summary_default.summary_file_absent is True
    assert summary_default.in_memory_synthesized is True
    assert summary_default.verdict == "PASS"
    assert summary_default.admissible is True
    assert round(summary_default.delta_nll, 6) == -0.073691
    assert round(summary_default.ppl_rel_pct, 3) == -7.104
    assert round(summary_default.recovery_pct, 2) == 74.34
    assert summary_default.domains_improved == 4
    assert summary_default.domains_total == 4
    assert summary_default.pareto_unanimous is True
    assert summary_default.anse_energy < 0.0
    assert summary_default.charter_cost_policy == CHARTER_COST_POLICY
    assert len(summary_default.vault_lock_sha256) == 64
    assert summary_explicit.vault_lock_sha256 == "bb37147757ec031a" * 4
    assert verify_receipt_digest(summary_default) is True
    assert verify_receipt_digest(summary_explicit) is True


# ---------------------------------------------------------------------------
# S2: Positive-Part James-Stein Risk Dominance & Zero-Collapse Clamping
# ---------------------------------------------------------------------------


def test_s2_james_stein_risk_dominance_and_zero_collapse_clamping() -> None:
    """S2: Certify strict quadratic Hessian risk dominance E[||z_JS - z*||_H^2] < E[||z_MLE - z*||_H^2]
    over deterministic CPU Monte Carlo trials (K=4, d=4 and K=3, d=4) plus zero-dispersion clamping.
    """
    # Part A: K = 4, d = 4 (effective dim = 16 >= 3) across clustered & heterogeneous ground truths
    lam = 1e-2
    sigma2 = 0.04
    sigma = math.sqrt(sigma2)
    cfg_k4 = HessianOFCConfig(
        num_domains=4,
        tikhonov_lambda=lam,
        noise_variance_sigma2=sigma2,
        max_step_norm=5.0,
    )
    hess_diags_k4 = (
        (2.0, 1.5, 1.2, 1.0),
        (2.0, 1.5, 1.2, 1.0),
        (2.0, 1.5, 1.2, 1.0),
        (2.0, 1.5, 1.2, 1.0),
    )
    truth_regimes = (
        (
            (0.20, -0.15, 0.10, -0.05),
            (0.20, -0.15, 0.10, -0.05),
            (0.20, -0.15, 0.10, -0.05),
            (0.20, -0.15, 0.10, -0.05),
        ),
        (
            (0.28, -0.18, 0.12, -0.04),
            (0.16, -0.11, 0.07, -0.09),
            (0.22, -0.20, 0.15, -0.02),
            (0.14, -0.13, 0.06, -0.06),
        ),
    )

    gen = torch.Generator(device="cpu").manual_seed(6302)
    num_trials = 80
    for truth_z in truth_regimes:
        total_risk_mle = 0.0
        total_risk_js = 0.0
        noise_draws = torch.randn((num_trials, 4, 4), generator=gen, dtype=torch.float64).tolist()
        for trial in range(num_trials):
            dom_receipts: list[DomainCurvatureReceipt] = []
            for k in range(4):
                h_k = hess_diags_k4[k]
                z_obs = tuple(
                    truth_z[k][j] + (sigma / math.sqrt(h_k[j] + lam)) * noise_draws[trial][k][j]
                    for j in range(4)
                )
                g_obs = tuple(-(h_k[j] + lam) * z_obs[j] for j in range(4))
                dom_receipts.append(
                    DomainCurvatureReceipt(
                        domain_id=PILOT18_CANONICAL_DOMAINS[k],
                        gradient=g_obs,
                        hessian_diag=h_k,
                        nll_nf4=2.5,
                        nll_arm5=2.4,
                    )
                )
            step = compute_james_stein_hessian_norm_step(dom_receipts, cfg_k4)
            total_risk_mle += compute_hessian_quadratic_risk(
                step.domain_newton_proposals, truth_z, hess_diags_k4, lam
            )
            total_risk_js += compute_hessian_quadratic_risk(
                step.domain_js_proposals, truth_z, hess_diags_k4, lam
            )

            # Verify exact component-wise James-Stein formula on the first trial
            if trial == 0:
                z_bar = step.grand_mean_proposal
                for k in range(4):
                    z_k = step.domain_newton_proposals[k]
                    disp_sq = sum((hess_diags_k4[k][j] + lam) * (z_k[j] - z_bar[j]) ** 2 for j in range(4))
                    expected_c = max(0.0, 1.0 - (2.0 * sigma2) / disp_sq) if disp_sq > cfg_k4.dispersion_eps else 0.0
                    assert math.isclose(step.shrinkage_factors[k], expected_c, rel_tol=1e-12, abs_tol=1e-12)
                    expected_z_js = tuple(z_bar[j] + expected_c * (z_k[j] - z_bar[j]) for j in range(4))
                    for j in range(4):
                        assert math.isclose(step.domain_js_proposals[k][j], expected_z_js[j], rel_tol=1e-12, abs_tol=1e-12)

        mean_risk_mle = total_risk_mle / num_trials
        mean_risk_js = total_risk_js / num_trials
        assert mean_risk_js < mean_risk_mle

    # Part B: K = 3 minimum JS eligibility (effective dim = 12 >= 3)
    cfg_k3 = HessianOFCConfig(num_domains=MIN_JS_DOMAINS, tikhonov_lambda=lam, noise_variance_sigma2=sigma2)
    assert cfg_k3.effective_js_dimension == 12
    truth_k3 = (
        (0.15, -0.10, 0.08, -0.05),
        (0.15, -0.10, 0.08, -0.05),
        (0.15, -0.10, 0.08, -0.05),
    )
    hess_k3 = hess_diags_k4[:3]
    gen_k3 = torch.Generator(device="cpu").manual_seed(6303)
    draws_k3 = torch.randn((60, 3, 4), generator=gen_k3, dtype=torch.float64).tolist()
    risk_mle_k3 = 0.0
    risk_js_k3 = 0.0
    for trial in range(60):
        recs_k3 = tuple(
            DomainCurvatureReceipt(
                domain_id=f"D{k}",
                gradient=tuple(
                    -(hess_k3[k][j] + lam)
                    * (truth_k3[k][j] + (sigma / math.sqrt(hess_k3[k][j] + lam)) * draws_k3[trial][k][j])
                    for j in range(4)
                ),
                hessian_diag=hess_k3[k],
                nll_nf4=2.4,
                nll_arm5=2.3,
            )
            for k in range(3)
        )
        step_k3 = compute_james_stein_hessian_norm_step(recs_k3, cfg_k3)
        risk_mle_k3 += compute_hessian_quadratic_risk(step_k3.domain_newton_proposals, truth_k3, hess_k3, lam)
        risk_js_k3 += compute_hessian_quadratic_risk(step_k3.domain_js_proposals, truth_k3, hess_k3, lam)
    assert risk_js_k3 < risk_mle_k3

    # Part C: Zero-collapse clamping when ||z_k - bar{z}||_H^2 == 0 and when 0 < ||z_k - bar{z}||_H^2 < (K-2)*sigma^2
    identical_z = (0.35, -0.25, 0.15, -0.05)
    zero_disp_receipts = tuple(
        DomainCurvatureReceipt(
            domain_id=PILOT18_CANONICAL_DOMAINS[k],
            gradient=tuple(-(hess_diags_k4[k][j] + lam) * identical_z[j] for j in range(4)),
            hessian_diag=hess_diags_k4[k],
            nll_nf4=2.5,
            nll_arm5=2.4,
        )
        for k in range(4)
    )
    step_zero_disp = compute_james_stein_hessian_norm_step(zero_disp_receipts, cfg_k4)
    assert step_zero_disp.shrinkage_factors == (0.0, 0.0, 0.0, 0.0)
    assert step_zero_disp.zero_dispersion_clamped == (True, True, True, True)
    assert all(d <= cfg_k4.dispersion_eps for d in step_zero_disp.domain_dispersions_h_sq)
    for k in range(4):
        assert step_zero_disp.domain_js_proposals[k] == step_zero_disp.grand_mean_proposal

    tiny_eps = 1e-3
    tiny_disp_receipts = tuple(
        DomainCurvatureReceipt(
            domain_id=PILOT18_CANONICAL_DOMAINS[k],
            gradient=tuple(
                -(hess_diags_k4[k][j] + lam) * (identical_z[j] + (tiny_eps if k % 2 == 0 else -tiny_eps))
                for j in range(4)
            ),
            hessian_diag=hess_diags_k4[k],
            nll_nf4=2.5,
            nll_arm5=2.4,
        )
        for k in range(4)
    )
    step_tiny_disp = compute_james_stein_hessian_norm_step(tiny_disp_receipts, cfg_k4)
    assert all(d > cfg_k4.dispersion_eps for d in step_tiny_disp.domain_dispersions_h_sq)
    assert step_tiny_disp.shrinkage_factors == (0.0, 0.0, 0.0, 0.0)
    assert step_tiny_disp.zero_dispersion_clamped == (True, True, True, True)
    for k in range(4):
        assert step_tiny_disp.domain_js_proposals[k] == step_tiny_disp.grand_mean_proposal


# ---------------------------------------------------------------------------
# S3: Riccati OFC Lyapunov Monotonic Contraction over d = 4 Trajectories
# ---------------------------------------------------------------------------


def test_s3_riccati_ofc_lyapunov_monotonic_contraction() -> None:
    """S3: Certify Infinite-Horizon Riccati OFC gain identity, coupled dense 4x4 stability,
    spectral-norm step clipping, and strict Lyapunov contraction over d = 4 trajectories.
    """
    receipts = _make_pilot18_domain_receipts()

    # 1. Coupled dense symmetric 4x4 system exercising Jacobi tau>=0 & tau<0 and linear pivot swaps
    a_coupled = (
        (0.92, 0.04, 0.00, 0.00),
        (0.04, 0.88, 0.03, 0.00),
        (0.00, 0.03, 0.94, 0.02),
        (0.00, 0.00, 0.02, 0.90),
    )
    b_coupled = (
        (0.05, 0.95, 0.00, 0.00),
        (0.95, 0.05, 0.00, 0.00),
        (0.00, 0.00, 0.90, 0.10),
        (0.00, 0.00, 0.10, 0.90),
    )
    r_coupled = (
        (0.80, 0.15, 0.00, 0.00),
        (0.15, 0.45, 0.08, 0.00),
        (0.00, 0.08, 0.95, 0.12),
        (0.00, 0.00, 0.12, 0.55),
    )
    cfg_coupled = HessianOFCConfig(
        state_matrix_a=a_coupled,
        input_matrix_b=b_coupled,
        control_cost_r=r_coupled,
        max_step_norm=5.0,
    )
    x0 = (0.60, -0.45, 0.35, -0.50)
    step_coupled = compute_james_stein_hessian_norm_step(receipts, cfg_coupled, state_x=x0)
    assert step_coupled.riccati_residual < 1e-11
    assert step_coupled.riccati_iters >= 1
    assert step_coupled.closed_loop_spectral_norm < 1.0
    assert step_coupled.lyapunov_certified is True
    assert step_coupled.lyapunov_delta < 0.0
    assert math.isclose(step_coupled.lyapunov_delta, step_coupled.lyapunov_exact_rhs, rel_tol=1e-10, abs_tol=1e-11)

    # Multi-step unclipped trajectory contracts monotonically to zero with exact Lyapunov identity
    traj = rollout_ofc_trajectory(x0, step_coupled, cfg_coupled, steps=10)
    assert traj.object_type == TRAJECTORY_RECEIPT_OBJECT
    assert traj.steps == 10
    assert traj.strictly_contracting is True
    assert len(traj.states) == 11
    assert len(traj.lyapunov_values) == 11
    for i in range(10):
        assert traj.lyapunov_values[i + 1] < traj.lyapunov_values[i]
        assert traj.lyapunov_deltas[i] < 0.0
        assert math.isclose(
            traj.lyapunov_deltas[i],
            traj.lyapunov_exact_rhs_values[i],
            rel_tol=1e-10,
            abs_tol=1e-11,
        )
    assert traj.terminal_norm < 0.02 * traj.initial_norm
    assert verify_receipt_digest(traj) is True
    assert traj.to_dict()["receipt_sha256"] == traj.receipt_sha256

    # 2. Spectral-norm step clipping (max_step_norm active) still guarantees strict Lyapunov decrease
    cfg_clipped = HessianOFCConfig(
        state_matrix_a=make_diagonal_matrix((1.0, 1.0, 1.0, 1.0)),
        input_matrix_b=make_diagonal_matrix((1.0, 1.0, 1.0, 1.0)),
        control_cost_r=make_diagonal_matrix((0.5, 0.5, 0.5, 0.5)),
        max_step_norm=0.25,
    )
    x_large = (1.2, -0.9, 0.8, -1.1)
    step_clipped = compute_james_stein_hessian_norm_step(receipts, cfg_clipped, state_x=x_large)
    assert step_clipped.step_clipped is True
    assert 0.0 < step_clipped.clip_scale < 1.0
    clipped_norm = math.sqrt(sum(v * v for v in step_clipped.clipped_control_u))
    assert math.isclose(clipped_norm, 0.25, rel_tol=1e-12, abs_tol=1e-12)
    assert step_clipped.lyapunov_certified is True
    assert step_clipped.lyapunov_delta < 0.0
    assert step_clipped.lyapunov_delta <= step_clipped.clip_scale * step_clipped.lyapunov_exact_rhs + 1e-9

    traj_clipped = rollout_ofc_trajectory(x_large, step_clipped, cfg_clipped, steps=12)
    assert traj_clipped.strictly_contracting is True
    assert traj_clipped.clip_scales[0] < 1.0
    assert traj_clipped.clip_scales[-1] == 1.0
    assert all(dv < 0.0 for dv in traj_clipped.lyapunov_deltas)
    assert traj_clipped.terminal_norm < 0.05 * traj_clipped.initial_norm

    # 3. Zero-state fixed point certifies exact zero Lyapunov delta
    step_zero = compute_james_stein_hessian_norm_step(receipts, None, state_x=(0.0, 0.0, 0.0, 0.0))
    assert step_zero.clipped_control_u == (0.0, 0.0, 0.0, 0.0)
    assert step_zero.lyapunov_delta == 0.0
    assert step_zero.lyapunov_exact_rhs == 0.0
    assert step_zero.lyapunov_certified is True


# ---------------------------------------------------------------------------
# S4: PILOT14 ModernBERT Honest-FAIL Circuit Breaker
# ---------------------------------------------------------------------------


def test_s4_pilot14_honest_fail_circuit_breaker() -> None:
    """S4: Trigger PILOT14-style Honest-FAIL circuit breaking (u_t = 0 rollback, anse_energy = 1e6)
    under single-domain NLL regression (<4/4), negative/indefinite curvature, rank collapse, and
    Lyapunov contractivity breach.
    """
    cfg = HessianOFCConfig(max_step_norm=2.0)

    # 1. PILOT14 ModernBERT MLM: D0 +1.0252% regression & aggregate +0.000155 NLL regression
    p14_receipts = _make_pilot14_domain_receipts()
    step_p14 = compute_james_stein_hessian_norm_step(p14_receipts, cfg)
    assert any(abs(v) > 0.0 for v in step_p14.clipped_control_u)

    adm_p14 = evaluate_vault_admissibility(
        p14_receipts,
        step_p14,
        cfg,
        experiment_id="PILOT14-MODERNBERT-BASE-MLM-WSP",
        arm_name="WSP_Unreg_FullDOF_FisherHeadNorm_MB",
        lock_filename=PILOT14_LOCK_FILENAME,
    )
    assert adm_p14.verdict == "FAIL"
    assert adm_p14.admissible is False
    assert adm_p14.rollback_triggered is True
    assert adm_p14.rollback_max_err == 0.0
    assert adm_p14.applied_control_u == (0.0, 0.0, 0.0, 0.0)
    assert adm_p14.anse_energy == ANSE_MAXIMUM_PAIN
    assert adm_p14.pareto_unanimous is False
    assert adm_p14.domains_improved == 2
    assert round(adm_p14.d0_drift_pct, 2) == 1.03
    assert round(adm_p14.delta_nll, 6) == 0.000155
    assert adm_p14.nll_fp16_mean is None
    assert adm_p14.recovery_ratio == 0.0
    assert "cross_domain_regression" in adm_p14.failure_reasons
    assert "aggregate_nll_regression" in adm_p14.failure_reasons
    assert verify_receipt_digest(adm_p14) is True

    sum_p14 = synthesize_vault_summary_receipt(adm_p14, step_p14, summary_file_absent=False)
    assert sum_p14.verdict == "FAIL"
    assert sum_p14.applied_control_u == (0.0, 0.0, 0.0, 0.0)
    assert sum_p14.anse_energy == ANSE_MAXIMUM_PAIN
    assert verify_receipt_digest(sum_p14) is True

    # 2. Single-domain regression (3/4 domains improve, aggregate delta_nll < 0, but D0 regresses)
    p18_receipts = list(_make_pilot18_domain_receipts())
    p18_single_reg = list(p18_receipts)
    p18_single_reg[0] = DomainCurvatureReceipt(
        domain_id=p18_receipts[0].domain_id,
        gradient=p18_receipts[0].gradient,
        hessian_diag=p18_receipts[0].hessian_diag,
        nll_nf4=p18_receipts[0].nll_nf4,
        nll_arm5=p18_receipts[0].nll_nf4 + 0.015,
        nll_fp16=p18_receipts[0].nll_fp16,
    )
    step_single = compute_james_stein_hessian_norm_step(p18_single_reg, cfg)
    adm_single = evaluate_vault_admissibility(p18_single_reg, step_single, cfg)
    assert adm_single.delta_nll < 0.0  # aggregate looks negative, yet <4/4 MUST Honest-FAIL
    assert adm_single.domains_improved == 3
    assert adm_single.verdict == "FAIL"
    assert adm_single.applied_control_u == (0.0, 0.0, 0.0, 0.0)
    assert adm_single.anse_energy == ANSE_MAXIMUM_PAIN
    assert adm_single.failure_reasons == ("cross_domain_regression",)

    # 3. Negative / indefinite curvature via min_eigenvalue_probe AND raw_curvature_eigs
    p18_indef_probe = list(p18_receipts)
    p18_indef_probe[1] = DomainCurvatureReceipt(
        domain_id=p18_receipts[1].domain_id,
        gradient=p18_receipts[1].gradient,
        hessian_diag=p18_receipts[1].hessian_diag,
        nll_nf4=p18_receipts[1].nll_nf4,
        nll_arm5=p18_receipts[1].nll_arm5,
        nll_fp16=p18_receipts[1].nll_fp16,
        min_eigenvalue_probe=-0.12,
    )
    step_p18 = compute_james_stein_hessian_norm_step(p18_receipts, cfg)
    adm_indef_probe = evaluate_vault_admissibility(p18_indef_probe, step_p18, cfg)
    assert adm_indef_probe.verdict == "FAIL"
    assert adm_indef_probe.curvature_definite is False
    assert adm_indef_probe.applied_control_u == (0.0, 0.0, 0.0, 0.0)
    assert adm_indef_probe.anse_energy == ANSE_MAXIMUM_PAIN
    assert adm_indef_probe.failure_reasons == ("curvature_indefiniteness",)

    adm_indef_raw = evaluate_vault_admissibility(
        p18_receipts,
        step_p18,
        cfg,
        raw_curvature_eigs=(1.8, 0.9, -0.05, 0.6),
    )
    assert adm_indef_raw.verdict == "FAIL"
    assert adm_indef_raw.curvature_definite is False
    assert adm_indef_raw.applied_control_u == (0.0, 0.0, 0.0, 0.0)
    assert adm_indef_raw.anse_energy == ANSE_MAXIMUM_PAIN
    assert adm_indef_raw.failure_reasons == ("curvature_indefiniteness",)

    # 4. Rank collapse (zero diagonal directions AND explicit observed_rank < 4)
    p18_rank_zero = list(p18_receipts)
    p18_rank_zero[2] = DomainCurvatureReceipt(
        domain_id=p18_receipts[2].domain_id,
        gradient=p18_receipts[2].gradient,
        hessian_diag=(2.1, 0.0, 0.0, 0.0),
        nll_nf4=p18_receipts[2].nll_nf4,
        nll_arm5=p18_receipts[2].nll_arm5,
        nll_fp16=p18_receipts[2].nll_fp16,
    )
    step_rank_zero = compute_james_stein_hessian_norm_step(p18_rank_zero, cfg)
    adm_rank_zero = evaluate_vault_admissibility(p18_rank_zero, step_rank_zero, cfg)
    assert adm_rank_zero.verdict == "FAIL"
    assert adm_rank_zero.min_observed_rank == 1
    assert adm_rank_zero.applied_control_u == (0.0, 0.0, 0.0, 0.0)
    assert adm_rank_zero.anse_energy == ANSE_MAXIMUM_PAIN
    assert adm_rank_zero.failure_reasons == ("rank_collapse",)

    p18_rank_obs = list(p18_receipts)
    p18_rank_obs[3] = DomainCurvatureReceipt(
        domain_id=p18_receipts[3].domain_id,
        gradient=p18_receipts[3].gradient,
        hessian_diag=p18_receipts[3].hessian_diag,
        nll_nf4=p18_receipts[3].nll_nf4,
        nll_arm5=p18_receipts[3].nll_arm5,
        nll_fp16=p18_receipts[3].nll_fp16,
        observed_rank=2,
    )
    adm_rank_obs = evaluate_vault_admissibility(p18_rank_obs, step_p18, cfg)
    assert adm_rank_obs.verdict == "FAIL"
    assert adm_rank_obs.min_observed_rank == 2
    assert adm_rank_obs.failure_reasons == ("rank_collapse",)

    # 5. Uncertified Lyapunov step (open-loop unstable A with severe clipping) triggers circuit breaker
    cfg_unstable_clip = HessianOFCConfig(
        state_matrix_a=make_diagonal_matrix((1.15, 1.15, 1.15, 1.15)),
        input_matrix_b=make_diagonal_matrix((1.0, 1.0, 1.0, 1.0)),
        control_cost_r=make_diagonal_matrix((0.5, 0.5, 0.5, 0.5)),
        max_step_norm=1e-4,
    )
    step_uncert = compute_james_stein_hessian_norm_step(p18_receipts, cfg_unstable_clip, state_x=(2.0, 2.0, 2.0, 2.0))
    assert step_uncert.lyapunov_certified is False
    adm_uncert = evaluate_vault_admissibility(p18_receipts, step_uncert, cfg_unstable_clip)
    assert adm_uncert.verdict == "FAIL"
    assert adm_uncert.applied_control_u == (0.0, 0.0, 0.0, 0.0)
    assert adm_uncert.anse_energy == ANSE_MAXIMUM_PAIN
    assert adm_uncert.failure_reasons == ("lyapunov_contractivity_breach",)

    traj_uncert = rollout_ofc_trajectory((2.0, 2.0, 2.0, 2.0), step_uncert, cfg_unstable_clip, steps=2)
    assert traj_uncert.strictly_contracting is False

    # 6. Zero baseline NLL edge cases (d0_base == 0.0 and quant_gap == 0.0)
    zero_base_ok = tuple(
        DomainCurvatureReceipt(
            domain_id=PILOT18_CANONICAL_DOMAINS[i],
            gradient=p18_receipts[i].gradient,
            hessian_diag=p18_receipts[i].hessian_diag,
            nll_nf4=0.0,
            nll_arm5=0.0,
            nll_fp16=0.0,
        )
        for i in range(4)
    )
    adm_z0 = evaluate_vault_admissibility(zero_base_ok, step_p18, cfg)
    assert adm_z0.d0_drift_pct == 0.0
    assert adm_z0.recovery_ratio == 0.0
    assert adm_z0.verdict == "FAIL"

    zero_base_pos = list(zero_base_ok)
    zero_base_pos[0] = DomainCurvatureReceipt(
        domain_id=PILOT18_CANONICAL_DOMAINS[0],
        gradient=p18_receipts[0].gradient,
        hessian_diag=p18_receipts[0].hessian_diag,
        nll_nf4=0.0,
        nll_arm5=0.05,
        nll_fp16=0.0,
    )
    adm_zpos = evaluate_vault_admissibility(zero_base_pos, step_p18, cfg)
    assert adm_zpos.d0_drift_pct == 100.0
    assert adm_zpos.verdict == "FAIL"


# ---------------------------------------------------------------------------
# S5: Receipt Determinism, Tamper Detection, Boundary Rejection & Security Gates
# ---------------------------------------------------------------------------


def test_s5_receipt_determinism_tamper_boundary_and_security_gates() -> None:
    """S5: Certify canonical SHA-256 determinism, tamper/forgery detection, malformed input
    boundary rejection, strict stdlib-only AST imports, and PRSecurityScanner / ZeroStubAudit /
    OwnerOrderGuardrail / lateral-movement / FORBIDDEN_ADDED compliance gates.
    """
    receipts = _make_pilot18_domain_receipts()
    cfg = HessianOFCConfig()

    # 1. Bitwise SHA-256 determinism across independent calls & key reordering
    step_a = compute_james_stein_hessian_norm_step(receipts, cfg)
    step_b = compute_james_stein_hessian_norm_step(receipts, cfg)
    assert step_a == step_b
    assert step_a.receipt_sha256 == step_b.receipt_sha256

    adm_a = evaluate_vault_admissibility(receipts, step_a, cfg)
    adm_b = evaluate_vault_admissibility(receipts, step_b, cfg)
    assert adm_a == adm_b
    assert adm_a.receipt_sha256 == adm_b.receipt_sha256

    sum_a = synthesize_vault_summary_receipt(adm_a, step_a)
    sum_b = synthesize_vault_summary_receipt(adm_b, step_b)
    assert sum_a == sum_b
    assert sum_a.receipt_sha256 == sum_b.receipt_sha256

    d_orig = sum_a.to_dict()
    d_reordered = {k: d_orig[k] for k in reversed(list(d_orig.keys()))}
    assert compute_canonical_sha256(d_orig, exclude_keys=("receipt_sha256",)) == sum_a.receipt_sha256
    assert compute_canonical_sha256(d_reordered, exclude_keys=("receipt_sha256",)) == sum_a.receipt_sha256
    assert verify_receipt_digest(d_reordered) is True

    # Negative-zero canonicalization & invalid canonical JSON inputs
    assert b"-0.0" not in canonical_json_bytes({"z": -0.0, "n": None, "b": True, "i": 4, "t": (1, "x")})
    with pytest.raises(ValueError, match="Mapping"):
        canonical_json_bytes(["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Mapping"):
        compute_canonical_sha256("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-finite"):
        canonical_json_bytes({"x": float("nan")})
    with pytest.raises(ValueError, match="keys must be str"):
        canonical_json_bytes({1: "x"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="Unsupported"):
        canonical_json_bytes({"obj": object()})

    # 2. Tamper detection & anti-forgery semantic verification
    assert verify_receipt_digest("not-a-receipt") is False  # type: ignore[arg-type]
    assert verify_receipt_digest({**d_orig, "receipt_sha256": "short"}) is False
    assert verify_receipt_digest({**d_orig, "schema": "wrong.v0"}) is False
    assert verify_receipt_digest({**d_orig, "charter_cost_policy": "5.00 USD"}) is False
    assert verify_receipt_digest({**d_orig, "delta_nll": -0.999}) is False
    assert verify_receipt_digest({**d_orig, "delta_nll": float("nan")}) is False

    def _rehash(d: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(d)
        out["receipt_sha256"] = compute_canonical_sha256(out, exclude_keys=("receipt_sha256",))
        return out

    # Forged re-hashed payloads violating semantic invariants MUST return False
    assert verify_receipt_digest(_rehash({**d_orig, "verdict": "MAYBE"})) is False
    assert verify_receipt_digest(_rehash({**d_orig, "object_type": "unknown_type"})) is False
    assert verify_receipt_digest(_rehash({**d_orig, "admissible": "yes"})) is False
    assert verify_receipt_digest(_rehash({**d_orig, "ppl_rel_pct": 0.0})) is False
    assert verify_receipt_digest(_rehash({**d_orig, "verdict": "PASS", "anse_energy": 1.0})) is False
    assert verify_receipt_digest(_rehash({**d_orig, "verdict": "FAIL", "admissible": False, "rollback_triggered": True, "anse_energy": ANSE_MAXIMUM_PAIN, "applied_control_u": [0.1, 0.0, 0.0, 0.0]})) is False

    step_dict = step_a.to_dict()
    assert verify_receipt_digest(_rehash({**step_dict, "lyapunov_certified": "yes"})) is False
    assert verify_receipt_digest(_rehash({**step_dict, "lyapunov_certified": True, "lyapunov_delta": 0.5})) is False

    # 3. Exhaustive malformed input boundary rejections
    with pytest.raises(ValueError, match="non-empty string"):
        DomainCurvatureReceipt("", (0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0), 2.0, 1.9)
    with pytest.raises(ValueError, match="tuple or list"):
        DomainCurvatureReceipt("D0", "bad", (1.0, 1.0, 1.0, 1.0), 2.0, 1.9)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dimension 4"):
        DomainCurvatureReceipt("D0", (0.1, 0.2), (1.0, 1.0, 1.0, 1.0), 2.0, 1.9)
    with pytest.raises(ValueError, match="non-negative"):
        DomainCurvatureReceipt("D0", (0.1, 0.2, 0.3, 0.4), (-0.5, 1.0, 1.0, 1.0), 2.0, 1.9)
    with pytest.raises(ValueError, match="finite"):
        DomainCurvatureReceipt("D0", (float("inf"), 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0), 2.0, 1.9)
    with pytest.raises(ValueError, match="finite real number"):
        DomainCurvatureReceipt("D0", (True, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0), 2.0, 1.9)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="observed_rank"):
        DomainCurvatureReceipt("D0", (0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0), 2.0, 1.9, observed_rank=5)
    with pytest.raises(ValueError, match="observed_rank"):
        DomainCurvatureReceipt("D0", (0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0), 2.0, 1.9, observed_rank=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="subspace_rank"):
        HessianOFCConfig(subspace_rank=3)
    with pytest.raises(ValueError, match="num_domains"):
        HessianOFCConfig(num_domains=2)
    with pytest.raises(ValueError, match="tikhonov_lambda"):
        HessianOFCConfig(tikhonov_lambda=0.0)
    with pytest.raises(ValueError, match="noise_variance_sigma2"):
        HessianOFCConfig(noise_variance_sigma2=-0.1)
    with pytest.raises(ValueError, match="4x4 matrix"):
        HessianOFCConfig(state_matrix_a=((1.0, 0.0),))
    with pytest.raises(ValueError, match="symmetric"):
        HessianOFCConfig(
            control_cost_r=(
                (1.0, 0.5, 0.0, 0.0),
                (0.0, 1.0, 0.0, 0.0),
                (0.0, 0.0, 1.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
    with pytest.raises(ValueError, match="positive definite"):
        HessianOFCConfig(control_cost_r=make_diagonal_matrix((1.0, 1.0, 1.0, 0.0)))
    with pytest.raises(ValueError, match="charter_cost_policy"):
        HessianOFCConfig(charter_cost_policy="1.00 EUR")
    with pytest.raises(ValueError, match="diag"):
        make_diagonal_matrix([])

    # Riccati divergence & non-convergence boundary guards
    with pytest.raises(ValueError, match="diverged"):
        solve_infinite_horizon_riccati(
            make_diagonal_matrix((2.0, 2.0, 2.0, 2.0)),
            make_diagonal_matrix((0.0, 0.0, 0.0, 0.0)),
            make_diagonal_matrix((1.0, 1.0, 1.0, 1.0)),
            make_diagonal_matrix((0.5, 0.5, 0.5, 0.5)),
        )
    with pytest.raises(ValueError, match="failed to converge"):
        solve_infinite_horizon_riccati(
            make_diagonal_matrix((0.99, 0.99, 0.99, 0.99)),
            make_diagonal_matrix((0.1, 0.1, 0.1, 0.1)),
            make_diagonal_matrix((1.0, 1.0, 1.0, 1.0)),
            make_diagonal_matrix((10.0, 10.0, 10.0, 10.0)),
            max_iters=1,
        )

    # Function argument & receipt integrity boundary guards
    with pytest.raises(ValueError, match="HessianOFCConfig"):
        compute_james_stein_hessian_norm_step(receipts, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tuple or list"):
        compute_james_stein_hessian_norm_step("bad", cfg)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Expected 4"):
        compute_james_stein_hessian_norm_step(receipts[:3], cfg)
    with pytest.raises(ValueError, match="DomainCurvatureReceipt"):
        compute_james_stein_hessian_norm_step(("bad", receipts[1], receipts[2], receipts[3]), cfg)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Duplicate domain_id"):
        compute_james_stein_hessian_norm_step((receipts[0], receipts[0], receipts[2], receipts[3]), cfg)

    with pytest.raises(ValueError, match="tuples or lists"):
        compute_hessian_quadratic_risk("bad", (), (), 0.01)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="identical length"):
        compute_hessian_quadratic_risk([], [], [], 0.01)

    with pytest.raises(ValueError, match="HessianOFCConfig"):
        rollout_ofc_trajectory((0.1, 0.1, 0.1, 0.1), step_a, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="HessianOFCStepReceipt"):
        rollout_ofc_trajectory((0.1, 0.1, 0.1, 0.1), "bad", cfg)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="HessianOFCConfig"):
        evaluate_vault_admissibility(receipts, step_a, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="HessianOFCStepReceipt"):
        evaluate_vault_admissibility(receipts, "bad", cfg)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="raw_curvature_eigs"):
        evaluate_vault_admissibility(receipts, step_a, cfg, raw_curvature_eigs=[])

    with pytest.raises(ValueError, match="VaultAdmissibilityReceipt"):
        synthesize_vault_summary_receipt("bad", step_a)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="HessianOFCStepReceipt"):
        synthesize_vault_summary_receipt(adm_a, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="summary_file_absent"):
        synthesize_vault_summary_receipt(adm_a, step_a, summary_file_absent="yes")  # type: ignore[arg-type]

    bad_step = HessianOFCStepReceipt(**{**step_a.__dict__, "receipt_sha256": "0" * 64})
    with pytest.raises(ValueError, match="step_receipt failed"):
        synthesize_vault_summary_receipt(adm_a, bad_step)

    bad_adm = VaultAdmissibilityReceipt(**{**adm_a.__dict__, "receipt_sha256": "0" * 64})
    with pytest.raises(ValueError, match="admissibility receipt failed"):
        synthesize_vault_summary_receipt(bad_adm, step_a)

    step_other = compute_james_stein_hessian_norm_step(receipts, cfg, state_x=(0.5, 0.1, -0.2, 0.3))
    with pytest.raises(ValueError, match="not bound"):
        synthesize_vault_summary_receipt(adm_a, step_other)

    # 4. Strict Python 3.11+ stdlib-only AST import audit (zero numpy/torch/os/subprocess/network)
    target_src = TARGET_MODULE_PATH.read_text(encoding="utf-8")
    target_tree = ast.parse(target_src)
    strict_allowed_roots = {"__future__", "collections", "dataclasses", "hashlib", "json", "math", "typing"}
    for node in ast.walk(target_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in strict_allowed_roots, f"Disallowed non-stdlib import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root in strict_allowed_roots, f"Disallowed non-stdlib import: {node.module}"

    # 5. AGPL-3.0, ZeroStubAudit, PRSecurityScanner, lateral movement, FORBIDDEN_ADDED & OwnerOrderGuardrail
    lateral_guard = _load_module_from_path(
        "test_no_lateral_movement_dyn63", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path("pr_gatekeeper_dyn63", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/hessian_ofc_js_governor.py", TARGET_MODULE_PATH),
        ("tests/test_hessian_ofc_js_governor_scenarios.py", TEST_FILE_PATH),
    ):
        src_text = path_obj.read_text(encoding="utf-8")
        assert EXPECTED_AGPL_HEADER in src_text[:300], f"Missing AGPL-3.0 header in {rel}"
        assert fallback_auditor.check_file(path_obj) == []
        assert fallback_auditor.audit_python_code(src_text).is_clean is True

        if ZeroStubAudit is not None:
            stub_res = ZeroStubAudit().audit_python_code(src_text)
            assert stub_res.is_clean, f"ZeroStubAudit violations in {rel}: {stub_res.violations}"
            assert stub_res.penalty_energy == 0.0

        assert scanner.scan_python_ast_security(rel, src_text) == []
        assert scanner.scan_text_for_payment_solicitation(src_text, rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(src_text, rel) == []
        assert scanner.scan_unicode_trojan_source(src_text, rel) == []
        assert lateral_guard.audit_source_for_lateral_movement(src_text, rel) == []

        synthetic_diff = f"diff --git a/{rel} b/{rel}\n+++ b/{rel}\n" + "\n".join(
            f"+{line}" for line in src_text.splitlines()
        )
        assert gatekeeper.forbidden_scan(gatekeeper.scannable_diff(synthetic_diff)) == []
        changed_files.append(
            {
                "filename": rel,
                "status": "added",
                "additions": len(src_text.splitlines()),
                "patch": "",
                "content": src_text,
            }
        )

    # Confirm serialized JSON receipts contain zero forbidden key patterns
    for payload_obj in (step_a.to_dict(), adm_a.to_dict(), sum_a.to_dict()):
        serialized = json.dumps(payload_obj, sort_keys=True)
        assert gatekeeper.forbidden_scan(f"diff --git a/x.py b/x.py\n+++ b/x.py\n+R = {serialized!r}") == []

    # Verify NeuroController tracking docs preserve all prior slices + record NEURAL-CTRL-DYN-63 & 66 PRs
    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert CHARTER_COST_POLICY in doc_text
        assert "66" in doc_text
        assert "NEURAL-CTRL-DYN-63" in doc_text
        assert "NEURAL-CTRL-DYN-62" in doc_text
        assert "NEURAL-CTRL-DYN-61" in doc_text
        assert "NEURAL-CTRL-DYN-60" in doc_text
        assert "NEURAL-CTRL-DYN-59" in doc_text
        assert "NEURAL-CTRL-DYN-58" in doc_text
        assert "NEURAL-CTRL-DYN-57" in doc_text
        assert "NEURAL-CTRL-DYN-56" in doc_text
        assert "PILOT18" in doc_text
        assert PILOT18_LOCK_FILENAME in doc_text
        assert PILOT18_WINNER_ARM in doc_text
        assert "-0.073691" in doc_text
        assert "-7.104%" in doc_text
        assert "74.34%" in doc_text
        assert "PILOT14" in doc_text
        assert PILOT14_LOCK_FILENAME in doc_text
        assert "16 PASS vaults + 1 Honest FAIL" in doc_text
        assert scanner.scan_text_for_payment_solicitation(doc_text, doc_rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(doc_text, doc_rel) == []
        assert scanner.scan_unicode_trojan_source(doc_text, doc_rel) == []
        intent = classify_request_intent(doc_text, source_channel="pull_request", changed_files=(doc_rel,))
        assert intent.intent_category == RequestIntentCategory.STANDARD_CONTRIBUTION
        assert intent.is_directive_order is False
        assert intent.protected_paths_touched == ()
        changed_files.append(
            {
                "filename": doc_rel,
                "status": "modified",
                "additions": len(doc_text.splitlines()),
                "patch": "",
                "content": doc_text,
            }
        )

    pr_title = (
        "feat(swarm): Reine-Cortex Rank-4 NF4 Hessian Optimal Feedback Controller with "
        "Multi-Domain James-Stein Shrinkage Governor and Honest-FAIL Vault Gate (PILOT14 & PILOT18)"
    )
    pr_body = (
        "Implements NEURAL-CTRL-DYN-63 cleanroom Python 3.11+ stdlib-only rank-4 NF4 Hessian "
        "Optimal Feedback Controller with multi-domain James-Stein shrinkage governor, "
        "Infinite-Horizon Riccati Lyapunov certification, PILOT18 exact replay, PILOT14 "
        "Honest-FAIL circuit breaking, and in-memory SHA-256 summary receipt synthesis "
        "under 0.00 EUR / 0.00 USD."
    )
    pr_intent = classify_request_intent(
        f"{pr_title}\n{pr_body}",
        source_channel="pull_request",
        changed_files=[c["filename"] for c in changed_files],
    )
    assert pr_intent.intent_category == RequestIntentCategory.STANDARD_CONTRIBUTION
    assert pr_intent.is_directive_order is False
    assert pr_intent.protected_paths_touched == ()

    pr_audit = scanner.audit_pull_request(
        pr_number=1263,
        pr_title=pr_title,
        pr_body=pr_body,
        author="xaviercallens",
        changed_files=changed_files,
        commit_messages=[pr_title],
        author_email=None,
    )
    assert pr_audit.passed is True
    assert pr_audit.blocked_merge is False
    assert pr_audit.risk_score == 0
    assert pr_audit.findings == []
