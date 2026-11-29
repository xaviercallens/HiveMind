# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic CPU 5-scenario tests for NEURAL-CTRL-DYN-58: Risk-Sensitive H-Infinity OFC Innovation Controller."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hivemind.security.owner_order_guardrail import (
    RequestIntentCategory,
    classify_request_intent,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner
from hivemind.swarm.ofc_hinf_innovation_controller import (
    ANSE_MAXIMUM_PAIN,
    CERTIFICATE_OBJECT,
    CHARTER_COST_POLICY,
    CONTROLLER_SCHEMA,
    PILOT18_BENCHMARK_DELTA_NLL,
    PILOT18_BENCHMARK_RECOVERY_PCT,
    PILOT18_OFFLOAD_LOCK_SHA256_PREFIX,
    STEP_RECEIPT_OBJECT,
    TRAJECTORY_RECEIPT_OBJECT,
    CensoredStepReceipt,
    HInfInnovationController,
    HInfOFCConfig,
    HInfTrajectoryReceipt,
    RiccatiCertificate,
    canonical_json_bytes,
    compute_canonical_sha256,
    estimate_closed_loop_hinf_norm,
    solve_hinf_riccati,
    solve_lqr_riccati,
    verify_riccati_certificate,
    verify_step_receipt,
    verify_trajectory_receipt,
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
    """CI-safe AST fallback checking for empty/pass/NotImplementedError stubs."""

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
TARGET_MODULE_PATH = (
    REPO_ROOT / "src" / "hivemind" / "swarm" / "ofc_hinf_innovation_controller.py"
)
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


def _randn_np(seed: int, *shape: int) -> np.ndarray:
    """Deterministic CPU normal draws seeded via ``torch.Generator().manual_seed``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=torch.float64).numpy()


def test_s1_d4_nf4_adversarial_quantization_drift_recovery_and_l2_gain() -> None:
    """S1: d=4 NF4 adversarial quantization drift recovery (delta_nll < 0, recovery >= 74.34%, l2 gain <= gamma)."""
    cfg = HInfOFCConfig()
    assert cfg.state_dim == 4
    assert cfg.control_dim == 4
    assert cfg.disturbance_dim == 4
    assert cfg.obs_dim == 4

    ctrl = HInfInnovationController(cfg)
    cert = ctrl.certificate
    assert cert.mode == "hinf_minimax"
    assert cert.honest_fail is False
    assert cert.fail_reason is None
    assert cert.saddle_concave is True
    assert cert.lambda_min_saddle > cfg.saddle_tol
    assert cert.lambda_max_dt_p_d < cfg.gamma * cfg.gamma
    assert cert.riccati_residual < 1e-10
    assert cert.schur_stable is True
    assert cert.closed_loop_spectral_radius < 1.0
    assert cert.worst_case_spectral_radius < 1.0
    assert cert.l2_gain_certified is True
    assert cert.certified_gamma_bound == cfg.gamma
    assert cert.closed_loop_hinf_norm_estimate <= cfg.gamma
    assert cert.converged is True
    assert verify_riccati_certificate(cert) is True
    assert verify_riccati_certificate(cert.to_dict()) is True

    # Independently verify GDARE and Woodbury minimax gain identity K = (R + B^T P_tilde B)^{-1} B^T P_tilde A
    p_mat = cert.P
    gamma_sq = cfg.gamma * cfg.gamma
    lam_mat = np.eye(4) + (cfg.B @ np.linalg.inv(cfg.R) @ cfg.B.T - (1.0 / gamma_sq) * (cfg.D @ cfg.D.T)) @ p_mat
    p_check = cfg.Q + cfg.A.T @ p_mat @ np.linalg.solve(lam_mat, cfg.A)
    assert float(np.linalg.norm(p_mat - p_check, ord="fro")) < 1e-10

    p_tilde = p_mat + p_mat @ cfg.D @ np.linalg.solve(gamma_sq * np.eye(4) - cfg.D.T @ p_mat @ cfg.D, cfg.D.T @ p_mat)
    k_woodbury = np.linalg.solve(cfg.R + cfg.B.T @ p_tilde @ cfg.B, cfg.B.T @ p_tilde @ cfg.A)
    assert float(np.linalg.norm(cert.K - k_woodbury, ord="fro")) < 1e-10

    # Rollout under persistent adversarial NF4 quantization drift over D0..D3
    horizon = 40
    x0 = np.array([0.22, 0.18, 0.17, 0.16], dtype=np.float64)
    drift_bias = np.array([0.22, 0.19, 0.18, 0.17], dtype=np.float64)
    w_noise = 0.06 * _randn_np(5801, horizon, 4)
    disturbances = drift_bias[None, :] + w_noise
    v_noise = 0.005 * _randn_np(5802, horizon, 4)
    censoring_mask = [1] * horizon

    traj = ctrl.run_closed_loop(
        x0=x0,
        disturbances=disturbances,
        censoring_mask=censoring_mask,
        measurement_noises=v_noise,
        x_hat0=x0,
        experiment_id="PILOT18-S1-D4-ADVERSARIAL-NF4",
    )

    assert traj.state_dim == 4
    assert traj.horizon == horizon
    assert traj.observed_steps == horizon
    assert traj.censored_steps == 0
    assert traj.delta_nll < 0.0
    assert traj.delta_nll <= PILOT18_BENCHMARK_DELTA_NLL
    assert traj.perplexity_delta_pct < 0.0
    assert traj.quantization_recovery_pct >= PILOT18_BENCHMARK_RECOVERY_PCT
    assert traj.meets_pilot18_recovery_benchmark is True
    assert traj.empirical_l2_gain <= cfg.gamma
    assert traj.dissipation_adjusted_l2_gain <= cfg.gamma
    assert traj.l2_gain_within_gamma is True
    assert traj.verdict == "PASS"
    assert traj.guard_ok is True
    assert traj.anse_energy_delta == traj.delta_nll
    assert traj.cost_charter == CHARTER_COST_POLICY
    assert traj.vault_lock_sha256_ref == PILOT18_OFFLOAD_LOCK_SHA256_PREFIX
    assert verify_trajectory_receipt(traj) is True
    assert verify_trajectory_receipt(traj.to_dict()) is True

    # Zero-initial-state exact worst-case minimax adversary test (||z||_2 / ||w||_2 <= gamma)
    x_wc = np.zeros(4, dtype=np.float64)
    w_adv = np.zeros((30, 4), dtype=np.float64)
    excite = 0.25 * _randn_np(5803, 30, 4)
    for t in range(30):
        w_t = cert.K_w @ x_wc + excite[t]
        w_adv[t] = w_t
        u_t = -(cert.K @ x_wc)
        x_wc = cfg.A @ x_wc + cfg.B @ u_t + cfg.D @ w_t
    traj_wc = ctrl.run_closed_loop(
        x0=np.zeros(4),
        disturbances=w_adv,
        censoring_mask=[1] * 30,
        experiment_id="PILOT18-S1-WORST-CASE-L2",
    )
    assert traj_wc.empirical_l2_gain <= cfg.gamma + 1e-9
    assert traj_wc.dissipation_adjusted_l2_gain <= cfg.gamma + 1e-9
    assert traj_wc.verdict == "PASS"


def test_s2_censored_observation_epochs_joseph_psd_and_bounded_trace() -> None:
    """S2: Interleaved censored epochs (c_t=0 vault-only vs c_t=1) preserve Joseph PSD covariance & bounded trace."""
    cfg = HInfOFCConfig(vault_lock_sha256_ref=PILOT18_OFFLOAD_LOCK_SHA256_PREFIX)
    ctrl = HInfInnovationController(cfg)

    horizon = 36
    # Interleave observed (c_t=1) and locked/summary-less vault epochs (c_t=0, e.g. pilot11/17/18 bb371477)
    mask: list[int] = [1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1] * 3
    x0 = np.array([0.25, -0.20, 0.18, -0.15], dtype=np.float64)
    w_seq = 0.08 * _randn_np(5811, horizon, 4) + np.array([0.12, 0.10, 0.10, 0.08])[None, :]
    v_seq = 0.02 * _randn_np(5812, horizon, 4)

    traj = ctrl.run_closed_loop(
        x0=x0,
        disturbances=w_seq,
        censoring_mask=mask,
        measurement_noises=v_seq,
        experiment_id="PILOT18-S2-CENSORED-BB371477",
    )

    assert traj.observed_steps == sum(mask)
    assert traj.censored_steps == horizon - sum(mask)
    assert traj.censored_steps > traj.observed_steps
    assert traj.min_covariance_eigenvalue >= -cfg.psd_tol
    assert traj.max_covariance_asymmetry <= cfg.symmetry_tol
    assert math.isfinite(traj.max_covariance_trace)
    assert traj.max_covariance_trace < 2.0
    assert traj.delta_nll < 0.0
    assert traj.verdict == "PASS"
    assert verify_trajectory_receipt(traj) is True

    # Verify exact Joseph-form PSD update on c_t=1 and zero-innovation prior propagation on c_t=0
    i_4 = np.eye(4, dtype=np.float64)
    for rec in traj.step_receipts:
        assert verify_step_receipt(rec) is True
        assert verify_step_receipt(rec.to_dict()) is True
        assert rec.covariance_min_eig >= -1e-12
        assert rec.covariance_asymmetry <= 1e-12
        if rec.c_t == 0:
            assert rec.observation_injected is False
            assert np.array_equal(rec.innovation, np.zeros(4))
            assert np.array_equal(rec.kalman_gain, np.zeros((4, 4)))
            assert np.array_equal(rec.x_hat_post, rec.x_hat_prior)
            assert np.array_equal(rec.P_post, rec.P_prior)
        else:
            assert rec.observation_injected is True
            i_lc = i_4 - rec.kalman_gain @ cfg.C
            p_joseph = i_lc @ rec.P_prior @ i_lc.T + rec.kalman_gain @ cfg.R_v @ rec.kalman_gain.T
            p_joseph = 0.5 * (p_joseph + p_joseph.T)
            assert float(np.max(np.abs(rec.P_post - p_joseph))) < 1e-12
            assert float(np.trace(rec.P_post)) < float(np.trace(rec.P_prior))

    # Direct step() check: even when dummy y_t is passed on c_t=0 (False), ZERO innovation is injected
    ctrl.reset(x_hat0=np.array([0.1, 0.2, 0.3, 0.4]))
    p_before = ctrl.p_prior
    x_before = ctrl.x_hat_prior
    rec_dummy = ctrl.step(False, y_t=np.array([99.0, -99.0, 50.0, -50.0]))  # type: ignore[arg-type]
    assert rec_dummy.c_t == 0
    assert rec_dummy.observation_injected is False
    assert np.array_equal(rec_dummy.x_hat_post, x_before)
    assert np.array_equal(rec_dummy.P_post, p_before)
    assert np.array_equal(rec_dummy.innovation, np.zeros(4))

    # Mildly unstable open-loop A (rho=1.05) with periodic c_t=1 receipts keeps covariance trace bounded
    cfg_unstable = HInfOFCConfig(
        A=1.05 * np.eye(2),
        B=0.90 * np.eye(2),
        D=0.25 * np.eye(2),
        C=np.eye(2),
        Q=np.eye(2),
        R=0.5 * np.eye(2),
        gamma=2.0,
    )
    ctrl_u = HInfInnovationController(cfg_unstable)
    traj_u = ctrl_u.run_closed_loop(
        x0=np.array([0.2, -0.2]),
        disturbances=0.05 * _randn_np(5815, 24, 2),
        censoring_mask=[1, 0] * 12,
        experiment_id="S2-UNSTABLE-PLANT-INTERMITTENT",
    )
    assert traj_u.certificate.schur_stable is True
    assert traj_u.max_covariance_trace < 1.0
    assert traj_u.min_covariance_eigenvalue >= -1e-12
    assert traj_u.verdict == "PASS"


def test_s3_subcritical_gamma_honest_fail_and_schur_stable_lqr_fallback() -> None:
    """S3: Sub-critical gamma triggers honest_fail=True with finite Schur-stable LQR fallback rho(A-BK) < 1.0."""
    # Case A: Immediate saddle-point concavity breach on iteration 1 (gamma^2 < lambda_max(D^T Q D))
    cfg_imm = HInfOFCConfig(gamma=0.45)
    ctrl_imm = HInfInnovationController(cfg_imm)
    cert_imm = ctrl_imm.certificate

    assert cert_imm.honest_fail is True
    assert cert_imm.mode == "lqr_fallback"
    assert cert_imm.fail_reason == "saddle_concavity_violated"
    assert cert_imm.theta == 0.0
    assert cert_imm.saddle_concave is False
    assert cert_imm.lambda_min_saddle <= cfg_imm.saddle_tol
    assert cert_imm.lambda_max_dt_p_d >= cfg_imm.gamma * cfg_imm.gamma - cfg_imm.saddle_tol
    assert cert_imm.l2_gain_certified is False
    assert cert_imm.certified_gamma_bound is None
    assert cert_imm.schur_stable is True
    assert cert_imm.closed_loop_spectral_radius < 1.0
    assert cert_imm.riccati_residual < 1e-10
    assert cert_imm.converged is True
    assert np.all(np.isfinite(cert_imm.P)) and np.all(np.isfinite(cert_imm.K))
    assert np.array_equal(cert_imm.K_w, np.zeros((4, 4)))
    assert verify_riccati_certificate(cert_imm) is True

    # Cross-check exact LQR gain formula K = (R + B^T P_lqr B)^{-1} B^T P_lqr A
    k_ref = np.linalg.solve(
        cfg_imm.R + cfg_imm.B.T @ cert_imm.P @ cfg_imm.B,
        cfg_imm.B.T @ cert_imm.P @ cfg_imm.A,
    )
    assert float(np.linalg.norm(cert_imm.K - k_ref, ord="fro")) < 1e-12
    assert float(np.max(np.abs(np.linalg.eigvals(cfg_imm.A - cfg_imm.B @ cert_imm.K)))) < 1.0

    # Case B: Dynamic iterative breakdown (passes iteration 1 on Q, fails on subsequent iterate as P grows)
    cfg_dyn = HInfOFCConfig(gamma=0.60)
    cert_dyn = solve_hinf_riccati(cfg_dyn)
    assert cert_dyn.honest_fail is True
    assert cert_dyn.fail_reason == "saddle_concavity_violated"
    assert cert_dyn.schur_stable is True
    assert cert_dyn.closed_loop_spectral_radius < 1.0
    assert cert_dyn.riccati_residual < 1e-10

    # Case C: Non-convergence trigger (max_riccati_iters=1) falls back cleanly to LQR
    cfg_nc = HInfOFCConfig(gamma=1.5, max_riccati_iters=1)
    cert_nc = solve_hinf_riccati(cfg_nc)
    assert cert_nc.honest_fail is True
    assert cert_nc.fail_reason == "riccati_not_converged"
    assert cert_nc.schur_stable is True

    # Case D: Open-loop unstable plant (rho(A)=1.15) with sub-critical gamma still gets Schur-stable LQR fallback
    cfg_unstab = HInfOFCConfig(
        A=1.15 * np.eye(2),
        B=0.80 * np.eye(2),
        D=0.60 * np.eye(2),
        C=np.eye(2),
        Q=2.0 * np.eye(2),
        R=0.5 * np.eye(2),
        gamma=0.50,
    )
    cert_unstab = solve_hinf_riccati(cfg_unstab)
    assert cert_unstab.honest_fail is True
    assert cert_unstab.schur_stable is True
    assert cert_unstab.closed_loop_spectral_radius < 1.0

    # Case E: Unstabilizable plant (B=0, A=1.25) triggers riccati_diverged and finite HONEST_FAIL certificate
    cfg_unctrl = HInfOFCConfig(
        A=[[1.25]],
        B=[[0.0]],
        D=[[0.0]],
        C=[[1.0]],
        Q=[[1.0]],
        R=[[1.0]],
        gamma=2.0,
        max_riccati_iters=100,
    )
    cert_unctrl = solve_hinf_riccati(cfg_unctrl)
    assert cert_unctrl.honest_fail is True
    assert cert_unctrl.fail_reason == "riccati_diverged"
    assert cert_unctrl.schur_stable is False
    assert cert_unctrl.closed_loop_hinf_norm_estimate == ANSE_MAXIMUM_PAIN
    assert math.isinf(
        estimate_closed_loop_hinf_norm(
            np.array([[1.25]]),
            np.array([[0.1]]),
            np.array([[1.0]]),
            np.array([[0.0]]),
            np.array([[1.0]]),
        )
    )

    # Case F: Closed-loop rollout under honest_fail=True emits Honest-FAIL verdict with finite stabilized trajectory
    traj_fail = ctrl_imm.run_closed_loop(
        x0=np.array([0.2, 0.2, 0.2, 0.2]),
        disturbances=0.05 * _randn_np(5821, 16, 4),
        censoring_mask=[1, 0] * 8,
        experiment_id="PILOT14-S3-HONEST-FAIL-LQR-FALLBACK",
    )
    assert traj_fail.verdict == "HONEST_FAIL"
    assert traj_fail.guard_ok is False
    assert traj_fail.anse_energy_delta == ANSE_MAXIMUM_PAIN
    assert np.all(np.isfinite(traj_fail.closed_loop_states))
    assert np.all(np.isfinite(traj_fail.controls))
    assert verify_trajectory_receipt(traj_fail) is True


def test_s4_zero_state_zero_disturbance_fixed_point_and_riccati_residual() -> None:
    """S4: Zero-state/zero-disturbance fixed-point equilibrium and <1e-10 Riccati residual."""
    cfg = HInfOFCConfig()
    ctrl = HInfInnovationController(cfg)

    assert ctrl.config is cfg
    assert ctrl.certificate.riccati_residual < 1e-10
    assert ctrl.gain_k.shape == (4, 4)

    horizon = 20
    zeros_x = np.zeros(4, dtype=np.float64)
    zeros_w = np.zeros((horizon, 4), dtype=np.float64)
    zeros_v = np.zeros((horizon, 4), dtype=np.float64)
    alt_mask = [1, 0] * (horizon // 2)

    traj = ctrl.run_closed_loop(
        x0=zeros_x,
        disturbances=zeros_w,
        censoring_mask=alt_mask,
        measurement_noises=zeros_v,
        x_hat0=zeros_x,
        p0=cfg.P0,
        experiment_id="S4-ZERO-EQUILIBRIUM",
    )

    assert traj.certificate.riccati_residual < 1e-10
    assert np.array_equal(traj.closed_loop_states, np.zeros((horizon + 1, 4)))
    assert np.array_equal(traj.open_loop_states, np.zeros((horizon + 1, 4)))
    assert np.array_equal(traj.controls, np.zeros((horizon, 4)))
    assert traj.open_loop_nll_surrogate == 0.0
    assert traj.closed_loop_nll_surrogate == 0.0
    assert traj.delta_nll == 0.0
    assert traj.perplexity_delta_pct == 0.0
    assert traj.quantization_recovery_pct == 0.0
    assert traj.z_l2_norm == 0.0
    assert traj.w_l2_norm == 0.0
    assert traj.empirical_l2_gain == 0.0
    assert traj.dissipation_adjusted_l2_gain == 0.0
    assert traj.l2_gain_within_gamma is True
    assert traj.verdict == "PASS"
    assert traj.guard_ok is True
    assert verify_trajectory_receipt(traj) is True

    for step_rec in traj.step_receipts:
        assert np.array_equal(step_rec.x_hat_prior, zeros_x)
        assert np.array_equal(step_rec.x_hat_post, zeros_x)
        assert np.array_equal(step_rec.innovation, zeros_x)
        assert np.array_equal(step_rec.control_u, zeros_x)
        assert step_rec.step_stage_cost_z_sq == 0.0
        assert step_rec.step_nll_delta == 0.0
        assert step_rec.covariance_min_eig >= -1e-12
        assert step_rec.covariance_asymmetry <= 1e-12

    # Direct online step() without true_state/open_loop_state also holds exact zero equilibrium
    ctrl.reset()
    online_rec = ctrl.step(1, y_t=np.zeros(4))
    assert online_rec.step_nll_delta == 0.0
    assert online_rec.step_stage_cost_z_sq == 0.0
    assert np.array_equal(online_rec.control_u, zeros_x)


def test_s5_scalar_d1_edge_case_valueerror_guards_sha256_and_security_gates() -> None:
    """S5: Scalar d=1 edge case, invalid-matrix ValueError guards, SHA-256 reproducibility & compliance gates."""
    # 1. Scalar d=1 exact analytical quadratic root verification & closed-loop run
    a_s, b_s, d_s, q_s, r_s, g_s = 0.95, 0.80, 0.30, 2.0, 0.50, 1.50
    cfg_d1 = HInfOFCConfig(
        A=[[a_s]],
        B=[[b_s]],
        D=[[d_s]],
        C=[[1.0]],
        Q=[[q_s]],
        R=[[r_s]],
        Q_w=[[0.04]],
        R_v=[[0.01]],
        P0=[[0.05]],
        gamma=g_s,
    )
    assert cfg_d1.state_dim == 1
    ctrl_d1 = HInfInnovationController(cfg_d1)
    cert_d1 = ctrl_d1.certificate
    assert cert_d1.honest_fail is False
    assert cert_d1.riccati_residual < 1e-12

    # Exact scalar quadratic: alpha * p^2 + (1 - a^2 - q * alpha) * p - q = 0
    alpha = (b_s * b_s) / r_s - (d_s * d_s) / (g_s * g_s)
    b_coef = 1.0 - a_s * a_s - q_s * alpha
    p_exact = (-b_coef + math.sqrt(b_coef * b_coef + 4.0 * alpha * q_s)) / (2.0 * alpha)
    assert abs(float(cert_d1.P[0, 0]) - p_exact) < 1e-11

    # Also verify non-d4 auto-default matrix fill when only A (d=2) is supplied
    cfg_d2_auto = HInfOFCConfig(A=[[0.9, 0.0], [0.0, 0.9]])
    assert cfg_d2_auto.state_dim == 2
    assert cfg_d2_auto.B.shape == (2, 2)
    assert solve_hinf_riccati(cfg_d2_auto).honest_fail is False

    # Standalone solve_lqr_riccati direct check
    p_lqr, k_lqr, lqr_res, rho_lqr, _, lqr_conv = solve_lqr_riccati(
        cfg_d1.A, cfg_d1.B, cfg_d1.Q, cfg_d1.R
    )
    assert lqr_conv is True and lqr_res < 1e-10 and rho_lqr < 1.0
    assert float(p_lqr[0, 0]) < p_exact  # Risk-sensitive H-inf P >= LQR P
    assert float(k_lqr[0, 0]) > 0.0

    # Bit-exact SHA-256 vault receipt reproducibility across two independent controllers
    w_d1 = 0.15 + 0.04 * _randn_np(5831, 20, 1)
    mask_d1 = [1, 0, 1, 1, 0] * 4
    traj_a = HInfInnovationController(cfg_d1).run_closed_loop(
        x0=[0.1], disturbances=w_d1, censoring_mask=mask_d1, experiment_id="S5-SCALAR-REPRO"
    )
    traj_b = HInfInnovationController(cfg_d1).run_closed_loop(
        x0=[0.1], disturbances=w_d1, censoring_mask=mask_d1, experiment_id="S5-SCALAR-REPRO"
    )
    assert traj_a.delta_nll < 0.0
    assert traj_a.empirical_l2_gain <= g_s
    assert traj_a.certificate.certificate_sha256 == traj_b.certificate.certificate_sha256
    assert traj_a.vault_audit_sha256 == traj_b.vault_audit_sha256
    assert [s.receipt_sha256 for s in traj_a.step_receipts] == [
        s.receipt_sha256 for s in traj_b.step_receipts
    ]
    assert len(traj_a.vault_audit_sha256) == 64
    assert canonical_json_bytes({"z": -0.0, "a": np.int64(1), "b": np.bool_(True), "n": None}) == (
        b'{"a":1,"b":true,"n":null,"z":0.0}'
    )

    # 2. Strict ValueError guards for invalid matrices, scalars, censoring flags, and canonicalization
    with pytest.raises(ValueError):
        HInfOFCConfig(gamma=0.0)
    with pytest.raises(ValueError):
        HInfOFCConfig(gamma=-1.0)
    with pytest.raises(ValueError):
        HInfOFCConfig(gamma=float("nan"))
    with pytest.raises(ValueError):
        HInfOFCConfig(gamma=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HInfOFCConfig(max_riccati_iters=0)
    with pytest.raises(ValueError):
        HInfOFCConfig(max_riccati_iters=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HInfOFCConfig(vault_lock_sha256_ref="   ")
    with pytest.raises(ValueError):
        HInfOFCConfig(A=[[1.0, 0.0]])  # non-square A
    with pytest.raises(ValueError):
        HInfOFCConfig(A=[1.0, 2.0])  # 1D A
    with pytest.raises(ValueError):
        HInfOFCConfig(A="bad")
    with pytest.raises(ValueError):
        HInfOFCConfig(A=[[True]])
    with pytest.raises(ValueError):
        HInfOFCConfig(A=[[1.0], [1.0, 2.0]])  # ragged array
    with pytest.raises(ValueError):
        HInfOFCConfig(A=[[float("inf")]])
    with pytest.raises(ValueError):
        HInfOFCConfig(A=[[0.9]], B=[[1.0], [2.0]])  # B row mismatch
    with pytest.raises(ValueError):
        HInfOFCConfig(A=[[0.9]], B=[[1.0]], D=[[1.0], [2.0]])  # D row mismatch
    with pytest.raises(ValueError):
        HInfOFCConfig(A=[[0.9]], B=[[1.0]], D=[[0.2]], C=[[1.0, 2.0]])  # C col mismatch
    with pytest.raises(ValueError):
        HInfOFCConfig(
            A=[[0.9, 0.0], [0.0, 0.9]],
            Q=[[1.0, 0.5], [0.0, 1.0]],  # non-symmetric Q
        )
    with pytest.raises(ValueError):
        HInfOFCConfig(
            A=[[0.9, 0.0], [0.0, 0.9]],
            Q=[[1.0, 0.0], [0.0, -0.5]],  # non-PSD Q
        )
    with pytest.raises(ValueError):
        HInfOFCConfig(
            A=[[0.9, 0.0], [0.0, 0.9]],
            R=[[1.0, 0.0], [0.0, 0.0]],  # non-PD R
        )
    with pytest.raises(ValueError):
        HInfOFCConfig(
            A=[[0.9]],
            R_v=[[0.0]],  # non-PD R_v
        )
    with pytest.raises(ValueError):
        HInfOFCConfig(
            A=[[0.9]],
            P0=[[-0.1]],  # non-PSD P0
        )

    # Runtime vector, censoring, and rollout validation guards
    with pytest.raises(ValueError):
        ctrl_d1.step(2, y_t=[0.0])
    with pytest.raises(ValueError):
        ctrl_d1.step(1, y_t=None)
    with pytest.raises(ValueError):
        ctrl_d1.step(1, y_t="bad")
    with pytest.raises(ValueError):
        ctrl_d1.step(1, y_t=[True])
    with pytest.raises(ValueError):
        ctrl_d1.step(1, y_t=[0.0, 1.0])
    with pytest.raises(ValueError):
        ctrl_d1.step(1, y_t=[float("nan")])
    with pytest.raises(ValueError):
        ctrl_d1.run_closed_loop(x0=[0.0], disturbances=[[0.1, 0.2]], censoring_mask=[1])
    with pytest.raises(ValueError):
        ctrl_d1.run_closed_loop(x0=[0.0], disturbances=[[0.1]], censoring_mask=[1, 0])

    # Canonical JSON & verifier error / tamper rejection guards
    with pytest.raises(ValueError):
        canonical_json_bytes("not-a-map")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        canonical_json_bytes({1: "x"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        canonical_json_bytes({"bad": object()})
    with pytest.raises(ValueError):
        canonical_json_bytes({"bad": float("nan")})
    with pytest.raises(ValueError):
        verify_riccati_certificate("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        verify_step_receipt("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        verify_trajectory_receipt("bad")  # type: ignore[arg-type]

    # Tamper detection on certificate, step receipt, and trajectory receipt
    assert verify_riccati_certificate({**cert_d1.to_dict(), "schema": "wrong"}) is False
    assert verify_riccati_certificate({**cert_d1.to_dict(), "certificate_sha256": "short"}) is False
    assert verify_riccati_certificate({**cert_d1.to_dict(), "gamma": float("nan")}) is False
    forged_cert_1 = {**cert_d1.to_dict(), "mode": "lqr_fallback"}
    forged_cert_1["certificate_sha256"] = compute_canonical_sha256(
        {k: v for k, v in forged_cert_1.items() if k != "certificate_sha256"}
    )
    assert verify_riccati_certificate(forged_cert_1) is False
    forged_cert_2 = {**cert_d1.to_dict(), "honest_fail": True, "mode": "hinf_minimax"}
    forged_cert_2["certificate_sha256"] = compute_canonical_sha256(
        {k: v for k, v in forged_cert_2.items() if k != "certificate_sha256"}
    )
    assert verify_riccati_certificate(forged_cert_2) is False

    step0 = traj_a.step_receipts[0]
    forged_step = {**step0.to_dict(), "observation_injected": False}
    forged_step["receipt_sha256"] = compute_canonical_sha256(
        {k: v for k, v in forged_step.items() if k != "receipt_sha256"}
    )
    assert verify_step_receipt(forged_step) is False
    assert verify_step_receipt({**step0.to_dict(), "object": "wrong"}) is False

    assert verify_trajectory_receipt({**traj_a.to_dict(), "cost_charter": "1.00 USD"}) is False
    assert verify_trajectory_receipt({**traj_a.to_dict(), "vault_audit_sha256": "bad"}) is False
    forged_traj_v = {**traj_a.to_dict(), "verdict": "UNKNOWN"}
    forged_traj_v["vault_audit_sha256"] = compute_canonical_sha256(
        {k: v for k, v in forged_traj_v.items() if k != "vault_audit_sha256"}
    )
    assert verify_trajectory_receipt(forged_traj_v) is False
    forged_traj_g = {**traj_a.to_dict(), "guard_ok": False}
    forged_traj_g["vault_audit_sha256"] = compute_canonical_sha256(
        {k: v for k, v in forged_traj_g.items() if k != "vault_audit_sha256"}
    )
    assert verify_trajectory_receipt(forged_traj_g) is False

    # Broken step hash-chain / bad certificate on dataclass instance
    bad_cert_obj = RiccatiCertificate(
        **{**cert_d1.__dict__, "certificate_sha256": "0" * 64}
    )
    bad_traj_cert = HInfTrajectoryReceipt(**{**traj_a.__dict__, "certificate": bad_cert_obj})
    assert verify_trajectory_receipt(bad_traj_cert) is False
    bad_step_obj = CensoredStepReceipt(
        **{**traj_a.step_receipts[0].__dict__, "prev_receipt_sha256": "f" * 64}
    )
    bad_traj_chain = HInfTrajectoryReceipt(
        **{**traj_a.__dict__, "step_receipts": (bad_step_obj,) + traj_a.step_receipts[1:]}
    )
    assert verify_trajectory_receipt(bad_traj_chain) is False

    # 3. Cleanroom stdlib+NumPy import audit, AGPL-3.0, ZeroStubAudit, PRSecurityScanner,
    #    lateral movement, FORBIDDEN_ADDED, and OwnerOrderGuardrail compliance gates
    target_src = TARGET_MODULE_PATH.read_text(encoding="utf-8")
    target_tree = ast.parse(target_src)
    allowed_roots = set(sys.stdlib_module_names) | {"numpy", "__future__"}
    forbidden_stdlib = {"subprocess", "socket", "urllib", "http", "pickle", "marshal", "os", "pty"}
    for node in ast.walk(target_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in allowed_roots and root not in forbidden_stdlib, (
                    f"Disallowed import: {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root in allowed_roots and root not in forbidden_stdlib, (
                f"Disallowed import: {node.module}"
            )

    lateral_guard = _load_module_from_path(
        "test_no_lateral_movement_dyn58", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path(
        "pr_gatekeeper_dyn58", REPO_ROOT / "scripts" / "pr_gatekeeper.py"
    )
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/ofc_hinf_innovation_controller.py", TARGET_MODULE_PATH),
        ("tests/test_ofc_hinf_innovation_controller_scenarios.py", TEST_FILE_PATH),
    ):
        src_text = path_obj.read_text(encoding="utf-8")
        assert EXPECTED_AGPL_HEADER in src_text[:300], f"Missing AGPL-3.0 header in {rel}"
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

    # Confirm serialized JSON receipts contain zero forbidden patterns (e.g. no JSON key 'score' + digit)
    for payload in (cert_d1.to_dict(), step0.to_dict(), traj_a.to_dict()):
        serialized = json.dumps(payload, sort_keys=True)
        assert (
            gatekeeper.forbidden_scan(f"diff --git a/x.py b/x.py\n+++ b/x.py\n+S = {serialized!r}")
            == []
        )

    # Verify NeuroController tracking docs contain NEURAL-CTRL-DYN-58, 61 merged PRs, and PILOT18/14 receipts
    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert CHARTER_COST_POLICY in doc_text
        assert "61" in doc_text
        assert "NEURAL-CTRL-DYN-58" in doc_text
        assert "NEURAL-CTRL-DYN-57" in doc_text
        assert "NEURAL-CTRL-DYN-56" in doc_text
        assert "NEURAL-CTRL-DYN-51" in doc_text
        assert "PILOT18" in doc_text
        assert "bb371477" in doc_text
        assert "-0.073691" in doc_text
        assert "74.34%" in doc_text
        assert "PILOT14" in doc_text
        assert "+1.025%" in doc_text
        assert scanner.scan_text_for_payment_solicitation(doc_text, doc_rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(doc_text, doc_rel) == []
        assert scanner.scan_unicode_trojan_source(doc_text, doc_rel) == []
        intent = classify_request_intent(
            doc_text, source_channel="pull_request", changed_files=(doc_rel,)
        )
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
        "feat(swarm): Risk-Sensitive H-Infinity OFC Innovation Controller with "
        "Censored-Receipt Filtering and Honest-Fail LQR Fallback (PILOT14 & PILOT18)"
    )
    pr_body = (
        "Implements NEURAL-CTRL-DYN-58 cleanroom stdlib+NumPy Risk-Sensitive H-Infinity OFC "
        "Innovation Controller with minimax saddle-point Riccati certification, Honest-Fail "
        "Schur-stable LQR fallback, censored-receipt Joseph-form Kalman innovation filtering "
        "(modeling Pilot 11/17/18 vault-only epochs such as bb371477), Pilot 18 NLL recovery "
        "surrogate metrics, and canonical SHA-256 vault audit digests under 0.00 EUR / 0.00 USD."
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
        pr_number=1258,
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
    assert CONTROLLER_SCHEMA == "hivemind.ofc_hinf_innovation_controller/1"
    assert CERTIFICATE_OBJECT == "hivemind.ofc_hinf_riccati_certificate"
    assert STEP_RECEIPT_OBJECT == "hivemind.ofc_hinf_censored_step_receipt"
    assert TRAJECTORY_RECEIPT_OBJECT == "hivemind.ofc_hinf_trajectory_receipt"
