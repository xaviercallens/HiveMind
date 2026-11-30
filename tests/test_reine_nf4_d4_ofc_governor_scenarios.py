# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic CPU 5-scenario tests for NEURAL-CTRL-DYN-64:
Reine-Cortex NF4+D4 Optimal Feedback Control (OFC) Multi-Domain Lyapunov Governor
(PILOT14 & PILOT18).
"""

from __future__ import annotations

import ast
import copy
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
from hivemind.swarm.reine_nf4_d4_ofc_governor import (
    ANSE_MAXIMUM_PAIN,
    CHARTER_COST_POLICY,
    DECISION_OBJECT_TYPE,
    NF4_BASE_FOOTPRINT_RATIO,
    PILOT14_LOCK_FILENAME,
    PILOT18_ARM5_DELTA_L_NF4,
    PILOT18_ARM5_DELTA_NLL,
    PILOT18_ARM5_PPL_DELTA_PCT_ROUNDED,
    PILOT18_ARM5_RECOVERY_RATIO,
    PILOT18_CANONICAL_DOMAINS,
    PILOT18_FP16_FOOTPRINT_RATIO,
    PILOT18_LOCK_FILENAME,
    PILOT18_LOCKED_UTC,
    PILOT18_SHA256_PREFIX,
    PILOT18_WINNER_ARM,
    PPL_CONSISTENCY_TOL,
    RECEIPT_OBJECT_TYPE,
    SCHEMA_VERSION,
    OFCControllerConfig,
    OFCGovernanceDecision,
    PilotVaultReceipt,
    build_pilot18_arm5_canonical_receipt,
    canonical_json_bytes,
    compute_canonical_sha256,
    compute_expected_ppl_delta_pct,
    compute_recovery_ratio,
    evaluate_lyapunov_decrease,
    govern_nf4_d4_ofc_step,
    make_diagonal_matrix,
    project_memory_budget_kkt,
    reconcile_offload_lock_receipt,
    rollout_closed_loop_trajectory,
    solve_dare,
    validate_pilot_vault_receipt,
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
TARGET_MODULE_PATH = REPO_ROOT / "src" / "hivemind" / "swarm" / "reine_nf4_d4_ofc_governor.py"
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
    """Deterministic CPU normal draws via ``torch.Generator().manual_seed``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=torch.float64).numpy()


def _make_pilot18_offload_lock_payload() -> dict[str, Any]:
    """In-memory PILOT18 Qwen2.5-1.5B ``pilots_offload`` lock payload (no summary JSON)."""
    return {
        "schema": "hivemind.pilot18_locked_vault/1",
        "preregistration": {
            "experiment_id": "PILOT18-LLM-GUIDED-QWEN25-15B-NF4-D4-HESSIAN-OFC-WSP-2026-11-28",
            "model_id": "Qwen/Qwen2.5-1.5B",
            "domains": list(PILOT18_CANONICAL_DOMAINS),
        },
        "selected_winner": PILOT18_WINNER_ARM,
        "storage_reports": {
            PILOT18_WINNER_ARM: {
                "bits_per_param": 4.7245,
                "fp16_mb": 2620.391,
                "quantized_mb": 773.747,
                "storage_ratio_vs_fp16": PILOT18_FP16_FOOTPRINT_RATIO,
            }
        },
        "virgin_vault_single_shot": {
            "exact_bitwise_rollback_max_err": 0.0,
            "fp32_reference": {
                "macro_nll": 2.4477261826395993,
                "per_domain": {
                    "D0_general_prose": 3.7753965616226197,
                    "D1_python_systems_code": 2.0830505013465883,
                    "D2_formal_math_lean4": 1.9497119724750518,
                    "D3_computational_physics": 1.9827456951141358,
                },
            },
            "naive_nf4_baseline": {
                "macro_nll": 2.546857027709484,
                "per_domain": {
                    "D0_general_prose": 3.8908626079559325,
                    "D1_python_systems_code": 2.172698771953583,
                    "D2_formal_math_lean4": 2.070964568853378,
                    "D3_computational_physics": 2.0529021620750427,
                },
            },
            "selected_winner": {
                "macro_nll": 2.4731657549738886,
                "per_domain": {
                    "D0_general_prose": 3.7819293260574343,
                    "D1_python_systems_code": 2.1018350422382355,
                    "D2_formal_math_lean4": 2.013126289844513,
                    "D3_computational_physics": 1.995772361755371,
                },
            },
        },
    }


def _make_pilot14_honest_fail_receipt() -> PilotVaultReceipt:
    """PILOT14 ModernBERT MLM Honest FAIL: D0 +1.0252% drift, aggregate dNLL = +0.000155."""
    base = (1.4000, 1.2500, 1.24952, 1.2000)
    cand = (1.4000 * 1.010252, 1.2500 * (1.0 - 0.01502), 1.2584522, 1.2000 * (1.0 - 0.00324))
    deltas = tuple(c - b for c, b in zip(cand, base, strict=True))
    delta_nll = sum(deltas) / len(deltas)
    delta_l_nf4 = 0.085
    return PilotVaultReceipt(
        pilot_id="PILOT14",
        arm_id="WSP_Unreg_FullDOF_FisherHeadNorm_MB",
        model_id="answerdotai/ModernBERT-base",
        lock_filename=PILOT14_LOCK_FILENAME,
        lock_sha256="14abcdef" + "0" * 56,
        locked_utc="2026-11-27T12:00:00Z",
        domain_names=PILOT18_CANONICAL_DOMAINS,
        domain_nll_baseline=base,
        domain_nll_candidate=cand,
        domain_delta_nll=deltas,
        nll_mean=sum(cand) / len(cand),
        delta_nll=delta_nll,
        ppl_delta_pct=compute_expected_ppl_delta_pct(delta_nll),
        delta_l_nf4=delta_l_nf4,
        recovery_ratio=compute_recovery_ratio(delta_nll, delta_l_nf4),
        footprint_ratio_vs_fp16=0.2953,
        verdict="FAIL",
        summary_present=True,
        archive_dir_populated=True,
        offload_lock_only=False,
    )


# ---------------------------------------------------------------------------
# Scenario 1: PILOT18 ARM5 Nominal Receipt & 4/4 Domain Convergence
# ---------------------------------------------------------------------------


def test_scenario_1_pilot18_arm5_nominal_receipt_and_four_domain_convergence() -> None:
    """Verify PILOT18 ARM5 nominal lock receipt, exact PPL/recovery identities, and 4/4 convergence."""
    receipt = build_pilot18_arm5_canonical_receipt()
    cfg = OFCControllerConfig()

    # Exact PILOT18 ARM5 quantitative anchors
    assert receipt.pilot_id == "PILOT18"
    assert receipt.arm_id == PILOT18_WINNER_ARM
    assert receipt.lock_filename == PILOT18_LOCK_FILENAME
    assert receipt.lock_sha256.startswith(PILOT18_SHA256_PREFIX)
    assert receipt.locked_utc == PILOT18_LOCKED_UTC
    assert receipt.offload_lock_only is True
    assert receipt.summary_present is False
    assert math.isclose(receipt.delta_nll, PILOT18_ARM5_DELTA_NLL, abs_tol=1e-12)
    assert round(receipt.ppl_delta_pct, 3) == PILOT18_ARM5_PPL_DELTA_PCT_ROUNDED
    assert abs(receipt.ppl_delta_pct - 100.0 * (math.exp(receipt.delta_nll) - 1.0)) <= PPL_CONSISTENCY_TOL
    assert math.isclose(receipt.delta_l_nf4, PILOT18_ARM5_DELTA_L_NF4, rel_tol=1e-12)
    assert math.isclose(receipt.delta_l_nf4, 0.099127, abs_tol=1e-6)
    assert math.isclose(receipt.recovery_ratio, PILOT18_ARM5_RECOVERY_RATIO, abs_tol=1e-12)
    assert receipt.footprint_ratio_vs_fp16 == PILOT18_FP16_FOOTPRINT_RATIO
    assert verify_receipt_digest(receipt) is True

    # Initial 4-domain NF4 quantization residual state around dL_NF4 = 0.099127 nats
    x0 = (0.115466, 0.089648, 0.121253, 0.070156)
    dec_a = govern_nf4_d4_ofc_step(x0, receipt, cfg)
    dec_b = govern_nf4_d4_ofc_step(x0, receipt, cfg)
    assert dec_a == dec_b
    assert dec_a.decision_sha256 == dec_b.decision_sha256
    assert verify_receipt_digest(dec_a) is True

    assert dec_a.guard_ok is True
    assert dec_a.verdict == "PASS"
    assert dec_a.offload_lock_only is True
    assert dec_a.summary_present is False
    assert dec_a.domains_improved == 4
    assert dec_a.total_domains == 4
    assert dec_a.max_domain_delta_nll < 0.0
    assert dec_a.rollback_triggered is False
    assert dec_a.rollback_max_err == 0.0
    assert math.isclose(dec_a.anse_energy, PILOT18_ARM5_DELTA_NLL, abs_tol=1e-12)
    assert dec_a.anse_energy < 0.0
    assert dec_a.ppl_consistency_err <= PPL_CONSISTENCY_TOL
    assert dec_a.closed_loop_spectral_radius < 1.0
    assert dec_a.lyapunov_certified is True
    assert dec_a.lyapunov_delta_v < 0.0
    assert math.isclose(dec_a.lyapunov_delta_v, dec_a.lyapunov_expected_delta_v, rel_tol=1e-10, abs_tol=1e-12)
    assert dec_a.projected_footprint_ratio <= PILOT18_FP16_FOOTPRINT_RATIO + 1e-12
    assert dec_a.effective_control == dec_a.projected_control
    assert all(u > 0.0 for u in dec_a.effective_control)
    assert dec_a.rejection_reasons == ()

    # Multi-step closed-loop 4-domain convergence trajectory
    traj = rollout_closed_loop_trajectory(x0, cfg, steps=10)
    assert traj["lyapunov_certified"] is True
    assert traj["strictly_monotone"] is True
    assert traj["closed_loop_spectral_radius"] < 1.0
    lyap_vals = traj["lyapunov_values"]
    assert all(lyap_vals[i + 1] < lyap_vals[i] for i in range(len(lyap_vals) - 1))
    assert float(np.linalg.norm(traj["states"][-1])) < 1e-2 * float(np.linalg.norm(x0))


# ---------------------------------------------------------------------------
# Scenario 2: DARE Riccati Fixed-Point & Strict Lyapunov Certificate
# ---------------------------------------------------------------------------


def test_scenario_2_dare_riccati_fixed_point_and_strict_lyapunov_certificate() -> None:
    """Verify exact DARE fixed point, Schur stability rho(A - B K*) < 1, and strict dV(x) < 0."""
    # Case 2A: Unstable coupled 4x4 open-loop system (rho(A) > 1) stabilized by DARE
    a_unstable = np.array(
        [
            [1.08, 0.04, 0.00, -0.02],
            [0.03, 1.05, 0.02, 0.00],
            [0.00, -0.03, 1.06, 0.03],
            [0.02, 0.00, 0.04, 1.04],
        ],
        dtype=np.float64,
    )
    assert float(np.max(np.abs(np.linalg.eigvals(a_unstable)))) > 1.0
    b_coupled = np.array(
        [
            [-0.45, -0.05, 0.00, 0.00],
            [0.00, -0.40, -0.04, 0.00],
            [0.00, 0.00, -0.42, -0.03],
            [-0.02, 0.00, 0.00, -0.38],
        ],
        dtype=np.float64,
    )
    q_spd = np.diag([2.5, 2.0, 1.8, 2.2]) + 0.15 * np.ones((4, 4), dtype=np.float64)
    r_spd = np.diag([0.7, 0.5, 0.6, 0.4])

    sol = solve_dare(a_unstable, b_coupled, q_spd, r_spd, tol=1e-13, max_iters=2000)
    assert sol.schur_stable is True
    assert sol.lyapunov_certified is True
    assert sol.closed_loop_spectral_radius < 1.0
    assert sol.dare_residual_norm < 1e-10
    assert sol.lyapunov_identity_err < 1e-10
    assert sol.p_min_eigenvalue > 0.0
    assert sol.lyapunov_max_eigenvalue < 0.0

    p_mat = np.asarray(sol.riccati_p, dtype=np.float64)
    k_mat = np.asarray(sol.gain_k, dtype=np.float64)
    a_cl = np.asarray(sol.closed_loop_a, dtype=np.float64)

    # Independent verification of P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q
    s_mat = r_spd + b_coupled.T @ p_mat @ b_coupled
    k_check = np.linalg.solve(s_mat, b_coupled.T @ p_mat @ a_unstable)
    p_rhs = a_unstable.T @ p_mat @ a_unstable - a_unstable.T @ p_mat @ b_coupled @ k_check + q_spd
    assert np.allclose(k_mat, k_check, atol=1e-11, rtol=1e-11)
    assert np.allclose(p_mat, p_rhs, atol=1e-10, rtol=1e-10)
    assert np.allclose(p_mat, p_mat.T, atol=1e-12)
    assert np.allclose(a_cl, a_unstable - b_coupled @ k_mat, atol=1e-12)

    # Strict Lyapunov decrease dV(x) = -x^T (Q + K*^T R K*) x < 0 across deterministic CPU draws
    samples = _randn_np(6402, 24, 4)
    w_exact = q_spd + k_mat.T @ r_spd @ k_mat
    for row in samples:
        if float(np.linalg.norm(row)) < 1e-9:  # pragma: no cover - measure zero
            continue
        v_curr, v_next, dv_direct, dv_expected = evaluate_lyapunov_decrease(row, sol)
        dv_manual = -float(row @ w_exact @ row)
        assert v_curr > 0.0
        assert v_next < v_curr
        assert dv_direct < 0.0
        assert math.isclose(dv_direct, dv_expected, rel_tol=1e-10, abs_tol=1e-12)
        assert math.isclose(dv_direct, dv_manual, rel_tol=1e-10, abs_tol=1e-12)

    # Case 2B: Deterministic random SPD ensemble (torch.Generator CPU)
    raw_q = _randn_np(6403, 4, 4)
    raw_r = _randn_np(6404, 4, 4)
    q_rand = raw_q.T @ raw_q + 0.5 * np.eye(4)
    r_rand = raw_r.T @ raw_r + 0.5 * np.eye(4)
    a_rand = 0.85 * np.eye(4) + 0.05 * _randn_np(6405, 4, 4)
    b_rand = -0.35 * np.eye(4)
    sol_rand = solve_dare(a_rand, b_rand, q_rand, r_rand)
    assert sol_rand.lyapunov_certified is True
    assert sol_rand.closed_loop_spectral_radius < 1.0
    assert sol_rand.dare_residual_norm < 1e-10

    # Case 2C: Non-stabilizable divergence & non-convergence guards
    with pytest.raises(ValueError, match="diverged"):
        solve_dare(2.0 * np.eye(4), np.zeros((4, 4)), np.eye(4), np.eye(4), max_iters=60)
    with pytest.raises(ValueError, match="failed to converge"):
        solve_dare(0.99 * np.eye(4), -0.1 * np.eye(4), np.eye(4), 10.0 * np.eye(4), max_iters=1)


# ---------------------------------------------------------------------------
# Scenario 3: Tight VRAM R^{-1}-Weighted KKT Budget Projection (<= 0.2953x FP16)
# ---------------------------------------------------------------------------


def test_scenario_3_tight_vram_r_inv_weighted_kkt_budget_projection() -> None:
    """Verify exact R^{-1}-weighted KKT Lagrangian bisection at r_max = 0.2953x FP16."""
    r_nf4 = NF4_BASE_FOOTPRINT_RATIO  # 0.265625
    r_max = PILOT18_FP16_FOOTPRINT_RATIO  # 0.2953
    c_weights = np.array([0.080, 0.030, 0.050, 0.025], dtype=np.float64)
    r_diag = np.array([0.40, 2.00, 0.80, 1.50], dtype=np.float64)

    # 3A: Inactive constraint (fits within budget without dual penalty)
    u_small = np.array([0.05, 0.10, 0.08, 0.12], dtype=np.float64)
    proj_inactive = project_memory_budget_kkt(u_small, c_weights, r_diag, r_nf4=r_nf4, r_max=r_max, u_max=1.0)
    assert proj_inactive.budget_active is False
    assert proj_inactive.kkt_lambda == 0.0
    assert np.allclose(proj_inactive.projected_control, u_small, atol=1e-14)
    assert proj_inactive.projected_footprint_ratio <= r_max
    assert proj_inactive.kkt_stationarity_err == 0.0
    assert proj_inactive.complementary_slackness_err == 0.0

    # 3B: Active tight VRAM budget with simultaneous lower (0.0) and upper (u_max) box hits
    u_raw = np.array([0.15, 0.95, 0.50, 0.60], dtype=np.float64)
    u_max = 0.70
    assert r_nf4 + float(np.dot(c_weights, np.clip(u_raw, 0.0, u_max))) > r_max

    proj = project_memory_budget_kkt(u_raw, c_weights, r_diag, r_nf4=r_nf4, r_max=r_max, u_max=u_max)
    u_star = np.asarray(proj.projected_control, dtype=np.float64)
    lam = proj.kkt_lambda

    assert proj.budget_active is True
    assert lam > 0.0
    assert proj.projected_footprint_ratio <= r_max + 1e-15
    assert abs(proj.projected_footprint_ratio - r_max) < 1e-11
    assert proj.kkt_stationarity_err < 1e-10
    assert proj.complementary_slackness_err < 1e-11
    assert proj.iterations >= 1

    # Exact closed-form KKT formula verification: u_d(lambda) = clip(u_raw,d - lambda * c_d / R_dd, 0, u_max)
    expected_u = np.clip(u_raw - lam * (c_weights / r_diag), 0.0, u_max)
    assert np.allclose(u_star, expected_u, atol=1e-12)
    # Verify both box boundaries and interior points were exercised
    assert u_star[0] == 0.0
    assert math.isclose(u_star[1], u_max, abs_tol=1e-12)
    assert 0.0 < u_star[3] < u_max

    # Prove R-weighted optimality over naive uniform scaling hitting the exact same budget
    u_clipped = np.clip(u_raw, 0.0, u_max)
    alpha = (r_max - r_nf4) / float(np.dot(c_weights, u_clipped))
    u_uniform = alpha * u_clipped
    assert abs((r_nf4 + float(np.dot(c_weights, u_uniform))) - r_max) < 1e-12
    obj_kkt = 0.5 * float(np.sum(r_diag * (u_star - u_raw) ** 2))
    obj_uniform = 0.5 * float(np.sum(r_diag * (u_uniform - u_raw) ** 2))
    assert obj_kkt < obj_uniform

    # 3C: Zero-headroom boundary r_nf4 == r_max forces zero actuation immediately
    proj_zero_headroom = project_memory_budget_kkt(u_raw, c_weights, r_diag, r_nf4=r_max, r_max=r_max, u_max=u_max)
    assert proj_zero_headroom.budget_active is True
    assert proj_zero_headroom.projected_control == (0.0, 0.0, 0.0, 0.0)
    assert proj_zero_headroom.projected_footprint_ratio == r_max

    # 3D: End-to-end governor invocation under tight budget activates KKT projection cleanly
    cfg_tight = OFCControllerConfig(
        memory_cost_weights=(0.080, 0.060, 0.070, 0.055),
        control_cost_r=make_diagonal_matrix((0.40, 1.20, 0.60, 1.00)),
        r_nf4=r_nf4,
        r_max=r_max,
        u_max=0.80,
    )
    receipt = build_pilot18_arm5_canonical_receipt()
    dec = govern_nf4_d4_ofc_step((0.45, 0.40, 0.38, 0.35), receipt, cfg_tight)
    assert dec.guard_ok is True
    assert dec.verdict == "PASS"
    assert dec.kkt_lambda > 0.0
    assert dec.projected_footprint_ratio <= r_max + 1e-15
    assert abs(dec.projected_footprint_ratio - r_max) < 1e-11
    assert dec.kkt_stationarity_err < 1e-10
    assert dec.effective_control == dec.projected_control


# ---------------------------------------------------------------------------
# Scenario 4: Pilot 14 Honest-FAIL Single-Domain Regression & PPL Mismatch
# ---------------------------------------------------------------------------


def test_scenario_4_pilot14_honest_fail_single_domain_regression_and_ppl_mismatch() -> None:
    """Reject aggregate-only gains (max_d dNLL_d >= 0), Pilot 14 Honest-FAIL, and PPL/digest mismatches."""
    x0 = (0.10, 0.09, 0.11, 0.08)

    # 4A: Deceptive aggregate-only gain: mean dNLL = -0.030 < 0, but D0 regresses (+0.014 > 0)
    base = (3.80, 2.20, 2.10, 2.05)
    deceptive_deltas = (+0.014, -0.048, -0.044, -0.042)  # mean = -0.030 < 0, max = +0.014 > 0
    cand = tuple(b + d for b, d in zip(base, deceptive_deltas, strict=True))
    dnll = sum(deceptive_deltas) / 4.0
    dl_nf4 = 0.10
    deceptive_receipt = PilotVaultReceipt(
        pilot_id="PILOT14_SYNTH_AGG_ONLY",
        arm_id="DECEPTIVE_AGGREGATE_ONLY_ARM",
        model_id="Qwen/Qwen2.5-1.5B",
        lock_filename=PILOT18_LOCK_FILENAME,
        lock_sha256=f"{PILOT18_SHA256_PREFIX}{'a' * 56}",
        locked_utc=PILOT18_LOCKED_UTC,
        domain_names=PILOT18_CANONICAL_DOMAINS,
        domain_nll_baseline=base,
        domain_nll_candidate=cand,
        domain_delta_nll=deceptive_deltas,
        nll_mean=sum(cand) / 4.0,
        delta_nll=dnll,
        ppl_delta_pct=compute_expected_ppl_delta_pct(dnll),
        delta_l_nf4=dl_nf4,
        recovery_ratio=compute_recovery_ratio(dnll, dl_nf4),
        footprint_ratio_vs_fp16=PILOT18_FP16_FOOTPRINT_RATIO,
        verdict="PASS",
        summary_present=False,
        archive_dir_populated=False,
        offload_lock_only=True,
    )
    dec_agg = govern_nf4_d4_ofc_step(x0, deceptive_receipt, OFCControllerConfig())
    assert dec_agg.guard_ok is False
    assert dec_agg.verdict == "FAIL"
    assert dec_agg.domains_improved == 3
    assert dec_agg.max_domain_delta_nll > 0.0
    assert dec_agg.rollback_triggered is True
    assert dec_agg.rollback_max_err == 0.0
    assert dec_agg.effective_control == (0.0, 0.0, 0.0, 0.0)
    assert dec_agg.anse_energy == ANSE_MAXIMUM_PAIN
    assert "domain_dominance_breach" in dec_agg.rejection_reasons
    assert verify_receipt_digest(dec_agg) is True

    # 4B: Pilot 14 ModernBERT Honest-FAIL replay (D0 +1.0252% drift, aggregate dNLL = +0.000155)
    p14_receipt = _make_pilot14_honest_fail_receipt()
    cfg_p14 = OFCControllerConfig(expected_sha256_prefix=None)
    dec_p14 = govern_nf4_d4_ofc_step(x0, p14_receipt, cfg_p14)
    assert dec_p14.guard_ok is False
    assert dec_p14.verdict == "FAIL"
    assert dec_p14.rollback_triggered is True
    assert dec_p14.effective_control == (0.0, 0.0, 0.0, 0.0)
    assert dec_p14.anse_energy == ANSE_MAXIMUM_PAIN
    assert "receipt_honest_fail_verdict" in dec_p14.rejection_reasons
    assert "domain_dominance_breach" in dec_p14.rejection_reasons
    assert "aggregate_nll_non_improving" in dec_p14.rejection_reasons
    assert verify_receipt_digest(dec_p14) is True

    # 4C: Perplexity-mismatch rejection (both subtle >1e-4 rounding drift & gross mismatch)
    nom = build_pilot18_arm5_canonical_receipt()
    for bad_ppl in (PILOT18_ARM5_PPL_DELTA_PCT_ROUNDED, -5.0):  # -7.104 has 1.284e-4 > 1e-4 error
        bad_ppl_receipt = PilotVaultReceipt(**{**nom.__dict__, "ppl_delta_pct": bad_ppl, "receipt_sha256": ""})
        dec_ppl = govern_nf4_d4_ofc_step(x0, bad_ppl_receipt, OFCControllerConfig())
        assert dec_ppl.guard_ok is False
        assert dec_ppl.verdict == "FAIL"
        assert dec_ppl.effective_control == (0.0, 0.0, 0.0, 0.0)
        assert dec_ppl.anse_energy == ANSE_MAXIMUM_PAIN
        assert "ppl_consistency_mismatch" in dec_ppl.rejection_reasons
        assert dec_ppl.ppl_consistency_err > PPL_CONSISTENCY_TOL

    # 4D: Digest tampering, wrong SHA-256 prefix, NLL/recovery inconsistency & footprint overflow
    tampered = PilotVaultReceipt(**{**nom.__dict__, "delta_nll": -0.073692})
    assert verify_receipt_digest(tampered) is False
    dec_tamp = govern_nf4_d4_ofc_step(x0, tampered, OFCControllerConfig())
    assert dec_tamp.guard_ok is False
    assert dec_tamp.anse_energy == ANSE_MAXIMUM_PAIN
    assert "receipt_sha256_tampered" in dec_tamp.rejection_reasons

    wrong_prefix = PilotVaultReceipt(**{**nom.__dict__, "lock_sha256": "deadbeef" + "0" * 56, "receipt_sha256": ""})
    dec_prefix = govern_nf4_d4_ofc_step(x0, wrong_prefix, OFCControllerConfig())
    assert dec_prefix.guard_ok is False
    assert "lock_sha256_prefix_mismatch" in dec_prefix.rejection_reasons

    bad_rec = PilotVaultReceipt(**{**nom.__dict__, "recovery_ratio": 0.85, "receipt_sha256": ""})
    dec_rec = govern_nf4_d4_ofc_step(x0, bad_rec, OFCControllerConfig())
    assert dec_rec.guard_ok is False
    assert "recovery_ratio_inconsistency" in dec_rec.rejection_reasons

    bad_nll = PilotVaultReceipt(**{**nom.__dict__, "nll_mean": 9.99, "receipt_sha256": ""})
    dec_nll = govern_nf4_d4_ofc_step(x0, bad_nll, OFCControllerConfig())
    assert dec_nll.guard_ok is False
    assert "nll_aggregate_inconsistency" in dec_nll.rejection_reasons

    over_fp = PilotVaultReceipt(**{**nom.__dict__, "footprint_ratio_vs_fp16": 0.35, "receipt_sha256": ""})
    dec_fp = govern_nf4_d4_ofc_step(x0, over_fp, OFCControllerConfig())
    assert dec_fp.guard_ok is False
    assert "receipt_footprint_exceeds_budget" in dec_fp.rejection_reasons

    # Forged re-hashed decisions violating semantic invariants MUST fail verify_receipt_digest
    valid_dec = govern_nf4_d4_ofc_step(x0, nom, OFCControllerConfig())
    assert verify_receipt_digest("not-a-receipt") is False  # type: ignore[arg-type]
    assert verify_receipt_digest(OFCGovernanceDecision(**{**valid_dec.__dict__, "decision_sha256": "0" * 64})) is False

    forged_pass_d = copy.deepcopy(valid_dec.to_dict())
    forged_pass_d["rollback_triggered"] = True
    forged_pass = OFCGovernanceDecision(
        **{
            **valid_dec.__dict__,
            "rollback_triggered": True,
            "decision_sha256": compute_canonical_sha256(forged_pass_d, exclude_keys=("decision_sha256",)),
        }
    )
    assert verify_receipt_digest(forged_pass) is False

    forged_fail_d = copy.deepcopy(dec_p14.to_dict())
    forged_fail_d["effective_control"] = [0.1, 0.0, 0.0, 0.0]
    forged_fail = OFCGovernanceDecision(
        **{
            **dec_p14.__dict__,
            "effective_control": (0.1, 0.0, 0.0, 0.0),
            "decision_sha256": compute_canonical_sha256(forged_fail_d, exclude_keys=("decision_sha256",)),
        }
    )
    assert verify_receipt_digest(forged_fail) is False


# ---------------------------------------------------------------------------
# Scenario 5: Offload-Lock Reconciliation, Zero-Residual Boundary, Validation & Security Gates
# ---------------------------------------------------------------------------


def test_scenario_5_offload_lock_reconciliation_boundaries_and_security_gates() -> None:
    """Verify pilots_offload lock-only reconciliation, boundaries, validation, and all security gates."""
    # 5A: pilots_offload missing-summary reconciliation (offload_lock_only=True)
    lock_payload = _make_pilot18_offload_lock_payload()
    rec_offload = reconcile_offload_lock_receipt(
        lock_payload,
        archive_summary=None,
        lock_sha256=f"{PILOT18_SHA256_PREFIX}{'b' * 56}",
    )
    assert rec_offload.offload_lock_only is True
    assert rec_offload.summary_present is False
    assert rec_offload.archive_dir_populated is False
    assert rec_offload.lock_sha256.startswith(PILOT18_SHA256_PREFIX)
    assert abs(rec_offload.delta_nll - PILOT18_ARM5_DELTA_NLL) < 1e-5
    assert round(rec_offload.ppl_delta_pct, 3) == PILOT18_ARM5_PPL_DELTA_PCT_ROUNDED
    assert round(rec_offload.recovery_ratio * 100.0, 2) == 74.34
    assert rec_offload.footprint_ratio_vs_fp16 == PILOT18_FP16_FOOTPRINT_RATIO
    assert rec_offload.verdict == "PASS"

    dec_offload = govern_nf4_d4_ofc_step((0.11, 0.09, 0.12, 0.07), rec_offload, OFCControllerConfig())
    assert dec_offload.guard_ok is True
    assert dec_offload.offload_lock_only is True
    assert dec_offload.summary_present is False

    # Reconcile WITH matching archive summary -> offload_lock_only=False
    matching_summary = {"delta_nll": rec_offload.delta_nll, "verdict": "PASS"}
    rec_with_sum = reconcile_offload_lock_receipt(
        {**lock_payload, "verdict": "PASS"},
        archive_summary=matching_summary,
        lock_sha256=f"{PILOT18_SHA256_PREFIX}{'c' * 56}",
    )
    assert rec_with_sum.summary_present is True
    assert rec_with_sum.offload_lock_only is False
    prov_ok = validate_pilot_vault_receipt(rec_with_sum, archive_summary=matching_summary)
    assert prov_ok.valid is True
    assert prov_ok.offload_lock_only is False

    # Conflicting archive summary and conflicting offload_lock_only flags are flagged
    prov_conflict = validate_pilot_vault_receipt(
        rec_with_sum,
        archive_summary={"delta_nll": -0.5, "verdict": "FAIL"},
    )
    assert prov_conflict.valid is False
    assert "archive_summary_delta_nll_mismatch" in prov_conflict.errors
    assert "archive_summary_verdict_mismatch" in prov_conflict.errors

    flag_bad_1 = PilotVaultReceipt(**{**rec_with_sum.__dict__, "offload_lock_only": True, "receipt_sha256": ""})
    assert "offload_lock_status_conflict" in validate_pilot_vault_receipt(flag_bad_1).errors
    flag_bad_2 = PilotVaultReceipt(**{**rec_offload.__dict__, "offload_lock_only": False, "receipt_sha256": ""})
    assert "missing_summary_requires_offload_lock_only" in validate_pilot_vault_receipt(flag_bad_2).errors

    # 5B: Degenerate / zero-residual boundary
    cfg = OFCControllerConfig()
    dare_sol = solve_dare(cfg.state_matrix_a, cfg.control_matrix_b, cfg.state_cost_q, cfg.control_cost_r)
    assert evaluate_lyapunov_decrease((0.0, 0.0, 0.0, 0.0), dare_sol) == (0.0, 0.0, 0.0, 0.0)
    traj_zero = rollout_closed_loop_trajectory((0.0, 0.0, 0.0, 0.0), cfg, steps=3)
    assert traj_zero["strictly_monotone"] is True
    assert all(v == 0.0 for v in traj_zero["lyapunov_values"])

    zero_deltas = (0.0, 0.0, 0.0, 0.0)
    zero_base = (2.5, 2.1, 2.0, 2.0)
    zero_receipt = PilotVaultReceipt(
        pilot_id="PILOT18_ZERO_RESIDUAL",
        arm_id=PILOT18_WINNER_ARM,
        model_id="Qwen/Qwen2.5-1.5B",
        lock_filename=PILOT18_LOCK_FILENAME,
        lock_sha256=f"{PILOT18_SHA256_PREFIX}{'d' * 56}",
        locked_utc=PILOT18_LOCKED_UTC,
        domain_names=PILOT18_CANONICAL_DOMAINS,
        domain_nll_baseline=zero_base,
        domain_nll_candidate=zero_base,
        domain_delta_nll=zero_deltas,
        nll_mean=sum(zero_base) / 4.0,
        delta_nll=0.0,
        ppl_delta_pct=0.0,
        delta_l_nf4=0.1,
        recovery_ratio=0.0,
        footprint_ratio_vs_fp16=PILOT18_FP16_FOOTPRINT_RATIO,
        verdict="PASS",
    )
    dec_zero = govern_nf4_d4_ofc_step((0.0, 0.0, 0.0, 0.0), zero_receipt, cfg)
    assert dec_zero.guard_ok is False
    assert dec_zero.verdict == "FAIL"
    assert dec_zero.effective_control == (0.0, 0.0, 0.0, 0.0)
    assert dec_zero.anse_energy == ANSE_MAXIMUM_PAIN
    assert "domain_dominance_breach" in dec_zero.rejection_reasons
    assert "aggregate_nll_non_improving" in dec_zero.rejection_reasons

    # 5C: Exhaustive invalid-input validation
    assert b"-0.0" not in canonical_json_bytes({"z": -0.0, "n": None, "b": True, "i": 4, "a": np.array([1.0, -0.0])})
    with pytest.raises(ValueError, match="Mapping"):
        canonical_json_bytes(["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-finite"):
        canonical_json_bytes({"x": float("nan")})
    with pytest.raises(ValueError, match="keys must be str"):
        canonical_json_bytes({1: "x"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="Unsupported"):
        canonical_json_bytes({"obj": object()})
    with pytest.raises(ValueError, match="safe exponential"):
        compute_expected_ppl_delta_pct(600.0)
    with pytest.raises(ValueError, match="strictly positive"):
        compute_recovery_ratio(-0.05, 0.0)
    with pytest.raises(ValueError, match="finite real"):
        compute_expected_ppl_delta_pct(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        compute_expected_ppl_delta_pct(float("inf"))
    with pytest.raises(ValueError, match="non-empty"):
        make_diagonal_matrix([])

    nom = build_pilot18_arm5_canonical_receipt()
    nom_d = nom.__dict__
    with pytest.raises(ValueError, match="non-empty string"):
        PilotVaultReceipt(**{**nom_d, "pilot_id": ""})
    with pytest.raises(ValueError, match="lock_sha256"):
        PilotVaultReceipt(**{**nom_d, "lock_sha256": "xyz"})
    with pytest.raises(ValueError, match="domain_names"):
        PilotVaultReceipt(**{**nom_d, "domain_names": ()})
    with pytest.raises(ValueError, match="duplicates"):
        PilotVaultReceipt(**{**nom_d, "domain_names": ("D0", "D0", "D2", "D3")})
    with pytest.raises(ValueError, match="verdict"):
        PilotVaultReceipt(**{**nom_d, "verdict": "MAYBE"})
    with pytest.raises(ValueError, match="bool"):
        PilotVaultReceipt(**{**nom_d, "summary_present": 1})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="schema"):
        PilotVaultReceipt(**{**nom_d, "schema": "bad"})
    with pytest.raises(ValueError, match="object_type"):
        PilotVaultReceipt(**{**nom_d, "object_type": "bad"})
    with pytest.raises(ValueError, match="charter_cost_policy"):
        PilotVaultReceipt(**{**nom_d, "charter_cost_policy": "bad"})
    with pytest.raises(ValueError, match="receipt_sha256"):
        PilotVaultReceipt(**{**nom_d, "receipt_sha256": "short"})
    with pytest.raises(ValueError, match="Mapping"):
        build_pilot18_arm5_canonical_receipt(archive_summary="bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="integer >= 1"):
        OFCControllerConfig(num_domains=0)
    with pytest.raises(ValueError, match="integer >= 1"):
        OFCControllerConfig(num_domains=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strictly positive"):
        OFCControllerConfig(memory_cost_weights=(0.0, 0.1, 0.1, 0.1))
    with pytest.raises(ValueError, match="must not exceed"):
        OFCControllerConfig(r_nf4=0.35, r_max=0.2953)
    with pytest.raises(ValueError, match="expected_sha256_prefix"):
        OFCControllerConfig(expected_sha256_prefix="zz")
    with pytest.raises(ValueError, match="charter_cost_policy"):
        OFCControllerConfig(charter_cost_policy="1.00 USD")

    with pytest.raises(ValueError, match="1D sequence"):
        project_memory_budget_kkt("bad", [1.0], [1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not booleans"):
        project_memory_budget_kkt(np.array([True]), [1.0], [1.0])
    with pytest.raises(ValueError, match="not booleans"):
        project_memory_budget_kkt([True], [1.0], [1.0])
    with pytest.raises(ValueError, match="convertible"):
        project_memory_budget_kkt([object()], [1.0], [1.0])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="1D sequence"):
        project_memory_budget_kkt(123, [1.0], [1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-finite"):
        project_memory_budget_kkt([float("nan")], [1.0], [1.0])
    with pytest.raises(ValueError, match="length"):
        project_memory_budget_kkt([0.1, 0.2], [1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="cost_weights"):
        project_memory_budget_kkt([0.1], [0.0], [1.0])
    with pytest.raises(ValueError, match="r_diag"):
        project_memory_budget_kkt([0.1], [1.0], [0.0])
    with pytest.raises(ValueError, match="exceeds"):
        project_memory_budget_kkt([0.1], [1.0], [1.0], r_nf4=0.5, r_max=0.3)

    with pytest.raises(ValueError, match="2D matrix"):
        solve_dare("bad", np.eye(1), np.eye(1), np.eye(1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not booleans"):
        solve_dare(np.array([[True]]), np.eye(1), np.eye(1), np.eye(1))
    with pytest.raises(ValueError, match="2D sequence"):
        solve_dare([1.0], np.eye(1), np.eye(1), np.eye(1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rectangular"):
        solve_dare([[1.0], [1.0, 2.0]], np.eye(2), np.eye(2), np.eye(2))
    with pytest.raises(ValueError, match="2D sequence"):
        solve_dare(123, np.eye(1), np.eye(1), np.eye(1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty 2D"):
        solve_dare(np.zeros((0, 0)), np.eye(1), np.eye(1), np.eye(1))
    with pytest.raises(ValueError, match="non-finite"):
        solve_dare(np.array([[float("inf")]]), np.eye(1), np.eye(1), np.eye(1))
    with pytest.raises(ValueError, match="square"):
        solve_dare(np.ones((2, 3)), np.ones((2, 2)), np.eye(2), np.eye(2))
    with pytest.raises(ValueError, match="rows"):
        solve_dare(np.eye(2), np.ones((3, 2)), np.eye(2), np.eye(2))
    with pytest.raises(ValueError, match="shape"):
        solve_dare(np.eye(2), np.eye(2), np.eye(3), np.eye(2))
    with pytest.raises(ValueError, match="symmetric"):
        solve_dare(np.eye(2), np.eye(2), np.array([[1.0, 0.5], [0.0, 1.0]]), np.eye(2))
    with pytest.raises(ValueError, match="positive definite"):
        solve_dare(np.eye(2), np.eye(2), np.diag([1.0, 0.0]), np.eye(2))

    with pytest.raises(ValueError, match="DARESolution"):
        evaluate_lyapunov_decrease((0.1,), "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="PilotVaultReceipt"):
        validate_pilot_vault_receipt("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected_sha256_prefix"):
        validate_pilot_vault_receipt(nom, expected_sha256_prefix="!!")
    with pytest.raises(ValueError, match="archive_summary"):
        validate_pilot_vault_receipt(nom, archive_summary="bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Mapping"):
        reconcile_offload_lock_receipt("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="archive_summary"):
        reconcile_offload_lock_receipt(lock_payload, archive_summary="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="preregistration"):
        reconcile_offload_lock_receipt({})
    bad_dom_lp = copy.deepcopy(lock_payload)
    bad_dom_lp["preregistration"]["domains"] = []
    with pytest.raises(ValueError, match="domains"):
        reconcile_offload_lock_receipt(bad_dom_lp)
    bad_v_lp = copy.deepcopy(lock_payload)
    bad_v_lp["virgin_vault_single_shot"]["fp32_reference"] = None
    with pytest.raises(ValueError, match="fp32_reference"):
        reconcile_offload_lock_receipt(bad_v_lp)
    bad_pd_lp = copy.deepcopy(lock_payload)
    bad_pd_lp["virgin_vault_single_shot"]["fp32_reference"]["per_domain"] = None
    with pytest.raises(ValueError, match="per_domain"):
        reconcile_offload_lock_receipt(bad_pd_lp)
    bad_sr_lp = copy.deepcopy(lock_payload)
    bad_sr_lp["storage_reports"] = {}
    with pytest.raises(ValueError, match="storage_reports"):
        reconcile_offload_lock_receipt(bad_sr_lp)

    with pytest.raises(ValueError, match="OFCControllerConfig"):
        govern_nf4_d4_ofc_step((0.1, 0.1, 0.1, 0.1), nom, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="PilotVaultReceipt"):
        govern_nf4_d4_ofc_step((0.1, 0.1, 0.1, 0.1), "bad", cfg)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="domain count"):
        govern_nf4_d4_ofc_step(
            (0.1,),
            nom,
            OFCControllerConfig(
                num_domains=1,
                state_matrix_a=((0.9,),),
                control_matrix_b=((-0.4,),),
                state_cost_q=((1.0,),),
                control_cost_r=((0.5,),),
                memory_cost_weights=(0.05,),
            ),
        )
    with pytest.raises(ValueError, match="OFCControllerConfig"):
        rollout_closed_loop_trajectory((0.1, 0.1, 0.1, 0.1), "bad")  # type: ignore[arg-type]

    dec_d = dec_offload.__dict__
    with pytest.raises(ValueError, match="verdict"):
        OFCGovernanceDecision(**{**dec_d, "verdict": "BAD"})
    with pytest.raises(ValueError, match="domains_improved"):
        OFCGovernanceDecision(**{**dec_d, "domains_improved": True})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="domains_improved"):
        OFCGovernanceDecision(**{**dec_d, "domains_improved": 99})
    with pytest.raises(ValueError, match="non-negative"):
        OFCGovernanceDecision(**{**dec_d, "rollback_max_err": -0.1})
    with pytest.raises(ValueError, match="rejection_reasons"):
        OFCGovernanceDecision(**{**dec_d, "rejection_reasons": ("",)})
    with pytest.raises(ValueError, match="receipt_sha256"):
        OFCGovernanceDecision(**{**dec_d, "receipt_sha256": "bad"})
    with pytest.raises(ValueError, match="schema"):
        OFCGovernanceDecision(**{**dec_d, "schema": "bad"})
    with pytest.raises(ValueError, match="object_type"):
        OFCGovernanceDecision(**{**dec_d, "object_type": "bad"})
    with pytest.raises(ValueError, match="charter_cost_policy"):
        OFCGovernanceDecision(**{**dec_d, "charter_cost_policy": "bad"})
    with pytest.raises(ValueError, match="decision_sha256"):
        OFCGovernanceDecision(**{**dec_d, "decision_sha256": "bad"})

    # 5D: Cleanroom AST import audit, AGPL-3.0, ZeroStubAudit, PRSecurityScanner,
    #     lateral movement, FORBIDDEN_ADDED, and OwnerOrderGuardrail compliance gates
    target_src = TARGET_MODULE_PATH.read_text(encoding="utf-8")
    target_tree = ast.parse(target_src)
    allowed_roots = set(sys.stdlib_module_names) | {"__future__", "numpy"}
    forbidden_roots = {"subprocess", "socket", "urllib", "http", "pickle", "marshal", "os", "pty", "torch"}
    for node in ast.walk(target_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in allowed_roots and root not in forbidden_roots, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root in allowed_roots and root not in forbidden_roots, f"Disallowed import: {node.module}"

    lateral_guard = _load_module_from_path(
        "test_no_lateral_movement_dyn64", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path("pr_gatekeeper_dyn64", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/reine_nf4_d4_ofc_governor.py", TARGET_MODULE_PATH),
        ("tests/test_reine_nf4_d4_ofc_governor_scenarios.py", TEST_FILE_PATH),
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

    # Confirm serialized JSON receipts contain zero forbidden patterns (no JSON "score": <digit>)
    for payload_obj in (nom.to_dict(), dec_offload.to_dict(), dec_zero.to_dict()):
        serialized = json.dumps(payload_obj, sort_keys=True)
        assert gatekeeper.forbidden_scan(f"diff --git a/x.py b/x.py\n+++ b/x.py\n+R = {serialized!r}") == []

    # Verify both NeuroController tracking docs record NEURAL-CTRL-DYN-64, 67 merged PRs,
    # PILOT18/PILOT14 empirical status, and preserve all prior NEURAL-CTRL-DYN-* slices
    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert CHARTER_COST_POLICY in doc_text
        assert "67" in doc_text
        assert "66" in doc_text
        assert "NEURAL-CTRL-DYN-64" in doc_text
        assert "NEURAL-CTRL-DYN-63" in doc_text
        assert "NEURAL-CTRL-DYN-62" in doc_text
        assert "NEURAL-CTRL-DYN-61" in doc_text
        assert "NEURAL-CTRL-DYN-60" in doc_text
        assert "NEURAL-CTRL-DYN-59" in doc_text
        assert "NEURAL-CTRL-DYN-58" in doc_text
        assert "NEURAL-CTRL-DYN-57" in doc_text
        assert "NEURAL-CTRL-DYN-56" in doc_text
        assert "NEURAL-CTRL-DYN-53" in doc_text
        assert "NEURAL-CTRL-DYN-51" in doc_text
        assert "PILOT18" in doc_text
        assert PILOT18_LOCK_FILENAME in doc_text
        assert PILOT18_SHA256_PREFIX in doc_text
        assert PILOT18_LOCKED_UTC in doc_text
        assert "-0.073691" in doc_text
        assert "-7.104%" in doc_text
        assert "74.34%" in doc_text
        assert "0.2953x" in doc_text
        assert "PILOT14" in doc_text
        assert PILOT14_LOCK_FILENAME in doc_text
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
        "feat(swarm): Reine-Cortex NF4+D4 Optimal Feedback Control (OFC) "
        "Multi-Domain Lyapunov Governor (PILOT14 & PILOT18)"
    )
    pr_body = (
        "Implements NEURAL-CTRL-DYN-64 cleanroom Reine-Cortex NF4+D4 Optimal Feedback Control "
        "Multi-Domain Lyapunov Governor with DARE Riccati Schur stability certification, exact "
        "R^{-1}-weighted KKT Lagrangian memory-budget projection at 0.2953x FP16, 4/4 multi-domain "
        "dominance and Pilot 14 Honest-FAIL zero-actuation rollback, and pilots_offload provenance "
        "reconciliation under 0.00 EUR / 0.00 USD."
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
        pr_number=1264,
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
    assert SCHEMA_VERSION and RECEIPT_OBJECT_TYPE and DECISION_OBJECT_TYPE
