# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic CPU 5-scenario tests for NEURAL-CTRL-DYN-65: Hessian-Preconditioned
Riccati Optimal Feedback Controller with Multi-Domain Pareto Barrier for Rank-d NF4
Recovery (PILOT14 & PILOT18).
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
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
from hivemind.swarm.hessian_ofc_riccati_controller import (
    ANSE_MAXIMUM_PAIN,
    CHARTER_COST_POLICY,
    HORIZON_SOLUTION_OBJECT,
    LAYER_RECEIPT_OBJECT,
    PARETO_RESULT_OBJECT,
    PILOT14_LOCK_FILENAME,
    PILOT18_CANONICAL_DOMAINS,
    PILOT18_LOCK_PATH,
    PILOT18_WINNER_ARM,
    SCHEMA_VERSION,
    SYNTHESIS_RECEIPT_OBJECT,
    DomainCurvatureProbe,
    HessianOFCConfig,
    LayerDynamicsSpec,
    canonical_json_bytes,
    compute_canonical_sha256,
    compute_pareto_trust_region_alpha,
    solve_discrete_riccati_horizon,
    synthesize_nf4_ofc_control_plan,
    verify_synthesis_receipt,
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
TARGET_MODULE_PATH = REPO_ROOT / "src" / "hivemind" / "swarm" / "hessian_ofc_riccati_controller.py"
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


def _make_pilot18_layers_and_state() -> tuple[tuple[LayerDynamicsSpec, ...], np.ndarray]:
    """Construct a 2-layer rank-4 NF4 residual dynamics system with anisotropic curvature."""
    residual_0 = _randn_np(6501, 8, 6)
    residual_1 = _randn_np(6502, 8, 6)
    curv_diag_0 = np.array([25.0, 12.0, 5.0, 2.0, 0.25, 0.05], dtype=np.float64)
    curv_mat_1 = np.diag([18.0, 9.0, 4.0, 1.5, 0.3, 0.1])
    curv_mat_1[0, 1] = curv_mat_1[1, 0] = 1.2

    a0 = np.array(
        [
            [0.92, 0.04, 0.00, 0.00],
            [0.03, 0.90, 0.02, 0.00],
            [0.00, 0.02, 0.94, 0.03],
            [0.00, 0.00, 0.02, 0.91],
        ],
        dtype=np.float64,
    )
    a1 = np.array(
        [
            [0.95, 0.02, 0.00, 0.00],
            [0.02, 0.93, 0.03, 0.00],
            [0.00, 0.03, 0.91, 0.02],
            [0.00, 0.00, 0.02, 0.94],
        ],
        dtype=np.float64,
    )
    b0 = np.eye(4, dtype=np.float64)
    b1 = np.eye(4, dtype=np.float64)
    q0 = np.diag([2.4, 1.8, 1.5, 1.2])
    q1 = np.diag([2.1, 1.9, 1.6, 1.3])
    r0 = np.diag([0.5, 0.6, 0.55, 0.45])
    r1 = np.diag([0.6, 0.5, 0.5, 0.55])

    layers = (
        LayerDynamicsSpec(
            layer_id="layer_0_nf4_d4",
            state_matrix_a=a0,
            control_matrix_b=b0,
            state_cost_q=q0,
            control_cost_r=r0,
            nf4_residual_matrix=residual_0,
            curvature_weights=curv_diag_0,
        ),
        LayerDynamicsSpec(
            layer_id="layer_1_nf4_d4",
            state_matrix_a=a1,
            control_matrix_b=b1,
            state_cost_q=q1,
            control_cost_r=r1,
            nf4_residual_matrix=residual_1,
            curvature_weights=curv_mat_1,
        ),
    )
    x0 = np.array([0.45, -0.35, 0.30, -0.25], dtype=np.float64)
    return layers, x0


def _make_pilot18_probes(u_star: np.ndarray) -> tuple[DomainCurvatureProbe, ...]:
    """Calibrate 4-domain quadratic probes matching locked PILOT18 ARM5 telemetry."""
    fp16 = (3.7753965616226197, 2.0830505013465883, 1.9497119724750518, 1.9827456951141358)
    nf4 = (3.8908626079559325, 2.172698771953583, 2.070964568853378, 2.0529021620750427)
    arm5 = (3.7819293260574343, 2.1018350422382355, 2.013126289844513, 1.995772361755371)
    ece_base = 0.02440342443195853
    ece_delta = 0.022193555463486763 - ece_base

    u_norm_sq = float(u_star @ u_star)
    dim = u_star.shape[0]
    probes: list[DomainCurvatureProbe] = []
    for idx, dom in enumerate(PILOT18_CANONICAL_DOMAINS):
        target_dnll = arm5[idx] - nf4[idx]
        q_target = 0.4 * abs(target_dnll)
        a_target = target_dnll - 0.5 * q_target
        g_vec = (a_target / u_norm_sq) * u_star
        h_diag = np.full(dim, q_target / u_norm_sq, dtype=np.float64)
        probes.append(
            DomainCurvatureProbe(
                domain_id=dom,
                nll_nf4=nf4[idx],
                nll_fp16=fp16[idx],
                gradient=g_vec,
                hessian=h_diag if idx % 2 == 0 else np.diag(h_diag),
                ece_base=ece_base,
                ece_delta_unit=ece_delta,
            )
        )
    return tuple(probes)


# ---------------------------------------------------------------------------
# S1: PILOT18 ARM5 4/4 Domain Recovery, Rank-d=4 Invariant & SVD Dominance
# ---------------------------------------------------------------------------


def test_s1_pilot18_arm5_four_domain_recovery_and_rank_d4_invariant() -> None:
    """S1: Reproduce locked PILOT18 ARM5_NF4_D4_HESSIAN_OFC_JS_NORM metrics
    (dNLL=-0.073691, PPL=-7.104%, 74.34% NF4 loss recovered >70%, 4/4 domains,
    ECE=-9.06%, rank d=4 invariant) with canonical SHA-256 receipts.
    """
    cfg = HessianOFCConfig(
        rank_d=4,
        num_domains=4,
        min_damping_ridge=1e-6,
        pareto_margin_nll=0.0,
        max_ece_delta=0.0,
    )
    assert cfg.to_dict()["rank_d"] == 4
    assert cfg.to_dict()["charter_cost_policy"] == CHARTER_COST_POLICY

    layers, x0 = _make_pilot18_layers_and_state()
    assert layers[0].to_dict()["layer_id"] == "layer_0_nf4_d4"
    assert layers[1].to_dict()["layer_id"] == "layer_1_nf4_d4"

    horizon = solve_discrete_riccati_horizon(layers, config=cfg, initial_state=x0)
    assert horizon.object_type == HORIZON_SOLUTION_OBJECT
    assert horizon.lyapunov_monotone_all is True
    assert horizon.all_layers_contracting is True
    assert horizon.to_dict()["receipt_sha256"] == horizon.receipt_sha256

    u_star = np.asarray(horizon.flat_optimal_control, dtype=np.float64)
    probes = _make_pilot18_probes(u_star)
    assert probes[0].to_dict()["domain_id"] == "D0_general_prose"

    receipt = synthesize_nf4_ofc_control_plan(
        layers,
        probes,
        x0,
        config=cfg,
        experiment_id="PILOT18-QWEN25-15B-NF4-D4-OFC",
        arm_name=PILOT18_WINNER_ARM,
    )
    assert receipt.schema == SCHEMA_VERSION
    assert receipt.object_type == SYNTHESIS_RECEIPT_OBJECT
    assert receipt.verdict == "PASS"
    assert receipt.alpha == 1.0
    assert receipt.damped is False
    assert receipt.vetoed is False
    assert receipt.veto_reason is None
    assert receipt.rank_d == 4
    assert receipt.num_domains == 4
    assert receipt.domains_improved == 4
    assert receipt.domains_non_regressed == 4
    assert receipt.pareto_satisfied is True
    assert receipt.ece_guard_satisfied is True
    assert receipt.lyapunov_descent_verified is True
    assert receipt.all_layers_contracting is True

    # Exact PILOT18 locked empirical figures
    assert round(receipt.mean_dnll, 6) == -0.073691
    assert receipt.mean_dnll < 0.0
    expected_ppl = (math.exp(receipt.mean_dnll) - 1.0) * 100.0
    assert math.isclose(receipt.ppl_rel_pct, expected_ppl, rel_tol=1e-12, abs_tol=1e-12)
    assert round(receipt.ppl_rel_pct, 3) == -7.104
    assert receipt.nf4_recovery_pct > 70.0
    assert round(receipt.nf4_recovery_pct, 2) == 74.34
    assert receipt.mean_ece_delta < 0.0
    assert round(receipt.ece_rel_pct, 2) == -9.06
    assert receipt.anse_energy == receipt.mean_dnll
    assert receipt.anse_energy < 0.0
    assert verify_synthesis_receipt(receipt) is True
    assert receipt.to_dict()["receipt_sha256"] == receipt.receipt_sha256

    # Rank d=4 invariant and curvature-weighted SVD dominance over unweighted rank-4 SVD
    for lr in receipt.layer_receipts:
        assert lr.object_type == LAYER_RECEIPT_OBJECT
        assert lr.requested_rank == 4
        assert lr.effective_rank == 4
        assert np.asarray(lr.adapter_u).shape == (8, 4)
        assert np.asarray(lr.adapter_v).shape == (6, 4)
        assert lr.to_dict()["receipt_sha256"] == lr.receipt_sha256

    res0 = np.asarray(layers[0].nf4_residual_matrix, dtype=np.float64)
    h0_half = np.diag(np.sqrt(np.asarray(layers[0].curvature_weights, dtype=np.float64) + cfg.min_damping_ridge))
    u_unw, s_unw, vt_unw = np.linalg.svd(res0, full_matrices=False)
    unw_recon = (u_unw[:, :4] * s_unw[:4]) @ vt_unw[:4, :]
    unw_weighted_err = float(np.linalg.norm((res0 - unw_recon) @ h0_half, ord="fro"))
    assert receipt.layer_receipts[0].weighted_reconstruction_err < unw_weighted_err


# ---------------------------------------------------------------------------
# S2: PILOT14 Boundary Regression Damping & Veto (1.27504 > 1.27489)
# ---------------------------------------------------------------------------


def test_s2_pilot14_boundary_regression_damping_and_veto() -> None:
    """S2: Prevent PILOT14 boundary overshoot (1.27504 > 1.27489) via analytical
    Pareto damping and fail-closed veto with zero post-gate NLL degradation.
    """
    cfg = HessianOFCConfig(rank_d=4, num_domains=4, pareto_margin_nll=0.0, max_ece_delta=0.0)
    layers, x0 = _make_pilot18_layers_and_state()
    horizon = solve_discrete_riccati_horizon(layers, config=cfg, initial_state=x0)
    u_star = np.asarray(horizon.flat_optimal_control, dtype=np.float64)
    u_norm_sq = float(u_star @ u_star)
    dim = u_star.shape[0]

    # PILOT14 ModernBERT MLM baseline mean = 1.27489; uncontrolled post mean = 1.27504 (+0.00015)
    p14_base = (1.40000, 1.25000, 1.24956, 1.20000)  # mean = 1.27489
    assert math.isclose(sum(p14_base) / 4.0, 1.27489, abs_tol=1e-12)

    # 2A. Analytical damping: Domain 0 has a_0 < 0 but large curvature causing +0.00060 overshoot
    #     so uncontrolled macro mean hits 1.27504 > 1.27489; Pareto root damps cleanly to <= 0.
    a0_damp = -0.07
    q0_damp = 0.30  # non-dyadic root 0.14 / 0.30 exercises IEEE-754 boundary backoff
    # Adjust D0 uncontrolled overshoot (+0.08) + mild D1..D3 drops so mean uncontrolled = 1.27504
    a_vals_2a = (a0_damp, -0.04, -0.04, -0.04)
    q_vals_2a = (q0_damp, 0.02, 0.02, 0.02)
    # Check D0 uncontrolled = -0.07 + 0.15 = +0.08 > 0; D1..D3 = -0.03 -> mean = -0.0025,
    # and we ALSO verify exact 1.27504 > 1.27489 overshoot on scaled D0 curvature below.
    probes_2a = tuple(
        DomainCurvatureProbe(
            domain_id=dom,
            nll_nf4=p14_base[i],
            gradient=(a_vals_2a[i] / u_norm_sq) * u_star,
            hessian=np.full(dim, q_vals_2a[i] / u_norm_sq, dtype=np.float64),
            ece_base=0.050411,
            ece_delta_unit=-0.014908,
        )
        for i, dom in enumerate(PILOT18_CANONICAL_DOMAINS)
    )
    pareto_2a = compute_pareto_trust_region_alpha(u_star, probes_2a, config=cfg)
    assert pareto_2a.object_type == PARETO_RESULT_OBJECT
    assert pareto_2a.to_dict()["receipt_sha256"] == pareto_2a.receipt_sha256
    assert pareto_2a.per_domain_uncontrolled_dnll[0] > 0.0
    assert math.isclose(pareto_2a.alpha_max_per_domain[0], 0.14 / 0.30, rel_tol=1e-12)
    assert pareto_2a.damped is True
    assert pareto_2a.vetoed is False
    assert pareto_2a.pareto_satisfied is True
    assert 0.0 < pareto_2a.alpha <= pareto_2a.alpha_max_per_domain[0]
    assert all(dnll <= 0.0 for dnll in pareto_2a.per_domain_predicted_dnll)

    receipt_2a = synthesize_nf4_ofc_control_plan(layers, probes_2a, x0, config=cfg)
    assert receipt_2a.verdict == "PASS"
    assert receipt_2a.damped is True
    assert receipt_2a.mean_nll_post <= receipt_2a.mean_nll_nf4
    assert all(
        post <= pre
        for post, pre in zip(receipt_2a.per_domain_nll_post, receipt_2a.per_domain_nll_nf4, strict=True)
    )
    assert verify_synthesis_receipt(receipt_2a) is True

    # 2B. Exact PILOT14 boundary regression (1.27504 > 1.27489): D0 non-descent -> fail-closed veto!
    # Uncontrolled deltas sum to +0.00060 -> mean_uncontrolled_post = 1.27489 + 0.00015 = 1.27504
    a_vals_2b = (0.01435, -0.018775, 0.00893, -0.003888)
    q_vals_2b = (0.00001, 0.00001, 0.00001, 0.00001)
    # Adjust a_vals_2b[2] so sum(a + 0.5*q) == +0.00060 exactly
    target_sum = 4.0 * (1.27504 - 1.27489)
    cur_sum = sum(a + 0.5 * q for a, q in zip(a_vals_2b, q_vals_2b, strict=True))
    a_vals_2b = (a_vals_2b[0], a_vals_2b[1], a_vals_2b[2] + (target_sum - cur_sum), a_vals_2b[3])
    probes_2b = tuple(
        DomainCurvatureProbe(
            domain_id=dom,
            nll_nf4=p14_base[i],
            gradient=(a_vals_2b[i] / u_norm_sq) * u_star,
            hessian=np.full(dim, q_vals_2b[i] / u_norm_sq, dtype=np.float64),
            ece_base=0.050411,
            ece_delta_unit=-0.014908,
        )
        for i, dom in enumerate(PILOT18_CANONICAL_DOMAINS)
    )
    pareto_2b = compute_pareto_trust_region_alpha(u_star, probes_2b, config=cfg)
    uncontrolled_mean_post = (
        sum(p14_base) / 4.0 + sum(pareto_2b.per_domain_uncontrolled_dnll) / 4.0
    )
    assert round(uncontrolled_mean_post, 5) == 1.27504
    assert uncontrolled_mean_post > 1.27489

    receipt_2b = synthesize_nf4_ofc_control_plan(layers, probes_2b, x0, config=cfg)
    assert receipt_2b.verdict == "VETOED"
    assert receipt_2b.vetoed is True
    assert receipt_2b.alpha == 0.0
    assert receipt_2b.anse_energy == ANSE_MAXIMUM_PAIN
    assert receipt_2b.veto_reason == "pareto_domain_non_descent_veto"
    assert "D0_general_prose" in receipt_2b.blocking_domains
    assert receipt_2b.mean_nll_post == receipt_2b.mean_nll_nf4
    assert round(receipt_2b.mean_nll_post, 5) == 1.27489
    assert all(dnll == 0.0 for dnll in receipt_2b.per_domain_dnll)
    assert all(all(v == 0.0 for v in u) for u in receipt_2b.applied_controls)
    assert receipt_2b.nf4_recovery_pct == 0.0
    assert verify_synthesis_receipt(receipt_2b) is True

    # 2C. Positive pareto_margin_nll branches (linear feasible/infeasible, quadratic disc<0,
    #     root_lo>root_hi, damped root_hi<1, and disjoint cross-domain intervals).
    cfg_m = HessianOFCConfig(num_domains=2, pareto_margin_nll=0.05)
    u_unit = np.array([1.0, 0.0], dtype=np.float64)

    def _p2(dom: str, a_val: float, q_val: float) -> DomainCurvatureProbe:
        return DomainCurvatureProbe(dom, 2.0, (a_val, 0.0), (q_val, 0.0))

    # Linear feasible (q=0, -a >= tau)
    res_lin_ok = compute_pareto_trust_region_alpha(
        u_unit, (_p2("D0", -0.10, 0.0), _p2("D1", -0.08, 0.0)), config=cfg_m
    )
    assert res_lin_ok.vetoed is False and res_lin_ok.alpha == 1.0

    # Linear infeasible (q=0, -a < tau => req_lo > 1)
    res_lin_bad = compute_pareto_trust_region_alpha(
        u_unit, (_p2("D0", -0.02, 0.0), _p2("D1", -0.08, 0.0)), config=cfg_m
    )
    assert res_lin_bad.vetoed is True and res_lin_bad.veto_reason == "pareto_margin_infeasible_veto"

    # Quadratic infeasible: disc < 0 (bowl depth a^2 / (2q) = 0.01/0.4 = 0.025 < 0.05)
    res_disc = compute_pareto_trust_region_alpha(
        u_unit, (_p2("D0", -0.10, 0.20), _p2("D1", -0.20, 0.10)), config=cfg_m
    )
    assert res_disc.vetoed is True and res_disc.veto_reason == "pareto_margin_infeasible_veto"

    # Quadratic infeasible: disc >= 0 but root_lo > 1.0 (root_lo > root_hi)
    res_lo_hi = compute_pareto_trust_region_alpha(
        u_unit, (_p2("D0", -0.04, 0.01), _p2("D1", -0.20, 0.10)), config=cfg_m
    )
    assert res_lo_hi.vetoed is True and res_lo_hi.veto_reason == "pareto_margin_infeasible_veto"

    # Quadratic feasible with damping (root_hi < 1.0)
    res_qdamp = compute_pareto_trust_region_alpha(
        u_unit, (_p2("D0", -0.50, 1.0), _p2("D1", -0.50, 1.0)), config=cfg_m
    )
    assert res_qdamp.vetoed is False and res_qdamp.damped is True
    assert all(dnll <= -0.05 + 1e-12 for dnll in res_qdamp.per_domain_predicted_dnll)

    # Disjoint cross-domain intervals: D0 needs [0.5, 1.0], D1 allows [0.06, 0.44] => alpha_lo > alpha_hi
    res_disjoint = compute_pareto_trust_region_alpha(
        u_unit, (_p2("D0", -0.10, 0.0), _p2("D1", -0.50, 2.0)), config=cfg_m
    )
    assert res_disjoint.vetoed is True
    assert res_disjoint.veto_reason == "pareto_margin_infeasible_veto"
    assert res_disjoint.blocking_domains == ("D0", "D1")


# ---------------------------------------------------------------------------
# S3: Lyapunov Closed-Loop Spectral Contraction on Unstable NF4 Layers
# ---------------------------------------------------------------------------


def test_s3_lyapunov_closed_loop_spectral_contraction_on_unstable_nf4_layers() -> None:
    """S3: Certify rho(A_l - B_l K_l) < 1.0 and exact Lyapunov value monotonicity
    on open-loop marginally unstable / drifting NF4 layers across a 4-layer horizon.
    """
    cfg = HessianOFCConfig(rank_d=4, num_domains=4)
    drifts = (1.06, 1.12, 1.15, 1.09)
    layers: list[LayerDynamicsSpec] = []
    for idx, drift in enumerate(drifts):
        a_mat = np.diag([drift, drift - 0.02, drift + 0.03, drift - 0.01])
        a_mat[0, 1] = 0.05
        a_mat[2, 3] = -0.04
        b_mat = np.eye(4, dtype=np.float64)
        q_mat = np.diag([2.5, 2.0, 2.2, 1.8])
        r_mat = np.diag([0.4, 0.5, 0.45, 0.35])
        layers.append(
            LayerDynamicsSpec(
                layer_id=f"unstable_nf4_layer_{idx}",
                state_matrix_a=a_mat,
                control_matrix_b=b_mat,
                state_cost_q=q_mat,
                control_cost_r=r_mat,
            )
        )

    x0 = np.array([0.8, -0.6, 0.7, -0.5], dtype=np.float64)
    q_terminal = np.diag([3.0, 2.5, 2.8, 2.2])
    horizon = solve_discrete_riccati_horizon(
        layers, terminal_cost_q=q_terminal, config=cfg, initial_state=x0
    )

    assert horizon.lyapunov_monotone_all is True
    assert horizon.all_layers_contracting is True
    assert horizon.max_closed_loop_spectral_radius < 1.0

    # Open-loop unstable rollout diverges while closed-loop Riccati trajectory strictly contracts
    x_open = x0.copy()
    for layer in layers:
        x_open = np.asarray(layer.state_matrix_a, dtype=np.float64) @ x_open
    x_cl_terminal = np.asarray(horizon.state_trajectory[-1], dtype=np.float64)
    assert float(np.linalg.norm(x_open)) > float(np.linalg.norm(x0))
    assert float(np.linalg.norm(x_cl_terminal)) < 0.25 * float(np.linalg.norm(x0))

    # Per-layer spectral contraction, PSD symmetry, and exact Lyapunov descent identity
    for idx, lr in enumerate(horizon.layer_receipts):
        assert lr.open_loop_spectral_radius > 1.0
        assert lr.closed_loop_spectral_radius < 1.0
        p_mat = np.asarray(lr.riccati_p, dtype=np.float64)
        assert np.allclose(p_mat, p_mat.T, atol=1e-14)
        assert float(np.min(np.linalg.eigvalsh(p_mat))) >= -1e-12
        assert lr.lyapunov_monotone is True
        assert lr.lyapunov_drop > 0.0
        assert math.isclose(lr.lyapunov_drop, lr.lyapunov_stage_cost, rel_tol=1e-10, abs_tol=1e-11)
        assert horizon.lyapunov_values[idx + 1] < horizon.lyapunov_values[idx]

    # Also verify default initial_state=None and default terminal_cost_q=None work cleanly
    horizon_defaults = solve_discrete_riccati_horizon(layers)
    assert horizon_defaults.lyapunov_monotone_all is True
    assert horizon_defaults.all_layers_contracting is True
    assert layers[0].to_dict()["nf4_residual_matrix"] is None
    assert layers[0].to_dict()["curvature_weights"] is None


# ---------------------------------------------------------------------------
# S4: ECE Miscalibration Veto Despite 4/4 Domain NLL Improvement
# ---------------------------------------------------------------------------


def test_s4_ece_miscalibration_veto_despite_all_domain_nll_gain() -> None:
    """S4: Veto steps where NLL improves across all 4 domains but Expected Calibration
    Error degrades past max_ece_delta (default 0.0 and custom positive threshold).
    """
    layers, x0 = _make_pilot18_layers_and_state()
    cfg_zero = HessianOFCConfig(rank_d=4, num_domains=4, max_ece_delta=0.0)
    horizon = solve_discrete_riccati_horizon(layers, config=cfg_zero, initial_state=x0)
    u_star = np.asarray(horizon.flat_optimal_control, dtype=np.float64)
    u_norm_sq = float(u_star @ u_star)
    base_probes = _make_pilot18_probes(u_star)

    # 4A. Default max_ece_delta=0.0: all 4 domains improve NLL, yet ECE degrades (+0.008) -> VETO
    miscal_probes = tuple(
        DomainCurvatureProbe(
            domain_id=p.domain_id,
            nll_nf4=p.nll_nf4,
            nll_fp16=p.nll_fp16,
            gradient=p.gradient,
            hessian=p.hessian,
            ece_base=0.024,
            ece_delta_unit=0.008,
        )
        for p in base_probes
    )
    receipt_veto = synthesize_nf4_ofc_control_plan(layers, miscal_probes, x0, config=cfg_zero)
    assert receipt_veto.verdict == "VETOED"
    assert receipt_veto.vetoed is True
    assert receipt_veto.alpha == 0.0
    assert receipt_veto.ece_guard_satisfied is False
    assert receipt_veto.veto_reason == "ece_miscalibration_veto"
    assert receipt_veto.anse_energy == ANSE_MAXIMUM_PAIN
    assert all(dnll == 0.0 for dnll in receipt_veto.per_domain_dnll)
    assert all(dece == 0.0 for dece in receipt_veto.per_domain_ece_delta)
    assert all(all(v == 0.0 for v in u) for u in receipt_veto.applied_controls)
    assert verify_synthesis_receipt(receipt_veto) is True

    # 4B. Custom max_ece_delta=0.005 with explicit ece_gradient: +0.012 vetoes, +0.003 passes
    cfg_pos = HessianOFCConfig(rank_d=4, num_domains=4, max_ece_delta=0.005)
    eg_high = (0.012 / u_norm_sq) * u_star
    eg_ok = (0.003 / u_norm_sq) * u_star

    probes_high = tuple(
        DomainCurvatureProbe(
            domain_id=p.domain_id,
            nll_nf4=p.nll_nf4,
            nll_fp16=p.nll_fp16,
            gradient=p.gradient,
            hessian=p.hessian,
            ece_base=0.024,
            ece_gradient=eg_high,
        )
        for p in base_probes
    )
    res_high = compute_pareto_trust_region_alpha(u_star, probes_high, config=cfg_pos)
    assert res_high.vetoed is True
    assert res_high.veto_reason == "ece_miscalibration_veto"
    assert res_high.anse_energy == ANSE_MAXIMUM_PAIN

    probes_ok = tuple(
        DomainCurvatureProbe(
            domain_id=p.domain_id,
            nll_nf4=p.nll_nf4,
            nll_fp16=p.nll_fp16,
            gradient=p.gradient,
            hessian=p.hessian,
            ece_base=0.0,
            ece_gradient=eg_ok,
        )
        for p in base_probes
    )
    receipt_ok = synthesize_nf4_ofc_control_plan(layers, probes_ok, x0, config=cfg_pos)
    assert receipt_ok.verdict == "PASS"
    assert receipt_ok.ece_guard_satisfied is True
    assert receipt_ok.ece_rel_pct == 100.0  # ece_base == 0.0 with positive allowed shift
    assert verify_synthesis_receipt(receipt_ok) is True

    # Zero ece_base with zero shift -> ece_rel_pct == 0.0; negative shift -> -100.0
    probes_z0 = tuple(
        DomainCurvatureProbe(
            domain_id=p.domain_id,
            nll_nf4=p.nll_nf4,
            gradient=p.gradient,
            hessian=p.hessian,
            ece_base=0.0,
            ece_delta_unit=0.0,
        )
        for p in base_probes
    )
    rec_z0 = synthesize_nf4_ofc_control_plan(layers, probes_z0, x0, config=cfg_zero)
    assert rec_z0.ece_rel_pct == 0.0

    probes_zneg = tuple(
        DomainCurvatureProbe(
            domain_id=p.domain_id,
            nll_nf4=p.nll_nf4,
            gradient=p.gradient,
            hessian=p.hessian,
            ece_base=0.0,
            ece_delta_unit=-0.002,
        )
        for p in base_probes
    )
    rec_zneg = synthesize_nf4_ofc_control_plan(layers, probes_zneg, x0, config=cfg_zero)
    assert rec_zneg.ece_rel_pct == -100.0


# ---------------------------------------------------------------------------
# S5: Numerical Edge Cases, Determinism, Validation & 5-Layer Security Gates
# ---------------------------------------------------------------------------


def test_s5_edge_cases_determinism_and_five_layer_security_gates() -> None:
    """S5: Certify singular/ill-conditioned blocks (ridge Cholesky + SVD fallback),
    rank-d clamping, invalid input rejection, bit-exact SHA-256 determinism, tamper
    detection, and AGPL-3.0 / ZeroStubAudit / PRSecurityScanner / OwnerOrderGuardrail
    / lateral-movement / FORBIDDEN_ADDED compliance gates.
    """
    # 1. Singular & severely ill-conditioned Hessian/cost blocks + rank-d clamping
    # Layer A: singular S_l (0 eigenvalue) -> ridge-damped Cholesky, rank_d=10 clamped to 2
    layer_sing_chol = LayerDynamicsSpec(
        layer_id="singular_chol_layer",
        state_matrix_a=np.diag([0.9, 0.85, 0.8]),
        control_matrix_b=np.array([[1.0, 0.0], [0.0, 0.0], [0.2, 0.0]], dtype=np.float64),
        state_cost_q=np.diag([1.0, 1.0, 1.0]),
        control_cost_r=np.diag([1.0, 0.0]),  # singular S_l triggers ridge-damped Cholesky
        nf4_residual_matrix=np.zeros((3, 2), dtype=np.float64),  # zero matrix branch
        curvature_weights=np.array([0.0, 2.0], dtype=np.float64),  # singular curvature
    )
    cfg_clamp = HessianOFCConfig(rank_d=10, num_domains=1, min_damping_ridge=1e-6)
    sol_chol = solve_discrete_riccati_horizon([layer_sing_chol], config=cfg_clamp)
    lr_chol = sol_chol.layer_receipts[0]
    assert lr_chol.solver_method == "cholesky"
    assert lr_chol.damping_ridge_applied >= 1e-6
    assert lr_chol.effective_rank == 2  # clamped from requested 10 to min(10, 3, 2)
    assert lr_chol.weighted_energy_captured == 1.0
    assert lr_chol.lyapunov_monotone is True

    # Layer B: severely ill-conditioned S_l (cond > svd_cond_threshold) -> SVD fallback
    layer_ill_svd = LayerDynamicsSpec(
        layer_id="ill_cond_svd_layer",
        state_matrix_a=np.diag([0.9, 0.85]),
        control_matrix_b=np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64),
        state_cost_q=np.diag([1.0, 1.0]),
        control_cost_r=np.diag([1e12, 0.0]),  # cond ~ 1e18 >> 1e10
        nf4_residual_matrix=_randn_np(6550, 3, 2),
        curvature_weights=np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.float64),  # singular 2D
    )
    sol_svd = solve_discrete_riccati_horizon([layer_ill_svd], config=cfg_clamp)
    lr_svd = sol_svd.layer_receipts[0]
    assert lr_svd.solver_method == "svd"
    assert lr_svd.damping_ridge_applied >= 1e-6
    assert lr_svd.lyapunov_monotone is True
    assert lr_svd.effective_rank == 2

    # Zero-state fixed point u_norm == 0 (pareto_margin_nll == 0 vs > 0)
    probe_1 = (DomainCurvatureProbe("D0", 2.0, (-0.1, -0.2), (1.0, 1.0)),)
    res_u0 = compute_pareto_trust_region_alpha(np.zeros(2), probe_1, config=cfg_clamp)
    assert res_u0.alpha == 0.0 and res_u0.vetoed is False
    cfg_m1 = HessianOFCConfig(num_domains=1, pareto_margin_nll=0.01)
    res_u0_m = compute_pareto_trust_region_alpha(np.zeros(2), probe_1, config=cfg_m1)
    assert res_u0_m.vetoed is True and res_u0_m.veto_reason == "pareto_margin_infeasible_veto"

    # 2. Bit-exact determinism & tamper detection
    layers, x0 = _make_pilot18_layers_and_state()
    cfg = HessianOFCConfig()
    h1 = solve_discrete_riccati_horizon(layers, config=cfg, initial_state=x0)
    h2 = solve_discrete_riccati_horizon(layers, config=cfg, initial_state=x0)
    assert h1 == h2 and h1.receipt_sha256 == h2.receipt_sha256

    probes = _make_pilot18_probes(np.asarray(h1.flat_optimal_control, dtype=np.float64))
    rec1 = synthesize_nf4_ofc_control_plan(layers, probes, x0, config=cfg)
    rec2 = synthesize_nf4_ofc_control_plan(layers, probes, x0, config=cfg)
    assert rec1 == rec2 and rec1.receipt_sha256 == rec2.receipt_sha256

    d_rec = rec1.to_dict()
    d_rev = {k: d_rec[k] for k in reversed(list(d_rec.keys()))}
    assert compute_canonical_sha256(d_rev, exclude_keys=("receipt_sha256",)) == rec1.receipt_sha256
    assert verify_synthesis_receipt(d_rev) is True

    # Canonical JSON type handling & error rejection
    canon_bytes = canonical_json_bytes(
        {
            "n": None,
            "b": np.bool_(True),
            "i": np.int64(4),
            "f": np.float64(-0.0),
            "a": np.array([1.0, -0.0]),
            "t": (1, "ok", False),
        }
    )
    assert b"-0.0" not in canon_bytes
    with pytest.raises(ValueError, match="Mapping"):
        canonical_json_bytes(["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Mapping"):
        compute_canonical_sha256("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-finite"):
        canonical_json_bytes({"x": float("nan")})
    with pytest.raises(ValueError, match="keys must be str"):
        canonical_json_bytes({1: "x"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="Unsupported"):
        canonical_json_bytes({"x": object()})

    # Tamper & semantic forgery rejection in verify_synthesis_receipt
    def _rehash(d: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(d)
        out["receipt_sha256"] = compute_canonical_sha256(out, exclude_keys=("receipt_sha256",))
        return out

    assert verify_synthesis_receipt("not_a_receipt") is False  # type: ignore[arg-type]
    assert verify_synthesis_receipt({**d_rec, "receipt_sha256": "short"}) is False
    assert verify_synthesis_receipt({**d_rec, "schema": "wrong/0"}) is False
    assert verify_synthesis_receipt({**d_rec, "charter_cost_policy": "9.99 USD"}) is False
    assert verify_synthesis_receipt({**d_rec, "mean_dnll": float("nan")}) is False
    assert verify_synthesis_receipt({**d_rec, "mean_dnll": -0.99}) is False
    assert verify_synthesis_receipt(_rehash({**d_rec, "verdict": "MAYBE"})) is False
    assert verify_synthesis_receipt(_rehash({**d_rec, "vetoed": True})) is False
    assert verify_synthesis_receipt(_rehash({**d_rec, "mean_dnll": True})) is False
    assert verify_synthesis_receipt(_rehash({**d_rec, "ppl_rel_pct": 0.0})) is False
    assert verify_synthesis_receipt(_rehash({**d_rec, "anse_energy": 0.5})) is False
    assert (
        verify_synthesis_receipt(
            _rehash({**d_rec, "verdict": "VETOED", "vetoed": True, "alpha": 0.5})
        )
        is False
    )

    # 3. Exhaustive invalid input & dimension rejections
    with pytest.raises(ValueError, match="rank_d"):
        HessianOFCConfig(rank_d=0)
    with pytest.raises(ValueError, match="rank_d"):
        HessianOFCConfig(rank_d=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_damping_ridge"):
        HessianOFCConfig(min_damping_ridge=0.0)
    with pytest.raises(ValueError, match="pareto_margin_nll"):
        HessianOFCConfig(pareto_margin_nll=-0.1)
    with pytest.raises(ValueError, match="svd_cond_threshold"):
        HessianOFCConfig(svd_cond_threshold=1.0)
    with pytest.raises(ValueError, match="charter_cost_policy"):
        HessianOFCConfig(charter_cost_policy="paid")

    with pytest.raises(ValueError, match="layer_id"):
        LayerDynamicsSpec("", [[1.0]], [[1.0]], [[1.0]], [[1.0]])
    with pytest.raises(ValueError, match="square"):
        LayerDynamicsSpec("l", [[1.0, 0.0]], [[1.0]], [[1.0]], [[1.0]])
    with pytest.raises(ValueError, match="row count"):
        LayerDynamicsSpec("l", [[1.0]], [[1.0], [2.0]], [[1.0]], [[1.0]])
    with pytest.raises(ValueError, match="symmetric"):
        LayerDynamicsSpec("l", np.eye(2), np.eye(2), [[1.0, 0.5], [0.0, 1.0]], np.eye(2))
    with pytest.raises(ValueError, match="positive semidefinite"):
        LayerDynamicsSpec("l", np.eye(2), np.eye(2), np.diag([1.0, -0.5]), np.eye(2))
    with pytest.raises(ValueError, match="non-negative"):
        LayerDynamicsSpec("l", np.eye(2), np.eye(2), np.eye(2), np.eye(2), curvature_weights=[-1.0, 1.0])
    with pytest.raises(ValueError, match="2D numeric"):
        LayerDynamicsSpec("l", "bad", [[1.0]], [[1.0]], [[1.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="boolean"):
        LayerDynamicsSpec("l", np.array([[True]]), [[1.0]], [[1.0]], [[1.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty 2D"):
        LayerDynamicsSpec("l", [], [[1.0]], [[1.0]], [[1.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1D numeric row"):
        LayerDynamicsSpec("l", ["bad"], [[1.0]], [[1.0]], [[1.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="uniform width"):
        LayerDynamicsSpec("l", [[1.0], [1.0, 2.0]], [[1.0]], [[1.0]], [[1.0]])
    with pytest.raises(ValueError, match="2D numeric"):
        LayerDynamicsSpec("l", 42, [[1.0]], [[1.0]], [[1.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty 2D"):
        LayerDynamicsSpec("l", np.array([1.0]), [[1.0]], [[1.0]], [[1.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-finite"):
        LayerDynamicsSpec("l", np.array([[float("inf")]]), [[1.0]], [[1.0]], [[1.0]])
    with pytest.raises(ValueError, match="square"):
        LayerDynamicsSpec("l", [[1.0]], [[1.0]], [[1.0, 0.0]], [[1.0]])
    with pytest.raises(ValueError, match="dimension"):
        LayerDynamicsSpec("l", np.eye(2), np.eye(2), [[1.0]], np.eye(2))

    with pytest.raises(ValueError, match="ece_base"):
        DomainCurvatureProbe("D0", 1.0, (0.1,), (1.0,), ece_base=1.5)
    with pytest.raises(ValueError, match="non-negative"):
        DomainCurvatureProbe("D0", 1.0, (0.1,), (-1.0,))
    with pytest.raises(ValueError, match="1D numeric"):
        DomainCurvatureProbe("D0", 1.0, "bad", (1.0,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="boolean"):
        DomainCurvatureProbe("D0", 1.0, np.array([True]), (1.0,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1D numeric"):
        DomainCurvatureProbe("D0", 1.0, 99, (1.0,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty 1D"):
        DomainCurvatureProbe("D0", 1.0, [], (1.0,))
    with pytest.raises(ValueError, match="non-finite"):
        DomainCurvatureProbe("D0", 1.0, np.array([float("nan")]), (1.0,))
    with pytest.raises(ValueError, match="finite real"):
        DomainCurvatureProbe("D0", float("inf"), (0.1,), (1.0,))
    with pytest.raises(ValueError, match="finite real"):
        DomainCurvatureProbe("D0", True, (0.1,), (1.0,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length"):
        DomainCurvatureProbe("D0", 1.0, (0.1, 0.2), (1.0,))

    with pytest.raises(ValueError, match="HessianOFCConfig"):
        solve_discrete_riccati_horizon(layers, config="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty sequence"):
        solve_discrete_riccati_horizon([])
    with pytest.raises(ValueError, match="LayerDynamicsSpec"):
        solve_discrete_riccati_horizon(["bad"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="state_dim"):
        solve_discrete_riccati_horizon(
            [layers[0], LayerDynamicsSpec("other", np.eye(2), np.eye(2), np.eye(2), np.eye(2))]
        )
    with pytest.raises(ValueError, match="Duplicate layer_id"):
        solve_discrete_riccati_horizon([layers[0], layers[0]])

    with pytest.raises(ValueError, match="HessianOFCConfig"):
        compute_pareto_trust_region_alpha(np.ones(8), probes, config="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exactly 4"):
        compute_pareto_trust_region_alpha(np.ones(8), probes[:2], config=cfg)
    with pytest.raises(ValueError, match="DomainCurvatureProbe"):
        compute_pareto_trust_region_alpha(np.ones(8), ("bad", probes[1], probes[2], probes[3]), config=cfg)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dimension"):
        compute_pareto_trust_region_alpha(np.ones(3), probes, config=cfg)
    with pytest.raises(ValueError, match="Duplicate domain_id"):
        compute_pareto_trust_region_alpha(np.ones(8), (probes[0], probes[0], probes[2], probes[3]), config=cfg)
    with pytest.raises(ValueError, match="HessianOFCConfig"):
        synthesize_nf4_ofc_control_plan(layers, probes, x0, config="bad")  # type: ignore[arg-type]

    # 4. Strict stdlib + NumPy AST import audit on target module
    target_src = TARGET_MODULE_PATH.read_text(encoding="utf-8")
    target_tree = ast.parse(target_src)
    allowed_roots = {"__future__", "collections", "dataclasses", "hashlib", "json", "math", "numpy", "typing"}
    for node in ast.walk(target_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed_roots, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in allowed_roots, f"Disallowed import: {node.module}"

    # 5. AGPL-3.0, ZeroStubAudit, PRSecurityScanner, lateral movement, FORBIDDEN_ADDED & OwnerOrderGuardrail
    lateral_guard = _load_module_from_path(
        "test_no_lateral_movement_dyn65", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path("pr_gatekeeper_dyn65", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/hessian_ofc_riccati_controller.py", TARGET_MODULE_PATH),
        ("tests/test_hessian_ofc_riccati_controller_scenarios.py", TEST_FILE_PATH),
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

    # Confirm serialized JSON receipts contain zero forbidden patterns
    for payload_obj in (h1.to_dict(), rec1.to_dict(), rec1.layer_receipts[0].to_dict()):
        serialized = json.dumps(payload_obj, sort_keys=True)
        assert (
            gatekeeper.forbidden_scan(f"diff --git a/x.py b/x.py\n+++ b/x.py\n+R = {serialized!r}")
            == []
        )

    # Verify NeuroController tracking docs preserve all prior slices + record NEURAL-CTRL-DYN-65 & 69 PRs
    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert CHARTER_COST_POLICY in doc_text
        assert "69" in doc_text
        assert "NEURAL-CTRL-DYN-65" in doc_text
        assert "NEURAL-CTRL-DYN-63" in doc_text
        assert "NEURAL-CTRL-DYN-62" in doc_text
        assert "NEURAL-CTRL-DYN-61" in doc_text
        assert "NEURAL-CTRL-DYN-60" in doc_text
        assert "NEURAL-CTRL-DYN-59" in doc_text
        assert "NEURAL-CTRL-DYN-58" in doc_text
        assert "NEURAL-CTRL-DYN-57" in doc_text
        assert "NEURAL-CTRL-DYN-56" in doc_text
        assert "PILOT18" in doc_text
        assert PILOT18_LOCK_PATH in doc_text
        assert PILOT18_WINNER_ARM in doc_text
        assert "-0.073691" in doc_text
        assert "-7.104%" in doc_text
        assert "74.34%" in doc_text
        assert "-9.06%" in doc_text
        assert "PILOT14" in doc_text
        assert PILOT14_LOCK_FILENAME in doc_text
        assert "1.27504>1.27489" in doc_text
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
        "feat(swarm): Hessian-Preconditioned Riccati Optimal Feedback Controller with "
        "Multi-Domain Pareto Barrier for Rank-d NF4 Recovery (PILOT14 & PILOT18)"
    )
    pr_body = (
        "Implements NEURAL-CTRL-DYN-65 cleanroom Python 3.11+ stdlib and NumPy "
        "Hessian-preconditioned finite-horizon discrete Riccati Optimal Feedback Controller "
        "with rank-4 curvature-weighted SVD NF4 adapters, 4/4 multi-domain second-order Taylor "
        "Pareto trust-region barrier, ECE calibration guard, PILOT18 exact calibration replay, "
        "and PILOT14 boundary regression damping and veto under 0.00 EUR / 0.00 USD."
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
        pr_number=1265,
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
