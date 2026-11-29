# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic CPU scenario tests for NEURAL-CTRL-DYN-57: Hessian OFC with DCBF D0 Guard & NF4 Controller."""

from __future__ import annotations

import ast
import importlib.util
import json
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
from hivemind.swarm.hessian_ofc_cbf_nf4_controller import (
    ANSE_MAXIMUM_PAIN,
    BRIDGED_SUMMARY_OBJECT,
    CANONICAL_NF4_LEVELS,
    CHARTER_COST_POLICY,
    CONTROL_LOCK_OBJECT,
    CONTROLLER_SCHEMA,
    NF4_VORONOI_MIDPOINTS,
    PILOT18_CANONICAL_DOMAINS,
    HessianOFCCBFConfig,
    HessianOFCCBFNF4Controller,
    WeightScaleVaultJournal,
    bridge_offload_lock_to_summary_receipt,
    build_domain_hessian_from_jacobians,
    canonical_json_bytes,
    compute_canonical_sha256,
    compute_nf4_quantization_residual,
    dequantize_nf4_blockwise,
    estimate_empirical_bayes_js_ridge,
    pack_nf4_nibbles,
    project_psd_domain_hessian,
    quantize_nf4_blockwise,
    solve_hessian_ofc_dcbf,
    unpack_nf4_nibbles,
    verify_bridged_summary_receipt,
    verify_controller_lock_receipt,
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
TARGET_MODULE_PATH = REPO_ROOT / "src" / "hivemind" / "swarm" / "hessian_ofc_cbf_nf4_controller.py"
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


def _make_pilot18_offload_payload(*, include_sha: bool = True) -> dict[str, Any]:
    """Construct exact PILOT18 Qwen2.5-1.5B ARM5 offload lock payload (summary-less)."""
    payload: dict[str, Any] = {
        "schema": "hivemind.pilot18_locked_vault/1",
        "preregistration": {
            "experiment_id": "PILOT18-LLM-GUIDED-QWEN25-15B-NF4-D4-HESSIAN-OFC-WSP-2026-11-28",
            "model_id": "Qwen/Qwen2.5-1.5B",
            "domains": list(PILOT18_CANONICAL_DOMAINS),
        },
        "selected_winner": "ARM5_NF4_D4_HESSIAN_OFC_JS_NORM",
        "storage_reports": {
            "ARM5_NF4_D4_HESSIAN_OFC_JS_NORM": {
                "bits_per_param": 4.7245,
                "fp16_mb": 2620.391,
                "quantized_mb": 773.747,
                "storage_ratio_vs_fp16": 0.2953,
            }
        },
        "virgin_vault_single_shot": {
            "exact_bitwise_rollback_max_err": 0.0,
            "fp32_reference": {
                "ece": 0.026049139720248426,
                "macro_nll": 2.4477261826395993,
                "per_domain": {
                    "D0_general_prose": 3.7753965616226197,
                    "D1_python_systems_code": 2.0830505013465883,
                    "D2_formal_math_lean4": 1.9497119724750518,
                    "D3_computational_physics": 1.9827456951141358,
                },
            },
            "naive_nf4_baseline": {
                "ece": 0.02440342443195853,
                "macro_nll": 2.546857027709484,
                "per_domain": {
                    "D0_general_prose": 3.8908626079559325,
                    "D1_python_systems_code": 2.172698771953583,
                    "D2_formal_math_lean4": 2.070964568853378,
                    "D3_computational_physics": 2.0529021620750427,
                },
            },
            "selected_winner": {
                "ece": 0.022193555463486763,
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
    if include_sha:
        payload["receipt_sha256"] = compute_canonical_sha256(payload)
    return payload


def test_s1_nominal_4domain_pilot18_regime_recovery_and_exact_kkt() -> None:
    """S1: Nominal 4-domain PILOT18 regime achieves >=74.34% loss recovery across 4/4 domains."""
    n = 128
    weights = 0.35 * _randn_np(5701, 8, 16)
    base_diag = 0.25 + 0.35 * np.abs(_randn_np(5702, n))
    shared_basis = 0.20 * _randn_np(5703, n, 4)

    domains = []
    for k, dom_name in enumerate(PILOT18_CANONICAL_DOMAINS):
        diag_k = base_diag * (0.90 + 0.08 * k) + 0.05 * np.abs(_randn_np(5710 + k, n))
        u_k = shared_basis + 0.04 * _randn_np(5720 + k, n, 4)
        domains.append(project_psd_domain_hessian(dom_name, diag_k, u_k, alpha=0.25))

    cfg = HessianOFCCBFConfig(
        block_size=64,
        curvature_weighted_nf4=True,
        eps_d0=0.05,
        gamma_cbf=0.5,
        noise_variance=1e-3,
        min_loss_recovery_pct=74.34,
    )
    controller = HessianOFCCBFNF4Controller(cfg)
    w_eff, q_nf4, ofc_res, tx, receipt = controller.execute_control_step(
        experiment_id="PILOT18-S1-NOMINAL-4DOMAIN",
        weights=weights,
        domains=domains,
        tensor_name="model.layers.0.mlp.down_proj",
    )

    assert tx.committed is True
    assert tx.rolled_back is False
    assert tx.rollback_err == 0.0
    assert tx.bit_exact_verified is True
    assert receipt.verdict == "PASS"
    assert receipt.guard_ok is True
    assert receipt.cost_charter == CHARTER_COST_POLICY
    assert receipt.domains_improved_count == 4
    assert receipt.domains_total_count == 4
    assert receipt.macro_loss_recovery_pct >= 74.34
    assert all(rec >= 74.34 for rec in receipt.per_domain_recovery_pct.values())
    assert receipt.d0_drift_after <= cfg.eps_d0
    assert receipt.dcbf_satisfied is True
    assert receipt.h0_final >= (1.0 - cfg.gamma_cbf) * receipt.h0_initial - 1e-12
    assert receipt.anse_energy_delta < 0.0
    assert ofc_res.kkt_stationarity_err < 1e-10
    assert ofc_res.complementary_slackness_err < 1e-10
    assert verify_controller_lock_receipt(receipt) is True
    assert verify_controller_lock_receipt(receipt.to_dict()) is True
    assert q_nf4.footprint_ratio_vs_fp16 <= cfg.max_footprint_ratio

    # Cross-check Woodbury KKT solution against dense np.linalg.solve exact reference
    delta = compute_nf4_quantization_residual(weights, q_nf4).reshape(-1)
    h_agg_dense = sum(d.alpha * d.to_dense() for d in domains) + ofc_res.dual_mu * domains[0].to_dense()
    u_dense = -np.linalg.solve(
        h_agg_dense + ofc_res.lambda_js * np.eye(n, dtype=np.float64),
        h_agg_dense @ delta,
    )
    assert float(np.max(np.abs(ofc_res.u_star - u_dense))) < 1e-10
    assert np.allclose(w_eff - weights, ofc_res.residual_after.reshape(weights.shape), atol=1e-12)

    # Also verify K=1 single-domain regime + empirical Jacobian Gauss-Newton builder + non-curvature NF4
    jac = 0.4 * _randn_np(5730, 12, n)
    h_jac = build_domain_hessian_from_jacobians("D0_jacobian_single", jac, max_rank=4, alpha=1.0)
    exact_gn = (jac.T @ jac) / 12.0
    assert np.allclose(h_jac.diagonal(), np.diag(exact_gn), atol=1e-11)
    assert float(np.min(np.linalg.eigvalsh(h_jac.to_dense()))) >= -1e-12

    single_ctrl = HessianOFCCBFNF4Controller(
        HessianOFCCBFConfig(block_size=64, curvature_weighted_nf4=False, eps_d0=0.1)
    )
    _, q_plain, ofc_single, tx_single, rec_single = single_ctrl.execute_control_step(
        experiment_id="S1-SINGLE-DOMAIN-K1",
        weights=weights,
        domains=[h_jac],
    )
    assert q_plain.curvature_weighted is False
    assert tx_single.committed is True
    assert rec_single.domains_total_count == 1
    assert ofc_single.macro_loss_recovery_pct > 70.0
    assert verify_controller_lock_receipt(rec_single) is True


def test_s2_adversarial_cross_domain_conflict_activates_dcbf_dual_mu() -> None:
    """S2: Adversarial cross-domain conflict activates DCBF dual mu > 0 to block PILOT14 >1.0% D0 drift."""
    n = 64
    # Construct weights & residual delta focused on coordinates 0..31 while D0 is sensitive on 32..63
    delta = np.zeros(n, dtype=np.float64)
    delta[:32] = 0.25 * _randn_np(5741, 32)
    delta[32:] = 0.002 * _randn_np(5742, 32)

    # D0 anchor Hessian penalizes coordinates 32..63 heavily (PILOT14-style anchor directions)
    d0_diag = np.zeros(n, dtype=np.float64)
    d0_diag[32:] = 14.0
    d0_u = np.zeros((n, 2), dtype=np.float64)
    d0_u[32:48, 0] = 2.0
    d0_u[48:64, 1] = 2.0
    h0 = project_psd_domain_hessian("D0_general_prose", d0_diag, d0_u, alpha=0.02)

    # Specialist Hessians D1..D3 have strong oblique coupling across (0..31) and (32..63):
    # unconstrained OFC pulls coordinates 32..63 strongly to cancel specialist loss, driving D0 drift > +1.03%!
    domains = [h0]
    for k, dom_name in enumerate(PILOT18_CANONICAL_DOMAINS[1:], start=1):
        oblique = np.zeros((n, 4), dtype=np.float64)
        for col in range(4):
            vec_a = _randn_np(5750 + 10 * k + col, 32)
            vec_b = _randn_np(5760 + 10 * k + col, 32)
            oblique[:32, col] = 4.5 * vec_a / np.linalg.norm(vec_a)
            oblique[32:, col] = 4.5 * vec_b / np.linalg.norm(vec_b)
        domains.append(
            project_psd_domain_hessian(dom_name, np.full(n, 0.05), oblique, alpha=1.0)
        )

    # Case A: Starting inside safe set (h0(0) > 0), oblique conflict pushes unconstrained D0 drift > 0.0103 (1.03%)
    cfg_a = HessianOFCCBFConfig(eps_d0=0.01, gamma_cbf=0.5, lambda_override=0.05)
    res_a = solve_hessian_ofc_dcbf(domains, delta, config=cfg_a)

    assert res_a.h0_initial > 0.0
    assert res_a.d0_drift_unconstrained > 0.0103  # PILOT14-style > +1.03% anchor breach if unguarded
    assert res_a.dcbf_active is True
    assert res_a.dual_mu > 0.0
    assert res_a.solver_converged is True
    assert res_a.solver_iterations >= 2
    assert res_a.d0_drift_after <= res_a.bar_eps_d0 + 1e-10
    assert res_a.d0_drift_after <= cfg_a.eps_d0
    assert res_a.h0_final >= (1.0 - cfg_a.gamma_cbf) * res_a.h0_initial - 1e-10
    assert res_a.dcbf_satisfied is True
    assert abs(res_a.secular_residual) < 1e-9
    assert res_a.complementary_slackness_err < 1e-8
    assert res_a.kkt_stationarity_err < 1e-9

    # Verify monotonicity of q0(mu) across increasing dual mu values
    dense_h_alpha = sum(d.alpha * d.to_dense() for d in domains)
    dense_h0 = h0.to_dense()
    q_series = []
    for mu_probe in (0.0, 0.5 * res_a.dual_mu, res_a.dual_mu, 3.0 * res_a.dual_mu):
        a_mat = dense_h_alpha + mu_probe * dense_h0 + res_a.lambda_js * np.eye(n)
        r_probe = res_a.lambda_js * np.linalg.solve(a_mat, delta)
        q_series.append(0.5 * float(r_probe @ dense_h0 @ r_probe))
    assert q_series[0] > q_series[1] > q_series[2] > q_series[3]
    assert abs(q_series[2] - res_a.d0_drift_after) < 1e-10

    # Case B: Uncontrolled NF4 starts OUTSIDE safe set (h0(0) < 0, raw drift > 1.03%):
    # DCBF pulls final D0 drift strictly back inside eps_d0 = 0.01 with gamma_cbf = 0.6
    delta_breach = delta.copy()
    delta_breach[32:] = 0.08 * _randn_np(5770, 32)
    cfg_b = HessianOFCCBFConfig(eps_d0=0.01, gamma_cbf=0.6, lambda_override=5.0)
    res_b = solve_hessian_ofc_dcbf(domains, delta_breach, config=cfg_b)
    assert res_b.h0_initial < 0.0
    assert res_b.d0_drift_raw > 0.0103
    assert res_b.bar_eps_d0 == cfg_b.eps_d0
    assert res_b.dcbf_active is True
    assert res_b.dual_mu > 0.0
    assert res_b.solver_converged is True
    assert res_b.d0_drift_after <= cfg_b.eps_d0
    assert res_b.dcbf_satisfied is True


def test_s3_rank_deficient_zero_hessian_and_outlier_js_stability() -> None:
    """S3: Rank-deficient/zero Hessians & extreme outliers stay stable under Empirical Bayes JS shrinkage."""
    n = 64
    delta = 0.1 * _randn_np(5781, n)

    # 1. All-zero Hessians -> positive ridge floor, exact zero control, zero NaN/Inf
    zero_domains = [
        project_psd_domain_hessian(name, np.zeros(n), None, alpha=0.25)
        for name in PILOT18_CANONICAL_DOMAINS
    ]
    res_zero = solve_hessian_ofc_dcbf(zero_domains, delta)
    assert res_zero.lambda_js > 0.0
    assert res_zero.js_result.shrinkage_factor == 0.0
    assert np.array_equal(res_zero.u_star, np.zeros(n, dtype=np.float64))
    assert res_zero.d0_drift_after == 0.0
    assert res_zero.dcbf_satisfied is True
    assert res_zero.macro_loss_recovery_pct == 0.0

    # Zero-Jacobian empirical builder yields zero factor cleanly
    h_zero_jac = build_domain_hessian_from_jacobians("D0_zero_jac", np.zeros((4, n)), max_rank=4)
    assert h_zero_jac.rank == 0
    assert float(np.sum(h_zero_jac.diag)) == 0.0

    # 2. Negative diagonal & negative low-rank eigenvalues projected strictly onto PSD cone
    raw_diag = _randn_np(5782, n)  # contains negative values
    raw_u = _randn_np(5783, n, 4)
    raw_s = np.asarray([2.0, -3.5, 0.5, -1.0], dtype=np.float64)
    h_proj = project_psd_domain_hessian("D0_psd_proj", raw_diag, raw_u, raw_s, alpha=1.0)
    assert float(np.min(h_proj.diag)) >= 0.0
    assert h_proj.rank == 2  # both negative modes removed
    assert float(np.min(np.linalg.eigvalsh(h_proj.to_dense()))) >= -1e-12

    # All-negative low-rank eigenvalues collapse cleanly to rank 0
    h_neg_only = project_psd_domain_hessian(
        "D0_neg_only", np.zeros(n), raw_u, np.asarray([-1.0, -2.0, -3.0, -4.0])
    )
    assert h_neg_only.rank == 0
    assert project_psd_domain_hessian("D0_empty_u", np.ones(n), np.zeros((n, 0))).rank == 0

    # 3. Rank-deficient Hessians (zero diagonal, common 4D active subspace in R^64):
    # control must remain exactly orthogonal to the 60D common null-space!
    q_sub, _ = np.linalg.qr(_randn_np(5784, n, 4), mode="reduced")
    rank_def_domains = [
        project_psd_domain_hessian(
            name, np.zeros(n), q_sub * (1.0 + 0.1 * k), alpha=0.25
        )
        for k, name in enumerate(PILOT18_CANONICAL_DOMAINS)
    ]
    res_rd = solve_hessian_ofc_dcbf(rank_def_domains, delta, config=HessianOFCCBFConfig(eps_d0=0.5))
    u_in_range = q_sub @ (q_sub.T @ res_rd.u_star)
    nullspace_leak = float(np.linalg.norm(res_rd.u_star - u_in_range))
    assert nullspace_leak < 1e-12
    assert res_rd.macro_loss_recovery_pct > 75.0

    # 4. Extreme curvature outlier & conflicting high-noise cross-domain disagreement:
    # Empirical Bayes JS increases ridge shrinkage vs aligned clean domains, and ||u*|| <= ||delta|| always!
    clean_diag = np.ones(n, dtype=np.float64)
    aligned_domains = [
        project_psd_domain_hessian(name, clean_diag * (1.0 + 0.02 * k), None, alpha=0.25)
        for k, name in enumerate(PILOT18_CANONICAL_DOMAINS)
    ]
    js_aligned = estimate_empirical_bayes_js_ridge(aligned_domains, delta)

    outlier_domains = []
    for k, name in enumerate(PILOT18_CANONICAL_DOMAINS):
        d_out = clean_diag.copy()
        if k == 1:
            d_out[0] = 1e6  # massive single-domain outlier spike
            d_out[1:16] = 5e3
        outlier_domains.append(project_psd_domain_hessian(name, d_out, None, alpha=0.25))

    js_outlier = estimate_empirical_bayes_js_ridge(outlier_domains, delta)
    assert js_outlier.cross_domain_dispersion > js_aligned.cross_domain_dispersion
    assert js_outlier.outlier_ratio > 100.0
    assert js_outlier.lambda_js > js_aligned.lambda_js
    assert js_outlier.shrinkage_factor < js_aligned.shrinkage_factor

    res_out = solve_hessian_ofc_dcbf(outlier_domains, delta, config=HessianOFCCBFConfig(eps_d0=1.0))
    assert np.all(np.isfinite(res_out.u_star))
    assert float(np.linalg.norm(res_out.u_star)) <= float(np.linalg.norm(delta)) + 1e-12
    assert float(np.linalg.norm(res_out.residual_after)) <= float(np.linalg.norm(delta)) + 1e-12

    # Extreme noise pushing raw_b -> 0 cleanly saturates at lambda_max
    js_sat = estimate_empirical_bayes_js_ridge(
        aligned_domains, delta, noise_variance=1e4, lambda_max=500.0
    )
    assert js_sat.lambda_js == 500.0
    assert js_sat.used_override is False


def test_s4_guard_breach_bit_exact_rollback_and_sha256_receipt_bridge(tmp_path: Path) -> None:
    """S4: Automatic bit-exact rollback (rollback_err==0.0) + SHA-256 lock/summary verification & tamper checks."""
    n = 64
    weights = 0.25 * _randn_np(5791, 8, 8)
    weights[0, 0] = -0.0  # signed zero to prove IEEE-754 byte-exact restoration
    q_init = quantize_nf4_blockwise(weights, block_size=64)
    orig_w_bytes = weights.tobytes()
    orig_s_bytes = q_init.scales.tobytes()

    h0 = project_psd_domain_hessian("D0_general_prose", np.full(n, 20.0), None, alpha=0.05)
    h1 = project_psd_domain_hessian("D1_python_systems_code", np.full(n, 2.0), None, alpha=0.95)

    # 1. Trigger guard breach via capped max_dual_mu (solver cannot reach tight eps_d0 -> auto rollback)
    vault = WeightScaleVaultJournal({"proj": weights.copy()}, {"proj": q_init.scales.copy()})
    snap_before_sha = vault.current_state_sha256()
    cfg_infeasible = HessianOFCCBFConfig(
        block_size=64,
        eps_d0=1e-7,
        gamma_cbf=0.5,
        lambda_override=50.0,
        max_dual_mu=0.5,
    )
    ctrl_infeasible = HessianOFCCBFNF4Controller(cfg_infeasible)
    w_after, _, ofc_fail, tx_fail, rec_fail = ctrl_infeasible.execute_control_step(
        experiment_id="S4-DUAL-CAP-BREACH",
        weights=weights,
        domains=[h0, h1],
        tensor_name="proj",
        vault=vault,
    )
    assert ofc_fail.solver_converged is False
    assert tx_fail.committed is False
    assert tx_fail.rolled_back is True
    assert tx_fail.rollback_err == 0.0
    assert tx_fail.bit_exact_verified is True
    assert tx_fail.final_state_sha256 == snap_before_sha
    assert np.array_equal(vault.live_weights["proj"], weights)
    assert vault.live_weights["proj"].tobytes() == orig_w_bytes
    assert vault.live_scales["proj"].tobytes() == orig_s_bytes
    assert np.array_equal(w_after, weights)
    assert rec_fail.verdict == "FAIL"
    assert rec_fail.guard_ok is False
    assert rec_fail.rolled_back is True
    assert rec_fail.rollback_err == 0.0
    assert rec_fail.anse_energy_delta == ANSE_MAXIMUM_PAIN
    assert verify_controller_lock_receipt(rec_fail) is True
    assert [e.action for e in vault.journal] == ["SNAPSHOT", "ROLLBACK"]

    # 2. Trigger automatic bit-exact rollback on PILOT14 external guard breach & NaN candidate injection
    ctrl_ext = HessianOFCCBFNF4Controller(HessianOFCCBFConfig(eps_d0=1.0))
    _, _, _, tx_ext, rec_ext = ctrl_ext.execute_control_step(
        experiment_id="S4-PILOT14-EXTERNAL-BREACH",
        weights=weights,
        domains=[h0, h1],
        tensor_name="proj",
        vault=vault,
        external_guard_fn=lambda _w, _s, _r: False,
    )
    assert tx_ext.rolled_back is True
    assert tx_ext.rollback_err == 0.0
    assert rec_ext.verdict == "FAIL"
    assert vault.live_weights["proj"].tobytes() == orig_w_bytes

    # Direct vault non-finite candidate (plus mismatched shape replacement) rolls back bit-for-bit
    snap_nan = vault.create_snapshot("s4_nan_test")
    nan_w = np.full((4, 16), float("nan"), dtype=np.float64)
    nan_s = np.asarray([1.0, float("inf")], dtype=np.float64)
    tx_nan = vault.apply_or_rollback(
        snap_nan.snapshot_id, {"proj": nan_w}, {"proj": nan_s}, guard_ok=True
    )
    assert tx_nan.rolled_back is True
    assert tx_nan.rollback_err == 0.0
    assert tx_nan.reason == "non_finite_candidate"
    assert vault.live_weights["proj"].shape == (8, 8)
    assert vault.live_weights["proj"].tobytes() == orig_w_bytes
    assert vault.live_scales["proj"].tobytes() == orig_s_bytes

    # 3. Tamper detection on ControllerLockReceipt
    tampered = rec_fail.to_dict()
    tampered["verdict"] = "PASS"
    assert verify_controller_lock_receipt(tampered) is False  # SHA mismatch
    tampered_rehash = {k: v for k, v in tampered.items() if k != "receipt_sha256"}
    tampered["receipt_sha256"] = compute_canonical_sha256(tampered_rehash)
    assert verify_controller_lock_receipt(tampered) is False  # forged PASS on rolled-back FAIL
    bad_verdict = {**rec_fail.to_dict(), "verdict": "UNKNOWN"}
    bad_verdict["receipt_sha256"] = compute_canonical_sha256(
        {k: v for k, v in bad_verdict.items() if k != "receipt_sha256"}
    )
    assert verify_controller_lock_receipt(bad_verdict) is False
    assert verify_controller_lock_receipt({**rec_fail.to_dict(), "schema": "wrong"}) is False
    assert verify_controller_lock_receipt({**rec_fail.to_dict(), "cost_charter": "1.00 USD"}) is False
    assert verify_controller_lock_receipt({**rec_fail.to_dict(), "receipt_sha256": "short"}) is False
    assert verify_controller_lock_receipt({**rec_fail.to_dict(), "rollback_err": float("nan")}) is False

    # 4. Bridge summary-less pilots_offload PILOT18 lock telemetry read-only & verify tamper detection
    offload_dir = tmp_path / "pilot18_llm_guided_qwen25_15b_nf4_d4_ofc"
    offload_dir.mkdir()
    lock_file = offload_dir / "pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json"
    p18_payload = _make_pilot18_offload_payload(include_sha=True)
    lock_file.write_text(json.dumps(p18_payload, indent=2), encoding="utf-8")
    before_files = sorted(p.name for p in offload_dir.iterdir())

    summary_from_dir = bridge_offload_lock_to_summary_receipt(offload_dir)
    summary_from_file = bridge_offload_lock_to_summary_receipt(lock_file)
    summary_from_map = bridge_offload_lock_to_summary_receipt(p18_payload)
    assert sorted(p.name for p in offload_dir.iterdir()) == before_files  # strictly read-only

    assert summary_from_dir.receipt_sha256 == summary_from_file.receipt_sha256 == summary_from_map.receipt_sha256
    assert summary_from_dir.object == BRIDGED_SUMMARY_OBJECT
    assert summary_from_dir.schema == CONTROLLER_SCHEMA
    assert summary_from_dir.summary_bridged_from_summaryless_lock is True
    assert summary_from_dir.source_lock_verified is True
    assert summary_from_dir.verdict == "PASS"
    assert summary_from_dir.guard_ok is True
    assert summary_from_dir.rollback_err == 0.0
    assert round(summary_from_dir.delta_nll, 4) == -0.0737
    assert round(summary_from_dir.ppl_delta_pct, 2) == -7.10
    assert round(summary_from_dir.ece_delta_pct, 2) == -9.06
    assert round(summary_from_dir.quantization_recovery_pct, 2) == 74.34
    assert summary_from_dir.domains_improved_count == 4
    assert summary_from_dir.domains_total_count == 4
    assert verify_bridged_summary_receipt(summary_from_dir) is True
    assert verify_bridged_summary_receipt(summary_from_dir.to_dict()) is True

    # Test bits_per_param and storage_ratio_vs_fp16 storage paths + summary-less without receipt_sha256
    p18_bpp = _make_pilot18_offload_payload(include_sha=False)
    p18_bpp["storage_reports"]["ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"] = {"bits_per_param": 4.7245}
    s_bpp = bridge_offload_lock_to_summary_receipt(p18_bpp)
    assert s_bpp.verdict == "PASS"
    p18_ratio = _make_pilot18_offload_payload(include_sha=False)
    p18_ratio["storage_reports"]["ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"] = {"storage_ratio_vs_fp16": 0.2953}
    s_ratio = bridge_offload_lock_to_summary_receipt(p18_ratio)
    assert s_ratio.verdict == "PASS"

    # PILOT14 Honest FAIL payload (+1.03% D0 drift) & non-D0-prefixed fallback domain key
    p14 = _make_pilot18_offload_payload(include_sha=False)
    p14["preregistration"]["experiment_id"] = "PILOT14-MODERNBERT-HONEST-FAIL"
    p14["virgin_vault_single_shot"]["fp32_reference"]["per_domain"] = {"alpha": 2.0, "beta": 2.0}
    p14["virgin_vault_single_shot"]["naive_nf4_baseline"]["per_domain"] = {"alpha": 2.0, "beta": 2.0}
    p14["virgin_vault_single_shot"]["selected_winner"]["per_domain"] = {"alpha": 2.0206, "beta": 1.98}
    p14["virgin_vault_single_shot"]["selected_winner"]["macro_nll"] = 2.5470
    s_p14 = bridge_offload_lock_to_summary_receipt(p14)
    assert round(s_p14.d0_drift_pct, 2) == 1.03
    assert s_p14.guard_ok is False
    assert s_p14.verdict == "FAIL"
    assert s_p14.anse_energy_delta == ANSE_MAXIMUM_PAIN
    assert verify_bridged_summary_receipt(s_p14) is True

    # Tampered source lock sha & forged summary receipt detection
    bad_src = _make_pilot18_offload_payload(include_sha=True)
    bad_src["selected_winner"] = "ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"
    bad_src["virgin_vault_single_shot"]["selected_winner"]["macro_nll"] = 2.40  # breaks receipt_sha256
    s_bad_src = bridge_offload_lock_to_summary_receipt(bad_src)
    assert s_bad_src.source_lock_verified is False
    assert s_bad_src.guard_ok is False
    assert s_bad_src.verdict == "FAIL"

    bad_hex_src = {**_make_pilot18_offload_payload(include_sha=False), "receipt_sha256": "not-a-sha"}
    assert bridge_offload_lock_to_summary_receipt(bad_hex_src).source_lock_verified is False

    forged = summary_from_dir.to_dict()
    forged["ppl_delta_rel"] = -0.99
    forged["receipt_sha256"] = compute_canonical_sha256(
        {k: v for k, v in forged.items() if k != "receipt_sha256"}
    )
    assert verify_bridged_summary_receipt(forged) is False

    forged_verdict = {**s_p14.to_dict(), "verdict": "PASS"}
    forged_verdict["receipt_sha256"] = compute_canonical_sha256(
        {k: v for k, v in forged_verdict.items() if k != "receipt_sha256"}
    )
    assert verify_bridged_summary_receipt(forged_verdict) is False

    forged_guard = {**s_bad_src.to_dict(), "guard_ok": True, "verdict": "PASS"}
    forged_guard["receipt_sha256"] = compute_canonical_sha256(
        {k: v for k, v in forged_guard.items() if k != "receipt_sha256"}
    )
    assert verify_bridged_summary_receipt(forged_guard) is False

    assert verify_bridged_summary_receipt({**summary_from_dir.to_dict(), "schema": "bad"}) is False
    assert verify_bridged_summary_receipt({**summary_from_dir.to_dict(), "cost_charter": "bad"}) is False
    assert verify_bridged_summary_receipt({**summary_from_dir.to_dict(), "receipt_sha256": "bad"}) is False
    assert verify_bridged_summary_receipt({**summary_from_dir.to_dict(), "delta_nll": -0.5}) is False
    assert verify_bridged_summary_receipt({**summary_from_dir.to_dict(), "delta_nll": float("nan")}) is False


def test_s5_nf4_voronoi_tie_breaking_validation_and_security_compliance(tmp_path: Path) -> None:
    """S5: NF4 Voronoi midpoint tie-breaking, non-divisible shapes, error paths, and security/guardrail gates."""
    # 1. Exact NF4 Voronoi midpoint tie-breaking across all 15 consecutive pairs
    midpoints_with_anchor = np.asarray(list(NF4_VORONOI_MIDPOINTS) + [1.0], dtype=np.float64)
    expected_lower = list(range(15)) + [15]
    expected_upper = list(range(1, 16)) + [15]
    expected_towards_zero = [1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    expected_away_zero = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 15]

    for mode, expected in (
        ("lower", expected_lower),
        ("upper", expected_upper),
        ("towards_zero", expected_towards_zero),
        ("away_from_zero", expected_away_zero),
    ):
        q = quantize_nf4_blockwise(midpoints_with_anchor, block_size=64, tie_break=mode)
        unpacked = unpack_nf4_nibbles(q.packed_nibbles, q.numel).tolist()
        assert unpacked == expected, f"Tie-break mismatch for mode={mode}"
        deq = dequantize_nf4_blockwise(q)
        assert np.allclose(deq, [CANONICAL_NF4_LEVELS[i] for i in expected], atol=1e-15)

    # 2. Non-divisible shapes, odd lengths, all-zero blocks, and dead-zone bias elimination
    for shape in ((1,), (63,), (65,), (7, 19)):
        w_nd = 0.5 * _randn_np(5795 + sum(shape), *shape)
        q_nd = quantize_nf4_blockwise(w_nd, block_size=64)
        deq_nd = dequantize_nf4_blockwise(q_nd)
        assert deq_nd.shape == shape
        assert q_nd.scales.size == (w_nd.size + 63) // 64

    # All-zero block (both naive & curvature-weighted) + zero-curvature fallback block
    zeros_blk = np.zeros(65, dtype=np.float64)
    q_z1 = quantize_nf4_blockwise(zeros_blk, block_size=64)
    q_z2 = quantize_nf4_blockwise(zeros_blk, block_size=64, curvature_weights=np.ones(65))
    assert np.array_equal(dequantize_nf4_blockwise(q_z1), zeros_blk)
    assert np.array_equal(dequantize_nf4_blockwise(q_z2), zeros_blk)

    # Dead-zone skewed block: anchor at 1.0 plus 63 positive weights inside (0.018, 0.036) < midpoint 0.03979
    dz_block = np.full(64, 0.028, dtype=np.float64)
    dz_block[0] = 1.0
    dz_curv = np.full(64, 10.0, dtype=np.float64)
    dz_curv[0] = 1.0
    q_dz = quantize_nf4_blockwise(dz_block, block_size=64, curvature_weights=dz_curv, bias_penalty=8.0)
    assert abs(q_dz.dead_zone_bias_before) > 0.02
    assert abs(q_dz.dead_zone_bias_after) < 0.25 * abs(q_dz.dead_zone_bias_before)

    # Zero curvature weights fallback exercises arithmetic mean & uniform h_eff cleanly
    q_zcurv = quantize_nf4_blockwise(
        np.asarray([0.0, 0.5, 1.0]), block_size=64, curvature_weights=np.zeros(3)
    )
    assert q_zcurv.curvature_weighted is True

    # 3. Strict input validation error paths
    with pytest.raises(TypeError):
        HessianOFCCBFConfig(block_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HessianOFCCBFConfig(block_size=0)
    with pytest.raises(ValueError):
        HessianOFCCBFConfig(tie_break="random")
    with pytest.raises(TypeError):
        HessianOFCCBFConfig(curvature_weighted_nf4="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HessianOFCCBFConfig(eps_d0=0.0)
    with pytest.raises(ValueError):
        HessianOFCCBFConfig(gamma_cbf=1.5)
    with pytest.raises(ValueError):
        HessianOFCCBFConfig(noise_variance=-0.1)
    with pytest.raises(ValueError):
        HessianOFCCBFConfig(lambda_min=10.0, lambda_max=1.0)
    with pytest.raises(ValueError):
        HessianOFCCBFConfig(max_footprint_ratio=1.2)
    with pytest.raises(TypeError):
        HessianOFCCBFConfig(eps_d0="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HessianOFCCBFConfig(eps_d0=float("inf"))

    with pytest.raises(TypeError):
        canonical_json_bytes("not-a-map")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        canonical_json_bytes({1: "x"})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        canonical_json_bytes({"bad": object()})
    with pytest.raises(ValueError):
        canonical_json_bytes({"bad": float("nan")})
    assert (
        canonical_json_bytes({"arr": np.asarray([1.0, -0.0]), "i": np.int64(1)})
        == b'{"arr":[1.0,0.0],"i":1}'
    )

    with pytest.raises(ValueError):
        pack_nf4_nibbles(np.asarray([], dtype=np.uint8))
    with pytest.raises(ValueError):
        pack_nf4_nibbles(np.asarray([0, 16], dtype=np.int64))
    with pytest.raises(ValueError):
        unpack_nf4_nibbles(np.asarray([1.0], dtype=np.float64), 2)
    with pytest.raises(ValueError):
        unpack_nf4_nibbles(np.asarray([0, 0], dtype=np.uint8), 1)
    with pytest.raises(TypeError):
        dequantize_nf4_blockwise("not-nf4")  # type: ignore[arg-type]
    bad_scales_q = quantize_nf4_blockwise(np.ones(65), block_size=64)
    with pytest.raises(ValueError):
        dequantize_nf4_blockwise(
            type(bad_scales_q)(
                packed_nibbles=bad_scales_q.packed_nibbles,
                scales=np.ones(1),
                original_shape=bad_scales_q.original_shape,
                numel=bad_scales_q.numel,
                block_size=bad_scales_q.block_size,
                tie_break=bad_scales_q.tie_break,
                curvature_weighted=False,
                dead_zone_bias_before=0.0,
                dead_zone_bias_after=0.0,
                bits_per_param=4.25,
                footprint_ratio_vs_fp16=0.265625,
            )
        )
    with pytest.raises(ValueError):
        compute_nf4_quantization_residual(np.ones(64), bad_scales_q)

    with pytest.raises(TypeError):
        quantize_nf4_blockwise("bad-str")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        quantize_nf4_blockwise(np.asarray([True, False]))
    with pytest.raises(ValueError):
        quantize_nf4_blockwise([])
    with pytest.raises(ValueError):
        quantize_nf4_blockwise([1.0, float("nan")])
    with pytest.raises(ValueError):
        quantize_nf4_blockwise([1.0, 2.0], tie_break="invalid")
    with pytest.raises(ValueError):
        quantize_nf4_blockwise([1.0, 2.0], curvature_weights=[1.0])
    with pytest.raises(ValueError):
        quantize_nf4_blockwise([1.0, 2.0], curvature_weights=[1.0, -0.5])

    with pytest.raises(ValueError):
        project_psd_domain_hessian("", [1.0])
    with pytest.raises(ValueError):
        project_psd_domain_hessian("D0", [[1.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        project_psd_domain_hessian("D0", [1.0, 2.0], low_rank_u=np.ones((3, 1)))
    with pytest.raises(ValueError):
        project_psd_domain_hessian("D0", [1.0, 2.0], low_rank_u=np.asarray([[1.0], [float("nan")]]))
    with pytest.raises(ValueError):
        project_psd_domain_hessian("D0", [1.0, 2.0], low_rank_u=np.ones((2, 2)), low_rank_weights=[1.0])

    d0_ok = project_psd_domain_hessian("D0", [1.0, 1.0])
    with pytest.raises(ValueError):
        solve_hessian_ofc_dcbf([], [0.1, 0.1])
    with pytest.raises(TypeError):
        solve_hessian_ofc_dcbf(["not-hessian"], [0.1, 0.1])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        solve_hessian_ofc_dcbf([d0_ok], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        solve_hessian_ofc_dcbf([d0_ok, d0_ok], [0.1, 0.1])
    with pytest.raises(ValueError):
        estimate_empirical_bayes_js_ridge([d0_ok], [0.1, 0.1], lambda_min=5.0, lambda_max=1.0)

    with pytest.raises(ValueError):
        WeightScaleVaultJournal({}, {})
    with pytest.raises(ValueError):
        WeightScaleVaultJournal({"a": np.ones(2)}, {"b": np.ones(1)})
    v_err = WeightScaleVaultJournal({"a": np.ones(2)}, {"a": np.ones(1)})
    v_err.create_snapshot("s1")
    with pytest.raises(ValueError):
        v_err.create_snapshot("s1")
    with pytest.raises(KeyError):
        v_err.rollback_to_snapshot("missing")
    with pytest.raises(KeyError):
        v_err.apply_or_rollback("missing", {"a": np.ones(2)}, {"a": np.ones(1)}, guard_ok=True)
    with pytest.raises(ValueError):
        v_err.apply_or_rollback("s1", {"b": np.ones(2)}, {"a": np.ones(1)}, guard_ok=True)
    with pytest.raises(ValueError):
        v_err.apply_or_rollback("s1", {"a": np.ones(2)}, {"b": np.ones(1)}, guard_ok=True)

    with pytest.raises(TypeError):
        verify_controller_lock_receipt("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_bridged_summary_receipt("bad")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        bridge_offload_lock_to_summary_receipt(tmp_path / "missing.lock.json")
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        bridge_offload_lock_to_summary_receipt(empty_dir)
    bad_root = tmp_path / "bad_root.lock.json"
    bad_root.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(TypeError):
        bridge_offload_lock_to_summary_receipt(bad_root)
    with pytest.raises(TypeError):
        bridge_offload_lock_to_summary_receipt(12345)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bridge_offload_lock_to_summary_receipt({"experiment_id": "x", "model_id": "m", "selected_winner": "w"})
    with pytest.raises(ValueError):
        bridge_offload_lock_to_summary_receipt(
            {
                "experiment_id": "x",
                "model_id": "m",
                "selected_winner": "w",
                "virgin_vault_single_shot": {"fp32_reference": "bad"},
            }
        )
    with pytest.raises(ValueError):
        bridge_offload_lock_to_summary_receipt(
            {
                "experiment_id": "x",
                "model_id": "m",
                "selected_winner": "w",
                "virgin_vault_single_shot": {
                    "fp32_reference": {"macro_nll": 2.0, "ece": 0.01, "per_domain": {}}
                },
            }
        )
    mismatch_dom = _make_pilot18_offload_payload(include_sha=False)
    mismatch_dom["virgin_vault_single_shot"]["selected_winner"]["per_domain"] = {"OTHER": 2.0}
    with pytest.raises(ValueError):
        bridge_offload_lock_to_summary_receipt(mismatch_dom)
    no_storage = _make_pilot18_offload_payload(include_sha=False)
    no_storage["storage_reports"] = {}
    with pytest.raises(ValueError):
        bridge_offload_lock_to_summary_receipt(no_storage)

    # 4. Cleanroom stdlib+NumPy import audit, AGPL-3.0, ZeroStubAudit, PRSecurityScanner,
    #    lateral movement, FORBIDDEN_ADDED, and OwnerOrderGuardrail compliance gates
    target_src = TARGET_MODULE_PATH.read_text(encoding="utf-8")
    target_tree = ast.parse(target_src)
    allowed_roots = set(sys.stdlib_module_names) | {"numpy", "__future__"}
    forbidden_stdlib = {"subprocess", "socket", "urllib", "http", "pickle", "marshal", "os", "pty"}
    for node in ast.walk(target_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in allowed_roots and root not in forbidden_stdlib, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root in allowed_roots and root not in forbidden_stdlib, f"Disallowed import: {node.module}"

    lateral_guard = _load_module_from_path(
        "test_no_lateral_movement_dyn57", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path("pr_gatekeeper_dyn57", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/hessian_ofc_cbf_nf4_controller.py", TARGET_MODULE_PATH),
        ("tests/test_hessian_ofc_cbf_nf4_controller_scenarios.py", TEST_FILE_PATH),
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

    # Confirm serialized lock & bridged summary receipts contain zero forbidden patterns
    sample_summary = bridge_offload_lock_to_summary_receipt(_make_pilot18_offload_payload())
    summary_json = json.dumps(sample_summary.to_dict(), sort_keys=True)
    assert gatekeeper.forbidden_scan(f"diff --git a/x.py b/x.py\n+++ b/x.py\n+S = {summary_json!r}") == []

    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert CHARTER_COST_POLICY in doc_text
        assert "59" in doc_text
        assert "NEURAL-CTRL-DYN-57" in doc_text
        assert "NEURAL-CTRL-DYN-56" in doc_text
        assert "NEURAL-CTRL-DYN-51" in doc_text
        assert "PILOT18" in doc_text
        assert "57ec031a" in doc_text
        assert "PILOT14" in doc_text
        assert "+1.03%" in doc_text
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
        "feat(swarm): Hessian OFC with Discrete Control Barrier Function D0 anchor guard "
        "and curvature-weighted NF4 residual controller (PILOT14 & PILOT18)"
    )
    pr_body = (
        "Implements NEURAL-CTRL-DYN-57 cleanroom stdlib+NumPy Hessian OFC with DCBF D0 anchor "
        "guard, Empirical Bayes James-Stein ridge shrinkage, curvature-weighted NF4 Voronoi "
        "quantization, bit-exact reversible vault rollback, and SHA-256 lock/summary receipt "
        "synthesis for PILOT14 and PILOT18 under 0.00 EUR / 0.00 USD."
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
        pr_number=1257,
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
    assert CONTROL_LOCK_OBJECT == "hivemind.hessian_ofc_cbf_nf4_lock_receipt"
