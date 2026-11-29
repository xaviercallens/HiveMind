# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic CPU scenario tests for NEURAL-CTRL-DYN-56: Pareto-Barrier James-Stein OFC Controller."""

from __future__ import annotations

import ast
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
from hivemind.swarm.pareto_js_ofc_controller import (
    ANSE_MAXIMUM_PAIN,
    CHARTER_COST_POLICY,
    CONTROL_CYCLE_OBJECT,
    CONTROLLER_SCHEMA,
    PILOT18_CANONICAL_DOMAINS,
    VAULT_RECEIPT_OBJECT,
    LinearBarrierConstraint,
    ParetoJSOFCConfig,
    ParetoJSOFCController,
    build_joint_safety_barriers,
    canonical_json_bytes,
    compute_canonical_sha256,
    compute_footprint_ratio_vs_fp16,
    compute_perplexity_delta_rel,
    compute_quantization_recovery_ratio,
    estimate_domain_statistics_from_samples,
    estimate_james_stein_multidomain,
    project_cbf_active_set,
    solve_discrete_riccati_ofc,
    synthesize_vault_receipt_from_offload,
    verify_control_cycle_receipt,
    verify_offload_lock_payload,
    verify_vault_receipt,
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
    """CI-safe fallback implementing ``check_file`` and ``audit_python_code``."""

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
TARGET_MODULE_PATH = REPO_ROOT / "src" / "hivemind" / "swarm" / "pareto_js_ofc_controller.py"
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


def _make_pilot18_offload_lock_payload(*, include_sha: bool = True) -> dict[str, Any]:
    """Construct exact PILOT18 Qwen2.5-1.5B NF4+D4+OFC+JS offload raw arm lock payload."""
    payload: dict[str, Any] = {
        "schema": "hivemind.pilot18_locked_vault/1",
        "preregistration": {
            "experiment_id": "PILOT18-LLM-GUIDED-QWEN25-15B-NF4-D4-HESSIAN-OFC-WSP-2026-11-27",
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


def test_s1_pilot18_qwen25_15b_nf4_d4_ofc_js_pareto_lock_and_recovery() -> None:
    """S1: PILOT18 Qwen2.5-1.5B NF4+D4+OFC+JS 4/4-domain Pareto lock & 74.34% quant recovery."""
    fp32_nll = 2.4477261826395993
    nf4_nll = 2.546857027709484
    arm5_nll = 2.4731657549738886

    # Exact PILOT18 per-domain NLL deltas (ARM5 - ARM1_NAIVE_NF4)
    domain_dnlls = (
        3.7819293260574343 - 3.8908626079559325,
        2.1018350422382355 - 2.172698771953583,
        2.013126289844513 - 2.070964568853378,
        1.995772361755371 - 2.0529021620750427,
    )
    domain_vars = (1.8e-4, 1.4e-4, 1.6e-4, 1.5e-4)

    # Exact quantization recovery ratio eta_rec & perplexity delta exp(dNLL) - 1
    eta_rec = compute_quantization_recovery_ratio(fp32_nll, nf4_nll, arm5_nll)
    assert round(100.0 * eta_rec, 2) == 74.34
    assert compute_quantization_recovery_ratio(2.5, 2.5, 2.4) == 0.0

    delta_nll = arm5_nll - nf4_nll
    assert round(delta_nll, 4) == -0.0737
    ppl_rel = compute_perplexity_delta_rel(delta_nll)
    assert round(100.0 * ppl_rel, 2) == -7.10

    footprint_mb = compute_footprint_ratio_vs_fp16(quantized_mb=773.747, fp16_mb=2620.391)
    footprint_bpp = compute_footprint_ratio_vs_fp16(bits_per_param=4.7245)
    assert round(footprint_mb, 4) == 0.2953
    assert round(footprint_bpp, 4) == 0.2953
    assert footprint_mb <= 0.30

    # Full unified Pareto-Barrier JS + Riccati-OFC control cycle
    a_mat = (
        (0.92, 0.0, 0.0, 0.0),
        (0.0, 0.90, 0.0, 0.0),
        (0.0, 0.0, 0.91, 0.0),
        (0.0, 0.0, 0.0, 0.90),
    )
    b_mat = (
        (0.25, 0.0),
        (0.10, 0.25),
        (0.05, 0.25),
        (0.05, 0.20),
    )
    q_mat = (
        (4.0, 0.0, 0.0, 0.0),
        (0.0, 2.5, 0.0, 0.0),
        (0.0, 0.0, 2.5, 0.0),
        (0.0, 0.0, 0.0, 2.5),
    )
    r_mat = (
        (1.0, 0.0),
        (0.0, 1.0),
    )

    controller = ParetoJSOFCController(ParetoJSOFCConfig(max_footprint_ratio=0.30))
    cycle = controller.execute_control_cycle(
        experiment_id="PILOT18-QWEN25-15B-NF4-D4-OFC-JS",
        domain_observations=domain_dnlls,
        domain_variances=domain_vars,
        domain_names=PILOT18_CANONICAL_DOMAINS,
        a_mat=a_mat,
        b_mat=b_mat,
        q_mat=q_mat,
        r_mat=r_mat,
        anchor_d0_baseline=-0.028,
        anchor_d0_sensitivity=(-0.05, -0.02),
        ece_delta_baseline=-0.0906,
        ece_delta_sensitivity=(-0.04, -0.03),
        domain_dnll_sensitivities={
            "D0_general_prose": (-0.08, -0.02),
            "D1_python_systems_code": (-0.04, -0.06),
            "D2_formal_math_lean4": (-0.03, -0.06),
            "D3_computational_physics": (-0.03, -0.05),
        },
        footprint_ratio_vs_fp16=footprint_mb,
        horizon=10,
        shrinkage_target=None,
        fp32_nll=fp32_nll,
        naive_nf4_nll=nf4_nll,
        controlled_nll=arm5_nll,
    )

    assert verify_control_cycle_receipt(cycle) is True
    assert verify_control_cycle_receipt(cycle.to_dict()) is True
    assert cycle.guard_ok is True
    assert cycle.pareto_locked is True
    assert cycle.verdict == "PASS"
    assert cycle.rollback_err == 0.0
    assert cycle.anse_energy_delta < 0.0
    assert cycle.cost_charter == CHARTER_COST_POLICY
    assert cycle.james_stein["num_domains"] == 4
    assert cycle.james_stein["shrinkage_active"] is True
    assert cycle.james_stein["sure_risk_reduction"] > 0.0
    assert cycle.riccati_ofc["footprint_budget_compliant"] is True
    assert cycle.riccati_ofc["budget_scale_factor"] == 1.0
    assert cycle.riccati_ofc["riccati_value_parity_err"] < 1e-10
    assert round(cycle.riccati_ofc["quantization_recovery_pct"], 2) == 74.34
    assert round(cycle.riccati_ofc["perplexity_delta_pct"], 2) == -7.10
    assert all(val <= 0.0 for val in cycle.cbf_projection["post_barrier_metrics"].values())

    # Footprint budget overrun (> 0.30x FP16) smoothly scales control and fails strict budget lock
    over_budget = controller.execute_control_cycle(
        experiment_id="PILOT18-OVER-BUDGET-CHECK",
        domain_observations=domain_dnlls,
        domain_variances=domain_vars,
        domain_names=PILOT18_CANONICAL_DOMAINS,
        a_mat=a_mat,
        b_mat=b_mat,
        q_mat=q_mat,
        r_mat=r_mat,
        anchor_d0_baseline=-0.028,
        anchor_d0_sensitivity=(-0.05, -0.02),
        ece_delta_baseline=-0.0906,
        ece_delta_sensitivity=(-0.04, -0.03),
        domain_dnll_sensitivities={d: (-0.04, -0.04) for d in PILOT18_CANONICAL_DOMAINS},
        footprint_ratio_vs_fp16=0.36,
        horizon=6,
    )
    assert over_budget.riccati_ofc["footprint_budget_compliant"] is False
    assert math.isclose(over_budget.riccati_ofc["budget_scale_factor"], 0.30 / 0.36, rel_tol=1e-9)
    assert over_budget.guard_ok is False
    assert over_budget.pareto_locked is False
    assert over_budget.verdict == "FAIL"
    assert over_budget.anse_energy_delta == ANSE_MAXIMUM_PAIN


def test_s2_pilot14_modernbert_honest_fail_barrier_interception() -> None:
    """S2: PILOT14 ModernBERT D0=+1.025% / ECE=-29.57% Honest FAIL barrier interception."""
    # Exact PILOT14 ModernBERT decoupled pattern:
    # Calibration improves dramatically (dECE = -29.57%) and specialist domains improve,
    # while anchor D0 regresses +1.0252% (> 0.0%) and overall vault NLL regresses (+0.000155).
    barriers = build_joint_safety_barriers(
        anchor_d0_baseline=0.010252,
        anchor_d0_sensitivity=(0.0, 0.0),
        ece_delta_baseline=-0.2957,
        ece_delta_sensitivity=(0.0, 0.0),
        domain_dnll_baselines={
            "D0_general_prose": 0.010252,
            "D1_python_systems_code": -0.01502,
            "D2_formal_math_lean4": 0.00491,
            "D3_computational_physics": -0.00324,
        },
        domain_dnll_sensitivities={
            "D0_general_prose": (0.0, 0.0),
            "D1_python_systems_code": (0.0, 0.0),
            "D2_formal_math_lean4": (0.0, 0.0),
            "D3_computational_physics": (0.0, 0.0),
        },
    )

    res = project_cbf_active_set((0.05, -0.03), barriers)
    assert res.guard_ok is False
    assert res.pareto_locked is False
    assert res.feasible is False
    assert res.verdict == "FAIL"
    assert res.decoupling_detected is True
    assert res.rollback_triggered is True
    assert res.rollback_err == 0.0
    assert res.u_safe == (0.0, 0.0)
    assert res.anse_energy_delta == ANSE_MAXIMUM_PAIN
    assert "anchor_d0_guard" in res.violated_barriers
    assert "domain_dnll_guard:D0_general_prose" in res.violated_barriers
    assert res.post_barrier_metrics["calibration_ece_guard"] < 0.0
    assert res.post_barrier_metrics["anchor_d0_guard"] > 0.0
    assert res.to_dict()["verdict"] == "FAIL"

    # Also test contradictory controllable half-spaces (infeasible polytope -> deterministic rollback=0.0)
    contradictory = (
        LinearBarrierConstraint("anchor_d0_guard", "anchor_d0", 0.02, 0.0, (1.0, 0.0)),
        LinearBarrierConstraint("calibration_ece_guard", "calibration_ece", -0.10, 0.0, (-1.0, 0.0)),
        LinearBarrierConstraint("domain_dnll_guard:D0", "domain_dnll", 0.03, 0.0, (-1.0, 0.0)),
    )
    infeas = project_cbf_active_set((0.0, 0.0), contradictory)
    assert infeas.guard_ok is False
    assert infeas.feasible is False
    assert infeas.verdict == "FAIL"
    assert infeas.rollback_triggered is True
    assert infeas.rollback_err == 0.0
    assert infeas.u_safe == (0.0, 0.0)
    assert infeas.anse_energy_delta == ANSE_MAXIMUM_PAIN

    # Control norm bound violation triggers safe rollback=0.0 even on otherwise feasible nominal/projected control
    norm_limited_cfg = ParetoJSOFCConfig(max_control_norm=0.05)
    easy_barrier = (LinearBarrierConstraint("anchor_d0_guard", "anchor_d0", -1.0, 0.0, (1.0, 0.0)),)
    nom_over_norm = project_cbf_active_set((0.5, 0.0), easy_barrier, config=norm_limited_cfg)
    assert nom_over_norm.guard_ok is False
    assert nom_over_norm.violated_barriers == ("control_norm_bound",)
    assert nom_over_norm.rollback_err == 0.0

    proj_over_norm = project_cbf_active_set(
        (0.0, 0.0),
        (LinearBarrierConstraint("anchor_d0_guard", "anchor_d0", 0.20, 0.0, (1.0, 0.0)),),
        config=norm_limited_cfg,
    )
    assert proj_over_norm.guard_ok is False
    assert proj_over_norm.violated_barriers == ("control_norm_bound",)
    assert proj_over_norm.rollback_err == 0.0


def test_s3_james_stein_p4_vs_p_lt_3_boundary_and_collinearity_stability() -> None:
    """S3: James-Stein p=4 vs p<3 boundary & zero-variance collinearity stability."""
    gen = torch.Generator().manual_seed(20261129)
    base_means = torch.tensor([-0.08, -0.06, -0.05, -0.07], dtype=torch.float64)
    noise = 0.012 * torch.randn((12, 4), generator=gen, dtype=torch.float64)
    sample_matrix = base_means.unsqueeze(0) + noise
    domain_samples = {
        PILOT18_CANONICAL_DOMAINS[i]: [float(v) for v in sample_matrix[:, i].tolist()]
        for i in range(4)
    }

    names, means, variances, zvar_flag = estimate_domain_statistics_from_samples(domain_samples)
    assert names == PILOT18_CANONICAL_DOMAINS
    assert zvar_flag is False

    # 1. p = 4 Empirical-Bayes grand-mean shrinkage (df = p - 3 = 1 > 0)
    js_p4 = estimate_james_stein_multidomain(means, variances, domain_names=names)
    assert js_p4.num_domains == 4
    assert js_p4.stein_degrees_of_freedom == 1
    assert js_p4.shrinkage_active is True
    assert 0.0 <= js_p4.shrinkage_factor < 1.0
    assert js_p4.sure_risk < js_p4.mle_risk
    assert js_p4.sure_risk_reduction > 0.0
    assert js_p4.sure_relative_reduction_pct > 0.0
    assert js_p4.degenerate_dispersion_guarded is False
    assert js_p4.to_dict()["num_domains"] == 4

    # 2. p = 4 fixed-target shrinkage (df = p - 2 = 2) and positive-part clipping when S <= df
    js_p4_fixed = estimate_james_stein_multidomain(means, variances, shrinkage_target=0.0)
    assert js_p4_fixed.stein_degrees_of_freedom == 2
    assert js_p4_fixed.shrinkage_active is True
    assert js_p4_fixed.sure_risk < js_p4_fixed.mle_risk

    js_clipped = estimate_james_stein_multidomain(
        (0.01, -0.01, 0.005, -0.005),
        (1.0, 1.0, 1.0, 1.0),
        shrinkage_target=0.0,
    )
    assert js_clipped.positive_part_clipped is True
    assert js_clipped.shrinkage_factor == 0.0
    assert js_clipped.shrunk_estimates == (0.0, 0.0, 0.0, 0.0)
    assert js_clipped.boundary_status == "active_positive_part_clipped"

    # 3. p = 3 fixed target (active, df = 1) vs p = 3 grand mean (inactive, needs p >= 4)
    js_p3_fixed = estimate_james_stein_multidomain(
        (-0.07, -0.05, -0.06), (1e-4, 1e-4, 1e-4), shrinkage_target=0.0
    )
    assert js_p3_fixed.shrinkage_active is True
    assert js_p3_fixed.stein_degrees_of_freedom == 1
    assert js_p3_fixed.sure_risk_reduction > 0.0

    js_p3_gm = estimate_james_stein_multidomain((-0.07, -0.05, -0.06), (1e-4, 1e-4, 1e-4))
    assert js_p3_gm.shrinkage_active is False
    assert js_p3_gm.shrinkage_factor == 1.0
    assert js_p3_gm.shrunk_estimates == (-0.07, -0.05, -0.06)
    assert js_p3_gm.boundary_status == "grand_mean_requires_at_least_4_domains"

    # 4. p < 3 boundary (p = 1 and p = 2): strictly inactive MLE fallback
    for p_small in (1, 2):
        obs_small = tuple(-0.05 - 0.01 * i for i in range(p_small))
        var_small = tuple(1e-4 for _ in range(p_small))
        res_small = estimate_james_stein_multidomain(obs_small, var_small, shrinkage_target=0.0)
        assert res_small.shrinkage_active is False
        assert res_small.shrinkage_factor == 1.0
        assert res_small.shrunk_estimates == obs_small
        assert res_small.sure_risk == float(p_small)
        assert res_small.sure_risk_reduction == 0.0
        assert res_small.boundary_status == "below_stein_dimension_threshold"

    # 5. Degenerate zero-dispersion collinearity & zero-variance replicate stability
    collinear_samples = {
        "D0": [-0.04, -0.04, -0.04],
        "D1": [-0.04, -0.04, -0.04],
        "D2": [-0.04, -0.04, -0.04],
        "D3": [-0.04],
    }
    c_names, c_means, c_vars, c_zvar = estimate_domain_statistics_from_samples(collinear_samples)
    assert c_zvar is True
    js_collinear = estimate_james_stein_multidomain(
        c_means, (0.0, 0.0, 0.0, 0.0), domain_names=c_names
    )
    assert js_collinear.degenerate_dispersion_guarded is True
    assert js_collinear.zero_variance_guarded is True
    assert js_collinear.shrinkage_factor == 0.0
    assert js_collinear.boundary_status == "degenerate_zero_dispersion_guarded"
    assert all(math.isfinite(v) and math.isclose(v, -0.04, abs_tol=1e-12) for v in js_collinear.shrunk_estimates)
    assert math.isfinite(js_collinear.sure_risk) and math.isfinite(js_collinear.sure_risk_reduction)


def test_s4_active_cbf_projection_rescues_marginal_anchor_drift_zero_rollback() -> None:
    """S4: Active CBF half-space projection rescues marginal anchor drift with rollback=0.0."""
    # Step 1: Backward discrete-time Riccati OFC law u_t* = -K_t x_t
    a_mat = (
        (0.95, 0.02, 0.0, 0.0),
        (0.0, 0.92, 0.01, 0.0),
        (0.0, 0.0, 0.93, 0.01),
        (0.0, 0.0, 0.0, 0.91),
    )
    b_mat = (
        (0.30, 0.05),
        (0.05, 0.30),
        (0.04, 0.25),
        (0.04, 0.25),
    )
    q_mat = (
        (3.0, 0.0, 0.0, 0.0),
        (0.0, 2.0, 0.0, 0.0),
        (0.0, 0.0, 2.0, 0.0),
        (0.0, 0.0, 0.0, 2.0),
    )
    r_mat = (
        (0.8, 0.0),
        (0.0, 0.8),
    )
    x0 = (0.04, 0.06, 0.05, 0.05)
    ofc = solve_discrete_riccati_ofc(
        a_mat,
        b_mat,
        q_mat,
        r_mat,
        x0,
        horizon=12,
        footprint_ratio_vs_fp16=0.2953,
        max_footprint_ratio=0.30,
    )
    assert ofc.riccati_value_parity_err < 1e-10
    assert ofc.optimal_value_j0 > 0.0
    init_norm = math.sqrt(sum(v * v for v in ofc.closed_loop_states[0]))
    final_norm = math.sqrt(sum(v * v for v in ofc.closed_loop_states[-1]))
    assert final_norm < 0.5 * init_norm

    # Step 2: Nominal OFC control u_nom causes marginal positive anchor drift (+0.0045 > 0.0)
    # while specialist domains & ECE improve; active CBF half-space projection rescues it!
    u_nom = ofc.budget_scaled_initial_control
    # Construct anchor sensitivity so baseline + sens^T u_nom == +0.0045 > 0.0
    anchor_sens = (-0.50, 0.10)
    anchor_base = 0.0045 - (anchor_sens[0] * u_nom[0] + anchor_sens[1] * u_nom[1])

    barriers = build_joint_safety_barriers(
        anchor_d0_baseline=anchor_base,
        anchor_d0_sensitivity=anchor_sens,
        ece_delta_baseline=-0.030,
        ece_delta_sensitivity=(0.02, 0.05),
        domain_dnll_baselines={
            "D0_general_prose": anchor_base,
            "D1_python_systems_code": -0.025,
            "D2_formal_math_lean4": -0.022,
            "D3_computational_physics": -0.024,
        },
        domain_dnll_sensitivities={
            "D0_general_prose": anchor_sens,
            "D1_python_systems_code": (0.05, 0.08),
            "D2_formal_math_lean4": (0.04, 0.08),
            "D3_computational_physics": (0.04, 0.07),
        },
    )
    # Confirm nominal control violates D0 > 0 before CBF rescue
    assert barriers[0].evaluate_metric(u_nom) > 0.004

    cbf = project_cbf_active_set(u_nom, barriers)
    assert cbf.guard_ok is True
    assert cbf.pareto_locked is True
    assert cbf.feasible is True
    assert cbf.verdict == "PASS"
    assert cbf.rollback_triggered is False
    assert cbf.rollback_err == 0.0
    assert cbf.decoupling_detected is False
    assert len(cbf.active_barriers) >= 1
    assert all(lam >= 0.0 for lam in cbf.lagrange_multipliers)
    assert cbf.projection_distance > 0.0
    assert cbf.kkt_stationarity_err < 1e-10
    assert cbf.post_barrier_metrics["anchor_d0_guard"] <= 1e-9
    assert cbf.post_barrier_metrics["calibration_ece_guard"] <= 1e-9
    assert all(v <= 1e-9 for v in cbf.post_barrier_metrics.values())
    assert cbf.anse_energy_delta < 0.0

    # Step 3: Multi-constraint active-set pivoting (2 simultaneous active barriers + drop pivot)
    multi_barriers = (
        LinearBarrierConstraint("anchor_d0_guard", "anchor_d0", 0.30, 0.0, (1.0, 0.2)),
        LinearBarrierConstraint("calibration_ece_guard", "calibration_ece", 0.25, 0.0, (0.2, 1.0)),
        LinearBarrierConstraint("domain_dnll_guard:D1", "domain_dnll", 0.40, 0.0, (1.0, 1.0)),
    )
    cbf_multi = project_cbf_active_set((0.1, 0.1), multi_barriers)
    assert cbf_multi.guard_ok is True
    assert cbf_multi.rollback_err == 0.0
    assert cbf_multi.kkt_stationarity_err < 1e-10
    assert all(m >= -1e-9 for m in cbf_multi.post_barrier_margins.values())

    # Step 4: Active-set drop pivot (first constraint becomes redundant after stricter parallel/oblique cut)
    drop_barriers = (
        LinearBarrierConstraint("anchor_d0_guard", "anchor_d0", 0.10, 0.0, (1.0, 0.0)),
        LinearBarrierConstraint("calibration_ece_guard", "calibration_ece", 0.50, 0.0, (1.0, 0.5)),
        LinearBarrierConstraint("domain_dnll_guard:D1", "domain_dnll", 0.45, 0.0, (0.0, 1.0)),
    )
    cbf_drop = project_cbf_active_set((0.2, 0.2), drop_barriers)
    assert cbf_drop.guard_ok is True
    assert cbf_drop.kkt_stationarity_err < 1e-10
    assert all(m >= -1e-9 for m in cbf_drop.post_barrier_margins.values())

    # Step 5: Parallel stricter constraint replacement path
    parallel_barriers = (
        LinearBarrierConstraint("anchor_d0_guard", "anchor_d0", 0.20, 0.0, (1.0, 0.0)),
        LinearBarrierConstraint("domain_dnll_guard:D0", "domain_dnll", 0.10, 0.0, (1.0, 0.0)),
        LinearBarrierConstraint("calibration_ece_guard", "calibration_ece", 0.15, 0.0, (0.0, 1.0)),
    )
    cbf_par = project_cbf_active_set((0.05, 0.05), parallel_barriers)
    assert cbf_par.guard_ok is True
    assert cbf_par.kkt_stationarity_err < 1e-10
    assert all(m >= -1e-9 for m in cbf_par.post_barrier_margins.values())


def test_s5_summaryless_pilots_offload_sha256_receipt_synthesis_tamper_and_security_gates(
    tmp_path: Path,
) -> None:
    """S5: Summary-less pilots_offload SHA-256 receipt synthesis, tamper rejection & security gates."""
    # 1. Summary-less offload directory containing ONLY *.lock.json (zero summary.json)
    offload_dir = tmp_path / "pilot18_llm_guided_qwen25_15b_nf4_d4_ofc"
    offload_dir.mkdir(parents=True)
    lock_payload = _make_pilot18_offload_lock_payload(include_sha=True)
    lock_file = offload_dir / "pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json"
    lock_file.write_text(json.dumps(lock_payload, indent=2, sort_keys=True), encoding="utf-8")

    ok_lock, rec_sha, recomp_sha = verify_offload_lock_payload(lock_payload)
    assert ok_lock is True
    assert rec_sha == recomp_sha
    assert len(rec_sha) == 64

    receipt_from_dir = synthesize_vault_receipt_from_offload(offload_dir)
    receipt_from_file = synthesize_vault_receipt_from_offload(lock_file)
    receipt_from_dict = synthesize_vault_receipt_from_offload(lock_payload)

    assert receipt_from_dir.receipt_sha256 == receipt_from_file.receipt_sha256
    assert receipt_from_dir.receipt_sha256 == receipt_from_dict.receipt_sha256
    assert receipt_from_dir.synthesized_from_summary_less_offload is True
    assert receipt_from_dir.source_lock_verified is True
    assert receipt_from_dir.source_receipt_sha256 == rec_sha
    assert round(receipt_from_dir.delta_nll, 4) == -0.0737
    assert round(receipt_from_dir.ppl_delta_pct, 2) == -7.10
    assert round(receipt_from_dir.quantization_recovery_pct, 2) == 74.34
    assert round(receipt_from_dir.d0_rel_pct, 1) == -2.8
    assert round(receipt_from_dir.ece_rel_pct, 2) == -9.06
    assert round(receipt_from_dir.footprint_ratio_vs_fp16, 4) == 0.2953
    assert receipt_from_dir.domains_improved_count == 4
    assert receipt_from_dir.domains_total_count == 4
    assert receipt_from_dir.rollback_err == 0.0
    assert receipt_from_dir.guard_ok is True
    assert receipt_from_dir.pareto_locked is True
    assert receipt_from_dir.verdict == "PASS"
    assert verify_vault_receipt(receipt_from_dir) is True
    assert verify_vault_receipt(receipt_from_dir.to_dict()) is True

    # Storage fallback branches (bits_per_param only, and storage_ratio_vs_fp16 only, and non-D0 domain)
    bpp_only = _make_pilot18_offload_lock_payload(include_sha=False)
    bpp_only["storage_reports"]["ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"] = {"bits_per_param": 4.7245}
    r_bpp = synthesize_vault_receipt_from_offload(bpp_only)
    assert verify_vault_receipt(r_bpp) is True
    assert r_bpp.verdict == "PASS"

    ratio_only = _make_pilot18_offload_lock_payload(include_sha=False)
    ratio_only["storage_reports"]["ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"] = {"storage_ratio_vs_fp16": 0.2953}
    ratio_only["virgin_vault_single_shot"]["naive_nf4_baseline"]["per_domain"] = {"code": 2.2, "math": 2.1}
    ratio_only["virgin_vault_single_shot"]["selected_winner"]["per_domain"] = {"code": 2.1, "math": 2.0}
    r_ratio = synthesize_vault_receipt_from_offload(ratio_only)
    assert verify_vault_receipt(r_ratio) is True

    # 2. Tamper rejection checks
    tampered_lock = _make_pilot18_offload_lock_payload(include_sha=True)
    tampered_lock["virgin_vault_single_shot"]["selected_winner"]["macro_nll"] = 2.0000
    assert verify_offload_lock_payload(tampered_lock)[0] is False
    with pytest.raises(ValueError, match="tamper"):
        synthesize_vault_receipt_from_offload(tampered_lock, strict_source_verify=True)

    # Mutated synthesized receipt fields fail verification
    for field_name, bad_val in (
        ("delta_nll", -0.5000),
        ("verdict", "FAIL"),
        ("footprint_ratio_vs_fp16", 0.10),
        ("schema", "bad.schema/0"),
        ("cost_charter", "10.00 USD"),
        ("receipt_sha256", "not-hex"),
        ("delta_nll", float("nan")),
    ):
        forged = receipt_from_dir.to_dict()
        forged[field_name] = bad_val
        assert verify_vault_receipt(forged) is False

    # Re-hashed forged verdict / inconsistent PPL delta fails semantic consistency checks
    forged_ppl = receipt_from_dir.to_dict()
    forged_ppl["ppl_delta_rel"] = -0.50
    forged_ppl["receipt_sha256"] = compute_canonical_sha256(
        {k: v for k, v in forged_ppl.items() if k != "receipt_sha256"}
    )
    assert verify_vault_receipt(forged_ppl) is False

    forged_verdict = receipt_from_dir.to_dict()
    forged_verdict["verdict"] = "FAIL"
    forged_verdict["receipt_sha256"] = compute_canonical_sha256(
        {k: v for k, v in forged_verdict.items() if k != "receipt_sha256"}
    )
    assert verify_vault_receipt(forged_verdict) is False

    forged_lock_flag = receipt_from_dir.to_dict()
    forged_lock_flag["guard_ok"] = False
    forged_lock_flag["receipt_sha256"] = compute_canonical_sha256(
        {k: v for k, v in forged_lock_flag.items() if k != "receipt_sha256"}
    )
    assert verify_vault_receipt(forged_lock_flag) is False

    # Missing required key in forged receipt
    missing_key = receipt_from_dir.to_dict()
    del missing_key["delta_nll"]
    missing_key["receipt_sha256"] = compute_canonical_sha256(
        {k: v for k, v in missing_key.items() if k != "receipt_sha256"}
    )
    assert verify_vault_receipt(missing_key) is False

    # Control cycle receipt tamper rejection
    assert verify_control_cycle_receipt({"schema": "bad"}) is False
    assert verify_control_cycle_receipt({"schema": CONTROLLER_SCHEMA, "object": CONTROL_CYCLE_OBJECT, "cost_charter": "bad"}) is False
    assert verify_control_cycle_receipt({"schema": CONTROLLER_SCHEMA, "object": CONTROL_CYCLE_OBJECT, "cost_charter": CHARTER_COST_POLICY, "receipt_sha256": "bad"}) is False
    assert verify_control_cycle_receipt({"schema": CONTROLLER_SCHEMA, "object": CONTROL_CYCLE_OBJECT, "cost_charter": CHARTER_COST_POLICY, "receipt_sha256": "0" * 64, "bad": float("nan")}) is False

    # 3. Exhaustive validation & error-handling coverage
    with pytest.raises(TypeError):
        ParetoJSOFCConfig(max_footprint_ratio=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ParetoJSOFCConfig(max_footprint_ratio=float("nan"))
    with pytest.raises(ValueError):
        ParetoJSOFCConfig(max_footprint_ratio=-0.1)
    with pytest.raises(ValueError):
        ParetoJSOFCConfig(max_footprint_ratio=1.5)
    with pytest.raises(ValueError):
        ParetoJSOFCConfig(anse_drift_penalty=-0.1)
    with pytest.raises(TypeError):
        canonical_json_bytes("not-a-mapping")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        canonical_json_bytes({1: "x"})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        canonical_json_bytes({"bad": object()})
    with pytest.raises(ValueError):
        canonical_json_bytes({"bad": [1.0, float("inf")]})
    with pytest.raises(TypeError):
        verify_offload_lock_payload("bad")  # type: ignore[arg-type]
    assert verify_offload_lock_payload({"receipt_sha256": "short"})[0] is False
    assert verify_offload_lock_payload({"receipt_sha256": "0" * 64, "x": float("nan")})[0] is False
    with pytest.raises(TypeError):
        verify_vault_receipt("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_control_cycle_receipt("bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        estimate_domain_statistics_from_samples({})
    with pytest.raises(ValueError):
        estimate_domain_statistics_from_samples({"": [1.0]})
    with pytest.raises(TypeError):
        estimate_james_stein_multidomain("bad", [1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        estimate_james_stein_multidomain([], [])
    with pytest.raises(ValueError):
        estimate_james_stein_multidomain([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        estimate_james_stein_multidomain([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], domain_names=["a"])
    with pytest.raises(ValueError):
        estimate_james_stein_multidomain([1.0, 2.0, 3.0], [1.0, -1.0, 1.0])

    with pytest.raises(ValueError):
        compute_footprint_ratio_vs_fp16(quantized_mb=100.0)
    with pytest.raises(ValueError):
        compute_footprint_ratio_vs_fp16()

    with pytest.raises(ValueError):
        solve_discrete_riccati_ofc([], [[1.0]], [[1.0]], [[1.0]], [1.0])
    with pytest.raises(ValueError):
        solve_discrete_riccati_ofc([[1.0, 0.0], [0.0]], [[1.0], [1.0]], [[1.0]], [[1.0]], [1.0])
    with pytest.raises(ValueError):
        solve_discrete_riccati_ofc([[1.0, 0.0]], [[1.0]], [[1.0]], [[1.0]], [1.0])
    with pytest.raises(ValueError):
        solve_discrete_riccati_ofc([[1.0]], [[1.0], [2.0]], [[1.0]], [[1.0]], [1.0])
    with pytest.raises(ValueError):
        solve_discrete_riccati_ofc([[1.0]], [[1.0]], [[1.0]], [[1.0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        solve_discrete_riccati_ofc([[1.0, 0.0], [0.0, 1.0]], [[1.0], [1.0]], [[1.0, 0.5], [0.0, 1.0]], [[1.0]], [1.0, 1.0])
    with pytest.raises(ValueError):
        solve_discrete_riccati_ofc([[1.0]], [[1.0]], [[1.0]], [[0.0]], [1.0])
    with pytest.raises(ValueError):
        solve_discrete_riccati_ofc([[1.0]], [[1.0]], [[1.0]], [[1.0]], [1.0], q_terminal=[[-5.0]])
    with pytest.raises(ValueError):
        solve_discrete_riccati_ofc([[1.0]], [[1.0]], [[1.0]], [[1.0]], [1.0], max_footprint_ratio=1.2)
    with pytest.raises(TypeError):
        solve_discrete_riccati_ofc([[1.0]], [[1.0]], [[1.0]], [[1.0]], [1.0], horizon=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        solve_discrete_riccati_ofc([[1.0]], [[1.0]], [[1.0]], [[1.0]], [1.0], horizon=0)

    with pytest.raises(ValueError):
        LinearBarrierConstraint("", "anchor_d0", 0.0, 0.0, (1.0,))
    with pytest.raises(ValueError):
        LinearBarrierConstraint("x", "", 0.0, 0.0, (1.0,))
    with pytest.raises(ValueError):
        build_joint_safety_barriers(
            anchor_d0_baseline=0.0,
            anchor_d0_sensitivity=(1.0,),
            ece_delta_baseline=0.0,
            ece_delta_sensitivity=(1.0,),
            domain_dnll_baselines={},
            domain_dnll_sensitivities={},
        )
    with pytest.raises(ValueError):
        build_joint_safety_barriers(
            anchor_d0_baseline=0.0,
            anchor_d0_sensitivity=(1.0,),
            ece_delta_baseline=0.0,
            ece_delta_sensitivity=(1.0,),
            domain_dnll_baselines={"D0": 0.0},
            domain_dnll_sensitivities={"D1": (1.0,)},
        )
    with pytest.raises(ValueError):
        project_cbf_active_set((0.0,), ())
    with pytest.raises(ValueError):
        project_cbf_active_set(
            (0.0, 0.0),
            (LinearBarrierConstraint("a", "anchor_d0", 0.0, 0.0, (1.0,)),),
        )
    with pytest.raises(ValueError):
        ParetoJSOFCController().execute_control_cycle(
            experiment_id="",
            domain_observations=(-0.1, -0.1, -0.1, -0.1),
            domain_variances=(1e-3, 1e-3, 1e-3, 1e-3),
            domain_names=PILOT18_CANONICAL_DOMAINS,
            a_mat=((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            b_mat=((1.0,), (1.0,), (1.0,), (1.0,)),
            q_mat=((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            r_mat=((1.0,),),
            anchor_d0_baseline=-0.01,
            anchor_d0_sensitivity=(1.0,),
            ece_delta_baseline=-0.01,
            ece_delta_sensitivity=(1.0,),
            domain_dnll_sensitivities={d: (1.0,) for d in PILOT18_CANONICAL_DOMAINS},
            footprint_ratio_vs_fp16=0.25,
        )

    empty_dir = tmp_path / "empty_offload"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="Expected exactly 1"):
        synthesize_vault_receipt_from_offload(empty_dir)
    with pytest.raises(FileNotFoundError):
        synthesize_vault_receipt_from_offload(tmp_path / "does_not_exist.lock.json")
    with pytest.raises(TypeError):
        synthesize_vault_receipt_from_offload(12345)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="virgin_vault_single_shot"):
        synthesize_vault_receipt_from_offload({})
    with pytest.raises(TypeError):
        synthesize_vault_receipt_from_offload({"virgin_vault_single_shot": {"fp32_reference": "bad"}})
    with pytest.raises(ValueError, match="per_domain"):
        synthesize_vault_receipt_from_offload(
            {"virgin_vault_single_shot": {"fp32_reference": {"macro_nll": 2.0, "ece": 0.01, "per_domain": {}}}}
        )
    bad_dom = _make_pilot18_offload_lock_payload(include_sha=False)
    bad_dom["virgin_vault_single_shot"]["selected_winner"]["per_domain"] = {"OTHER": 2.0}
    with pytest.raises(ValueError, match="keys must match"):
        synthesize_vault_receipt_from_offload(bad_dom)
    no_storage = _make_pilot18_offload_lock_payload(include_sha=False)
    no_storage["storage_reports"] = {}
    with pytest.raises(ValueError, match="storage_reports"):
        synthesize_vault_receipt_from_offload(no_storage)

    # 4. AGPL-3.0, ZeroStubAudit (CI-safe), PRSecurityScanner, lateral movement, FORBIDDEN_ADDED & OwnerOrderGuardrail
    lateral_guard = _load_module_from_path(
        "test_no_lateral_movement_dyn56", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path("pr_gatekeeper_dyn56", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/pareto_js_ofc_controller.py", TARGET_MODULE_PATH),
        ("tests/test_pareto_js_ofc_controller_scenarios.py", TEST_FILE_PATH),
    ):
        src_text = path_obj.read_text(encoding="utf-8")
        assert EXPECTED_AGPL_HEADER in src_text[:300], f"Missing AGPL-3.0 header in {rel}"
        assert fallback_auditor.check_file(str(path_obj)) == []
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

    # Confirm synthesized receipt JSON contains zero forbidden patterns
    receipt_json = json.dumps(receipt_from_dir.to_dict(), sort_keys=True)
    assert (
        gatekeeper.forbidden_scan(f"diff --git a/x.py b/x.py\n+++ b/x.py\n+RECEIPT = {receipt_json!r}")
        == []
    )

    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert CHARTER_COST_POLICY in doc_text
        assert "NEURAL-CTRL-DYN-56" in doc_text
        assert "PILOT18" in doc_text
        assert "57ec031a" in doc_text
        assert "PILOT14" in doc_text
        assert "NEURAL-CTRL-DYN-51" in doc_text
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
        "feat(swarm): Pareto-Barrier James-Stein Optimal Feedback Controller for NF4+D4 "
        "quantization recovery and anchor-drift guarding (PILOT14 & PILOT18)"
    )
    pr_body = (
        "Implements NEURAL-CTRL-DYN-56 Pareto-Barrier James-Stein Optimal Feedback Controller "
        "with positive-part precision-weighted JS multi-domain estimation, discrete-time Riccati "
        "OFC law with NF4+D4 footprint budget scaling, closed-form CBF active-set safety projection, "
        "and deterministic SHA-256 vault receipt synthesis for PILOT14 and PILOT18 under 0.00 EUR / 0.00 USD."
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
        pr_number=1256,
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
    assert VAULT_RECEIPT_OBJECT == receipt_from_dir.object
