# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic CPU scenario tests for NEURAL-CTRL-DYN-59: Primal-Dual CBF & Bit-Budget Lyapunov Controller."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from hivemind.security.owner_order_guardrail import (
    RequestIntentCategory,
    classify_request_intent,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner
from hivemind.swarm.ofc_barrier_lyapunov_controller import (
    ANSE_MAXIMUM_PAIN,
    CHARTER_COST_POLICY,
    DEFAULT_B_MAX,
    DEFAULT_B_NF4,
    DEFAULT_MAX_COMPRESSION_RATIO,
    DEFAULT_RHO_TARGET,
    FP16_BIT_WIDTH,
    PILOT18_CANONICAL_DOMAINS,
    PILOT18_LOCK_FILENAME,
    STEP_CERTIFICATE_OBJECT,
    VAULT_ATTESTATION_OBJECT,
    ControllerConfig,
    DomainDynamicsModel,
    DomainTelemetry,
    OFCBarrierLyapunovController,
    StepCertificate,
    VaultLockState,
    attest_lock_only_vault,
    build_telemetry_from_lock_payload,
    canonical_json_bytes,
    compute_canonical_sha256,
    compute_cbf_values,
    compute_compression_ratio,
    compute_effective_bit_width,
    compute_lyapunov_value,
    compute_ofc_domain_bits,
    project_bit_budget_box,
    project_cbf_and_bit_safe_cone,
    propagate_telemetry,
    verify_step_certificate,
    verify_vault_lock_state,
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
TARGET_MODULE_PATH = REPO_ROOT / "src" / "hivemind" / "swarm" / "ofc_barrier_lyapunov_controller.py"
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


def _seeded_uniform(seed: int, count: int, low: float, high: float) -> tuple[float, ...]:
    """Deterministic CPU uniform draws via ``torch.Generator().manual_seed``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vals = torch.empty(count, dtype=torch.float64).uniform_(low, high, generator=gen)
    return tuple(float(v) for v in vals.tolist())


def _make_pilot18_lock_payload(*, include_sha: bool = True) -> dict[str, Any]:
    """Construct canonical PILOT18 Qwen2.5-1.5B ARM5 lock-only vault payload."""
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


def _make_pilot18_arm5_dynamics() -> tuple[DomainTelemetry, DomainDynamicsModel, float]:
    """Build exact PILOT18 ARM5 initial naive-NF4 state and 4-domain OFC dynamics."""
    payload = _make_pilot18_lock_payload()
    baseline = build_telemetry_from_lock_payload(payload, stage="naive_nf4_baseline", step_index=0)
    winner = build_telemetry_from_lock_payload(payload, stage="selected_winner", step_index=1)

    # At u* = (0.83882181...,)^4 -> b(u*) = 4.7245 bpp (0.29528125x FP16 exactly)
    # Calibrate diagonal B and G so u* reproduces PILOT18 ARM5 regime exactly.
    u_star = (-0.40 + math.sqrt(0.40**2 + 4.0 * 0.20 * (DEFAULT_B_MAX - DEFAULT_B_NF4))) / (2.0 * 0.20)
    b_diag = tuple((b_e - w_e) / u_star for b_e, w_e in zip(baseline.energy_residuals, winner.energy_residuals, strict=True))
    g_diag = tuple(w_d / u_star for w_d in winner.domain_drifts)

    b_mat = tuple(
        tuple(b_diag[r] if r == c else 0.0 for c in range(4))
        for r in range(4)
    )
    g_mat = tuple(
        tuple(g_diag[r] if r == c else 0.0 for c in range(4))
        for r in range(4)
    )
    ece_sens = tuple((-winner.delta_ece) / (4.0 * u_star) for _ in range(4))
    quant_gap = baseline.mean_energy_residual
    dynamics = DomainDynamicsModel(
        energy_gain_matrix=b_mat,
        drift_sensitivity_matrix=g_mat,
        ece_sensitivity=ece_sens,
        initial_quant_gap=quant_gap,
    )
    return baseline, dynamics, u_star


def test_s1_pilot18_arm5_4domain_locked_pass_and_lyapunov_certificate() -> None:
    """S1: PILOT18 ARM5 4/4-domain locked pass, CBF safe margin & strict Lyapunov decrease."""
    payload = _make_pilot18_lock_payload()
    baseline, dynamics, u_star = _make_pilot18_arm5_dynamics()
    winner_ref = build_telemetry_from_lock_payload(payload, stage="selected_winner", step_index=1)

    # Confirm exact PILOT18 ARM5 empirical values from telemetry bridge
    assert baseline.num_domains == 4
    assert baseline.d0_drift == 0.0
    assert winner_ref.all_domains_non_regressing is True
    assert round(winner_ref.mean_energy_residual - baseline.mean_energy_residual, 6) == -0.073691
    assert round(100.0 * math.expm1(winner_ref.mean_energy_residual - baseline.mean_energy_residual), 3) == -7.104
    assert round(100.0 * winner_ref.delta_ece, 2) == -9.06
    assert round(100.0 * winner_ref.d0_drift, 1) == -2.8
    assert round(winner_ref.rho_rec, 4) == 0.7434
    assert len(baseline.digest_sha256()) == 64

    # Check exact bit-width and compression ratio at u_star
    bpp_star = compute_effective_bit_width((u_star, u_star, u_star, u_star), ControllerConfig())
    assert bpp_star == pytest.approx(4.7245, abs=1e-12)
    assert compute_compression_ratio(bpp_star, FP16_BIT_WIDTH) == pytest.approx(0.29528125, abs=1e-12)
    assert compute_compression_ratio(bpp_star, FP16_BIT_WIDTH) <= DEFAULT_MAX_COMPRESSION_RATIO

    # Run Primal-Dual CBF & Lyapunov controller on PILOT18 ARM5 4-domain regime
    cfg = ControllerConfig(
        gamma_cbf=0.5,
        b_nf4=DEFAULT_B_NF4,
        b_max=DEFAULT_B_MAX,
        max_compression_ratio=DEFAULT_MAX_COMPRESSION_RATIO,
        rho_target=DEFAULT_RHO_TARGET,
        alpha_lyapunov=1e-3,
        rho_reg=1e-5,
    )
    assert cfg.max_effective_compression_ratio == pytest.approx(0.29528125, abs=1e-12)
    assert cfg.to_dict()["charter_cost"] == CHARTER_COST_POLICY

    controller = OFCBarrierLyapunovController(cfg)
    cert = controller.step(baseline, dynamics, experiment_id="PILOT18-ARM5-S1")

    assert cert.verdict == "PASS"
    assert cert.guard_ok is True
    assert cert.cbf_satisfied is True
    assert cert.bit_budget_ok is True
    assert cert.lyapunov_decrease_certified is True
    assert cert.rollback_triggered is False
    assert cert.rollback_max_err == 0.0
    assert cert.cost_charter == CHARTER_COST_POLICY
    assert cert.effective_bpp <= DEFAULT_B_MAX + 1e-9
    assert cert.compression_ratio <= 0.29528125 + 1e-9
    assert cert.compression_ratio <= DEFAULT_MAX_COMPRESSION_RATIO

    # Certify strict discrete Lyapunov decrease: V(x_{t+1}) - V(x_t) <= -alpha ||u - u_ref||_2^2 <= 0
    assert cert.lyapunov_after < cert.lyapunov_before
    assert cert.lyapunov_delta <= cert.lyapunov_upper_bound + 1e-12
    assert cert.lyapunov_upper_bound < 0.0
    assert cert.kkt_residual < 1e-7

    # Certify all 4 domains improved with D0 safe margin (h_0 > 0, D0 <= -2.8%)
    assert all(e_a < e_b for e_a, e_b in zip(cert.telemetry_after.energy_residuals, baseline.energy_residuals, strict=True))
    assert cert.telemetry_after.all_domains_non_regressing is True
    assert cert.h_after[0] > 0.0
    assert all(m >= -1e-9 for m in cert.cbf_margins)
    assert cert.anse_energy_delta < -0.070
    assert cert.telemetry_after.rho_rec >= 0.72
    assert cert.telemetry_after.delta_ece < -0.08
    assert verify_step_certificate(cert) is True
    assert verify_step_certificate(cert.to_dict()) is True
    assert controller.step_count == 1
    assert len(controller.history) == 1

    # Verify bitwise deterministic repeatability across an independent controller & reset()
    controller_dup = OFCBarrierLyapunovController(cfg)
    cert_dup = controller_dup.step(baseline, dynamics, experiment_id="PILOT18-ARM5-S1")
    assert cert_dup == cert
    assert cert_dup.receipt_sha256 == cert.receipt_sha256

    # Multi-step rollout with seeded CPU dynamics verifies monotone Lyapunov descent across horizon
    scales = _seeded_uniform(5901, 4, 0.045, 0.065)
    b_multi = tuple(tuple(scales[r] if r == c else 0.0 for c in range(4)) for r in range(4))
    g_multi = tuple(tuple(-0.015 if r == c else 0.0 for c in range(4)) for r in range(4))
    dyn_multi = DomainDynamicsModel(
        energy_gain_matrix=b_multi,
        drift_sensitivity_matrix=g_multi,
        ece_sensitivity=(0.03, 0.03, 0.03, 0.03),
        initial_quant_gap=baseline.mean_energy_residual,
    )
    controller.reset(initial_nu=0.0)
    assert controller.step_count == 0
    assert controller.history == ()
    horizon_certs = controller.run_horizon(baseline, dyn_multi, horizon=3, experiment_id="PILOT18-HORIZON-S1")
    assert len(horizon_certs) == 3
    for c_step in horizon_certs:
        assert c_step.guard_ok is True
        assert c_step.verdict == "PASS"
        assert c_step.lyapunov_decrease_certified is True
        assert c_step.lyapunov_delta <= c_step.lyapunov_upper_bound + 1e-12
        assert verify_step_certificate(c_step) is True
    assert horizon_certs[-1].lyapunov_after < horizon_certs[0].lyapunov_before


def test_s2_pilot14_d0_cbf_rejection_and_safe_cone_projection() -> None:
    """S2: PILOT14 D0 +1.025% fail-closed CBF rejection & feasible D0 > 0 safe half-space projection."""
    cfg = ControllerConfig(gamma_cbf=0.5, alpha_lyapunov=1e-3, rho_reg=1e-4)

    # Part A: Unrecoverable PILOT14 anchor regression (D0 = +1.025%, h_0 = -0.01025 < 0)
    pilot14_telemetry = DomainTelemetry(
        domain_names=PILOT18_CANONICAL_DOMAINS,
        energy_residuals=(0.085, 0.070, 0.060, 0.055),
        domain_drifts=(0.01025, -0.01502, -0.00100, -0.00324),
        delta_ece=-0.02957,
        rho_rec=0.35,
        step_index=0,
    )
    assert pilot14_telemetry.d0_drift == pytest.approx(0.01025)
    h_p14 = compute_cbf_values(pilot14_telemetry.domain_drifts, cfg.tau_limits)
    assert h_p14[0] == pytest.approx(-0.01025)

    # Positive cross-coupling on D0 prevents any u in [0, u_max]^4 from recovering D0 <= 0
    unrecoverable_dyn = DomainDynamicsModel(
        energy_gain_matrix=(
            (0.06, 0.0, 0.0, 0.0),
            (0.0, 0.06, 0.0, 0.0),
            (0.0, 0.0, 0.06, 0.0),
            (0.0, 0.0, 0.0, 0.06),
        ),
        drift_sensitivity_matrix=(
            (0.005, 0.015, 0.012, 0.010),
            (0.0, -0.02, 0.0, 0.0),
            (0.0, 0.0, -0.02, 0.0),
            (0.0, 0.0, 0.0, -0.02),
        ),
        ece_sensitivity=(0.02, 0.02, 0.02, 0.02),
        initial_quant_gap=0.09,
    )
    ctrl_p14 = OFCBarrierLyapunovController(cfg)
    cert_fail = ctrl_p14.step(pilot14_telemetry, unrecoverable_dyn, experiment_id="PILOT14-D0-REGRESSION-S2")

    assert cert_fail.guard_ok is False
    assert cert_fail.cbf_satisfied is False
    assert cert_fail.cbf_projected is True
    assert cert_fail.verdict == "FAIL"
    assert cert_fail.rollback_triggered is True
    assert cert_fail.rollback_max_err == 0.0
    assert cert_fail.anse_energy_delta == ANSE_MAXIMUM_PAIN
    assert cert_fail.u_applied == (0.0, 0.0, 0.0, 0.0)
    assert cert_fail.telemetry_after == pilot14_telemetry
    assert cert_fail.nu_after == cert_fail.nu_before == 0.0
    assert verify_step_certificate(cert_fail) is True

    # run_horizon stops immediately on first fail-closed rejection
    stopped = ctrl_p14.run_horizon(pilot14_telemetry, unrecoverable_dyn, horizon=4, experiment_id="PILOT14-STOP-S2")
    assert len(stopped) == 1
    assert stopped[0].guard_ok is False

    # Jointly infeasible half-spaces (individually box-feasible, contradictory jointly) -> Dykstra detects infeasibility
    _, _, _, joint_feasible, _ = project_cbf_and_bit_safe_cone(
        (0.5, 0.5, 0.5, 0.5),
        (
            (-1.0, 0.0, 0.0, 0.0),  # -u0 <= -0.9 => u0 >= 0.9
            (1.0, 0.0, 0.0, 0.0),   # u0 <= 0.2
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
        ),
        (-0.9, 0.2, 0.0, 0.0),
        cfg,
        max_iters=40,
    )
    assert joint_feasible is False

    # Part B: Feasible candidate update inducing D0 > 0 projected cleanly onto safe half-space
    safe_start = DomainTelemetry(
        domain_names=PILOT18_CANONICAL_DOMAINS,
        energy_residuals=(0.070, 0.095, 0.090, 0.085),
        domain_drifts=(-0.006, -0.004, -0.004, -0.004),
        delta_ece=0.010,
        rho_rec=0.30,
        step_index=0,
    )
    # Specialist gains u_1..u_3 induce strong positive D0 drift (G_{0,1..3} = +0.025)
    # so unconstrained primal optimum pushes D0 > 0, while projecting onto D0 safe cone preserves D0 <= 0.
    coupled_dyn = DomainDynamicsModel(
        energy_gain_matrix=(
            (0.07, 0.0, 0.0, 0.0),
            (0.0, 0.09, 0.0, 0.0),
            (0.0, 0.0, 0.09, 0.0),
            (0.0, 0.0, 0.0, 0.09),
        ),
        drift_sensitivity_matrix=(
            (-0.010, 0.025, 0.025, 0.025),
            (0.0, -0.015, 0.0, 0.0),
            (0.0, 0.0, -0.015, 0.0),
            (0.0, 0.0, 0.0, -0.015),
        ),
        ece_sensitivity=(0.02, 0.02, 0.02, 0.02),
        initial_quant_gap=0.10,
    )
    ctrl_proj = OFCBarrierLyapunovController(cfg)
    cert_proj = ctrl_proj.step(safe_start, coupled_dyn, experiment_id="CBF-HALFSPACE-PROJ-S2")

    # Confirm unconstrained u_proposed WOULD have violated D0 <= 0
    unconstrained_next = propagate_telemetry(safe_start, cert_proj.u_proposed, coupled_dyn)
    assert unconstrained_next.d0_drift > 0.0

    # Confirm CBF projection rescued the update onto safe half-space with h_k(x_{t+1}) >= (1 - gamma) h_k(x_t)
    assert cert_proj.cbf_projected is True
    assert cert_proj.cbf_satisfied is True
    assert cert_proj.guard_ok is True
    assert cert_proj.verdict == "PASS"
    assert cert_proj.telemetry_after.d0_drift <= 1e-9
    assert cert_proj.h_after[0] >= (1.0 - cfg.gamma_cbf) * cert_proj.h_before[0] - 1e-9
    assert all(m >= -1e-9 for m in cert_proj.cbf_margins)
    assert cert_proj.lyapunov_decrease_certified is True
    assert cert_proj.lyapunov_delta <= cert_proj.lyapunov_upper_bound + 1e-12
    assert cert_proj.kkt_residual < 1e-6
    assert verify_step_certificate(cert_proj) is True

    # Part C: Exogenous energy disturbance violating Lyapunov decrease triggers fail-closed rollback
    disturbed_dyn = DomainDynamicsModel(
        energy_gain_matrix=(
            (0.01, 0.0, 0.0, 0.0),
            (0.0, 0.01, 0.0, 0.0),
            (0.0, 0.0, 0.01, 0.0),
            (0.0, 0.0, 0.0, 0.01),
        ),
        drift_sensitivity_matrix=(
            (-0.01, 0.0, 0.0, 0.0),
            (0.0, -0.01, 0.0, 0.0),
            (0.0, 0.0, -0.01, 0.0),
            (0.0, 0.0, 0.0, -0.01),
        ),
        ece_sensitivity=(0.01, 0.01, 0.01, 0.01),
        initial_quant_gap=0.10,
        energy_disturbance=(0.50, 0.50, 0.50, 0.50),
    )
    cert_lyap_fail = OFCBarrierLyapunovController(cfg).step(
        safe_start, disturbed_dyn, experiment_id="LYAPUNOV-DISTURB-FAIL-S2"
    )
    assert cert_lyap_fail.guard_ok is False
    assert cert_lyap_fail.lyapunov_decrease_certified is False
    assert cert_lyap_fail.verdict == "FAIL"
    assert cert_lyap_fail.rollback_triggered is True
    assert cert_lyap_fail.anse_energy_delta == ANSE_MAXIMUM_PAIN
    assert verify_step_certificate(cert_lyap_fail) is True


def test_s3_bit_budget_dual_saturation_47245_bpp() -> None:
    """S3: Bit-budget dual saturation around 4.7245 bpp / 0.29528125 <= 0.30x FP16."""
    cfg = ControllerConfig(
        gamma_cbf=0.5,
        b_nf4=DEFAULT_B_NF4,
        ofc_bit_slope=0.40,
        ofc_bit_quad=0.20,
        b_max=DEFAULT_B_MAX,
        max_compression_ratio=DEFAULT_MAX_COMPRESSION_RATIO,
        eta_dual=0.5,
        alpha_lyapunov=1e-4,
        rho_reg=1e-4,
    )

    # Verify exact box + bit-budget KKT projection on slack vs overload vectors
    u_slack, lam_slack, proj_slack = project_bit_budget_box((0.2, 0.2, 0.2, 0.2), cfg)
    assert proj_slack is False
    assert lam_slack == 0.0
    assert u_slack == (0.2, 0.2, 0.2, 0.2)

    u_over, lam_over, proj_over = project_bit_budget_box((1.0, 1.0, 1.0, 1.0), cfg)
    assert proj_over is True
    assert lam_over > 0.0
    b_over = compute_effective_bit_width(u_over, cfg)
    assert b_over == pytest.approx(4.7245, abs=1e-11)
    assert compute_compression_ratio(b_over, FP16_BIT_WIDTH) == pytest.approx(0.29528125, abs=1e-11)
    assert compute_ofc_domain_bits(0.5, 0.40, 0.20) == pytest.approx(0.25, abs=1e-12)

    # High-pressure state driving unconstrained primal demand above 4.7245 bpp (using explicit recovery_sensitivity)
    high_demand_state = DomainTelemetry(
        domain_names=PILOT18_CANONICAL_DOMAINS,
        energy_residuals=(0.35, 0.32, 0.34, 0.30),
        domain_drifts=(-0.01, -0.01, -0.01, -0.01),
        delta_ece=0.05,
        rho_rec=0.10,
        step_index=0,
    )
    high_pressure_dyn = DomainDynamicsModel(
        energy_gain_matrix=(
            (0.15, 0.0, 0.0, 0.0),
            (0.0, 0.15, 0.0, 0.0),
            (0.0, 0.0, 0.15, 0.0),
            (0.0, 0.0, 0.0, 0.15),
        ),
        drift_sensitivity_matrix=(
            (-0.01, 0.0, 0.0, 0.0),
            (0.0, -0.01, 0.0, 0.0),
            (0.0, 0.0, -0.01, 0.0),
            (0.0, 0.0, 0.0, -0.01),
        ),
        ece_sensitivity=(0.04, 0.04, 0.04, 0.04),
        recovery_sensitivity=(0.18, 0.18, 0.18, 0.18),
    )

    ctrl = OFCBarrierLyapunovController(cfg, initial_nu=0.0)
    nu_trace: list[float] = [ctrl.nu]
    for step_idx in range(18):
        # Repeatedly probe high-pressure state to observe dual price saturation at 4.7245 bpp
        probe_state = DomainTelemetry(
            domain_names=PILOT18_CANONICAL_DOMAINS,
            energy_residuals=high_demand_state.energy_residuals,
            domain_drifts=high_demand_state.domain_drifts,
            delta_ece=high_demand_state.delta_ece,
            rho_rec=high_demand_state.rho_rec,
            step_index=step_idx,
        )
        cert = ctrl.step(probe_state, high_pressure_dyn, experiment_id="DUAL-SAT-OVERLOAD-S3")
        assert cert.guard_ok is True
        assert cert.bit_budget_ok is True
        assert cert.effective_bpp <= 4.7245 + 1e-9
        assert cert.compression_ratio <= 0.29528125 + 1e-9
        assert cert.compression_ratio <= 0.30
        assert cert.lyapunov_decrease_certified is True
        assert verify_step_certificate(cert) is True

        # Verify exact dual update formula nu_{t+1} = max(0, nu_t + eta_dual * (b(u_proposed) - b_max))
        b_prop = compute_effective_bit_width(cert.u_proposed, cfg)
        expected_nu = min(cfg.nu_max, max(0.0, cert.nu_before + cfg.eta_dual * (b_prop - cfg.b_max)))
        assert cert.nu_after == pytest.approx(expected_nu, abs=1e-12)
        nu_trace.append(cert.nu_after)

    # Dual multiplier strictly rises from 0 and stabilizes near equilibrium price
    assert nu_trace[1] > nu_trace[0] == 0.0
    assert nu_trace[-1] > 0.0
    assert abs(nu_trace[-1] - nu_trace[-2]) < abs(nu_trace[1] - nu_trace[0])

    # Phase 2: Slack regime (small energy residual) -> dual multiplier relaxes back down toward 0.0
    low_demand_state = DomainTelemetry(
        domain_names=PILOT18_CANONICAL_DOMAINS,
        energy_residuals=(0.015, 0.015, 0.015, 0.015),
        domain_drifts=(-0.02, -0.02, -0.02, -0.02),
        delta_ece=-0.05,
        rho_rec=0.80,
        step_index=20,
    )
    nu_peak = ctrl.nu
    for idx in range(10):
        c_slack = ctrl.step(
            DomainTelemetry(
                domain_names=PILOT18_CANONICAL_DOMAINS,
                energy_residuals=low_demand_state.energy_residuals,
                domain_drifts=low_demand_state.domain_drifts,
                delta_ece=low_demand_state.delta_ece,
                rho_rec=low_demand_state.rho_rec,
                step_index=20 + idx,
            ),
            high_pressure_dyn,
            experiment_id="DUAL-SAT-SLACK-S3",
        )
        assert c_slack.guard_ok is True
        assert c_slack.effective_bpp < 4.7245
    assert ctrl.nu < nu_peak
    assert ctrl.nu == 0.0


def test_s4_lock_only_vault_attestation_without_summary_or_archive(tmp_path: Path) -> None:
    """S4: Deterministic lock-only vault attestation with summary JSON & archive absent."""
    # Create an isolated lock-only directory (ZERO summary JSON, ZERO archive directory)
    lock_only_dir = tmp_path / "pilot18_lock_only_vault"
    lock_only_dir.mkdir()
    lock_path = lock_only_dir / PILOT18_LOCK_FILENAME
    payload = _make_pilot18_lock_payload(include_sha=True)
    lock_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    # Attest from directory, file path, and in-memory mapping
    state_dir = attest_lock_only_vault(lock_only_dir)
    state_file = attest_lock_only_vault(lock_path)
    state_map = attest_lock_only_vault(payload)

    assert state_dir == state_file == state_map
    assert state_dir.lock_filename == PILOT18_LOCK_FILENAME
    assert state_dir.summary_present is False
    assert state_dir.archive_present is False
    assert state_dir.verdict == "PASS"
    assert state_dir.guard_ok is True
    assert state_dir.bit_budget_ok is True
    assert state_dir.fallback_ready is True
    assert state_dir.rollback_max_err == 0.0
    assert state_dir.domains_improved == 4
    assert state_dir.domains_total == 4
    assert round(state_dir.delta_e, 6) == -0.073691
    assert round(state_dir.ppl_delta_pct, 3) == -7.104
    assert round(state_dir.ece_delta_pct, 2) == -9.06
    assert round(state_dir.d0_drift_pct, 1) == -2.8
    assert round(state_dir.rho_rec, 4) == 0.7434
    assert state_dir.bits_per_param == pytest.approx(4.7245)
    assert state_dir.compression_ratio == pytest.approx(0.29528125)
    assert state_dir.compression_ratio <= 0.30
    assert state_dir.cost_charter == CHARTER_COST_POLICY
    assert verify_vault_lock_state(state_dir) is True
    assert verify_vault_lock_state(state_dir.to_dict()) is True

    # Verify detection when optional summary / archive paths DO exist in a separate sandbox dir
    aux_dir = tmp_path / "with_aux"
    aux_dir.mkdir()
    aux_lock = aux_dir / PILOT18_LOCK_FILENAME
    aux_lock.write_text(json.dumps(payload), encoding="utf-8")
    aux_sum = aux_dir / "pilot18_summary.json"
    aux_sum.write_text("{}", encoding="utf-8")
    aux_arc = aux_dir / "archive"
    aux_arc.mkdir()
    (aux_arc / "marker.txt").write_text("ok", encoding="utf-8")
    state_aux = attest_lock_only_vault(aux_lock)
    assert state_aux.summary_present is True
    assert state_aux.archive_present is True
    state_aux_map = attest_lock_only_vault(payload, summary_path=aux_sum, archive_dir=aux_arc)
    assert state_aux_map.summary_present is True
    assert state_aux_map.archive_present is True

    # Honest FAIL Case 1: PILOT14-style D0 +1.025% anchor drift -> guard_ok=False, verdict="FAIL"
    p14_payload = _make_pilot18_lock_payload(include_sha=False)
    p14_payload["virgin_vault_single_shot"]["selected_winner"]["per_domain"]["D0_general_prose"] = (
        p14_payload["virgin_vault_single_shot"]["naive_nf4_baseline"]["per_domain"]["D0_general_prose"] * 1.01025
    )
    p14_payload["virgin_vault_single_shot"]["selected_winner"]["macro_nll"] = (
        p14_payload["virgin_vault_single_shot"]["naive_nf4_baseline"]["macro_nll"] + 0.000155
    )
    p14_payload["receipt_sha256"] = compute_canonical_sha256(p14_payload)
    p14_state = attest_lock_only_vault(p14_payload)
    assert p14_state.verdict == "FAIL"
    assert p14_state.guard_ok is False
    assert p14_state.fallback_ready is True
    assert round(p14_state.d0_drift_pct, 3) == 1.025
    assert verify_vault_lock_state(p14_state) is True

    # Honest FAIL Case 2: Bit-budget breach (5.12 bpp = 0.32x FP16 > 0.30x)
    over_bpp = _make_pilot18_lock_payload(include_sha=False)
    over_bpp["storage_reports"]["ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"] = {
        "bits_per_param": 5.12,
        "fp16_mb": 2620.0,
        "quantized_mb": 838.4,
        "storage_ratio_vs_fp16": 0.32,
    }
    over_bpp["receipt_sha256"] = compute_canonical_sha256(over_bpp)
    over_state = attest_lock_only_vault(over_bpp)
    assert over_state.bit_budget_ok is False
    assert over_state.guard_ok is False
    assert over_state.verdict == "FAIL"

    # Honest FAIL Case 3: Non-zero bitwise rollback error -> fallback_ready=False
    bad_rb = _make_pilot18_lock_payload(include_sha=False)
    bad_rb["virgin_vault_single_shot"]["exact_bitwise_rollback_max_err"] = 1e-5
    bad_rb["receipt_sha256"] = compute_canonical_sha256(bad_rb)
    rb_state = attest_lock_only_vault(bad_rb)
    assert rb_state.fallback_ready is False
    assert rb_state.guard_ok is False
    assert rb_state.verdict == "FAIL"

    # Tampered receipt_sha256 rejected fail-closed
    tampered_payload = _make_pilot18_lock_payload(include_sha=True)
    tampered_payload["virgin_vault_single_shot"]["selected_winner"]["macro_nll"] = 2.0
    with pytest.raises(ValueError, match="receipt_sha256 integrity check failed"):
        attest_lock_only_vault(tampered_payload)

    # Verify tamper detection on VaultLockState and StepCertificate dicts
    forged_vault = state_dir.to_dict()
    forged_vault["delta_e"] = -0.99
    assert verify_vault_lock_state(forged_vault) is False
    forged_vault["attestation_sha256"] = "not-a-sha"
    assert verify_vault_lock_state(forged_vault) is False

    for bad_patch in (
        {"schema": "bad/1"},
        {"cost_charter": "1.00 USD"},
        {"verdict": "FAIL"},
        {"fallback_ready": False},
        {"bit_budget_ok": False},
    ):
        mut = state_dir.to_dict()
        mut.update(bad_patch)
        mut["attestation_sha256"] = compute_canonical_sha256(mut)
        assert verify_vault_lock_state(mut) is False

    baseline, dynamics, _ = _make_pilot18_arm5_dynamics()
    good_cert = OFCBarrierLyapunovController().step(baseline, dynamics, experiment_id="CERT-VERIFY-S4")
    forged_cert = good_cert.to_dict()
    forged_cert["receipt_sha256"] = "bad"
    assert verify_step_certificate(forged_cert) is False
    forged_cert2 = good_cert.to_dict()
    forged_cert2["effective_bpp"] = 4.0
    assert verify_step_certificate(forged_cert2) is False
    for bad_c_patch in (
        {"schema": "wrong/1"},
        {"cost_charter": "5.00 EUR"},
        {"verdict": "FAIL"},
        {"bit_budget_ok": False},
        {"lyapunov_delta": 0.5},
        {"guard_ok": False, "verdict": "FAIL", "rollback_triggered": False},
    ):
        mut_c = good_cert.to_dict()
        mut_c.update(bad_c_patch)
        mut_c["receipt_sha256"] = compute_canonical_sha256(mut_c)
        assert verify_step_certificate(mut_c) is False


def test_s5_degenerate_nan_bounds_rejection_and_security_compliance_gates(tmp_path: Path) -> None:
    """S5: Degenerate/NaN/out-of-bounds validation + stdlib/security/stub/OwnerOrderGuardrail gates."""
    # 1. DomainTelemetry & canonical helper validation
    with pytest.raises(TypeError):
        canonical_json_bytes(["not-a-mapping"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_canonical_sha256("not-a-mapping")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        DomainTelemetry("D0", (0.1,), (0.0,), 0.0, 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DomainTelemetry((), (0.1,), (0.0,), 0.0, 0.5)
    with pytest.raises(ValueError):
        DomainTelemetry(("D0", "D0"), (0.1, 0.2), (0.0, 0.0), 0.0, 0.5)
    with pytest.raises(ValueError):
        DomainTelemetry(("D0", " "), (0.1, 0.2), (0.0, 0.0), 0.0, 0.5)
    with pytest.raises(ValueError):
        DomainTelemetry(("D0",), (float("nan"),), (0.0,), 0.0, 0.5)
    with pytest.raises(ValueError):
        DomainTelemetry(("D0",), (0.1,), (float("inf"),), 0.0, 0.5)
    with pytest.raises(TypeError):
        DomainTelemetry(("D0",), (True,), (0.0,), 0.0, 0.5)
    with pytest.raises(TypeError):
        DomainTelemetry(("D0",), "bad", (0.0,), 0.0, 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DomainTelemetry(("D0",), (), (0.0,), 0.0, 0.5)
    with pytest.raises(ValueError):
        DomainTelemetry(("D0", "D1"), (0.1,), (0.0, 0.0), 0.0, 0.5)
    with pytest.raises(TypeError):
        DomainTelemetry(("D0",), (0.1,), (0.0,), 0.0, 0.5, step_index=True)
    with pytest.raises(ValueError):
        DomainTelemetry(("D0",), (0.1,), (0.0,), 0.0, 0.5, step_index=-1)

    # 2. ControllerConfig strict parameter bounds
    with pytest.raises(ValueError):
        ControllerConfig(num_domains=0)
    with pytest.raises(ValueError):
        ControllerConfig(num_domains=2, domain_names=("D0",))
    with pytest.raises(ValueError):
        ControllerConfig(domain_weights=(0.0, 0.5, 0.25, 0.25))
    with pytest.raises(ValueError):
        ControllerConfig(domain_weights=(0.5, 0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        ControllerConfig(tau_limits=(0.01, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        ControllerConfig(tau_limits=(0.0, -0.01, 0.0, 0.0))
    with pytest.raises(ValueError):
        ControllerConfig(gamma_cbf=0.0)
    with pytest.raises(ValueError):
        ControllerConfig(gamma_cbf=1.5)
    with pytest.raises(ValueError):
        ControllerConfig(u_ref=(-0.1, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        ControllerConfig(u_ref=(2.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        ControllerConfig(rho_target=1.2)
    with pytest.raises(ValueError):
        ControllerConfig(b_nf4=4.8, b_max=4.7245)
    with pytest.raises(ValueError):
        ControllerConfig(max_compression_ratio=1.5)
    with pytest.raises(ValueError):
        ControllerConfig(b_max=5.0, max_compression_ratio=0.30)
    with pytest.raises(ValueError):
        ControllerConfig(charter_cost="10.00 USD")
    with pytest.raises(ValueError):
        ControllerConfig(lambda_ece=-1.0)
    with pytest.raises(ValueError):
        ControllerConfig(eta_primal=1.5)

    # 3. DomainDynamicsModel, VaultLockState, StepCertificate, helper & controller validation
    with pytest.raises(ValueError):
        DomainDynamicsModel(energy_gain_matrix=(), drift_sensitivity_matrix=(), ece_sensitivity=())
    with pytest.raises(ValueError):
        DomainDynamicsModel(
            energy_gain_matrix=((1.0,),),
            drift_sensitivity_matrix=((1.0, 0.0), (0.0, 1.0)),
            ece_sensitivity=(0.1,),
            initial_quant_gap=0.1,
        )
    with pytest.raises(ValueError):
        DomainDynamicsModel(
            energy_gain_matrix=((1.0,),),
            drift_sensitivity_matrix=((1.0,),),
            ece_sensitivity=(0.1,),
        )

    valid_state = attest_lock_only_vault(_make_pilot18_lock_payload())
    v_kw = valid_state.to_dict()
    v_kw["domain_names"] = tuple(v_kw["domain_names"])
    for bad_field, bad_val, exc in (
        ("schema", "bad", ValueError),
        ("attestation_object", "bad", ValueError),
        ("compression_ratio", 1.5, ValueError),
        ("compression_ratio", 0.10, ValueError),
        ("domains_total", 2, ValueError),
        ("domains_improved", 5, ValueError),
        ("fallback_ready", "yes", TypeError),
        ("verdict", "MAYBE", ValueError),
        ("source_lock_sha256", "xyz", ValueError),
        ("cost_charter", "paid", ValueError),
    ):
        kw = dict(v_kw)
        kw[bad_field] = bad_val
        with pytest.raises(exc):
            VaultLockState(**kw)

    baseline, dynamics, _ = _make_pilot18_arm5_dynamics()
    valid_cert = OFCBarrierLyapunovController().step(baseline, dynamics, experiment_id="S5-CERT")
    c_kw = {f: getattr(valid_cert, f) for f in valid_cert.__dataclass_fields__}
    for bad_field, bad_val, exc in (
        ("schema", "bad", ValueError),
        ("certificate_object", "bad", ValueError),
        ("telemetry_after", "bad", TypeError),
        ("compression_ratio", 1.5, ValueError),
        ("verdict", "UNKNOWN", ValueError),
        ("lyapunov_upper_bound", 0.5, ValueError),
        ("cost_charter", "paid", ValueError),
    ):
        kw = dict(c_kw)
        kw[bad_field] = bad_val
        with pytest.raises(exc):
            StepCertificate(**kw)

    cfg = ControllerConfig()
    with pytest.raises(ValueError):
        compute_effective_bit_width((-0.5, 0.0, 0.0, 0.0), cfg)
    with pytest.raises(ValueError):
        compute_lyapunov_value(DomainTelemetry(("D0",), (0.1,), (0.0,), 0.0, 0.5), cfg)
    with pytest.raises(ValueError):
        propagate_telemetry(DomainTelemetry(("D0",), (0.1,), (0.0,), 0.0, 0.5), (0.1,), dynamics)

    with pytest.raises(TypeError):
        OFCBarrierLyapunovController(config="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        OFCBarrierLyapunovController(cfg, initial_nu=cfg.nu_max + 1.0)
    ctrl_val = OFCBarrierLyapunovController(cfg)
    with pytest.raises(ValueError):
        ctrl_val.reset(initial_nu=cfg.nu_max + 1.0)
    with pytest.raises(TypeError):
        ctrl_val.step("bad", dynamics, experiment_id="x")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ctrl_val.step(baseline, "bad", experiment_id="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ctrl_val.step(DomainTelemetry(("D0",), (0.1,), (0.0,), 0.0, 0.5), dynamics, experiment_id="x")
    with pytest.raises(ValueError):
        ctrl_val.step(
            baseline,
            DomainDynamicsModel(((1.0,),), ((1.0,),), (0.1,), initial_quant_gap=0.1),
            experiment_id="x",
        )
    with pytest.raises(TypeError):
        verify_step_certificate(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_vault_lock_state(123)  # type: ignore[arg-type]

    # 4. Lock loader & telemetry builder error branches
    with pytest.raises(TypeError):
        attest_lock_only_vault(_make_pilot18_lock_payload(), config="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        attest_lock_only_vault(12345)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        attest_lock_only_vault(tmp_path / "missing.lock.json")
    empty_dir = tmp_path / "empty_lock_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="Expected exactly 1"):
        attest_lock_only_vault(empty_dir)
    bad_json_list = tmp_path / "list.lock.json"
    bad_json_list.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON root must be an object"):
        attest_lock_only_vault(bad_json_list)

    with pytest.raises(TypeError):
        build_telemetry_from_lock_payload("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_telemetry_from_lock_payload(_make_pilot18_lock_payload(), stage="unknown")
    with pytest.raises(ValueError):
        build_telemetry_from_lock_payload({})
    no_prereg = _make_pilot18_lock_payload(include_sha=False)
    del no_prereg["preregistration"]
    t_fallback = build_telemetry_from_lock_payload(no_prereg, stage="selected_winner")
    assert t_fallback.num_domains == 4
    with pytest.raises(ValueError, match="preregistration"):
        attest_lock_only_vault(no_prereg)

    bad_dom_keys = _make_pilot18_lock_payload(include_sha=False)
    bad_dom_keys["virgin_vault_single_shot"]["selected_winner"]["per_domain"] = {"OTHER": 2.0}
    with pytest.raises(ValueError, match="keys must match"):
        build_telemetry_from_lock_payload(bad_dom_keys)
    with pytest.raises(ValueError, match="keys must match"):
        attest_lock_only_vault(bad_dom_keys)

    bad_storage = _make_pilot18_lock_payload(include_sha=False)
    bad_storage["storage_reports"] = {}
    with pytest.raises(ValueError, match="storage_reports"):
        attest_lock_only_vault(bad_storage)
    bad_storage2 = _make_pilot18_lock_payload(include_sha=False)
    bad_storage2["storage_reports"]["ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"] = "bad"
    with pytest.raises(ValueError, match="must be a mapping"):
        attest_lock_only_vault(bad_storage2)
    bad_mb = _make_pilot18_lock_payload(include_sha=False)
    bad_mb["storage_reports"]["ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"]["quantized_mb"] = 100.0
    with pytest.raises(ValueError, match="quantized_mb / fp16_mb"):
        attest_lock_only_vault(bad_mb)
    bad_ratio_rep = _make_pilot18_lock_payload(include_sha=False)
    bad_ratio_rep["storage_reports"]["ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"]["storage_ratio_vs_fp16"] = 0.50
    with pytest.raises(ValueError, match="storage_ratio_vs_fp16"):
        attest_lock_only_vault(bad_ratio_rep)
    no_vv = _make_pilot18_lock_payload(include_sha=False)
    del no_vv["virgin_vault_single_shot"]
    with pytest.raises(ValueError, match="virgin_vault_single_shot"):
        attest_lock_only_vault(no_vv)
    bad_block = _make_pilot18_lock_payload(include_sha=False)
    bad_block["virgin_vault_single_shot"]["fp32_reference"] = "bad"
    with pytest.raises(ValueError, match="must be a mapping"):
        attest_lock_only_vault(bad_block)
    empty_dom = _make_pilot18_lock_payload(include_sha=False)
    empty_dom["virgin_vault_single_shot"]["fp32_reference"]["per_domain"] = {}
    with pytest.raises(ValueError, match="non-empty mapping"):
        attest_lock_only_vault(empty_dom)

    # 5. Cleanroom stdlib-only AST audit, AGPL-3.0, ZeroStubAudit, PRSecurityScanner,
    #    lateral movement, FORBIDDEN_ADDED, and OwnerOrderGuardrail compliance gates
    target_src = TARGET_MODULE_PATH.read_text(encoding="utf-8")
    target_tree = ast.parse(target_src)
    allowed_stdlib = set(sys.stdlib_module_names) | {"__future__"}
    forbidden_stdlib = {"subprocess", "socket", "urllib", "http", "pickle", "marshal", "os", "pty"}
    for node in ast.walk(target_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in allowed_stdlib and root not in forbidden_stdlib, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root in allowed_stdlib and root not in forbidden_stdlib, f"Disallowed import: {node.module}"

    lateral_guard = _load_module_from_path(
        "test_no_lateral_movement_dyn59", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path("pr_gatekeeper_dyn59", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/ofc_barrier_lyapunov_controller.py", TARGET_MODULE_PATH),
        ("tests/test_ofc_barrier_lyapunov_controller_scenarios.py", TEST_FILE_PATH),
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

    # Confirm serialized StepCertificate and VaultLockState contain zero forbidden patterns
    for label, payload_json in (
        ("CERT", json.dumps(valid_cert.to_dict(), sort_keys=True)),
        ("VAULT", json.dumps(valid_state.to_dict(), sort_keys=True)),
    ):
        assert (
            gatekeeper.forbidden_scan(f"diff --git a/x.py b/x.py\n+++ b/x.py\n+{label} = {payload_json!r}") == []
        )

    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert CHARTER_COST_POLICY in doc_text
        assert "61" in doc_text
        assert "NEURAL-CTRL-DYN-59" in doc_text
        assert "NEURAL-CTRL-DYN-57" in doc_text
        assert "NEURAL-CTRL-DYN-56" in doc_text
        assert "NEURAL-CTRL-DYN-53" in doc_text
        assert "NEURAL-CTRL-DYN-51" in doc_text
        assert "PILOT18" in doc_text
        assert "4.7245" in doc_text
        assert "0.2953" in doc_text
        assert "PILOT14" in doc_text
        assert "+1.025%" in doc_text
        assert PILOT18_LOCK_FILENAME in doc_text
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
        "feat(swarm): Primal-Dual Control Barrier and Bit-Budget Lyapunov Gain Controller "
        "for NF4+OFC Multi-Domain Vaults (PILOT14 & PILOT18)"
    )
    pr_body = (
        "Implements NEURAL-CTRL-DYN-59 cleanroom stdlib-only Primal-Dual Control Barrier "
        "Function and Bit-Budget Lyapunov Gain Controller for NF4+OFC multi-domain vaults "
        "with lock-only vault attestation for PILOT14 and PILOT18 under 0.00 EUR / 0.00 USD."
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
        pr_number=1259,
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
    assert STEP_CERTIFICATE_OBJECT == valid_cert.certificate_object
    assert VAULT_ATTESTATION_OBJECT == valid_state.attestation_object
