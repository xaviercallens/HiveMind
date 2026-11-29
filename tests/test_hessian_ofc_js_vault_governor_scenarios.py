# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic CPU 5-scenario tests for NEURAL-CTRL-DYN-60: Rank-4 Hessian OFC JS Vault Governor."""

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
from hivemind.swarm.hessian_ofc_js_vault_governor import (
    ANSE_MAXIMUM_PAIN,
    CHARTER_COST_POLICY,
    GOVERNOR_SCHEMA,
    GOVERNOR_STEP_OBJECT,
    MAX_JS_NATS,
    PILOT18_CANONICAL_DOMAINS,
    PILOT18_LOCK_FILENAME,
    PILOT18_WINNER_ARM,
    RECONCILED_SUMMARY_OBJECT,
    HessianOFCJSVaultGovernor,
    MultiDomainOFCGuard,
    RankDHessianOFCController,
    VaultReconciliationReceipt,
    apply_js_trust_region_norm,
    canonical_json_bytes,
    compute_canonical_sha256,
    compute_ece,
    compute_quantization_gap_recovery,
    js_divergence_nats,
    reconcile_pilot_vault_lock,
    stable_softmax,
    verify_reconciled_vault_receipt,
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
TARGET_MODULE_PATH = REPO_ROOT / "src" / "hivemind" / "swarm" / "hessian_ofc_js_vault_governor.py"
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


def _rand_np(seed: int, *shape: int) -> np.ndarray:
    """Deterministic CPU uniform [0, 1) draws via ``torch.Generator().manual_seed``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.rand(*shape, generator=gen, dtype=torch.float64).numpy()


def _make_pilot18_lock_payload(*, include_sha: bool = True, verdict: str | None = None) -> dict[str, Any]:
    """Construct exact PILOT18 Qwen2.5-1.5B ARM5 lock-only offload vault payload."""
    payload: dict[str, Any] = {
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
    if verdict is not None:
        payload["verdict"] = verdict
    if include_sha:
        payload["receipt_sha256"] = compute_canonical_sha256(payload)
    return payload


def _make_pilot14_honest_fail_payload(*, verdict: str | None = "FAIL") -> dict[str, Any]:
    """Construct PILOT14-class honest-fail payload with d0 = +1.03% single-domain regression."""
    fp32_dom = {
        "D0_general_prose": 2.1000,
        "D1_python_systems_code": 1.8500,
        "D2_formal_math_lean4": 1.9200,
        "D3_computational_physics": 1.8800,
    }
    base_dom = {
        "D0_general_prose": 2.1500,
        "D1_python_systems_code": 1.9000,
        "D2_formal_math_lean4": 1.9600,
        "D3_computational_physics": 1.9300,
    }
    cand_dom = {
        "D0_general_prose": 2.1500 * 1.0103,  # +1.03% single-domain regression
        "D1_python_systems_code": 1.9000 * (1.0 - 0.01502),
        "D2_formal_math_lean4": 1.9600 * (1.0 - 0.0010),
        "D3_computational_physics": 1.9300 * (1.0 - 0.00324),
    }
    payload: dict[str, Any] = {
        "schema": "hivemind.pilot14_locked_vault/1",
        "preregistration": {
            "experiment_id": "PILOT14-MODERNBERT-BASE-MLM-WSP",
            "model_id": "answerdotai/ModernBERT-base",
            "domains": list(PILOT18_CANONICAL_DOMAINS),
        },
        "selected_winner": "WSP_Unreg_FullDOF_FisherHeadNorm_MB",
        "virgin_vault_single_shot": {
            "exact_bitwise_rollback_max_err": 0.0,
            "fp32_reference": {
                "ece": 0.050411,
                "macro_nll": sum(fp32_dom.values()) / 4.0,
                "per_domain": fp32_dom,
            },
            "naive_nf4_baseline": {
                "ece": 0.050411,
                "macro_nll": sum(base_dom.values()) / 4.0,
                "per_domain": base_dom,
            },
            "selected_winner": {
                "ece": 0.035503,
                "macro_nll": sum(cand_dom.values()) / 4.0,
                "per_domain": cand_dom,
            },
        },
    }
    if verdict is not None:
        payload["verdict"] = verdict
    payload["receipt_sha256"] = compute_canonical_sha256(payload)
    return payload


# ---------------------------------------------------------------------------
# S1: PILOT18 ARM5 Exact Metric & 74.34% Quantization Gap Recovery (4/4 Domains)
# ---------------------------------------------------------------------------


def test_s1_pilot18_arm5_exact_metrics_and_quantization_gap_recovery() -> None:
    """S1: Reproduce PILOT18 ARM5_NF4_D4_HESSIAN_OFC_JS_NORM metrics across 4/4 domains with rollback=0.0."""
    lock = _make_pilot18_lock_payload()
    vv = lock["virgin_vault_single_shot"]
    fp32_macro = vv["fp32_reference"]["macro_nll"]
    base_dom = vv["naive_nf4_baseline"]["per_domain"]
    cand_dom = vv["selected_winner"]["per_domain"]
    base_ece = vv["naive_nf4_baseline"]["ece"]
    cand_ece = vv["selected_winner"]["ece"]

    guard = MultiDomainOFCGuard(num_domains=4, max_domain_regression_pct=0.0, delta_min=0.05)
    raw_gain = np.array([-0.12, -0.09, -0.08, -0.07], dtype=np.float64)
    verdict = guard.evaluate(
        base_dom,
        cand_dom,
        baseline_ece=base_ece,
        candidate_ece=cand_ece,
        fp32_macro_nll=fp32_macro,
        candidate_gain=raw_gain,
    )

    assert verdict.guard_ok is True
    assert verdict.verdict == "PASS"
    assert verdict.rollback_triggered is False
    assert verdict.rollback_fraction == 0.0
    assert verdict.anse_penalty_energy == 0.0
    assert verdict.domains_improved == 4
    assert verdict.domains_strictly_improved == 4
    assert verdict.regressed_domains == ()
    assert verdict.failure_reasons == ()
    assert np.allclose(verdict.effective_gain, raw_gain)

    # Exact PILOT18 ARM5 empirical reproductions
    assert round(verdict.delta_nll, 4) == -0.0737
    assert round(verdict.ppl_nf4, 2) == 12.77
    assert round(verdict.ppl_ctrl, 2) == 11.86
    assert round(verdict.ppl_fp32 or 0.0, 2) == 11.56
    assert round(verdict.ppl_reduction_pct, 2) == -7.10
    assert round(verdict.ece_delta_pct, 2) == -9.06
    assert round(verdict.nll_recovery_ratio * 100.0, 2) == 74.34

    # Verify explicit PPL gap recovery ratio formula rho_rec = (ppl_nf4 - ppl_ctrl) / max(ppl_nf4 - ppl_fp32, eps)
    expected_rho = (verdict.ppl_nf4 - verdict.ppl_ctrl) / (verdict.ppl_nf4 - (verdict.ppl_fp32 or 1.0))
    assert math.isclose(verdict.rho_rec, expected_rho, rel_tol=1e-12, abs_tol=1e-12)
    assert verdict.rho_rec >= 0.7434
    direct_rho = compute_quantization_gap_recovery(12.77, 11.86, 11.56)
    assert math.isclose(direct_rho, (12.77 - 11.86) / (12.77 - 11.56), rel_tol=1e-12)

    # Verify weighted domain evaluation and no-FP32 branch
    custom_weights = {
        "D0_general_prose": 0.40,
        "D1_python_systems_code": 0.20,
        "D2_formal_math_lean4": 0.20,
        "D3_computational_physics": 0.20,
    }
    verdict_weighted = guard.evaluate(
        base_dom,
        cand_dom,
        baseline_ece=base_ece,
        candidate_ece=cand_ece,
        domain_weights=custom_weights,
    )
    assert verdict_weighted.guard_ok is True
    assert verdict_weighted.ppl_fp32 is None
    assert verdict_weighted.rho_rec == 0.0
    assert verdict_weighted.nll_recovery_ratio == 0.0
    assert verdict_weighted.effective_gain == ()

    # Integrated HessianOFCJSVaultGovernor end-to-end step on PILOT18 regime
    factors = _randn_np(6001, 4, 4)
    hessian = factors.T @ factors + 0.25 * np.eye(4)
    x_t = np.array([0.1155, 0.0896, 0.1213, 0.0702], dtype=np.float64)
    logits_base = _randn_np(6002, 16)
    delta_logits = 0.02 * _randn_np(6003, 16)

    governor = HessianOFCJSVaultGovernor(tau_js=0.10)
    report1 = governor.govern_step(
        x_t=x_t,
        hessian=hessian,
        logits_base=logits_base,
        delta_logits=delta_logits,
        baseline_domain_nll=base_dom,
        candidate_domain_nll=cand_dom,
        baseline_ece=base_ece,
        candidate_ece=cand_ece,
        fp32_macro_nll=fp32_macro,
    )
    report2 = governor.govern_step(
        x_t=x_t,
        hessian=hessian,
        logits_base=logits_base,
        delta_logits=delta_logits,
        baseline_domain_nll=base_dom,
        candidate_domain_nll=cand_dom,
        baseline_ece=base_ece,
        candidate_ece=cand_ece,
        fp32_macro_nll=fp32_macro,
    )
    assert report1.object_type == GOVERNOR_STEP_OBJECT
    assert report1.schema == GOVERNOR_SCHEMA
    assert report1.charter_cost_policy == CHARTER_COST_POLICY
    assert report1.report_sha256 == report2.report_sha256
    assert report1.guard_verdict.guard_ok is True
    assert report1.guard_verdict.rollback_fraction == 0.0
    assert report1.guard_verdict.effective_gain == report1.ofc_step.u_raw
    assert report1.to_dict()["report_sha256"] == report1.report_sha256


# ---------------------------------------------------------------------------
# S2: PILOT14 d0=+1.03% Single-Domain Regression Honest-Fail & Zero-Gain Rollback
# ---------------------------------------------------------------------------


def test_s2_pilot14_single_domain_regression_honest_fail_and_zero_gain_rollback() -> None:
    """S2: Catch PILOT14 d0=+1.03% single-domain regression with guard_ok=False and rollback=1.0."""
    p14 = _make_pilot14_honest_fail_payload()
    vv = p14["virgin_vault_single_shot"]
    base_dom = vv["naive_nf4_baseline"]["per_domain"]
    cand_dom = vv["selected_winner"]["per_domain"]
    base_ece = vv["naive_nf4_baseline"]["ece"]
    cand_ece = vv["selected_winner"]["ece"]

    guard = MultiDomainOFCGuard(num_domains=4, max_domain_regression_pct=0.0, delta_min=0.0)
    raw_gain = np.array([-0.15, -0.22, -0.08, -0.11], dtype=np.float64)
    verdict = guard.evaluate(
        base_dom,
        cand_dom,
        baseline_ece=base_ece,
        candidate_ece=cand_ece,
        fp32_macro_nll=vv["fp32_reference"]["macro_nll"],
        candidate_gain=raw_gain,
    )

    assert verdict.guard_ok is False
    assert verdict.verdict == "FAIL"
    assert verdict.rollback_triggered is True
    assert verdict.rollback_fraction == 1.0
    assert verdict.anse_penalty_energy == ANSE_MAXIMUM_PAIN
    assert verdict.effective_gain == (0.0, 0.0, 0.0, 0.0)
    assert verdict.regressed_domains == ("D0_general_prose",)
    assert verdict.domains_improved == 3
    assert round(dict(verdict.per_domain_relative_delta_pct)["D0_general_prose"], 2) == 1.03
    assert verdict.ece_delta_pct < -29.0  # ECE improved, yet guard MUST still fail due to D0 regression
    assert any("per_domain_regression" in r for r in verdict.failure_reasons)

    # Integrated governor triggers deterministic zero-gain rollback on PILOT14 failure
    governor = HessianOFCJSVaultGovernor(
        ofc_controller=RankDHessianOFCController(rank=4),
        domain_guard=guard,
        tau_js=0.08,
    )
    report_fail = governor.govern_step(
        x_t=np.array([0.4, -0.2, 0.3, -0.1]),
        hessian=np.diag([2.0, 1.5, 1.0, 0.5]),
        logits_base=_randn_np(6010, 12),
        delta_logits=_randn_np(6011, 12),
        baseline_domain_nll=base_dom,
        candidate_domain_nll=cand_dom,
        baseline_ece=base_ece,
        candidate_ece=cand_ece,
    )
    assert report_fail.guard_verdict.guard_ok is False
    assert report_fail.guard_verdict.rollback_fraction == 1.0
    assert report_fail.guard_verdict.effective_gain == (0.0, 0.0, 0.0, 0.0)

    # Aggregate delta_nll and ECE regression failure branches + zero baseline_ece edge cases
    strict_guard = MultiDomainOFCGuard(num_domains=4, max_domain_regression_pct=0.0, delta_min=0.05)
    mild_cand = {k: v * 0.999 for k, v in base_dom.items()}
    v_agg_ece = strict_guard.evaluate(
        base_dom,
        mild_cand,
        baseline_ece=0.02,
        candidate_ece=0.025,
    )
    assert v_agg_ece.guard_ok is False
    assert any("aggregate_delta_nll" in r for r in v_agg_ece.failure_reasons)
    assert any("ece_regression" in r for r in v_agg_ece.failure_reasons)

    v_zero_ece_ok = guard.evaluate(base_dom, mild_cand, baseline_ece=0.0, candidate_ece=0.0)
    assert v_zero_ece_ok.ece_delta_pct == 0.0
    assert v_zero_ece_ok.guard_ok is True

    v_zero_ece_bad = guard.evaluate(base_dom, mild_cand, baseline_ece=0.0, candidate_ece=0.01)
    assert v_zero_ece_bad.ece_delta_pct == 100.0
    assert v_zero_ece_bad.guard_ok is False

    # Input validation guards on MultiDomainOFCGuard
    with pytest.raises(ValueError, match="mappings"):
        guard.evaluate(["bad"], cand_dom, baseline_ece=0.01, candidate_ece=0.01)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="identical 4-domain keys"):
        guard.evaluate({"D0": 1.0}, {"D0": 0.9}, baseline_ece=0.01, candidate_ece=0.01)
    with pytest.raises(ValueError, match="domain_weights keys"):
        guard.evaluate(base_dom, mild_cand, baseline_ece=0.01, candidate_ece=0.01, domain_weights={"D0": 1.0})
    with pytest.raises(ValueError, match="sum to 1.0"):
        guard.evaluate(
            base_dom,
            mild_cand,
            baseline_ece=0.01,
            candidate_ece=0.01,
            domain_weights={k: 0.5 for k in base_dom},
        )
    with pytest.raises(ValueError, match="candidate_gain"):
        guard.evaluate(
            base_dom,
            mild_cand,
            baseline_ece=0.01,
            candidate_ece=0.01,
            candidate_gain=[0.1, float("nan")],
        )
    with pytest.raises(ValueError, match="strictly positive"):
        compute_quantization_gap_recovery(-1.0, 11.8, 11.5)


# ---------------------------------------------------------------------------
# S3: JS-Divergence Trust-Region Bisection Under Extreme Spikes & ECE Improvement
# ---------------------------------------------------------------------------


def test_s3_js_trust_region_bisection_extreme_spikes_and_ece_calibration() -> None:
    """S3: Verify JS divergence bounds, extreme-spike radial bisection (<= tau_js within 1e-9), and ECE drop."""
    # JS divergence mathematical invariants
    p_u = np.array([0.25, 0.25, 0.25, 0.25])
    q_s = np.array([0.70, 0.15, 0.10, 0.05])
    r_s = np.array([0.10, 0.20, 0.30, 0.40])
    assert js_divergence_nats(p_u, p_u) == 0.0
    assert math.isclose(js_divergence_nats(p_u, q_s), js_divergence_nats(q_s, p_u), abs_tol=1e-15)
    assert math.isclose(js_divergence_nats([1.0, 0.0], [0.0, 1.0]), MAX_JS_NATS, rel_tol=1e-12)

    # Metric triangle inequality for sqrt(JS)
    d_pq = math.sqrt(js_divergence_nats(p_u, q_s))
    d_qr = math.sqrt(js_divergence_nats(q_s, r_s))
    d_pr = math.sqrt(js_divergence_nats(p_u, r_s))
    assert d_pr <= d_pq + d_qr + 1e-12

    # Log-sum-exp numerical stability under extreme +/- 1e6 logit shifts
    huge_logits = np.array([1e6, 1e6 - 1.0, 1e6 - 2.0, -1e6])
    probs_huge = stable_softmax(huge_logits)
    assert np.all(np.isfinite(probs_huge))
    assert math.isclose(float(np.sum(probs_huge)), 1.0, abs_tol=1e-12)

    # Small delta within trust region -> beta* = 1.0, zero damping
    base_1d = _randn_np(6030, 32)
    small_delta = 1e-3 * _randn_np(6031, 32)
    res_no_damp = apply_js_trust_region_norm(base_1d, small_delta, tau_js=0.10)
    assert res_no_damp.beta_star == 1.0
    assert res_no_damp.damping_applied is False
    assert res_no_damp.iterations == 0
    assert res_no_damp.within_trust_region is True
    assert res_no_damp.d_js_after <= 0.10

    # Extreme 1D logit spikes (1e3 and 1e6) -> exact monotone bisection within 1e-9
    for spike_scale in (1e3, 1e6):
        spike_delta = spike_scale * _randn_np(6032, 32)
        tau = 0.05
        res_spike = apply_js_trust_region_norm(base_1d, spike_delta, tau_js=tau, tol=1e-9)
        assert 0.0 < res_spike.beta_star < 1.0
        assert res_spike.damping_applied is True
        assert res_spike.within_trust_region is True
        assert res_spike.d_js_after <= tau
        assert abs(tau - res_spike.d_js_after) <= 1e-9
        # Re-verify directly via stable_softmax + js_divergence_nats
        p0 = stable_softmax(base_1d)
        p_cal = stable_softmax(res_spike.calibrated_logits)
        d_verify = math.sqrt(js_divergence_nats(p_cal, p0))
        assert d_verify <= tau
        assert abs(d_verify - res_spike.d_js_after) <= 1e-12
        assert res_spike.to_dict()["beta_star"] == res_spike.beta_star

    # Exhausting small max_iter budget still guarantees feasible lower-bracket d_js <= tau
    res_budget = apply_js_trust_region_norm(base_1d, 1e3 * _randn_np(6032, 32), tau_js=0.05, max_iter=8)
    assert res_budget.iterations == 8
    assert res_budget.d_js_after <= 0.05

    # 2D batch calibration: extreme overconfident logit spike increases ECE; JS trust-region damping reduces ECE
    n_samples, n_classes = 256, 8
    logits_well_cal = 1.2 * _randn_np(6033, n_samples, n_classes)
    p_true = stable_softmax(logits_well_cal)
    cdf = np.cumsum(p_true, axis=1)
    u_draw = _rand_np(6034, n_samples, 1)
    targets = np.sum(u_draw > cdf, axis=1).astype(np.int64)
    targets = np.clip(targets, 0, n_classes - 1)

    # Spike pushes logits into severe overconfidence (high ECE)
    overconfident_delta = 8.0 * logits_well_cal + 2.5 * _randn_np(6035, n_samples, n_classes)
    logits_spiked = logits_well_cal + overconfident_delta

    ece_base = compute_ece(p_true, targets, num_bins=15, from_logits=False)
    ece_spiked = compute_ece(logits_spiked, targets, num_bins=15, from_logits=True)

    res_2d = apply_js_trust_region_norm(logits_well_cal, overconfident_delta, tau_js=0.08, tol=1e-9)
    assert 0.0 < res_2d.beta_star < 1.0
    assert res_2d.damping_applied is True
    assert res_2d.d_js_after <= 0.08
    assert abs(0.08 - res_2d.d_js_after) <= 1e-9
    assert res_2d.mean_d_js_after <= res_2d.d_js_after + 1e-12

    ece_damped = compute_ece(res_2d.calibrated_logits, targets, num_bins=15, from_logits=True)
    assert ece_spiked > ece_base
    assert ece_damped < ece_spiked
    assert ((ece_damped - ece_spiked) / ece_spiked) * 100.0 < -50.0

    # Ensure bin-0 path in compute_ece is exercised (low max-confidence uniform 20-class distribution)
    low_conf_probs = np.full((4, 20), 1.0 / 20.0, dtype=np.float64)
    assert compute_ece(low_conf_probs, [0, 1, 2, 3], num_bins=10, from_logits=False) >= 0.0

    # Error handling for stable_softmax, js_divergence_nats, apply_js_trust_region_norm, compute_ece
    with pytest.raises(ValueError, match="non-empty 1D or 2D"):
        stable_softmax(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="finite"):
        stable_softmax([1.0, float("inf")])

    with pytest.raises(ValueError, match="equal length"):
        js_divergence_nats([0.5, 0.5], [1.0])
    with pytest.raises(ValueError, match="finite"):
        js_divergence_nats([0.5, float("nan")], [0.5, 0.5])
    with pytest.raises(ValueError, match="non-negative"):
        js_divergence_nats([-0.1, 1.1], [0.5, 0.5])
    with pytest.raises(ValueError, match="sum to 1"):
        js_divergence_nats([0.2, 0.2], [0.5, 0.5])

    with pytest.raises(ValueError, match="matching non-empty"):
        apply_js_trust_region_norm([1.0, 2.0], [1.0], tau_js=0.1)
    with pytest.raises(ValueError, match="finite"):
        apply_js_trust_region_norm([1.0, 2.0], [1.0, float("nan")], tau_js=0.1)

    with pytest.raises(ValueError, match="2D"):
        compute_ece([0.5, 0.5], [0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        compute_ece([[0.5, float("nan")]], [0])
    with pytest.raises(ValueError, match="1D integer"):
        compute_ece([[0.5, 0.5]], [True])
    with pytest.raises(ValueError, match="must lie in"):
        compute_ece([[0.5, 0.5]], [2])
    with pytest.raises(ValueError, match="non-negative"):
        compute_ece([[-0.2, 1.2]], [0], from_logits=False)
    with pytest.raises(ValueError, match="sum to 1"):
        compute_ece([[0.3, 0.3]], [0], from_logits=False)


# ---------------------------------------------------------------------------
# S4: Rank-4 Hessian PSD Conditioning, Lyapunov Contraction & Invalid Guards
# ---------------------------------------------------------------------------


def test_s4_rank4_hessian_psd_conditioning_lyapunov_contraction_and_guards() -> None:
    """S4: Certify 0 < rho(I - K*) < 1 and strict Lyapunov contraction across ill-conditioned & rank-deficient H."""
    ctrl = RankDHessianOFCController(rank=4, lambda_reg=1e-2, alpha_u=1e-1)

    # Build orthonormal Q via deterministic QR
    q_mat, _ = np.linalg.qr(_randn_np(6040, 4, 4))

    spectra = [
        ("well_conditioned", np.array([0.5, 1.0, 2.0, 4.0]), 4),
        ("ill_conditioned_1e8", np.array([1e-4, 1e-1, 1e2, 1e4]), 4),
        ("rank_2_deficient", np.array([0.0, 0.0, 3.0, 12.0]), 2),
        ("rank_1_with_tiny_neg_noise", np.array([-5e-12, 0.0, 0.0, 8.0]), 1),
    ]

    for label, eigs, expected_eff_rank in spectra:
        h_mat = (q_mat * eigs) @ q_mat.T
        h_mat = 0.5 * (h_mat + h_mat.T)
        cert = ctrl.synthesize_gain(h_mat)
        assert cert.rank == 4, label
        assert cert.effective_rank == expected_eff_rank, label
        assert cert.strict_contraction_certified is True
        assert 0.0 < cert.spectral_radius < 1.0

        # Analytical spectral radius matches numerical spectral norm of (I_d - K*)
        cl_mat = np.asarray(cert.closed_loop_matrix, dtype=np.float64)
        k_mat = np.asarray(cert.gain_matrix, dtype=np.float64)
        assert np.allclose(cl_mat, np.eye(4) - k_mat, atol=1e-12)
        num_rho = float(np.max(np.abs(np.linalg.eigvalsh(cl_mat))))
        clamped_mu = np.maximum(eigs, 0.0)
        ana_rho = float(np.max(ctrl.alpha_u / (clamped_mu + ctrl.lambda_reg + ctrl.alpha_u)))
        assert math.isclose(cert.spectral_radius, ana_rho, rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(cert.spectral_radius, num_rho, rel_tol=1e-11, abs_tol=1e-11)

        # Normal equations optimality: (H_psd + (lambda + alpha) I) K* = H_psd + lambda I
        h_psd, _, _ = ctrl.validate_hessian(h_mat)
        lhs = (h_psd + (ctrl.lambda_reg + ctrl.alpha_u) * np.eye(4)) @ k_mat
        rhs = h_psd + ctrl.lambda_reg * np.eye(4)
        assert np.allclose(lhs, rhs, rtol=1e-10, atol=1e-10)

        # Strict Lyapunov contraction for nonzero x_t and exact J(u) optimality
        x_0 = _randn_np(6041, 4)
        step = ctrl.compute_control(x_0, h_mat)
        assert step.lyapunov_contracted is True
        assert step.lyapunov_after < step.lyapunov_before
        assert step.lyapunov_after <= (cert.spectral_radius**2) * step.lyapunov_before + 1e-12
        assert step.curvature_energy_after < step.curvature_energy_before

        # Any nonzero perturbation of u_raw strictly increases J(u)
        u_opt = np.asarray(step.u_raw, dtype=np.float64)
        u_pert = u_opt + 0.05 * _randn_np(6042, 4)
        h_reg = h_psd + ctrl.lambda_reg * np.eye(4)
        j_pert = float(0.5 * ((x_0 + u_pert) @ h_reg @ (x_0 + u_pert)) + 0.5 * ctrl.alpha_u * (u_pert @ u_pert))
        assert step.objective_value < j_pert
        assert step.to_dict()["spectral_radius"] == cert.spectral_radius

    # Zero state fixed point & multi-step trajectory exponential decay
    h_spd = (q_mat * np.array([0.2, 1.0, 3.0, 10.0])) @ q_mat.T
    zero_step = ctrl.compute_control(np.zeros(4), h_spd)
    assert zero_step.lyapunov_before == 0.0
    assert zero_step.lyapunov_after == 0.0
    assert zero_step.lyapunov_contracted is True

    traj = ctrl.rollout_trajectory(_randn_np(6043, 4), h_spd, steps=6)
    assert len(traj) == 6
    rho = traj[0].spectral_radius
    v0 = traj[0].lyapunov_before
    for t_idx, st in enumerate(traj, start=1):
        assert st.lyapunov_contracted is True
        assert st.lyapunov_after <= (rho ** (2 * t_idx)) * v0 + 1e-12

    # Invalid & non-PSD matrix / state / hyperparameter ValueError guards
    with pytest.raises(ValueError, match="integer"):
        RankDHessianOFCController(rank=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 1"):
        RankDHessianOFCController(rank=0)
    with pytest.raises(ValueError, match="real number"):
        RankDHessianOFCController(lambda_reg="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        RankDHessianOFCController(lambda_reg=float("inf"))
    with pytest.raises(ValueError, match="strictly positive"):
        RankDHessianOFCController(alpha_u=0.0)
    with pytest.raises(ValueError, match=">= 0"):
        RankDHessianOFCController(psd_tol=-1e-6)

    with pytest.raises(ValueError, match="shape"):
        ctrl.validate_hessian(np.eye(3))
    with pytest.raises(ValueError, match="non-finite"):
        bad_nan = np.eye(4)
        bad_nan[0, 0] = float("nan")
        ctrl.validate_hessian(bad_nan)
    with pytest.raises(ValueError, match="not symmetric"):
        bad_asym = np.eye(4)
        bad_asym[0, 1] = 0.25
        ctrl.validate_hessian(bad_asym)
    with pytest.raises(ValueError, match="not positive semi-definite"):
        bad_indef = (q_mat * np.array([-0.1, 1.0, 2.0, 3.0])) @ q_mat.T
        ctrl.validate_hessian(bad_indef)
    with pytest.raises(ValueError, match="State x_t must have shape"):
        ctrl.compute_control([1.0, 2.0], h_spd)
    with pytest.raises(ValueError, match="non-finite"):
        ctrl.compute_control([1.0, 2.0, float("inf"), 0.0], h_spd)
    with pytest.raises(ValueError, match=">= 1"):
        ctrl.rollout_trajectory([1.0, 0.0, 0.0, 0.0], h_spd, steps=0)


# ---------------------------------------------------------------------------
# S5: Vault Lock Reconciliation, Tamper Quarantine & Security / Compliance Gates
# ---------------------------------------------------------------------------


def test_s5_vault_lock_reconciliation_quarantine_and_security_compliance_gates() -> None:
    """S5: Reconcile PILOT18 lock-only offload vault, quarantine tampered schemas, and verify security gates."""
    # 1. Canonical JSON edge cases (NumPy types, -0.0 normalization, error guards)
    sample_canon = {
        "flag_np": np.bool_(True),
        "int_np": np.int64(7),
        "neg_zero": np.float64(-0.0),
        "arr": np.array([1.0, -0.0]),
        "tup": (None, "ok", False),
    }
    raw_bytes = canonical_json_bytes(sample_canon)
    assert b"-0.0" not in raw_bytes
    with pytest.raises(ValueError, match="non-finite"):
        canonical_json_bytes({"x": float("nan")})
    with pytest.raises(ValueError, match="keys must be str"):
        canonical_json_bytes({1: "a"})
    with pytest.raises(ValueError, match="Unsupported value type"):
        canonical_json_bytes({"obj": object()})

    # 2. Reconcile PILOT18 lock-only vault (missing summary.json & empty archive) without mutating lock
    lock_p18 = _make_pilot18_lock_payload(include_sha=True)
    lock_snapshot = copy.deepcopy(lock_p18)

    rec = reconcile_pilot_vault_lock(lock_p18, summary_payload=None, archive_entries=())
    assert lock_p18 == lock_snapshot  # immutable read-only guarantee
    assert rec.status == "vault_reconciled"
    assert rec.valid is True
    assert rec.lock_verdict == "PASS"
    assert rec.selected_winner == PILOT18_WINNER_ARM
    assert rec.summary_missing is True
    assert rec.archive_empty is True
    assert rec.archive_entry_count == 0
    assert rec.guard_ok is True
    assert rec.rollback_fraction == 0.0
    assert rec.anse_penalty_energy == 0.0
    assert rec.quarantine_reasons == ()
    assert rec.synthesized_summary is not None
    assert rec.synthesized_summary["object"] == RECONCILED_SUMMARY_OBJECT
    assert rec.synthesized_summary["status"] == "vault_reconciled"
    assert rec.synthesized_summary["summary_missing"] is True
    assert rec.synthesized_summary["archive_empty"] is True
    assert round(rec.synthesized_summary["delta_nll"], 4) == -0.0737
    assert round(rec.synthesized_summary["ppl_reduction_pct"], 2) == -7.10
    assert round(rec.synthesized_summary["nll_recovery_ratio"] * 100.0, 2) == 74.34
    assert rec.synthesized_summary["domains_improved"] == 4
    assert verify_reconciled_vault_receipt(rec) is True
    assert rec.to_dict()["summary_sha256"] == rec.summary_sha256

    # Deterministic SHA-256 invariance under dict key reordering
    reordered_lock = {k: lock_p18[k] for k in reversed(list(lock_p18.keys()))}
    rec_reordered = reconcile_pilot_vault_lock(reordered_lock, summary_payload=None, archive_entries=())
    assert rec_reordered.lock_sha256 == rec.lock_sha256
    assert rec_reordered.summary_sha256 == rec.summary_sha256

    # Reconcile with explicit verdict="PASS", matching summary_payload, non-empty archive, and without storage_reports
    lock_no_storage = _make_pilot18_lock_payload(include_sha=False, verdict="PASS")
    del lock_no_storage["storage_reports"]
    lock_no_storage["receipt_sha256"] = compute_canonical_sha256(lock_no_storage)
    matching_summary = {
        "selected_winner": PILOT18_WINNER_ARM,
        "lock_sha256": compute_canonical_sha256(lock_no_storage, exclude_keys=("receipt_sha256",)),
        "delta_nll": -0.07369127,
    }
    rec_with_sum = reconcile_pilot_vault_lock(
        lock_no_storage,
        summary_payload=matching_summary,
        archive_entries=("pilot18_run_01.json",),
    )
    assert rec_with_sum.status == "vault_reconciled"
    assert rec_with_sum.summary_missing is False
    assert rec_with_sum.archive_empty is False
    assert rec_with_sum.archive_entry_count == 1
    assert rec_with_sum.synthesized_summary is not None
    assert "storage_report" not in rec_with_sum.synthesized_summary

    # Reconcile honest-fail PILOT14 lock (verdict="FAIL" matching guard_ok=False)
    rec_p14 = reconcile_pilot_vault_lock(_make_pilot14_honest_fail_payload(verdict="FAIL"))
    assert rec_p14.status == "vault_reconciled"
    assert rec_p14.valid is True
    assert rec_p14.lock_verdict == "FAIL"
    assert rec_p14.guard_ok is False
    assert rec_p14.rollback_fraction == 1.0
    assert verify_reconciled_vault_receipt(rec_p14) is True

    # 3. Quarantine tests for tampered & malformed schemas
    assert reconcile_pilot_vault_lock(lock_p18, archive_entries="not_a_seq").status == "quarantined"  # type: ignore[arg-type]
    assert reconcile_pilot_vault_lock(lock_p18, archive_entries=("",)).status == "quarantined"
    assert reconcile_pilot_vault_lock(["not_mapping"]).status == "quarantined"
    assert reconcile_pilot_vault_lock({"bad_nan": float("nan")}).status == "quarantined"

    tampered_sha = _make_pilot18_lock_payload(include_sha=True)
    tampered_sha["receipt_sha256"] = "0" * 64
    q_sha = reconcile_pilot_vault_lock(tampered_sha)
    assert q_sha.status == "quarantined" and "digest_mismatch:receipt_sha256" in q_sha.quarantine_reasons

    bad_hex = _make_pilot18_lock_payload(include_sha=False)
    bad_hex["receipt_sha256"] = "not-hex"
    assert "invalid_digest_format:receipt_sha256" in reconcile_pilot_vault_lock(bad_hex).quarantine_reasons

    missing_top = {"schema": "", "selected_winner": "", "preregistration": "bad", "virgin_vault_single_shot": "bad"}
    q_top = reconcile_pilot_vault_lock(missing_top)
    assert q_top.status == "quarantined"
    assert "missing_or_invalid_schema" in q_top.quarantine_reasons
    assert "missing_or_invalid_preregistration" in q_top.quarantine_reasons

    bad_prereg = _make_pilot18_lock_payload(include_sha=False)
    bad_prereg["preregistration"] = {"experiment_id": "", "model_id": "", "domains": ["D0", "D0"]}
    q_pr = reconcile_pilot_vault_lock(bad_prereg)
    assert q_pr.status == "quarantined"
    assert "missing_experiment_id" in q_pr.quarantine_reasons
    assert "missing_model_id" in q_pr.quarantine_reasons
    assert "invalid_preregistration_domains" in q_pr.quarantine_reasons

    bad_rb = _make_pilot18_lock_payload(include_sha=False)
    bad_rb["virgin_vault_single_shot"]["exact_bitwise_rollback_max_err"] = -0.1
    assert "invalid_exact_bitwise_rollback_max_err" in reconcile_pilot_vault_lock(bad_rb).quarantine_reasons

    bad_blocks = _make_pilot18_lock_payload(include_sha=False)
    bad_blocks["virgin_vault_single_shot"]["fp32_reference"] = "bad"
    bad_blocks["virgin_vault_single_shot"]["naive_nf4_baseline"]["per_domain"] = "bad"
    bad_blocks["virgin_vault_single_shot"]["selected_winner"]["per_domain"] = {"wrong": 1.0}
    q_blk = reconcile_pilot_vault_lock(bad_blocks)
    assert q_blk.status == "quarantined"
    assert "invalid_block_type:fp32_reference" in q_blk.quarantine_reasons
    assert "missing_or_invalid_per_domain:naive_nf4_baseline" in q_blk.quarantine_reasons
    assert "domain_key_mismatch:selected_winner" in q_blk.quarantine_reasons

    bad_metric_val = _make_pilot18_lock_payload(include_sha=False)
    bad_metric_val["virgin_vault_single_shot"]["selected_winner"]["ece"] = -0.5
    bad_metric_val["virgin_vault_single_shot"]["fp32_reference"]["macro_nll"] = 9.99  # mean mismatch
    q_mv = reconcile_pilot_vault_lock(bad_metric_val)
    assert "non_finite_or_invalid_metric:selected_winner" in q_mv.quarantine_reasons
    assert "macro_nll_mean_mismatch:fp32_reference" in q_mv.quarantine_reasons

    # Storage report quarantine branches
    bad_st1 = _make_pilot18_lock_payload(include_sha=False)
    bad_st1["storage_reports"] = {}
    assert "missing_winner_storage_report" in reconcile_pilot_vault_lock(bad_st1).quarantine_reasons

    bad_st2 = _make_pilot18_lock_payload(include_sha=False)
    bad_st2["storage_reports"][PILOT18_WINNER_ARM] = "bad"
    assert "invalid_storage_report_mapping" in reconcile_pilot_vault_lock(bad_st2).quarantine_reasons

    bad_st3 = _make_pilot18_lock_payload(include_sha=False)
    bad_st3["storage_reports"][PILOT18_WINNER_ARM]["storage_ratio_vs_fp16"] = 0.99
    assert "storage_ratio_inconsistency" in reconcile_pilot_vault_lock(bad_st3).quarantine_reasons

    bad_st4 = _make_pilot18_lock_payload(include_sha=False)
    bad_st4["storage_reports"][PILOT18_WINNER_ARM]["bits_per_param"] = -1.0
    assert "invalid_storage_report_metrics" in reconcile_pilot_vault_lock(bad_st4).quarantine_reasons

    # Forged PASS / nonzero rollback / inconsistent FAIL / unknown verdict
    forged_pass = _make_pilot14_honest_fail_payload(verdict="PASS")
    assert "forged_pass_guard_violation" in reconcile_pilot_vault_lock(forged_pass).quarantine_reasons

    nonzero_rb = _make_pilot18_lock_payload(include_sha=False)
    nonzero_rb["virgin_vault_single_shot"]["exact_bitwise_rollback_max_err"] = 0.01
    assert "nonzero_rollback_error_on_pass" in reconcile_pilot_vault_lock(nonzero_rb).quarantine_reasons

    bad_fail = _make_pilot18_lock_payload(include_sha=False, verdict="FAIL")
    assert "inconsistent_fail_verdict_on_passing_metrics" in reconcile_pilot_vault_lock(bad_fail).quarantine_reasons

    bad_unk = _make_pilot18_lock_payload(include_sha=False, verdict="MAYBE")
    assert "unknown_lock_verdict" in reconcile_pilot_vault_lock(bad_unk).quarantine_reasons

    # Summary mismatch quarantine paths
    assert "summary_payload_not_mapping" in reconcile_pilot_vault_lock(lock_p18, summary_payload=[]).quarantine_reasons
    q_sm = reconcile_pilot_vault_lock(
        lock_p18,
        summary_payload={"selected_winner": "WRONG", "lock_sha256": "0" * 64, "delta_nll": 0.5},
    )
    assert "summary_winner_mismatch" in q_sm.quarantine_reasons
    assert "summary_lock_sha256_mismatch" in q_sm.quarantine_reasons
    assert "summary_delta_nll_mismatch" in q_sm.quarantine_reasons
    q_sd = reconcile_pilot_vault_lock(lock_p18, summary_payload={"delta_nll": "bad"})
    assert "summary_delta_nll_invalid" in q_sd.quarantine_reasons

    # verify_reconciled_vault_receipt negative controls
    assert verify_reconciled_vault_receipt(q_sha) is False
    bad_rec_hex = VaultReconciliationReceipt(**{**rec.__dict__, "summary_sha256": "bad"})
    assert verify_reconciled_vault_receipt(bad_rec_hex) is False
    tampered_sum = copy.deepcopy(rec.synthesized_summary)
    assert tampered_sum is not None
    tampered_sum["lock_sha256"] = "f" * 64
    bad_rec_link = VaultReconciliationReceipt(**{**rec.__dict__, "synthesized_summary": tampered_sum})
    assert verify_reconciled_vault_receipt(bad_rec_link) is False
    tampered_sum2 = copy.deepcopy(rec.synthesized_summary)
    assert tampered_sum2 is not None
    tampered_sum2["delta_nll"] = -0.9999
    bad_rec_body = VaultReconciliationReceipt(**{**rec.__dict__, "synthesized_summary": tampered_sum2})
    assert verify_reconciled_vault_receipt(bad_rec_body) is False

    # 4. Cleanroom AST import audit, AGPL-3.0, ZeroStubAudit, PRSecurityScanner,
    #    lateral movement, FORBIDDEN_ADDED, and OwnerOrderGuardrail compliance gates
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
        "test_no_lateral_movement_dyn60", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path("pr_gatekeeper_dyn60", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/hessian_ofc_js_vault_governor.py", TARGET_MODULE_PATH),
        ("tests/test_hessian_ofc_js_vault_governor_scenarios.py", TEST_FILE_PATH),
    ):
        src_text = path_obj.read_text(encoding="utf-8")
        assert EXPECTED_AGPL_HEADER in src_text[:300], f"Missing AGPL-3.0 header in {rel}"
        assert fallback_auditor.check_file(path_obj) == []
        assert fallback_auditor.audit_python_code(src_text).is_clean is True

        if ZeroStubAudit is not None:
            auditor = ZeroStubAudit()
            stub_res = auditor.audit_python_code(src_text)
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

    # Confirm serialized reconciled summary JSON has zero forbidden patterns (e.g. no JSON "score": <digit>)
    receipt_json = json.dumps(rec.to_dict(), sort_keys=True)
    assert (
        gatekeeper.forbidden_scan(f"diff --git a/x.py b/x.py\n+++ b/x.py\n+RECEIPT = {receipt_json!r}") == []
    )

    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert CHARTER_COST_POLICY in doc_text
        assert "62" in doc_text
        assert "NEURAL-CTRL-DYN-60" in doc_text
        assert "NEURAL-CTRL-DYN-59" in doc_text
        assert "NEURAL-CTRL-DYN-57" in doc_text
        assert "NEURAL-CTRL-DYN-56" in doc_text
        assert "NEURAL-CTRL-DYN-53" in doc_text
        assert "NEURAL-CTRL-DYN-51" in doc_text
        assert "PILOT18" in doc_text
        assert PILOT18_LOCK_FILENAME in doc_text
        assert PILOT18_WINNER_ARM in doc_text
        assert "74.34%" in doc_text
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
        "feat(swarm): Rank-4 Hessian OFC Jensen-Shannon Trust-Region Governor "
        "and Offload Vault Receipt Reconciler (PILOT14 & PILOT18)"
    )
    pr_body = (
        "Implements NEURAL-CTRL-DYN-60 cleanroom Rank-4 Hessian OFC controller with "
        "spectral contraction bounds, Jensen-Shannon trust-region radial bisection and "
        "ECE verification, MultiDomainOFCGuard, and read-only offload vault lock reconciler "
        "for PILOT14 and PILOT18 under 0.00 EUR / 0.00 USD."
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
        pr_number=1260,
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
