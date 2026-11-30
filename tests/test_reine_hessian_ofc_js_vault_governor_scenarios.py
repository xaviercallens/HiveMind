# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic CPU 5-scenario tests for NEURAL-CTRL-DYN-62: Reine-Cortex Hessian-Preconditioned
OFC Jensen-Shannon Trust-Region Governor and Vault Lock Summary Reconciler (PILOT14 & PILOT18).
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
from hivemind.swarm.reine_hessian_ofc_js_vault_governor import (
    ANSE_MAXIMUM_PAIN,
    CHARTER_COST_POLICY,
    GOVERNOR_DECISION_OBJECT,
    GOVERNOR_SCHEMA,
    MAX_JS_DIVERGENCE,
    PILOT18_CANONICAL_DOMAINS,
    PILOT18_LOCK_FILENAME,
    PILOT18_WINNER_ARM,
    STATUS_REJECTED_MALFORMED,
    STATUS_UNPOPULATED_TARGET,
    STATUS_VAULT_RECONCILED,
    VAULT_SUMMARY_OBJECT,
    DomainTelemetry,
    GovernorDecision,
    HessianOFCJSConfig,
    VaultLockReceipt,
    canonical_json_bytes,
    compute_canonical_sha256,
    compute_js_divergence_norm,
    evaluate_multi_domain_guard,
    reconcile_vault_lock_summary,
    run_governed_hessian_ofc_step,
    solve_hessian_ofc_step,
    verify_provenance_receipt,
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
TARGET_MODULE_PATH = REPO_ROOT / "src" / "hivemind" / "swarm" / "reine_hessian_ofc_js_vault_governor.py"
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


def _simplex_np(seed: int, size: int, *, scale: float = 1.0) -> np.ndarray:
    """Deterministic CPU simplex distribution via ``torch.Generator().manual_seed``."""
    logits = scale * _randn_np(seed, size)
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


def _make_pilot18_telemetry() -> tuple[tuple[DomainTelemetry, ...], tuple[DomainTelemetry, ...]]:
    """PILOT18 Qwen2.5-1.5B ARM5_NF4_D4_HESSIAN_OFC_JS_NORM 4-domain telemetry."""
    fp32 = (3.7753965616226197, 2.0830505013465883, 1.9497119724750518, 1.9827456951141358)
    base_nll = (3.8908626079559325, 2.172698771953583, 2.070964568853378, 2.0529021620750427)
    cand_nll = (3.7819293260574343, 2.1018350422382355, 2.013126289844513, 1.995772361755371)
    base_ece = 0.02440342443195853
    cand_ece = 0.022193555463486763
    base_probs = tuple(float(v) for v in _simplex_np(6201, 6))
    cand_probs = tuple(float(v) for v in _simplex_np(6202, 6))
    base = tuple(
        DomainTelemetry(
            domain_id=dom,
            nll=base_nll[i],
            ece=base_ece,
            probs=base_probs,
            fp32_nll=fp32[i],
            hessian_diag=1.5 + 0.5 * i,
        )
        for i, dom in enumerate(PILOT18_CANONICAL_DOMAINS)
    )
    cand = tuple(
        DomainTelemetry(
            domain_id=dom,
            nll=cand_nll[i],
            ece=cand_ece,
            probs=cand_probs,
            fp32_nll=fp32[i],
            hessian_diag=1.5 + 0.5 * i,
        )
        for i, dom in enumerate(PILOT18_CANONICAL_DOMAINS)
    )
    return base, cand


def _make_pilot18_lock_payload(*, include_sha: bool = True, verdict: str | None = None) -> dict[str, Any]:
    """PILOT18 Qwen2.5-1.5B locked offload vault receipt lacking ``*summary.json``."""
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


def _make_pilot14_telemetry() -> tuple[tuple[DomainTelemetry, ...], tuple[DomainTelemetry, ...]]:
    """PILOT14 ModernBERT MLM Honest FAIL: d0_drift +1.03% (+1.0252%), cand_nll 1.2750 vs 1.2749."""
    base_vals = (1.4000, 1.2500, 1.24952, 1.2000)  # mean = 1.274880 -> rounds to 1.2749
    cand_vals = (
        1.4000 * 1.010252,  # +1.0252% -> rounds to +1.03%
        1.2500 * (1.0 - 0.01502),
        1.2584522,
        1.2000 * (1.0 - 0.00324),
    )  # mean = 1.275035 -> rounds to 1.2750 (dNLL = +0.000155)
    base = tuple(
        DomainTelemetry(domain_id=dom, nll=base_vals[i], ece=0.050411)
        for i, dom in enumerate(PILOT18_CANONICAL_DOMAINS)
    )
    cand = tuple(
        DomainTelemetry(domain_id=dom, nll=cand_vals[i], ece=0.035503)
        for i, dom in enumerate(PILOT18_CANONICAL_DOMAINS)
    )
    return base, cand


def _make_pilot14_lock_payload(*, verdict: str | None = "FAIL") -> dict[str, Any]:
    """PILOT14 ModernBERT MLM Honest FAIL vault lock payload."""
    base_seq, cand_seq = _make_pilot14_telemetry()
    base_dom = {item.domain_id: item.nll for item in base_seq}
    cand_dom = {item.domain_id: item.nll for item in cand_seq}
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
# S1: PILOT18 ARM5 4/4 Domain Recovery PASS & Missing-Summary Synthesis
# ---------------------------------------------------------------------------


def test_s1_pilot18_arm5_four_domain_recovery_and_summary_synthesis() -> None:
    """S1: Reproduce PILOT18 ARM5 PASS (dNLL -0.0737, PPL -7.10%, ECE -9.06%, 74.34% recovered,
    4/4 domains, rollback_err=0.0) and synthesize missing summary receipts deterministically.
    """
    base_metrics, cand_metrics = _make_pilot18_telemetry()
    cfg = HessianOFCJSConfig(num_domains=4, lambda_reg=1e-3, js_budget=0.05, horizon=1)
    assert len(cfg.provenance_sha256) == 64
    assert len(base_metrics[0].provenance_sha256) == 64
    assert cfg.to_dict()["num_domains"] == 4
    assert base_metrics[0].to_dict()["domain_id"] == "D0_general_prose"

    # End-to-end governed Hessian OFC step on PILOT18 telemetry.
    state_err = np.array([0.1155, 0.0896, 0.1213, 0.0702], dtype=np.float64)
    hess_diag = np.array([2.5, 1.8, 1.4, 1.2], dtype=np.float64)
    p_base = _simplex_np(6210, 8)
    p_cand = 0.92 * p_base + 0.08 * _simplex_np(6211, 8)
    p_cand = p_cand / float(np.sum(p_cand))

    step, decision = run_governed_hessian_ofc_step(
        state_err,
        hess_diag,
        q_cost=1.0,
        r_cost=0.5,
        p_base=p_base,
        p_cand=p_cand,
        base_metrics=base_metrics,
        cand_metrics=cand_metrics,
        config=cfg,
    )
    assert step.lyapunov_certified is True
    assert step.lyapunov_delta < 0.0
    assert verify_provenance_receipt(step) is True
    assert step.to_dict()["provenance_sha256"] == step.provenance_sha256

    assert decision.guard_ok is True
    assert decision.verdict == "PASS"
    assert decision.num_domains == 4
    assert decision.domains_improved == 4
    assert decision.pareto_pass is True
    assert round(decision.delta_nll, 4) == -0.0737
    assert round(decision.ppl_delta_pct, 2) == -7.10
    assert decision.ppl_ratio <= 1.0
    assert round(decision.ece_delta_pct, 2) == -9.06
    assert round(decision.quant_loss_recovered_pct, 2) == 74.34
    assert decision.d0_drift_pct < 0.0
    assert decision.rollback_triggered is False
    assert decision.rollback_err == 0.0
    assert decision.anse_energy < 0.0
    assert decision.primal_dual_barrier_penalty == 0.0
    assert all(margin >= 0.0 for _, margin in decision.barrier_margins)
    assert all(dual == 0.0 for _, dual in decision.dual_multipliers)
    assert decision.effective_control == step.control_u
    assert decision.reasons == ()
    assert verify_provenance_receipt(decision) is True
    assert decision.to_dict()["provenance_sha256"] == decision.provenance_sha256

    # Weighted domain configuration and default proposed_control=None branch.
    cfg_weighted = HessianOFCJSConfig(
        num_domains=4,
        domain_weights=(0.40, 0.20, 0.20, 0.20),
    )
    dec_weighted = evaluate_multi_domain_guard(base_metrics, cand_metrics, cfg_weighted)
    assert dec_weighted.guard_ok is True
    assert dec_weighted.effective_control == (0.0, 0.0, 0.0, 0.0)
    assert verify_provenance_receipt(dec_weighted) is True

    # Read-only vault lock reconciliation synthesizing missing PILOT18 *summary.json.
    lock_p18 = _make_pilot18_lock_payload(include_sha=True)
    lock_snapshot = copy.deepcopy(lock_p18)
    receipt = reconcile_vault_lock_summary(lock_p18, model_artifact_present=True)
    assert lock_p18 == lock_snapshot  # zero side effects / zero mutation
    assert receipt.status == STATUS_VAULT_RECONCILED
    assert receipt.valid is True
    assert receipt.model_artifact_present is True
    assert receipt.verdict == "PASS"
    assert receipt.guard_ok is True
    assert receipt.selected_winner == PILOT18_WINNER_ARM
    assert receipt.num_domains == 4
    assert receipt.domains_improved == 4
    assert round(receipt.delta_nll, 4) == -0.0737
    assert round(receipt.ppl_delta_pct, 2) == -7.10
    assert round(receipt.ece_delta_pct, 2) == -9.06
    assert round(receipt.quant_loss_recovered_pct, 2) == 74.34
    assert receipt.rollback_err == 0.0
    assert receipt.anse_energy < 0.0
    assert receipt.summary_synthesized is True
    assert verify_provenance_receipt(receipt) is True
    assert receipt.to_dict()["provenance_sha256"] == receipt.provenance_sha256

    # Canonical SHA-256 invariance under key reordering & without storage_reports.
    reordered = {k: lock_p18[k] for k in reversed(list(lock_p18.keys()))}
    receipt_reordered = reconcile_vault_lock_summary(reordered, model_artifact_present=True)
    assert receipt_reordered.lock_sha256 == receipt.lock_sha256
    assert receipt_reordered.provenance_sha256 == receipt.provenance_sha256

    lock_no_storage = _make_pilot18_lock_payload(include_sha=False, verdict="PASS")
    del lock_no_storage["storage_reports"]
    rec_no_st = reconcile_vault_lock_summary(lock_no_storage, model_artifact_present=True, config=cfg)
    assert rec_no_st.status == STATUS_VAULT_RECONCILED and rec_no_st.verdict == "PASS"


# ---------------------------------------------------------------------------
# S2: PILOT14 ModernBERT MLM +1.03% D0 Drift Honest FAIL Rejection
# ---------------------------------------------------------------------------


def test_s2_pilot14_modernbert_mlm_honest_fail_rejection() -> None:
    """S2: Reject PILOT14 ModernBERT MLM (d0_drift +1.03%, cand_nll 1.2750 vs 1.2749) with
    guard_ok=False, anse_energy=1e6 Maximum Pain, and fail-closed zero-actuation rollback.
    """
    base_p14, cand_p14 = _make_pilot14_telemetry()
    state_err = np.array([0.25, -0.15, 0.10, -0.05], dtype=np.float64)
    hess_diag = np.array([2.0, 1.5, 1.0, 0.8], dtype=np.float64)
    p_base = _simplex_np(6220, 6)
    p_cand = _simplex_np(6221, 6)

    step, decision = run_governed_hessian_ofc_step(
        state_err,
        hess_diag,
        q_cost=1.0,
        r_cost=0.5,
        p_base=p_base,
        p_cand=p_cand,
        base_metrics=base_p14,
        cand_metrics=cand_p14,
        config=None,
    )
    assert any(abs(v) > 0.0 for v in step.control_u)
    assert decision.guard_ok is False
    assert decision.verdict == "FAIL"
    assert decision.pareto_pass is False
    assert round(decision.d0_drift_pct, 2) == 1.03
    assert round(decision.base_nll, 4) == 1.2749
    assert round(decision.cand_nll, 4) == 1.2750
    assert decision.ppl_ratio > 1.0
    assert decision.ece_delta_pct < -29.0  # ECE improved, yet guard MUST reject fail-closed
    assert decision.anse_energy == ANSE_MAXIMUM_PAIN
    assert decision.rollback_triggered is True
    assert decision.rollback_err == 0.0
    assert decision.effective_control == (0.0, 0.0, 0.0, 0.0)
    assert decision.primal_dual_barrier_penalty > 0.0
    assert dict(decision.dual_multipliers)["d0_drift"] > 0.0
    assert "d0_drift_guard_breach" in decision.reasons
    assert "nll_regression_breach" in decision.reasons
    assert "ppl_ratio_breach" in decision.reasons
    assert "pareto_domain_regression" in decision.reasons
    assert verify_provenance_receipt(decision) is True

    # Honest-fail PILOT14 lock payload reconciles cleanly with verdict="FAIL" and anse_energy=1e6.
    rec_p14 = reconcile_vault_lock_summary(_make_pilot14_lock_payload(verdict="FAIL"), model_artifact_present=True)
    assert rec_p14.status == STATUS_VAULT_RECONCILED
    assert rec_p14.valid is True
    assert rec_p14.verdict == "FAIL"
    assert rec_p14.guard_ok is False
    assert round(rec_p14.d0_drift_pct, 2) == 1.03
    assert rec_p14.anse_energy == ANSE_MAXIMUM_PAIN
    assert verify_provenance_receipt(rec_p14) is True

    # ECE degradation breach + zero baseline edge cases (base_ece=0.0, d0_base=0.0, quant_gap=0.0).
    cfg_1 = HessianOFCJSConfig(num_domains=1)
    d_ece_fail = evaluate_multi_domain_guard(
        (DomainTelemetry("D0", nll=2.0, ece=0.02, fp32_nll=2.0),),
        (DomainTelemetry("D0", nll=1.9, ece=0.03),),
        cfg_1,
    )
    assert d_ece_fail.guard_ok is False
    assert d_ece_fail.reasons == ("ece_degradation_breach",)
    assert d_ece_fail.quant_loss_recovered_pct == 0.0

    d_zero_ok = evaluate_multi_domain_guard(
        (DomainTelemetry("D0", nll=0.0, ece=0.0),),
        (DomainTelemetry("D0", nll=0.0, ece=0.0),),
        cfg_1,
    )
    assert d_zero_ok.guard_ok is True
    assert d_zero_ok.ece_delta_pct == 0.0
    assert d_zero_ok.d0_drift_pct == 0.0

    d_zero_bad = evaluate_multi_domain_guard(
        (DomainTelemetry("D0", nll=0.0, ece=0.0),),
        (DomainTelemetry("D0", nll=0.05, ece=0.01),),
        cfg_1,
    )
    assert d_zero_bad.guard_ok is False
    assert d_zero_bad.ece_delta_pct == 100.0
    assert d_zero_bad.d0_drift_pct == 100.0


# ---------------------------------------------------------------------------
# S3: JS-Divergence Trust-Region Damping & Lyapunov Decrease Under Spikes
# ---------------------------------------------------------------------------


def test_s3_js_trust_region_damping_and_lyapunov_decrease_under_curvature_spikes() -> None:
    """S3: Certify bounded JS in [0, ln(2)], exact alpha damping, Riccati gain identity, and
    strict discrete Lyapunov decrease V(x_{k+1}) - V(x_k) <= -alpha * x^T (Q + K^T R K) x < 0
    under zero, nominal, and extreme high-curvature spikes.
    """
    # 1. Exact JS divergence bounds, symmetry, and trust-region damping alpha.
    p_u = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    q_s = np.array([0.70, 0.15, 0.10, 0.05], dtype=np.float64)

    res_same = compute_js_divergence_norm(p_u, p_u, js_budget=0.05)
    assert res_same.js_divergence == 0.0
    assert res_same.alpha == 1.0
    assert res_same.within_budget is True
    assert res_same.to_dict()["js_divergence"] == 0.0

    res_pq = compute_js_divergence_norm(p_u, q_s, js_budget=0.05)
    res_qp = compute_js_divergence_norm(q_s, p_u, js_budget=0.05)
    assert math.isclose(res_pq.js_divergence, res_qp.js_divergence, abs_tol=1e-15)
    assert 0.0 < res_pq.js_divergence < MAX_JS_DIVERGENCE
    expected_alpha = min(1.0, math.sqrt(0.05 / max(res_pq.js_divergence, 1e-12)))
    assert math.isclose(res_pq.alpha, expected_alpha, rel_tol=1e-12, abs_tol=1e-15)
    assert res_pq.within_budget is False
    assert 0.0 < res_pq.alpha < 1.0

    res_orth = compute_js_divergence_norm([1.0, 0.0], [0.0, 1.0], js_budget=0.02)
    assert math.isclose(res_orth.js_divergence, MAX_JS_DIVERGENCE, rel_tol=1e-12)
    assert math.isclose(res_orth.alpha, math.sqrt(0.02 / MAX_JS_DIVERGENCE), rel_tol=1e-12)

    # 2. Riccati OFC across zero curvature, nominal curvature, and extreme high-curvature spikes.
    curvature_cases = (
        ("zero_flat", np.array([0.0, 0.0, 1.0, 2.0])),
        ("nominal", np.array([0.5, 2.0, 5.0, 12.0])),
        ("high_curvature_spike", np.array([1e6, 1e8, 1e2, 1e4])),
    )
    x_err = _randn_np(6230, 4)
    q_vec = np.array([1.2, 0.8, 1.5, 2.0], dtype=np.float64)
    r_vec = np.array([0.5, 1.0, 0.75, 0.4], dtype=np.float64)

    for label, h_diag in curvature_cases:
        # 2a. Undamped case (alpha == 1.0): exact reduction to -x^T (Q + K^T R K) x.
        step_full = solve_hessian_ofc_step(
            x_err,
            h_diag,
            q_vec,
            r_vec,
            js_budget=0.05,
            p_base=p_u,
            p_cand=p_u,
            lambda_reg=1e-3,
            horizon=1,
        )
        assert step_full.alpha == 1.0, label
        assert step_full.lyapunov_certified is True, label
        assert 0.0 < step_full.spectral_radius < 1.0, label
        assert step_full.lyapunov_delta < 0.0, label
        assert math.isclose(
            step_full.lyapunov_delta,
            step_full.lyapunov_upper_bound,
            rel_tol=1e-10,
            abs_tol=1e-11,
        ), label

        # Verify exact Riccati matrix identity K = (R + B^T P B)^{-1} B^T P A and u = -alpha K x.
        k_mat = np.asarray(step_full.gain_matrix, dtype=np.float64)
        p_mat = np.asarray(step_full.riccati_p, dtype=np.float64)
        b_mat = np.asarray(step_full.preconditioner_b, dtype=np.float64)
        k_check = np.linalg.solve(np.diag(r_vec) + b_mat.T @ p_mat @ b_mat, b_mat.T @ p_mat)
        assert np.allclose(k_mat, k_check, rtol=1e-11, atol=1e-11), label
        assert np.allclose(step_full.control_u, -(k_mat @ x_err), rtol=1e-12, atol=1e-12), label

        # 2b. Strongly JS-damped case (0 < alpha < 1) with multi-step horizon=4.
        step_damped = solve_hessian_ofc_step(
            x_err,
            h_diag,
            q_vec,
            r_vec,
            js_budget=0.01,
            p_base=[1.0, 0.0, 0.0, 0.0],
            p_cand=[0.0, 1.0, 0.0, 0.0],
            lambda_reg=1e-3,
            horizon=4,
        )
        assert 0.0 < step_damped.alpha < 0.2, label
        assert step_damped.lyapunov_certified is True, label
        assert step_damped.lyapunov_delta < 0.0, label
        assert step_damped.lyapunov_delta <= step_damped.lyapunov_upper_bound + 1e-11, label
        assert len(step_damped.trajectory_lyapunov_deltas) == 4, label
        assert all(dv < 0.0 for dv in step_damped.trajectory_lyapunov_deltas), label
        assert step_damped.cumulative_lyapunov_delta < step_damped.lyapunov_delta, label
        assert float(np.linalg.norm(step_damped.terminal_state)) < float(np.linalg.norm(x_err)), label
        assert 0.0 < step_damped.spectral_radius < 1.0, label

    # 3. High-curvature spike produces strictly smaller state step than nominal curvature.
    step_nom = solve_hessian_ofc_step(
        np.ones(4), np.ones(4), 1.0, 1.0, 0.05, p_u, q_s, lambda_reg=1e-3, horizon=1
    )
    step_spk = solve_hessian_ofc_step(
        np.ones(4), np.full(4, 1e6), 1.0, 1.0, 0.05, p_u, q_s, lambda_reg=1e-3, horizon=1
    )
    delta_nom = float(np.linalg.norm(np.asarray(step_nom.state_next) - np.ones(4)))
    delta_spk = float(np.linalg.norm(np.asarray(step_spk.state_next) - np.ones(4)))
    assert delta_spk < 0.01 * delta_nom

    # 4. Zero-error fixed point certifies lyapunov_delta == 0.0.
    step_zero = solve_hessian_ofc_step(
        np.zeros(4), np.ones(4), 1.0, 1.0, 0.05, p_u, p_u, lambda_reg=1e-3, horizon=1
    )
    assert step_zero.lyapunov_delta == 0.0
    assert step_zero.lyapunov_upper_bound == 0.0
    assert step_zero.lyapunov_certified is True


# ---------------------------------------------------------------------------
# S4: Empty qwen3_06b Artifact Directory Fail-Closed Abstention
# ---------------------------------------------------------------------------


def test_s4_unpopulated_qwen3_06b_target_fail_closed_abstention() -> None:
    """S4: Candidate target model directory (qwen3_06b) with no artifacts returns fail-closed
    UNPOPULATED_TARGET with valid=False, guard_ok=False, anse_energy=1e6, and valid SHA-256 receipt.
    """
    qwen3_stub_lock = {
        "schema": "hivemind.pilot_prereg/1",
        "preregistration": {
            "experiment_id": "PILOT19-QWEN3-06B-PENDING",
            "model_id": "Qwen/Qwen3-0.6B",
            "domains": list(PILOT18_CANONICAL_DOMAINS),
        },
        "selected_winner": "PENDING_UNPOPULATED",
    }
    rec_qwen3 = reconcile_vault_lock_summary(qwen3_stub_lock, model_artifact_present=False)
    assert rec_qwen3.status == STATUS_UNPOPULATED_TARGET
    assert rec_qwen3.valid is False
    assert rec_qwen3.model_artifact_present is False
    assert rec_qwen3.verdict == STATUS_UNPOPULATED_TARGET
    assert rec_qwen3.guard_ok is False
    assert rec_qwen3.model_id == "Qwen/Qwen3-0.6B"
    assert rec_qwen3.summary_synthesized is False
    assert rec_qwen3.anse_energy == ANSE_MAXIMUM_PAIN
    assert rec_qwen3.rollback_err == 0.0
    assert rec_qwen3.reasons == ("model_artifact_directory_empty",)
    assert verify_provenance_receipt(rec_qwen3) is True

    # Even with a valid PILOT18 lock or None/empty payload, missing model artifacts must fail closed.
    rec_none = reconcile_vault_lock_summary(None, model_artifact_present=False)
    assert rec_none.status == STATUS_UNPOPULATED_TARGET
    assert rec_none.valid is False
    assert rec_none.model_id == "unknown"
    assert verify_provenance_receipt(rec_none) is True

    rec_empty_p18 = reconcile_vault_lock_summary(_make_pilot18_lock_payload(), model_artifact_present=False)
    assert rec_empty_p18.status == STATUS_UNPOPULATED_TARGET
    assert rec_empty_p18.valid is False
    assert rec_empty_p18.anse_energy == ANSE_MAXIMUM_PAIN
    assert verify_provenance_receipt(rec_empty_p18) is True


# ---------------------------------------------------------------------------
# S5: Malformed/Corrupted Inputs, Validation & 5-Layer Security Gates
# ---------------------------------------------------------------------------


def test_s5_malformed_corrupted_inputs_and_security_compliance_gates() -> None:
    """S5: Fail-closed rejection of invalid/non-finite/corrupted vault locks and boundary inputs
    plus AST, AGPL-3.0, ZeroStubAudit, PRSecurityScanner, lateral movement, FORBIDDEN_ADDED,
    and OwnerOrderGuardrail compliance gates.
    """
    # 1. Canonical JSON edge cases (NumPy types, -0.0 normalization, invalid keys/types/NaN).
    raw_canon = canonical_json_bytes(
        {
            "b": np.bool_(True),
            "i": np.int64(4),
            "z": np.float64(-0.0),
            "a": np.array([1.0, -0.0]),
            "t": (None, "ok", False),
        }
    )
    assert b"-0.0" not in raw_canon
    with pytest.raises(ValueError, match="non-finite"):
        canonical_json_bytes({"x": float("nan")})
    with pytest.raises(ValueError, match="keys must be str"):
        canonical_json_bytes({1: "bad"})
    with pytest.raises(ValueError, match="Unsupported"):
        canonical_json_bytes({"obj": object()})

    # 2. Malformed / non-finite / tampered / forged vault lock rejection paths.
    r_bad_flag = reconcile_vault_lock_summary({}, model_artifact_present="yes")  # type: ignore[arg-type]
    assert r_bad_flag.status == STATUS_REJECTED_MALFORMED
    assert "invalid_model_artifact_present_flag" in r_bad_flag.reasons
    assert verify_provenance_receipt(r_bad_flag) is True

    r_non_map = reconcile_vault_lock_summary(["not_mapping"], model_artifact_present=True)
    assert r_non_map.status == STATUS_REJECTED_MALFORMED
    assert "lock_payload_not_mapping" in r_non_map.reasons

    r_nan = reconcile_vault_lock_summary({"bad": float("nan")}, model_artifact_present=True)
    assert r_nan.status == STATUS_REJECTED_MALFORMED
    assert "non_finite_or_unserializable_lock_payload" in r_nan.reasons

    bad_hex = _make_pilot18_lock_payload(include_sha=False)
    bad_hex["receipt_sha256"] = "not-hex"
    assert "invalid_receipt_sha256_format" in reconcile_vault_lock_summary(bad_hex, True).reasons

    tampered = _make_pilot18_lock_payload(include_sha=True)
    tampered["receipt_sha256"] = "0" * 64
    assert "corrupted_receipt_sha256_mismatch" in reconcile_vault_lock_summary(tampered, True).reasons

    missing_top = {"schema": "", "selected_winner": "", "preregistration": "bad", "virgin_vault_single_shot": "bad"}
    r_top = reconcile_vault_lock_summary(missing_top, True)
    assert r_top.status == STATUS_REJECTED_MALFORMED
    assert "missing_or_invalid_schema" in r_top.reasons
    assert "missing_or_invalid_selected_winner" in r_top.reasons
    assert "missing_or_invalid_preregistration" in r_top.reasons
    assert "missing_or_invalid_virgin_vault" in r_top.reasons

    bad_prereg = _make_pilot18_lock_payload(include_sha=False)
    bad_prereg["preregistration"] = {"experiment_id": "", "model_id": "", "domains": ["D0", "D0"]}
    r_pr = reconcile_vault_lock_summary(bad_prereg, True)
    assert "missing_experiment_id" in r_pr.reasons
    assert "missing_model_id" in r_pr.reasons
    assert "invalid_preregistration_domains" in r_pr.reasons

    bad_rb = _make_pilot18_lock_payload(include_sha=False)
    bad_rb["virgin_vault_single_shot"]["exact_bitwise_rollback_max_err"] = -0.1
    assert "invalid_exact_bitwise_rollback_max_err" in reconcile_vault_lock_summary(bad_rb, True).reasons

    bad_blk = _make_pilot18_lock_payload(include_sha=False)
    bad_blk["virgin_vault_single_shot"]["fp32_reference"] = "bad"
    bad_blk["virgin_vault_single_shot"]["naive_nf4_baseline"]["ece"] = 2.0
    bad_blk["virgin_vault_single_shot"]["selected_winner"]["macro_nll"] = -1.0
    r_blk = reconcile_vault_lock_summary(bad_blk, True)
    assert "invalid_block_type:fp32_reference" in r_blk.reasons
    assert "invalid_ece:naive_nf4_baseline" in r_blk.reasons
    assert "invalid_macro_nll:selected_winner" in r_blk.reasons

    bad_pd = _make_pilot18_lock_payload(include_sha=False)
    bad_pd["virgin_vault_single_shot"]["naive_nf4_baseline"]["per_domain"] = "bad"
    bad_pd["virgin_vault_single_shot"]["selected_winner"]["per_domain"] = {"wrong": 1.0}
    bad_pd["virgin_vault_single_shot"]["fp32_reference"]["per_domain"]["D0_general_prose"] = -2.0
    r_pd = reconcile_vault_lock_summary(bad_pd, True)
    assert "invalid_per_domain:naive_nf4_baseline" in r_pd.reasons
    assert "domain_key_mismatch:selected_winner" in r_pd.reasons
    assert "invalid_domain_nll:fp32_reference:D0_general_prose" in r_pd.reasons

    bad_mean = _make_pilot18_lock_payload(include_sha=False)
    bad_mean["virgin_vault_single_shot"]["selected_winner"]["macro_nll"] = 9.99
    assert "macro_nll_mean_mismatch:selected_winner" in reconcile_vault_lock_summary(bad_mean, True).reasons

    bad_st1 = _make_pilot18_lock_payload(include_sha=False)
    bad_st1["storage_reports"] = {}
    assert "missing_or_invalid_storage_reports" in reconcile_vault_lock_summary(bad_st1, True).reasons

    bad_st2 = _make_pilot18_lock_payload(include_sha=False)
    bad_st2["storage_reports"][PILOT18_WINNER_ARM] = "bad"
    assert "invalid_winner_storage_report" in reconcile_vault_lock_summary(bad_st2, True).reasons

    bad_st3 = _make_pilot18_lock_payload(include_sha=False)
    bad_st3["storage_reports"][PILOT18_WINNER_ARM]["bits_per_param"] = -1.0
    assert "invalid_storage_report_metrics" in reconcile_vault_lock_summary(bad_st3, True).reasons

    bad_st4 = _make_pilot18_lock_payload(include_sha=False)
    bad_st4["storage_reports"][PILOT18_WINNER_ARM]["storage_ratio_vs_fp16"] = 0.95
    assert "storage_ratio_inconsistency" in reconcile_vault_lock_summary(bad_st4, True).reasons

    bad_ver = _make_pilot18_lock_payload(include_sha=False, verdict="MAYBE")
    assert "unknown_lock_verdict" in reconcile_vault_lock_summary(bad_ver, True).reasons

    assert (
        "config_domain_count_mismatch"
        in reconcile_vault_lock_summary(_make_pilot18_lock_payload(include_sha=False), True, config=HessianOFCJSConfig(num_domains=2)).reasons
    )

    nonzero_rb = _make_pilot18_lock_payload(include_sha=False)
    nonzero_rb["virgin_vault_single_shot"]["exact_bitwise_rollback_max_err"] = 0.01
    assert "nonzero_rollback_error_on_pass" in reconcile_vault_lock_summary(nonzero_rb, True).reasons

    forged_pass = _make_pilot14_lock_payload(verdict="PASS")
    assert "forged_pass_verdict_guard_violation" in reconcile_vault_lock_summary(forged_pass, True).reasons

    bad_fail = _make_pilot18_lock_payload(include_sha=False, verdict="FAIL")
    assert "inconsistent_fail_verdict_on_passing_metrics" in reconcile_vault_lock_summary(bad_fail, True).reasons

    # 3. Exhaustive dataclass & function input boundary validation.
    with pytest.raises(ValueError, match="num_domains"):
        HessianOFCJSConfig(num_domains=0)
    with pytest.raises(ValueError, match="num_domains"):
        HessianOFCJSConfig(num_domains=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lambda_reg"):
        HessianOFCJSConfig(lambda_reg=0.0)
    with pytest.raises(ValueError, match="lambda_reg"):
        HessianOFCJSConfig(lambda_reg=float("nan"))
    with pytest.raises(ValueError, match="lambda_reg"):
        HessianOFCJSConfig(lambda_reg=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_d0_drift_pct"):
        HessianOFCJSConfig(max_d0_drift_pct=-0.5)
    with pytest.raises(ValueError, match="d0_domain_index"):
        HessianOFCJSConfig(num_domains=4, d0_domain_index=4)
    with pytest.raises(ValueError, match="domain_weights"):
        HessianOFCJSConfig(num_domains=2, domain_weights=[0.5, 0.5])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="domain_weights length"):
        HessianOFCJSConfig(num_domains=4, domain_weights=(0.5, 0.5))
    with pytest.raises(ValueError, match="charter_cost_policy"):
        HessianOFCJSConfig(charter_cost_policy="paid")

    with pytest.raises(ValueError, match="domain_id"):
        DomainTelemetry("", nll=1.0, ece=0.01)
    with pytest.raises(ValueError, match="ece"):
        DomainTelemetry("D0", nll=1.0, ece=1.5)
    with pytest.raises(ValueError, match="probs"):
        DomainTelemetry("D0", nll=1.0, ece=0.01, probs=[1.0])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="1D sequence"):
        compute_js_divergence_norm("bad", [1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="convertible"):
        compute_js_divergence_norm([object()], [1.0])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="non-empty 1D"):
        compute_js_divergence_norm([[0.5, 0.5]], [0.5, 0.5])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-finite"):
        compute_js_divergence_norm([float("nan"), 0.5], [0.5, 0.5])
    with pytest.raises(ValueError, match="non-negative"):
        compute_js_divergence_norm([-0.1, 1.1], [0.5, 0.5])
    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_js_divergence_norm([0.2, 0.2], [0.5, 0.5])
    with pytest.raises(ValueError, match="identical length"):
        compute_js_divergence_norm([0.5, 0.5], [1.0])

    with pytest.raises(ValueError, match="state_err"):
        solve_hessian_ofc_step("bad", [1.0], 1.0, 1.0, 0.05, [1.0], [1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="convertible"):
        solve_hessian_ofc_step([object()], [1.0], 1.0, 1.0, 0.05, [1.0], [1.0])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="non-empty 1D"):
        solve_hessian_ofc_step([], [], 1.0, 1.0, 0.05, [1.0], [1.0])
    with pytest.raises(ValueError, match="non-finite"):
        solve_hessian_ofc_step([float("inf")], [1.0], 1.0, 1.0, 0.05, [1.0], [1.0])
    with pytest.raises(ValueError, match="hessian_diag"):
        solve_hessian_ofc_step([1.0], "bad", 1.0, 1.0, 0.05, [1.0], [1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="convertible"):
        solve_hessian_ofc_step([1.0], [object()], 1.0, 1.0, 0.05, [1.0], [1.0])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="shape"):
        solve_hessian_ofc_step([1.0, 2.0], [1.0], 1.0, 1.0, 0.05, [1.0], [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        solve_hessian_ofc_step([1.0], [-1.0], 1.0, 1.0, 0.05, [1.0], [1.0])
    with pytest.raises(ValueError, match="q_cost"):
        solve_hessian_ofc_step([1.0], [1.0], "bad", 1.0, 0.05, [1.0], [1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="q_cost"):
        solve_hessian_ofc_step([1.0], [1.0], [object()], 1.0, 0.05, [1.0], [1.0])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="shape"):
        solve_hessian_ofc_step([1.0, 2.0], [1.0, 1.0], [1.0], 1.0, 0.05, [1.0], [1.0])
    with pytest.raises(ValueError, match="strictly positive"):
        solve_hessian_ofc_step([1.0], [1.0], [0.0], 1.0, 0.05, [1.0], [1.0])

    cfg1 = HessianOFCJSConfig(num_domains=1)
    t0 = DomainTelemetry("D0", nll=2.0, ece=0.02)
    with pytest.raises(ValueError, match="HessianOFCJSConfig"):
        evaluate_multi_domain_guard((t0,), (t0,), "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sequences"):
        evaluate_multi_domain_guard("bad", (t0,), cfg1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exactly 1"):
        evaluate_multi_domain_guard((t0, t0), (t0,), cfg1)
    with pytest.raises(ValueError, match="DomainTelemetry"):
        evaluate_multi_domain_guard(("bad",), (t0,), cfg1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Domain mismatch"):
        evaluate_multi_domain_guard((t0,), (DomainTelemetry("D1", nll=2.0, ece=0.02),), cfg1)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_multi_domain_guard((t0, t0), (t0, t0), HessianOFCJSConfig(num_domains=2))
    with pytest.raises(ValueError, match="proposed_control"):
        evaluate_multi_domain_guard((t0,), (t0,), cfg1, proposed_control="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="proposed_control"):
        evaluate_multi_domain_guard((t0,), (t0,), cfg1, proposed_control=[float("nan")])

    # 4. GovernorDecision / VaultLockReceipt __post_init__ & verify_provenance_receipt tamper tests.
    valid_dec = evaluate_multi_domain_guard((t0,), (DomainTelemetry("D0", nll=1.9, ece=0.01),), cfg1)
    dec_d = valid_dec.__dict__
    with pytest.raises(ValueError, match="schema"):
        GovernorDecision(**{**dec_d, "schema": "bad"})
    with pytest.raises(ValueError, match="object_type"):
        GovernorDecision(**{**dec_d, "object_type": "bad"})
    with pytest.raises(ValueError, match="charter_cost_policy"):
        GovernorDecision(**{**dec_d, "charter_cost_policy": "bad"})
    with pytest.raises(ValueError, match="verdict"):
        GovernorDecision(**{**dec_d, "verdict": "MAYBE"})
    with pytest.raises(ValueError, match="domains_improved"):
        GovernorDecision(**{**dec_d, "domains_improved": 9})
    with pytest.raises(ValueError, match="rollback_err"):
        GovernorDecision(**{**dec_d, "rollback_err": -1.0})
    with pytest.raises(ValueError, match="effective_control"):
        GovernorDecision(**{**dec_d, "effective_control": (0.0, 0.0)})
    with pytest.raises(ValueError, match="provenance_sha256"):
        GovernorDecision(**{**dec_d, "provenance_sha256": "short"})

    valid_rec = reconcile_vault_lock_summary(_make_pilot18_lock_payload(), True)
    rec_d = valid_rec.__dict__
    with pytest.raises(ValueError, match="schema"):
        VaultLockReceipt(**{**rec_d, "schema": "bad"})
    with pytest.raises(ValueError, match="object_type"):
        VaultLockReceipt(**{**rec_d, "object_type": "bad"})
    with pytest.raises(ValueError, match="charter_cost_policy"):
        VaultLockReceipt(**{**rec_d, "charter_cost_policy": "bad"})
    with pytest.raises(ValueError, match="status"):
        VaultLockReceipt(**{**rec_d, "status": "BAD"})
    with pytest.raises(ValueError, match="verdict"):
        VaultLockReceipt(**{**rec_d, "verdict": "BAD"})
    with pytest.raises(ValueError, match="domains_improved"):
        VaultLockReceipt(**{**rec_d, "domains_improved": 99})
    with pytest.raises(ValueError, match="rollback_err"):
        VaultLockReceipt(**{**rec_d, "rollback_err": -0.1})
    with pytest.raises(ValueError, match="lock_sha256"):
        VaultLockReceipt(**{**rec_d, "lock_sha256": "bad"})
    with pytest.raises(ValueError, match="provenance_sha256"):
        VaultLockReceipt(**{**rec_d, "provenance_sha256": "bad"})

    assert verify_provenance_receipt("not-a-receipt") is False  # type: ignore[arg-type]
    assert verify_provenance_receipt(GovernorDecision(**{**dec_d, "provenance_sha256": "0" * 64})) is False

    # Rehashed forged semantic invariants must still fail verification.
    forged_dec_dict = copy.deepcopy(valid_dec.to_dict())
    forged_dec_dict["rollback_triggered"] = True
    forged_dec = GovernorDecision(
        **{
            **dec_d,
            "rollback_triggered": True,
            "provenance_sha256": compute_canonical_sha256(forged_dec_dict, exclude_keys=("provenance_sha256",)),
        }
    )
    assert verify_provenance_receipt(forged_dec) is False

    forged_fail_dict = copy.deepcopy(valid_dec.to_dict())
    forged_fail_dict["guard_ok"] = False
    forged_fail_dict["verdict"] = "FAIL"
    forged_fail = GovernorDecision(
        **{
            **dec_d,
            "guard_ok": False,
            "verdict": "FAIL",
            "provenance_sha256": compute_canonical_sha256(forged_fail_dict, exclude_keys=("provenance_sha256",)),
        }
    )
    assert verify_provenance_receipt(forged_fail) is False

    forged_rec1_dict = copy.deepcopy(valid_rec.to_dict())
    forged_rec1_dict["valid"] = False
    forged_rec1 = VaultLockReceipt(
        **{
            **rec_d,
            "valid": False,
            "provenance_sha256": compute_canonical_sha256(forged_rec1_dict, exclude_keys=("provenance_sha256",)),
        }
    )
    assert verify_provenance_receipt(forged_rec1) is False

    forged_rec2_dict = copy.deepcopy(valid_rec.to_dict())
    forged_rec2_dict["status"] = STATUS_UNPOPULATED_TARGET
    forged_rec2 = VaultLockReceipt(
        **{
            **rec_d,
            "status": STATUS_UNPOPULATED_TARGET,
            "provenance_sha256": compute_canonical_sha256(forged_rec2_dict, exclude_keys=("provenance_sha256",)),
        }
    )
    assert verify_provenance_receipt(forged_rec2) is False

    # 5. Cleanroom AST import audit, AGPL-3.0, ZeroStubAudit, PRSecurityScanner,
    #    lateral movement, FORBIDDEN_ADDED, and OwnerOrderGuardrail compliance gates.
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
        "test_no_lateral_movement_dyn62", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path("pr_gatekeeper_dyn62", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/reine_hessian_ofc_js_vault_governor.py", TARGET_MODULE_PATH),
        ("tests/test_reine_hessian_ofc_js_vault_governor_scenarios.py", TEST_FILE_PATH),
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

    # Confirm serialized JSON receipts contain zero forbidden patterns.
    for payload_obj in (valid_rec.to_dict(), valid_dec.to_dict()):
        serialized = json.dumps(payload_obj, sort_keys=True)
        assert gatekeeper.forbidden_scan(f"diff --git a/x.py b/x.py\n+++ b/x.py\n+R = {serialized!r}") == []

    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert CHARTER_COST_POLICY in doc_text
        assert "64" in doc_text
        assert "63" in doc_text
        assert "62" in doc_text
        assert "NEURAL-CTRL-DYN-62" in doc_text
        assert "NEURAL-CTRL-DYN-61" in doc_text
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
        assert "+1.025%" in doc_text
        assert "+1.03%" in doc_text
        assert "qwen3_06b" in doc_text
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
        "feat(swarm): Reine-Cortex Hessian-Preconditioned OFC Jensen-Shannon "
        "Trust-Region Governor and Vault Lock Summary Reconciler (PILOT14 & PILOT18)"
    )
    pr_body = (
        "Implements NEURAL-CTRL-DYN-62 cleanroom Hessian-preconditioned OFC Jensen-Shannon "
        "trust-region governor, primal-dual multi-domain barrier guard, and read-only vault "
        "lock summary reconciler for PILOT14 and PILOT18 under 0.00 EUR / 0.00 USD."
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
        pr_number=1262,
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
    assert GOVERNOR_SCHEMA and GOVERNOR_DECISION_OBJECT and VAULT_SUMMARY_OBJECT
