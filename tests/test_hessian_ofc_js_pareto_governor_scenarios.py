# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic CPU scenario tests for NEURAL-CTRL-DYN-55: Hessian-OFC JS-Pareto Gain Governor."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hivemind.security.owner_order_guardrail import (
    RequestIntentCategory,
    classify_request_intent,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner
from hivemind.swarm.hessian_ofc_js_pareto_governor import (
    ANSE_MAXIMUM_PAIN,
    GOVERNOR_RECEIPT_OBJECT,
    GOVERNOR_SCHEMA,
    LN2,
    VERDICT_HONEST_FAIL,
    VERDICT_LOCKED_PASS,
    DomainEvalMetrics,
    GovernorDecisionReceipt,
    HessianOFCConfig,
    compute_canonical_receipt_sha256,
    compute_hessian_ofc_gain,
    compute_js_trust_scale,
    compute_ppl_delta_pct,
    compute_quant_recovery_ratio,
    evaluate_pareto_domain_gate,
    govern_low_rank_actuation,
    jensen_shannon_divergence_probs,
    verify_governor_receipt_digest,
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
    """CI-safe AST stub verifier mirroring ``ZeroStubAudit`` when ``gwaya`` is absent."""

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
TARGET_MODULE_PATH = (
    REPO_ROOT / "src" / "hivemind" / "swarm" / "hessian_ofc_js_pareto_governor.py"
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


def _build_pilot18_domains() -> tuple[DomainEvalMetrics, ...]:
    """PILOT18-calibrated 4-domain NF4 d=4 metrics (dNLL=-0.073691, 74.34% rec, -9.06% ECE)."""
    # Exact macro base_nll = 1.992601, cand_nll = 1.918910 (dNLL = -0.073691, PPL = -7.1041%),
    # fp16_nll = 1.893474 (recovery = 0.073691 / 0.099127 = 74.3400%),
    # base_ece = 0.040000 -> cand_ece = 0.036376 (relative ECE delta = -9.0600%).
    return (
        DomainEvalMetrics(
            domain_id="d0_general",
            base_nll=1.960000,
            cand_nll=1.908000,
            base_ece=0.038000,
            cand_ece=0.034556,
            fp16_nll=1.870000,
        ),
        DomainEvalMetrics(
            domain_id="d1_code",
            base_nll=2.020000,
            cand_nll=1.932000,
            base_ece=0.042000,
            cand_ece=0.038196,
            fp16_nll=1.910000,
        ),
        DomainEvalMetrics(
            domain_id="d2_math",
            base_nll=2.010404,
            cand_nll=1.925640,
            base_ece=0.040000,
            cand_ece=0.036376,
            fp16_nll=1.903896,
        ),
        DomainEvalMetrics(
            domain_id="d3_science",
            base_nll=1.980000,
            cand_nll=1.910000,
            base_ece=0.040000,
            cand_ece=0.036376,
            fp16_nll=1.890000,
        ),
    )


def _build_pilot14_domains() -> tuple[DomainEvalMetrics, ...]:
    """PILOT14-calibrated ModernBERT-base metrics (cand_nll 1.2750 vs 1.2749, d0 +1.03%)."""
    # Exact macro base_nll = 1.2749, cand_nll = 1.2750 (dNLL = +0.0001),
    # d0_general relative delta = +0.0103 (+1.03%) while ECE improved (-29.57%).
    return (
        DomainEvalMetrics(
            domain_id="d0_general",
            base_nll=1.260000,
            cand_nll=1.272978,
            base_ece=0.050411,
            cand_ece=0.035503,
        ),
        DomainEvalMetrics(
            domain_id="d1_code",
            base_nll=1.280000,
            cand_nll=1.267422,
            base_ece=0.050411,
            cand_ece=0.035503,
        ),
        DomainEvalMetrics(
            domain_id="d2_math",
            base_nll=1.284800,
            cand_nll=1.284800,
            base_ece=0.050411,
            cand_ece=0.035503,
        ),
        DomainEvalMetrics(
            domain_id="d3_science",
            base_nll=1.274800,
            cand_nll=1.274800,
            base_ece=0.050411,
            cand_ece=0.035503,
        ),
    )


def test_scenario_s1_pilot18_nf4_d4_hessian_ofc_js_norm_locked_pass() -> None:
    """S1: PILOT18-calibrated NF4 d=4 Hessian-OFC + JS-Norm 4/4 domain LOCKED_PASS reproduction."""
    rng = np.random.default_rng(20261128)
    domains = _build_pilot18_domains()
    cfg = HessianOFCConfig(
        rank_d=4,
        lambda_u=0.25,
        tau_js=0.015,
        max_domain_rel_regression=0.0,
        min_agg_dnll=-0.001,
        max_dece=0.0,
    )
    assert cfg.to_dict()["rank_d"] == 4
    assert domains[0].to_dict()["domain_id"] == "d0_general"

    # Immutability check on frozen dataclasses
    with pytest.raises(FrozenInstanceError):
        cfg.rank_d = 8  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        domains[0].cand_nll = 1.0  # type: ignore[misc]

    # Deterministic 2D probability batch (16 positions x 8 vocab) with small, well-calibrated logit shift
    base_logits = rng.normal(loc=0.0, scale=1.2, size=(16, 8))
    cand_logits = base_logits + rng.normal(loc=0.0, scale=0.08, size=(16, 8))
    p_base = np.exp(base_logits - np.max(base_logits, axis=-1, keepdims=True))
    p_base /= np.sum(p_base, axis=-1, keepdims=True)
    p_cand = np.exp(cand_logits - np.max(cand_logits, axis=-1, keepdims=True))
    p_cand /= np.sum(p_cand, axis=-1, keepdims=True)

    hessian_diag = np.array([4.5, 2.25, 1.0, 0.75], dtype=np.float64)
    raw_delta = np.array([-0.042, 0.031, -0.019, 0.014], dtype=np.float64)

    actuated, receipt = govern_low_rank_actuation(
        raw_delta,
        hessian_diag,
        p_base,
        p_cand,
        domains,
        cfg,
        arm_id="ARM5_NF4_D4_HESSIAN_OFC_JS_NORM",
        vault_lock_ref="pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json",
        summary_telemetry_bridged=True,
    )

    assert isinstance(receipt, GovernorDecisionReceipt)
    assert receipt.verdict == VERDICT_LOCKED_PASS
    assert receipt.actuation_applied is True
    assert receipt.summary_telemetry_bridged is True
    assert receipt.vault_lock_ref == "pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json"
    assert receipt.domains_passed == 4
    assert receipt.domains_total == 4
    assert receipt.failing_domains == ()
    assert receipt.failure_reasons == ()

    # Exact PILOT18 empirical telemetry verification
    assert receipt.agg_dnll == pytest.approx(-0.073691, abs=1e-6)
    assert receipt.ppl_delta_pct == pytest.approx(-7.104, abs=1e-3)
    assert receipt.quant_recovery_ratio == pytest.approx(0.7434, abs=1e-4)
    assert receipt.quant_recovery_pct == pytest.approx(74.34, abs=1e-2)
    assert receipt.ece_rel_delta_pct == pytest.approx(-9.06, abs=1e-2)
    assert receipt.agg_dece < 0.0
    assert receipt.anse_energy_proxy == pytest.approx(-0.073691, abs=1e-6)

    # Exact closed-form OFC gain verification & JS trust scale
    expected_gains = hessian_diag / (hessian_diag + cfg.lambda_u)
    assert np.allclose(receipt.ofc_gains, expected_gains, atol=1e-12)
    assert receipt.effective_dof_trace == pytest.approx(float(np.sum(expected_gains)), abs=1e-12)
    assert 0.0 <= receipt.js_divergence_nats <= cfg.tau_js
    assert receipt.js_trust_scale == pytest.approx(1.0, abs=1e-12)
    assert receipt.selected_alpha == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(actuated, raw_delta * expected_gains, atol=1e-12)
    assert verify_governor_receipt_digest(receipt) is True

    # Also verify explicit nll_fp16_ref override path and zero-ECE baseline edge case
    domains_no_fp16 = tuple(
        DomainEvalMetrics(d.domain_id, d.base_nll, d.cand_nll, 0.0, 0.0) for d in domains
    )
    _, receipt_explicit_fp16 = govern_low_rank_actuation(
        raw_delta,
        hessian_diag,
        p_base,
        p_cand,
        domains_no_fp16,
        cfg,
        nll_fp16_ref=1.893474,
    )
    assert receipt_explicit_fp16.quant_recovery_pct == pytest.approx(74.34, abs=1e-2)
    assert receipt_explicit_fp16.ece_rel_delta_pct == 0.0

    # Also verify no FP16 reference returns None cleanly & default config path
    _, receipt_default_cfg = govern_low_rank_actuation(
        raw_delta,
        hessian_diag,
        p_base,
        p_cand,
        domains_no_fp16,
    )
    assert receipt_default_cfg.quant_recovery_ratio is None
    assert receipt_default_cfg.quant_recovery_pct is None


def test_scenario_s2_pilot14_modernbert_single_domain_regression_honest_fail_veto() -> None:
    """S2: PILOT14-calibrated ModernBERT d0 +1.03% & 1.2750 vs 1.2749 HONEST_FAIL veto to zero."""
    domains = _build_pilot14_domains()

    # Check direct Pareto gate under both strict (0.0) and +1.0% general-guard tolerance
    gate_strict = evaluate_pareto_domain_gate(
        domains,
        max_domain_rel_regression=0.0,
        min_agg_dnll=0.0,
        max_dece=0.0,
    )
    gate_1pct = evaluate_pareto_domain_gate(
        domains,
        max_domain_rel_regression=0.01,
        min_agg_dnll=-1e-6,
        max_dece=0.0,
    )
    for gate in (gate_strict, gate_1pct):
        assert gate.passed is False
        assert gate.agg_base_nll == pytest.approx(1.2749, abs=1e-6)
        assert gate.agg_cand_nll == pytest.approx(1.2750, abs=1e-6)
        assert gate.agg_dnll == pytest.approx(+0.0001, abs=1e-6)
        assert gate.worst_domain_id == "d0_general"
        assert gate.worst_domain_rel_delta == pytest.approx(+0.0103, abs=1e-5)
        assert gate.failing_domains == ("d0_general",)
        assert gate.domains_passed == 3
        assert gate.domains_total == 4
        assert any("domain_regression:d0_general" in r for r in gate.failure_reasons)
        assert any("agg_dnll_insufficient" in r for r in gate.failure_reasons)
        gate_dict = gate.to_dict()
        assert gate_dict["worst_domain_id"] == "d0_general"
        assert gate_dict["per_domain_passed"]["d0_general"] is False

    # Run full governor: verify atomic zero-actuation veto despite ECE improvement (-29.57%)
    p_base = np.array([0.55, 0.25, 0.15, 0.05], dtype=np.float64)
    p_cand = np.array([0.53, 0.26, 0.16, 0.05], dtype=np.float64)
    hessian_diag = np.array([1.8, 1.1, 0.6, 0.3], dtype=np.float64)
    raw_delta = np.array([0.05, -0.04, 0.03, -0.02], dtype=np.float64)

    cfg = HessianOFCConfig(rank_d=4, lambda_u=0.5, tau_js=0.02, max_domain_rel_regression=0.01)
    actuated, receipt = govern_low_rank_actuation(
        raw_delta,
        hessian_diag,
        p_base,
        p_cand,
        domains,
        cfg,
        arm_id="PILOT14_MODERNBERT_UNREG_FISHER",
        vault_lock_ref="pilot14_modernbert_base_vault.lock.json",
    )

    assert receipt.verdict == VERDICT_HONEST_FAIL
    assert receipt.actuation_applied is False
    assert receipt.selected_alpha == 0.0
    assert receipt.anse_energy_proxy == ANSE_MAXIMUM_PAIN
    assert receipt.ece_rel_delta_pct == pytest.approx(-29.57, abs=0.05)
    assert np.array_equal(actuated, np.zeros_like(raw_delta))
    assert all(g == 0.0 for g in receipt.effective_gain_vector)
    assert verify_governor_receipt_digest(receipt) is True

    # Also verify ECE inflation alone triggers HONEST_FAIL (including 0.0 -> positive ECE baseline)
    ece_inflated = (
        DomainEvalMetrics("d0_general", 2.0, 1.95, 0.0, 0.015),
        DomainEvalMetrics("d1_code", 2.0, 1.94, 0.0, 0.015),
    )
    gate_ece = evaluate_pareto_domain_gate(ece_inflated, 0.0, -1e-6, 0.0)
    assert gate_ece.passed is False
    assert gate_ece.ece_rel_delta_pct == 100.0
    assert any("ece_inflation" in r for r in gate_ece.failure_reasons)


def test_scenario_s3_high_js_divergence_trust_damping_and_alpha_backtracking() -> None:
    """S3: High JS-divergence spike triggers sqrt(tau_js / JS) damping and alpha-backtracking recovery."""
    p_base = np.array([0.90, 0.05, 0.03, 0.02], dtype=np.float64)
    p_spike = np.array([0.10, 0.70, 0.15, 0.05], dtype=np.float64)

    js_spike = jensen_shannon_divergence_probs(p_base, p_spike)
    js_sym = jensen_shannon_divergence_probs(p_spike, p_base)
    assert js_spike == pytest.approx(js_sym, abs=1e-12)
    assert 0.30 < js_spike <= LN2

    # Disjoint supports hit exact ln(2) upper bound; identical distributions hit exact 0.0
    assert jensen_shannon_divergence_probs([1.0, 0.0], [0.0, 1.0]) == pytest.approx(LN2, abs=1e-12)
    assert jensen_shannon_divergence_probs(p_base, p_base) == 0.0

    # Continuous sqrt(tau_js / max(js_div, 1e-12)) damping check
    tau_js = 0.04
    scale = compute_js_trust_scale(js_spike, tau_js)
    expected_scale = math.sqrt(tau_js / js_spike)
    assert scale == pytest.approx(expected_scale, abs=1e-12)
    assert 0.0 < scale < 1.0
    assert compute_js_trust_scale(0.0, tau_js) == 1.0

    domains = _build_pilot18_domains()
    hessian_diag = np.array([3.0, 2.0, 1.0, 0.5], dtype=np.float64)
    raw_delta = np.array([0.08, -0.06, 0.04, -0.02], dtype=np.float64)

    # 1. Direct governance (no backtracking): applies continuous sqrt(tau_js / JS) damping
    cfg_bt = HessianOFCConfig(
        rank_d=4,
        lambda_u=0.5,
        tau_js=tau_js,
        backtrack_alphas=(1.0, 0.75, 0.5, 0.25, 0.125),
    )
    actuated_direct, receipt_direct = govern_low_rank_actuation(
        raw_delta,
        hessian_diag,
        p_base,
        p_spike,
        domains,
        cfg_bt,
        enable_backtracking=False,
    )
    assert receipt_direct.verdict == VERDICT_LOCKED_PASS
    assert receipt_direct.js_trust_scale == pytest.approx(expected_scale, abs=1e-12)
    assert np.allclose(
        actuated_direct,
        raw_delta * (expected_scale * np.asarray(receipt_direct.ofc_gains)),
        atol=1e-12,
    )

    # 2. Built-in convex interpolant alpha-backtracking recovers JS <= tau_js
    actuated_bt, receipt_bt = govern_low_rank_actuation(
        raw_delta,
        hessian_diag,
        p_base,
        p_spike,
        domains,
        cfg_bt,
        enable_backtracking=True,
    )
    assert receipt_bt.verdict == VERDICT_LOCKED_PASS
    assert receipt_bt.backtrack_steps >= 1
    assert receipt_bt.selected_alpha < 1.0
    assert receipt_bt.js_divergence_nats <= tau_js
    assert receipt_bt.js_trust_scale == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.norm(actuated_bt) > 0.0
    assert verify_governor_receipt_digest(receipt_bt) is True

    # 3. Custom deterministic alpha_evaluator callback backtracking recovery
    def _eval_alpha(alpha: float, trial_delta: np.ndarray) -> tuple[tuple[DomainEvalMetrics, ...], np.ndarray]:
        assert trial_delta.shape == raw_delta.shape
        p_interp = (1.0 - alpha) * p_base + alpha * p_spike
        # Simulate aggressive step (alpha >= 0.5) regressing d0, smaller alpha recovering 4/4 Pareto
        if alpha >= 0.5:
            return _build_pilot14_domains(), p_interp
        interp_doms = tuple(
            DomainEvalMetrics(
                d.domain_id,
                d.base_nll,
                (1.0 - alpha) * d.base_nll + alpha * d.cand_nll,
                d.base_ece,
                (1.0 - alpha) * d.base_ece + alpha * d.cand_ece,
                d.fp16_nll,
            )
            for d in domains
        )
        return interp_doms, p_interp

    actuated_cb, receipt_cb = govern_low_rank_actuation(
        raw_delta,
        hessian_diag,
        p_base,
        p_spike,
        domains,
        cfg_bt,
        alpha_evaluator=_eval_alpha,
    )
    assert receipt_cb.verdict == VERDICT_LOCKED_PASS
    assert receipt_cb.selected_alpha <= 0.25
    assert receipt_cb.js_divergence_nats <= tau_js
    assert np.linalg.norm(actuated_cb) > 0.0

    # 4. Unrecoverable JS spike (tiny tau_js beyond smallest alpha) triggers HONEST_FAIL veto
    cfg_tight = HessianOFCConfig(
        rank_d=4,
        lambda_u=0.5,
        tau_js=1e-6,
        backtrack_alphas=(1.0, 0.5),
    )
    actuated_veto, receipt_veto = govern_low_rank_actuation(
        raw_delta,
        hessian_diag,
        p_base,
        p_spike,
        domains,
        cfg_tight,
        enable_backtracking=True,
    )
    assert receipt_veto.verdict == VERDICT_HONEST_FAIL
    assert receipt_veto.actuation_applied is False
    assert np.array_equal(actuated_veto, np.zeros_like(raw_delta))
    assert any("js_trust_region_exceeded" in r for r in receipt_veto.failure_reasons)


def test_scenario_s4_degenerate_and_extreme_hessian_curvature_spectral_bounds() -> None:
    """S4: Near-singular (h_i -> 0) and extreme (h_i >> lambda_u) curvature spectral bounds & zero NaN/Inf."""
    h_extreme = np.array([0.0, 1e-300, 1e-12, 1.0, 1e12, 1e300], dtype=np.float64)
    gains, tr_k = compute_hessian_ofc_gain(h_extreme, lambda_u=1.0)

    assert np.all(np.isfinite(gains))
    assert math.isfinite(tr_k)
    assert np.all(gains >= 0.0)
    assert np.all(gains <= 1.0)
    assert gains[0] == 0.0
    assert gains[1] == pytest.approx(1e-300, rel=1e-12)
    assert gains[2] == pytest.approx(1e-12, rel=1e-9)
    assert gains[3] == pytest.approx(0.5, abs=1e-15)
    assert gains[4] == pytest.approx(1.0 - 1e-12, rel=1e-12)
    assert gains[5] == pytest.approx(1.0, abs=1e-15)
    assert tr_k == pytest.approx(float(np.sum(gains)), abs=1e-12)
    assert 0.0 <= tr_k <= float(h_extreme.size)

    # All-zero singular Hessian yields exact 0.0 gains and exact 0.0 trace
    zero_gains, zero_tr = compute_hessian_ofc_gain([0.0, 0.0, 0.0, 0.0], lambda_u=0.5)
    assert np.array_equal(zero_gains, np.zeros(4))
    assert zero_tr == 0.0

    # Rank-d top-k selection zeros non-dominant modes deterministically while preserving shape
    gains_r2, tr_r2 = compute_hessian_ofc_gain(h_extreme, lambda_u=1.0, rank_d=2)
    assert gains_r2.shape == h_extreme.shape
    assert int(np.count_nonzero(gains_r2)) == 2
    assert gains_r2[4] > 0.99 and gains_r2[5] == pytest.approx(1.0)
    assert np.all(gains_r2[:4] == 0.0)
    assert tr_r2 == pytest.approx(float(gains_r2[4] + gains_r2[5]), abs=1e-12)

    # Spectral sub-range clipping [0.1, 0.8]
    gains_clip, _ = compute_hessian_ofc_gain([0.0, 1.0, 100.0], lambda_u=1.0, clip_min=0.1, clip_max=0.8)
    assert np.allclose(gains_clip, [0.1, 0.5, 0.8], atol=1e-12)

    # Near-zero denominator protection in quantization recovery ratio
    rec_eps = compute_quant_recovery_ratio(2.0, 1.99, 2.0, eps=1e-6)
    assert math.isfinite(rec_eps)
    assert rec_eps == pytest.approx(0.01 / 1e-6, rel=1e-9)
    assert compute_ppl_delta_pct(0.0) == 0.0


def test_scenario_s5_invariants_receipt_idempotence_and_security_gates() -> None:
    """S5: Invalid input invariants, deterministic SHA-256 idempotence, and security/stub compliance."""
    # 1. Invalid input invariant tests across every entry point
    with pytest.raises(ValueError, match="non-empty string"):
        DomainEvalMetrics("   ", 2.0, 1.9)
    with pytest.raises(ValueError, match="strictly positive"):
        DomainEvalMetrics("d0", -1.0, 1.9)
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        DomainEvalMetrics("d0", 2.0, 1.9, base_ece=1.2)
    with pytest.raises(ValueError, match="weight"):
        DomainEvalMetrics("d0", 2.0, 1.9, weight=0.0)
    with pytest.raises(ValueError, match="fp16_nll"):
        DomainEvalMetrics("d0", 2.0, 1.9, fp16_nll=0.0)
    with pytest.raises(TypeError, match="real number"):
        DomainEvalMetrics("d0", True, 1.9)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        DomainEvalMetrics("d0", float("nan"), 1.9)

    with pytest.raises(TypeError, match="integer"):
        HessianOFCConfig(rank_d=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 1"):
        HessianOFCConfig(rank_d=0)
    with pytest.raises(ValueError, match="lambda_u"):
        HessianOFCConfig(lambda_u=0.0)
    with pytest.raises(ValueError, match="tau_js"):
        HessianOFCConfig(tau_js=-0.1)
    with pytest.raises(ValueError, match="max_domain_rel_regression"):
        HessianOFCConfig(max_domain_rel_regression=-0.01)
    with pytest.raises(ValueError, match="min_agg_dnll"):
        HessianOFCConfig(min_agg_dnll=0.05)
    with pytest.raises(ValueError, match="max_dece"):
        HessianOFCConfig(max_dece=-0.01)
    with pytest.raises(ValueError, match="recovery_eps"):
        HessianOFCConfig(recovery_eps=0.0)
    with pytest.raises(ValueError, match="spectral_clip"):
        HessianOFCConfig(spectral_clip_min=0.8, spectral_clip_max=0.2)
    with pytest.raises(TypeError, match="backtrack_alphas"):
        HessianOFCConfig(backtrack_alphas="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        HessianOFCConfig(backtrack_alphas=())
    with pytest.raises(ValueError, match="\\(0.0, 1.0\\]"):
        HessianOFCConfig(backtrack_alphas=(1.5,))
    with pytest.raises(ValueError, match="strictly descending"):
        HessianOFCConfig(backtrack_alphas=(0.5, 0.5))

    with pytest.raises(ValueError, match="positive semi-definite"):
        compute_hessian_ofc_gain([1.0, -0.01, 0.5], lambda_u=1.0)
    with pytest.raises(ValueError, match="lambda_u"):
        compute_hessian_ofc_gain([1.0, 2.0], lambda_u=0.0)
    with pytest.raises(ValueError, match="clip_min"):
        compute_hessian_ofc_gain([1.0], lambda_u=1.0, clip_min=-0.1)
    with pytest.raises(ValueError, match="1D"):
        compute_hessian_ofc_gain(np.ones((2, 2)), lambda_u=1.0)
    with pytest.raises(TypeError, match="real numbers"):
        compute_hessian_ofc_gain(np.array([True, False]), lambda_u=1.0)
    with pytest.raises(ValueError, match="finite"):
        compute_hessian_ofc_gain([1.0, float("inf")], lambda_u=1.0)
    with pytest.raises(ValueError, match="rank_d"):
        compute_hessian_ofc_gain([1.0, 2.0], lambda_u=1.0, rank_d=5)

    with pytest.raises(ValueError, match="atol"):
        jensen_shannon_divergence_probs([0.5, 0.5], [0.5, 0.5], atol=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        jensen_shannon_divergence_probs([-0.1, 1.1], [0.5, 0.5])
    with pytest.raises(ValueError, match="sum to 1.0"):
        jensen_shannon_divergence_probs([0.3, 0.3], [0.5, 0.5])
    with pytest.raises(ValueError, match="shape"):
        jensen_shannon_divergence_probs([0.5, 0.5], [0.5, 0.25, 0.25])
    with pytest.raises(ValueError, match="1D or 2D"):
        jensen_shannon_divergence_probs(np.ones((1, 1, 2)) * 0.5, np.ones((1, 1, 2)) * 0.5)

    with pytest.raises(ValueError, match="js_div"):
        compute_js_trust_scale(-0.01, 0.01)
    with pytest.raises(ValueError, match="tau_js"):
        compute_js_trust_scale(0.01, 0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        compute_quant_recovery_ratio(-1.0, 1.0, 1.0)

    with pytest.raises(ValueError, match="non-empty"):
        evaluate_pareto_domain_gate([])
    with pytest.raises(ValueError, match="max_domain_rel_regression"):
        evaluate_pareto_domain_gate(_build_pilot18_domains(), max_domain_rel_regression=-0.1)
    with pytest.raises(ValueError, match="min_agg_dnll"):
        evaluate_pareto_domain_gate(_build_pilot18_domains(), min_agg_dnll=0.1)
    with pytest.raises(ValueError, match="max_dece"):
        evaluate_pareto_domain_gate(_build_pilot18_domains(), max_dece=-0.1)
    with pytest.raises(TypeError, match="DomainEvalMetrics"):
        evaluate_pareto_domain_gate(["bad"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Duplicate domain_id"):
        evaluate_pareto_domain_gate([DomainEvalMetrics("d0", 2.0, 1.9), DomainEvalMetrics("d0", 2.0, 1.9)])

    valid_doms = _build_pilot18_domains()
    p_ok = np.array([0.5, 0.5])
    h_ok = np.array([1.0, 2.0, 3.0, 4.0])
    d_ok = np.array([0.1, 0.1, 0.1, 0.1])
    with pytest.raises(TypeError, match="HessianOFCConfig"):
        govern_low_rank_actuation(d_ok, h_ok, p_ok, p_ok, valid_doms, config="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="arm_id"):
        govern_low_rank_actuation(d_ok, h_ok, p_ok, p_ok, valid_doms, arm_id="  ")
    with pytest.raises(TypeError, match="vault_lock_ref"):
        govern_low_rank_actuation(d_ok, h_ok, p_ok, p_ok, valid_doms, vault_lock_ref=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1D"):
        govern_low_rank_actuation(np.ones((2, 2)), h_ok, p_ok, p_ok, valid_doms)
    with pytest.raises(ValueError, match="shape"):
        govern_low_rank_actuation([0.1, 0.2], h_ok, p_ok, p_ok, valid_doms)
    with pytest.raises(ValueError, match="shape"):
        govern_low_rank_actuation(d_ok, h_ok, p_ok, [0.5, 0.25, 0.25], valid_doms)
    with pytest.raises(ValueError, match="nll_fp16_ref"):
        govern_low_rank_actuation(d_ok, h_ok, p_ok, p_ok, valid_doms, nll_fp16_ref=0.0)

    # 2. Deterministic SHA-256 receipt idempotence & tamper detection
    _, r1 = govern_low_rank_actuation(d_ok, h_ok, p_ok, p_ok, valid_doms)
    _, r2 = govern_low_rank_actuation(d_ok, h_ok, p_ok, p_ok, valid_doms)
    assert r1.receipt_sha256 == r2.receipt_sha256
    assert r1.to_canonical_json() == r2.to_canonical_json()
    assert verify_governor_receipt_digest(r1) is True
    assert verify_governor_receipt_digest(r1.to_dict()) is True

    tampered = r1.to_dict()
    tampered["agg_dnll"] = -0.999999
    assert verify_governor_receipt_digest(tampered) is False
    assert verify_governor_receipt_digest({"receipt_sha256": "not-hex"}) is False
    assert verify_governor_receipt_digest({"receipt_sha256": "0" * 64, "schema": "bad"}) is False
    assert (
        verify_governor_receipt_digest(
            {
                "receipt_sha256": "0" * 64,
                "schema": GOVERNOR_SCHEMA,
                "object_type": GOVERNOR_RECEIPT_OBJECT,
                "verdict": "UNKNOWN",
            }
        )
        is False
    )
    assert (
        verify_governor_receipt_digest(
            {
                "receipt_sha256": "0" * 64,
                "schema": GOVERNOR_SCHEMA,
                "object_type": GOVERNOR_RECEIPT_OBJECT,
                "verdict": VERDICT_LOCKED_PASS,
                "bad_num": float("nan"),
            }
        )
        is False
    )
    with pytest.raises(TypeError, match="Mapping"):
        compute_canonical_receipt_sha256("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Unsupported"):
        compute_canonical_receipt_sha256({"bad_obj": object()})
    with pytest.raises(TypeError, match="GovernorDecisionReceipt"):
        verify_governor_receipt_digest("bad")  # type: ignore[arg-type]
    assert len(compute_canonical_receipt_sha256({"k": np.int64(7), "z": -0.0})) == 64

    # 3. Cleanroom stdlib + numpy import purity check on target module
    mod_source = TARGET_MODULE_PATH.read_text(encoding="utf-8")
    mod_tree = ast.parse(mod_source)
    allowed_roots = {
        "__future__",
        "collections",
        "dataclasses",
        "hashlib",
        "hmac",
        "json",
        "math",
        "numpy",
        "re",
        "typing",
    }
    for node in ast.walk(mod_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in allowed_roots

    # 4. AGPL-3.0, ZeroStubAudit (CI-safe), PRSecurityScanner, lateral movement, FORBIDDEN_ADDED & OwnerOrderGuardrail
    lateral_guard = _load_module_from_path(
        "test_no_lateral_movement_dyn55", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path("pr_gatekeeper_dyn55", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/hessian_ofc_js_pareto_governor.py", TARGET_MODULE_PATH),
        ("tests/test_hessian_ofc_js_pareto_governor_scenarios.py", TEST_FILE_PATH),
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

    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert "0.00 EUR / 0.00 USD" in doc_text
        assert "NEURAL-CTRL-DYN-55" in doc_text
        assert "NEURAL-CTRL-DYN-51" in doc_text
        assert "PILOT18" in doc_text
        assert "PILOT14" in doc_text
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

    # Confirm serialized receipt JSON contains zero forbidden patterns
    receipt_json = r1.to_canonical_json()
    assert json.loads(receipt_json)["verdict"] == VERDICT_LOCKED_PASS
    assert (
        gatekeeper.forbidden_scan(
            f"diff --git a/x.py b/x.py\n+++ b/x.py\n+RECEIPT = {receipt_json!r}"
        )
        == []
    )

    pr_title = (
        "feat(swarm): Hessian-OFC Jensen-Shannon trust-region and domain-Pareto "
        "gain governor (PILOT14 & PILOT18)"
    )
    pr_body = (
        "Implements NEURAL-CTRL-DYN-55 cleanroom Hessian-OFC rank-d gain scaling, "
        "Jensen-Shannon trust-region damping, multi-domain Pareto dominance gating, "
        "atomic zero-actuation veto, and SHA-256 receipt provenance grounded in PILOT14 and PILOT18."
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
        pr_number=1255,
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
