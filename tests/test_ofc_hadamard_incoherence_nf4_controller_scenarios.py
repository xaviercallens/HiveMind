# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic CPU 5-scenario tests for NEURAL-CTRL-DYN-61: OFC-Partitioned Walsh-Hadamard
Incoherence Preconditioning, Curvature-Rotated D4 NF4 Recovery & Empirical-Bernstein Gate.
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
from hivemind.swarm.ofc_hadamard_incoherence_nf4_controller import (
    ANSE_MAXIMUM_PAIN,
    CHARTER_COST_POLICY,
    CONTROL_RECEIPT_OBJECT,
    CONTROLLER_SCHEMA,
    DECISION_ABSTAIN_HIGH_VARIANCE,
    DECISION_CERTIFIED_PROMOTE,
    DECISION_HONEST_FAIL_GUARD_BREACH,
    DECISION_REJECT_NON_FINITE,
    PILOT18_CANONICAL_DOMAINS,
    PILOT18_LOCK_FILENAME,
    PILOT18_WINNER_ARM,
    EmpiricalBernsteinCertificate,
    HadamardNF4ControlReceipt,
    IncoherenceRecoveryMetrics,
    OFCHadamardNF4Config,
    OFCHadamardNF4Controller,
    apply_ofc_partitioned_rotation,
    build_ofc_partitioned_hadamard_operator,
    compute_canonical_sha256,
    compute_empirical_bernstein_ucb,
    compute_weight_incoherence,
    evaluate_empirical_bernstein_stopping_gate,
    quantize_dequantize_nf4_blockwise,
    recover_weight_ofc_hadamard_d4_nf4,
    verify_control_receipt,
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
TARGET_MODULE_PATH = REPO_ROOT / "src" / "hivemind" / "swarm" / "ofc_hadamard_incoherence_nf4_controller.py"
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


def _randn_np(seed: int, *shape: int, dtype: Any = np.float64) -> np.ndarray:
    """Deterministic CPU normal draws via ``torch.Generator().manual_seed``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=torch.float64).numpy().astype(dtype, copy=False)


def _rand_np(seed: int, *shape: int) -> np.ndarray:
    """Deterministic CPU uniform [0, 1) draws via ``torch.Generator().manual_seed``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.rand(*shape, generator=gen, dtype=torch.float64).numpy()


def _make_heavy_tailed_anisotropic_layer(
    seed: int,
    d_out: int,
    d_in: int,
    protected_indices: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic heavy-tailed anisotropic FP32 weight matrix and diagonal Hessian."""
    w_bulk = 0.45 * _randn_np(seed, d_out, d_in)
    # Inject sparse ~9x heavy-tailed outliers across S_perp (~1 spike per 64-element NF4 block)
    # so unrotated NF4 block absmax scales inflate severely and degrade bulk precision, while
    # Walsh-Hadamard preconditioning restores near-Gaussian incoherence and beats both Naive NF4
    # and unrotated D4 NF4 cleanly.
    u_mask = _rand_np(seed + 11, d_out, d_in)
    spikes = np.where(u_mask < 0.014, 4.2 * np.sign(_randn_np(seed + 17, d_out, d_in)), 0.0)
    w = w_bulk + spikes
    # Massive OFC value-neuron & massive-activation columns on S (<1%).
    for offset, s_idx in enumerate(protected_indices):
        w[:, s_idx] = 18.0 * _randn_np(seed + 31 + offset, d_out)

    # Anisotropic positive diagonal curvature spanning ~400x across input channels.
    raw_h = np.exp(3.0 * _randn_np(seed + 43, d_in))
    diag_hessian = np.clip(raw_h, 0.1, 45.0)
    for s_idx in protected_indices:
        diag_hessian[s_idx] = 60.0
    return w.astype(np.float32), diag_hessian


def _centered_chunks(seed: int, n: int, target_mean: float, scale: float) -> np.ndarray:
    """Generate ``n`` deterministic CPU chunk deltas with exact sample mean ``target_mean``."""
    raw = _randn_np(seed, n)
    raw = raw - float(np.mean(raw))
    std = float(np.std(raw, ddof=1))
    if std > 0.0:
        raw = raw * (scale / std)
    return target_mean + raw


def _make_pilot18_chunk_deltas() -> dict[str, np.ndarray]:
    """PILOT18 Qwen2.5-1.5B ARM5 4-domain chunk deltas (40x4=160 chunks, dNLL=-0.073691)."""
    return {
        "D0_general_prose": _centered_chunks(1801, 40, -0.1089332818984982, 0.011),
        "D1_python_systems_code": _centered_chunks(1802, 40, -0.0708637297153475, 0.009),
        "D2_formal_math_lean4": _centered_chunks(1803, 40, -0.0578382790088650, 0.008),
        "D3_computational_physics": _centered_chunks(1804, 40, -0.0571298003196717, 0.008),
    }


def _rehash_receipt_dict(payload: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(payload)
    out["receipt_sha256"] = compute_canonical_sha256(out, exclude_keys=("receipt_sha256",))
    return out


# ---------------------------------------------------------------------------
# Scenario S1: Heavy-Tailed Anisotropic OFC-Hadamard + D4 NF4 Recovery
# ---------------------------------------------------------------------------


def test_scenario_s1_heavy_tailed_anisotropic_ofc_hadamard_d4_nf4_recovery() -> None:
    """S1: Exact orthogonality across power-of-2 and non-power-of-2 m, bitwise max_ofc_leak==0.0,
    trace-preserving curvature transport, strict incoherence mu reduction, and OFC-Hadamard D4
    NF4 beating both Naive NF4 and unrotated D4 NF4 at <= 4.80 bpp / <= 0.30x FP16.
    """
    # 1. Verify exact orthogonality ||Q_part^T Q_part - I||_F < 1e-12 across power-of-2,
    #    non-power-of-2, m=1, and m=0 complement dimensions.
    cases: tuple[tuple[int, tuple[int, ...]], ...] = (
        (4, (0, 1, 2, 3)),  # m = 0 (identity)
        (5, (0, 2, 3, 4)),  # m = 1
        (8, ()),  # m = 8 (power of 2, empty S)
        (10, (1, 7)),  # m = 8 (power of 2)
        (11, (2, 9)),  # m = 9 = 8 + 1 (non-power of 2)
        (15, (0, 5, 14)),  # m = 12 = 8 + 4
        (65, (3, 41)),  # m = 63 = 32 + 16 + 8 + 4 + 2 + 1
        (66, (7, 52)),  # m = 64 (power of 2)
        (67, (11, 60)),  # m = 65 = 64 + 1
        (98, (4, 83)),  # m = 96 = 64 + 32
        (129, (19, 102)),  # m = 127 = 64 + 32 + 16 + 8 + 4 + 2 + 1
        (256, (13, 197)),  # m = 254 (non-power of 2, <1% OFC)
        (258, (13, 197)),  # m = 256 (power of 2, <1% OFC)
    )
    for dim, prot in cases:
        q_part = build_ofc_partitioned_hadamard_operator(dim, prot, seed=20261129)
        ortho_err = float(np.linalg.norm(q_part.T @ q_part - np.eye(dim, dtype=np.float64), ord="fro"))
        assert ortho_err < 1e-12, f"Orthogonality violation for dim={dim}, |S|={len(prot)}: {ortho_err}"
        for s_idx in prot:
            expected_col = np.zeros(dim, dtype=np.float64)
            expected_col[s_idx] = 1.0
            assert np.array_equal(q_part[s_idx, :], expected_col)
            assert np.array_equal(q_part[:, s_idx], expected_col)

    # 2. Verify forward/inverse rotation on 2D, 1D, and m=0 with bitwise zero leak on S.
    w_small = _randn_np(101, 6, 15)
    prot_small = (0, 5, 14)
    w_rot = apply_ofc_partitioned_rotation(w_small, prot_small, seed=42, inverse=False)
    assert np.array_equal(w_rot[:, list(prot_small)], w_small[:, list(prot_small)])
    w_back = apply_ofc_partitioned_rotation(w_rot, prot_small, seed=42, inverse=True)
    assert np.array_equal(w_back[:, list(prot_small)], w_small[:, list(prot_small)])
    assert float(np.max(np.abs(w_back - w_small))) < 1e-12

    v_1d = _randn_np(102, 11)
    v_rot = apply_ofc_partitioned_rotation(v_1d, (2, 9), seed=42, inverse=False)
    assert np.array_equal(v_rot[[2, 9]], v_1d[[2, 9]])
    v_back = apply_ofc_partitioned_rotation(v_rot, (2, 9), seed=42, inverse=True)
    assert float(np.max(np.abs(v_back - v_1d))) < 1e-12
    assert compute_weight_incoherence(v_1d, (2, 9)) > 0.0
    assert compute_weight_incoherence(v_1d, tuple(range(11))) == 0.0

    # m == 0 rotation is exact identity
    w_all_prot = _randn_np(103, 3, 4)
    assert np.array_equal(
        apply_ofc_partitioned_rotation(w_all_prot, (0, 1, 2, 3), seed=42),
        w_all_prot,
    )

    # 3. Non-divisible NF4 blockwise quantization (odd param count + zero block).
    w_odd = _randn_np(104, 13, 37)
    deq_odd, stats_odd = quantize_dequantize_nf4_blockwise(w_odd, block_size=64)
    assert deq_odd.shape == w_odd.shape
    assert stats_odd["num_params"] == 13 * 37
    assert stats_odd["num_blocks"] == math.ceil((13 * 37) / 64)
    assert stats_odd["relative_error"] < 0.15

    w_zero_blk = np.zeros((4, 32), dtype=np.float64)
    deq_zero, _ = quantize_dequantize_nf4_blockwise(w_zero_blk, block_size=64)
    assert np.array_equal(deq_zero, w_zero_blk)

    # 4. Heavy-tailed anisotropic recovery on BOTH power-of-2 (m=128) and non-power-of-2 (m=127)
    #    complement dimensions at <1% OFC protection and <= 4.80 bpp / <= 0.30x FP16.
    for dim, expect_mixer in ((129, False), (128, True)):
        prot = (13,)  # 1/129 = 0.775% < 1%, 1/128 = 0.781% < 1%
        w_fp32, diag_h = _make_heavy_tailed_anisotropic_layer(2026 + dim, 128, dim, prot)
        q_part = build_ofc_partitioned_hadamard_operator(dim, prot, seed=42)

        w_rec, h_rot, metrics = recover_weight_ofc_hadamard_d4_nf4(
            w_fp32,
            diag_h,
            prot,
            rank=1,
            block_size=64,
            seed=42,
            eps=1e-6,
            max_avg_bpp=4.80,
        )
        assert w_rec.shape == w_fp32.shape
        assert h_rot.shape == diag_h.shape
        assert metrics.used_cross_block_mixer is expect_mixer
        assert metrics.orthogonality_error_fro < 1e-12
        assert metrics.max_ofc_leak == 0.0
        # Exact trace-preserving diagonal curvature transport h_rot_j = sum_l Q_part[j, l]^2 h_l
        expected_h_rot = (q_part * q_part) @ diag_h
        assert float(np.max(np.abs(h_rot - expected_h_rot))) < 1e-11
        assert np.array_equal(h_rot[list(prot)], diag_h[list(prot)])
        assert metrics.hessian_trace_rel_err < 1e-12
        # Strict incoherence reduction
        assert metrics.incoherence_mu < metrics.incoherence_mu_before
        assert metrics.incoherence_reduction_ratio > 1.5
        # Strictly beats BOTH Naive NF4 and Unrotated D4 NF4
        assert metrics.beats_naive_nf4 is True
        assert metrics.beats_unrotated_d4_nf4 is True
        assert metrics.recovered_hessian_error < metrics.unrotated_d4_nf4_hessian_error
        assert metrics.unrotated_d4_nf4_hessian_error < metrics.naive_nf4_hessian_error
        assert metrics.quant_loss_recovered_pct > 50.0
        # Strict bit budget <= 4.80 bpp and <= 0.30x FP16
        assert metrics.bits_per_param <= 4.80
        assert metrics.storage_ratio_vs_fp16 <= 0.30
        assert metrics.bit_budget_ok is True
        assert metrics.seed_bits == 32
        assert (
            metrics.nf4_nibble_bits
            + metrics.scale_bits
            + metrics.ofc_fp16_bits
            + metrics.svd_factor_bits
            + metrics.seed_bits
            == metrics.total_bits
        )

    # 5. Empty protected set & exact-zero matrix edge paths (sigma == 0.0 and naive_err == 0.0).
    w_zero = np.zeros((128, 128), dtype=np.float32)
    h_ones = np.ones(128, dtype=np.float64)
    w_rec_z, _, m_zero = recover_weight_ofc_hadamard_d4_nf4(
        w_zero, h_ones, (), rank=1, block_size=64, seed=7, max_avg_bpp=4.80
    )
    assert np.array_equal(w_rec_z, np.zeros((128, 128), dtype=np.float64))
    assert m_zero.max_ofc_leak == 0.0
    assert m_zero.quant_loss_recovered_pct == 0.0


# ---------------------------------------------------------------------------
# Scenario S2: PILOT18-Calibrated 4-Domain ARM5 Bonferroni Empirical-Bernstein Gate
# ---------------------------------------------------------------------------


def test_scenario_s2_pilot18_bonferroni_empirical_bernstein_promote() -> None:
    """S2: PILOT18-calibrated 4-domain ARM5 chunk distributions clear the Bonferroni
    Empirical-Bernstein stopping gate (CERTIFIED_PROMOTE, burn_virgin_vault=True, rollback_err=0.0).
    """
    pilot18_deltas = _make_pilot18_chunk_deltas()

    # Verify closed-form Maurer-Pontil formula directly with range_bound=None and explicit bound.
    d0_arr = pilot18_deltas["D0_general_prose"]
    alpha_bonf = 0.05 / 4.0
    ucb_auto = compute_empirical_bernstein_ucb(d0_arr, alpha=alpha_bonf)
    mean_d0 = float(np.mean(d0_arr))
    var_d0 = float(np.var(d0_arr, ddof=1))
    span_d0 = float(np.max(d0_arr) - np.min(d0_arr))
    expected_ucb = (
        mean_d0
        + math.sqrt(2.0 * var_d0 * math.log(2.0 / alpha_bonf) / len(d0_arr))
        + (7.0 * span_d0 * math.log(2.0 / alpha_bonf)) / (3.0 * (len(d0_arr) - 1))
    )
    assert math.isclose(ucb_auto, expected_ucb, rel_tol=1e-12, abs_tol=1e-15)

    ucb_explicit = compute_empirical_bernstein_ucb(d0_arr, alpha=alpha_bonf, range_bound=span_d0 + 0.02)
    assert ucb_explicit > ucb_auto

    # Direct stopping-gate evaluation on exact PILOT18 ARM5 telemetry.
    cert = evaluate_empirical_bernstein_stopping_gate(
        pilot18_deltas,
        d0_base_nll=3.8908626079559325,
        ece_delta_pct=-9.06,
        quant_loss_recovered_pct=74.34,
        avg_bpp=4.7245,
        max_avg_bpp=4.80,
        d0_rel_guard=0.01,
        alpha=0.05,
    )
    assert cert.decision == DECISION_CERTIFIED_PROMOTE
    assert cert.burn_virgin_vault is True
    assert cert.anse_energy < 0.0
    assert cert.domain_count == 4
    assert math.isclose(cert.bonferroni_alpha, 0.05 / 4.0, rel_tol=1e-12)
    assert cert.d0_domain_key == "D0_general_prose"
    assert math.isclose(cert.nll_mean, -0.07369127, abs_tol=1e-5)
    assert math.isclose(cert.ppl_delta_pct, -7.104, abs_tol=0.02)
    assert cert.bernstein_ucb < 0.0
    assert cert.d0_relative_ucb <= 0.01
    assert cert.domains_improved_count == 4
    assert cert.all_domains_point_non_positive is True
    assert cert.ece_value == -9.06
    assert cert.quant_loss_recovered_pct == 74.34
    assert cert.bits_per_param == 4.7245

    # End-to-end verified controller execution on heavy-tailed weights + PILOT18 chunks.
    cfg = OFCHadamardNF4Config(rank=1, block_size=64, seed=42, max_avg_bpp=4.80, d0_rel_guard=0.01, alpha=0.05)
    controller = OFCHadamardNF4Controller(cfg)
    w_fp32, diag_h = _make_heavy_tailed_anisotropic_layer(202618, 128, 128, (13,))
    w_final, receipt = controller.execute_verified_recovery(
        w_fp32,
        diag_h,
        (13,),
        pilot18_deltas,
        d0_base_nll=3.8908626079559325,
        ece_delta_pct=-9.06,
        quant_loss_recovered_pct_override=74.34,
    )
    assert w_final.shape == w_fp32.shape
    assert w_final.dtype == w_fp32.dtype
    assert receipt.decision == DECISION_CERTIFIED_PROMOTE
    assert receipt.burn_virgin_vault is True
    assert receipt.accepted is True
    assert receipt.rollback_triggered is False
    assert receipt.rollback_err == 0.0
    assert receipt.anse_energy < 0.0
    assert receipt.pre_edit_weight_sha256 != receipt.final_weight_sha256
    assert verify_control_receipt(receipt) is True
    assert verify_control_receipt(receipt.to_dict()) is True

    # Confirm canonical keys in serialized receipt.
    rec_dict = receipt.to_dict()
    assert rec_dict["recovery_metrics"]["incoherence_mu"] > 0.0
    assert rec_dict["recovery_metrics"]["bits_per_param"] <= 4.80
    assert rec_dict["bernstein_certificate"]["nll_mean"] < 0.0
    assert rec_dict["bernstein_certificate"]["bernstein_ucb"] < 0.0
    assert rec_dict["bernstein_certificate"]["ece_value"] == -9.06
    assert rec_dict["bernstein_certificate"]["quant_loss_recovered_pct"] == 74.34


# ---------------------------------------------------------------------------
# Scenario S3: PILOT14 Small-Probe High-Variance Abstention & Hard Guard Breach
# ---------------------------------------------------------------------------


def test_scenario_s3_pilot14_small_probe_variance_abstention_and_hard_breach() -> None:
    """S3: PILOT14 noisy small-probe MLM selection (passing point estimate D0=+0.65% but wide
    variance pushing Empirical-Bernstein UCB > +1.0%) is intercepted BEFORE virgin-vault burn
    (ABSTAIN_HIGH_VARIANCE, burn_virgin_vault=False, anse_energy=1e6, rollback_err=0.0), plus
    hard guard breach (D0=+1.03%, +0.000155 NLL -> HONEST_FAIL_GUARD_BREACH).
    """
    cfg = OFCHadamardNF4Config(rank=1, block_size=64, seed=42, max_avg_bpp=4.80, d0_rel_guard=0.01, alpha=0.05)
    controller = OFCHadamardNF4Controller(cfg)
    w_fp32, diag_h = _make_heavy_tailed_anisotropic_layer(202614, 128, 128, (13,))
    w_orig = np.array(w_fp32, copy=True)

    # 3a. PILOT14 noisy small-probe selection regime: raw point estimate looks passing
    #     (D0 = +0.65% <= +1.0%, macro = -0.01485 < 0.0, ECE = -29.57%), yet high small-probe
    #     variance (n=16) pushes Empirical-Bernstein UCB across +1.0% D0 and >= 0.0 NLL.
    d0_base = 2.15
    pilot14_noisy_sel = {
        "D0_general_prose": _centered_chunks(1401, 16, 0.0065 * d0_base, 0.028),
        "D1_python_systems_code": _centered_chunks(1402, 16, -0.0280, 0.026),
        "D2_formal_math_lean4": _centered_chunks(1403, 16, -0.0250, 0.025),
        "D3_computational_physics": _centered_chunks(1404, 16, -0.020375, 0.024),
    }
    w_after_abstain, receipt_abstain = controller.execute_verified_recovery(
        w_fp32,
        diag_h,
        (13,),
        pilot14_noisy_sel,
        d0_base_nll=d0_base,
        ece_delta_pct=-29.57,
    )
    assert receipt_abstain.decision == DECISION_ABSTAIN_HIGH_VARIANCE
    assert receipt_abstain.burn_virgin_vault is False
    assert receipt_abstain.accepted is False
    assert receipt_abstain.rollback_triggered is True
    assert receipt_abstain.rollback_bit_exact is True
    assert receipt_abstain.rollback_err == 0.0
    assert receipt_abstain.anse_energy == ANSE_MAXIMUM_PAIN
    assert np.array_equal(w_after_abstain, w_orig)
    assert receipt_abstain.pre_edit_weight_sha256 == receipt_abstain.final_weight_sha256
    assert receipt_abstain.bernstein_certificate is not None
    assert math.isclose(receipt_abstain.bernstein_certificate.d0_relative_point, 0.0065, abs_tol=1e-6)
    assert receipt_abstain.bernstein_certificate.nll_mean < 0.0
    assert receipt_abstain.bernstein_certificate.d0_relative_ucb > 0.01
    assert receipt_abstain.bernstein_certificate.bernstein_ucb >= 0.0
    assert verify_control_receipt(receipt_abstain) is True

    # 3b. PILOT14 hard guard breach: D0 = +1.03% (+0.022145 on 2.15) and macro = +0.000155 NLL
    #     (also verifying exact unrounded +1.025% guard breach).
    pilot14_hard_fail = {
        "D0_general_prose": _centered_chunks(1411, 48, 0.0103 * d0_base, 0.005),
        "D1_python_systems_code": _centered_chunks(1412, 48, -0.0150, 0.005),
        "D2_formal_math_lean4": _centered_chunks(1413, 48, -0.0033, 0.005),
        "D3_computational_physics": _centered_chunks(1414, 48, -0.003225, 0.005),
    }
    w_after_fail, receipt_fail = controller.execute_verified_recovery(
        w_fp32,
        diag_h,
        (13,),
        pilot14_hard_fail,
        d0_base_nll=d0_base,
        ece_delta_pct=-29.57,
    )
    assert receipt_fail.decision == DECISION_HONEST_FAIL_GUARD_BREACH
    assert receipt_fail.burn_virgin_vault is False
    assert receipt_fail.accepted is False
    assert receipt_fail.rollback_triggered is True
    assert receipt_fail.rollback_err == 0.0
    assert receipt_fail.anse_energy == ANSE_MAXIMUM_PAIN
    assert np.array_equal(w_after_fail, w_orig)
    assert "d0_point_guard_breach" in receipt_fail.reasons
    assert "aggregate_nll_non_improving" in receipt_fail.reasons
    assert verify_control_receipt(receipt_fail) is True

    # 3c. Single specialist domain point regression & ECE regression & custom/fallback D0 key.
    single_dom_reg = {
        "alpha_domain": _centered_chunks(1421, 40, -0.08, 0.002),
        "beta_domain": _centered_chunks(1422, 40, +0.002, 0.0005),
    }
    cert_dom_reg = evaluate_empirical_bernstein_stopping_gate(
        single_dom_reg,
        d0_base_nll=2.5,
        ece_delta_pct=-5.0,
        quant_loss_recovered_pct=60.0,
        avg_bpp=4.60,
    )
    assert cert_dom_reg.d0_domain_key == "alpha_domain"
    assert cert_dom_reg.decision == DECISION_HONEST_FAIL_GUARD_BREACH
    assert cert_dom_reg.reasons == ("domain_point_regression",)

    cert_ece_reg = evaluate_empirical_bernstein_stopping_gate(
        single_dom_reg,
        d0_base_nll=2.5,
        ece_delta_pct=+1.25,
        quant_loss_recovered_pct=60.0,
        avg_bpp=4.60,
        d0_domain_key="alpha_domain",
    )
    assert cert_ece_reg.decision == DECISION_HONEST_FAIL_GUARD_BREACH
    assert "ece_regression" in cert_ece_reg.reasons


# ---------------------------------------------------------------------------
# Scenario S4: Bit-Budget Breach, Non-Finite Rollback & Receipt Tamper Detection
# ---------------------------------------------------------------------------


def test_scenario_s4_bit_budget_breach_non_finite_rollback_and_receipt_tamper() -> None:
    """S4: Bit-budget breach & non-finite anomalies trigger bit-exact atomic rollback
    (np.array_equal, rollback_err == 0.0) plus canonical SHA-256 verification and tamper rejection.
    """
    pilot18_deltas = _make_pilot18_chunk_deltas()
    w_fp32, diag_h = _make_heavy_tailed_anisotropic_layer(202640, 128, 128, (7,))
    w_orig = np.array(w_fp32, copy=True)

    # 4a. Bit-budget breach: rank=16 on 128x128 yields ~8.3 bpp > 4.80 bpp ceiling.
    controller_default = OFCHadamardNF4Controller()  # default rank=16, max_avg_bpp=4.80
    w_after_bpp, receipt_bpp = controller_default.execute_verified_recovery(
        w_fp32,
        diag_h,
        (7,),
        pilot18_deltas,
        d0_base_nll=3.8908626079559325,
        ece_delta_pct=-9.06,
    )
    assert receipt_bpp.decision == DECISION_HONEST_FAIL_GUARD_BREACH
    assert receipt_bpp.burn_virgin_vault is False
    assert receipt_bpp.accepted is False
    assert receipt_bpp.rollback_triggered is True
    assert receipt_bpp.rollback_bit_exact is True
    assert receipt_bpp.rollback_err == 0.0
    assert receipt_bpp.anse_energy == ANSE_MAXIMUM_PAIN
    assert "bit_budget_breach" in receipt_bpp.reasons
    assert receipt_bpp.recovery_metrics is not None
    assert receipt_bpp.recovery_metrics.bit_budget_ok is False
    assert receipt_bpp.recovery_metrics.bits_per_param > 4.80
    assert np.array_equal(w_after_bpp, w_orig)
    assert w_after_bpp.tobytes() == w_orig.tobytes()
    assert receipt_bpp.pre_edit_weight_sha256 == receipt_bpp.final_weight_sha256
    assert verify_control_receipt(receipt_bpp) is True

    # 4b. Non-finite anomaly triggers bit-exact atomic rollback (covering every anomaly channel).
    bad_hess = diag_h.copy()
    bad_hess[0] = float("nan")
    bad_deltas = copy.deepcopy(pilot18_deltas)
    bad_deltas["D1_python_systems_code"][0] = float("inf")
    w_nan = w_fp32.copy()
    w_nan[0, 0] = np.float32("nan")

    w_after_nf1, rec_nf1 = controller_default.execute_verified_recovery(
        w_fp32,
        bad_hess,
        (7,),
        bad_deltas,
        d0_base_nll=float("inf"),
        ece_delta_pct=float("nan"),
        quant_loss_recovered_pct_override=float("nan"),
    )
    assert rec_nf1.decision == DECISION_REJECT_NON_FINITE
    assert rec_nf1.burn_virgin_vault is False
    assert rec_nf1.rollback_triggered is True
    assert rec_nf1.rollback_bit_exact is True
    assert rec_nf1.rollback_err == 0.0
    assert rec_nf1.anse_energy == ANSE_MAXIMUM_PAIN
    assert np.array_equal(w_after_nf1, w_orig)
    assert w_after_nf1.tobytes() == w_orig.tobytes()
    assert "non_finite_diag_hessian" in rec_nf1.reasons
    assert "non_finite_domain_deltas:D1_python_systems_code" in rec_nf1.reasons
    assert "non_finite_d0_base_nll" in rec_nf1.reasons
    assert "non_finite_ece_delta_pct" in rec_nf1.reasons
    assert "non_finite_quant_loss_recovered_pct_override" in rec_nf1.reasons
    assert verify_control_receipt(rec_nf1) is True

    w_after_nf2, rec_nf2 = controller_default.execute_verified_recovery(
        w_nan,
        diag_h,
        (7,),
        pilot18_deltas,
        d0_base_nll=3.89,
        ece_delta_pct=-9.0,
    )
    assert rec_nf2.decision == DECISION_REJECT_NON_FINITE
    assert "non_finite_weight" in rec_nf2.reasons
    assert w_after_nf2.tobytes() == w_nan.tobytes()
    assert verify_control_receipt(rec_nf2) is True

    # 4c. Canonical SHA-256 receipt tamper detection across every failure branch.
    cfg_ok = OFCHadamardNF4Config(rank=1, block_size=64, seed=42, max_avg_bpp=4.80)
    w_ok_in, h_ok_in = _make_heavy_tailed_anisotropic_layer(202641, 128, 128, (13,))
    _, rec_promote = OFCHadamardNF4Controller(cfg_ok).execute_verified_recovery(
        w_ok_in,
        h_ok_in,
        (13,),
        pilot18_deltas,
        d0_base_nll=3.8908626079559325,
        ece_delta_pct=-9.06,
    )
    assert verify_control_receipt(rec_promote) is True
    base_dict = rec_promote.to_dict()

    assert verify_control_receipt("not-a-receipt") is False  # type: ignore[arg-type]
    assert verify_control_receipt({**base_dict, "schema": "wrong/1"}) is False
    assert verify_control_receipt({**base_dict, "object_type": "wrong"}) is False
    assert verify_control_receipt({**base_dict, "charter_cost_policy": "invalid-charter"}) is False
    assert verify_control_receipt({**base_dict, "receipt_sha256": "short"}) is False
    assert verify_control_receipt({**base_dict, "pre_edit_weight_sha256": "bad"}) is False
    assert verify_control_receipt({**base_dict, "final_weight_sha256": "bad"}) is False
    assert verify_control_receipt({**base_dict, "anse_energy": float("nan")}) is False
    assert verify_control_receipt({**base_dict, "anse_energy": -0.9999}) is False  # digest mismatch

    # Forged receipts with recomputed SHA-256 but invalid semantics must still fail!
    assert verify_control_receipt(_rehash_receipt_dict({**base_dict, "decision": "UNKNOWN"})) is False
    assert verify_control_receipt(_rehash_receipt_dict({**base_dict, "burn_virgin_vault": "yes"})) is False
    assert verify_control_receipt(_rehash_receipt_dict({**base_dict, "anse_energy": 0.05})) is False
    assert verify_control_receipt(_rehash_receipt_dict({**base_dict, "bernstein_certificate": None})) is False

    forged_cert = copy.deepcopy(base_dict)
    forged_cert["bernstein_certificate"]["ece_value"] = 0.5
    assert verify_control_receipt(_rehash_receipt_dict(forged_cert)) is False

    bad_rb_dict = receipt_bpp.to_dict()
    assert verify_control_receipt(_rehash_receipt_dict({**bad_rb_dict, "anse_energy": -0.1})) is False


# ---------------------------------------------------------------------------
# Scenario S5: Strict Input Validation & 5-Layer Security Compliance Gates
# ---------------------------------------------------------------------------


def test_scenario_s5_strict_validation_and_security_compliance_gates() -> None:
    """S5: Exhaustive ValueError validation paths plus AST, AGPL-3.0, ZeroStubAudit,
    PRSecurityScanner, lateral movement, FORBIDDEN_ADDED, and OwnerOrderGuardrail gates.
    """
    # 1. OFCHadamardNF4Config & controller init validation
    with pytest.raises(ValueError, match="rank"):
        OFCHadamardNF4Config(rank=0)
    with pytest.raises(ValueError, match="rank"):
        OFCHadamardNF4Config(rank=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="block_size"):
        OFCHadamardNF4Config(block_size=0)
    with pytest.raises(ValueError, match="seed"):
        OFCHadamardNF4Config(seed=0x100000000)
    with pytest.raises(ValueError, match="eps"):
        OFCHadamardNF4Config(eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        OFCHadamardNF4Config(eps=float("nan"))
    with pytest.raises(ValueError, match="eps"):
        OFCHadamardNF4Config(eps=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_storage_ratio_vs_fp16"):
        OFCHadamardNF4Config(max_storage_ratio_vs_fp16=0.35)
    with pytest.raises(ValueError, match="max_avg_bpp"):
        OFCHadamardNF4Config(max_avg_bpp=5.0)
    with pytest.raises(ValueError, match="d0_rel_guard"):
        OFCHadamardNF4Config(d0_rel_guard=-0.01)
    with pytest.raises(ValueError, match="alpha"):
        OFCHadamardNF4Config(alpha=1.0)
    with pytest.raises(ValueError, match="charter_cost_policy"):
        OFCHadamardNF4Config(charter_cost_policy="paid")
    with pytest.raises(ValueError, match="OFCHadamardNF4Config"):
        OFCHadamardNF4Controller("bad")  # type: ignore[arg-type]

    # 2. Operator / rotation / incoherence / NF4 / recovery validation
    with pytest.raises(ValueError, match="dim"):
        build_ofc_partitioned_hadamard_operator(0, ())
    with pytest.raises(ValueError, match="protected_indices"):
        build_ofc_partitioned_hadamard_operator(4, "01")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="protected_index"):
        build_ofc_partitioned_hadamard_operator(4, (4,))
    with pytest.raises(ValueError, match="duplicate"):
        build_ofc_partitioned_hadamard_operator(4, (1, 1))
    with pytest.raises(ValueError, match="ndim"):
        apply_ofc_partitioned_rotation(np.ones((2, 2, 2)), ())
    with pytest.raises(ValueError, match="non-empty"):
        apply_ofc_partitioned_rotation(np.empty((0, 4)), ())
    with pytest.raises(ValueError, match="non-finite"):
        apply_ofc_partitioned_rotation(np.array([[1.0, float("nan")]]), ())
    with pytest.raises(ValueError, match="inverse"):
        apply_ofc_partitioned_rotation(np.ones((2, 4)), (), inverse="no")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="block_size"):
        quantize_dequantize_nf4_blockwise(np.ones((2, 4)), block_size=0)

    w_4x8 = _randn_np(501, 4, 8)
    h_8 = np.ones(8, dtype=np.float64)
    with pytest.raises(ValueError, match="diag_hessian length"):
        recover_weight_ofc_hadamard_d4_nf4(w_4x8, np.ones(7), ())
    with pytest.raises(ValueError, match="non-negative"):
        recover_weight_ofc_hadamard_d4_nf4(w_4x8, -np.ones(8), ())
    with pytest.raises(ValueError, match="complement dimension"):
        recover_weight_ofc_hadamard_d4_nf4(w_4x8, h_8, tuple(range(8)))
    with pytest.raises(ValueError, match="bit budget exceeded"):
        recover_weight_ofc_hadamard_d4_nf4(w_4x8, h_8, (), rank=4, block_size=64, max_avg_bpp=4.80)

    # 3. Empirical-Bernstein & stopping gate & controller structural validation
    with pytest.raises(ValueError, match="n >= 2"):
        compute_empirical_bernstein_ucb([0.1])
    with pytest.raises(ValueError, match="alpha"):
        compute_empirical_bernstein_ucb([0.1, 0.2], alpha=0.0)
    with pytest.raises(ValueError, match="range_bound"):
        compute_empirical_bernstein_ucb([0.0, 1.0], range_bound=0.5)
    with pytest.raises(ValueError, match="non-empty mapping"):
        evaluate_empirical_bernstein_stopping_gate(
            {}, d0_base_nll=2.0, ece_delta_pct=0.0, quant_loss_recovered_pct=50.0, avg_bpp=4.5
        )
    with pytest.raises(ValueError, match="non-empty string"):
        evaluate_empirical_bernstein_stopping_gate(
            {"": [0.0, -0.1]}, d0_base_nll=2.0, ece_delta_pct=0.0, quant_loss_recovered_pct=50.0, avg_bpp=4.5
        )
    with pytest.raises(ValueError, match="d0_domain_key"):
        evaluate_empirical_bernstein_stopping_gate(
            {"D0": [-0.1, -0.2]},
            d0_base_nll=2.0,
            ece_delta_pct=0.0,
            quant_loss_recovered_pct=50.0,
            avg_bpp=4.5,
            d0_domain_key="MISSING",
        )

    ctrl = OFCHadamardNF4Controller()
    with pytest.raises(ValueError, match="2D floating-point"):
        ctrl.execute_verified_recovery(np.ones(8), h_8, (), {"D0": [-0.1, -0.2]}, d0_base_nll=2.0, ece_delta_pct=0.0)
    with pytest.raises(ValueError, match="diag_hessian"):
        ctrl.execute_verified_recovery(
            w_4x8, np.ones(4), (), {"D0": [-0.1, -0.2]}, d0_base_nll=2.0, ece_delta_pct=0.0
        )
    with pytest.raises(ValueError, match="complement dimension"):
        ctrl.execute_verified_recovery(
            w_4x8, h_8, tuple(range(8)), {"D0": [-0.1, -0.2]}, d0_base_nll=2.0, ece_delta_pct=0.0
        )
    with pytest.raises(ValueError, match="non-empty mapping"):
        ctrl.execute_verified_recovery(w_4x8, h_8, (), {}, d0_base_nll=2.0, ece_delta_pct=0.0)
    with pytest.raises(ValueError, match="non-empty strings"):
        ctrl.execute_verified_recovery(w_4x8, h_8, (), {" ": [-0.1, -0.2]}, d0_base_nll=2.0, ece_delta_pct=0.0)
    with pytest.raises(ValueError, match=">= 2 chunks"):
        ctrl.execute_verified_recovery(w_4x8, h_8, (), {"D0": [-0.1]}, d0_base_nll=2.0, ece_delta_pct=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        ctrl.execute_verified_recovery(w_4x8, -h_8, (), {"D0": [-0.1, -0.2]}, d0_base_nll=2.0, ece_delta_pct=0.0)

    # 4. Dataclass __post_init__ invariant checks
    _, _, valid_m = recover_weight_ofc_hadamard_d4_nf4(
        w_4x8, h_8, (), rank=1, block_size=64, max_avg_bpp=4.80, enforce_budget=False
    )
    with pytest.raises(ValueError, match="2-tuple"):
        IncoherenceRecoveryMetrics(**{**valid_m.__dict__, "shape": (4,)})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="protected_count"):
        IncoherenceRecoveryMetrics(**{**valid_m.__dict__, "protected_count": 2})
    with pytest.raises(ValueError, match="dyadic_block_sizes"):
        IncoherenceRecoveryMetrics(**{**valid_m.__dict__, "dyadic_block_sizes": (4,)})
    with pytest.raises(ValueError, match="total_bits"):
        IncoherenceRecoveryMetrics(**{**valid_m.__dict__, "total_bits": valid_m.total_bits + 1})

    valid_c = evaluate_empirical_bernstein_stopping_gate(
        {"D0": [-0.2, -0.25]}, d0_base_nll=2.0, ece_delta_pct=-1.0, quant_loss_recovered_pct=70.0, avg_bpp=4.5
    )
    with pytest.raises(ValueError, match="decision"):
        EmpiricalBernsteinCertificate(**{**valid_c.__dict__, "decision": "BAD"})
    with pytest.raises(ValueError, match="d0_domain_key"):
        EmpiricalBernsteinCertificate(**{**valid_c.__dict__, "d0_domain_key": ""})
    with pytest.raises(ValueError, match="domain summary"):
        EmpiricalBernsteinCertificate(**{**valid_c.__dict__, "domain_point_means": ()})

    good_sha = "a" * 64
    base_rcpt = {
        "schema": CONTROLLER_SCHEMA,
        "object_type": CONTROL_RECEIPT_OBJECT,
        "charter_cost_policy": CHARTER_COST_POLICY,
        "decision": DECISION_REJECT_NON_FINITE,
        "burn_virgin_vault": False,
        "accepted": False,
        "rollback_triggered": True,
        "rollback_err": 0.0,
        "rollback_bit_exact": True,
        "anse_energy": ANSE_MAXIMUM_PAIN,
        "pre_edit_weight_sha256": good_sha,
        "final_weight_sha256": good_sha,
        "config": OFCHadamardNF4Config(),
        "recovery_metrics": None,
        "bernstein_certificate": None,
        "reasons": ("test",),
        "receipt_sha256": good_sha,
    }
    with pytest.raises(ValueError, match="schema"):
        HadamardNF4ControlReceipt(**{**base_rcpt, "schema": "bad"})
    with pytest.raises(ValueError, match="object_type"):
        HadamardNF4ControlReceipt(**{**base_rcpt, "object_type": "bad"})
    with pytest.raises(ValueError, match="charter_cost_policy"):
        HadamardNF4ControlReceipt(**{**base_rcpt, "charter_cost_policy": "bad"})
    with pytest.raises(ValueError, match="decision"):
        HadamardNF4ControlReceipt(**{**base_rcpt, "decision": "bad"})
    with pytest.raises(ValueError, match="pre_edit_weight_sha256"):
        HadamardNF4ControlReceipt(**{**base_rcpt, "pre_edit_weight_sha256": "bad"})
    with pytest.raises(ValueError, match="final_weight_sha256"):
        HadamardNF4ControlReceipt(**{**base_rcpt, "final_weight_sha256": "bad"})
    with pytest.raises(ValueError, match="receipt_sha256"):
        HadamardNF4ControlReceipt(**{**base_rcpt, "receipt_sha256": "bad"})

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
        "test_no_lateral_movement_dyn61", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path("pr_gatekeeper_dyn61", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/ofc_hadamard_incoherence_nf4_controller.py", TARGET_MODULE_PATH),
        ("tests/test_ofc_hadamard_incoherence_nf4_controller_scenarios.py", TEST_FILE_PATH),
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

    # Confirm serialized JSON receipt has zero forbidden patterns (e.g. no JSON "score": <digit>).
    sample_rcpt = HadamardNF4ControlReceipt(**base_rcpt)
    receipt_json = json.dumps(sample_rcpt.to_dict(), sort_keys=True)
    assert (
        gatekeeper.forbidden_scan(f"diff --git a/x.py b/x.py\n+++ b/x.py\n+RECEIPT = {receipt_json!r}") == []
    )

    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert CHARTER_COST_POLICY in doc_text
        assert "63" in doc_text
        assert "62" in doc_text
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
        "feat(swarm): OFC-partitioned Walsh-Hadamard incoherence preconditioning, "
        "curvature-rotated D4 NF4 recovery, and Empirical-Bernstein vault stopping gate (PILOT14 & PILOT18)"
    )
    pr_body = (
        "Implements NEURAL-CTRL-DYN-61 cleanroom OFC-partitioned block-orthogonal Walsh-Hadamard "
        "incoherence preconditioning, Dettmers NF4 block64 + Eckart-Young D4 diagonal-Hessian "
        "right-weighted thin SVD recovery, Maurer-Pontil Bonferroni Empirical-Bernstein vault "
        "stopping gate, and bit-exact atomic rollback with canonical SHA-256 receipts under "
        "0.00 EUR / 0.00 USD."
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
        pr_number=1261,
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
    assert len(PILOT18_CANONICAL_DOMAINS) == 4
