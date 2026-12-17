# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the pragmatic 3-case cat-qubit & FPGA certified demo and Lean 4 modules."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from hivemind.jepa.alice_bob_cat_fpga_demo import (
    ALICE_BOB_DEMO_SCHEMA,
    AstrolabeFpgaPipelineSimulator,
    audit_cat_lean4_modules,
    decode_e8_spec,
    decode_product_40_zero_mult,
    distill_7cat_quad_exact,
    distill_15to1_exact,
    encode_h8_row,
    encode_product_40,
    run_case1_astrolabe_fpga_benchmark,
    run_case2_biased_magic_distillation_benchmark,
    run_case3_ldpc_cat_product_benchmark,
    run_full_alice_bob_3case_demo,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "scripts" / "run_alice_bob_pragmatic_demo.py"


def test_case1_astrolabe_fpga_2cycle_equivalence_and_planted_bug() -> None:
    # Clean single-slice glitch on +4 lobe recovers stationary (2,2,...,2)
    r_glitch = decode_e8_spec((6, 4, 4, 4, 4, 4, 4, 4))
    assert r_glitch.w == (2, 2, 2, 2, 2, 2, 2, 2)
    assert r_glitch.slice_majority_vote == 8
    assert r_glitch.mid_measurement_jump_detected is False

    # Mid-measurement jump projects to odd-coset E8 domain-wall root
    r_jump = decode_e8_spec((2, 2, 2, 2, -2, -2, -2, -2))
    assert r_jump.w == (1, 1, 1, 1, -1, -1, -1, -1)
    assert r_jump.is_odd_coset is True
    assert r_jump.temporal_half_diff == -8 and r_jump.temporal_variation == 2
    assert r_jump.mid_measurement_jump_detected is True

    # Negative inputs & large LUT saturation branch
    r_neg = decode_e8_spec((-20, -19, -18, -17, -16, -15, -14, -13))
    assert 0 <= r_neg.dist_sq_s4 <= 128

    c1 = run_case1_astrolabe_fpga_benchmark(n_waveforms=500, seed=7)
    assert c1["mismatches_vs_e8_spec"] == 0
    assert c1["bit_exact_pass_rate"] == 1.0
    assert c1["pipeline_latency_cycles"] == 2 and c1["guaranteed_latency_ns"] == 91.58
    assert c1["dsp_multipliers"] == 0 and c1["planted_1cycle_strobe_bug_caught"] is True

    with pytest.raises(ValueError, match="8 temporal slices"):
        decode_e8_spec((1, 2, 3))
    with pytest.raises(ValueError, match="n_waveforms"):
        run_case1_astrolabe_fpga_benchmark(n_waveforms=3)

    # Reset clears valid flags immediately
    sim = AstrolabeFpgaPipelineSimulator()
    sim.step(rst_n=True, in_valid=True, y_in=(4,) * 8)
    v_rst, _ = sim.step(rst_n=False, in_valid=True, y_in=(4,) * 8)
    assert v_rst is False and sim.s1_valid is False


def test_case2_biased_cat_magic_distillation_and_monte_carlo_barrier() -> None:
    c2 = run_case2_biased_magic_distillation_benchmark()
    assert c2["single_stage_sub_1e10"]["p_out_femto_ceil"] == 35_700
    assert c2["single_stage_sub_1e10"]["certified_lt_1e10"] is True
    assert c2["single_stage_sub_1e12_secp256k1"]["p_out_femto_ceil"] == 924
    assert c2["single_stage_sub_1e12_secp256k1"]["certified_lt_1e12"] is True
    assert c2["single_stage_sub_1e12_secp256k1"]["secp256k1_union_bound_failure"] < 3.0e-4
    assert c2["two_stage_7x15_from_raw_1e3"]["p_out_femto_ceil"] == 223
    assert c2["two_stage_7x15_from_raw_1e3"]["raw_state_savings_pct"] == 53.33
    assert c2["monte_carlo_barrier"]["min_shots_95pct_at_1e12"] >= 2_995_000_000_000
    assert c2["planted_bias_leakage_bug"]["degradation_factor_x"] > 196_000
    assert c2["planted_bias_leakage_bug"]["caught_above_1e10_gate"] is True

    with pytest.raises(ValueError):
        distill_15to1_exact(Fraction(-1, 10), Fraction(0))
    with pytest.raises(ValueError):
        distill_7cat_quad_exact(Fraction(0), Fraction(-1, 10))


def test_case3_ldpc_cat_product_code_and_residual_syndrome_branch() -> None:
    c3 = run_case3_ldpc_cat_product_benchmark()
    assert c3["code_parameters_n_k_dz"] == [40, 4, 20]
    assert c3["physical_cat_savings_pct"] == 50.0
    assert c3["erasure_pass_rate"] == 1.0 and c3["single_fault_pass_rate"] == 1.0
    assert c3["planted_weight20_logical_flip_control"] is True

    # Exercise H_8 syndrome single-column fallback when 3 rows share a column flip
    cw = encode_product_40((1, 0, 1, 1))
    cw[0][2] ^= 1
    cw[1][2] ^= 1
    cw[2][2] ^= 1
    assert decode_product_40_zero_mult(cw) == (1, 0, 1, 1)

    with pytest.raises(ValueError, match="length 4"):
        encode_h8_row((1, 0, 1))


def test_lean4_kernel_audit_and_cli_end_to_end(tmp_path: Path) -> None:
    lean_rep = audit_cat_lean4_modules(REPO_ROOT, run_kernel_if_available=True)
    assert lean_rep["AstrolabeFpgaPipelineEquiv.lean"]["theorem_count"] == 10
    assert lean_rep["BiasedCatMagicDistillation.lean"]["theorem_count"] == 7
    for meta in lean_rep.values():
        assert meta["tri_axial_vacuity_clean"] is True
        assert meta["zero_sorry_or_native_decide"] is True
        if meta["kernel_checked"]:
            assert meta["kernel_axioms_subset_standard"] is True

    full = run_full_alice_bob_3case_demo(REPO_ROOT, n_waveforms=200, run_kernel_if_available=False)
    assert full["schema"] == ALICE_BOB_DEMO_SCHEMA
    assert full["all_cases_and_controls_passed"] is True
    without = {k: v for k, v in full.items() if k != "receipt_sha256"}
    assert hashlib.sha256(json.dumps(without, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == full["receipt_sha256"]

    json_out = tmp_path / "demo_receipt.json"
    r_cli = subprocess.run(
        [sys.executable, str(CLI), "--waveforms", "200", "--skip-lean-kernel", "--json-out", str(json_out)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_cli.returncode == 0, r_cli.stderr
    assert "Verdict global = PASS" in r_cli.stdout
    assert json.loads(json_out.read_text(encoding="utf-8"))["all_cases_and_controls_passed"] is True

    # --json stdout mode & protected T4 path refusal
    r_js = subprocess.run([sys.executable, str(CLI), "--waveforms", "50", "--skip-lean-kernel", "--json"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert r_js.returncode == 0 and json.loads(r_js.stdout)["schema"] == ALICE_BOB_DEMO_SCHEMA
    assert subprocess.run([sys.executable, str(CLI), "--json-out", "/opt/hivemind/t4/bad.json"], cwd=REPO_ROOT, capture_output=True, text=True, check=False).returncode == 2

    # ZeroStubAudit + AST security hygiene
    spec = importlib.util.spec_from_file_location("_test_zsa_ab", REPO_ROOT / "third_party" / "gwaya" / "ast_audit.py")
    assert spec is not None and spec.loader is not None
    zsa = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = zsa
    spec.loader.exec_module(zsa)
    scanner = PRSecurityScanner()
    for rel in ("src/hivemind/jepa/alice_bob_cat_fpga_demo.py", "scripts/run_alice_bob_pragmatic_demo.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert zsa.ZeroStubAudit().audit_python_code(txt).is_clean
        assert scanner.scan_python_ast_security(rel, txt) == []
