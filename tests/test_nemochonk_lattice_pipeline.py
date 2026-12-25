# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only unit tests for matched-factorised-rate KLT+E8, A2-RoPE, Leech pipeline & Lean 4 cert hygiene."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from hivemind.compress.leech_quantizer import (
    SQRT8,
    calibrate_scale_for_leech_rate,
    factorised_rate_leech_bits_per_dim,
    nearest_leech,
)
from hivemind.compress.nemochonk_lattice_pipeline import (
    MATCHED_RATE_PIPELINE_SCHEMA,
    fit_klt_basis,
    run_full_matched_rate_audit,
    run_h16_a2_rope_kv_experiment,
    run_matched_rate_klt_e8_vs_leech_experiment,
)
from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_factorised_leech_rate_is_honest_and_bisection_converges() -> None:
    rng = np.random.default_rng(17)
    x = rng.normal(size=(48, 24))
    q = nearest_leech(x)
    x_int = np.rint(q * SQRT8).astype(np.int64)
    rate = factorised_rate_leech_bits_per_dim(x_int)
    assert 0.5 < rate < 6.0

    # Invalid Leech codeword must be rejected fail-closed
    bad = np.zeros((2, 24), dtype=np.int64)
    bad[0, 0] = 4  # invalid norm^2=16 root
    with pytest.raises(ValueError, match="is_in_leech_scaled"):
        factorised_rate_leech_bits_per_dim(bad)
    with pytest.raises(ValueError, match="24D"):
        factorised_rate_leech_bits_per_dim(np.zeros((2, 8), dtype=np.int64))

    s, r_meas, rec = calibrate_scale_for_leech_rate(x, target_bpd=1.5, tol=0.05)
    assert s > 0.0
    assert abs(r_meas - 1.5) <= 0.10
    assert rec.shape == x.shape

    with pytest.raises(ValueError, match="24D"):
        calibrate_scale_for_leech_rate(np.zeros((2, 8)), target_bpd=1.5)


def test_h16_a2_rope_kv_and_h15_klt_e8_vs_leech_at_matched_rate() -> None:
    h16 = run_h16_a2_rope_kv_experiment(num_tokens=64, head_dim=256, target_bpd=3.5, seed=20261225)
    assert h16["rope_2d_planes"] == 128
    assert h16["a2_beats_z2_at_matched_rate"] is True
    assert h16["rate_gap_bpd"] <= 0.05
    assert h16["a2_gain_db_over_z2"] > 0.0

    with pytest.raises(ValueError, match="head_dim"):
        run_h16_a2_rope_kv_experiment(head_dim=7)

    rng = np.random.default_rng(3)
    u = fit_klt_basis(rng.normal(size=(40, 24)))
    assert np.allclose(u.T @ u, np.eye(24), atol=1e-10)

    exp = run_matched_rate_klt_e8_vs_leech_experiment(num_blocks_24d=48, target_bpd=1.5, seed=20261225)
    assert exp["klt_e8_beats_z8_at_matched_rate"] is True
    assert exp["klt_leech_beats_z8_at_matched_rate"] is True
    assert exp["klt_e8_gain_db_over_raw_e8"] > 0.0
    # Smearing KLT eigenmodes with Paley H24 under variable-rate entropy coding incurs a real penalty
    assert exp["smear_penalty_db_vs_pure_klt_e8"] < 0.0

    with pytest.raises(ValueError, match="num_blocks_24d"):
        run_matched_rate_klt_e8_vs_leech_experiment(num_blocks_24d=8)


def test_matched_rate_cli_receipt_prereg_lean4_and_privacy_hygiene(tmp_path: Path) -> None:
    committed_receipt = REPO_ROOT / "artifacts" / "experiments" / "E_M5_MATCHED_RATE_KLT_E8_A2_LEECH_2026-12-25.json"
    saved = json.loads(committed_receipt.read_text(encoding="utf-8"))
    assert saved["schema"] == MATCHED_RATE_PIPELINE_SCHEMA
    assert saved["t4_gpu_used_mib"] == 0
    assert saved["two_sided_decoder_verification"]["E8"]["passed"] is True
    assert saved["two_sided_decoder_verification"]["A2"]["passed"] is True
    assert saved["h16_a2_rope_kv"]["a2_beats_z2_at_matched_rate"] is True
    assert saved["matched_rate_moe_1_5_bpd"]["klt_e8_beats_z8_at_matched_rate"] is True
    assert saved["matched_rate_moe_1_5_bpd"]["klt_leech_beats_z8_at_matched_rate"] is True

    # Verify CLI runs cleanly in an isolated subprocess and produces identical receipt_sha256
    out_path = tmp_path / "matched_rate.json"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_nemochonk_matched_rate_pipeline.py"), "--receipt", str(out_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    fresh = json.loads(out_path.read_text(encoding="utf-8"))
    assert fresh["receipt_sha256"] == saved["receipt_sha256"]

    # Preregistration file integrity
    prereg = json.loads(
        (REPO_ROOT / "artifacts" / "experiments" / "PREREG_E_M5_NANO_LIGHT_LATTICE_2026-12-25.json").read_text(
            encoding="utf-8"
        )
    )
    assert prereg["hardware_used_so_far"]["t4_gpu_used_mib"] == 0
    assert len(prereg["hypotheses"]) == 4

    # Lean 4 certificate has zero sorry and zero native_decide
    lean_txt = (REPO_ROOT / "lean4" / "LeechNemoChonkCert.lean").read_text(encoding="utf-8")
    assert "sorry" not in lean_txt.replace("zero `sorry`", "")
    assert "native_decide" not in lean_txt.replace("zero `native_decide`", "")

    scanner = PRSecurityScanner()
    for rel in (
        "src/hivemind/compress/nemochonk_lattice_pipeline.py",
        "scripts/run_nemochonk_matched_rate_pipeline.py",
        "docs/MISTRAL5_E8_LEECH_LATTICE_EVAL_2026-12-25.md",
        "artifacts/experiments/E_M5_MATCHED_RATE_KLT_E8_A2_LEECH_2026-12-25.json",
        "artifacts/experiments/PREREG_E_M5_NANO_LIGHT_LATTICE_2026-12-25.json",
        "lean4/LeechNemoChonkCert.lean",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(txt) == [], f"privacy leak in {rel}"
        if rel.endswith(".py"):
            assert scanner.scan_python_ast_security(rel, txt) == [], f"AST finding in {rel}"
