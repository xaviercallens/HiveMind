# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only unit tests for exact Golay-G24 Leech lattice quantizer, Paley H24, and Nano-Light-31% bench."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from hivemind.compress.leech_quantizer import (
    EXPECTED_GOLAY_WEIGHT_ENUMERATOR,
    SQRT8,
    benchmark_z_vs_e8_vs_leech,
    build_golay_g24_codebook,
    build_paley_hadamard_24,
    build_t4_and_rtx2070_nano_light_31pct_plan,
    calibrate_scientific_moe_pruning_simulation,
    estimate_leech_voronoi_nsm_empirical,
    is_in_leech_scaled,
    nearest_leech,
    paley_hadamard_rotate,
    paley_hadamard_unrotate,
    verify_golay_g24_invariants,
)
from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_golay_g24_invariants_and_paley_h24_orthogonality() -> None:
    inv = verify_golay_g24_invariants()
    assert inv["codeword_count"] == 4096
    assert inv["self_dual"] is True
    assert inv["weight_enumerator"] == EXPECTED_GOLAY_WEIGHT_ENUMERATOR
    assert inv["matches_expected_enumerator"] is True
    assert inv["min_nonzero_distance"] == 8
    assert inv["derived_leech_kissing_number"] == 196_560

    q24 = build_paley_hadamard_24()
    assert q24.shape == (24, 24)
    assert np.allclose(q24 @ q24.T, np.eye(24), atol=1e-12)

    rng = np.random.default_rng(7)
    x = rng.normal(size=(5, 24))
    rot, signs = paley_hadamard_rotate(x, sign_seed=99)
    rec = paley_hadamard_unrotate(rot, signs)
    assert np.allclose(rec, x, atol=1e-12)

    with pytest.raises(ValueError, match="24"):
        paley_hadamard_rotate(np.zeros((2, 8)))


def test_nearest_leech_membership_zero_roots_and_local_optimality() -> None:
    # Two-sided membership negative controls
    zero_pt = np.zeros((1, 24), dtype=np.int64)
    assert bool(is_in_leech_scaled(zero_pt)[0]) is True

    # Impossible norm^2 == 16 root (+-4, 0^23) MUST be rejected
    fake_root = np.zeros((1, 24), dtype=np.int64)
    fake_root[0, 0] = 4
    assert bool(is_in_leech_scaled(fake_root)[0]) is False

    # Valid minimal vector (+4, -4, 0^22) MUST be accepted
    valid_min = np.zeros((1, 24), dtype=np.int64)
    valid_min[0, 0] = 4
    valid_min[0, 1] = -4
    assert bool(is_in_leech_scaled(valid_min)[0]) is True

    # Mixed parity MUST be rejected
    mixed_parity = np.zeros((1, 24), dtype=np.int64)
    mixed_parity[0, 0] = 1
    assert bool(is_in_leech_scaled(mixed_parity)[0]) is False

    # Decode random 24D points: every output must lie in Lambda_24 and beat/tie minimal-vector shifts
    rng = np.random.default_rng(123)
    pts = rng.normal(scale=1.2, size=(12, 24))
    q = nearest_leech(pts)
    q_int = np.rint(q * SQRT8).astype(np.int64)
    assert bool(np.all(is_in_leech_scaled(q_int))) is True

    # Construct 4 distinct minimal Leech shifts (shape (+-4^2, 0^22) and octad (+-2^8, 0^16))
    cw = build_golay_g24_codebook()
    octad = cw[cw.sum(axis=1) == 8][0].astype(np.int64) * 2  # norm^2 = 32, sum = 16 == 0 (mod 8)
    assert bool(is_in_leech_scaled(octad[None, :])[0]) is True
    shifts = [valid_min[0] / SQRT8, -valid_min[0] / SQRT8, octad / SQRT8, -octad / SQRT8]
    base_d2 = np.sum((pts - q) ** 2, axis=1)
    for shift in shifts:
        comp_d2 = np.sum((pts - (q + shift[None, :])) ** 2, axis=1)
        assert bool(np.all(base_d2 <= comp_d2 + 1e-10)) is True

    with pytest.raises(ValueError, match="24"):
        nearest_leech(np.zeros((2, 8)))
    with pytest.raises(ValueError, match="24"):
        is_in_leech_scaled(np.zeros((2, 8)))


def test_empirical_nsm_and_paley_h24_leech_beats_e8_and_z() -> None:
    nsm = estimate_leech_voronoi_nsm_empirical(num_samples=48, seed=42)
    assert nsm["all_decoded_points_in_leech"] is True
    assert 0.060 < nsm["empirical_nsm"] < 0.072

    bench_rot = benchmark_z_vs_e8_vs_leech(num_blocks=24, target_bpd=1.5, apply_hadamard=True, seed=20261225)
    assert bench_rot["lattices"]["Leech"]["membership_verified"] is True
    assert bench_rot["leech_beats_e8_and_z"] is True
    assert bench_rot["leech_gain_db_over_z"] > 0.3

    # Negative control without Paley H24 shows weaker relative Leech shaping on unrotated outlier/zero columns
    bench_norot = benchmark_z_vs_e8_vs_leech(num_blocks=24, target_bpd=1.5, apply_hadamard=False, seed=20261225)
    assert bench_norot["leech_gain_db_over_z"] < bench_rot["leech_gain_db_over_z"]

    prune = calibrate_scientific_moe_pruning_simulation(total_experts=512, keep_experts=160)
    assert prune["scientific_routing_mass_retained"] > prune["random_pruning_control_retained"]

    with pytest.raises(ValueError, match="num_blocks"):
        benchmark_z_vs_e8_vs_leech(num_blocks=4)
    with pytest.raises(ValueError, match="target_bpd"):
        benchmark_z_vs_e8_vs_leech(target_bpd=0.2)
    with pytest.raises(ValueError, match="keep_experts"):
        calibrate_scientific_moe_pruning_simulation(total_experts=512, keep_experts=0)


def test_leech_cpu_bench_cli_receipt_and_security_privacy(tmp_path: Path) -> None:
    expected = build_t4_and_rtx2070_nano_light_31pct_plan()
    assert expected["t4_gpu_used_mib"] == 0
    assert expected["target_variant"]["variant_id"] == "nano-light-31pct-leech-1.5bpw"
    assert expected["target_variant"]["total_footprint_gib"] == 9.21
    assert expected["target_variant"]["t4_vram_free_after_load_gib"] > 4.20

    out_path = tmp_path / "leech_bench.json"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_nemochonk_leech_cpu_bench.py"), "--receipt", str(out_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["receipt_sha256"] == expected["receipt_sha256"]

    committed = json.loads(
        (REPO_ROOT / "artifacts" / "experiments" / "E_M5_LEECH_NANO_LIGHT_CPU_BENCH_2026-12-25.json").read_text(
            encoding="utf-8"
        )
    )
    assert committed["receipt_sha256"] == expected["receipt_sha256"]

    scanner = PRSecurityScanner()
    for rel in (
        "src/hivemind/compress/leech_quantizer.py",
        "scripts/run_nemochonk_leech_cpu_bench.py",
        "docs/MISTRAL5_E8_LEECH_LATTICE_EVAL_2026-12-25.md",
        "artifacts/experiments/E_M5_LEECH_NANO_LIGHT_CPU_BENCH_2026-12-25.json",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(txt) == [], f"privacy leak in {rel}"
        if rel.endswith(".py"):
            assert scanner.scan_python_ast_security(rel, txt) == [], f"AST finding in {rel}"
