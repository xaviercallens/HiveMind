# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit and C++17 SM 7.5 parity tests for RTX 2080 CPU preparation codecs and Day-1 CLI."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

from hivemind.compress.lattice_quantizer import is_lattice_point
from hivemind.compress.leech_quantizer import is_in_leech_scaled
from hivemind.compress.rtx2080_lattice_pack import (
    E8_LUT16_PAYLOAD_BPW,
    E8_LUT_BYTES_FP16,
    E8_LUT_ENTRIES,
    LEECH36_BITS_PER_BLOCK,
    LEECH36_PAYLOAD_BPW,
    RTX2080_PREP_SCHEMA,
    build_e8_lut256_representatives,
    golay_g24_row_bitmasks,
    quantize_pack_e8_lut16,
    quantize_pack_leech36,
    run_rtx2080_cpu_dryrun_benchmark,
    select_scientific_top_k_experts,
    strip_dead_zero_columns,
    unpack_e8_lut16,
    unpack_leech36,
)
from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.mistral5_feasibility import HIVEMIND_HARDWARE_PROFILES
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
KERNEL_HEADER = ROOT / "src" / "hivemind" / "compress" / "kernels" / "rtx2080_leech36_e8_gemv.cuh"
CLI_SCRIPT = ROOT / "scripts" / "run_rtx2080_day1_nemochonk.py"
RUNBOOK_DOC = ROOT / "docs" / "MISTRAL5_RTX2080_DAY1_RUNBOOK_2026-12-25.md"
SEALED_RECEIPT = ROOT / "artifacts" / "experiments" / "E_M5_RTX2080_DAY1_CPU_DRYRUN_2026-12-25.json"


def test_rtx2080_hardware_profile_registered() -> None:
    assert "local-rtx2080-32gb" in HIVEMIND_HARDWARE_PROFILES
    prof = HIVEMIND_HARDWARE_PROFILES["local-rtx2080-32gb"]
    assert prof.vram_total_mib == 8_192
    assert prof.vram_total_mib - prof.vram_reserve_floor_mib == 7_168
    assert prof.host_ram_gib == pytest.approx(32.0)
    assert prof.gpu_bandwidth_gb_s == pytest.approx(448.0)


def test_golay_row_bitmasks_match_cuda_header_bit_for_bit() -> None:
    masks = golay_g24_row_bitmasks()
    assert len(masks) == 12
    header_txt = KERNEL_HEADER.read_text(encoding="utf-8")
    hex_tokens = re.findall(r"0x[0-9A-Fa-f]{8}u", header_txt)
    assert len(hex_tokens) == 12
    header_masks = tuple(int(tok[:-1], 16) for tok in hex_tokens)
    assert masks == header_masks


@pytest.mark.parametrize("apply_paley_h24", [True, False])
def test_leech36_pack_unpack_all_points_certified_in_leech(apply_paley_h24: bool) -> None:
    rng = np.random.default_rng(77)
    blocks = rng.normal(size=(16, 24))
    bundle = quantize_pack_leech36(blocks, group_blocks=4, apply_paley_h24=apply_paley_h24, sign_seed=99)
    assert LEECH36_BITS_PER_BLOCK == 36
    assert bundle["payload_bpw"] == pytest.approx(LEECH36_PAYLOAD_BPW)
    assert bundle["effective_bpw_with_scales"] > LEECH36_PAYLOAD_BPW
    codes = bundle["packed_codes_u64"]
    assert codes.shape == (16,)
    assert int(np.max(codes)) < (1 << LEECH36_BITS_PER_BLOCK)

    recon, leech_int = unpack_leech36(bundle)
    assert recon.shape == (16, 24)
    assert leech_int.shape == (16, 24)
    assert bool(np.all(is_in_leech_scaled(leech_int)))
    # Unpacking is strictly deterministic
    recon2, leech_int2 = unpack_leech36(bundle)
    assert np.array_equal(leech_int, leech_int2)
    assert np.allclose(recon, recon2, atol=0.0)


def test_leech36_validation_errors() -> None:
    with pytest.raises(ValueError):
        quantize_pack_leech36(np.zeros((2, 16)))
    with pytest.raises(ValueError):
        quantize_pack_leech36(np.zeros((2, 24)), group_blocks=0)


def test_e8_lut16_pack_unpack_all_points_certified_in_e8() -> None:
    lut, is_half = build_e8_lut256_representatives()
    assert lut.shape == (E8_LUT_ENTRIES, 8)
    assert int(np.sum(~is_half)) == 128
    assert int(np.sum(is_half)) == 128

    rng = np.random.default_rng(123)
    blocks = rng.normal(size=(32, 8))
    bundle = quantize_pack_e8_lut16(blocks, group_blocks=8)
    assert bundle["payload_bpw"] == pytest.approx(E8_LUT16_PAYLOAD_BPW)
    assert bundle["lut_bytes_fp16"] == E8_LUT_BYTES_FP16 == 4_096
    assert bundle["packed_u16"].dtype == np.uint16

    recon, e8_pts = unpack_e8_lut16(bundle)
    assert recon.shape == (32, 8)
    assert bool(np.all(is_lattice_point("E8", e8_pts)))

    with pytest.raises(ValueError):
        quantize_pack_e8_lut16(np.zeros((2, 12)))


def test_dead_column_stripper_and_scientific_expert_selector() -> None:
    mat = np.ones((8, 12), dtype=np.float64)
    mat[:, [1, 4, 9]] = 0.0
    res = strip_dead_zero_columns(mat)
    assert res["original_cols"] == 12
    assert res["alive_cols"] == 9
    assert res["dead_zero_cols_stripped"] == 3
    assert res["dead_fraction"] == pytest.approx(0.25)
    assert res["stripped_matrix"].shape == (8, 9)

    counts = np.array([10.0, 50.0, 30.0, 5.0, 5.0])
    sel = select_scientific_top_k_experts(counts, keep_k=2)
    assert sel["kept_expert_ids"] == [1, 2]
    assert sel["retained_routing_mass"] == pytest.approx(0.8)

    sel_zero = select_scientific_top_k_experts(np.zeros(4), keep_k=2)
    assert sel_zero["retained_routing_mass"] == 0.0

    with pytest.raises(ValueError):
        select_scientific_top_k_experts(counts, keep_k=0)
    with pytest.raises(ValueError):
        select_scientific_top_k_experts(counts, keep_k=6)


def test_cpu_dryrun_benchmark_and_cli_cpp_sm75_parity(tmp_path: Path) -> None:
    report = run_rtx2080_cpu_dryrun_benchmark(num_blocks_24d=48, seed=20261225)
    assert report["schema"] == RTX2080_PREP_SCHEMA
    assert report["t4_gpu_used_mib"] == 0
    assert report["leech36_fixed_rate"]["all_unpacked_points_in_leech"] is True
    assert report["e8_lut16_fixed_rate"]["all_unpacked_points_in_e8"] is True

    sealed = json.loads(SEALED_RECEIPT.read_text(encoding="utf-8"))
    assert report["receipt_sha256"] == sealed["receipt_sha256"]

    out_receipt = tmp_path / "rtx2080_day1_test.json"
    proc = subprocess.run(
        [sys.executable, str(CLI_SCRIPT), "--receipt", str(out_receipt)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}\n{proc.stdout}"
    data = json.loads(out_receipt.read_text(encoding="utf-8"))
    assert data["receipt_sha256"] == sealed["receipt_sha256"]
    parity = data["cpp_sm75_header_bit_parity"]
    assert parity["cpp_compiler_available"] is True
    assert parity["passed"] is True
    assert parity["leech36_abs_diff"] < 1e-5
    assert parity["e8_lut16_abs_diff"] < 1e-5


def test_rtx2080_artifacts_pass_security_and_privacy_scans() -> None:
    scanner = PRSecurityScanner()
    for path in (
        ROOT / "src" / "hivemind" / "compress" / "rtx2080_lattice_pack.py",
        KERNEL_HEADER,
        CLI_SCRIPT,
        RUNBOOK_DOC,
        SEALED_RECEIPT,
    ):
        text = path.read_text(encoding="utf-8")
        leaks = scan_text_for_privacy_leaks(text)
        assert leaks == [], f"Privacy leaks in {path.name}: {leaks}"
        if path.suffix == ".py":
            sec_findings = scanner.scan_python_ast_security(str(path.relative_to(ROOT)), text)
            assert sec_findings == [], f"Security findings in {path.name}: {sec_findings}"
