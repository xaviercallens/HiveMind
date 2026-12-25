# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only unit tests for E8 vs Leech lattice compression evaluation on NemoChonk."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.mistral5_lattice_compression import (
    MISTRAL5_LATTICE_EVAL_SCHEMA,
    build_lattice_compression_report,
    check_nemochonk_lattice_alignment,
    compute_lattice_shaping_metrics,
    estimate_nemochonk_lattice_variant,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lattice_shaping_metrics_match_known_zador_nsm_constants() -> None:
    metrics = compute_lattice_shaping_metrics()
    assert set(metrics) == {"Z", "A2", "E8", "Leech"}
    assert metrics["Z"]["snr_gain_db_vs_z"] == 0.0
    assert 3.77 <= metrics["A2"]["mse_reduction_vs_z_pct"] <= 3.78
    assert 0.65 <= metrics["E8"]["snr_gain_db_vs_z"] <= 0.66
    assert 1.02 <= metrics["Leech"]["snr_gain_db_vs_z"] <= 1.04
    assert metrics["E8"]["decoder_implemented_in_hivemind"] is True
    assert metrics["Leech"]["decoder_implemented_in_hivemind"] is False


def test_nemochonk_dimension_alignment_for_e8_and_leech() -> None:
    align = check_nemochonk_lattice_alignment()
    dims = align["dimensions"]
    assert dims["head_dim"]["divisible_by_E8_8"] is True
    assert dims["head_dim"]["e8_blocks"] == 32
    assert dims["head_dim"]["divisible_by_Leech_24"] is False
    assert dims["head_dim"]["leech_remainder"] == 16
    assert dims["latent_moe_dim"]["divisible_by_Leech_24"] is True
    assert dims["latent_moe_dim"]["leech_blocks"] == 32


def test_nano_and_nano_light_compression_fits_and_validation() -> None:
    full_e8 = estimate_nemochonk_lattice_variant(
        variant_id="full-e8",
        expert_keep_ratio=1.0,
        lattice="E8",
        routed_bpw=2.0,
    )
    assert full_e8["hardware_fits"]["gcp_t4_full_vram_under_4300mib_floor"] is False
    assert full_e8["hardware_fits"]["rtx2070_8gb_plus_32gb_ram_hybrid_zero_swap"] is True
    assert full_e8["hardware_fits"]["single_32gb_rtx5090_full_vram"] is True

    light50_e8_3b = estimate_nemochonk_lattice_variant(
        variant_id="light50-e8-3b",
        expert_keep_ratio=0.5,
        lattice="E8",
        routed_bpw=3.0,
    )
    assert light50_e8_3b["hardware_fits"]["macos_32gb_default_metal_zero_sysctl"] is True
    assert light50_e8_3b["hardware_fits"]["single_24gb_gpu_full_vram"] is True
    assert light50_e8_3b["is_pruned_hypothesis"] is True

    light31_leech = estimate_nemochonk_lattice_variant(
        variant_id="light31-leech",
        expert_keep_ratio=160 / 512,
        lattice="Leech",
        routed_bpw=1.5,
        dense_gib=3.60,
    )
    assert light31_leech["hardware_fits"]["gcp_t4_full_vram_under_4300mib_floor"] is True
    assert light31_leech["engineering_readiness"] == "needs_golay_g24_decoder_and_fused_gpu_kernel"

    with pytest.raises(ValueError, match="expert_keep_ratio"):
        estimate_nemochonk_lattice_variant(variant_id="bad", expert_keep_ratio=0.05, lattice="E8", routed_bpw=2.0)
    with pytest.raises(KeyError, match="Unknown lattice"):
        estimate_nemochonk_lattice_variant(variant_id="bad", expert_keep_ratio=0.5, lattice="D24", routed_bpw=2.0)
    with pytest.raises(ValueError, match="routed_bpw"):
        estimate_nemochonk_lattice_variant(variant_id="bad", expert_keep_ratio=0.5, lattice="E8", routed_bpw=0.5)


def test_sealed_report_matches_saved_receipt_and_passes_security_privacy() -> None:
    report = build_lattice_compression_report()
    assert report["schema"] == MISTRAL5_LATTICE_EVAL_SCHEMA
    assert report["t4_gpu_used_mib"] == 0
    assert report["specialist_registry_count"] == 11
    assert len(report["receipt_sha256"]) == 64

    saved_path = REPO_ROOT / "artifacts" / "experiments" / "E_MISTRAL5_E8_LEECH_LATTICE_EVAL_2026-12-25.json"
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved["receipt_sha256"] == report["receipt_sha256"]

    scanner = PRSecurityScanner()
    for rel in (
        "src/hivemind/jepa/mistral5_lattice_compression.py",
        "docs/MISTRAL5_E8_LEECH_LATTICE_EVAL_2026-12-25.md",
        "artifacts/experiments/E_MISTRAL5_E8_LEECH_LATTICE_EVAL_2026-12-25.json",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(txt) == [], f"privacy leak in {rel}"
        if rel.endswith(".py"):
            assert scanner.scan_python_ast_security(rel, txt) == [], f"AST finding in {rel}"
