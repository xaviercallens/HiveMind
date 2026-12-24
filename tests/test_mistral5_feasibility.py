# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only unit tests for Mistral 5 (NemoChonk) HiveMind feasibility & license compliance."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.mistral5_feasibility import (
    HIVEMIND_HARDWARE_PROFILES,
    MISTRAL5_FEASIBILITY_SCHEMA,
    MISTRAL5_QUANT_PROFILES,
    NEMO_CHONK_FLASH_422B,
    NEMO_CHONK_NANO_95B,
    DeploymentMode,
    HardwareProfile,
    PlacementVerdict,
    build_mistral5_feasibility_matrix,
    compute_kv_and_state_mib,
    evaluate_mistral5_license_compliance,
    evaluate_mistral5_placement,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_kv_and_state_math_reflects_hybrid_sparse_mqa_architecture() -> None:
    kv_fp16 = compute_kv_and_state_mib(NEMO_CHONK_NANO_95B, context_tokens=8_192, fp8_kv_cache=False)
    # 8 full layers * 2 (K+V) * 1 kv head * 256 head_dim * 2 bytes = 8,192 B/tok -> 64 MiB at 8192 ctx
    assert kv_fp16["kv_bytes_per_token"] == 8_192.0
    assert kv_fp16["kv_cache_mib"] == 64.0
    assert kv_fp16["total_kv_plus_state_mib"] == 64.0 + NEMO_CHONK_NANO_95B.gdp_recurrent_state_mib

    kv_fp8 = compute_kv_and_state_mib(NEMO_CHONK_FLASH_422B, context_tokens=8_192, fp8_kv_cache=True)
    # 12 full layers * 2 * 1 * 256 * 1 byte = 6,144 B/tok -> 48 MiB at 8192 ctx
    assert kv_fp8["kv_bytes_per_token"] == 6_144.0
    assert kv_fp8["kv_cache_mib"] == 48.0

    with pytest.raises(ValueError, match="context_tokens"):
        compute_kv_and_state_mib(NEMO_CHONK_NANO_95B, context_tokens=0)
    with pytest.raises(ValueError, match="context_tokens"):
        compute_kv_and_state_mib(NEMO_CHONK_NANO_95B, context_tokens=2_000_000)


def test_t4_refuses_q4_and_flags_2bit_while_rtx_64gb_supports_hybrid_moe_offload() -> None:
    t4 = HIVEMIND_HARDWARE_PROFILES["gcp-t4-agora-node1"]
    rtx2070_32 = HIVEMIND_HARDWARE_PROFILES["local-rtx2070-32gb"]
    rtx2070_64 = HIVEMIND_HARDWARE_PROFILES["local-rtx2070-64gb"]
    rtx3060_64 = HIVEMIND_HARDWARE_PROFILES["local-rtx3060-64gb"]
    rtx5090_128 = HIVEMIND_HARDWARE_PROFILES["volunteer-rtx5090-128gb"]

    q4 = MISTRAL5_QUANT_PROFILES["nano-gguf-ud-q4-k-xl"]
    iq2 = MISTRAL5_QUANT_PROFILES["nano-gguf-ud-iq2-xxs"]
    flash_q4 = MISTRAL5_QUANT_PROFILES["flash-gguf-q4-est"]

    res_t4_q4 = evaluate_mistral5_placement(q4, t4)
    assert res_t4_q4["verdict"] == PlacementVerdict.INFEASIBLE.value
    assert res_t4_q4["usable_vram_mib"] == 15_360 - 4_300

    res_t4_iq2 = evaluate_mistral5_placement(iq2, t4)
    assert res_t4_iq2["verdict"] == PlacementVerdict.MARGINAL_LOW_BIT_NOT_RECOMMENDED.value

    res_2070_32 = evaluate_mistral5_placement(q4, rtx2070_32)
    assert res_2070_32["verdict"] == PlacementVerdict.INFEASIBLE.value

    res_2070_64 = evaluate_mistral5_placement(q4, rtx2070_64)
    assert res_2070_64["verdict"] == PlacementVerdict.FIT_HYBRID_MOE_OFFLOAD.value
    assert res_2070_64["est_decode_tok_s_analytical_unmeasured"][0] > 0.0

    res_3060_64 = evaluate_mistral5_placement(q4, rtx3060_64)
    assert res_3060_64["verdict"] == PlacementVerdict.FIT_HYBRID_MOE_OFFLOAD.value
    assert res_3060_64["est_decode_tok_s_analytical_unmeasured"][1] > res_2070_64["est_decode_tok_s_analytical_unmeasured"][1]

    res_5090_iq2 = evaluate_mistral5_placement(iq2, rtx5090_128)
    assert res_5090_iq2["verdict"] == PlacementVerdict.MARGINAL_LOW_BIT_NOT_RECOMMENDED.value
    assert res_5090_iq2["required_cpu_ram_gib"] == 0.0

    res_5090_flash = evaluate_mistral5_placement(flash_q4, rtx5090_128)
    assert res_5090_flash["verdict"] == PlacementVerdict.INFEASIBLE.value

    # Full GPU fit verified on an H100-class 80 GB envelope
    h100 = HardwareProfile("h100-80gb", "H100 80GB", "H100", "SM 9.0", 81_920, 4_096, 256.0, 16.0, 200.0, 3_350.0, True)
    res_h100 = evaluate_mistral5_placement(MISTRAL5_QUANT_PROFILES["nano-official-mxfp4"], h100, include_vision=True)
    assert res_h100["verdict"] == PlacementVerdict.FIT_FULL_GPU.value
    assert res_h100["required_cpu_ram_gib"] == 0.0


def test_macos_32gb_unified_memory_quantization_and_slow_ssd_mmap_paths() -> None:
    mac32_def = HIVEMIND_HARDWARE_PROFILES["macos-apple-silicon-32gb-default"]
    mac32_tuned = HIVEMIND_HARDWARE_PROFILES["macos-apple-silicon-32gb-tuned"]
    mac64_ref = HIVEMIND_HARDWARE_PROFILES["macos-apple-silicon-64gb-ref"]

    iq1 = MISTRAL5_QUANT_PROFILES["nano-gguf-iq1-s"]
    iq2 = MISTRAL5_QUANT_PROFILES["nano-gguf-ud-iq2-xxs"]
    q2_xl = MISTRAL5_QUANT_PROFILES["nano-gguf-ud-q2-k-xl"]
    mlx_2b = MISTRAL5_QUANT_PROFILES["nano-mlx-2bit-oq2e"]
    q4_xl = MISTRAL5_QUANT_PROFILES["nano-gguf-ud-q4-k-xl"]
    flash_q4 = MISTRAL5_QUANT_PROFILES["flash-gguf-q4-est"]

    # Default 32 GB Mac: IQ1_S and UD-IQ2_XXS fit in unified RAM with 0 SSD swap via Metal+CPU split
    res_def_iq1 = evaluate_mistral5_placement(iq1, mac32_def)
    assert res_def_iq1["unified_memory"] is True
    assert res_def_iq1["verdict"] == PlacementVerdict.MARGINAL_LOW_BIT_NOT_RECOMMENDED.value
    assert res_def_iq1["ssd_overflow_gib"] == 0.0
    assert res_def_iq1["required_cpu_ram_gib"] > 0.0

    res_def_iq2 = evaluate_mistral5_placement(iq2, mac32_def)
    assert res_def_iq2["verdict"] == PlacementVerdict.MARGINAL_LOW_BIT_NOT_RECOMMENDED.value
    assert res_def_iq2["ssd_overflow_gib"] == 0.0

    # Tuned 32 GB Mac (sysctl wired_limit=27648): UD-IQ2_XXS fits 100% in Metal wired RAM (faster than CPU split)
    res_tuned_iq2 = evaluate_mistral5_placement(iq2, mac32_tuned)
    assert res_tuned_iq2["verdict"] == PlacementVerdict.MARGINAL_LOW_BIT_NOT_RECOMMENDED.value
    assert res_tuned_iq2["required_cpu_ram_gib"] == 0.0
    assert res_tuned_iq2["est_decode_tok_s_analytical_unmeasured"][0] > res_def_iq2["est_decode_tok_s_analytical_unmeasured"][0]

    # Slow NVMe SSD mmap streaming on 32 GB Mac: UD-Q2_K_XL and UD-Q4_K_XL viable for overnight scientific batch only
    res_q2_mmap = evaluate_mistral5_placement(q2_xl, mac32_def, allow_ssd_mmap_offload=True)
    assert res_q2_mmap["verdict"] == PlacementVerdict.FIT_SLOW_SSD_MMAP_RESEARCH_ONLY.value
    assert res_q2_mmap["ssd_overflow_gib"] > 0.0
    assert 0.1 < res_q2_mmap["est_decode_tok_s_analytical_unmeasured"][0] < 3.0

    res_q4_mmap = evaluate_mistral5_placement(q4_xl, mac32_def, allow_ssd_mmap_offload=True)
    assert res_q4_mmap["verdict"] == PlacementVerdict.FIT_SLOW_SSD_MMAP_RESEARCH_ONLY.value
    assert res_q4_mmap["est_decode_tok_s_analytical_unmeasured"][1] < res_q2_mmap["est_decode_tok_s_analytical_unmeasured"][1]

    # Disabling mmap offload makes Q4 infeasible on 32 GB Mac
    res_q4_nommap = evaluate_mistral5_placement(q4_xl, mac32_def, allow_ssd_mmap_offload=False)
    assert res_q4_nommap["verdict"] == PlacementVerdict.INFEASIBLE.value

    # MLX 2-bit requires Metal residency (no mmap expert streaming) -> INFEASIBLE on 32 GB Mac
    res_mlx_32 = evaluate_mistral5_placement(mlx_2b, mac32_def, allow_ssd_mmap_offload=True)
    assert res_mlx_32["verdict"] == PlacementVerdict.INFEASIBLE.value

    # Flash 422B exceeds 2.2x usable unified RAM cap -> INFEASIBLE even with mmap enabled
    res_flash_32 = evaluate_mistral5_placement(flash_q4, mac32_def, allow_ssd_mmap_offload=True)
    assert res_flash_32["verdict"] == PlacementVerdict.INFEASIBLE.value

    # 64 GB Mac reference fits Nano UD-Q4_K_XL in unified RAM with 0 SSD overflow
    res_mac64_q4 = evaluate_mistral5_placement(q4_xl, mac64_ref)
    assert res_mac64_q4["verdict"] == PlacementVerdict.FIT_HYBRID_MOE_OFFLOAD.value
    assert res_mac64_q4["ssd_overflow_gib"] == 0.0

    # 96 GB Mac Studio fits Nano official MXFP4 100% in Metal wired memory
    mac96 = HardwareProfile(
        "mac96", "Mac Studio 96GB", "M-Ultra", "Apple Silicon", 73_728, 2_048, 96.0, 12.0, 200.0, 800.0, False, True, 72.0, 2.0
    )
    res_mac96 = evaluate_mistral5_placement(MISTRAL5_QUANT_PROFILES["nano-official-mxfp4"], mac96)
    assert res_mac96["verdict"] == PlacementVerdict.FIT_FULL_GPU.value


def test_mistral5_license_compliance_scientific_research_mode_and_maas_fail_closed() -> None:
    assert evaluate_mistral5_license_compliance(DeploymentMode.INTERNAL_RESEARCH_EVAL)["allowed"] is True
    assert evaluate_mistral5_license_compliance(DeploymentMode.SCIENTIFIC_RESEARCH_LOCAL_HARNESS)["allowed"] is True
    assert evaluate_mistral5_license_compliance(DeploymentMode.EMBEDDED_HARNESS_PRODUCT)["allowed"] is True
    assert evaluate_mistral5_license_compliance(DeploymentMode.API_RELAY_TO_HOSTED_PROVIDER)["allowed"] is True

    # Scientific research label does NOT bypass Section 2(i) if raw third-party API is exposed
    research_as_maas = evaluate_mistral5_license_compliance(
        DeploymentMode.SCIENTIFIC_RESEARCH_LOCAL_HARNESS,
        expose_raw_third_party_api=True,
    )
    assert research_as_maas["allowed"] is False
    assert research_as_maas["requires_commercial_license"] is True

    maas = evaluate_mistral5_license_compliance(DeploymentMode.THIRD_PARTY_SELF_HOSTED_MAAS)
    assert maas["allowed"] is False
    assert maas["requires_commercial_license"] is True

    over_cap = evaluate_mistral5_license_compliance(
        DeploymentMode.SCIENTIFIC_RESEARCH_LOCAL_HARNESS,
        annual_revenue_usd=2_000_000_000,
    )
    assert over_cap["allowed"] is False

    licensed = evaluate_mistral5_license_compliance(
        DeploymentMode.THIRD_PARTY_SELF_HOSTED_MAAS,
        annual_revenue_usd=2_000_000_000,
        has_commercial_license=True,
    )
    assert licensed["allowed"] is True

    with pytest.raises(ValueError, match="non-negative"):
        evaluate_mistral5_license_compliance(DeploymentMode.INTERNAL_RESEARCH_EVAL, annual_revenue_usd=-1)


def test_matrix_cli_subprocess_and_security_privacy_hygiene(tmp_path: Path) -> None:
    matrix = build_mistral5_feasibility_matrix()
    assert matrix["schema"] == MISTRAL5_FEASIBILITY_SCHEMA
    assert matrix["t4_gpu_used_mib"] == 0
    assert matrix["specialist_registry_count"] == 11
    assert len(matrix["receipt_sha256"]) == 64
    assert "macos_32gb_scientific_role" in matrix["recommendation"]

    out_path = tmp_path / "mistral5_receipt.json"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "audit_mistral5_hivemind_fit.py"), "--receipt", str(out_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["receipt_sha256"] == matrix["receipt_sha256"]

    scanner = PRSecurityScanner()
    for rel in (
        "src/hivemind/jepa/mistral5_feasibility.py",
        "scripts/audit_mistral5_hivemind_fit.py",
        "docs/MISTRAL5_NEMOCHONK_HIVEMIND_INTEGRATION_STUDY_2026-12-24.md",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(txt) == [], f"privacy leak in {rel}"
        if rel.endswith(".py"):
            assert scanner.scan_python_ast_security(rel, txt) == [], f"AST finding in {rel}"
