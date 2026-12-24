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

    res_5090_flash = evaluate_mistral5_placement(flash_q4, rtx5090_128)
    assert res_5090_flash["verdict"] == PlacementVerdict.INFEASIBLE.value

    # Full GPU fit verified on an H100-class 80 GB envelope
    h100 = HardwareProfile("h100-80gb", "H100 80GB", "H100", "SM 9.0", 81_920, 4_096, 256.0, 16.0, 200.0, 3_350.0, True)
    res_h100 = evaluate_mistral5_placement(MISTRAL5_QUANT_PROFILES["nano-official-mxfp4"], h100, include_vision=True)
    assert res_h100["verdict"] == PlacementVerdict.FIT_FULL_GPU.value
    assert res_h100["required_cpu_ram_gib"] == 0.0


def test_mistral5_license_compliance_is_fail_closed_for_self_hosted_maas() -> None:
    assert evaluate_mistral5_license_compliance(DeploymentMode.INTERNAL_RESEARCH_EVAL)["allowed"] is True
    assert evaluate_mistral5_license_compliance(DeploymentMode.EMBEDDED_HARNESS_PRODUCT)["allowed"] is True
    assert evaluate_mistral5_license_compliance(DeploymentMode.API_RELAY_TO_HOSTED_PROVIDER)["allowed"] is True

    maas = evaluate_mistral5_license_compliance(DeploymentMode.THIRD_PARTY_SELF_HOSTED_MAAS)
    assert maas["allowed"] is False
    assert maas["requires_commercial_license"] is True

    over_cap = evaluate_mistral5_license_compliance(
        DeploymentMode.EMBEDDED_HARNESS_PRODUCT,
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
