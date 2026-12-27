# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit, end-to-end gateway/OpenTrainer, security, and privacy tests for HiveMind Self-Dogfooding & ASH v1.0.0."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY
from hivemind.router.hivemind_self_dogfooding import (
    ASH_RELEASE_VERSION,
    EXPECTED_SPECIALIST_COUNT,
    SELF_DOGFOODING_MODEL_MOUNTS,
    SELF_DOGFOODING_SCHEMA,
    build_prosumer_deployment_plan,
    run_hivemind_self_dogfooding_verification,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "src/hivemind/router/hivemind_self_dogfooding.py"
CLI_PATH = REPO_ROOT / "scripts/run_hivemind_self_dogfooding.py"
RECEIPT_PATH = REPO_ROOT / "artifacts/experiments/E_HIVEMIND_SELF_DOGFOODING_ASH_V100_2026-12-27.json"
DOC_PATH = REPO_ROOT / "docs/ASH_V100_INTEGRATION_AND_HIVEMIND_SELF_DOGFOODING_2026-12-27.md"


def test_prosumer_deployment_plan_respects_t4_vram_floor() -> None:
    assert len(JEPA_X_SPECIALIST_REGISTRY) == EXPECTED_SPECIALIST_COUNT == 11
    assert len(SELF_DOGFOODING_MODEL_MOUNTS) == 5
    plan = build_prosumer_deployment_plan()
    assert plan["ash_release_version"] == ASH_RELEASE_VERSION == "v1.0.0"
    assert plan["t4_free_floor_mib"] == 4_300
    assert plan["t4_coresident_vram_mib"] == 8_015
    assert plan["t4_projected_free_vram_mib"] == 7_345
    assert plan["t4_floor_respected"] is True
    assert "hivemind_producer_agent.py" in plan["operator_commands"]["t4_producer_agent"]
    assert "OPENAI_BASE_URL=" in plan["operator_commands"]["ash_v100_consumer_env"]


def test_end_to_end_self_dogfooding_and_sealed_receipt(tmp_path: Path) -> None:
    sealed = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert sealed["schema"] == SELF_DOGFOODING_SCHEMA
    assert sealed["t4_gpu_used_mib"] == 0
    assert sealed["cuda_active"] is False
    assert sealed["specialist_registry_count"] == 11
    assert sealed["deployment_plan"]["t4_floor_respected"] is True

    inf = sealed["inference_dogfooding"]
    assert inf["live_producers_registered"] == 2
    assert inf["completions_routed_to_own_fleet"] == 3
    assert inf["served_local_models"] == ["qwen3.5:9b", "qwen3:4b", "smollm3:3b"]
    assert inf["stream_requests_verified"] == 1
    assert inf["total_requests_recorded"] == 3

    ledger = inf["reciprocal_hmt_ledger"]
    assert ledger["monetary_value_eur_usd"] == 0.0
    assert ledger["exact_conservation_ok"] is True
    assert ledger["hash_chain_verified"] is True
    assert ledger["t4_producer_earned_hmt"] > 0.0
    assert ledger["rtx2070_producer_earned_hmt"] > 0.0
    assert ledger["sum_balances_hmt"] == ledger["total_minted_hmt"] == 100.0

    ot = sealed["opentrainer_dogfooding"]
    assert ot["campaign_allowlist_ok"] is True
    assert ot["t4_delta_http_status"] == 200
    assert ot["rtx2070_delta_http_status"] == 200
    assert ot["unregistered_campaign_rejected_400"] is True
    assert ot["t4_vram_floor_respected"] is True

    # Re-run live via Python API & CLI and confirm bit-exact deterministic receipt_sha256
    fresh = run_hivemind_self_dogfooding_verification()
    assert fresh["receipt_sha256"] == sealed["receipt_sha256"]

    out_file = tmp_path / "cli_dogfood_receipt.json"
    proc = subprocess.run(
        [sys.executable, str(CLI_PATH), "--receipt", str(out_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    cli_json = json.loads(out_file.read_text(encoding="utf-8"))
    assert cli_json["receipt_sha256"] == sealed["receipt_sha256"]
    assert sealed["receipt_sha256"] in DOC_PATH.read_text(encoding="utf-8")


def test_self_dogfooding_security_and_privacy_zero_leaks() -> None:
    scanner = PRSecurityScanner()
    for py_path in (MODULE_PATH, CLI_PATH, Path(__file__)):
        rel = str(py_path.relative_to(REPO_ROOT))
        text = py_path.read_text(encoding="utf-8")
        assert scanner.scan_python_ast_security(rel, text) == []
        assert scanner.scan_text_for_payment_solicitation(text, rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []

    for artifact in (MODULE_PATH, CLI_PATH, RECEIPT_PATH, DOC_PATH, Path(__file__)):
        leaks = scan_text_for_privacy_leaks(artifact.read_text(encoding="utf-8"))
        assert leaks == [], f"Privacy leaks in {artifact}: {leaks}"
