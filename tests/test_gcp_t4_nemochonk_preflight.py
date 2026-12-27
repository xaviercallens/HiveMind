# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for GCP Tesla T4 J+2 fail-closed preflight, cost guard, and GPU receipt validator."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from hivemind.compress.gcp_t4_nemochonk_preflight import (
    GCP_T4_PREFLIGHT_SCHEMA,
    NANO_LIGHT_31PCT_KV_RUNTIME_MIB,
    NANO_LIGHT_31PCT_WEIGHTS_MIB,
    SPOT_T4_NODE_TOTAL_USD_H,
    T4_MIN_FREE_VRAM_MIB,
    T4_TOTAL_VRAM_MIB,
    build_gcp_t4_j2_readiness_bundle,
    check_protected_path_guard,
    check_t4_daytime_window_utc,
    check_t4_vram_budget,
    estimate_gcp_t4_spot_run_cost,
    validate_t4_gpu_execution_receipt,
)
from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT_MOD = ROOT / "src" / "hivemind" / "compress" / "gcp_t4_nemochonk_preflight.py"
CLI_SCRIPT = ROOT / "scripts" / "prepare_gcp_t4_j2_nemochonk.py"
RUNBOOK_DOC = ROOT / "docs" / "MISTRAL5_GCP_T4_J2_RUNBOOK_2026-12-27.md"
SEALED_RECEIPT = ROOT / "artifacts" / "experiments" / "E_M5_GCP_T4_J2_PREFLIGHT_2026-12-25.json"


def test_protected_path_guard_blocks_opt_hivemind_t4_and_traversal() -> None:
    ok = check_protected_path_guard(["/var/tmp/hivemind_m5_t4", "/tmp/work/out", "/"])
    assert ok["passed"] is True
    assert ok["violations"] == []

    bad = check_protected_path_guard(
        [
            "/opt/hivemind/t4",
            "/opt/hivemind/t4/models/cache",
            "/opt/hivemind/other/../t4/./sub",
            "/var/tmp/safe",
        ]
    )
    assert bad["passed"] is False
    assert len(bad["violations"]) == 3


def test_t4_vram_budget_guard_passes_nano_light_and_blocks_floor_breach() -> None:
    ok = check_t4_vram_budget()
    assert ok["passed"] is True
    assert ok["fully_vram_resident_zero_offload"] is True
    assert ok["projected_used_mib"] == NANO_LIGHT_31PCT_WEIGHTS_MIB + NANO_LIGHT_31PCT_KV_RUNTIME_MIB
    assert ok["projected_free_mib"] == T4_TOTAL_VRAM_MIB - ok["projected_used_mib"]
    assert ok["projected_free_mib"] > T4_MIN_FREE_VRAM_MIB

    # If another session already uses 2,000 MiB, loading Nano-Light would breach the 4,300 MiB floor
    breach = check_t4_vram_budget(existing_used_mib=2_000)
    assert breach["passed"] is False
    assert breach["projected_free_mib"] < T4_MIN_FREE_VRAM_MIB

    with pytest.raises(ValueError):
        check_t4_vram_budget(model_vram_mib=-1)


def test_daytime_utc_window_guard() -> None:
    assert check_t4_daytime_window_utc("2026-12-27T08:00:00+00:00")["passed"] is True
    assert check_t4_daytime_window_utc("2026-12-27T15:59:00Z")["passed"] is True
    assert check_t4_daytime_window_utc("2026-12-27T08:30:00")["passed"] is True
    assert check_t4_daytime_window_utc("2026-12-27T06:59:00+00:00")["passed"] is False
    assert check_t4_daytime_window_utc("2026-12-27T16:00:00+00:00")["passed"] is False
    assert check_t4_daytime_window_utc("2026-12-27T22:00:00+00:00")["passed"] is False


def test_gcp_spot_cost_guard_enforces_spot_no_static_ip_and_budget() -> None:
    ok = estimate_gcp_t4_spot_run_cost(2.0)
    assert ok["passed"] is True
    assert ok["hourly_spot_rate_usd"] == pytest.approx(SPOT_T4_NODE_TOTAL_USD_H)
    assert ok["estimated_run_cost_usd"] == pytest.approx(0.382)

    bad = estimate_gcp_t4_spot_run_cost(
        2.0,
        provisioning_model="STANDARD",
        static_ip_attached=True,
        current_monthly_spend_usd=149.90,
        monthly_budget_usd=150.0,
    )
    assert bad["passed"] is False
    assert len(bad["violations"]) == 3

    with pytest.raises(ValueError):
        estimate_gcp_t4_spot_run_cost(0.0)
    with pytest.raises(ValueError):
        estimate_gcp_t4_spot_run_cost(1.0, monthly_budget_usd=0.0)


def test_gpu_receipt_validator_rejects_cpu_fallback_and_accepts_valid_t4() -> None:
    valid = {
        "cuda_active": True,
        "device_name": "NVIDIA Tesla T4",
        "mode": "t4_sm75_leech36_bench",
        "execution_backend": "cuda_sm75",
        "peak_vram_mib": 9_943,
        "min_free_vram_mib": 5_417,
        "vm_autostop": {
            "autostop_armed": True,
            "start_utc": "2026-12-27T08:00:00+00:00",
            "end_utc": "2026-12-27T09:00:00+00:00",
            "job_exit_code": 0,
        },
        "producer": "claude-t4",
        "verifier": "agy-cpu-v2",
    }
    assert validate_t4_gpu_execution_receipt(valid)["passed"] is True

    # Silent CPU fallback (LL-42-e), missing autostop, same producer/verifier, zero VRAM, bad exit code
    bad = {
        "cuda_active": False,
        "device_name": "CPU",
        "mode": "cpu_exact_p0_fallback",
        "execution_backend": "dry_run",
        "peak_vram_mib": 0,
        "min_free_vram_mib": 4_000,
        "vm_autostop": {
            "autostop_armed": False,
            "start_utc": "",
            "end_utc": "",
            "job_exit_code": True,
        },
        "producer": "same-agent",
        "verifier": "same-agent",
    }
    res = validate_t4_gpu_execution_receipt(bad)
    assert res["passed"] is False
    assert len(res["reasons"]) >= 8


def test_preflight_bundle_matches_sealed_receipt_and_cli_fails_closed_without_t4(tmp_path: Path) -> None:
    bundle = build_gcp_t4_j2_readiness_bundle()
    assert bundle["schema"] == GCP_T4_PREFLIGHT_SCHEMA
    assert bundle["t4_gpu_used_mib"] == 0
    assert bundle["cuda_active"] is False
    assert bundle["all_preflight_checks_passed"] is True

    sealed = json.loads(SEALED_RECEIPT.read_text(encoding="utf-8"))
    assert bundle["receipt_sha256"] == sealed["receipt_sha256"]

    # CLI default CPU preflight matches sealed SHA-256
    out_path = tmp_path / "t4_preflight.json"
    p_cpu = subprocess.run(
        [sys.executable, str(CLI_SCRIPT), "--receipt", str(out_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_cpu.returncode == 0, p_cpu.stderr
    assert json.loads(out_path.read_text(encoding="utf-8"))["receipt_sha256"] == sealed["receipt_sha256"]

    # CLI `--run-on-t4-require-gpu` MUST fail closed (exit 2) on CPU host — zero silent CPU fallback!
    p_gpu = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--run-on-t4-require-gpu",
            "--autostop-armed",
            "--work-dir",
            str(tmp_path / "t4_work"),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_gpu.returncode == 2
    assert "FAIL-CLOSED" in p_gpu.stderr


def test_gcp_t4_j2_artifacts_pass_security_and_privacy_scans() -> None:
    scanner = PRSecurityScanner()
    for path in (PREFLIGHT_MOD, CLI_SCRIPT, RUNBOOK_DOC, SEALED_RECEIPT):
        text = path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == [], f"Privacy leak in {path.name}"
        if path.suffix == ".py":
            assert scanner.scan_python_ast_security(str(path.relative_to(ROOT)), text) == []
