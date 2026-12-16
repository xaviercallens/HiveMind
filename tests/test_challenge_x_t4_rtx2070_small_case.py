# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for gated Tesla T4 (16 GB) + consumer RTX 2070 (8 GB) small-case validator."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hivemind.jepa.small_case_gpu_validator import (  # noqa: E402
    check_gpu_execution_gate,
    fuse_and_validate_two_node_bricks,
    query_nvidia_smi_snapshot,
    run_small_case_specialist_brick,
    seal_validation_receipt,
    select_turing_safe_amp_dtype,
)

CLI_PATH = REPO_ROOT / "scripts" / "validate_challenge_x_t4_and_rtx2070_small_case.py"
MOD_PATH = REPO_ROOT / "src" / "hivemind" / "jepa" / "small_case_gpu_validator.py"
DOC_PATH = REPO_ROOT / "docs" / "T4_AND_RTX2070_SMALL_CASE_VALIDATION.md"
DRYRUN_RECEIPT = REPO_ROOT / "artifacts" / "experiments" / "CHALLENGE_X_T4_RTX2070_SMALL_CASE_DRYRUN_RECEIPT.json"
PUBLISHER_PATH = REPO_ROOT / "scripts" / "publish_jepa_x_model_bundle_hf.py"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_gpu_embargo_contention_and_turing_precision_gates(monkeypatch) -> None:
    snap_live = query_nvidia_smi_snapshot()
    assert isinstance(snap_live, dict) and "available" in snap_live and "external_pids" in snap_live

    import subprocess as _sp

    def _raise_missing(*_args, **_kwargs):
        raise FileNotFoundError("nvidia-smi missing")

    monkeypatch.setattr(_sp, "check_output", _raise_missing)
    snap_err = query_nvidia_smi_snapshot()
    assert snap_err["available"] is False and snap_err["free_mib"] == 0

    assert select_turing_safe_amp_dtype(7, 5) == {
        "autocast_dtype": "float16",
        "master_adapter_dtype": "float32",
    }
    assert select_turing_safe_amp_dtype(8, 0) == {
        "autocast_dtype": "bfloat16",
        "master_adapter_dtype": "float32",
    }

    with pytest.raises(ValueError, match="Unsupported role"):
        check_gpu_execution_gate("h100-invalid")

    # T4 blocked before embargo unless --unlock-t4 is passed AND T4 is contention-free
    before_embargo = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
    free_snap = {"available": True, "gpu_name": "Tesla T4", "used_mib": 100, "free_mib": 15000, "external_pids": []}
    with pytest.raises(RuntimeError, match="embargo active"):
        check_gpu_execution_gate("t4-16gb", now_utc=before_embargo, unlock_t4=False, gpu_snapshot=free_snap)

    after_embargo = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
    busy_snap = {"available": True, "gpu_name": "Tesla T4", "used_mib": 11939, "free_mib": 2973, "external_pids": [1187226]}
    with pytest.raises(RuntimeError, match="external PID"):
        check_gpu_execution_gate("t4-16gb", now_utc=after_embargo, unlock_t4=False, gpu_snapshot=busy_snap)

    low_vram_snap = {"available": True, "gpu_name": "Tesla T4", "used_mib": 6000, "free_mib": 9000, "external_pids": []}
    with pytest.raises(RuntimeError, match="free VRAM"):
        check_gpu_execution_gate("t4-16gb", now_utc=after_embargo, unlock_t4=False, gpu_snapshot=low_vram_snap)

    no_gpu = {"available": False, "gpu_name": "none", "used_mib": 0, "free_mib": 0, "external_pids": []}
    with pytest.raises(RuntimeError, match="no available GPU"):
        check_gpu_execution_gate("t4-16gb", now_utc=after_embargo, gpu_snapshot=no_gpu)

    ok_t4 = check_gpu_execution_gate("t4-16gb", now_utc=after_embargo, gpu_snapshot=free_snap)
    assert ok_t4["allowed"] is True and ok_t4["device"] == "cuda"

    # RTX 2070 WDDM cap & VRAM checks
    with pytest.raises(ValueError, match="WDDM ceiling"):
        check_gpu_execution_gate("rtx2070-8gb", max_rtx2070_budget_mib=7500, gpu_snapshot=free_snap)
    with pytest.raises(RuntimeError, match="no available GPU"):
        check_gpu_execution_gate("rtx2070-8gb", gpu_snapshot=no_gpu)
    with pytest.raises(RuntimeError, match="2048 MiB"):
        check_gpu_execution_gate(
            "rtx2070-8gb",
            gpu_snapshot={"available": True, "gpu_name": "RTX 2070", "used_mib": 7000, "free_mib": 1000, "external_pids": []},
        )
    ok_rtx = check_gpu_execution_gate(
        "rtx2070-8gb",
        gpu_snapshot={"available": True, "gpu_name": "RTX 2070", "used_mib": 500, "free_mib": 7500, "external_pids": []},
    )
    assert ok_rtx["allowed"] is True and ok_rtx["vram_cap_mib"] == 6144


def test_two_node_small_case_training_fusion_and_cli_dryrun(monkeypatch, tmp_path: Path) -> None:
    # the CLI's cpu-dry-run sets CUDA_VISIBLE_DEVICES=""; setenv records the original state (even "unset") and
    # restores it at teardown, so the suite's environment stays unchanged (test_collection_has_no_env_side_effects.py)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    b_rtx = run_small_case_specialist_brick("cpu-dry-run", "rtx2070_controllm_reachy", device="cpu", steps=24, seed=42)
    b_t4 = run_small_case_specialist_brick(
        "cpu-dry-run", "t4_lean4_monge", device="cpu", steps=24, seed=137, v0_shared=b_rtx["artifacts"]["v0"]
    )
    assert b_rtx["p0_annihilation_norm"] < 1e-5
    assert b_t4["p0_annihilation_norm"] < 1e-5
    assert b_rtx["collapsed_dims_pct"] == 0.0 and b_rtx["heldout_gain_pct"] > 10.0

    fused = fuse_and_validate_two_node_bricks(b_rtx, b_t4)
    assert fused["all_orthogonality_gates_passed"] is True
    assert fused["sparse_top1_target_cosine"] > fused["uniform_t23_target_cosine"]

    cli = _load_mod("validate_challenge_x_t4_and_rtx2070_small_case", CLI_PATH)
    # write to a temporary path so running the test never rewrites the committed dry-run receipt
    tmp_out = tmp_path / "dryrun_receipt.json"
    rc = cli.main(["--role", "cpu-dry-run", "--steps", "20", "--output", str(tmp_out)])
    assert rc == 0

    for receipt_file in (tmp_out, DRYRUN_RECEIPT):
        rec = json.loads(receipt_file.read_text(encoding="utf-8"))
        assert rec["role"] == "cpu-dry-run"
        assert rec["brick_rtx2070"]["peak_cuda_mib"] == 0.0
        assert rec["two_node_fusion"]["all_orthogonality_gates_passed"] is True
        recomputed = seal_validation_receipt({k: v for k, v in rec.items() if k != "receipt_sha256"})["receipt_sha256"]
        assert rec["receipt_sha256"] == recomputed

    pub = _load_mod("publish_jepa_x_model_bundle_hf", PUBLISHER_PATH)
    priv_re = re.compile(
        "|".join(["Elen" + "chus", "Lean" + "Flow", "nSymbo" + "Coder", "attention" + "matter", "Optimal" + "Energy", "Numer" + "ica", "runux-" + "ai-runtime"]),
        re.IGNORECASE,
    )
    for target in (MOD_PATH, CLI_PATH, DOC_PATH, DRYRUN_RECEIPT, Path(__file__)):
        txt = target.read_text(encoding="utf-8")
        assert pub.PRIVATE_TOKEN_RE.findall(txt) == []
        assert priv_re.findall(txt) == []
