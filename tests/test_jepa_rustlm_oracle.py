#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for JEPA-X Step 2 (`JEPA-RustLM / Verus`) real SMT & Rust oracle."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import pytest
import rust_verus_oracle_verifier as rv  # noqa: E402


@pytest.mark.skipif(not rv.VERUS_BIN.is_file(), reason="Verus binary only installed on local T4 Disk 2")
def test_verus_oracle_accepts_all_refs_and_rejects_wrong_and_anticheat() -> None:
    assert len(rv.VERUS_BENCHMARK_TASKS) == 16
    for task in rv.VERUS_BENCHMARK_TASKS:
        good = rv.verify_verus_proof(task, task.reference_body)
        assert good["passed"] is True, f"Reference failed Verus for {task.task_id}: {good}"
        assert good["dense_reward"] == 1.0

        bad = rv.verify_verus_proof(task, task.wrong_body)
        assert bad["passed"] is False, f"Wrong body unexpectedly passed Verus for {task.task_id}: {bad}"

    # Anti-cheat must reject `assume(false)` immediately
    cheat = rv.verify_verus_proof(rv.VERUS_BENCHMARK_TASKS[0], "{ assume(false); lo }")
    assert cheat["passed"] is False
    assert cheat["stage"] == "anticheat_rejected"
    assert cheat["dense_reward"] == 0.0


def test_rust_identifier_renaming_and_public_local_mining() -> None:
    sample = "fn f(val: u64, lo: u64, hi: u64) -> u64 { let res = val; res }"
    renamed = rv.rename_rust_identifiers(sample, variant_seed=2)
    assert renamed != sample
    assert "v_alpha_2" in renamed and "out_beta_2" in renamed

    if rv.RUSTY_SUNDIALS_DIR.is_dir():
        pairs = rv.mine_public_local_rust_function_pairs(max_pairs=250)
        assert len(pairs) >= 100
        repos = {p["repo"] for p in pairs}
        assert "rusty-SUNDIALS" in repos
        assert repos.issubset({"rusty-SUNDIALS", "rusty-Fenris-CMRR"})
