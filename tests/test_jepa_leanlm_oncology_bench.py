# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the CPU-only JEPA-LeanLM Oncology NBI-1 benchmark harness."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_jepa_leanlm_oncology_bench.py"
TASKS_JSONL = REPO_ROOT / "artifacts" / "experiments" / "oncology_leanlm_bench_tasks_168.jsonl"
QUEUE_JSON = REPO_ROOT / "artifacts" / "experiments" / "CPU_jepa_leanlm_oncology_bench_queue.json"


def _load_mod():
    spec = importlib.util.spec_from_file_location("run_jepa_leanlm_oncology_bench", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_frozen_tasks_jsonl_and_queue_manifest() -> None:
    mod = _load_mod()
    rep = mod.verify_tasks_jsonl(TASKS_JSONL)
    assert rep["ok"] is True, rep
    assert rep["tasks_sha256"] == mod.EXPECTED_TASKS_SHA256
    assert rep["total_tasks"] == 168
    assert rep["split_counts"] == {"test_ext": 41, "train": 85, "validation": 42}

    q = json.loads(QUEUE_JSON.read_text(encoding="utf-8"))
    assert q["tasks_sha256"] == mod.EXPECTED_TASKS_SHA256
    assert q["hardware_guardrails"]["gpu_vram_required_mib"] == 0
    assert len(q["jobs"]) == 4


def test_ssrf_loopback_guard() -> None:
    mod = _load_mod()
    assert mod.validate_loopback_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert mod.validate_loopback_url("http://localhost:8094") == "http://localhost:8094"
    with pytest.raises(ValueError):
        mod.validate_loopback_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        mod.validate_loopback_url("https://example.org/api")


def test_splice_proof_preserves_namespace_and_blocks_tamper() -> None:
    mod = _load_mod()
    src = (
        "namespace Foo\n"
        "def helper (n : Nat) : Nat := n\n"
        "theorem t_ok (n : Nat) : helper n = n := by\n"
        "  rfl\n"
        "end Foo\n"
    )
    stmt = "theorem t_ok (n : Nat) : helper n = n"
    h = mod.compute_statement_sha256(stmt)
    spliced, name = mod.splice_theorem_proof(src, h, "by simp [helper]")
    assert name == "t_ok"
    assert "def helper" in spliced
    assert ":= by\n  simp [helper]\n#print axioms t_ok\nend Foo" in spliced

    with pytest.raises(ValueError, match="statement_lock_mismatch"):
        mod.splice_theorem_proof(src, h, "rfl", raw_full_theorem="theorem t_ok (n : Nat) : True := by trivial\n")


def test_triaxial_and_negative_controls() -> None:
    mod = _load_mod()
    neg = mod.run_negative_controls()
    assert neg["ok"] is True, neg
    stmt = "theorem t1 (a : Nat) : a = a"
    assert mod.triaxial_static_audit(stmt, "rfl") == []
    assert any("sorry" in e for e in mod.triaxial_static_audit(stmt, "sorry"))
    assert any("placeholder" in e for e in mod.triaxial_static_audit(stmt, "-- Your code here\nrfl"))
    assert any("vacuous" in e for e in mod.triaxial_static_audit("theorem tv : True", "trivial"))


def test_exact_mcnemar_and_verdict_table() -> None:
    mod = _load_mod()
    assert math.isclose(mod.exact_mcnemar_one_sided(3, 0), 0.125, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(mod.exact_mcnemar_one_sided(5, 0), 0.03125, rel_tol=0, abs_tol=1e-12)

    v_inc, _ = mod.compute_verdict(toolchain_ok=False, neg_controls_ok=True, ref_compiled=41, ref_total=41, sorry_count=0, axiom_violations=0, b_gain=10, c_loss=0)
    assert v_inc == "INCONCLUSIVE"
    v_lowref, _ = mod.compute_verdict(toolchain_ok=True, neg_controls_ok=True, ref_compiled=30, ref_total=41, sorry_count=0, axiom_violations=0, b_gain=10, c_loss=0)
    assert v_lowref == "INCONCLUSIVE"
    v_pass, _ = mod.compute_verdict(toolchain_ok=True, neg_controls_ok=True, ref_compiled=40, ref_total=41, sorry_count=0, axiom_violations=0, b_gain=5, c_loss=0)
    assert v_pass == "PASS"
    v_sorry, _ = mod.compute_verdict(toolchain_ok=True, neg_controls_ok=True, ref_compiled=40, ref_total=41, sorry_count=1, axiom_violations=0, b_gain=10, c_loss=0)
    assert v_sorry == "NOT_MET"
    v_nm, _ = mod.compute_verdict(toolchain_ok=True, neg_controls_ok=True, ref_compiled=40, ref_total=41, sorry_count=0, axiom_violations=0, b_gain=3, c_loss=0)
    assert v_nm == "NOT_MET"
    v_base, _ = mod.compute_verdict(toolchain_ok=True, neg_controls_ok=True, ref_compiled=40, ref_total=41, sorry_count=0, axiom_violations=0, b_gain=0, c_loss=0, is_baseline_arm=True)
    assert v_base == "EXTERNAL_BASELINE"


def test_cli_check_only_and_refuse_train_split(tmp_path: Path) -> None:
    mod = _load_mod()
    assert mod.main(["--check-only"]) == 0
    assert mod.main(["--dry-run", "--split", "test_ext"]) == 0
    assert mod.main(["--dry-run", "--split", "train"]) == 2
