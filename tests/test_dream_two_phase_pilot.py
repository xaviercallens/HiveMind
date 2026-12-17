# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the two-phase Dream nocturnal pilot gate, runner, and DPO driver chaining."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from hivemind.jepa.dream_pilot_gate import (
    DREAM_PLAN_SCHEMA,
    DREAM_POLICY_SCHEMA,
    DREAM_PREREG_SCHEMA,
    PHASE_B_MAX_PAIRS_CAP,
    build_treatment_and_control_candidates,
    evaluate_dream_ratchet,
    filter_dream_traces,
    guard_output_path,
    seal_sha256,
    validate_phase_b_preregistration,
    verify_sha256,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts" / "run_dream_nocturnal_pilot_t4.py"
DPO_DRIVER = REPO_ROOT / "scripts" / "train_jepa_x2_nearmiss_dpo_t4.py"
POLICY_JSON = REPO_ROOT / "artifacts" / "experiments" / "DREAM_PILOT_PHASE_AB_POLICY_2026-12-17.json"


def _sample_traces() -> list[dict[str, object]]:
    return [
        # 4 valid local student verified repair traces
        *[
            {
                "task_id": f"stu-{i}",
                "domain": "python",
                "resolved_by": "open_weight_t2",
                "source": "local_student_verified",
                "oracle_verified": True,
                "prompt": f"Return x + {i + 1}",
                "failed_code": f"def add_{i}(x: int) -> int:\n    return x - {i + 1}\n",
                "verified_code": f"def add_{i}(x: int) -> int:\n    return x + {i + 1}\n",
                "failure_bucket": "math_or_assertion_fail",
                "verifier_stderr": "AssertionError",
            }
            for i in range(4)
        ],
        # Duplicate of stu-0
        {
            "task_id": "stu-0-dup",
            "domain": "python",
            "resolved_by": "open_weight_t2",
            "source": "local_student_verified",
            "oracle_verified": True,
            "prompt": "Return x + 1",
            "failed_code": "def add_0(x: int) -> int:\n    return x - 1\n",
            "verified_code": "def add_0(x: int) -> int:\n    return x + 1\n",
        },
        # Unverified local trace (must be dropped)
        {
            "task_id": "unv-1",
            "domain": "python",
            "resolved_by": "open_weight_t2",
            "source": "local_student",
            "oracle_verified": False,
            "prompt": "Unverified",
            "failed_code": "def u(x): return x",
            "verified_code": "def u(x): return x + 2",
        },
        # Wrong domain (must be dropped for python)
        {
            "task_id": "rust-1",
            "domain": "rust_verus",
            "resolved_by": "open_weight_t2",
            "oracle_verified": True,
            "prompt": "Rust",
            "failed_code": "fn r() -> u64 { 0 }",
            "verified_code": "fn r() -> u64 { 1 }",
        },
        # Identical failed/verified (must be dropped)
        {
            "task_id": "eq-1",
            "domain": "python",
            "resolved_by": "open_weight_t2",
            "oracle_verified": True,
            "prompt": "Eq",
            "failed_code": "def e(): return 1",
            "verified_code": "def e(): return 1",
        },
        # Unknown source (must be dropped)
        {
            "task_id": "unk-1",
            "domain": "python",
            "resolved_by": "open_weight_t2",
            "source": "untrusted_scrape",
            "oracle_verified": True,
            "prompt": "Unk",
            "failed_code": "def k(): return 0",
            "verified_code": "def k(): return 1",
        },
        # 5 valid oracle-verified teacher traces (rejected in Phase A; capped to <= 50% in Phase B)
        *[
            {
                "task_id": f"tea-{i}",
                "domain": "python",
                "resolved_by": "frontier",
                "source": "teacher_verified",
                "oracle_verified": True,
                "prompt": f"Multiply x by {i + 2}",
                "failed_code": f"def mul_{i}(x: int) -> int:\n    return x + {i + 2}\n",
                "verified_code": f"def mul_{i}(x: int) -> int:\n    return x * {i + 2}\n",
                "failure_bucket": "math_or_assertion_fail",
            }
            for i in range(5)
        ],
    ]


def test_filter_phase_a_and_phase_b_and_control_builder() -> None:
    rows = _sample_traces()

    # Phase A: strictly student-only
    sel_a, st_a = filter_dream_traces(rows, phase="self_learn", domain="python")
    assert st_a["student_kept"] == 4 and st_a["teacher_kept"] == 0
    assert st_a["dropped_teacher_in_self_learn"] == 5
    assert st_a["dropped_duplicate"] == 1
    assert st_a["dropped_unverified"] == 1
    assert st_a["dropped_domain_mismatch"] == 1
    assert st_a["dropped_incomplete_or_identical"] == 1
    assert st_a["dropped_unknown_source"] == 1
    assert all(r["dream_provenance"] == "student" for r in sel_a)

    # Phase B: teacher ratio capped at <= 50% (4 student -> at most 4 teacher of 5)
    sel_b, st_b = filter_dream_traces(rows, phase="teacher_student", domain="python", max_pairs=20, max_teacher_ratio=0.50)
    assert st_b["student_kept"] == 4 and st_b["teacher_kept"] == 4 and st_b["dropped_teacher_ratio_cap"] == 1
    assert len(sel_b) == 8

    # Phase B without student anchor yields 0 rows (no pure-teacher distillation)
    only_teacher = [r for r in rows if r["resolved_by"] == "frontier"]
    sel_empty, st_empty = filter_dream_traces(only_teacher, phase="teacher_student", domain="python")
    assert sel_empty == [] and st_empty["dropped_teacher_ratio_cap"] == 5

    # Invalid arguments fail closed
    with pytest.raises(ValueError):
        filter_dream_traces(rows, phase="bad")
    with pytest.raises(ValueError):
        filter_dream_traces(rows, phase="self_learn", max_pairs=0)
    with pytest.raises(ValueError):
        filter_dream_traces(rows, phase="teacher_student", max_pairs=PHASE_B_MAX_PAIRS_CAP + 1)
    with pytest.raises(ValueError):
        filter_dream_traces(rows, phase="teacher_student", max_teacher_ratio=0.6)
    with pytest.raises(ValueError, match="protected"):
        guard_output_path("/opt/hivemind/t4/dream")

    # Unknown resolver classified as unknown
    _, st_bad_res = filter_dream_traces(
        [{"resolved_by": "other", "oracle_verified": True, "prompt": "p", "failed_code": "a", "verified_code": "b"}],
        phase="self_learn",
    )
    assert st_bad_res["dropped_unknown_source"] == 1

    # Balanced 50/50 flipped shuffled control
    trt, ctrl, meta = build_treatment_and_control_candidates(sel_a, seed=42)
    assert meta["n_clusters"] == 4 and meta["control_flipped_clusters"] == 2 and meta["control_flip_fraction"] == 0.5
    assert len(trt) == 8 and len(ctrl) == 8


def test_preregistration_validation_ratchet_and_policy_receipt() -> None:
    policy = json.loads(POLICY_JSON.read_text(encoding="utf-8"))
    assert policy["schema"] == DREAM_POLICY_SCHEMA
    assert verify_sha256(policy)
    assert policy["phase_a_self_learning"]["status"] == "AUTHORIZED_NOW"
    assert policy["phase_b_teacher_student_pilot"]["status"] == "DEFERRED_PREREG_REQUIRED"

    valid_prereg = seal_sha256(
        {
            "schema": DREAM_PREREG_SCHEMA,
            "owner_approved": True,
            "phase_a_baseline_receipt": "artifacts/experiments/DREAM_PHASE_A_BASELINE.json",
            "frozen_after_utc": "2026-12-20T00:00:00+00:00",
            "domain": "python",
            "max_pairs": 100,
            "max_teacher_ratio": 0.40,
            "kill_criteria": ["Abort if heldout_regressions > 0 or treatment_ci_low <= base_auroc"],
        },
        key="prereg_sha256",
    )
    assert validate_phase_b_preregistration(valid_prereg) == []

    tampered = dict(valid_prereg)
    tampered["max_pairs"] = 50
    assert any("prereg_sha256" in e for e in validate_phase_b_preregistration(tampered))

    bad_all = {
        "schema": "wrong",
        "owner_approved": False,
        "prereg_sha256": "short",
        "max_pairs": "nan",
        "max_teacher_ratio": 2.0,
        "kill_criteria": [],
    }
    errs = validate_phase_b_preregistration(bad_all)
    assert len(errs) >= 7
    assert any("max_pairs" in e for e in validate_phase_b_preregistration({**valid_prereg, "max_pairs": 999}))
    assert any("max_teacher_ratio" in e for e in validate_phase_b_preregistration({**valid_prereg, "max_teacher_ratio": "x"}))

    # Ratchet verdicts
    assert evaluate_dream_ratchet(treatment_auroc=0.88, treatment_ci_low=0.83, base_auroc=0.80, control_auroc=0.79, heldout_regressions=0)["verdict"] == "PROMOTE"
    assert evaluate_dream_ratchet(treatment_auroc=0.88, treatment_ci_low=0.83, base_auroc=0.80, control_auroc=0.79, heldout_regressions=1)["verdict"] == "REJECT_REGRESSION"
    assert evaluate_dream_ratchet(treatment_auroc=0.84, treatment_ci_low=0.78, base_auroc=0.80, control_auroc=0.70, heldout_regressions=0)["verdict"] == "HOLD_NO_GAIN"
    assert evaluate_dream_ratchet(treatment_auroc=0.85, treatment_ci_low=0.82, base_auroc=0.80, control_auroc=0.84, heldout_regressions=0)["verdict"] == "HOLD_CONTROL_BEAT"
    with pytest.raises(ValueError):
        evaluate_dream_ratchet(treatment_auroc=float("nan"), treatment_ci_low=0.8, base_auroc=0.7, control_auroc=0.7, heldout_regressions=0)
    with pytest.raises(ValueError):
        evaluate_dream_ratchet(treatment_auroc=0.8, treatment_ci_low=0.8, base_auroc=0.7, control_auroc=0.7, heldout_regressions=-1)


def test_runner_cli_end_to_end_and_dpo_driver_chaining(tmp_path: Path) -> None:
    cascade = tmp_path / "cascade.jsonl"
    cascade.write_text("\n".join(json.dumps(r) for r in _sample_traces()) + "\n", encoding="utf-8")
    dream_log = tmp_path / "dream_runs.jsonl"
    out_a = tmp_path / "out_a"

    # Hold file blocks
    hold = tmp_path / "HOLD"
    hold.write_text("pause\n", encoding="utf-8")
    r_hold = subprocess.run([sys.executable, str(RUNNER), "--hold-file", str(hold)], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert r_hold.returncode == 2 and "BLOCKED_HOLD_FILE" in r_hold.stderr

    # Protected T4 dir blocked
    r_prot = subprocess.run([sys.executable, str(RUNNER), "--output-dir", "/opt/hivemind/t4/x"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert r_prot.returncode == 2 and "REFUSED" in r_prot.stderr

    # Phase B refused without --owner-approved-pilot
    r_b_no = subprocess.run([sys.executable, str(RUNNER), "--phase", "teacher_student", "--cascade-log", str(cascade)], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert r_b_no.returncode == 2

    # Phase A dry-run succeeds with --allow-small-batch, writes plan, does NOT touch dream_log
    r_a = subprocess.run(
        [
            sys.executable, str(RUNNER),
            "--phase", "self_learn", "--domain", "python",
            "--cascade-log", str(cascade), "--dream-log", str(dream_log),
            "--output-dir", str(out_a), "--allow-small-batch",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_a.returncode == 0, r_a.stderr
    plan = json.loads(r_a.stdout)
    assert plan["schema"] == DREAM_PLAN_SCHEMA and verify_sha256(plan)
    assert plan["filter_stats"]["student_kept"] == 4 and plan["filter_stats"]["teacher_kept"] == 0
    assert not dream_log.exists()

    # Chain BOTH emitted candidate files directly into train_jepa_x2_nearmiss_dpo_t4.py --dry-run
    for arm_key in ("treatment_candidates", "control_candidates"):
        r_dpo = subprocess.run(
            [
                sys.executable, str(DPO_DRIVER),
                "--domain", "python", "--candidates", plan[arm_key],
                "--output-dir", str(tmp_path / f"dpo_{arm_key}"),
                "--scale", "1.5b", "--mode", "simpo", "--dry-run",
            ],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        )
        assert r_dpo.returncode == 0, r_dpo.stderr

    # Record ratchet appends one SHA-256 sealed line
    r_rat = subprocess.run(
        [
            sys.executable, str(RUNNER), "--record-ratchet",
            "--dream-log", str(dream_log), "--run-id", plan["run_id"],
            "--phase", "self_learn", "--domain", "python",
            "--treatment-auroc", "0.86", "--treatment-ci-low", "0.82",
            "--base-auroc", "0.78", "--control-auroc", "0.52",
            "--heldout-regressions", "0",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_rat.returncode == 0, r_rat.stderr
    logged = [json.loads(ln) for ln in dream_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(logged) == 1 and logged[0]["ratchet_passed"] is True and verify_sha256(logged[0])

    # Phase B dry-run with valid sealed prereg succeeds and keeps teacher <= 50%
    prereg_path = tmp_path / "prereg.json"
    prereg = seal_sha256(
        {
            "schema": DREAM_PREREG_SCHEMA,
            "owner_approved": True,
            "phase_a_baseline_receipt": "baseline.json",
            "frozen_after_utc": "2026-12-20T00:00:00+00:00",
            "domain": "python",
            "max_pairs": 50,
            "max_teacher_ratio": 0.50,
            "kill_criteria": ["Stop on any regression"],
        },
        key="prereg_sha256",
    )
    prereg_path.write_text(json.dumps(prereg), encoding="utf-8")
    r_b = subprocess.run(
        [
            sys.executable, str(RUNNER),
            "--phase", "teacher_student", "--domain", "python",
            "--owner-approved-pilot", "--prereg", str(prereg_path),
            "--cascade-log", str(cascade), "--dream-log", str(tmp_path / "unused_dream.jsonl"),
            "--output-dir", str(tmp_path / "out_b"), "--allow-small-batch",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_b.returncode == 0, r_b.stderr
    plan_b = json.loads(r_b.stdout)
    assert plan_b["filter_stats"]["student_kept"] == 4 and plan_b["filter_stats"]["teacher_kept"] == 4

    # ZeroStubAudit + AST security hygiene
    spec = importlib.util.spec_from_file_location("_test_zsa", REPO_ROOT / "third_party" / "gwaya" / "ast_audit.py")
    assert spec is not None and spec.loader is not None
    zsa_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = zsa_mod
    spec.loader.exec_module(zsa_mod)
    scanner = PRSecurityScanner()
    for rel in ("src/hivemind/jepa/dream_pilot_gate.py", "scripts/run_dream_nocturnal_pilot_t4.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert zsa_mod.ZeroStubAudit().audit_python_code(txt).is_clean
        assert scanner.scan_python_ast_security(rel, txt) == []
