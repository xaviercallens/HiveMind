# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit and integration tests for GWAYA v2 + JEPA-X^2 DPO v4 + First Junior Loop."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import pytest

from hivemind.jepa.gwaya2_jepax2_first_loop import (
    AMENDMENT4_DEFAULT_CALIBRATIONS,
    DEFAULT_GENERATOR_MODEL,
    FIRST_LOOP_INTEGRATION_SCHEMA,
    Gwaya2GuardedBackend,
    Gwaya2JepaX2FirstLoop,
    classify_amendment4,
    load_dec2026_stabilization_ledger,
    score_first_loop_outcomes,
)
from hivemind.jepa.junior_companion_t4 import FLOOR_MIB, JudgeCalibration, TaskOutcome
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockBackend:
    def __init__(self, *, free_mib_value: int = 14_912, lease_ok: bool = True, score_map: dict[str, float] | None = None) -> None:
        self._free = free_mib_value
        self._lease_ok = lease_ok
        self._res: list[str] = []
        self._score_map = score_map or {"quantum": -2.0, "bio": -4.5}
        self.frontier_calls: list[tuple[str, str]] = []
        self.judge_calls: list[tuple[str, str]] = []
        self.verify_calls: list[str] = []

    def free_mib(self) -> int | None:
        return self._free - 6293 * len(self._res)

    def lease_acquire(self, holder: Mapping[str, Any]) -> bool:
        return self._lease_ok

    def lease_release(self) -> None:
        return None

    def ollama_resident(self) -> list[str]:
        return list(self._res)

    def ollama_load(self, model: str) -> None:
        self._res.append(model)

    def ollama_unload(self, model: str) -> None:
        self._res.remove(model)

    def judge_load(self) -> None:
        self._res.append("judge")

    def judge_unload(self) -> None:
        self._res.remove("judge")

    def generate(self, model: str, task: Mapping[str, Any]) -> list[str]:
        return [str(task["candidate_code"])]

    def gwaya_verify(self, task: Mapping[str, Any], code: str) -> str:
        self.verify_calls.append(str(task["task_id"]))
        return str(task.get("inner_verdict", "VERIFIED"))

    def judge_score(self, prompt: str, code: str, domain: str | None = None) -> float:
        self.judge_calls.append((str(domain), prompt))
        return float(self._score_map.get(str(domain), -10.0))

    def route(self, prompt: str) -> str:
        if "lean4" in prompt.lower():
            return "lean4"
        if "bio" in prompt.lower():
            return "bio"
        if "quantum" in prompt.lower():
            return "quantum"
        return "python"

    def frontier_solve(self, task: Mapping[str, Any], reason: str) -> dict[str, str]:
        self.frontier_calls.append((str(task["task_id"]), reason))
        return {"escalated": str(task["task_id"]), "reason": reason}


def test_dec2026_stabilization_ledger_reads_real_receipts_and_stays_stage0(tmp_path: Path) -> None:
    ledger = load_dec2026_stabilization_ledger(REPO_ROOT)
    assert ledger["schema"] == FIRST_LOOP_INTEGRATION_SCHEMA
    assert ledger["specialist_registry_count"] == 11
    assert ledger["default_generator"] == DEFAULT_GENERATOR_MODEL
    assert ledger["receipts"]["gwaya_v3b_qwen35_9b"]["verdict"] == "MET"
    assert ledger["receipts"]["jepax2_dpo_v4_quantum"]["verdict"] == "MET"
    assert ledger["receipts"]["jepax2_dpo_v4_bio"]["verdict"] == "MET"
    assert ledger["receipts"]["jepax2_lean_b"]["verdict"] == "MET"
    assert ledger["receipts"]["e17_x3_2"]["verdict"] == "NOT_MET"
    assert ledger["receipts"]["e7b_2_stage1"]["verdict"] == "NOT_MET"
    assert ledger["receipts"]["gwaya_v3_humaneval"]["verdict"] == "NOT_MET"
    assert ledger["convergence_decision"]["interlock_mode"] == "STAGE0_SAFE_INTERLOCK"
    assert ledger["convergence_decision"]["full_convergence_unlocked"] is False
    assert any("E17_good_views=NOT_MET" in b for b in ledger["convergence_decision"]["blocking_gates"])
    assert any("E7b_looped_terminal_kv=NOT_MET" in b for b in ledger["convergence_decision"]["blocking_gates"])

    # Missing receipts directory fails closed cleanly
    missing = load_dec2026_stabilization_ledger(tmp_path)
    assert missing["receipts"]["gwaya_v3b_qwen35_9b"]["present"] is False
    assert missing["convergence_decision"]["full_convergence_unlocked"] is False


def test_guarded_backend_blocks_todo_stub_before_inner_verifier_or_judge() -> None:
    with pytest.raises(TypeError, match="lacks"):
        Gwaya2GuardedBackend(object())

    inner = _MockBackend()
    guarded = Gwaya2GuardedBackend(inner)
    bad_task = {"task_id": "t_bad", "domain": "quantum", "prompt": "quantum task"}
    verdict_bad = guarded.gwaya_verify(bad_task, "def f(x):\n    # TODO: fill\n    return 0\n")
    assert verdict_bad == "FAILED"
    assert inner.verify_calls == []
    assert len(guarded.wrapper_rejections) == 1
    assert guarded.wrapper_rejections[0]["verdict"] == "REJECTED_WRAPPER_COMMENT_MARKER"

    good_task = {"task_id": "t_ok", "domain": "quantum", "prompt": "quantum task"}
    verdict_ok = guarded.gwaya_verify(good_task, "def f(x: int) -> int:\n    return x + 1\n")
    assert verdict_ok == "VERIFIED"
    assert inner.verify_calls == ["t_ok"]


def test_classify_and_score_amendment4_and_original_rules() -> None:
    assert classify_amendment4(True, None) == "CORRECT"
    assert classify_amendment4(False, None) == "WRONG"
    assert classify_amendment4(False, {"visible": False, "hidden": [True, True]}) == "WRONG"
    assert classify_amendment4(False, {"visible": True, "hidden": []}) == "WRONG"
    assert classify_amendment4(False, {"visible": True, "hidden": [True, False]}) == "CORRECTABLE"
    assert classify_amendment4(False, {"visible": True, "hidden": [True, False, False]}) == "WRONG"

    tasks = [{"task_id": f"t{i}", "domain": "quantum"} for i in range(12)]
    outcomes = [TaskOutcome(f"t{i}", "junior", "gwaya_verified+judge_ranked") for i in range(10)] + [
        TaskOutcome("t10", "frontier", "gwaya_rejected"),
        TaskOutcome("t11", "frontier", "judge_veto"),
    ]
    hidden = {f"t{i}": (i < 8) for i in range(12)}
    splits = {"t8": {"visible": True, "hidden": [True, False]}, "t9": {"visible": True, "hidden": [True, False]}}
    scored = score_first_loop_outcomes(outcomes, tasks, hidden, per_assert_splits=splits)
    assert scored["correct"] == 8 and scored["correctable"] == 2 and scored["wrong"] == 0
    assert scored["decision_amendment4"] == "PASS"
    assert scored["decision_original_rule"] == "FAIL"  # 2/10 = 20% > 10% original guard

    aborted = score_first_loop_outcomes(outcomes, tasks, hidden, aborted=True)
    assert aborted["decision_amendment4"] == "ABORTED" and aborted["report_only"] is True

    few = score_first_loop_outcomes(outcomes[:5], tasks[:5], hidden)
    assert few["decision_amendment4"] == "INCONCLUSIVE"


def test_first_loop_orchestrator_end_to_end_and_abort_stop() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        Gwaya2JepaX2FirstLoop(backend=_MockBackend(), repo_root=REPO_ROOT, batch_size=0)
    with pytest.raises(ValueError, match="AGENTS.md"):
        Gwaya2JepaX2FirstLoop(backend=_MockBackend(), repo_root=REPO_ROOT, floor_mib=FLOOR_MIB - 100)

    inner = _MockBackend()
    orch = Gwaya2JepaX2FirstLoop(backend=inner, repo_root=REPO_ROOT, batch_size=2)
    tasks = [
        {"task_id": "q_ok", "domain": "quantum", "prompt": "quantum circuit fidelity", "candidate_code": "def f(x):\n    return x + 1\n"},
        {"task_id": "q_todo", "domain": "quantum", "prompt": "quantum stub", "candidate_code": "def f(x):\n    # TODO: impl\n    return 0\n"},
        {"task_id": "b_ok", "domain": "bio", "prompt": "bio kinetics", "candidate_code": "def g(x):\n    return 2 * x\n"},
        {"task_id": "l_esc", "domain": "lean4", "language": "lean4", "prompt": "lean4 proof", "candidate_code": "theorem t : 1 = 1 := rfl\n"},
    ]
    rep = orch.run_first_loop(
        tasks,
        hidden_verdict_fn=lambda tid: tid in {"q_ok", "b_ok", "l_esc"},
        per_assert_split_fn=lambda t: {"visible": True, "hidden": [True, True]},
    )
    by_id = {o["task_id"]: o for o in rep["outcomes"]}
    assert by_id["q_ok"]["handled_by"] == "junior" and by_id["q_ok"]["judge"] == "RANKED"
    assert by_id["b_ok"]["handled_by"] == "junior" and by_id["b_ok"]["judge"] == "RANKED"
    assert by_id["q_todo"]["handled_by"] == "frontier" and by_id["q_todo"]["reason"] == "gwaya_rejected"
    assert by_id["l_esc"]["handled_by"] == "frontier" and by_id["l_esc"]["judge"] == "ABSTAIN_UNCALIBRATED"
    assert rep["wrapper_rejections_count"] == 1
    assert rep["interlock_mode"] == "STAGE0_SAFE_INTERLOCK"
    assert rep["judge_calibrations"]["lean4"] is None
    assert rep["judge_calibrations"]["quantum"]["threshold"] == AMENDMENT4_DEFAULT_CALIBRATIONS["quantum"].threshold
    assert len(rep["receipt_sha256"]) == 64

    # Abort on lease failure stops later batches
    bad_lease = Gwaya2JepaX2FirstLoop(
        backend=_MockBackend(lease_ok=False),
        repo_root=REPO_ROOT,
        batch_size=2,
        calibrations={"quantum": JudgeCalibration(-3.0, 0.8, 0.82, 126, 16, 28, "h")},
    )
    rep_abort = bad_lease.run_first_loop(tasks, hidden_verdict_fn=lambda _tid: True)
    assert rep_abort["metrics"]["decision_amendment4"] == "ABORTED"
    assert rep_abort["batches"][1]["stopped"] == "prior_batch_aborted"


def test_audit_cli_and_security_hygiene(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("_test_first_loop_audit_cli", REPO_ROOT / "scripts" / "run_gwaya2_jepax2_first_loop_audit.py")
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    out_path = tmp_path / "first_loop_audit.json"
    rc = cli.main(["--receipt", str(out_path)])
    assert rc == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["all_invariants_passed"] is True
    assert data["invariants"]["stage0_fail_closed_locked"] is True
    assert data["invariants"]["hostile_todo_stub_blocked_before_judge"] is True
    assert data["invariants"]["lean4_uncalibrated_escalates_fail_closed"] is True
    assert data["invariants"]["vram_floor_4300mib_preserved"] is True

    # ZeroStubAudit + PRSecurityScanner hygiene
    zspec = importlib.util.spec_from_file_location("_test_zsa_fl", REPO_ROOT / "third_party" / "gwaya" / "ast_audit.py")
    assert zspec is not None and zspec.loader is not None
    zsa = importlib.util.module_from_spec(zspec)
    sys.modules[zspec.name] = zsa
    zspec.loader.exec_module(zsa)
    scanner = PRSecurityScanner()
    for rel in ("src/hivemind/jepa/gwaya2_jepax2_first_loop.py", "scripts/run_gwaya2_jepax2_first_loop_audit.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert zsa.ZeroStubAudit().audit_python_code(txt).is_clean
        assert scanner.scan_python_ast_security(rel, txt) == []
