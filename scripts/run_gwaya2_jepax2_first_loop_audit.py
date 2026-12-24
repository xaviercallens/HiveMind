#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only integration audit for GWAYA v2 + JEPA-X^2 DPO v4 + First Junior Loop.

Zero GPU, zero Ollama, zero network calls:
  1. Verifies all committed Dec 21-24 receipts (GWAYA v3b MET, DPO v4 Quantum & Bio MET,
     Lean 4 Part B MET, E17 X3-2 NOT_MET, E7b-2 NOT_MET, GWAYA v3 NOT_MET).
  2. Proves Stage-0 fail-closed interlock (`STAGE0_SAFE_INTERLOCK`) stays locked.
  3. Proves GWAYA v2 comment-marker wrapper blocks `# TODO` stubs before they can ever
     be marked VERIFIED or reach the JEPA-X^2 DPO v4 judge.
  4. Exercises the full 80-request frozen first-test suite (40 quantum + 40 bio) plus
     2 Lean 4 fail-closed escalation probes on CPU via `Gwaya2JepaX2FirstLoop`.
  5. Writes a SHA-256 sealed audit receipt.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.gwaya2_jepax2_first_loop import (  # noqa: E402
    FIRST_LOOP_INTEGRATION_SCHEMA,
    Gwaya2JepaX2FirstLoop,
    load_dec2026_stabilization_ledger,
)


def _load_first_test_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_audit_junior_first_test",
        ROOT / "scripts" / "junior_companion_first_test.py",
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load scripts/junior_companion_first_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _AuditExtendedDryBackend:
    """Extends DryBackend with a Lean-4 advisory-only probe and a hostile TODO-stub probe."""

    def __init__(self, inner: Any, extra_tasks: list[dict[str, Any]]) -> None:
        self._inner = inner
        self._extra = {t["task_id"]: t for t in extra_tasks}
        self._extra_domains = {t["prompt"]: t["domain"] for t in extra_tasks}
        self.scored_ids: list[str] = []

    def free_mib(self) -> int | None:
        return self._inner.free_mib()

    def lease_acquire(self, holder: Any) -> bool:
        return self._inner.lease_acquire(holder)

    def lease_release(self) -> None:
        self._inner.lease_release()

    def ollama_resident(self) -> list[str]:
        return self._inner.ollama_resident()

    def ollama_load(self, model: str) -> None:
        self._inner.ollama_load(model)

    def ollama_unload(self, model: str) -> None:
        self._inner.ollama_unload(model)

    def judge_load(self) -> None:
        self._inner.judge_load()

    def judge_unload(self) -> None:
        self._inner.judge_unload()

    def judge_score(self, prompt: str, code: str, domain: str | None = None) -> float:
        self.scored_ids.append(f"{domain}:{prompt[:24]}")
        if domain == "quantum":
            return -2.5  # above p080 threshold -3.058
        if domain == "bio":
            return -4.8  # above p070 threshold -5.620
        return -1.0

    def route(self, prompt: str) -> str:
        if prompt in self._extra_domains:
            return self._extra_domains[prompt]
        return self._inner.route(prompt)

    def frontier_solve(self, task: Any, reason: str) -> Any:
        return self._inner.frontier_solve(task, reason)

    def generate(self, model: str, task: Any) -> list[str]:
        tid = task["task_id"]
        if tid in self._extra:
            return [self._extra[tid]["candidate_code"]]
        return self._inner.generate(model, task)

    def gwaya_verify(self, task: Any, code: str) -> str:
        tid = task["task_id"]
        if tid in self._extra:
            return "VERIFIED"
        return self._inner.gwaya_verify(task, code)


def run_audit(receipt_path: Path) -> dict[str, Any]:
    ft = _load_first_test_module()
    req = ft.load_requests()
    frozen_tasks: list[dict[str, Any]] = list(req["tasks"])

    extra_tasks: list[dict[str, Any]] = [
        {
            "task_id": "probe_hostile_todo_stub",
            "domain": "quantum",
            "language": "python",
            "prompt": "Probe hostile TODO stub that must be blocked by GWAYA v2 wrapper.",
            "candidate_code": "def f(x):\n    # TODO: finish\n    return 0\n",
        },
        {
            "task_id": "probe_lean4_uncalibrated_escalates",
            "domain": "lean4",
            "language": "lean4",
            "prompt": "Prove Nat.add_comm using omega in Lean 4.",
            "candidate_code": "theorem t_add (a b : Nat) : a + b = b + a := by omega\n",
        },
    ]

    dry = ft.DryBackend(frozen_tasks)
    backend = _AuditExtendedDryBackend(dry, extra_tasks)
    orch = Gwaya2JepaX2FirstLoop(backend=backend, repo_root=ROOT)

    all_tasks = frozen_tasks + extra_tasks

    def _hidden(tid: str) -> bool | None:
        if tid == "probe_hostile_todo_stub":
            return False
        if tid == "probe_lean4_uncalibrated_escalates":
            return True
        return dry.hid.get(tid)

    def _split(task: Any) -> dict[str, Any]:
        if task["task_id"] in dry.tasks:
            return dry.assert_split(task)
        return {"visible": False, "hidden": [False]}

    loop_report = orch.run_first_loop(all_tasks, hidden_verdict_fn=_hidden, per_assert_split_fn=_split)
    outcomes_by_id = {o["task_id"]: o for o in loop_report["outcomes"]}

    hostile_blocked = (
        outcomes_by_id["probe_hostile_todo_stub"]["handled_by"] == "frontier"
        and outcomes_by_id["probe_hostile_todo_stub"]["reason"] == "gwaya_rejected"
        and loop_report["wrapper_rejections_count"] >= 1
    )
    lean4_escalated = (
        outcomes_by_id["probe_lean4_uncalibrated_escalates"]["handled_by"] == "frontier"
        and outcomes_by_id["probe_lean4_uncalibrated_escalates"]["judge"] == "ABSTAIN_UNCALIBRATED"
    )
    stage0_locked = (
        loop_report["interlock_mode"] == "STAGE0_SAFE_INTERLOCK"
        and loop_report["full_convergence_unlocked"] is False
    )
    vram_floor_ok = (loop_report["min_free_mib_seen"] or 0) >= 4300
    ledger = load_dec2026_stabilization_ledger(ROOT)

    all_ok = all([hostile_blocked, lean4_escalated, stage0_locked, vram_floor_ok, ledger["specialist_registry_count"] == 11])

    payload: dict[str, Any] = {
        "schema": f"{FIRST_LOOP_INTEGRATION_SCHEMA}.cpu_audit",
        "recorded_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "mode": "cpu_dry_run_only",
        "frozen_requests_count": len(frozen_tasks),
        "probes_count": len(extra_tasks),
        "all_invariants_passed": all_ok,
        "invariants": {
            "stage0_fail_closed_locked": stage0_locked,
            "hostile_todo_stub_blocked_before_judge": hostile_blocked,
            "lean4_uncalibrated_escalates_fail_closed": lean4_escalated,
            "vram_floor_4300mib_preserved": vram_floor_ok,
            "specialist_registry_count_11": ledger["specialist_registry_count"] == 11,
        },
        "dry_run_summary": {
            "n_total": loop_report["metrics"]["n_total"],
            "n_junior": loop_report["metrics"]["n_junior"],
            "n_escalated": loop_report["metrics"]["n_escalated"],
            "wrapper_rejections_count": loop_report["wrapper_rejections_count"],
            "min_free_mib_seen": loop_report["min_free_mib_seen"],
            "decision_amendment4": loop_report["metrics"]["decision_amendment4"],
            "decision_original_rule": loop_report["metrics"]["decision_original_rule"],
        },
        "stabilization_ledger": ledger,
        "loop_receipt_sha256": loop_report["receipt_sha256"],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(blob).hexdigest()

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--receipt",
        type=Path,
        default=ROOT / "artifacts" / "experiments" / "E_GWAYA2_JEPAX2_FIRST_LOOP_INTEGRATION_2026-12-24.json",
    )
    args = ap.parse_args(argv)
    res = run_audit(args.receipt)
    print(json.dumps({"all_invariants_passed": res["all_invariants_passed"], "invariants": res["invariants"], "receipt_sha256": res["receipt_sha256"]}, indent=2))
    return 0 if res["all_invariants_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
