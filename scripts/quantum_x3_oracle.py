#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""X3-0 oracle instrument for the QuantumLM composite (docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md, phase X3-0).

The 15 points that came from file-presence checks now come from the real Qiskit / Stim / QuTiP oracle:
the share of the model's Turn-1 samples that pass it (mean over tasks). Fail closed: without the three libraries
the oracle is `not_run`, the component and the composite are None, and nothing is counted as a pass or a fail.

CLI: `quantum_x3_oracle.py --out receipt.json` runs the positive and negative control of every bank task.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

_SCRIPTS = str(Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import quantumlm_oracle_verifier as qm  # noqa: E402

MIN_TASKS = 48
_PROBE = "import json, numpy, qiskit, stim, qutip; print(json.dumps({m.__name__: m.__version__ for m in (numpy, qiskit, stim, qutip)}))"
# Exit 3 = a harness assertion failed; anything else non-zero = the candidate or the harness crashed.
_RUNNER = """import sys, traceback
ns = {"__name__": "candidate"}
exec(compile(open(sys.argv[1], encoding="utf-8").read(), "candidate.py", "exec"), ns)
try:
    exec(compile(open(sys.argv[2], encoding="utf-8").read(), "harness.py", "exec"), ns)
except AssertionError:
    traceback.print_exc()
    sys.exit(3)
print(sys.argv[3], flush=True)
"""


class ToolchainNotRun(RuntimeError):
    """The Qiskit/Stim/QuTiP oracle cannot run here."""


def oracle_python() -> str:
    env = os.environ.get("JEPA_X_SCI_PYTHON")
    if env:
        return env
    return str(qm.SCI_VENV_PYTHON) if qm.SCI_VENV_PYTHON.is_file() else sys.executable


_PROBED: dict[str, dict[str, str]] = {}


def probe_toolchain(python_bin: str | None = None) -> dict[str, str]:
    """Versions of numpy/qiskit/stim/qutip in the oracle interpreter, or raise ToolchainNotRun."""
    py = python_bin or oracle_python()
    if py not in _PROBED:
        try:
            r = subprocess.run([py, "-I", "-c", _PROBE], capture_output=True, text=True, timeout=120.0)
            if r.returncode != 0:
                raise ToolchainNotRun(f"{py}: {(r.stderr or '').strip().splitlines()[-1:]}")
            _PROBED[py] = json.loads(r.stdout.strip().splitlines()[-1])
        except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as exc:
            raise ToolchainNotRun(f"{py}: {type(exc).__name__}: {exc}") from exc
    return _PROBED[py]


def verify_x3_task(task: Any, candidate_text: str, *, timeout_s: float = 30.0, python_bin: str | None = None) -> dict[str, Any]:
    """Run one candidate. Same result keys as `verify_quantum_task`; raises ToolchainNotRun instead of failing it.

    A candidate passes only if the runner printed a one-time marker after the harness, so `sys.exit(0)` in the
    candidate is not a pass.
    """
    py = python_bin or oracle_python()
    probe_toolchain(py)
    t0 = time.perf_counter()
    code = qm.extract_python_code(candidate_text, task.prompt)
    marker = "X3_OK_" + secrets.token_hex(12)

    def _out(stage: str, reward: float, stderr: str = "") -> dict[str, Any]:
        return {"task_id": task.task_id, "passed": stage == "quantum_oracle_passed", "dense_reward": reward,
                "stage": stage, "elapsed_s": round(time.perf_counter() - t0, 3), "stderr_tail": stderr[-220:]}

    with tempfile.TemporaryDirectory(prefix="jepa_x3_") as td:
        d = Path(td)
        (d / "candidate.py").write_text(code, encoding="utf-8")
        (d / "harness.py").write_text(task.test_harness, encoding="utf-8")
        (d / "runner.py").write_text(_RUNNER, encoding="utf-8")
        try:
            compile(code, "candidate.py", "exec")
        except (SyntaxError, ValueError):
            return _out("syntax_error", 0.0)
        try:
            r = subprocess.run([py, "-I", str(d / "runner.py"), str(d / "candidate.py"), str(d / "harness.py"), marker],
                               cwd=td, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return _out("timeout", 0.25)
    if r.returncode == 0 and marker in r.stdout:
        return _out("quantum_oracle_passed", 1.0)
    return _out("assertion_failed" if r.returncode == 3 else "quantum_check_failed", 0.35, r.stderr or "")


def sample_pass_rate(per_task: Sequence[dict[str, Any]], num_samples: int) -> float | None:
    """The 15-point component: mean over tasks of the share of Turn-1 samples that passed the oracle."""
    if not per_task or num_samples <= 0:
        return None
    return sum(min(p["turn1_n_passed"], num_samples) / num_samples for p in per_task) / len(per_task)


def x3_composite(t1: float, t2: float, sym_r5: float, oracle_rate: float | None) -> float | None:
    """40 T1 + 30 T2 + 15 SymR@5 + 15 oracle sample pass rate; None (not_run) when the oracle did not run."""
    if oracle_rate is None:
        return None
    import jepa_x_v2_autonomous_improvement_loop as loop

    return loop.compute_v2_composite_score(oracle_passk_turn1=t1, oracle_passk_turn2_repair=t2, sym_r5=sym_r5,
                                           local_project_pass_rate=oracle_rate)


def _max_train_similarity(tasks: Sequence[Any]) -> dict[str, Any]:
    """Highest difflib similarity between a bank reference and any quantum training solution we know of."""
    from mine_local_projects_jepa_x_corpus import generate_parametric_quantum_pairs

    def _norm(code: str) -> str:
        return "\n".join(ln.strip() for ln in code.splitlines()
                         if ln.strip() and not ln.lstrip().startswith(("import ", "from ", "def ")))

    train = [(t.task_id, _norm(t.reference_code)) for t in qm.QUANTUM_BENCHMARK_TASKS if t.split == "train"]
    train += [(p["source"], _norm(p["view_b"])) for p in generate_parametric_quantum_pairs()]
    scored = []
    for t in tasks:
        ref = _norm(t.reference_code)
        ratio, src = max((difflib.SequenceMatcher(None, ref, body, autojunk=False).ratio(), name) for name, body in train)
        scored.append((round(ratio, 3), t.task_id, src))
    scored.sort(reverse=True)
    return {"n_train_solutions": len(train), "max": scored[0][0], "ids_at_or_above_0_8": [i for r, i, _ in scored if r >= 0.8],
            "top5": [{"ratio": r, "task_id": i, "train_source": s} for r, i, s in scored[:5]]}


def audit_bank(tasks: Sequence[Any], *, python_bin: str | None = None, workers: int = 2) -> dict[str, Any]:
    """Positive and negative control of every task. `status` is pass, fail or not_run."""
    base: dict[str, Any] = {"n_tasks": len(tasks), "min_tasks": MIN_TASKS}
    try:
        versions = probe_toolchain(python_bin)
    except ToolchainNotRun as exc:
        return {**base, "status": "not_run", "reason": str(exc), "tasks": []}
    from concurrent.futures import ThreadPoolExecutor

    def _one(t: Any) -> dict[str, Any]:
        good = verify_x3_task(t, t.reference_code, python_bin=python_bin)
        bad = verify_x3_task(t, t.wrong_code, python_bin=python_bin)
        # A negative control counts only when it reaches the harness and fails an assertion there.
        ok = good["passed"] and bad["stage"] == "assertion_failed"
        return {"task_id": t.task_id, "positive": good["stage"], "negative": bad["stage"], "status": "pass" if ok else "fail",
                **({} if ok else {"positive_stderr": good["stderr_tail"], "negative_stderr": bad["stderr_tail"]})}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_one, tasks))
    ids_unique = len({t.task_id for t in tasks}) == len(tasks)
    good = ids_unique and len(tasks) >= MIN_TASKS and all(r["status"] == "pass" for r in rows)
    return {**base, "status": "pass" if good else "fail", "toolchain": versions, "tasks": rows,
            "positives_passed": sum(r["positive"] == "quantum_oracle_passed" for r in rows),
            "negatives_failed_on_assertion": sum(r["negative"] == "assertion_failed" for r in rows)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    from quantum_x3_task_bank import QUANTUM_X3_TASKS

    audit = audit_bank(QUANTUM_X3_TASKS)
    receipt = {
        "schema": "hivemind.jepa_x3.x3_0.v1",
        "experiment_id": "E-JEPAX3-X3-0",
        "preregistration": "docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md",
        "instrument_audit": audit,
        "train_similarity": _max_train_similarity(QUANTUM_X3_TASKS),
        "composite_definition": "40*T1 + 30*T2 + 15*SymR@5 + 15*oracle_sample_pass_rate (Turn-1 samples, mean over tasks)",
        "interpretation": "The pre-registration does not define the replacement of the 15 points; this definition was "
                          "chosen before any model was scored on the bank. N >= 48 is read as held-out test tasks.",
        "baseline_5_seed": {"status": "not_run", "reason": "needs Qwen2.5-Coder-7B 4-bit generation on a CUDA GPU; "
                            "X3-0 was run CPU-only", "composite_mean": None},
        "verdict": "NOT_RUN",
    }
    args.out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: audit.get(k) for k in ("status", "n_tasks", "positives_passed", "negatives_failed_on_assertion")}))
    for r in audit["tasks"]:
        if r["status"] != "pass":
            print(json.dumps(r))
    print(json.dumps(receipt["train_similarity"]))
    return 0 if audit["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
