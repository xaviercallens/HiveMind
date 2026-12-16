#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Amendment B2 (docs/E_JEPAX_BIO_QUANTUM_RESCORE_PREREGISTRATION.md): build BioLM tasks with >=12 validation gate.

Addresses Amendment B1's failure mode (3 validation tasks -> validation overfitting 48->96 while historical test dropped
85.48->78.30). Mechanically extracts pure scientific Python functions (stdlib/math/numpy/scipy/Bio/gudhi; zero file,
network, or GPU I/O; seeded randomness only; <= 80 lines; called by an existing pytest test of the same repo), drops
any candidate with normalized difflib similarity >= 0.85 to any of the 8 historical BioLM test tasks, splits
deterministically via `int(sha256(task_id), 16) % 5` (0=validation, 1=test_ext, 2..4=train), and enforces the hard
Amendment B2 pre-flight gate (`len(validation) >= 12` AND `len(test_ext) >= 8`).
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

ALLOWED_ROOTS = set(sys.stdlib_module_names) | {"numpy", "scipy", "Bio", "gudhi"}
BANNED_NAMES = {"open", "eval", "exec", "compile", "input", "__import__", "breakpoint"}
BANNED_ROOTS = {
    "os",
    "subprocess",
    "socket",
    "urllib",
    "requests",
    "shutil",
    "pathlib",
    "torch",
    "glob",
    "http",
    "multiprocessing",
    "threading",
    "ctypes",
    "sqlite3",
    "pickle",
    "tempfile",
    "io",
    "sys",
}
SKIP_DIRS = {
    "tests",
    "test",
    "archive",
    ".git",
    ".claude",
    "venv",
    ".venv",
    "node_modules",
    "__pycache__",
    "build",
    "dist",
}
MAX_BODY_LINES = 80
DEDUP_THRESHOLD = 0.85
CAP = 120
MIN_VAL_TASKS_B2 = 12
MIN_EXT_TASKS_B2 = 8


def norm(code: str) -> str:
    code = re.sub(r"#.*", "", code or "")
    code = re.sub(r'"""[\s\S]*?"""', "", code)
    return re.sub(r"\s+", " ", code).strip()


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def module_aliases(tree: ast.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                out[(a.asname or a.name).split(".")[0]] = a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for a in node.names:
                out[a.asname or a.name] = node.module.split(".")[0]
    return out


def import_lines(tree: ast.Module, src: str, used: set[str]) -> list[str]:
    lines = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.asname or a.name.split(".")[0] for a in node.names]
            if any(n in used for n in names):
                seg = ast.get_source_segment(src, node)
                if seg:
                    lines.append(seg)
    return lines


def eligible(fn: ast.FunctionDef, aliases: dict[str, str], module_names: set[str]) -> tuple[bool, str, set[str]]:
    if fn.name.startswith("_"):
        return False, "private", set()
    if (fn.end_lineno or fn.lineno) - fn.lineno + 1 > MAX_BODY_LINES:
        return False, "too long", set()
    if not ast.get_docstring(fn):
        return False, "no docstring", set()
    params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    used: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Name):
            if node.id in BANNED_NAMES:
                return False, f"uses {node.id}", set()
            used.add(node.id)
        if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal)):
            return False, "generator/global", set()
    for name in used:
        root = aliases.get(name)
        if root is not None:
            if root in BANNED_ROOTS or root not in ALLOWED_ROOTS:
                return False, f"imports {root}", set()
            if root == "random" and not ({"seed", "rng"} & params):
                return False, "unseeded random", set()
    if any(isinstance(n, ast.Attribute) and n.attr == "random" for n in ast.walk(fn)) and not (
        {"seed", "rng"} & params
    ):
        return False, "unseeded random", set()
    other = (used & module_names) - {fn.name}
    if other:
        return False, f"depends on module names {sorted(other)[:3]}", set()
    return True, "ok", used


def literal_calls(test_files: list[Path], fname: str) -> list[tuple[list[Any], dict[str, Any]]]:
    calls = []
    for tf in test_files:
        try:
            tree = ast.parse(tf.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
                if name != fname:
                    continue
                try:
                    args = [ast.literal_eval(a) for a in node.args]
                    kw = {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg}
                except (ValueError, SyntaxError, TypeError):
                    continue
                if len(kw) != len([k for k in node.keywords]):
                    continue
                calls.append((args, kw))
    uniq, seen = [], set()
    for a, k in calls:
        key = repr((a, sorted(k.items())))
        if key not in seen:
            seen.add(key)
            uniq.append((a, k))
    return uniq[:6]


def assign_b2_split(task_id: str) -> str:
    """Pre-registered Amendment B2 deterministic split: sha256(task_id) % 5 -> 0:val, 1:test_ext, 2..4:train."""
    bucket = int(hashlib.sha256(task_id.encode("utf-8")).hexdigest(), 16) % 5
    if bucket == 0:
        return "validation"
    if bucket == 1:
        return "test_ext"
    return "train"


RUNNER = r'''
import json, math, sys
{reference}
calls = json.loads(sys.argv[1])
out = []
for args, kw in calls:
    try:
        r = {fname}(*args, **kw)
        try:
            import numpy as _np
            if isinstance(r, _np.generic):
                r = r.item()
            elif isinstance(r, _np.ndarray):
                r = r.tolist()
        except ImportError:
            pass
        json.dumps(r)
        out.append({{"args": args, "kw": kw, "expected": r}})
    except Exception as e:
        out.append({{"args": args, "kw": kw, "error": type(e).__name__}})
print(json.dumps(out))
'''

HARNESS_HEAD = (
    "import math as _m\n"
    "def _close(a, b):\n"
    "    if isinstance(b, float) or isinstance(a, float):\n"
    "        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and _m.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)\n"
    "    if isinstance(b, (list, tuple)):\n"
    "        a = list(a) if isinstance(a, (list, tuple)) else a\n"
    "        return isinstance(a, list) and len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))\n"
    "    if isinstance(b, dict):\n"
    "        return isinstance(a, dict) and set(a) == set(b) and all(_close(a[k], b[k]) for k in b)\n"
    "    return a == b\n"
)


def build_harness(fname: str, cases: list[dict[str, Any]]) -> str:
    lines = [HARNESS_HEAD]
    for c in cases:
        lines.append(f"assert _close({fname}(*{c['args']!r}, **{c['kw']!r}), {c['expected']!r})\n")
    return "".join(lines)


def run_py(py: str, src: str, argv: list[str], timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory(prefix="b2_") as td:
        p = Path(td) / "t.py"
        p.write_text(src, encoding="utf-8")
        return subprocess.run([py, "-I", str(p), *argv], capture_output=True, text=True, timeout=timeout, cwd=td)


def validate_b2_payload(
    payload: dict[str, Any],
    *,
    min_val_tasks: int = MIN_VAL_TASKS_B2,
    min_ext_tasks: int = MIN_EXT_TASKS_B2,
) -> dict[str, Any]:
    """Fail-closed Amendment B2 payload validator (refuses < 12 val tasks or < 8 extended test tasks)."""
    if min_val_tasks < MIN_VAL_TASKS_B2:
        raise ValueError(
            f"Amendment B2 forbids min_val_tasks < {MIN_VAL_TASKS_B2} (got {min_val_tasks})"
        )
    if min_ext_tasks < MIN_EXT_TASKS_B2:
        raise ValueError(
            f"Amendment B2 forbids min_ext_tasks < {MIN_EXT_TASKS_B2} (got {min_ext_tasks})"
        )
    tasks = payload.get("tasks") or []
    if not isinstance(tasks, list):
        raise ValueError("Invalid B2 payload: 'tasks' must be a list")

    val_tasks = [t for t in tasks if t.get("split") == "validation"]
    ext_tasks = [t for t in tasks if t.get("split") == "test_ext"]
    train_tasks = [t for t in tasks if t.get("split") == "train"]
    bad_splits = [t.get("task_id") for t in tasks if t.get("split") not in ("train", "validation", "test_ext")]
    if bad_splits:
        raise ValueError(f"Unexpected split values in B2 payload: {bad_splits[:5]}")

    too_similar = [
        t.get("task_id")
        for t in tasks
        if float(t.get("max_similarity_to_historical_tests", 0.0)) >= DEDUP_THRESHOLD
    ]
    if too_similar:
        raise ValueError(f"Dedup gate violated (>= {DEDUP_THRESHOLD}): {too_similar[:5]}")

    expected_sha = hashlib.sha256(json.dumps(tasks, sort_keys=True).encode("utf-8")).hexdigest()
    recorded_sha = str(payload.get("tasks_sha256") or "")
    if recorded_sha and recorded_sha != expected_sha:
        raise ValueError(f"tasks_sha256 mismatch: recorded={recorded_sha} computed={expected_sha}")

    if len(val_tasks) < min_val_tasks:
        raise ValueError(
            f"Amendment B2 pre-flight gate refused: len(validation)={len(val_tasks)} < required {min_val_tasks}"
        )
    if len(ext_tasks) < min_ext_tasks:
        raise ValueError(
            f"Amendment B2 pre-flight gate refused: len(test_ext)={len(ext_tasks)} < required {min_ext_tasks}"
        )
    return {
        "gate_passed": True,
        "train": len(train_tasks),
        "validation": len(val_tasks),
        "test_ext": len(ext_tasks),
        "tasks_sha256": expected_sha,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", action="append", required=True, help="NAME=PATH (read as data)")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter of the scientific venv")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-val-tasks", type=int, default=MIN_VAL_TASKS_B2)
    ap.add_argument("--min-ext-tasks", type=int, default=MIN_EXT_TASKS_B2)
    ap.add_argument("--allow-under-gate", action="store_true", help="Write diagnostic JSON even if B2 count gate fails")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import biolm_oracle_verifier as bio_v

    tests = [t for t in bio_v.BIO_BENCHMARK_TASKS if t.split == "test"]
    log: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    repo_meta: dict[str, str] = {}

    for spec in args.repo:
        name, path = spec.split("=", 1)
        root = Path(path)
        sha = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        repo_meta[name] = sha or "untracked"
        test_files = sorted(
            p for p in root.rglob("test_*.py") if ".git" not in p.parts and ".claude" not in p.parts
        )
        src_files = sorted(
            p
            for p in root.rglob("*.py")
            if not (set(p.relative_to(root).parts) & SKIP_DIRS) and not p.name.startswith("test_")
        )
        for sf in src_files:
            src = sf.read_text(encoding="utf-8", errors="replace")
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            aliases = module_aliases(tree)
            module_names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            module_names |= {
                t.id
                for n in tree.body
                if isinstance(n, ast.Assign)
                for t in n.targets
                if isinstance(t, ast.Name)
            }
            for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
                rel = f"{name}:{sf.relative_to(root)}::{fn.name}"
                ok, why, used = eligible(fn, aliases, module_names)
                if not ok:
                    log.append({"function": rel, "dropped": why})
                    continue
                calls = literal_calls(test_files, fn.name)
                if not calls:
                    log.append({"function": rel, "dropped": "no literal test call"})
                    continue
                imports = import_lines(tree, src, used)
                fn_src = ast.get_source_segment(src, fn) or ""
                ref = "\n".join(imports + [fn_src]) + "\n"
                doc = (ast.get_docstring(fn) or "").split("\n\n")[0].strip()
                sig = src.splitlines()[fn.lineno - 1].strip().rstrip(":")
                candidates.append(
                    {"id": rel, "fname": fn.name, "reference": ref, "calls": calls, "doc": doc, "sig": sig}
                )

    tasks: list[dict[str, Any]] = []
    for c in sorted(candidates, key=lambda d: d["id"]):
        res = run_py(args.python, RUNNER.format(reference=c["reference"], fname=c["fname"]), [json.dumps(c["calls"])])
        if res.returncode != 0:
            log.append({"function": c["id"], "dropped": "reference does not run", "stderr": res.stderr[-160:]})
            continue
        cases = [x for x in json.loads(res.stdout.strip().splitlines()[-1]) if "expected" in x]
        if not cases:
            log.append({"function": c["id"], "dropped": "no test call ran"})
            continue
        harness = build_harness(c["fname"], cases)
        chk = run_py(args.python, c["reference"] + "\n" + harness, [])
        if chk.returncode != 0:
            log.append({"function": c["id"], "dropped": "reference fails its own harness"})
            continue
        prompt = f"Write `{c['sig'][4:]}`. {c['doc']}\n```python\n{c['sig']}:\n"
        dup = max([sim(prompt, t.prompt) for t in tests] + [sim(c["reference"], t.reference_code) for t in tests])
        if dup >= DEDUP_THRESHOLD:
            log.append({"function": c["id"], "dropped": f"similar to a historical test task ({dup:.2f})"})
            continue
        tid = "b2_" + re.sub(r"[^a-z0-9]+", "_", c["id"].lower()).strip("_")[:80]
        split = assign_b2_split(tid)
        params = c["sig"][c["sig"].find("(") :]
        tasks.append(
            {
                "task_id": tid,
                "split": split,
                "category": "owner_repo_b2",
                "title": c["id"],
                "prompt": prompt,
                "reference_code": c["reference"],
                "wrong_code": f"def {c['fname']}{params}:\n    return None\n",
                "test_harness": harness,
                "max_similarity_to_historical_tests": round(dup, 3),
                "n_cases": len(cases),
            }
        )
        if len(tasks) >= CAP:
            break

    counts = {s: sum(1 for t in tasks if t["split"] == s) for s in ("train", "validation", "test_ext")}
    tasks_sha = hashlib.sha256(json.dumps(tasks, sort_keys=True).encode("utf-8")).hexdigest()
    payload: dict[str, Any] = {
        "schema": "hivemind.jepa_x.biolm_b2_tasks.v1",
        "rule": "amendment B2 (>=12 validation, >=8 extended test, sha256 % 5)",
        "repos": repo_meta,
        "counts": counts,
        "min_val_tasks_required": args.min_val_tasks,
        "min_ext_tasks_required": args.min_ext_tasks,
        "b2_gate_passed": counts["validation"] >= args.min_val_tasks and counts["test_ext"] >= args.min_ext_tasks,
        "tasks_sha256": tasks_sha,
        "tasks": tasks,
        "dropped": log,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "tasks": len(tasks),
                "counts": counts,
                "b2_gate_passed": payload["b2_gate_passed"],
                "dropped": len(log),
                "tasks_sha256": tasks_sha,
            }
        )
    )
    if not payload["b2_gate_passed"] and not args.allow_under_gate:
        print(
            f"ERROR: Amendment B2 gate NOT met (validation={counts['validation']} < {args.min_val_tasks} "
            f"or test_ext={counts['test_ext']} < {args.min_ext_tasks}). Add more public bio repos before training.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
