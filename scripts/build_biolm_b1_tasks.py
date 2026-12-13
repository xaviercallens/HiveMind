#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Amendment B1: build BioLM tasks from the owner's repositories by the pre-registered rule, mechanically.

Rule (docs/E_JEPAX_BIO_QUANTUM_RESCORE_PREREGISTRATION.md, amendment B1):
  eligible = top-level pure function (stdlib/math/numpy only, no I/O, no unseeded randomness), body <= 60 lines,
  called by an existing pytest test of the same repository. One task per function: prompt = signature + first
  docstring paragraph; reference = the function (plus the allowed imports it uses); wrong = trivial stub;
  harness = asserts derived from the literal calls its repo tests make, expected values computed by the reference.
  Dropped: no docstring, no literal test call, reference failing its own harness, prompt or reference similarity
  >= 0.85 to any of the 8 historical test tasks. Sorted by path::function, capped at 48, split by
  sha256(task_id) % 4: 0 = validation, 1 = extended test (report only), 2-3 = train.
Repositories are read as data; their code is only executed to compute expected outputs of the selected functions.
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

ALLOWED_ROOTS = set(sys.stdlib_module_names) | {"numpy"}
BANNED_NAMES = {"open", "eval", "exec", "compile", "input", "__import__", "breakpoint"}
BANNED_ROOTS = {"os", "subprocess", "socket", "urllib", "requests", "shutil", "pathlib", "torch", "glob", "http",
                "multiprocessing", "threading", "ctypes", "sqlite3", "pickle", "tempfile", "io", "sys"}
SKIP_DIRS = {"tests", "test", "archive", ".git", ".claude", "venv", ".venv", "node_modules", "__pycache__", "build", "dist"}
MAX_BODY_LINES, DEDUP_THRESHOLD, CAP = 60, 0.85, 48


def norm(code: str) -> str:
    code = re.sub(r"#.*", "", code or "")
    code = re.sub(r'"""[\s\S]*?"""', "", code)
    return re.sub(r"\s+", " ", code).strip()


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def module_aliases(tree: ast.Module) -> dict[str, str]:
    """alias -> root module, for top-level imports."""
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
                lines.append(ast.get_source_segment(src, node))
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
    if any(isinstance(n, ast.Attribute) and n.attr == "random" for n in ast.walk(fn)) and not ({"seed", "rng"} & params):
        return False, "unseeded random", set()
    other = (used & module_names) - {fn.name}
    if other:
        return False, f"depends on module names {sorted(other)[:3]}", set()
    return True, "ok", used


def literal_calls(test_files: list[Path], fname: str) -> list[tuple[list, dict]]:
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


def build_harness(fname: str, cases: list[dict]) -> str:
    lines = [HARNESS_HEAD]
    for c in cases:
        try:
            import numpy as _np  # noqa: F401
        except ImportError:
            pass
        lines.append(f"assert _close({fname}(*{c['args']!r}, **{c['kw']!r}), {c['expected']!r})\n")
    return "".join(lines)


def run_py(py: str, src: str, argv: list[str], timeout: float = 20.0) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory(prefix="b1_") as td:
        p = Path(td) / "t.py"
        p.write_text(src, encoding="utf-8")
        return subprocess.run([py, "-I", str(p), *argv], capture_output=True, text=True, timeout=timeout, cwd=td)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", action="append", required=True, help="NAME=PATH (read as data)")
    ap.add_argument("--python", required=True, help="interpreter of the scientific venv (the oracle's)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import biolm_oracle_verifier as bio_v

    tests = [t for t in bio_v.BIO_BENCHMARK_TASKS if t.split == "test"]
    log: list[dict] = []
    candidates: list[dict] = []
    repo_meta = {}
    for spec in args.repo:
        name, path = spec.split("=", 1)
        root = Path(path)
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        repo_meta[name] = sha
        test_files = sorted(p for p in root.rglob("test_*.py") if ".git" not in p.parts and ".claude" not in p.parts)
        src_files = sorted(p for p in root.rglob("*.py")
                           if not (set(p.relative_to(root).parts) & SKIP_DIRS) and not p.name.startswith("test_"))
        for sf in src_files:
            src = sf.read_text(encoding="utf-8", errors="replace")
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            aliases = module_aliases(tree)
            module_names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            module_names |= {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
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
                ref = "\n".join(imports + [ast.get_source_segment(src, fn)]) + "\n"
                candidates.append({"id": rel, "fname": fn.name, "reference": ref, "calls": calls,
                                   "doc": ast.get_docstring(fn).split("\n\n")[0].strip(),
                                   "sig": src.splitlines()[fn.lineno - 1].strip().rstrip(":")})

    tasks = []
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
        tid = "b1_" + re.sub(r"[^a-z0-9]+", "_", c["id"].lower()).strip("_")[:80]
        h = int(hashlib.sha256(tid.encode()).hexdigest(), 16) % 4
        split = {0: "validation", 1: "test_ext"}.get(h, "train")
        params = c["sig"][c["sig"].find("("):]
        tasks.append({"task_id": tid, "split": split, "category": "owner_repo", "title": c["id"],
                      "prompt": prompt, "reference_code": c["reference"],
                      "wrong_code": f"def {c['fname']}{params}:\n    return None\n", "test_harness": harness,
                      "max_similarity_to_historical_tests": round(dup, 3), "n_cases": len(cases)})
        if len(tasks) >= CAP:
            break

    payload = {"schema": "hivemind.jepa_x.biolm_b1_tasks.v1", "rule": "amendment B1", "repos": repo_meta,
               "counts": {s: sum(1 for t in tasks if t["split"] == s) for s in ("train", "validation", "test_ext")},
               "tasks": tasks, "dropped": log}
    blob = json.dumps(tasks, sort_keys=True).encode()
    payload["tasks_sha256"] = hashlib.sha256(blob).hexdigest()
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps({"tasks": len(tasks), "counts": payload["counts"], "dropped": len(log),
                      "tasks_sha256": payload["tasks_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
