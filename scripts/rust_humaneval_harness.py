#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Rust part-A harness for MultiPL-E ``humaneval-rs`` (CPU; pre-registration §3.1, §3.2, §3.5, P-R2 / P-R3).

- Frozen split (copies GWAYA v3 §3): the first ``assert`` of ``main`` is the visible test, the remaining asserts are
  hidden; tasks with < 2 asserts are excluded; order by name, then ``random.Random(20261223).shuffle``.
- Programs: ``prompt + body + "}"`` followed by either the visible ``main`` (``let candidate = f;`` + first assert) or
  the full MultiPL-E ``main`` (hidden verdict).
- ``--check``: build both programs with cargo (edition 2021, release) for a body (default the ``todo!()`` control),
  run them with a time limit, and record compile / run outcomes. Expected for ``todo!()``: both compile, both fail.

No model, no GPU, no network (``cargo build --offline``). Outputs:
  ``--split-out`` (default ``artifacts/experiments/E_LEAN_RUST_RUST_A_SPLIT_2026-12-23.json``) and ``--check-out``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MULTIPL_E = Path.home() / ".cache/huggingface/hub/datasets--nuprl--MultiPL-E/snapshots"
DEFAULT_SPLIT_OUT = REPO_ROOT / "artifacts" / "experiments" / "E_LEAN_RUST_RUST_A_SPLIT_2026-12-23.json"
DEFAULT_WORK = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/rust_humaneval_harness_work")
SCHEMA = "hivemind.lean_rust_extension.rust_a_split/1"
ORDER_SEED = 20261223
TODO_BODY = "    todo!()\n"


def parquet_path(root: Path = MULTIPL_E, subset: str = "humaneval-rs") -> Path:
    found = sorted(root.glob(f"*/{subset}/test-*.parquet"))
    if len(found) != 1:
        raise SystemExit(f"expected one {subset} parquet under {root}, found {len(found)}")
    return found[0]


def split_statements(body: str) -> list[str]:
    """Top-level ``;``-terminated statements of a block body; string-, char- and bracket-aware."""
    out: list[str] = []
    depth = 0
    cur: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == '"':
            j = i + 1
            while j < n and body[j] != '"':
                j += 2 if body[j] == "\\" else 1
            cur.append(body[i:j + 1])
            i = j + 1
            continue
        if ch == "'" and i + 2 < n and (body[i + 2] == "'" or (body[i + 1] == "\\" and "'" in body[i + 2:i + 5])):
            j = body.index("'", i + 2) if body[i + 1] == "\\" else i + 2
            cur.append(body[i:j + 1])
            i = j + 1
            continue
        if ch == "/" and body[i:i + 2] == "//":
            j = body.find("\n", i)
            i = n if j < 0 else j
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        cur.append(ch)
        if ch == ";" and depth == 0:
            s = "".join(cur).strip()
            if s:
                out.append(s)
            cur = []
        i += 1
    rest = "".join(cur).strip()
    if rest:
        out.append(rest)
    return out


_MAIN_RE = re.compile(r"fn\s+main\s*\(\s*\)\s*\{")


def parse_tests(tests: str) -> dict[str, Any]:
    """Split a MultiPL-E Rust ``tests`` field (``}\\n\\nfn main() { ... }``) into its statements."""
    m = _MAIN_RE.search(tests)
    if not m:
        raise ValueError("no fn main")
    end = tests.rstrip().rfind("}")
    body = tests[m.end():end]
    stmts = split_statements(body)
    lets = [s for s in stmts if s.startswith("let candidate")]
    asserts = [s for s in stmts if s.startswith("assert")]
    other = [s for s in stmts if s not in lets and s not in asserts]
    entry = None
    if lets:
        mm = re.match(r"let\s+candidate\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*;", lets[0])
        entry = mm.group(1) if mm else None
    return {"lets": lets, "asserts": asserts, "other": other, "entry": entry}


def build_split(df) -> dict[str, Any]:
    tasks = []
    excluded = []
    for _, r in df.sort_values("name").iterrows():
        p = parse_tests(str(r["tests"]))
        if len(p["asserts"]) < 2:
            excluded.append({"name": r["name"], "asserts": len(p["asserts"])})
            continue
        if p["other"] or not p["entry"]:
            raise ValueError(f"{r['name']}: unexpected statements in main: {p['other'][:2]} entry={p['entry']}")
        visible = p["asserts"][0]
        tasks.append({
            "name": r["name"], "entry": p["entry"], "prompt": str(r["prompt"]),
            "visible_assert": visible,
            "visible_test_display": re.sub(r"\bcandidate\b", p["entry"], visible),
            "hidden_asserts": p["asserts"][1:],
            "visible_main": "fn main() {\n    " + "\n    ".join(p["lets"] + [visible]) + "\n}\n",
            "hidden_main_tests": str(r["tests"]),
        })
    random.Random(ORDER_SEED).shuffle(tasks)
    return {"tasks": tasks, "excluded": excluded}


def program(prompt: str, body: str, tail: str) -> str:
    """``tail`` is either ``"}\\n\\n" + visible_main`` or the MultiPL-E ``tests`` field (which starts with ``}``)."""
    return prompt + body + tail


def visible_program(task: dict[str, Any], body: str) -> str:
    return program(task["prompt"], body, "}\n\n" + task["visible_main"])


def hidden_program(task: dict[str, Any], body: str) -> str:
    return program(task["prompt"], body, task["hidden_main_tests"])


def cargo_check(task: dict[str, Any], body: str, work: Path, *, run_timeout_s: float = 10.0,
                build_timeout_s: float = 300.0) -> dict[str, Any]:
    """Build the visible and hidden programs as two bins of one crate; run each; return compile/run outcomes."""
    crate = work / "crate"
    if crate.exists():
        shutil.rmtree(crate)
    (crate / "src" / "bin").mkdir(parents=True)
    (crate / "Cargo.toml").write_text(
        '[package]\nname = "hm_rust_a"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\n\n'
        "[profile.release]\nopt-level = 2\n", encoding="utf-8")
    (crate / "src" / "bin" / "visible.rs").write_text(visible_program(task, body), encoding="utf-8")
    (crate / "src" / "bin" / "hidden.rs").write_text(hidden_program(task, body), encoding="utf-8")
    env = dict(os.environ, CARGO_TARGET_DIR=str(work / "target"), CARGO_TERM_COLOR="never")
    t0 = time.monotonic()
    t0_wall = time.time()
    cp = subprocess.run(["cargo", "build", "--offline", "--release", "-j", "1", "--quiet"], cwd=crate, env=env,
                        capture_output=True, text=True, timeout=build_timeout_s, check=False)
    fresh = all((work / "target" / "release" / w).is_file()
                and (work / "target" / "release" / w).stat().st_mtime >= t0_wall - 1 for w in ("visible", "hidden"))
    res: dict[str, Any] = {"name": task["name"], "compile_ok": cp.returncode == 0 and fresh,
                           "compile_s": round(time.monotonic() - t0, 2)}
    if cp.returncode != 0:
        res["compile_stderr"] = cp.stderr[-600:]
        return res
    warnings = len(re.findall(r"^warning", cp.stderr, re.MULTILINE))
    res["compile_warnings"] = warnings
    for which in ("visible", "hidden"):
        exe = work / "target" / "release" / which
        try:
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=run_timeout_s, check=False)
            res[f"{which}_exit"] = r.returncode
            res[f"{which}_pass"] = r.returncode == 0
            res[f"{which}_stderr_head"] = r.stderr.strip().splitlines()[0][:160] if r.stderr.strip() else ""
        except subprocess.TimeoutExpired:
            res[f"{which}_exit"] = None
            res[f"{which}_pass"] = False
            res[f"{which}_stderr_head"] = "timeout"
    return res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--split-out", type=Path, default=DEFAULT_SPLIT_OUT)
    ap.add_argument("--check", default="0", help="number of tasks to cargo-check (in frozen order), or 'all'")
    ap.add_argument("--body", default=TODO_BODY, help="function body to check (default: the todo!() control)")
    ap.add_argument("--body-file", type=Path, default=None, help="read the body from this file instead of --body")
    ap.add_argument("--task", action="append", default=[], help="check only these task names (repeatable)")
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--check-out", type=Path, default=None)
    args = ap.parse_args(argv)
    import pandas as pd

    pq = parquet_path()
    df = pd.read_parquet(pq)
    sp = build_split(df)
    tasks = sp["tasks"]
    doc = {"schema": SCHEMA, "source_parquet": str(pq), "source_sha256": hashlib.sha256(pq.read_bytes()).hexdigest(),
           "tasks_in_source": len(df), "tasks": len(tasks), "excluded": sp["excluded"],
           "hidden_asserts": sum(len(t["hidden_asserts"]) for t in tasks), "order_seed": ORDER_SEED,
           "rule": "visible = first assert of main (with `let candidate = f;`), hidden = the remaining asserts; "
                   "< 2 asserts excluded; order by name then random.Random(20261223).shuffle",
           "items": tasks}
    data = (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    args.split_out.parent.mkdir(parents=True, exist_ok=True)
    args.split_out.write_bytes(data)
    print(f"split: {len(tasks)} tasks, {doc['hidden_asserts']} hidden asserts, excluded {sp['excluded']}, "
          f"sha256 {hashlib.sha256(data).hexdigest()} -> {args.split_out}")
    if args.body_file:
        args.body = args.body_file.read_text(encoding="utf-8")
    chosen = [t for t in tasks if t["name"] in set(args.task)] if args.task else tasks
    n = len(chosen) if args.check == "all" else int(args.check)
    if n:
        args.work.mkdir(parents=True, exist_ok=True)
        results = []
        for t in chosen[:n]:
            r = cargo_check(t, args.body, args.work)
            results.append(r)
            print(json.dumps(r), flush=True)
        summary = {"checked": len(results), "compile_ok": sum(r["compile_ok"] for r in results),
                   "visible_pass": sum(bool(r.get("visible_pass")) for r in results),
                   "hidden_pass": sum(bool(r.get("hidden_pass")) for r in results),
                   "body": args.body, "split_sha256": hashlib.sha256(data).hexdigest(),
                   "cargo": subprocess.run(["cargo", "--version"], capture_output=True, text=True, check=False).stdout.strip(),
                   "median_compile_s": sorted(r["compile_s"] for r in results)[len(results) // 2]}
        print(json.dumps(summary))
        if args.check_out:
            args.check_out.write_text(json.dumps({"summary": summary, "results": results}, indent=1) + "\n",
                                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
