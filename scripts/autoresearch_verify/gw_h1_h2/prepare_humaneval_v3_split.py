#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Frozen HumanEval visible/hidden split for the GWAYA verifier confirmation v3 (CPU only, no model).

Pre-registration: ``docs/E_GWH12_VERIFIER_CONFIRMATION_V3_PREREGISTRATION.md``.

HumanEval has no separate visible test.  The rule below is fixed before any model sees the v3 data:

* A *qualifying assert* is a statement directly in the body of ``check`` (not inside a loop, ``if`` or helper) that is an
  ``assert`` whose test expression uses the name ``candidate`` and no other free name except Python builtins.
  (``assert True, "..."`` lines, asserts on local variables and asserts nested in loops do not qualify.)
* The *visible assert* is the first qualifying assert in source order, its test expression only (the assert message is dropped),
  with every ``candidate`` NAME token renamed to the problem's ``entry_point`` (token-level, so string literals are untouched).
* The *hidden asserts* are the other qualifying asserts, renamed the same way.  They are never shown to a model or to judge A.
* The *hidden verdict* is the full original HumanEval ``test`` followed by ``check(<entry_point>)`` (the standard HumanEval
  judgement, identical to ``e15_data.load_humaneval().all_tests``): it includes every assert, the visible one and the loops.
* A problem with fewer than 2 qualifying asserts is excluded and listed.
* *Setup* (run before the candidate code, as in v2) = the prompt's top-level imports (as ``e15_data.humaneval_setup``) followed by every
  other top-level statement of the prompt except the ``def <entry_point>`` itself (HumanEval/10's helper ``is_palindrome``, HumanEval/64's
  ``FIX`` string), so a candidate that returns only the entry function is not failed for a missing helper.
* Problem order: sorted by numeric id, then shuffled with ``random.Random(ORDER_SEED)``.

The dataset code is parsed, never executed.  Output: canonical JSON (sorted keys, fixed separators) whose sha256 is printed.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import io
import json
import os
import random
import sys
import tokenize
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_OUT = REPO_ROOT / "artifacts/experiments/GWAYA_V3_HUMANEVAL_SPLIT.json"
HE_REPO, HE_FILE = "openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"
ORDER_SEED = 20261223
SCHEMA = "hivemind.autoresearch_verify.gw_h1_h2.humaneval_v3_split.v1"
RULE = "first top-level qualifying assert of check() is visible; other qualifying asserts hidden; <2 qualifying => excluded"
BUILTINS = frozenset(dir(builtins))
MIN_QUALIFYING = 2


# ---------------------------------------------------------------- the rule (pure functions, no data needed)
def _free_names(expr: ast.AST) -> set[str]:
    """Names read in ``expr`` that are not bound inside it (comprehension / lambda targets are bound)."""
    bound: set[str] = set()
    for n in ast.walk(expr):
        if isinstance(n, ast.comprehension):
            bound |= {t.id for t in ast.walk(n.target) if isinstance(t, ast.Name)}
        elif isinstance(n, ast.Lambda):
            a = n.args
            bound |= {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
            bound |= {x.arg for x in (a.vararg, a.kwarg) if x is not None}
    return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - bound


def is_qualifying(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Assert):
        return False
    names = _free_names(stmt.test)
    return "candidate" in names and not (names - {"candidate"} - BUILTINS)


def rename_candidate(src: str, entry_point: str) -> str:
    """Replace every NAME token ``candidate`` by ``entry_point``; strings, comments and layout are kept byte for byte."""
    lines = src.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    hits = [offsets[t.start[0] - 1] + t.start[1] for t in tokenize.generate_tokens(io.StringIO(src).readline)
            if t.type == tokenize.NAME and t.string == "candidate"]
    out = src
    for pos in reversed(hits):
        out = out[:pos] + entry_point + out[pos + len("candidate"):]
    return out


def split_check(test_src: str, entry_point: str) -> dict[str, Any]:
    """Apply the rule to one HumanEval ``test`` source.  Returns visible/hidden asserts or an exclusion reason."""
    tree = ast.parse(test_src)
    checks = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check"]
    if len(checks) != 1:
        return {"excluded": True, "reason": f"{len(checks)} check() definitions", "n_qualifying": 0}
    qual = [s for s in checks[0].body if is_qualifying(s)]
    if len(qual) < MIN_QUALIFYING:
        return {"excluded": True, "reason": f"{len(qual)} qualifying assert(s) < {MIN_QUALIFYING}", "n_qualifying": len(qual)}
    rendered = []
    for s in qual:
        seg = ast.get_source_segment(test_src, s.test)
        if seg is None:  # pragma: no cover - CPython always provides positions for parsed source
            raise ValueError("no source segment")
        text = "assert " + rename_candidate(seg, entry_point)
        ast.parse(text)  # must stay valid Python
        rendered.append(text)
    n_top = sum(isinstance(s, ast.Assert) for s in checks[0].body)
    return {"excluded": False, "n_qualifying": len(qual), "n_top_level_asserts": n_top, "visible_assert": rendered[0], "hidden_asserts": rendered[1:]}


def prompt_setup(prompt: str, entry_point: str) -> str:
    """Imports joined by newlines (as ``e15_data.humaneval_setup``), then the other non-entry-point top-level statements."""
    tree = ast.parse(prompt)
    imports = [ast.get_source_segment(prompt, n) or "" for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    rest = [ast.get_source_segment(prompt, n) or "" for n in tree.body
            if not isinstance(n, (ast.Import, ast.ImportFrom)) and not (isinstance(n, ast.FunctionDef) and n.name == entry_point)]
    return "\n\n".join(x for x in ["\n".join(imports), *rest] if x)


def build_split(rows: list[dict[str, str]], seed: int = ORDER_SEED) -> dict[str, Any]:
    """``rows``: HumanEval records (task_id, prompt, test, entry_point).  Deterministic."""
    problems, excluded = [], []
    for r in sorted(rows, key=lambda r: int(str(r["task_id"]).split("/")[1])):
        s = split_check(r["test"], r["entry_point"])
        if s["excluded"]:
            excluded.append({"task_id": r["task_id"], "reason": s["reason"], "n_qualifying": s["n_qualifying"]})
            continue
        problems.append({"task_id": r["task_id"], "entry_point": r["entry_point"], "prompt": r["prompt"], "setup": prompt_setup(r["prompt"], r["entry_point"]), "visible_assert": s["visible_assert"],
                         "hidden_asserts": s["hidden_asserts"], "n_qualifying": s["n_qualifying"], "n_top_level_asserts": s["n_top_level_asserts"],
                         "hidden_verdict_test": r["test"] + "\n\ncheck(" + r["entry_point"] + ")\n"})
    random.Random(seed).shuffle(problems)
    ids = [p["task_id"] for p in problems]
    return {"schema": SCHEMA, "rule": RULE, "order_seed": seed, "n_source": len(rows), "n_included": len(problems), "n_excluded": len(excluded),
            "excluded": excluded, "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "n_hidden_asserts_total": sum(len(p["hidden_asserts"]) for p in problems), "problems": problems}


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- data
def cached_parquet() -> Path:
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.path.expanduser("~/.cache/huggingface/hub")))
    hits = sorted((hub / ("datasets--" + HE_REPO.replace("/", "--")) / "snapshots").glob("*/" + HE_FILE))
    if not hits:
        raise SystemExit(f"HumanEval parquet not in the local HF cache under {hub} (this script never downloads)")
    return hits[0]


def load_rows(path: Path) -> list[dict[str, str]]:
    import pandas as pd

    df = pd.read_parquet(path)
    return [{k: str(r[k]) for k in ("task_id", "prompt", "test", "entry_point")} for _, r in df.iterrows()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="rebuild and compare with --out; write nothing")
    args = ap.parse_args(argv)
    src = cached_parquet()
    split = build_split(load_rows(src))
    split["source"] = {"repo": HE_REPO, "file": HE_FILE, "snapshot": src.parent.parent.name, "parquet_sha256": sha256_hex(src.read_bytes())}
    blob = canonical_bytes(split)
    digest = sha256_hex(blob)
    print(f"n_source={split['n_source']} n_included={split['n_included']} n_excluded={split['n_excluded']} "
          f"hidden_asserts={split['n_hidden_asserts_total']}")
    print("excluded:", ", ".join(f"{e['task_id']} ({e['n_qualifying']})" for e in split["excluded"]))
    print("ids_sha256:", split["ids_sha256"])
    print("parquet_sha256:", split["source"]["parquet_sha256"])
    print("split_sha256:", digest)
    if args.check:
        same = args.out.exists() and sha256_hex(args.out.read_bytes()) == digest
        print("matches", args.out, ":", same)
        return 0 if same else 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
