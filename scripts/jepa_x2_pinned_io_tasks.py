#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Pinned-I/O oracle tasks mined from pure functions of a local source tree (CPU only, no model).

For JEPA-X² near-miss data (docs/JEPA_X2_CANDIDATES_V2_2026-12-20.md). A source function becomes a task when:
  * it is a top-level ``def`` of <= ``MAX_LINES`` lines with a docstring and annotated parameters of supported types;
  * every free name in its body resolves to an allowed module import of its file (``math``, ``numpy``, ``re`` ...);
  * on deterministic generated inputs it returns pinnable values (numbers, strings, bools, lists, arrays) for at least
    ``MIN_CASES`` inputs with at least 3 distinct outputs (so constant or degenerate functions are refused);
  * a single-edit mutant of it fails the pinned cases (that mutant is the task's ``wrong_code``).
The harness re-runs the candidate on the pinned inputs and compares with the outputs the source function produced
(relative tolerance 1e-7). This is a differential oracle against the source implementation, nothing more: it checks
agreement on 4-8 inputs, not correctness in general, and a mutant that agrees on those inputs is labelled valid.

Everything executes in a subprocess of the scientific venv (``python -I``, temporary directory, timeout).
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from typing import Any, Iterable

MAX_LINES = 40
MIN_LINES = 3
MIN_CASES = 4
MAX_CASES = 8
N_TRIALS = 32
ALLOWED_MODULES = frozenset(
    {"math", "statistics", "fractions", "itertools", "collections", "functools", "bisect", "heapq", "re", "string",
     "hashlib", "hmac", "html", "base64", "unicodedata", "ipaddress", "posixpath", "numpy", "decimal", "operator"}
)
SKIP_DIRS = frozenset({".venv", "venv", "node_modules", "archive", ".git", "tests", "test", "site-packages", "third_party",
                       "__pycache__", ".claude", "build", "dist"})
_FLOAT = r"(float|int|bool)"
SUPPORTED_ANN = re.compile(
    r"^(int|float|str|bool|np\.ndarray|numpy\.ndarray|"
    r"(list|List|Sequence|tuple|Tuple)\[(float|int|str|bool)(, *\.\.\.)?\]|"
    r"(list|List)\[(list|List)\[(float|int)\]\]|(dict|Dict)\[str, *(float|int)\])$"
)
EXTRA_MUTATIONS: tuple[tuple[str, str], ...] = (
    ("max(", "min("), ("min(", "max("), (" * ", " / "), (" / ", " * "), ("+ 1", "- 1"), ("- 1", "+ 1"),
    ("2.0", "3.0"), ("0.5", "0.25"), ("sorted(", "list("), ("abs(", "("), (".lower()", ".upper()"),
    ("startswith(", "endswith("), (" in ", " not in "), ("<", "<="), (">", ">="),
    ("zeros(", "ones("), ("argsort(-", "argsort("), (".split(", ".rsplit("), ("[1:]", "[2:]"), ("[:-1]", "[:-2]"),
    (".strip()", ".lstrip()"), ("np.mean(", "np.median("), ("np.std(", "np.var("), ("ddof=1", "ddof=0"), ("ddof=0", "ddof=1"),
    ("axis=0", "axis=1"), ("axis=1", "axis=0"), ("[1]", "[0]"), ("[-1]", "[-2]"),
)

DNA = "ATGCGTACGTTAGCCGATAACGTTGCAATGCCGTATAGCGC"
PROT = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG"
STRINGS = (
    "ATGCGTACGTTAG", "GGCCAATTGGCC", DNA, "ACGTN", "MKTAYIAKQR", PROT[:20], "Stage IIIB", "stage iv", "pT2N1M0",
    "TP53", "KRAS G12D", "chr7:55191822", "../etc/passwd", "a/b/c.txt", "/var/www/../../root", "https://example.org/x?a=1",
    "http://127.0.0.1:8080/admin", "<script>alert(1)</script>", "O'Brien; DROP TABLE users;--", "hello world",
    "  Mixed Case  ", "", "x" * 30, "user@example.com", "10.0.0.1", "%s%s%n", "a,b,,c", "key=value&k2=v2",
)


# --------------------------------------------------------------------------------------------------- extraction


def _module_imports(tree: ast.Module) -> dict[str, str]:
    """``bound name -> import line`` for top-level imports of allowed modules."""
    out: dict[str, str] = {}
    for n in tree.body:
        if isinstance(n, ast.Import):
            for a in n.names:
                root = a.name.split(".")[0]
                if root in ALLOWED_MODULES:
                    bound = a.asname or root
                    out[bound] = f"import {a.name}" + (f" as {a.asname}" if a.asname else "")
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            root = n.module.split(".")[0]
            if root in ALLOWED_MODULES:
                for a in n.names:
                    bound = a.asname or a.name
                    out[bound] = f"from {n.module} import {a.name}" + (f" as {a.asname}" if a.asname else "")
    return out


def _strip_docstring(fn: ast.FunctionDef) -> ast.FunctionDef:
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
        fn.body = body[1:] or [ast.Pass()]
    return fn


def _free_names(fn: ast.FunctionDef) -> set[str]:
    a = fn.args
    bound = {p.arg for p in a.posonlyargs + a.args + a.kwonlyargs}
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.Lambda)) and n is not fn:
            args = n.args
            bound |= {p.arg for p in args.posonlyargs + args.args + args.kwonlyargs}
            if isinstance(n, ast.FunctionDef):
                bound.add(n.name)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
    loads = set()
    for stmt in fn.body:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                loads.add(n.id)
    import builtins

    return loads - bound - set(dir(builtins))


def extract_pure_functions(root: Path, *, max_files: int = 5000) -> list[dict[str, Any]]:
    """Candidate pure functions under ``root`` (static filter only; behaviour is checked by :func:`pin_task`)."""
    out: list[dict[str, Any]] = []
    files = sorted(p for p in root.rglob("*.py") if not (SKIP_DIRS & set(p.relative_to(root).parts)))[:max_files]
    for f in files:
        try:
            src = f.read_text(encoding="utf-8")
            tree = ast.parse(src)
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
            continue
        imports = _module_imports(tree)
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name.startswith("_") or fn.decorator_list:
                continue
            a = fn.args
            params = a.posonlyargs + a.args
            if not params or a.vararg or a.kwarg or a.kwonlyargs or any(isinstance(x, ast.AsyncFunctionDef) for x in ast.walk(fn)):
                continue
            n_lines = (fn.end_lineno or fn.lineno) - fn.lineno + 1
            if not (MIN_LINES <= n_lines <= MAX_LINES) or not ast.get_docstring(fn) or fn.returns is None:
                continue
            n_defaults = len(a.defaults)
            required = params[: len(params) - n_defaults] if n_defaults else params
            if not required or not all(p.annotation is not None and SUPPORTED_ANN.match(ast.unparse(p.annotation)) for p in required):
                continue
            if any(isinstance(n, (ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom, ast.Await, ast.With)) for n in ast.walk(fn)):
                continue
            free = _free_names(fn)
            if not free <= set(imports):
                continue
            calls = {ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}
            if any(c.split(".")[-1] in {"open", "print", "input", "exec", "eval", "compile", "__import__", "system", "popen",
                                       "random", "rand", "randn", "default_rng", "time", "now", "urandom", "token_hex"} for c in calls):
                continue
            doc = ast.get_docstring(fn) or ""
            clean = _strip_docstring(ast.parse(ast.unparse(fn)).body[0])  # type: ignore[arg-type]
            header = "".join(imports[n] + "\n" for n in sorted(free))
            code = header + ast.unparse(clean) + "\n"
            sig = ast.unparse(clean).split("\n", 1)[0]
            sig = sig[len("def "):].rstrip(":")
            out.append({
                "name": fn.name, "path": str(f.relative_to(root)), "imports": header, "signature": sig,
                "param_annotations": [ast.unparse(p.annotation) for p in required], "doc": doc, "reference_code": code,
            })
    return out


# --------------------------------------------------------------------------------------------------- inputs


def _gen_value(ann: str, rng: random.Random) -> Any:
    """A JSON-able description of one argument: ``{"t": kind, "v": value}``."""
    a = ann.replace("List", "list").replace("Sequence", "list").replace("Tuple", "tuple").replace("Dict", "dict").replace(", ...", "")
    n = rng.choice((3, 4, 5, 6, 8))
    if a == "int":
        return {"t": "py", "v": rng.choice((0, 1, 2, 3, 4, 5, 7, 10, 12, 25, -1))}
    if a == "float":
        return {"t": "py", "v": rng.choice((0.0, 0.05, 0.3, 0.5, 0.85, 1.0, 1.7, 2.5, 4.2, 12.0, -0.7, -2.5))}
    if a == "bool":
        return {"t": "py", "v": rng.random() < 0.5}
    if a == "str":
        return {"t": "py", "v": rng.choice(STRINGS)}
    if a in ("list[float]", "tuple[float]", "np.ndarray", "numpy.ndarray"):
        mode = rng.choice(("pos", "prob", "mixed", "int", "2d") if "ndarray" in a else ("pos", "prob", "mixed", "int"))
        if mode == "2d":
            r, c = rng.choice((3, 4, 5)), rng.choice((2, 3, 4))
            return {"t": "np", "v": [[round(rng.uniform(-2.0, 6.0), 3) for _ in range(c)] for _ in range(r)]}
        if mode == "pos":
            v = [round(rng.uniform(0.1, 20.0), 3) for _ in range(n)]
        elif mode == "prob":
            v = [round(rng.uniform(0.01, 0.99), 3) for _ in range(n)]
        elif mode == "mixed":
            v = [round(rng.uniform(-3.0, 3.0), 3) for _ in range(n)]
        else:
            v = [float(rng.randint(0, 9)) for _ in range(n)]
        kind = "np" if "ndarray" in a else ("tuple" if a.startswith("tuple") else "py")
        return {"t": kind, "v": v}
    if a in ("list[int]", "tuple[int]"):
        v = [rng.randint(0, 9) for _ in range(n)] if rng.random() < 0.7 else [rng.randint(0, 1) for _ in range(n)]
        return {"t": "tuple" if a.startswith("tuple") else "py", "v": v}
    if a in ("list[bool]", "tuple[bool]"):
        return {"t": "py", "v": [rng.random() < 0.5 for _ in range(n)]}
    if a in ("list[str]", "tuple[str]"):
        return {"t": "tuple" if a.startswith("tuple") else "py", "v": [rng.choice(STRINGS) for _ in range(rng.choice((2, 3, 4)))]}
    if a in ("list[list[float]]", "list[list[int]]"):
        r, c = rng.choice((2, 3, 4)), rng.choice((2, 3, 4))
        cast = float if "float" in a else int
        return {"t": "py", "v": [[cast(round(rng.uniform(0, 9), 2) if cast is float else rng.randint(0, 9)) for _ in range(c)] for _ in range(r)]}
    if a in ("dict[str, float]", "dict[str, int]"):
        keys = rng.sample(("TP53", "KRAS", "EGFR", "BRCA1", "MYC", "PTEN", "APC"), rng.choice((2, 3, 4)))
        return {"t": "py", "v": {k: (round(rng.uniform(0, 5), 3) if "float" in a else rng.randint(0, 9)) for k in keys}}
    raise ValueError(f"unsupported annotation {ann}")


_RUNNER = r'''
import json, math, sys
try:
    import numpy as np
except Exception:
    np = None

def _mk(d):
    if d["t"] == "np":
        return np.array(d["v"], dtype=float)
    if d["t"] == "tuple":
        return tuple(d["v"])
    return d["v"]

def _norm(x, depth=0):
    if depth > 6:
        raise TypeError("too deep")
    if np is not None and isinstance(x, np.ndarray):
        if x.size > 64:
            raise TypeError("array too large")
        return _norm(x.tolist(), depth + 1)
    if np is not None and isinstance(x, np.generic):
        return _norm(x.item(), depth + 1)
    if isinstance(x, bool) or x is None or isinstance(x, str):
        if isinstance(x, str) and len(x) > 400:
            raise TypeError("string too long")
        return x
    if isinstance(x, int):
        if abs(x) > 2**53:
            raise TypeError("int too large")
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            raise TypeError("non-finite")
        return x
    if isinstance(x, (list, tuple)):
        if len(x) > 64:
            raise TypeError("too long")
        return [_norm(y, depth + 1) for y in x]
    if isinstance(x, dict) and all(isinstance(k, str) for k in x):
        if len(x) > 32:
            raise TypeError("dict too large")
        return {k: _norm(v, depth + 1) for k, v in sorted(x.items())}
    raise TypeError(f"unpinnable {type(x).__name__}")

cases = json.loads(sys.stdin.read())
out = []
for args in cases:
    try:
        r = __FN__(*[_mk(a) for a in args])
        out.append({"ok": True, "out": _norm(r)})
    except Exception as e:
        out.append({"ok": False, "err": type(e).__name__})
print("__PINNED__" + json.dumps(out))
'''


def run_reference(code: str, fn_name: str, cases: list[list[dict[str, Any]]], python_bin: str, *, timeout_s: float = 20.0) -> list[dict[str, Any]] | None:
    src = code + "\n" + _RUNNER.replace("__FN__", fn_name)
    with tempfile.TemporaryDirectory(prefix="jx2_pin_") as td:
        p = Path(td) / "pin.py"
        p.write_text(src, encoding="utf-8")
        try:
            r = subprocess.run([python_bin, "-I", str(p)], input=json.dumps(cases), capture_output=True, text=True,
                               timeout=timeout_s, cwd=td)
        except subprocess.TimeoutExpired:
            return None
    m = re.search(r"__PINNED__(.*)$", r.stdout, flags=re.MULTILINE)
    if r.returncode != 0 or not m:
        return None
    return json.loads(m.group(1))


def _harness(fn_name: str, cases: list[tuple[list[dict[str, Any]], Any]]) -> str:
    """Self-contained assertion harness; appended after the candidate code."""
    lines = [
        "import json as _json, math as _math",
        "try:\n    import numpy as _np\nexcept Exception:\n    _np = None",
        "def _jx_mk(d):\n    if d['t'] == 'np':\n        return _np.array(d['v'], dtype=float)\n"
        "    if d['t'] == 'tuple':\n        return tuple(d['v'])\n    return d['v']",
        "def _jx_norm(x):\n    if _np is not None and isinstance(x, _np.ndarray):\n        return _jx_norm(x.tolist())\n"
        "    if _np is not None and isinstance(x, _np.generic):\n        return _jx_norm(x.item())\n"
        "    if isinstance(x, (list, tuple)):\n        return [_jx_norm(y) for y in x]\n"
        "    if isinstance(x, dict):\n        return {k: _jx_norm(v) for k, v in sorted(x.items())}\n    return x",
        "def _jx_close(a, b):\n    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):\n"
        "        return a == b\n    if isinstance(a, (int, float)) and isinstance(b, (int, float)):\n"
        "        return _math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=1e-9)\n"
        "    if isinstance(a, list) and isinstance(b, list):\n        return len(a) == len(b) and all(_jx_close(x, y) for x, y in zip(a, b))\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n        return a.keys() == b.keys() and all(_jx_close(a[k], b[k]) for k in a)\n"
        "    return False",
        f"_JX_CASES = _json.loads({json.dumps(json.dumps([[a, o] for a, o in cases]))})",
        "for _a, _o in _JX_CASES:",
        f"    assert _jx_close(_jx_norm({fn_name}(*[_jx_mk(x) for x in _a])), _o), 'pinned output mismatch'",
    ]
    return "\n".join(lines) + "\n"


def pin_task(fn: dict[str, Any], python_bin: str, *, seed: int = 20261220) -> dict[str, Any] | None:
    """Generate inputs, pin outputs, pick a failing single-edit mutant as ``wrong_code``; ``None`` when refused."""
    rng = random.Random(int(hashlib.sha256(f"{seed}:{fn['path']}:{fn['name']}".encode()).hexdigest()[:12], 16))
    trials: list[list[dict[str, Any]]] = []
    seen: set[str] = set()
    for _ in range(N_TRIALS * 3):
        args = [_gen_value(a, rng) for a in fn["param_annotations"]]
        key = json.dumps(args, sort_keys=True)
        if key not in seen:
            seen.add(key)
            trials.append(args)
        if len(trials) >= N_TRIALS:
            break
    res = run_reference(fn["reference_code"], fn["name"], trials, python_bin)
    if res is None:
        return None
    ok = [(a, r["out"]) for a, r in zip(trials, res) if r.get("ok")]
    # prefer distinct outputs
    chosen: list[tuple[list[dict[str, Any]], Any]] = []
    outs: set[str] = set()
    for a, o in ok:
        k = json.dumps(o, sort_keys=True)
        if k not in outs:
            outs.add(k)
            chosen.append((a, o))
        if len(chosen) >= MAX_CASES:
            break
    if len(chosen) < MIN_CASES or len(outs) < 3:
        return None
    # determinism check: the same inputs must give the same outputs twice
    again = run_reference(fn["reference_code"], fn["name"], [a for a, _ in chosen], python_bin)
    if again is None or [r.get("out") for r in again] != [o for _, o in chosen]:
        return None
    return {**fn, "test_harness": _harness(fn["name"], chosen), "n_cases": len(chosen)}


def iter_mutations() -> Iterable[tuple[str, str]]:
    from build_jepa_x2_oracle_candidates import MUTATIONS

    yield from MUTATIONS
    yield from EXTRA_MUTATIONS


if __name__ == "__main__":  # quick inventory: python jepa_x2_pinned_io_tasks.py ROOT
    found = extract_pure_functions(Path(sys.argv[1]))
    print(json.dumps({"n": len(found), "names": sorted({f["name"] for f in found})[:200]}, indent=1))
