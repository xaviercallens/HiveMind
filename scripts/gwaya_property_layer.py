#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Verifier layer above ``e15_gate``: property tests (B) and differential testing (A).

Both take ONLY what is visible at inference time: the candidate code(s), the problem prompt, the one visible assert and its setup.
There is no parameter through which hidden tests or a reference solution could reach them.

Every line of candidate code runs inside the ``e15_gate`` sandbox; this module only builds test strings and reads the gate verdict.
Fail closed: VERIFIED needs the visible test AND the added check to pass on at least ``MIN_USABLE`` generated inputs.
Anything else that passed the visible test is AUDITED.

B, properties (on inputs perturbed from the visible arguments, keeping type, sign, shape, sortedness and ``len`` coupling):
  * determinism: two calls on equal inputs give equal outputs (skipped if the prompt mentions random / shuffle);
  * arguments are not mutated (skipped if the prompt mentions in place / modify / mutate);
  * the output has the type of the visible expected value (``None`` allowed);
  * edge cases: no NameError / UnboundLocalError / RecursionError.  Other exceptions discard the input (it may be out of domain).
A, differential: two candidates give equal outputs (or both raise) on the visible and the generated inputs.

Known limits: the candidate shares a process with the checking code, so a hostile candidate can forge a pass (the same limit as ``e15_gate``
itself); in A the two candidates use separate namespaces but one interpreter.  Passing this layer is not a proof of correctness.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Optional, Sequence

import e15_gate as gate_mod

VERIFIED, AUDITED, REJECTED, UNVERIFIED = "VERIFIED", "AUDITED", "REJECTED", "UNVERIFIED"
N_INPUTS, MIN_USABLE = 40, 3
TIMEOUT_S, MEM_MB = 10, 2048
_WRAPPERS = ("set", "sorted", "list", "tuple", "frozenset")


@dataclass
class LayerResult:
    status: str
    reason: str = ""

    @property
    def verified(self) -> bool:
        return self.status == VERIFIED


@dataclass
class Spec:
    """What is read from the visible assert."""
    func: str
    args: list  # source of each positional argument
    kwargs: list  # (name, source)
    expected: Optional[str]  # source of the value the output is compared to, or None
    wrapper: str  # "" or one of _WRAPPERS, applied to the output before it is compared


def _defined(code: str) -> set:
    try:
        return {n.name for n in ast.parse(code).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return set()


def parse_visible(visible_test: str, names: set) -> Optional[Spec]:
    """The single call of a candidate-defined function inside a single assert, or None (-> not VERIFIED)."""
    try:
        tree = ast.parse(visible_test.strip())
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None
    test = tree.body[0].test
    calls = [n for n in ast.walk(test) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names]
    # calls of candidate classes that build an argument are fine; exactly one call must not be nested in another one
    inner = {id(m) for c in calls for a in [*c.args, *[k.value for k in c.keywords]] for m in ast.walk(a)}
    top = [c for c in calls if id(c) not in inner]
    if len(top) != 1:
        return None
    call = top[0]
    if not (call.args or call.keywords) or any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        return None
    wrapper = next((n.func.id for n in ast.walk(test) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _WRAPPERS
                    and len(n.args) == 1 and n.args[0] is call), "")
    expected = None
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Eq, ast.Is)):
        sides = [test.left, test.comparators[0]]
        for side, other in (sides, sides[::-1]):
            if any(n is call for n in ast.walk(side)) and not any(n is call for n in ast.walk(other)):
                expected = ast.unparse(other)
                # a side such as ``f(x)[0]`` or ``len(f(x))`` is not the output itself: no type property then
                if not (side is call or (wrapper and isinstance(side, ast.Call) and side.args and side.args[0] is call)):
                    expected, wrapper = None, ""
    return Spec(call.func.id, [ast.unparse(a) for a in call.args], [(k.arg, ast.unparse(k.value)) for k in call.keywords], expected, wrapper)


# ------------------------------------------------------------------ code that runs INSIDE the sandbox
_HARNESS = r'''
import copy as _copy, json as _json, random as _random

_CFG = _json.loads(%(cfg)r)

def _canon(x, d=0):
    if d > 20: return ("deep",)
    if x is None: return ("none",)
    if isinstance(x, (bool, int)): return ("n", "%%.9g" %% x if abs(x) < 2 ** 53 else str(int(x)))
    if isinstance(x, float): return ("n", "%%.9g" %% (x + 0.0))
    if isinstance(x, str): return ("s", x)
    if isinstance(x, list): return ("l", tuple(_canon(v, d + 1) for v in x))
    if isinstance(x, tuple): return ("t", tuple(_canon(v, d + 1) for v in x))
    if isinstance(x, (set, frozenset)): return ("set", tuple(sorted((_canon(v, d + 1) for v in x), key=repr)))
    if isinstance(x, dict): return ("d", tuple(sorted(((_canon(k, d + 1), _canon(v, d + 1)) for k, v in x.items()), key=repr)))
    if hasattr(x, "__dict__"): return ("o", type(x).__name__, _canon(dict(vars(x)), d + 1))
    return ("r", type(x).__name__, repr(x))

def _cat(x):
    if x is None: return "none"
    if isinstance(x, bool): return "bool"
    if isinstance(x, (int, float, complex)): return "num"
    for n, t in (("str", str), ("list", list), ("tuple", tuple), ("set", (set, frozenset)), ("dict", dict)):
        if isinstance(x, t): return n
    return "other:" + type(x).__name__

def _perturb(x, r, d=0):
    if d > 6: return x
    if isinstance(x, bool): return r.random() < 0.5
    if isinstance(x, int):
        if x > 0: return r.choice([x, x + 1, x + 2, x + 3, max(1, x - 1), r.randint(1, x)])
        if x == 0: return r.choice([0, 1, 2])
        return r.choice([x, x - 1, x - 2, min(-1, x + 1)])
    if isinstance(x, float): return x * r.choice([1.0, 0.5, 1.5, 2.0]) + (r.choice([0.0, 1.0]) if x >= 0 else 0.0)
    if isinstance(x, str):
        if not x: return x
        c = list(x)
        op = r.randrange(4)
        if op == 0: r.shuffle(c)
        elif op == 1: c.insert(r.randrange(len(c) + 1), r.choice(c))
        elif op == 2 and len(c) > 1: del c[r.randrange(len(c))]
        else: c[r.randrange(len(c))] = r.choice(c)
        return "".join(c)
    if isinstance(x, (list, tuple)):
        if not x: return x
        v = list(x)
        record = isinstance(x, tuple) and d > 0
        op = r.randrange(4)
        if op == 0 and not record: r.shuffle(v)
        elif op == 1 and not record: v.insert(r.randrange(len(v) + 1), _copy.deepcopy(r.choice(v)))
        elif op == 2 and not record and len(v) > 1: del v[r.randrange(len(v))]
        else:
            i = r.randrange(len(v))
            e = v[i]
            if isinstance(e, (list, tuple)):  # a row keeps its length (rectangular matrices, pairs)
                row = list(e)
                if row:
                    j = r.randrange(len(row))
                    row[j] = _perturb(row[j], r, d + 2)
                v[i] = type(e)(row) if type(e) in (list, tuple) else e
            else:
                v[i] = _perturb(e, r, d + 1)
        try:
            if len(x) > 1 and all(x[i] <= x[i + 1] for i in range(len(x) - 1)): v.sort()
            elif len(x) > 1 and all(x[i] >= x[i + 1] for i in range(len(x) - 1)): v.sort(reverse=True)
        except TypeError:
            pass
        if type(x) in (list, tuple): return type(x)(v)
        return x
    if type(x) is set: return {_perturb(e, r, d + 2) if isinstance(e, (int, float, str)) else e for e in x}
    if type(x) is dict: return {k: _perturb(v, r, d + 1) for k, v in x.items()}
    return x

def _inputs(ns):
    """The visible arguments, then up to n distinct perturbations of them."""
    base = [eval(s, ns) for s in _CFG["args"]] + [eval(s, ns) for _, s in _CFG["kwargs"]]
    r = _random.Random(_CFG["seed"])
    coupled = [(i, j) for i, a in enumerate(base) if type(a) is int for j, b in enumerate(base)
               if isinstance(b, (list, tuple, str)) and len(b) == a]
    out, seen = [base], {repr(_canon(base))}
    for _ in range(_CFG["n"] * 10):
        if len(out) > _CFG["n"]: break
        new = _copy.deepcopy(base)
        which = list(range(len(new)))
        if len(new) > 1 and r.random() < 0.6: which = [r.randrange(len(new))]
        for i in which: new[i] = _perturb(new[i], r)
        for i, j in coupled: new[i] = len(new[j])
        k = repr(_canon(new))
        if k not in seen:
            seen.add(k)
            out.append(new)
    return out

def _call(ns, args):
    n = len(_CFG["args"])
    res = ns[_CFG["func"]](*args[:n], **{k: v for (k, _), v in zip(_CFG["kwargs"], args[n:])})
    if _CFG["wrapper"]: res = eval(_CFG["wrapper"])(res)
    elif hasattr(res, "__next__"):
        import itertools as _it
        res = list(_it.islice(res, 10000))
    return res

def _run(ns, args):
    a = _copy.deepcopy(args)
    try:
        return None, _call(ns, a), a
    except Exception as e:
        return e, None, a

def _properties(ns):
    want = None
    if _CFG["expected"] is not None: want = _cat(eval(_CFG["expected"], ns))
    usable = 0
    for n, args in enumerate(_inputs(ns)):
        err, out, after = _run(ns, args)
        if err is not None:
            assert not isinstance(err, (NameError, RecursionError)), "GWP:edge:%%s" %% type(err).__name__
            continue
        got = _canon(out)
        if want is None and n == 0: want = _cat(out)
        cat = _cat(out)
        assert cat in (want, "none") or {cat, want} == {"bool", "num"} or want == "none", "GWP:type:%%s!=%%s" %% (cat, want)
        if _CFG["check_mutation"]: assert _canon(after) == _canon(args), "GWP:mutation"
        if _CFG["check_determinism"]:
            err2, out2, _ = _run(ns, args)
            assert err2 is None and _canon(out2) == got, "GWP:determinism"
        if n: usable += 1
    assert usable >= _CFG["min_usable"], "GWP:no_usable_inputs:%%d" %% usable

def _differential(first, second):
    usable = 0
    for n, args in enumerate(_inputs(first)):
        e1, o1, _ = _run(first, args)
        e2, o2, _ = _run(second, args)
        assert (e1 is None) == (e2 is None), "GWP:disagree:one_raises"
        if e1 is None:
            assert _canon(o1) == _canon(o2), "GWP:disagree:output"
            if n: usable += 1
    assert usable >= _CFG["min_usable"], "GWP:no_usable_inputs:%%d" %% usable
'''


def _config(spec: Spec, prompt: str, visible_test: str) -> dict:
    low = prompt.lower()
    return {"func": spec.func, "args": spec.args, "kwargs": spec.kwargs, "expected": spec.expected, "wrapper": spec.wrapper,
            "seed": int(hashlib.sha256(visible_test.encode()).hexdigest()[:8], 16), "n": N_INPUTS, "min_usable": MIN_USABLE,
            "check_mutation": not re.search(r"in[- ]?place|modif|mutat", low), "check_determinism": not re.search(r"random|shuffl", low)}


def _harness(cfg: dict) -> str:
    return _HARNESS % {"cfg": json.dumps(cfg)}


def _isolated(body: str) -> str:
    """Run ``body`` with the harness in a private dict, so harness names do not enter the candidate namespace."""
    return f"exec(compile({body!r}, '<gwp>', 'exec'), {{'_outer': globals()}})"


def _gate(code: str, test: str, setup: str) -> gate_mod.GateResult:
    return gate_mod.gate(code, [test], setup, TIMEOUT_S, MEM_MB, True)


def _why(result: gate_mod.GateResult) -> str:
    found = re.search(r"GWP:[^\s|]+", result.test_error)
    if found:
        return found.group(0)[4:]
    return "timeout" if "tim" in result.test_error.lower() else f"{result.verdict}: {result.test_error[:160]}"


def base_check(code: str, visible_test: str, setup: str = "") -> LayerResult:
    """The unchanged gate on the visible test.  A pass is only AUDITED until an added check passes too."""
    r = _gate(code, visible_test, setup)
    if r.accepted:
        return LayerResult(AUDITED, "visible test passed")
    return LayerResult(UNVERIFIED if r.verdict == gate_mod.UNVERIFIED else REJECTED, r.verdict)


def _plain(code: str) -> str:
    if "```" in code:
        extracted = gate_mod.extract_code(code)
        return extracted if extracted is not None else code
    return code


def property_check(code: str, prompt: str, visible_test: str, setup: str = "") -> LayerResult:
    """B.  VERIFIED only if the visible test and every property pass."""
    code = _plain(code)
    base = base_check(code, visible_test, setup)
    if base.status != AUDITED:
        return base
    spec = parse_visible(visible_test, _defined(code))
    if spec is None:
        return LayerResult(AUDITED, "no_usable_inputs: visible assert not supported")
    test = _isolated(_harness(_config(spec, prompt, visible_test)) + "\n_properties(_outer)\n")
    r = _gate(code, test, setup)
    return LayerResult(VERIFIED, "properties passed") if r.accepted else LayerResult(AUDITED, _why(r))


def differential_check(code: str, other: Optional[str], prompt: str, visible_test: str, setup: str = "") -> LayerResult:
    """A.  VERIFIED only if both candidates pass the visible test and agree on the generated inputs.  ``other`` must be an independent sample."""
    code = _plain(code)
    base = base_check(code, visible_test, setup)
    if base.status != AUDITED:
        return base
    if other is None:
        return LayerResult(AUDITED, "no second accepted candidate")
    other = _plain(other)
    if base_check(other, visible_test, setup).status != AUDITED:
        return LayerResult(AUDITED, "second candidate not accepted")
    spec = parse_visible(visible_test, _defined(code) & _defined(other))
    if spec is None:
        return LayerResult(AUDITED, "no_usable_inputs: visible assert not supported")
    body = (_harness(_config(spec, prompt, visible_test))
            + f"\n_second = {{'__name__': '__main__'}}\nexec(compile({(setup + chr(10) + other)!r}, '<second>', 'exec'), _second)\n_differential(_outer, _second)\n")
    r = _gate(code, _isolated(body), setup)
    return LayerResult(VERIFIED, "candidates agree") if r.accepted else LayerResult(AUDITED, _why(r))


def combine(results: Sequence[LayerResult]) -> LayerResult:
    """B + A: VERIFIED only if every check says VERIFIED; otherwise the first non-VERIFIED one."""
    if not results:
        return LayerResult(AUDITED, "no check ran")
    return next((r for r in results if not r.verified), results[0])
