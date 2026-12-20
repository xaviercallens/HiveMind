"""Verifier layer (properties + differential) above e15_gate: positive cases and negative controls.  Candidate code runs only in the gate sandbox."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import e15_gate as g  # noqa: E402
import gwaya_property_layer as layer  # noqa: E402

needs_sandbox = pytest.mark.skipif(not g.gate_available(), reason="user-namespace sandbox unavailable (all verdicts would be UNVERIFIED)")

PROMPT = "Write a function to return the elements of a list in ascending order."
VISIBLE = "assert order([3, 1, 2]) == [1, 2, 3]"
GOOD = "def order(x):\n    return sorted(x)\n"
GOOD2 = "def order(x):\n    out = list(x)\n    out.sort()\n    return out\n"
OVERFIT = "def order(x):\n    return [1, 2, 3]\n"


def prop(code, visible=VISIBLE, prompt=PROMPT):
    return layer.property_check(code, prompt, visible)


def diff(a, b, visible=VISIBLE, prompt=PROMPT):
    return layer.differential_check(a, b, prompt, visible)


# ---------------------------------------------------------------- B
@needs_sandbox
def test_correct_solution_is_verified():
    r = prop(GOOD)
    assert r.verified, r.reason


@needs_sandbox
@pytest.mark.parametrize("code,kind", [
    ("def order(x):\n    x.sort()\n    return x\n", "mutation"),
    ("N = []\ndef order(x):\n    N.append(1)\n    return sorted(x) + ([] if len(N) == 1 else [0])\n", "determinism"),
    ("def order(x):\n    return sorted(x) if x == [3, 1, 2] else 'nope'\n", "type"),
    ("def order(x):\n    if x != [3, 1, 2]:\n        return missing_name\n    return sorted(x)\n", "edge"),
])
def test_property_violations_are_audited(code, kind):
    r = prop(code)
    assert r.status == layer.AUDITED and r.reason.startswith(kind), r.reason


@needs_sandbox
def test_exemptions_follow_the_prompt():
    code = "def order(x):\n    x.sort()\n    return x\n"
    assert prop(code, prompt="Sort the list in place and return it.").verified


@needs_sandbox
def test_failing_visible_test_is_rejected_not_audited():
    assert prop("def order(x):\n    return x\n").status == layer.REJECTED


@needs_sandbox
@pytest.mark.parametrize("visible", [
    "assert True",
    "assert zero() == 0",
    "assert order([3, 1, 2]) == order([1, 2, 3])",
])
def test_no_usable_inputs_is_not_verified(visible):
    r = layer.property_check(GOOD + "def zero():\n    return 0\n", PROMPT, visible)
    assert r.status == layer.AUDITED, r


@needs_sandbox
def test_candidate_that_rejects_every_other_input_is_not_verified():
    r = prop("def order(x):\n    if x != [3, 1, 2]:\n        raise ValueError()\n    return sorted(x)\n")
    assert r.status == layer.AUDITED and r.reason.startswith("no_usable_inputs"), r.reason


@needs_sandbox
def test_stub_is_still_rejected():
    assert prop("def order(x):\n    pass\n").status == layer.REJECTED


def test_gate_unavailable_fails_closed():
    before = g._SANDBOX_ENABLED
    g.set_sandbox_enabled(False)
    try:
        assert prop(GOOD).status == layer.UNVERIFIED
        assert diff(GOOD, GOOD2).status == layer.UNVERIFIED
    finally:
        g.set_sandbox_enabled(before)


# ---------------------------------------------------------------- A
@needs_sandbox
def test_agreeing_candidates_are_verified():
    r = diff(GOOD, GOOD2)
    assert r.verified, r.reason


@needs_sandbox
def test_disagreeing_candidate_is_audited():
    assert prop(OVERFIT).verified  # negative control: these properties alone cannot see this overfit
    r = diff(GOOD, OVERFIT)
    assert r.status == layer.AUDITED and r.reason.startswith("disagree"), r.reason


@needs_sandbox
def test_missing_or_rejected_second_candidate_is_audited():
    assert diff(GOOD, None).status == layer.AUDITED
    assert diff(GOOD, "def order(x):\n    return x\n").status == layer.AUDITED


@needs_sandbox
def test_candidate_namespaces_are_separate():
    a = "K = 0\ndef order(x):\n    return sorted(v + K for v in x)\n"
    b = "K = 100\ndef order(x):\n    return sorted(v + K for v in x)\n"
    assert diff(a, "K = 0\n" + GOOD2).verified
    assert diff(a, b).status == layer.AUDITED


# ---------------------------------------------------------------- what the verifier can see
def test_signatures_admit_no_hidden_information():
    assert list(inspect.signature(layer.property_check).parameters) == ["code", "prompt", "visible_test", "setup"]
    assert list(inspect.signature(layer.differential_check).parameters) == ["code", "other", "prompt", "visible_test", "setup"]
    source = (ROOT / "scripts" / "gwaya_property_layer.py").read_text()
    assert "all_tests" not in source and ".reference" not in source and "e15_data" not in source


@pytest.mark.parametrize("visible,expected,wrapper", [
    ("assert f([1]) == [1]", "[1]", ""),
    ("assert set(f([1])) == set([1])", "set([1])", "set"),
    ("assert len(f([1])) == 1", None, ""),
    ("assert f([1]) is True", "True", ""),
    ("assert math.isclose(f([1]), 1.0, rel_tol=0.001)", None, ""),
])
def test_parse_visible(visible, expected, wrapper):
    spec = layer.parse_visible(visible, {"f"})
    assert (spec.func, spec.args, spec.expected, spec.wrapper) == ("f", ["[1]"], expected, wrapper)
