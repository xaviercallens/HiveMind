# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the GWAYA v3.5/v3.9 Math PoT gate, A17 test-depth auditor, and router anti-confusers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

from hivemind.jepa.gwaya_math_pot_gate import (
    GWAYA_MATH_POT_SCHEMA,
    GWAYA_TEST_DEPTH_SCHEMA,
    answers_equivalent,
    audit_pot_program_safety,
    audit_visible_test_depth,
    evaluate_gwaya_math_pot_gate,
    extract_final_answer,
    extract_last_boxed,
    extract_python_program,
    run_pot_in_isolated_subprocess,
    strip_boxed_instruction,
)
from hivemind.jepa.jepa_leanlm_server import (
    IndexedLean4Theorem,
    JepaLeanLMEngine,
    create_jepa_leanlm_fastapi_app,
)
from hivemind.jepa.jepa_x_specialist_router import _score_adapter_matches, route_jepa_x_prompt
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_math_answer_extraction_and_d62_unit_equivalence() -> None:
    assert strip_boxed_instruction("Compute 6*7. Put the final answer in \\boxed{}.") == "Compute 6*7."
    assert extract_last_boxed("First \\boxed{1}, then \\boxed{\\frac{3}{4}}") == "\\frac{3}{4}"
    assert extract_last_boxed("Broken \\boxed{1 + {2}") is None
    assert extract_last_boxed("No box") is None
    assert extract_final_answer("Step 1 -> #### 42", boxed_only=True) is None
    assert extract_final_answer("Step 1 -> #### 42", boxed_only=False) == ("42", "hashes")
    assert extract_final_answer("Therefore 123.5", boxed_only=False) == ("123.5", "last_number")
    assert extract_final_answer("", boxed_only=False) is None

    # Exact fraction / TeX / mixed number / comma / dollar / degree / unit equivalences
    assert answers_equivalent("3/4", "\\frac{3}{4}") == (True, "fraction_exact")
    assert answers_equivalent("0.75", "\\frac34") == (True, "decimal_vs_exact")
    assert answers_equivalent("5/2", "2 \\frac{1}{2}") == (True, "fraction_exact")
    assert answers_equivalent("1234", "1,234") == (True, "fraction_exact")
    assert answers_equivalent("6", "6 \\text{ sq. cm}") == (True, "fraction_exact")
    assert answers_equivalent("6 \\text{ cm}^2", "6 \\text{ square centimeters}") == (True, "fraction_exact")
    assert answers_equivalent("6 \\text{ centimeters squared}", "6 \\text{ cm}^2") == (True, "fraction_exact")
    assert answers_equivalent("60 \\text{ miles per hour}", "60 \\text{ mph}") == (True, "fraction_exact")
    assert answers_equivalent("90", "90^{\\circ}") == (True, "fraction_exact")
    assert answers_equivalent("12", "\\$12") == (True, "fraction_exact")
    assert answers_equivalent("25\\%", "25%") == (True, "fraction_exact")
    assert answers_equivalent("0.3333333333", "0.3333333334") == (True, "decimal_tolerance")

    # Fail-closed rejections: unit mismatch, percent mismatch, multiplier word never stripped, decimal cap
    assert answers_equivalent("6 \\text{ cm}", "6 \\text{ meters}") == (False or None, "unit_mismatch")
    assert answers_equivalent("25\\%", "25") == (None, "percent_mismatch")
    assert answers_equivalent("5 \\text{ thousand}", "5") == (None, "unparseable")
    assert answers_equivalent("5 \\text{ hours}^2", "5") == (None, "unparseable")
    assert answers_equivalent("1000001.0", "1000000") == (False, "decimal_vs_exact")
    assert answers_equivalent("1/0", "1") == (None, "unparseable")
    assert answers_equivalent("2 1/0", "2") == (None, "unparseable")
    assert answers_equivalent("", "42") == (None, "empty")
    assert answers_equivalent("pi + 1", "pi + 1") == (True, "string_exact")


def test_math_pot_gate_verified_mismatch_unsafe_and_timeout() -> None:
    # 1. Verified via real isolated python3 -I subprocess
    v_ok = evaluate_gwaya_math_pot_gate(
        "Summing 1..100 gives \\boxed{5050}.",
        "```python\nimport math\nprint(sum(range(1, 101)))\n```",
    )
    assert v_ok.schema == GWAYA_MATH_POT_SCHEMA
    assert v_ok.verdict == "VERIFIED" and v_ok.accepted is True
    assert v_ok.extracted_answer == "5050" and v_ok.program_output == "5050"
    assert len(v_ok.receipt_sha256) == 64

    # 2. Confident-wrong boxed answer caught by PoT mismatch
    v_wrong = evaluate_gwaya_math_pot_gate(
        "Therefore the sum is \\boxed{5000}.",
        "```python\nprint(sum(range(1, 101)))\n```",
    )
    assert v_wrong.verdict == "REJECTED_MISMATCH" and v_wrong.accepted is False

    # 3. Lazy PoT: unboxed answer returns UNVERIFIED immediately without running anything
    called = False

    def _never_called(src: str, t: float, m: int) -> tuple[bool, str, str, bool]:
        nonlocal called
        called = True
        return True, "42\n", "", False

    v_nobox = evaluate_gwaya_math_pot_gate("The answer is 42.", "print(42)", runner=_never_called)
    assert v_nobox.verdict == "UNVERIFIED" and v_nobox.reason == "no_boxed_answer" and not called

    # 4. Empty program, unsafe OS import, placeholder stub, dunder access, syntax error
    assert evaluate_gwaya_math_pot_gate("\\boxed{7}", "").reason == "no_program"
    v_unsafe = evaluate_gwaya_math_pot_gate("\\boxed{7}", "import os\nprint(7)")
    assert v_unsafe.verdict == "REJECTED_UNSAFE_POT" and not v_unsafe.accepted
    v_from = evaluate_gwaya_math_pot_gate("\\boxed{7}", "from pathlib import Path\nprint(7)")
    assert v_from.verdict == "REJECTED_UNSAFE_POT"
    v_open = evaluate_gwaya_math_pot_gate("\\boxed{7}", "open('x')\nprint(7)")
    assert v_open.verdict == "REJECTED_UNSAFE_POT"
    v_dunder = evaluate_gwaya_math_pot_gate("\\boxed{7}", "print((1).__class__)")
    assert v_dunder.verdict == "REJECTED_UNSAFE_POT"
    v_stub = evaluate_gwaya_math_pot_gate("\\boxed{7}", "def solve():\n    pass\nprint(7)")
    assert v_stub.verdict == "REJECTED_PLACEHOLDER"
    ok_syn, _ = audit_pot_program_safety("def broken(:\n")
    assert not ok_syn

    # 5. Subprocess runtime error, empty stdout, timeout, unparseable stdout
    v_err = evaluate_gwaya_math_pot_gate("\\boxed{1}", "print(1 // 0)")
    assert v_err.verdict == "UNVERIFIED" and v_err.reason == "program_error"
    v_empty = evaluate_gwaya_math_pot_gate("\\boxed{1}", "x = 1 + 1")
    assert v_empty.verdict == "UNVERIFIED" and v_empty.reason == "no_program_output"
    v_to = evaluate_gwaya_math_pot_gate("\\boxed{1}", "while True:\n    x = 1", timeout_s=0.3)
    assert v_to.verdict == "UNVERIFIED" and v_to.reason == "program_timeout"
    v_unp = evaluate_gwaya_math_pot_gate("\\boxed{1}", "print('not a number')")
    assert v_unp.verdict == "UNVERIFIED" and v_unp.reason == "unparseable_output"
    assert extract_python_program("print(3)") == "print(3)"
    with pytest.raises(ValueError, match="timeout_s"):
        run_pot_in_isolated_subprocess("print(1)", timeout_s=0.05)


def test_visible_test_depth_auditor_and_router_anti_confusers() -> None:
    d0 = audit_visible_test_depth(["assert True", "assert 1 + 1 == 2", "# comment", "x = 1", "assert broken("])
    assert d0.schema == GWAYA_TEST_DEPTH_SCHEMA and d0.depth_tier == "NONE" and d0.trivial_tautology_count == 2

    d1 = audit_visible_test_depth(["assert f(1) == 2"])
    assert d1.depth_tier == "WEAK_1_TEST" and d1.nontrivial_asserts == 1

    d2 = audit_visible_test_depth(["assert f(1) == 2", "assert f(0) == 1"])
    assert d2.depth_tier == "MODERATE_2_3_TESTS" and d2.distinct_calls_probed == 2

    d4 = audit_visible_test_depth(["assert f(0) == 1", "assert f(1) == 2", "assert f(-1) == 0", "assert f(10) == 11"])
    assert d4.depth_tier == "STRONG_4PLUS_TESTS" and d4.distinct_calls_probed == 4

    # Router whole-word anti-confusers: substrings inside unrelated words must NOT trigger specialists
    assert _score_adapter_matches("The auditorium serves escargot to guests.") == {}
    dec_oom = route_jepa_x_prompt("The auditorium serves escargot to guests.")
    assert dec_oom.mode == "fallback_swarm"

    # Real domain prompts still route cleanly
    assert "rust_verus_p0" in _score_adapter_matches("Verify this Rust cargo crate with Verus ensures")
    assert "seclm_reviewer_p0" in _score_adapter_matches("Perform a CVE security review and audit")


def test_fastapi_math_pot_and_test_depth_endpoints_and_security() -> None:
    thm = IndexedLean4Theorem(
        item_id="t0",
        source="hivemind_spec",
        file_path="lean4/HiveMindSpec.lean",
        theorem_signature="theorem demo_true : True",
        proof_term=":= by trivial",
        identifiers=frozenset({"demo_true"}),
    )
    app = create_jepa_leanlm_fastapi_app(engine=JepaLeanLMEngine(indexed_theorems=[thm]))
    client = TestClient(app)

    r_ok = client.post(
        "/v2/jepa-x2/gwaya/math-pot-gate",
        json={"response": "Answer: \\boxed{\\frac{3}{2}}", "pot_program": "```python\nfrom fractions import Fraction\nprint(Fraction(6, 4))\n```"},
    )
    assert r_ok.status_code == 200 and r_ok.json()["verdict"] == "VERIFIED"

    r_td = client.post(
        "/v2/jepa-x2/gwaya/test-depth",
        json={"tests": ["assert g(1) == 1", "assert g(2) == 4", "assert g(3) == 9", "assert g(0) == 0"]},
    )
    assert r_td.status_code == 200 and r_td.json()["depth_tier"] == "STRONG_4PLUS_TESTS"

    spec = importlib.util.spec_from_file_location("_test_zsa_pot", REPO_ROOT / "third_party" / "gwaya" / "ast_audit.py")
    assert spec is not None and spec.loader is not None
    zsa = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = zsa
    spec.loader.exec_module(zsa)
    scanner = PRSecurityScanner()
    mod_p = REPO_ROOT / "src" / "hivemind" / "jepa" / "gwaya_math_pot_gate.py"
    txt = mod_p.read_text(encoding="utf-8")
    assert zsa.ZeroStubAudit().audit_python_code(txt).is_clean
    assert scanner.scan_python_ast_security("src/hivemind/jepa/gwaya_math_pot_gate.py", txt) == []


def test_math_pot_gate_require_bwrap_fails_closed_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GWAYA_ALLOW_UNISOLATED", raising=False)
    monkeypatch.setattr("hivemind.jepa.gwaya_sandbox.find_bwrap_binary", lambda _p=None: None)
    v = evaluate_gwaya_math_pot_gate(
        "Answer: \\boxed{42}",
        "```python\nprint(6 * 7)\n```",
        require_bwrap=True,
    )
    assert v.verdict == "UNVERIFIED"
    assert v.accepted is False
    assert v.reason == "sandbox_unavailable"


def test_math_pot_gate_uses_for_python_and_proc_in_bwrap(monkeypatch: pytest.MonkeyPatch) -> None:
    from hivemind.jepa.gwaya_sandbox import SandboxRunResult

    seen: dict[str, object] = {}

    def _capture_sandbox(cmd, **kwargs):
        seen["cmd"] = list(cmd)
        seen.update(kwargs)
        return SandboxRunResult(True, "42\n", "", False, "bwrap", 0, 1.0)

    monkeypatch.setattr("hivemind.jepa.gwaya_sandbox.is_bwrap_available", lambda *_a, **_k: True)
    monkeypatch.setattr("hivemind.jepa.gwaya_sandbox.run_in_gwaya_sandbox", _capture_sandbox)
    v = evaluate_gwaya_math_pot_gate(
        "Answer: \\boxed{42}",
        "```python\nprint(6 * 7)\n```",
    )
    assert v.verdict == "VERIFIED" and v.accepted is True
    assert seen["for_python"] is True
    assert seen["mount_proc"] is True
    assert seen["cmd"][-1] == "pot.py"
