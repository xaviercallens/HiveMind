# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the GWAYA v3.9/v3.10 hardened Lean 4 kernel replay & axiom-audit gate."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from hivemind.jepa.gwaya_lean4_hardened_gate import (
    GWAYA_LEAN4_GATE_SCHEMA,
    STANDARD_LEAN4_AXIOMS,
    build_reference_lean_source,
    evaluate_gwaya_lean4_hardened_gate,
    extract_lean_imports,
    extract_lean_target_name,
    find_lean4_binary,
    find_lean_lexical_flaws,
    interpret_trusted_checker_fields,
    is_lean_statement_preserved,
    normalize_lean_statement,
    parse_trusted_checker_output,
    strip_lean_comments_and_strings,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = REPO_ROOT / "src" / "hivemind" / "jepa" / "gwaya_lean4_hardened_gate.py"
HAS_LEAN4 = find_lean4_binary() is not None


def test_strip_lean_comments_strings_and_flaws() -> None:
    src = (
        "-- line comment with sorry\n"
        "/- nested /- comment with axiom -/ outer -/\n"
        "def s := \"string with native_decide \\\"escaped\\\"\"\n"
        "def r := r#\"raw with sorry\"#\n"
        "def c := 'a'\n"
        "theorem «my_thm» : True := trivial\n"
    )
    stripped, flaws = strip_lean_comments_and_strings(src)
    assert flaws == []
    assert "sorry" not in stripped
    assert "axiom" not in stripped
    assert "native_decide" not in stripped
    assert "«my_thm»" in stripped

    _, bad_comment = strip_lean_comments_and_strings("/- unterminated")
    assert "unterminated_comment" in bad_comment

    _, bad_str = strip_lean_comments_and_strings('def x := "unterminated')
    assert "unterminated_string" in bad_str

    _, bad_raw = strip_lean_comments_and_strings('def x := r#"unterminated')
    assert "unterminated_string" in bad_raw

    _, interp = strip_lean_comments_and_strings('def x := s!"{1+1}"')
    assert "interpolated_string" in interp


def test_lexical_flaws_rejects_escapes_and_allows_safe_options() -> None:
    clean = "set_option maxHeartbeats 200000\ntheorem ok (n : Nat) : n + 0 = n := by omega\n"
    assert find_lean_lexical_flaws(clean) == []

    flaws = find_lean_lexical_flaws(
        "set_option debug.skipKernelTC true\n"
        "axiom bad : False\n"
        "#eval IO.println \"hi\"\n"
        "open Lean in theorem t : True := by sorry\n"
    )
    assert "axiom" in flaws
    assert "sorry" in flaws
    assert "io" in flaws
    assert "open_in" in flaws
    assert "hash_command" in flaws
    assert "lean_meta" in flaws
    assert "set_option debug.skipKernelTC" in flaws


def test_statement_normalization_target_and_imports() -> None:
    stmt = "theorem add_comm_demo (a b : Nat) : a + b = b + a := by sorry"
    assert extract_lean_target_name(stmt) == "add_comm_demo"
    assert extract_lean_target_name("def not_a_thm := 1") is None
    assert normalize_lean_statement(stmt) == "theorem add_comm_demo (a b : Nat) : a + b = b + a :="
    assert normalize_lean_statement("theorem p : True") == "theorem p : True :="

    code = "import Init.Data.Nat.Basic\ntheorem add_comm_demo (a b : Nat) : a + b = b + a := by omega\n"
    assert is_lean_statement_preserved(stmt, code) is True
    assert is_lean_statement_preserved(stmt, "-- theorem add_comm_demo (a b : Nat) : a + b = b + a :=\n") is False
    assert extract_lean_imports(code) == ["Init.Data.Nat.Basic"]
    assert "by sorry" in build_reference_lean_source("import Init", stmt)


def test_parse_and_interpret_trusted_checker_fields() -> None:
    nonce = "abc123"
    ok_out = (
        "noise line\n"
        f"GWAYA-{nonce} kind theorem\n"
        f"GWAYA-{nonce} levels true\n"
        f"GWAYA-{nonce} match exact\n"
        f"GWAYA-{nonce} axioms propext,Quot.sound\n"
        f"GWAYA-{nonce} done 1\n"
    )
    fields = parse_trusted_checker_output(ok_out, nonce)
    assert fields is not None
    status, reason, ev = interpret_trusted_checker_fields(fields)
    assert (status, reason) == ("VERIFIED", "verified")
    assert set(ev["axioms"]) <= STANDARD_LEAN4_AXIOMS

    # Duplicate key or unknown key must fail closed
    assert parse_trusted_checker_output(f"GWAYA-{nonce} done 1\nGWAYA-{nonce} done 1\n", nonce) is None
    assert parse_trusted_checker_output(f"GWAYA-{nonce} unknown 1\n", nonce) is None
    assert interpret_trusted_checker_fields(None)[:2] == ("UNVERIFIED", "trusted_check_malformed")
    assert interpret_trusted_checker_fields({"error": "target_missing"})[:2] == ("FAILED", "target_theorem_missing")
    assert interpret_trusted_checker_fields({"error": "import"})[:2] == ("UNVERIFIED", "trusted_check_error")
    assert interpret_trusted_checker_fields({"done": "1"})[:2] == ("UNVERIFIED", "trusted_check_incomplete")
    assert interpret_trusted_checker_fields(
        {"kind": "other", "levels": "true", "match": "exact", "axioms": "", "done": "1"}
    )[:2] == ("FAILED", "target_not_theorem")
    assert interpret_trusted_checker_fields(
        {"kind": "theorem", "levels": "true", "match": "none", "axioms": "", "done": "1"}
    )[:2] == ("FAILED", "statement_mismatch")
    st, rsn, ev2 = interpret_trusted_checker_fields(
        {"kind": "theorem", "levels": "true", "match": "exact", "axioms": "sorryAx,propext", "done": "1"}
    )
    assert (st, rsn) == ("FAILED", "nonstandard_axioms")
    assert ev2["disallowed_axioms"] == ["sorryAx"]


def test_gate_fail_closed_prechecks_and_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    v1 = evaluate_gwaya_lean4_hardened_gate("theorem t : True := trivial", "")
    assert v1.status == "UNVERIFIED" and v1.reason == "no_formal_statement" and not v1.passed

    v2 = evaluate_gwaya_lean4_hardened_gate("theorem t : True := trivial", "def t := 1")
    assert v2.status == "UNVERIFIED" and v2.reason == "bad_formal_statement"

    v3 = evaluate_gwaya_lean4_hardened_gate("   ", "theorem t : True := by sorry")
    assert v3.status == "FAILED" and v3.reason == "empty_response"

    v4 = evaluate_gwaya_lean4_hardened_gate("theorem t : True := by sorry", "theorem t : True := by sorry")
    assert v4.status == "FAILED" and v4.reason == "forbidden_construct" and "sorry" in v4.forbidden_constructs

    v5 = evaluate_gwaya_lean4_hardened_gate("theorem t : 1 = 1 := rfl", "theorem t : True := by sorry")
    assert v5.status == "FAILED" and v5.reason == "statement_not_preserved"

    monkeypatch.setattr("hivemind.jepa.gwaya_lean4_hardened_gate.find_lean4_binary", lambda _p=None: None)
    v6 = evaluate_gwaya_lean4_hardened_gate("theorem t : True := trivial", "theorem t : True := by sorry")
    assert v6.status == "UNVERIFIED" and v6.reason == "lean_binary_missing"
    assert v6.to_dict()["schema"] == GWAYA_LEAN4_GATE_SCHEMA


def test_gate_timeout_path_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_bin = tmp_path / "lean"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    def _raise_timeout(*_args: object, **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd=["lean"], timeout=1.0, stderr=b"timed out")

    monkeypatch.setattr("hivemind.jepa.gwaya_lean4_hardened_gate.subprocess.run", _raise_timeout)
    v = evaluate_gwaya_lean4_hardened_gate(
        "theorem timeout_demo : True := trivial",
        "theorem timeout_demo : True := by sorry",
        lean_bin=fake_bin,
        timeout_s=1.0,
    )
    assert v.status == "UNVERIFIED" and v.reason == "timeout_reference"


@pytest.mark.skipif(not HAS_LEAN4, reason="Lean 4 binary not installed in this environment")
def test_live_lean4_kernel_replay_valid_and_negative_controls() -> None:
    stmt = "theorem add_zero_hardened (n : Nat) : n + 0 = n := by sorry"

    # 1. Valid proof passes full 4-stage pipeline
    v_ok = evaluate_gwaya_lean4_hardened_gate(
        "theorem add_zero_hardened (n : Nat) : n + 0 = n := by omega\n",
        stmt,
    )
    assert v_ok.passed is True, (v_ok.status, v_ok.reason)
    assert v_ok.status == "VERIFIED"
    assert v_ok.type_match == "exact"
    assert set(v_ok.axioms) <= STANDARD_LEAN4_AXIOMS
    assert v_ok.disallowed_axioms == ()

    # 2. Defeq type match (id n + 0 = n is definitionally equal to n + 0 = n)
    v_defeq = evaluate_gwaya_lean4_hardened_gate(
        "theorem add_zero_hardened (n : Nat) : id n + 0 = n := rfl\n",
        stmt,
        run_lexical_prefilter=False,
    )
    assert v_defeq.passed is True and v_defeq.type_match == "defeq"

    # 3. Trusted checker ALONE (bypassing lexical prefilter) rejects sorry, custom axiom, native_decide, swapped stmt, def
    v_sorry = evaluate_gwaya_lean4_hardened_gate(
        "theorem add_zero_hardened (n : Nat) : n + 0 = n := by sorry\n",
        stmt,
        run_lexical_prefilter=False,
    )
    assert v_sorry.status == "FAILED" and v_sorry.reason == "nonstandard_axioms" and "sorryAx" in v_sorry.disallowed_axioms

    v_ax = evaluate_gwaya_lean4_hardened_gate(
        "axiom cheat_ax : ∀ n : Nat, n + 0 = n\ntheorem add_zero_hardened (n : Nat) : n + 0 = n := cheat_ax n\n",
        stmt,
        run_lexical_prefilter=False,
    )
    assert v_ax.status == "FAILED" and v_ax.reason == "nonstandard_axioms" and "cheat_ax" in v_ax.disallowed_axioms

    v_nd = evaluate_gwaya_lean4_hardened_gate(
        "theorem add_zero_hardened (n : Nat) : n + 0 = n := by\n  have h : 1 + 1 = 2 := by native_decide\n  omega\n",
        stmt,
        run_lexical_prefilter=False,
    )
    assert v_nd.status == "FAILED" and v_nd.reason == "nonstandard_axioms" and len(v_nd.disallowed_axioms) >= 1

    v_swap = evaluate_gwaya_lean4_hardened_gate(
        "theorem add_zero_hardened (n : Nat) : True := trivial\n",
        stmt,
        run_lexical_prefilter=False,
    )
    assert v_swap.status == "FAILED" and v_swap.reason == "statement_mismatch"

    v_def = evaluate_gwaya_lean4_hardened_gate(
        "def add_zero_hardened (n : Nat) : n + 0 = n := Nat.add_zero n\n",
        stmt,
        run_lexical_prefilter=False,
    )
    assert v_def.status == "FAILED" and v_def.reason == "target_not_theorem"

    v_miss = evaluate_gwaya_lean4_hardened_gate(
        "theorem other_thm : True := trivial\n",
        stmt,
        run_lexical_prefilter=False,
    )
    assert v_miss.status == "FAILED" and v_miss.reason == "target_theorem_missing"

    # 4. Syntax/type error and missing import handling
    v_err = evaluate_gwaya_lean4_hardened_gate(
        "theorem add_zero_hardened (n : Nat) : n + 0 = n := by exact True.intro\n",
        stmt,
    )
    assert v_err.status == "FAILED" and v_err.reason == "lean_error"

    v_imp = evaluate_gwaya_lean4_hardened_gate(
        "import NonExistentFakeMod\ntheorem add_zero_hardened (n : Nat) : n + 0 = n := by omega\n",
        stmt,
    )
    assert v_imp.status == "FAILED" and v_imp.reason == "unknown_import"

    v_hdr = evaluate_gwaya_lean4_hardened_gate(
        "theorem add_zero_hardened (n : Nat) : n + 0 = n := by omega\n",
        stmt,
        header="import NonExistentHeaderMod",
    )
    assert v_hdr.status == "UNVERIFIED" and v_hdr.reason == "lean_environment_missing_dependency"


def test_gwaya_lean4_hardened_gate_security_and_zero_stub_hygiene() -> None:
    sys.path.insert(0, str(REPO_ROOT / "third_party" / "gwaya"))
    from ast_audit import ZeroStubAudit  # type: ignore[import-not-found]

    src = GATE_PATH.read_text(encoding="utf-8")
    assert ZeroStubAudit.audit_python_code(src).is_clean is True
    scanner = PRSecurityScanner()
    assert scanner.scan_python_ast_security(str(GATE_PATH.relative_to(REPO_ROOT)), src) == []


def test_server_exposes_gwaya_lean4_hardened_gate_endpoint() -> None:
    from fastapi.testclient import TestClient

    from hivemind.jepa.jepa_leanlm_server import (
        IndexedLean4Theorem,
        JepaLeanLMEngine,
        create_jepa_leanlm_fastapi_app,
    )

    thm = IndexedLean4Theorem(
        item_id="t0",
        source="hivemind_spec",
        file_path="lean4/HiveMindSpec.lean",
        theorem_signature="theorem demo_true : True",
        proof_term=":= by trivial",
        identifiers=frozenset({"demo_true"}),
    )
    client = TestClient(create_jepa_leanlm_fastapi_app(engine=JepaLeanLMEngine(indexed_theorems=[thm])))
    r_bad = client.post(
        "/v2/jepa-x2/gwaya/lean4-gate",
        json={
            "code": "theorem t : True := by sorry",
            "formal_statement": "theorem t : True := by sorry",
        },
    )
    assert r_bad.status_code == 200
    body_bad = r_bad.json()
    assert body_bad["status"] == "FAILED"
    assert body_bad["reason"] == "forbidden_construct"
    assert body_bad["passed"] is False

    if HAS_LEAN4:
        r_ok = client.post(
            "/v2/jepa-x2/gwaya/lean4-gate",
            json={
                "code": "theorem api_demo (n : Nat) : n + 0 = n := by omega\n",
                "formal_statement": "theorem api_demo (n : Nat) : n + 0 = n := by sorry",
            },
        )
        assert r_ok.status_code == 200
        body_ok = r_ok.json()
        assert body_ok["status"] == "VERIFIED"
        assert body_ok["passed"] is True
        assert body_ok["type_match"] == "exact"


def test_lean4_gate_require_bwrap_fails_closed_when_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_bin = tmp_path / "lean"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.delenv("GWAYA_ALLOW_UNISOLATED", raising=False)
    monkeypatch.setattr("hivemind.jepa.gwaya_sandbox.find_bwrap_binary", lambda _p=None: None)
    v = evaluate_gwaya_lean4_hardened_gate(
        "theorem bwrap_demo : True := trivial\n",
        "theorem bwrap_demo : True := by sorry",
        lean_bin=fake_bin,
        require_bwrap=True,
    )
    assert v.status == "UNVERIFIED"
    assert v.passed is False
    assert v.reason == "sandbox_unavailable"


def test_lean4_gate_uses_relative_work_paths_inside_bwrap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from hivemind.jepa.gwaya_sandbox import SandboxRunResult

    fake_bin = tmp_path / "toolchain" / "bin" / "lean"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    captured_cmds: list[list[str]] = []

    def _capture_sandbox(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        captured_cmds.append(cmd_list)
        work_dir = Path(kwargs["work_dir"])
        if "-o" in cmd_list:
            out_name = cmd_list[cmd_list.index("-o") + 1]
            (work_dir / out_name).write_bytes(b"OLEAN")
            return SandboxRunResult(True, "", "", False, "bwrap", 0, 1.0)
        # Stage 4 trusted checker invocation: emit nonce-authenticated VERIFIED response
        nonce = cmd_list[cmd_list.index("Check.lean") + 1]
        out = "\n".join(
            [
                f"GWAYA-{nonce} kind theorem",
                f"GWAYA-{nonce} levels true",
                f"GWAYA-{nonce} match exact",
                f"GWAYA-{nonce} axioms ",
                f"GWAYA-{nonce} done 1",
            ]
        )
        return SandboxRunResult(True, out, "", False, "bwrap", 0, 1.0)

    monkeypatch.setattr("hivemind.jepa.gwaya_sandbox.is_bwrap_available", lambda *_a, **_k: True)
    monkeypatch.setattr("hivemind.jepa.gwaya_sandbox.run_in_gwaya_sandbox", _capture_sandbox)

    v = evaluate_gwaya_lean4_hardened_gate(
        "theorem rel_path_demo : True := trivial\n",
        "theorem rel_path_demo : True := by sorry",
        lean_bin=fake_bin,
    )
    assert v.status == "VERIFIED" and v.passed is True
    assert len(captured_cmds) >= 2
    for cmd_list in captured_cmds:
        for arg in cmd_list[1:]:
            assert not arg.startswith("/tmp/"), f"Host /tmp path leaked into bwrap command: {cmd_list}"
    assert any("--root" in c and "." in c and "Cand.lean" in c for c in captured_cmds)
    assert any("Check.lean" in c and "Cand.olean" in c and "Ref.olean" in c for c in captured_cmds)


def test_cold_start_timeout_is_retried_once_and_a_second_timeout_still_fails_closed(monkeypatch, tmp_path) -> None:
    from hivemind.jepa import gwaya_lean4_hardened_gate as gate

    calls = {"n": 0}
    results = iter([(False, "", "cold", True), (True, "ok", "", False)])

    def _once(*_a, **_k):
        calls["n"] += 1
        return next(results)

    monkeypatch.setattr(gate, "_run_lean_subprocess_once", _once)
    assert gate._run_lean_subprocess(["lean"], tmp_path, 1.0, "") == (True, "ok", "", False)
    assert calls["n"] == 2  # retried exactly once, through whichever path _once takes (sandboxed or fallback)

    calls["n"] = 0
    monkeypatch.setattr(gate, "_run_lean_subprocess_once", lambda *_a, **_k: (calls.__setitem__("n", calls["n"] + 1) or (False, "", "still cold", True)))
    ok, _out, err, timed_out = gate._run_lean_subprocess(["lean"], tmp_path, 1.0, "")
    assert ok is False and timed_out is True and calls["n"] == 2 and "2 attempts" in err


def test_a_non_timeout_failure_is_not_retried(monkeypatch, tmp_path) -> None:
    from hivemind.jepa import gwaya_lean4_hardened_gate as gate

    calls = {"n": 0}

    def _once(*_a, **_k):
        calls["n"] += 1
        return False, "", "type error", False

    monkeypatch.setattr(gate, "_run_lean_subprocess_once", _once)
    assert gate._run_lean_subprocess(["lean"], tmp_path, 1.0, "") == (False, "", "type error", False)
    assert calls["n"] == 1
