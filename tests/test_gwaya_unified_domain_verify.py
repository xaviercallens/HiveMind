# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the unified GWAYA domain verification dispatcher and FastAPI /v2/jepa-x2/gwaya/verify endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from hivemind.jepa.gwaya_jepa_x2_bridge import (
    GWAYA_DOMAIN_VERIFY_SCHEMA,
    evaluate_gwaya_domain_gate,
)
from hivemind.jepa.gwaya_lean4_hardened_gate import find_lean4_binary
from hivemind.jepa.jepa_leanlm_server import (
    IndexedLean4Theorem,
    JepaLeanLMEngine,
    create_jepa_leanlm_fastapi_app,
)

HAS_LEAN4 = find_lean4_binary() is not None


def _make_client(cascade_log: Path) -> TestClient:
    thm = IndexedLean4Theorem(
        item_id="t0",
        source="hivemind_spec",
        file_path="lean4/HiveMindSpec.lean",
        theorem_signature="theorem demo_true : True",
        proof_term=":= by trivial",
        identifiers=frozenset({"demo_true"}),
    )
    app = create_jepa_leanlm_fastapi_app(
        engine=JepaLeanLMEngine(indexed_theorems=[thm]),
        cascade_log_path=cascade_log,
    )
    return TestClient(app)


def test_unified_domain_gate_math_python_rust_and_cascade(tmp_path: Path) -> None:
    log_path = tmp_path / "cascade.jsonl"

    # 1. Math PoT gate: verified + logged as open_weight_t1
    r_math = evaluate_gwaya_domain_gate(
        "math",
        "Therefore the value is \\boxed{3/2}.",
        pot_program="```python\nfrom fractions import Fraction\nprint(Fraction(6, 4))\n```",
        cascade_log_path=log_path,
        task_id="math_01",
        turn=1,
        tier="gwaya-lite-3b",
    )
    assert r_math["schema"] == GWAYA_DOMAIN_VERIFY_SCHEMA
    assert r_math["accepted"] is True
    assert r_math["escalate_to_frontier"] is False
    assert r_math["gate_kind"] == "gwaya_v35_math_pot"
    assert r_math["cascade_logged"] is True

    # 2. Python Stage-0 + A17 visible test-depth rejection (shallow tests -> reject & escalate)
    py_code = "def add(a: int, b: int) -> int:\n    return a + b\n"
    r_shallow = evaluate_gwaya_domain_gate(
        "python",
        py_code,
        expected_signature="def add(a: int, b: int) -> int",
        oracle_passed=True,
        visible_tests=["assert add(1, 2) == 3"],
        recommended_min_asserts=4,
        cascade_log_path=log_path,
        task_id="py_shallow",
        turn=2,
    )
    assert r_shallow["accepted"] is False
    assert r_shallow["verdict"] == "REJECTED_SHALLOW_TESTS"
    assert r_shallow["escalate_to_frontier"] is True
    assert r_shallow["test_depth"]["sufficient_depth"] is False

    # 3. Python Stage-0 + deep tests (>= 4 asserts) passes
    r_deep = evaluate_gwaya_domain_gate(
        "py",
        py_code,
        expected_signature="def add(a: int, b: int) -> int",
        oracle_passed=True,
        visible_tests=[
            "assert add(0, 0) == 0",
            "assert add(1, 2) == 3",
            "assert add(-5, 5) == 0",
            "assert add(100, -1) == 99",
        ],
        recommended_min_asserts=4,
    )
    assert r_deep["accepted"] is True and r_deep["test_depth"]["sufficient_depth"] is True

    # 4. Rust/Verus Stage-0 gate
    r_rust = evaluate_gwaya_domain_gate(
        "rust_verus",
        "pub fn double(x: u64) -> u64 { x * 2 }\n",
        expected_signature="pub fn double",
        oracle_passed=True,
    )
    assert r_rust["accepted"] is True and r_rust["gate_kind"] == "gwaya_stage0_ast_and_oracle"

    # 5. Lean 4 sorry rejected fail-closed
    r_lean_bad = evaluate_gwaya_domain_gate(
        "lean4",
        "theorem demo : True := by sorry",
        formal_statement="theorem demo : True := by sorry",
    )
    assert r_lean_bad["accepted"] is False
    assert r_lean_bad["gate_kind"] == "gwaya_v39_lean4_kernel_replay"

    # 6. Unsupported domain fails closed
    with pytest.raises(ValueError, match="Unsupported GWAYA verify domain"):
        evaluate_gwaya_domain_gate("cobol", "DISPLAY 'HI'")


def test_unified_verify_fastapi_endpoint_and_cascade_summary(tmp_path: Path) -> None:
    log_path = tmp_path / "server_cascade.jsonl"
    client = _make_client(log_path)

    # Verified math call logged automatically
    r1 = client.post(
        "/v2/jepa-x2/gwaya/verify",
        json={
            "domain": "math",
            "candidate": "Result: \\boxed{42}",
            "pot_program": "```python\nprint(6 * 7)\n```",
            "record_cascade": True,
            "task_id": "srv_math_1",
            "turn": 1,
            "tier": "gwaya-lite-3b",
        },
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["accepted"] is True and b1["cascade_logged"] is True

    # Rejected Lean 4 sorry call logged as frontier escalation
    r2 = client.post(
        "/v2/jepa-x2/gwaya/verify",
        json={
            "domain": "lean4",
            "candidate": "theorem bad : True := by sorry",
            "formal_statement": "theorem bad : True := by sorry",
            "record_cascade": True,
            "task_id": "srv_lean_bad",
            "turn": 2,
        },
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["accepted"] is False and b2["escalate_to_frontier"] is True and b2["cascade_logged"] is True

    # Live cascade summary reflects 1 local + 1 frontier = 50%
    rs = client.get("/v2/jepa-x2/cascade/summary")
    assert rs.status_code == 200
    summary = rs.json()
    assert summary["total"] == 2
    assert summary["open_weight_count"] == 1
    assert summary["frontier_count"] == 1

    # Invalid domain returns 422
    r_bad = client.post(
        "/v2/jepa-x2/gwaya/verify",
        json={"domain": "unknown_lang", "candidate": "x = 1"},
    )
    assert r_bad.status_code == 422

    if HAS_LEAN4:
        r_l4 = client.post(
            "/v2/jepa-x2/gwaya/verify",
            json={
                "domain": "lean4",
                "candidate": "theorem unified_ok (n : Nat) : n + 0 = n := by omega\n",
                "formal_statement": "theorem unified_ok (n : Nat) : n + 0 = n := by sorry",
            },
        )
        assert r_l4.status_code == 200 and r_l4.json()["accepted"] is True


def test_gwaya_sandbox_status_endpoint_and_require_bwrap_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path / "sbx_cascade.jsonl")

    # Read-only status without running probes
    r_stat = client.get("/v2/jepa-x2/gwaya/sandbox-status")
    assert r_stat.status_code == 200
    body = r_stat.json()
    assert body["schema"] == "hivemind.jepa_x2.gwaya_sandbox_status/1"
    assert body["protected_t4_prefix"] == "/opt/hivemind/t4"
    assert body["probes"] is None

    # Status with live containment probes enabled
    r_probes = client.get("/v2/jepa-x2/gwaya/sandbox-status?run_probes=true")
    assert r_probes.status_code == 200
    assert r_probes.json()["probes"]["all_passed"] is True

    # Forwarding require_bwrap=True fails closed when bwrap is absent
    monkeypatch.delenv("GWAYA_ALLOW_UNISOLATED", raising=False)
    monkeypatch.setattr("hivemind.jepa.gwaya_sandbox.find_bwrap_binary", lambda _p=None: None)
    r_req = client.post(
        "/v2/jepa-x2/gwaya/verify",
        json={
            "domain": "math",
            "candidate": "Result: \\boxed{42}",
            "pot_program": "```python\nprint(6 * 7)\n```",
            "require_bwrap": True,
        },
    )
    assert r_req.status_code == 200
    jb = r_req.json()
    assert jb["accepted"] is False
    assert jb["verdict"] == "UNVERIFIED"
    assert jb["detail"]["reason"] == "sandbox_unavailable"
