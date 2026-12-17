# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for live Open-Weight vs Frontier cascade telemetry helpers, gwaya_lite hook, and FastAPI routes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient
import pytest

from hivemind.jepa.cascade_telemetry import (
    CASCADE_EVENT_SCHEMA,
    CASCADE_LOG_ENV_VAR,
    CASCADE_TELEMETRY_SCHEMA,
    append_cascade_event,
    classify_failure_bucket,
    read_cascade_summary,
    resolve_cascade_log_path,
)
from hivemind.jepa.jepa_leanlm_server import (
    IndexedLean4Theorem,
    JepaLeanLMEngine,
    create_jepa_leanlm_fastapi_app,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cascade_telemetry_helpers_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_file = tmp_path / "events.jsonl"
    monkeypatch.setenv(CASCADE_LOG_ENV_VAR, str(log_file))
    assert resolve_cascade_log_path() == log_file.resolve()

    # Empty log summary is honest (instrumented_live=False)
    empty = read_cascade_summary()
    assert empty["schema"] == CASCADE_TELEMETRY_SCHEMA
    assert empty["total"] == 0
    assert empty["instrumented_live"] is False

    # Protected T4 directory refusal
    with pytest.raises(ValueError, match="protected"):
        resolve_cascade_log_path("/opt/hivemind/t4/events.jsonl")

    # Failure bucket classifier
    assert classify_failure_bucket("timed out after 10s") == "timeout_or_truncation"
    assert classify_failure_bucket("found <|im_end|> chatml loop") == "chatml_degeneration"
    assert classify_failure_bucket("placeholder pass_only") == "stub_or_sorry_violation"
    assert classify_failure_bucket("SyntaxError: invalid syntax") == "syntax_or_parse_error"
    assert classify_failure_bucket("ModuleNotFoundError: nope") == "import_or_api_hallucination"
    assert classify_failure_bucket("E0382 borrow of moved value") == "rust_borrow_or_trait_fail"
    assert classify_failure_bucket("unsolved goals in tactic") == "lean_tactic_or_type_fail"
    assert classify_failure_bucket("AssertionError: 1 != 2") == "math_or_assertion_fail"
    assert classify_failure_bucket(None) == "math_or_assertion_fail"

    # Append 3 events (t1 metadata-only, t2 with trace, frontier escalation)
    e1 = append_cascade_event(task_id="t1", domain="python", resolved_by="open_weight_t1", oracle_verified=True, tier="1.5b")
    assert e1["schema"] == CASCADE_EVENT_SCHEMA
    assert e1["source"] == "local_student_verified"
    assert "prompt" not in e1

    e2 = append_cascade_event(
        task_id="t2",
        domain="rust_verus",
        resolved_by="open_weight_t2",
        oracle_verified=True,
        turn1_failure_bucket="rust_borrow_or_trait_fail",
        prompt="Write inc",
        failed_code="fn inc(x: u64) -> u64 { x }",
        verified_code="fn inc(x: u64) -> u64 { x + 1 }",
        verifier_stderr="postcondition failed",
        include_trace=True,
    )
    assert e2["verified_code"].endswith("x + 1 }")
    assert e2["failure_bucket"] == "rust_borrow_or_trait_fail"

    # Unverified local event defaults to local_student
    e3 = append_cascade_event(task_id="t3", domain="python", resolved_by="open_weight_t1", oracle_verified=False)
    assert e3["source"] == "local_student"

    # Frontier escalation with explicit teacher_verified source
    e4 = append_cascade_event(
        task_id="t4",
        domain="lean4",
        resolved_by="frontier",
        oracle_verified=True,
        source="teacher_verified",
        turn2_failure_bucket="lean_tactic_or_type_fail",
    )
    assert e4["source"] == "teacher_verified"

    summary = read_cascade_summary(log_file)
    assert summary["instrumented_live"] is True
    assert summary["total"] == 4
    assert summary["open_weight_count"] == 3
    assert summary["frontier_count"] == 1
    assert summary["oracle_verified_count"] == 3
    assert summary["trace_pair_count"] == 1
    assert sum(summary["retraining_sampling_weights"].values()) == pytest.approx(1.0)

    # Default repo path resolves without touching /opt/hivemind/t4
    monkeypatch.delenv(CASCADE_LOG_ENV_VAR, raising=False)
    assert resolve_cascade_log_path().as_posix().endswith("artifacts/telemetry/openweight_cascade_events.jsonl")

    # Negative validation controls
    with pytest.raises(ValueError, match="task_id"):
        append_cascade_event(task_id=" ", domain="python", resolved_by="open_weight_t1", log_path=log_file)
    with pytest.raises(ValueError, match="resolved_by"):
        append_cascade_event(task_id="x", domain="python", resolved_by="bad", log_path=log_file)
    with pytest.raises(ValueError, match="failure bucket"):
        append_cascade_event(task_id="x", domain="python", resolved_by="open_weight_t1", turn1_failure_bucket="nope", log_path=log_file)
    with pytest.raises(ValueError, match="wave"):
        append_cascade_event(task_id="x", domain="python", resolved_by="open_weight_t1", wave=0, log_path=log_file)
    with pytest.raises(ValueError, match="source"):
        append_cascade_event(task_id="x", domain="python", resolved_by="open_weight_t1", source="bad", log_path=log_file)


def test_gwaya_lite_opt_in_cascade_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("_test_gwaya_lite_mod", REPO_ROOT / "scripts" / "gwaya_lite.py")
    assert spec is not None and spec.loader is not None
    gl = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gl
    spec.loader.exec_module(gl)

    class _SeqClient:
        def __init__(self, replies: list[str]) -> None:
            self._replies = list(replies)
            self._i = 0

        def chat(self, model: str, messages: Any, opts: Any, keep_alive: str) -> dict[str, Any]:
            txt = self._replies[min(self._i, len(self._replies) - 1)]
            self._i += 1
            return {"text": txt, "eval_count": 5, "prompt_eval_count": 10, "total_duration": 1000, "load_duration": 0}

    class _NoopResidency:
        def ensure(self, tier: str, ctx: int) -> None:
            return None

        def unload_all(self) -> list[str]:
            return []

    def _gate_fn(code: str, tests: Any) -> Any:
        if "return x + 1" in code:
            return gl.gate_mod.GateResult(verdict=gl.gate_mod.ACCEPTED)
        return gl.gate_mod.GateResult(verdict="REJECTED_TESTS", test_error="AssertionError: expected 2")

    log_path = tmp_path / "gwaya_cascade.jsonl"
    # Disabled by default -> no file created
    a_off = gl.Assistant(_SeqClient(["```python\ndef f(x):\n    return x + 1\n```"]), ladder=("1.5b",), residency=_NoopResidency())
    monkeypatch.setattr(a_off, "_gate", _gate_fn)
    assert a_off.solve("add one", tests=["assert f(1) == 2"]).verdict == gl.VERIFIED
    assert not log_path.exists()

    # Enabled, first-try pass -> open_weight_t1, no trace when log_traces=False
    a_t1 = gl.Assistant(_SeqClient(["```python\ndef f(x):\n    return x + 1\n```"]), ladder=("1.5b",), residency=_NoopResidency(), cascade_log=log_path)
    monkeypatch.setattr(a_t1, "_gate", _gate_fn)
    assert a_t1.solve("add one", tests=["assert f(1) == 2"]).verdict == gl.VERIFIED

    # Enabled, fail then pass -> open_weight_t2 with trace when log_traces=True
    a_t2 = gl.Assistant(
        _SeqClient(["```python\ndef f(x):\n    return x\n```", "```python\ndef f(x):\n    return x + 1\n```"]),
        ladder=("1.5b",),
        residency=_NoopResidency(),
        cascade_log=log_path,
        log_traces=True,
    )
    monkeypatch.setattr(a_t2, "_gate", _gate_fn)
    assert a_t2.solve("add one repair", tests=["assert f(1) == 2"]).verdict == gl.VERIFIED

    # Enabled, always fails -> frontier escalation
    a_fail = gl.Assistant(_SeqClient(["```python\ndef f(x):\n    return x - 1\n```"]), ladder=("1.5b",), max_rounds=1, residency=_NoopResidency(), cascade_log=log_path, log_traces=True)
    monkeypatch.setattr(a_fail, "_gate", _gate_fn)
    assert a_fail.solve("add one fail", tests=["assert f(1) == 2"]).verdict == gl.FAILED

    rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["resolved_by"] for r in rows] == ["open_weight_t1", "open_weight_t2", "frontier"]
    assert rows[0]["oracle_verified"] is True and "prompt" not in rows[0]
    assert rows[1]["oracle_verified"] is True and rows[1]["source"] == "local_student_verified" and "verified_code" in rows[1]
    assert rows[2]["source"] == "frontier_escalation" and rows[2]["turn2_failure_bucket"] == "math_or_assertion_fail"

    # Protected /opt/hivemind/t4 path silently refused (no write attempt)
    a_prot = gl.Assistant(_SeqClient(["```python\ndef f(x):\n    return x + 1\n```"]), ladder=("1.5b",), residency=_NoopResidency(), cascade_log=Path("/opt/hivemind/t4/blocked.jsonl"))
    monkeypatch.setattr(a_prot, "_gate", _gate_fn)
    assert a_prot.solve("add one prot", tests=["assert f(1) == 2"]).verdict == gl.VERIFIED

    # Summary helper ingests the exact JSONL written by gwaya_lite.py
    summary = read_cascade_summary(log_path)
    assert summary["total"] == 3 and summary["open_weight_count"] == 2 and summary["frontier_count"] == 1


def test_jepa_x2_cascade_fastapi_endpoints_and_security(tmp_path: Path) -> None:
    thm = IndexedLean4Theorem(
        item_id="t0",
        source="hivemind_spec",
        file_path="lean4/HiveMindSpec.lean",
        theorem_signature="theorem demo_true : True",
        proof_term=":= by trivial",
        identifiers=frozenset({"demo_true"}),
    )
    log_path = tmp_path / "server_cascade.jsonl"
    app = create_jepa_leanlm_fastapi_app(engine=JepaLeanLMEngine(indexed_theorems=[thm]), cascade_log_path=log_path)
    client = TestClient(app)

    r0 = client.get("/v2/jepa-x2/cascade/summary")
    assert r0.status_code == 200 and r0.json()["total"] == 0

    r1 = client.post(
        "/v2/jepa-x2/cascade/record",
        json={"task_id": "srv-1", "domain": "lean4", "resolved_by": "open_weight_t1", "oracle_verified": True},
    )
    assert r1.status_code == 200 and r1.json()["source"] == "local_student_verified"

    r_bad = client.post(
        "/v2/jepa-x2/cascade/record",
        json={"task_id": "srv-bad", "domain": "lean4", "resolved_by": "invalid_resolver"},
    )
    assert r_bad.status_code == 422

    r2 = client.get("/v2/jepa-x2/cascade/summary")
    assert r2.status_code == 200 and r2.json()["total"] == 1 and r2.json()["open_weight_ratio"] == 1.0

    # AST security hygiene on our new module
    scanner = PRSecurityScanner()
    mod_path = REPO_ROOT / "src" / "hivemind" / "jepa" / "cascade_telemetry.py"
    assert scanner.scan_python_ast_security("src/hivemind/jepa/cascade_telemetry.py", mod_path.read_text(encoding="utf-8")) == []
