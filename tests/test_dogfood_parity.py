# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests of scripts/hivemind_dogfood_parity.py: request shapes, recorder, selection, analysis, and one real three-process stack on a stub."""

from __future__ import annotations

import importlib.util
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("hivemind_dogfood_parity", ROOT / "scripts/hivemind_dogfood_parity.py")
assert _SPEC is not None and _SPEC.loader is not None
parity = importlib.util.module_from_spec(_SPEC)
sys.modules["hivemind_dogfood_parity"] = parity
_SPEC.loader.exec_module(parity)

REQ = parity.LoopRequest(system="s", user="u", seed=7)


# --- request shapes ----------------------------------------------------------------------------------------------------


def test_native_payload_is_the_loops_own_request() -> None:
    assert parity.native_payload(REQ, "m") == {
        "model": "m",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        "stream": False,
        "keep_alive": "10m",
        "options": {"num_ctx": 8192, "num_predict": 2048, "temperature": 0.2, "seed": 7},
        "think": False,
    }


def test_openai_payload_sends_top_p_and_effort_only_when_asked() -> None:
    plain = parity.openai_payload(REQ, "m", effort=None)
    assert "top_p" not in plain and "reasoning_effort" not in plain
    full = parity.openai_payload(REQ, "m", top_p=0.95)
    assert (full["top_p"], full["reasoning_effort"], full["max_tokens"]) == (0.95, "none", 2048)


def test_prompt_hash_and_seal_are_stable() -> None:
    assert parity.prompt_hash("a", "b") == parity.sha256_text("a\n\x00\nb")
    doc = {"b": 1, "a": [2]}
    sealed = {**doc, "receipt_sha256": parity.seal(doc)}
    assert parity.seal(sealed) == sealed["receipt_sha256"] != parity.seal({**doc, "b": 2})


# --- recorder ----------------------------------------------------------------------------------------------------------


def test_recorder_records_forwards_and_streams() -> None:
    stub = parity.Recorder()
    tap = parity.Recorder(upstream=stub.url)
    try:
        body = {"model": "qwen3.5:9b", "messages": [], "stream": False}
        assert httpx.post(tap.url + "/v1/chat/completions", json=body, timeout=10).json()["usage"]["prompt_tokens"] == 1234
        assert tap.posts()[0].body == stub.posts()[0].body == body
        assert parity.normalise("openai", tap.posts()[0])["completion_tokens"] == 7
        text = httpx.post(stub.url + "/v1/chat/completions", json={**body, "stream": True}, timeout=10).text
        assert text.count("piece") == 10 and "[DONE]" in text
        assert httpx.get(tap.url + "/api/ps", timeout=10).json()["models"][0]["name"] == "qwen3.5:9b"
    finally:
        tap.close()
        stub.close()


def test_stub_notices_a_client_that_hangs_up() -> None:
    stub = parity.Recorder(script=parity.StubScript(delay_s=5.0))
    try:
        with pytest.raises(httpx.ReadTimeout):
            httpx.post(stub.url + "/v1/chat/completions", json={"model": "m"}, timeout=0.3)
        deadline = time.monotonic() + 3
        while stub.posts()[0].client_gone_after_s is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert stub.posts()[0].client_gone_after_s is not None and not stub.posts()[0].finished_work
    finally:
        stub.close()


def test_normalise_reads_both_ollama_shapes() -> None:
    native = parity.Exchange("POST", "/api/chat", {}, 0.0, response={"message": {"content": "x", "thinking": "t"}, "prompt_eval_count": 3,
                                                                     "eval_count": 2, "done_reason": "length"})
    compat = parity.Exchange("POST", "/v1/chat/completions", {}, 0.0, response={
        "choices": [{"message": {"content": "x", "reasoning": "t"}, "finish_reason": "length"}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
    assert parity.normalise("native", native) == parity.normalise("openai", compat)


# --- parameters, selection, analysis -----------------------------------------------------------------------------------


def test_parameter_table_names_what_happened() -> None:
    rows = {r["parameter"]: r for r in parity.parameter_table({"seed": 1, "think": False, "model": "a"}, {"seed": 1, "model": "b", "max_tokens": 5},
                                                              {"seed": 1, "model": "b", "max_tokens": 5})}
    assert [rows[p]["gateway"] for p in ("seed", "think", "model", "max_tokens", "top_p")] == ["kept", "dropped", "changed", "added", "absent"]
    assert {r["shield"] for r in rows.values()} == {"kept"}


def _draw(task: str, attempt: int, tokens: int) -> dict[str, Any]:
    return {"task_id": task, "attempt": attempt, "prompt_tokens": tokens, "completion_tokens": 0}


def test_choose_takes_the_longest_once_per_task_then_hash_order() -> None:
    draws = [_draw("a", 1, 10), _draw("a", 2, 99), _draw("b", 2, 98), _draw("b", 1, 97), *(_draw(t, 1, 1) for t in "cdefg")]
    picked = parity.choose(draws, longest=2, by_hash=3)
    assert [(p["task_id"], p["attempt"]) for p in picked[-2:]] == [("a", 2), ("b", 2)]
    expected = sorted("cdefg", key=lambda t: parity.sha256_text(parity.SELECTION_SALT + t))[:3]
    assert [p["task_id"] for p in picked[:3]] == expected


def _run_dir(tmp_path: Path, *, tamper: bool = False) -> Path:
    rows = [{"id": "T1", "set": "main"}, {"id": "ANCHOR", "set": "anchor"}]
    (tmp_path / "tasks.frozen.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "prompts/T1").mkdir(parents=True)
    (tmp_path / "draws/T1").mkdir(parents=True)
    (tmp_path / "prompts/T1/a1.txt").write_text("other" if tamper else "u")
    (tmp_path / "draws/T1/a1-c0.json").write_text(json.dumps({
        "seed": 7, "temperature": 0.2, "num_ctx": 8192, "num_predict": 2048, "prompt_sha256": parity.prompt_hash("s", "u"),
        "tokens": {"prompt": 5, "completion": 6}, "done_reason": "stop", "text": "secret answer"}))
    return tmp_path


def test_load_draws_skips_anchors_and_checks_the_prompt_hash(tmp_path: Path) -> None:
    draws = parity.load_draws(_run_dir(tmp_path), "s")
    assert [d["task_id"] for d in draws] == ["T1"]
    public = json.dumps(parity.public_selection(draws))
    assert "secret answer" not in public and '"user"' not in public
    with pytest.raises(ValueError, match="does not match"):
        parity.load_draws(_run_dir(tmp_path / "x", tamper=True) if (tmp_path / "x").mkdir() is None else tmp_path, "s")


def _row(arm: str, item: str, text: str, **extra: Any) -> dict[str, Any]:
    return {"arm": arm, "item": item, "route": "native", "status": 200, "text": text, "thinking": "", "prompt_tokens": 10, "completion_tokens": 2,
            "finish": "stop", "context": 8192, "client_s": 1.0, "model_server_s": 0.9, **extra}


def test_analysis_leaves_out_prompts_that_fail_the_control_and_publishes_no_text() -> None:
    prompts = [{"task_id": t, "attempt": 1, "stored_text": "one", "prompt_tokens": 10, "completion_tokens": 2, "stored_done_reason": "stop"} for t in "xy"]
    hive = {"route": "hivemind", "price_per_1k": 0.5, "charged_hmt": 0.006, "client_usage": {"prompt_tokens": 10, "completion_tokens": 2}}
    rows = [_row("A1", "x:a1", "one"), _row("A2", "x:a1", "one"), _row("A1", "y:a1", "one"), _row("A2", "y:a1", "two"),
            _row("B", "x:a1", "one"), _row("B", "y:a1", "zzz"), _row("C_fix", "x:a1", "onE", **hive),
            {"arm": "C_fix:ledger", "item": "ledger", "ledger_ok": True, "before": {"consumer": 1.0}, "after": {"consumer": 0.994, "conservation_error": 0.0}}]
    out = parity.analyse(rows, prompts)
    assert (out["control_A1_A2"]["equal"], out["stable_items"]) == (1, 1)
    assert (out["A1_vs_B"]["n"], out["A1_vs_B"]["equal"]) == (1, 1)
    assert out["B_vs_C_fix"]["detail"][0]["first_difference"] == 2
    assert out["metering"][0]["equal"] and out["metering"][0]["charge_matches"]
    assert out["overhead_ms"] == [100.0] and out["ledger"]["C_fix"]["charged_hmt"] == 0.006
    assert '"onE"' not in json.dumps(out) and '"text"' not in json.dumps(out["requests"])


def test_first_difference() -> None:
    assert parity.first_difference("ab", "ab") is None
    assert parity.first_difference("ab", "ac") == 1
    assert parity.first_difference("ab", "abc") == 2


def test_long_prompt_starts_with_the_code_word_and_is_long() -> None:
    text = parity.long_prompt()
    assert text.index(parity.CODE_WORD) < 40 and text.count(parity.CODE_WORD) == 1 and len(text) > 20_000


def test_guard_stops_below_the_floor_and_after_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    guard = parity.GpuGuard("http://unused", "m", deadline=time.monotonic() + 60)
    monkeypatch.setattr(guard, "loaded", lambda server=None: [{"name": "m"}])
    guard.check()
    guard.must_be_empty = ("http://service",)
    with pytest.raises(parity.Aborted, match="another model"):
        guard.check()
    guard.must_be_empty = ()
    monkeypatch.setattr(guard, "loaded", lambda server=None: [{"name": "other"}])
    with pytest.raises(parity.Aborted, match="another model"):
        guard.check()
    guard.min_free_mib = 4_299
    with pytest.raises(parity.Aborted, match="free VRAM"):
        guard.check()
    late = parity.GpuGuard("http://unused", "m", deadline=time.monotonic() - 1)
    with pytest.raises(parity.Aborted, match="time limit"):
        late.check()


RECEIPT = ROOT / "artifacts/experiments/E_DOGFOOD_PARITY_2026-12-27.json"
PROTOCOL = ROOT / "docs/DOGFOOD_PARITY_PROTOCOL_2026-12-27.md"


def test_build_receipt_seals_the_parts_and_leaves_out_every_text(tmp_path: Path) -> None:
    prompt = {**{k: 0 for k in parity.PUBLIC_FIELDS}, "task_id": "x", "attempt": 1, "stored_text": "private stored", "user": "private prompt",
              "stored_done_reason": "stop"}
    texts = {"prompts": json.dumps(prompt) + "\n", "rows": json.dumps(_row("A1", "x:a1", "private answer")) + "\n", "meta": '{"note": "n"}'}
    for name in ("summary", "params_main", "params_fix", "failures", "protocol", "system"):
        texts[name] = "{}"
    paths = {name: tmp_path / name for name in texts}
    for name, text in texts.items():
        paths[name].write_text(text)
    out = tmp_path / "out.json"
    argv = ["receipt", "--out", str(out), "--gpu-summary", str(paths["summary"]), "--system-file", str(paths["system"])]
    for name in ("prompts", "rows", "meta", "protocol", "params_main", "params_fix", "failures"):
        argv += [f"--{name.replace('_', '-')}", str(paths[name])]
    assert parity.main(argv) == 0
    receipt = json.loads(out.read_text())
    assert receipt["receipt_sha256"] == parity.seal(receipt) and receipt["note"] == "n"
    assert "private" not in json.dumps({k: v for k, v in receipt.items() if k != "inputs_sha256"})


def test_the_published_receipt_is_sealed_and_says_what_the_page_says() -> None:
    receipt = json.loads(RECEIPT.read_text())
    assert receipt["receipt_sha256"] == parity.seal(receipt)
    assert receipt["inputs_sha256"]["protocol"] == parity.hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    gpu = receipt["gpu"]
    equal = {k: (v["equal"], v["n"]) for k, v in gpu.items() if isinstance(v, dict) and "equal" in v}
    assert equal["control_A1_A2"] == equal["B_vs_C_fix"] == equal["A1_vs_D_hivemind"] == (10, 10)
    assert equal["A1_vs_B"] == (0, 10) and equal["A_ctx4096_vs_B"] == (3, 3)
    assert all(run["min_free_vram_mib"] >= parity.VRAM_FLOOR_MIB for run in receipt["gpu_runs"])
    assert receipt["receipt_sha256"] in (ROOT / "docs/DOGFOOD_PARITY_RESULTS_2026-12-27.md").read_text()


# --- the real stack ----------------------------------------------------------------------------------------------------


def test_real_stack_keeps_the_ledger_right_when_the_producer_dies_mid_request() -> None:
    """Gateway, shield and agent as processes. A SIGKILL of the shield during a blocking request costs the consumer nothing."""
    stub = parity.Recorder()
    try:
        with parity.Stack(stub.url) as stack:
            before = stack.ledger()
            good = stack.chat(parity.openai_payload(REQ, parity.PUBLIC_MODEL))
            assert good.status == 200 and good.body["model"] == parity.PUBLIC_MODEL
            assert stub.posts()[-1].body["model"] == "qwen3.5:9b" and stub.posts()[-1].body["max_tokens"] == 2048
            middle = stack.ledger()
            assert middle["consumer"] < before["consumer"] and parity.ledger_ok(middle)

            stub.script.delay_s = 5.0
            thread, box = parity.in_thread(lambda: stack.chat(parity.openai_payload(REQ, parity.PUBLIC_MODEL)))
            stub.wait_for_posts(2)
            stack.stop("shield", getattr(signal, "SIGKILL", signal.SIGTERM))
            thread.join(20)
            assert (box[0].status, box[0].error_code) == (502, "upstream_failure")
            after = stack.ledger()
            assert after["consumer"] == middle["consumer"] and parity.ledger_ok(after)
    finally:
        stub.close()


def test_spawn_preserves_windows_winsock_env_and_utf8(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Child processes keep SYSTEMROOT/WINDIR/TEMP so asyncio/Winsock2 does not fail with WinError 10106."""
    captured: dict[str, dict[str, str]] = {}

    class _FakeProc:
        def poll(self) -> int:
            return 0

    def _fake_popen(argv: list[str], *, stdout: object, stderr: object, env: dict[str, str], cwd: Path) -> _FakeProc:
        captured["env"] = dict(env)
        return _FakeProc()

    monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
    monkeypatch.setenv("SECRET_SHOULD_BE_DROPPED", "nope")
    monkeypatch.setattr(parity.subprocess, "Popen", _fake_popen)
    stack = parity.Stack("http://127.0.0.1:11434")
    stack._spawn("probe", ["script.py"], {"EXTRA_KEY": "1"})
    assert captured["env"].get("SYSTEMROOT") == r"C:\Windows"
    assert captured["env"].get("PYTHONUTF8") == "1"
    assert captured["env"].get("EXTRA_KEY") == "1"
    assert "SECRET_SHOULD_BE_DROPPED" not in captured["env"]

