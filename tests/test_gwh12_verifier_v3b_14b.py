"""GWAYA verifier trial v3b (newer models on the v3 HumanEval split): decision table, think flag, num_gpu probe, reference pairing,
fake run, resume, refusals.  CPU only: no GPU, no Ollama daemon, no lease."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
RUNNER = ROOT / "scripts/autoresearch_verify/gw_h1_h2/run_gwh12_verifier_v3b_14b.py"
_spec = importlib.util.spec_from_file_location("gwh12_v3b", RUNNER)
v3b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v3b)
v3 = v3b.v3

import e15_gate as g  # noqa: E402
from e16_fake_ollama import FakeOllama  # noqa: E402

needs_sandbox = pytest.mark.skipif(not g.gate_available(), reason="user-namespace sandbox unavailable")
try:
    v3.split_mod.cached_parquet()
    HAVE_PARQUET = True
except SystemExit:
    HAVE_PARQUET = False
needs_parquet = pytest.mark.skipif(not HAVE_PARQUET, reason="HumanEval parquet not in the local HF cache")
VOLATILE = ("started_utc", "finished_utc", "resumed_rows", "receipt_sha256", "free_vram_before_mib", "free_vram_after_mib")


def strip_wall(obj):
    if isinstance(obj, dict):
        return {k: strip_wall(v) for k, v in obj.items() if k not in ("wall_s", "wall_seconds", "load_s", "eval_tok_per_s") and k not in VOLATILE}
    if isinstance(obj, list):
        return [strip_wall(x) for x in obj]
    return obj


# ---------------------------------------------------------------- frozen values
def test_arms_and_frozen_values():
    assert v3b.GATING_ARM == "qwen3.5_9b" and v3b.ARMS["qwen3.5_9b"].model == "qwen3.5:9b"
    assert [a.role for a in v3b.ARMS.values()] == ["gating", "secondary", "reported_only"]
    assert v3b.ARMS["qwen3_14b"].model == "qwen3:14b" and v3b.ARMS["qwen2.5-coder_14b"].model == "qwen2.5-coder:14b"
    assert v3b.ARMS["qwen3.5_9b"].think is False and v3b.ARMS["qwen3_14b"].think is False and v3b.ARMS["qwen2.5-coder_14b"].think is None
    assert all(list(a.ladder) == sorted(a.ladder) for a in v3b.ARMS.values())  # ascending: start conservative
    assert 46 in v3b.ARMS["qwen2.5-coder_14b"].ladder
    assert (v3b.FLOOR, v3b.GUARD_NUM, v3b.GUARD_DEN, v3b.BOOT_N, v3b.BOOT_SEED, v3b.MIN_FREE_MIB, v3b.LEASE_HOLDER) == (70, 100, 1000, 10_000, 20261223, 4300, "gwaya-v3b")
    assert "HumanEval" not in v3b.PROBE_PROMPT and "def " not in v3b.PROBE_PROMPT


def test_prereg_states_the_frozen_values():
    text = v3b.PREREG.read_text()
    for needle in (v3.SPLIT_SHA256, v3b.REFERENCE_FILE_SHA256, v3b.REFERENCE_RECEIPT_SHA256, "qwen3.5:9b", "qwen3:14b", "qwen2.5-coder:14b",
                   "VERIFIED ≥ 70", "1000 × false ≤ 100 × VERIFIED", "10,000", "20261223", "think", "4,300", "2026-12-23"):
        assert needle in text, needle


# ---------------------------------------------------------------- decision table (gating arm)
def row(acc, status="VERIFIED", hidden=True, s=1.0):
    return {"accepted": acc, "calls": 1, "seconds": s, "extra_calls": 1 if acc else 0, "extra_seconds": 0.0, "hidden": hidden, "a": [status, ""],
            "others": ["x"] if status == "VERIFIED" else [], "identical_skipped": 0, "gen": {"calls": 2, "eval_count": 100, "eval_ns": 10**10}}


def rows_for(arm, verified, false, n=160):
    out = []
    for i in range(n):
        r = row(True, hidden=i >= false) if i < verified else row(False)
        out.append({"key": f"HumanEval/{i}", arm: {"candidate": r}})
    return out


@pytest.mark.parametrize("verified,false,decision,verdict", [
    (69, 0, "INCONCLUSIVE", "INCONCLUSIVE"), (70, 0, "PASS", "MET"),  # floor edge
    (70, 7, "PASS", "MET"), (70, 8, "FAIL", "NOT_MET"),  # guard edge at 70: exactly 10 % passes, 11.4 % fails
    (114, 11, "PASS", "MET"), (114, 12, "FAIL", "NOT_MET"),  # owner's example: 11 of 114 (9.6 %) passes, 12 (10.5 %) fails
    (69, 69, "INCONCLUSIVE", "INCONCLUSIVE"),
])
def test_decision_table_gating(verified, false, decision, verdict):
    ev = v3b.evaluate_arm(rows_for("qwen3.5_9b", verified, false), "qwen3.5_9b", 160, None)
    assert (ev["decision"], ev["verdict"], ev["verified"], ev["false_verified"]) == (decision, verdict, verified, false)


def test_non_gating_arm_never_sets_the_verdict():
    ev = v3b.evaluate_arm(rows_for("qwen3_14b", 70, 8), "qwen3_14b", 160, None)  # 8 of 70 = 11.4 % > 10 %: FAIL
    assert ev["decision"] == "FAIL" and ev["verdict"] is None and "never gating" in ev["note"]
    assert v3b.evaluate_arm(rows_for("qwen2.5-coder_14b", 70, 0), "qwen2.5-coder_14b", 160, None)["verdict"] is None


def test_incomplete_gating_is_aborted():
    rr = rows_for("qwen3.5_9b", 100, 0)[:159]
    ev = v3b.evaluate_arm(rr, "qwen3.5_9b", 160, None)
    assert ev["verdict"] == "ABORTED" and "decision" not in ev and ev["problems_measured"] == 159


def test_generation_stats_tokens_per_s():
    ev = v3b.evaluate_arm(rows_for("qwen3.5_9b", 80, 0), "qwen3.5_9b", 160, None)
    assert ev["generation"]["tokens_per_s"] == pytest.approx(10.0) and ev["generation"]["calls"] == 320


# ---------------------------------------------------------------- reference pairing
def test_compare_to_reference_and_ratio_bootstrap():
    arm = "qwen3.5_9b"
    rows = rows_for(arm, 80, 2, n=100)
    ref = {f"HumanEval/{i}": (row(True, hidden=i >= 4) if i < 60 else row(False)) for i in range(100)}
    c = v3b.compare_to_reference(rows, arm, ref)
    assert c["n_paired"] == 100 and c["arm"] == {"verified": 80, "false_verified": 2} and c["reference_counts"] == {"verified": 60, "false_verified": 4}
    assert c["delta_acc"]["delta"] == pytest.approx(78 / 100 - 56 / 100)
    assert c["delta_false_verified_rate"]["delta"] == pytest.approx(2 / 80 - 4 / 60)
    assert c["verified_overlap"] == {"both_verified": 60, "arm_only": 20, "reference_only": 0, "neither": 20, "false_in_both": 2}
    r1 = v3b.ratio_bootstrap([1, 0, 0, 0] * 25, [1, 1, 1, 0] * 25, [1, 1, 0, 0] * 25, [1, 1, 1, 1] * 25)
    assert r1 == v3b.ratio_bootstrap([1, 0, 0, 0] * 25, [1, 1, 1, 0] * 25, [1, 1, 0, 0] * 25, [1, 1, 1, 1] * 25)
    assert r1["ci95"][0] <= r1["delta"] <= r1["ci95"][1] and r1["seed"] == 20261223 and r1["n_boot"] == 10_000


def _fake_v3_receipt(tmp_path, split, verified7=114, false7=6):
    rows = []
    for i, p in enumerate(split["problems"]):
        r = row(True, hidden=i >= false7) if i < verified7 else row(False)
        rows.append({"key": p["task_id"], "3b": {"candidate": row(False)}, "7b": {"candidate": r}})
    rec = {"mode": "t4-confirmation", "complete": True, "split_sha256": v3.SPLIT_SHA256,
           "configurations": {"7b_alone": {"verified": verified7, "false_verified": false7}}, "per_problem": rows}
    rec["receipt_sha256"] = v3.judge.canonical_sha256(rec)
    path = tmp_path / "v3.json"
    path.write_text(json.dumps(rec))
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), rec["receipt_sha256"]


def test_load_reference_pins_and_refusals(tmp_path):
    split = v3.load_split()
    path, fsha, rsha = _fake_v3_receipt(tmp_path, split)
    ref = v3b.load_reference(path, split, fsha, rsha)
    assert len(ref) == 160
    with pytest.raises(SystemExit, match="file sha256 differs"):
        v3b.load_reference(path, split)  # the synthetic file is not the pinned v3 receipt
    with pytest.raises(SystemExit, match="missing"):
        v3b.load_reference(tmp_path / "nope.json", split)
    (tmp_path / "x").mkdir()
    p2, f2, r2 = _fake_v3_receipt(tmp_path / "x", split, 113, 6)
    with pytest.raises(SystemExit, match="7b counts"):
        v3b.load_reference(p2, split, f2, r2)


@pytest.mark.skipif(not v3b.REFERENCE_FILE.exists(), reason="v3 receipt (PR #1260) not on this checkout")
def test_real_reference_receipt():
    ref = v3b.load_reference(v3b.REFERENCE_FILE, v3.load_split())
    assert len(ref) == 160 and sum(v3.is_verified(r, "a") for r in ref.values()) == 114


# ---------------------------------------------------------------- think flag and thinking text
def test_strip_thinking():
    assert v3b.strip_thinking("```python\nx=1\n```") == ("```python\nx=1\n```", 0)
    t, n = v3b.strip_thinking("<think>\n```python\nbad\n```\n</think>\n```python\ngood\n```")
    assert "good" in t and "bad" not in t and n > 0
    assert v3b.strip_thinking("<think>\n\n</think>\n\nok") == ("\n\nok", 0)  # empty block: not a leak
    assert v3b.strip_thinking("<think>cut by num_predict")[0] == ""


def test_think_flag_and_num_gpu_in_the_request_body():
    fake = FakeOllama({})
    fake.tag_names = lambda: ["qwen3.5:9b", "qwen2.5-coder:14b"]
    bodies = []
    base = fake.chat
    fake.chat = lambda b: (bodies.append(b), base(b))[1]
    client = v3.oll.Client(fake.start())
    try:
        ac = v3b.ArmClient(client, v3b.ARMS["qwen3.5_9b"], 33)
        ac.chat("qwen2.5-coder:7b-instruct", [{"role": "user", "content": "hi"}], {"num_ctx": 4096, "seed": 1, "bogus": 1}, "5m")
        assert bodies[-1]["model"] == "qwen3.5:9b" and bodies[-1]["think"] is False
        assert bodies[-1]["options"] == {"num_ctx": 4096, "seed": 1, "num_gpu": 33}
        v3b.ArmClient(client, v3b.ARMS["qwen2.5-coder_14b"], 46).chat("x", [{"role": "user", "content": "hi"}])
        assert "think" not in bodies[-1] and bodies[-1]["options"]["num_gpu"] == 46  # no think field for a non-thinking model
        assert ac.snapshot()["calls"] == 1 and ac.snapshot()["eval_count"] > 0
    finally:
        fake.stop()


# ---------------------------------------------------------------- num_gpu capacity probe (mocked VRAM)
def mock_gpu(total_free=14_912, per_layer=200, n_layers=41, kv=700, thinking=0):
    """free VRAM after loading n layers: total - n*per_layer - kv; the model has n_layers layers."""
    calls = []

    def try_load(n):
        k = min(n, n_layers)
        calls.append(n)
        return {"free_min_mib": total_free - k * per_layer - kv, "size_mib": n_layers * per_layer + kv,
                "size_vram_mib": k * per_layer + kv, "thinking_chars": thinking}
    return try_load, calls


def test_probe_keeps_the_floor():
    try_load, calls = mock_gpu(per_layer=240)  # 41 layers would leave 14912 - 9840 - 700 = 4372 < 4600
    n, log = v3b.probe_num_gpu(try_load, lambda: None, (24, 28, 32, 36, 38, 40, 41), False)
    free_at = lambda k: 14_912 - k * 240 - 700  # noqa: E731
    assert n == 40 and free_at(40) >= 4300 + v3b.PROBE_MARGIN_MIB > free_at(41)  # the largest value that keeps floor + margin
    assert 41 not in calls and all(free_at(c) >= 4300 for c in calls)  # a predicted breach is never loaded: the floor holds at every step
    assert log[-1].get("skipped")


def test_probe_refines_to_the_largest_fitting_layer_count():
    try_load, calls = mock_gpu(per_layer=270, n_layers=36)  # all 36 layers leave 4492 < 4600; 35 leave 4762
    n, log = v3b.probe_num_gpu(try_load, lambda: None, (24, 32, 999), False)
    assert n == 35 and calls == [24, 32, 33, 34, 35]  # 999 and 36 predicted to breach: never loaded
    assert any("skipped" in e for e in log)


def test_probe_full_offload_stops_and_breach_falls_back():
    try_load, calls = mock_gpu(per_layer=150, n_layers=36)  # 9b-like: fits fully
    n, log = v3b.probe_num_gpu(try_load, lambda: None, (24, 32, 999), False)
    assert n == 999 and log[-1]["fully_on_gpu"] and calls == [24, 32, 999]

    free = {24: 9000, 25: 4500, 26: 4000}  # unexpected breaches above 24 (the predictor said they fit)
    unloads = []
    n, log = v3b.probe_num_gpu(lambda k: {"free_min_mib": free[k], "size_mib": 9000, "size_vram_mib": 4800 + 200 * (k - 24), "thinking_chars": 0},
                               lambda: unloads.append(1), (24, 26), False)
    assert n == 24 and len(unloads) == 2 and log[1]["breach"] and log[2]["breach"] and log[-1]["reload"]


def test_probe_fail_closed_and_think_refusal():
    try_load, _ = mock_gpu(total_free=5000)
    unloads = []
    with pytest.raises(SystemExit, match="refused"):
        v3b.probe_num_gpu(try_load, lambda: unloads.append(1), (24, 28), False)
    assert unloads == [1]
    try_load, _ = mock_gpu(thinking=500)
    with pytest.raises(SystemExit, match="think:false not honoured"):
        v3b.probe_num_gpu(try_load, lambda: None, (24,), False)
    try_load, _ = mock_gpu(thinking=500)
    assert v3b.probe_num_gpu(try_load, lambda: None, (24,), None)[0] == 24  # think not sent (None): thinking text is only counted later


# ---------------------------------------------------------------- T4 safety, lease, time
def test_foreign_model_refusal_never_evicts():
    fake = FakeOllama({}, preloaded=[("other:1b", 2048)])
    client = v3.oll.Client(fake.start())
    try:
        with pytest.raises(SystemExit, match="did not load"):
            v3.preflight(client, lambda: 15000, v3b.MIN_FREE_START_MIB)
        with pytest.raises(v3.HardStop, match="did not load"):
            v3.make_guard(client, {"qwen3.5:9b"}, lambda: 15000)()
        assert "other:1b" in [m["name"] for m in client.ps()]
    finally:
        fake.stop()


def test_lease_holder_is_v3b(monkeypatch):
    seen = []
    monkeypatch.setattr(v3b.subprocess, "run", lambda cmd, **k: (seen.append(cmd), type("R", (), {"returncode": 1, "stdout": "", "stderr": "no"})())[1])
    with pytest.raises(SystemExit, match="lease refused"):
        with v3b.GpuLease("t", 60):
            pass
    assert seen[0][2] == "acquire" and seen[0][seen[0].index("--holder") + 1] == "gwaya-v3b"
    assert v3b.lease_cmd("release")[-1] == "gwaya-v3b"


def test_parse_utc_and_hard_stop_lead():
    t = v3b.parse_utc("2026-12-23T12:00:00Z")
    assert t == datetime(2026, 12, 23, 12, tzinfo=timezone.utc) == v3b.parse_utc("2026-12-23T12:00:00+00:00") == v3b.parse_utc("2026-12-23T13:00:00+01:00")
    assert v3b.parse_utc("2026-12-23T12:00:00").tzinfo is not None
    now = datetime(2026, 12, 23, 9, tzinfo=timezone.utc)
    v3b.check_hard_stop_lead(now + timedelta(hours=3), 0, now)
    with pytest.raises(SystemExit, match="3 h ahead"):
        v3b.check_hard_stop_lead(now + timedelta(hours=3) - timedelta(seconds=1), 0, now)
    with pytest.raises(SystemExit, match="6 h"):
        v3b.check_hard_stop_lead(now + timedelta(hours=6, seconds=1), 0, now)
    v3b.check_hard_stop_lead(now + timedelta(minutes=5), 12, now)
    with pytest.raises(SystemExit, match="future"):
        v3b.check_hard_stop_lead(now, 12, now)


def test_t4_refusals(tmp_path):
    hs = (datetime.now(timezone.utc) + timedelta(hours=4)).isoformat()
    with pytest.raises(SystemExit, match="hard-stop"):
        v3b.main(["--receipt", str(tmp_path / "r.json"), "--owner-t4-go"])
    with pytest.raises(SystemExit, match="owner-t4-go"):
        v3b.main(["--receipt", str(tmp_path / "r.json"), "--hard-stop-utc", hs])
    with pytest.raises(SystemExit, match="only with --fake"):
        v3b.main(["--receipt", str(tmp_path / "r.json"), "--fake-problems", "3"])
    with pytest.raises(SystemExit, match="gating-receipt is required"):
        v3b.main(["--fake", "--arm", "qwen3_14b", "--receipt", str(tmp_path / "s.json")])


# ---------------------------------------------------------------- fake end to end
@needs_sandbox
@needs_parquet
def test_fake_end_to_end_resume_overwrite_and_secondary(tmp_path):
    full = tmp_path / "full" / "g.json"
    assert v3b.main(["--fake", "--fake-problems", "4", "--receipt", str(full)]) == 0
    d = json.loads(full.read_text())
    assert d["mode"] == "fake-selfcheck" and d["arm"] == "qwen3.5_9b" and d["role"] == "gating" and d["think"] is False
    assert d["verdict"] == "INCONCLUSIVE" and d["verified"] >= 1  # 4 problems cannot reach the floor; the wiring verifies something
    assert d["num_gpu"] == 24 and d["probe"][0]["fully_on_gpu"]  # the fake model fits at the first step
    assert d["generation"]["calls"] > 0 and d["generation"]["thinking_draws"] == 0
    sealed = d.pop("receipt_sha256")
    assert v3.judge.canonical_sha256(d) == sealed

    with pytest.raises(SystemExit, match="exists"):
        v3b.main(["--fake", "--fake-problems", "4", "--receipt", str(full)])
    assert json.loads(full.read_text())["receipt_sha256"] == sealed

    part = tmp_path / "part" / "g.json"
    calls = {"n": 0}

    def stop_after_3() -> None:
        calls["n"] += 1
        if calls["n"] > 3:
            raise v3.HardStop("test stop")

    assert v3b.main(["--fake", "--fake-problems", "4", "--receipt", str(part)], _guard=stop_after_3) == 3
    assert not part.exists() and len(part.with_name(part.name + ".partial.jsonl").read_text().splitlines()) == 1 + 3
    assert v3b.main(["--fake", "--fake-problems", "4", "--receipt", str(part)]) == 0
    r = json.loads(part.read_text())
    assert r["resumed_rows"] == 3 and strip_wall(r) == strip_wall(json.loads(full.read_text()))

    # thinking blocks containing a code fence are stripped: same rows, leaks counted
    leak = tmp_path / "leak" / "g.json"
    with pytest.raises(SystemExit, match="think:false not honoured"):  # thinking at the probe: arm refused before any problem
        v3b.main(["--fake", "--fake-problems", "4", "--receipt", str(tmp_path / "probe_leak" / "g.json")], _think_leak="all")
    assert not (tmp_path / "probe_leak" / "g.json.partial.jsonl").exists()
    assert v3b.main(["--fake", "--fake-problems", "4", "--receipt", str(leak)], _think_leak="draws") == 0
    lk = json.loads(leak.read_text())
    assert lk["generation"]["thinking_draws"] == lk["generation"]["calls"] > 0
    assert [(x["key"], x["qwen3.5_9b"]["candidate"]["a"]) for x in lk["per_problem"]] == [(x["key"], x["qwen3.5_9b"]["candidate"]["a"]) for x in json.loads(full.read_text())["per_problem"]]

    # secondary arm: needs the sealed gating receipt, never sets the verdict, gating receipt untouched
    before = full.read_bytes()
    sec = tmp_path / "full" / "s.json"
    assert v3b.main(["--fake", "--fake-problems", "4", "--arm", "qwen3_14b", "--gating-receipt", str(full), "--receipt", str(sec)]) == 0
    s = json.loads(sec.read_text())
    assert s["role"] == "secondary" and s["verdict"] is None and s["gating_receipt_sha256"] == sealed and full.read_bytes() == before


@needs_sandbox
@needs_parquet
def test_seal_aborted_and_foreign_checkpoint(tmp_path):
    r = tmp_path / "ab.json"
    with pytest.raises(SystemExit, match="checkpoint of a stopped run"):
        v3b.main(["--fake", "--fake-problems", "3", "--seal-aborted", "--receipt", str(r)])
    calls = {"n": 0}

    def stop_after_1() -> None:
        calls["n"] += 1
        if calls["n"] > 1:
            raise v3.HardStop("test stop")

    assert v3b.main(["--fake", "--fake-problems", "3", "--receipt", str(r)], _guard=stop_after_1) == 3
    with pytest.raises(SystemExit, match="different run"):  # a checkpoint with another header is never resumed
        v3b.v2.Checkpoint(r.with_name(r.name + ".partial.jsonl"), {"other": 1})
    assert v3b.main(["--fake", "--fake-problems", "3", "--seal-aborted", "--receipt", str(r)]) == 0
    d = json.loads(r.read_text())
    assert d["verdict"] == "ABORTED" and d["problems_measured"] == 1
    with pytest.raises(SystemExit, match="exists"):
        v3b.main(["--fake", "--fake-problems", "3", "--receipt", str(r)])
