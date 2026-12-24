# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for scripts/rust_a_verifier_run.py: no GPU, no Ollama, no network, no rustc (fake checker)."""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rust_a_verifier_run as ra

UTC = timezone.utc  # noqa: UP017


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network call attempted in a test")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", boom)
    monkeypatch.setattr(ra, "nvidia_free_mib", lambda: (_ for _ in ()).throw(AssertionError("nvidia-smi called")))
    monkeypatch.setattr(ra, "lease_held_by_ancestor", lambda: (_ for _ in ()).throw(AssertionError("lease probed")))


def future(h: float = 2) -> str:
    return (datetime.now(UTC) + timedelta(hours=h)).replace(microsecond=0).isoformat()


def outcomes(tasks, n_verified: int, n_false: int):
    """First n_verified tasks accepted at idx 0 (the first n_false of them hidden-fail); the rest never pass."""
    out = {}
    for i, t in enumerate(tasks):
        out[t["name"]] = [(True, i >= n_false)] if i < n_verified else [(False, False)] * 6
    return out


def fake_main(tmp_path, tasks, client, *extra, free=15000):
    return ra.main(["--fake", "--receipt", str(tmp_path / "r.json"), *extra], _client=client, _checker=ra.FakeChecker(),
                   _free_fn=lambda: free, _tasks=tasks)


@pytest.mark.parametrize(("n", "verified", "false", "decision"), [
    (60, 50, 10, "MET"),        # 1000*10 = 10000 <= 200*50 = 10000
    (60, 50, 11, "NOT_MET"),
    (60, 39, 0, "INCONCLUSIVE"),
])
def test_fake_end_to_end_decisions(tmp_path, n, verified, false, decision):
    tasks = ra.fake_tasks(n)
    client = ra.FakeClient(outcomes(tasks, verified, false))
    assert fake_main(tmp_path, tasks, client) == 0
    rec = json.loads((tmp_path / "r.json").read_text())
    assert rec["decision"] == decision and rec["verified"] == verified and rec["false_verified"] == false
    assert rec["receipt_sha256"] == ra.seal(rec)["receipt_sha256"]
    assert rec["fake"] is True and rec["complete"] is True
    assert ra.MODEL not in [m["name"] for m in client.ps()]  # our model unloaded at the end
    # never overwritten: a second call is a no-op with exit 0
    before = (tmp_path / "r.json").read_bytes()
    assert fake_main(tmp_path, tasks, client) == 0
    assert (tmp_path / "r.json").read_bytes() == before


def test_e16_loop_shape_and_repair_prompt_has_no_hidden_asserts(tmp_path):
    tasks = ra.fake_tasks(1)
    t = tasks[0]
    client = ra.FakeClient({t["name"]: [(False, False)] * 5 + [(True, True)]})
    row = ra.measure_task(client, ra.FakeChecker(), t, lambda: None)
    assert row["accepted"] and row["calls"] == 6 and row["accepted_idx"] == 103
    opts = [c["options"] for c in client.calls]
    assert opts[0]["temperature"] == 0.0 and "top_p" not in opts[0]
    assert all(o["temperature"] == ra.SAMPLE_T and o["top_p"] == ra.SAMPLE_TOP_P for o in opts[1:3])
    assert all(o["temperature"] == 0.0 for o in opts[3:])
    assert [o["seed"] for o in opts[:3]] == [ra.seed_of(ra.user_text(t), i) for i in range(3)]
    for c in client.calls:
        text = json.dumps(c["messages"])
        assert all(h not in text for h in t["hidden_asserts"])
        assert "assert_eq!(candidate(), 1)" not in text
    assert "```rust" in client.calls[3]["messages"][1]["content"]
    assert "Verification feedback" in client.calls[3]["messages"][1]["content"]


def test_constants_match_gwaya_lite():
    import gwaya_lite as gl

    assert (ra.SAMPLE_T, ra.SAMPLE_TOP_P) == (gl.SAMPLE_T, gl.SAMPLE_TOP_P)
    assert ra.seed_of("abc", 2) == gl._seed("abc", 2)
    assert ra.MODEL == gl.TIER_MODELS["7b"]


def test_hard_stop_defers_then_resume_skips_done(tmp_path):
    tasks = ra.fake_tasks(50)
    client = ra.FakeClient(outcomes(tasks, 45, 2))
    calls = {"n": 0}
    stop_after = 20

    def free():
        calls["n"] += 1
        return 15000

    hs = datetime.now(UTC) + timedelta(hours=1)
    ticks = {"n": 0}

    def now():
        ticks["n"] += 1
        return hs + timedelta(seconds=1) if ticks["n"] > stop_after else hs - timedelta(minutes=5)

    header = {"h": 1}
    ckpt = ra.Checkpoint(tmp_path / "c.jsonl", header)
    with pytest.raises(ra.Deferred):
        ra.run(tasks=tasks, client=client, checker=ra.FakeChecker(), guard=ra.make_guard(client, free, hs, now),
               ckpt=ckpt, receipt=tmp_path / "r.json", base={})
    assert not (tmp_path / "r.json").exists()
    done = len(ckpt.rows)
    done_names = set(ckpt.rows)
    assert 0 < done < 50
    assert ra.evaluate(ckpt.rows, tasks)["decision"] == "ABORTED"
    assert ra.MODEL not in [m["name"] for m in client.ps()]
    # resume: done tasks are not re-asked
    ckpt2 = ra.Checkpoint(tmp_path / "c.jsonl", header)
    assert len(ckpt2.rows) == done
    n_before = len(client.calls)
    rec = ra.run(tasks=tasks, client=client, checker=ra.FakeChecker(), guard=lambda: None, ckpt=ckpt2,
                 receipt=tmp_path / "r.json", base={})
    asked = {c["messages"][1]["content"].split("__task:")[1].split("__")[0] for c in client.calls[n_before:]}
    assert asked and asked.isdisjoint(done_names)
    assert rec["decision"] == "MET" and rec["measured"] == 50
    with pytest.raises(ra.Refused):
        ra.Checkpoint(tmp_path / "c.jsonl", {"h": 2})


def test_cli_hard_stop_exit_75_and_seal_aborted(tmp_path):
    tasks = ra.fake_tasks(5)
    client = ra.FakeClient(outcomes(tasks, 5, 0))
    past_soon = (datetime.now(UTC) - timedelta(seconds=1)).replace(microsecond=0).isoformat()
    assert fake_main(tmp_path, tasks, client, "--hard-stop-utc", past_soon) == 75
    assert not (tmp_path / "r.json").exists()
    assert fake_main(tmp_path, tasks, client, "--seal-aborted") == 0
    rec = json.loads((tmp_path / "r.json").read_text())
    assert rec["decision"] == "ABORTED" and rec["measured"] == 0


def test_guard_trips_on_foreign_model_and_low_vram(tmp_path):
    tasks = ra.fake_tasks(3)
    hs = datetime.now(UTC) + timedelta(hours=1)
    g = ra.make_guard(ra.FakeClient(foreign=["qwen3:14b"]), lambda: 15000, hs)
    with pytest.raises(ra.Deferred, match="did not load"):
        g()
    g = ra.make_guard(ra.FakeClient(), lambda: 4299, hs)
    with pytest.raises(ra.Deferred, match="floor"):
        g()
    g = ra.make_guard(ra.FakeClient(), lambda: None, hs)
    with pytest.raises(ra.Deferred):
        g()
    # preflight: any resident model (even ours) or too little VRAM -> exit 75 before any call
    c = ra.FakeClient(outcomes(tasks, 3, 0), foreign=["qwen3:14b"])
    assert fake_main(tmp_path, tasks, c) == 75 and c.calls == []
    c = ra.FakeClient(outcomes(tasks, 3, 0))
    assert fake_main(tmp_path, tasks, c, free=4300 + ra.DEFAULT_NEED_MIB - 1) == 75 and c.calls == []
    # a foreign model appearing mid-run stops the run (checkpoint kept, no receipt)
    c = ra.FakeClient(outcomes(tasks, 3, 0))
    orig = c.chat

    def chat(*a, **k):
        c.foreign = ["intruder:7b"]
        return orig(*a, **k)

    c.chat = chat
    assert fake_main(tmp_path, tasks, c) == 75 and not (tmp_path / "r.json").exists()
    assert "intruder:7b" in [m["name"] for m in c.ps()]  # never unloaded by us


def test_real_mode_refusals(tmp_path, monkeypatch):
    r = str(tmp_path / "r.json")
    assert ra.main(["--receipt", r, "--hard-stop-utc", future()]) == 2              # no --go
    assert ra.main(["--receipt", r, "--go", "--hard-stop-utc", "2026-12-24T06:15:00Z"]) == 2  # Z suffix
    assert ra.main(["--receipt", r, "--go"]) == 2                                    # no hard stop
    past = (datetime.now(UTC) - timedelta(hours=1)).replace(microsecond=0).isoformat()
    assert ra.main(["--receipt", r, "--go", "--hard-stop-utc", past]) == 2
    assert ra.main(["--receipt", "/opt/hivemind/t4/x.json", "--go", "--hard-stop-utc", future()]) == 2
    # not under the lease -> refused before any client is built
    monkeypatch.setattr(ra, "lease_held_by_ancestor", lambda: False)
    client = ra.FakeClient()
    assert ra.main(["--receipt", r, "--go", "--hard-stop-utc", future()], _client=client,
                   _checker=ra.FakeChecker(), _free_fn=lambda: 15000) == 2
    assert client.calls == []
    # existing receipt: never overwritten (exit 0, untouched)
    Path(r).write_text("{}")
    assert ra.main(["--receipt", r, "--go", "--hard-stop-utc", future()]) == 0
    assert Path(r).read_text() == "{}"


def test_real_mode_with_mocks_runs_under_lease(tmp_path, monkeypatch):
    monkeypatch.setattr(ra, "lease_held_by_ancestor", lambda: True)
    tasks = ra.fake_tasks(4)
    client = ra.FakeClient(outcomes(tasks, 4, 1))
    rc = ra.main(["--receipt", str(tmp_path / "r.json"), "--go", "--hard-stop-utc", future()], _client=client,
                 _checker=ra.FakeChecker(), _free_fn=lambda: 15000, _tasks=tasks)
    assert rc == 0
    rec = json.loads((tmp_path / "r.json").read_text())
    assert rec["fake"] is False and rec["decision"] == "INCONCLUSIVE" and rec["false_verified"] == 1
    assert rec["controls"]["references_passing"] >= 10


def test_split_sha_and_controls():
    split = ra.load_split()
    assert split["tasks"] == 155 and len(split["items"]) == 155
    c = ra.check_controls()
    assert c["references_passing"] >= ra.MIN_REFERENCES
    refs = json.loads(ra.REFERENCES.read_text())
    assert len(refs) >= 10 and set(refs) <= {t["name"] for t in split["items"]}


def test_split_mismatch_refused(tmp_path):
    p = tmp_path / "s.json"
    p.write_bytes(ra.SPLIT_FILE.read_bytes() + b" ")
    with pytest.raises(ra.Refused):
        ra.load_split(p)


def test_controls_refuse_dirty(tmp_path):
    t = json.loads(ra.TODO_CONTROL.read_text())
    t["summary"]["visible_pass"] = 1
    (tmp_path / "t.json").write_text(json.dumps(t))
    with pytest.raises(ra.Refused):
        ra.check_controls(tmp_path / "t.json", ra.REF_CONTROL)


def test_code_extraction_and_program_rule():
    split = ra.load_split()
    t = {x["name"]: x for x in split["items"]}["HumanEval_55_fib"]
    assert ra.extract_rust("bla\n```rust\n    1\n```\n```python\nx\n```") == "    1\n"
    assert ra.extract_rust("```\n    2\n```") == "    2\n"
    assert ra.extract_rust("    3") == "    3"
    mode, vis, hid = ra.candidate_programs(t, "    n\n")
    assert mode == "body" and vis.startswith(t["prompt"]) and "fn main" in vis and "assert_eq!(candidate(12), 144)" in hid
    full = "fn fib(n: isize) -> isize {\n    n\n}\n\nfn main() {\n    println!(\"{}\", 1);\n}\n"
    mode, vis, hid = ra.candidate_programs(t, full)
    assert mode == "full" and vis.count("fn main") == 1 and hid.count("fn main") == 1 and "println" not in vis
    assert hid.count("fn fib") == 1
    lines = ra.assert_lines(hid, t)
    assert sorted(lines.values()) == list(range(1 + len(t["hidden_asserts"])))


def test_wilson_and_decide():
    assert ra.decide(40, 8, True) == "MET" and ra.decide(40, 9, True) == "NOT_MET"
    assert ra.decide(39, 0, True) == "INCONCLUSIVE" and ra.decide(100, 0, False) == "ABORTED"
    lo, hi = ra.wilson(8, 40)
    assert 0.09 < lo < 0.11 and 0.34 < hi < 0.36
    assert ra.wilson(0, 0) is None
