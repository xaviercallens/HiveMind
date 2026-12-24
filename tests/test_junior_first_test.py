# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for the junior companion's first-test runner and the request-set freezer (no GPU, no Ollama)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hivemind.jepa.junior_companion_t4 import JudgeCalibration  # noqa: E402


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import urllib.request

    def blocked(*a, **k):
        raise AssertionError("network call in a CPU test")

    monkeypatch.setattr(urllib.request, "urlopen", blocked)


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ft = _load("junior_first_test", "junior_companion_first_test.py")
fr = _load("junior_freeze", "build_junior_first_test_requests.py")


def _task(i: int, domain: str) -> dict:
    return {"task_id": f"x{domain}{i}", "domain": domain, "entry_point": f"f{i}", "prompt": f"Write f{i}() for {domain} {i}.",
            "visible_assert": f"assert f{i}(1) == 1", "hidden_asserts": [f"assert f{i}(1) == 1", f"assert f{i}(2) == 4"],
            "reference_code": f"def f{i}(x):\n    return x * x\n", "wrong_code": f"def f{i}(x):\n    return x\n"}


CAL = JudgeCalibration(threshold=-1.0, target_precision=0.9, achieved_precision=0.9, n_items=0, n_clusters=0, n_accepted=0,
                       items_sha256="t")


def test_dry_pipeline_counts_false_accepts_and_uncalibrated_escalations():
    tasks = [_task(i, "quantum") for i in range(30)] + [_task(i, "bio") for i in range(10)]
    be = ft.DryBackend(tasks)
    out = ft.run(tasks, be, {"quantum": CAL, "bio": None}, lambda i: be.hid.get(i))
    m = out["metrics"]
    assert out["complete"] and m["all"]["n"] == 40
    # wrong_code passes the visible assert (f(1) == 1) and fails a hidden one: every junior answer on it is a false accept
    q = m["quantum"]
    assert q["junior"] == 30 and q["junior_wrong"] == sum(1 for t in tasks[:30] if be.hid[t["task_id"]] is False)
    # owner decision of 2026-12-23: uncalibrated bio judge -> GWAYA alone, so the 10 bio tasks are handled by the junior
    assert m["bio"]["junior"] == 10
    assert m["all"]["jacs"] == (q["junior_correct"] + m["bio"]["junior_correct"]) / 40
    assert m["quantum"]["control_gwaya_alone"]["verified"] == 30
    assert len(out["batches"]) == 2 and len(be.frontier.records) == 0  # bio no longer escalates (owner rule of 23 Dec)


class _O:
    def __init__(self, i, by):
        self.task_id, self.handled_by, self.reason, self.gwaya = i, by, "r", ["VERIFIED"]


def test_decision_rule_amendment4_and_original_rule_reported():
    tasks = [{"task_id": str(i), "domain": "quantum"} for i in range(50)]
    outs = [_O(str(i), "junior" if i < 12 else "frontier") for i in range(50)]
    hidden = {str(i): i != 0 for i in range(50)}  # 1 wrong of 12 junior answers
    m = ft.score(outs, tasks, hidden, {})
    assert m["all"]["jacs"] == 11 / 50 and m["decision"] == "PASS" and m["decision_original_rule"] == "PASS"
    hidden["1"] = hidden["2"] = False  # 3 / 12 = 25 % wrong (no per-assert data: fail closed, WRONG)
    m = ft.score(outs, tasks, hidden, {})
    assert m["decision"] == "FAIL" and m["decision_original_rule"] == "FAIL" and m["all"]["a4"]["wrong"] == 3
    # the same three answers are CORRECTABLE: useful 12 / 50, wrong 0 -> PASS under Amendment 4, FAIL under the old rule
    split = {"visible": True, "hidden": [True, True, False, False]}
    m = ft.score(outs, tasks, hidden, {}, {"0": split, "1": split, "2": split})
    assert m["all"]["a4"]["correctable"] == 3 and m["decision"] == "PASS" and m["decision_original_rule"] == "FAIL"
    few = [_O(str(i), "junior" if i < 5 else "frontier") for i in range(50)]
    assert ft.score(few, tasks, hidden, {})["decision"] == "INCONCLUSIVE"


def test_amendment4_rule_edges_at_exactly_twenty_percent():
    def m(n, junior, wrong_ids, splits=None):
        tasks = [{"task_id": str(i), "domain": "bio"} for i in range(n)]
        outs = [_O(str(i), "junior" if i < junior else "frontier") for i in range(n)]
        return ft.score(outs, tasks, {str(i): str(i) not in wrong_ids for i in range(n)}, {}, splits or {})

    w2 = {"0", "1"}
    r = m(40, 10, w2)  # useful 8 / 40 = exactly 0.20, wrong 2 / 10 = exactly 0.20 -> PASS
    assert r["all"]["a4"]["useful_rate"] == 0.2 and r["all"]["a4"]["wrong_rate"] == 0.2 and r["decision"] == "PASS"
    assert m(35, 9 + 1, w2)["decision"] == "PASS"  # 8 / 35 > 0.20
    assert m(45, 10, w2)["decision"] == "FAIL"  # 8 / 45 < 0.20
    w3 = {"0", "1", "2"}
    assert m(35, 10, w3)["decision"] == "FAIL"  # wrong 3 / 10 = 0.30 > 0.20 (useful 7 / 35 = 0.20)
    sp = {"visible": True, "hidden": [True, False]}
    assert m(35, 10, w3, {"0": sp})["decision"] == "PASS"  # one of them CORRECTABLE: wrong 2 / 10, useful 8 / 35
    assert m(35, 10, w3, {"0": sp | {"visible": False}})["decision"] == "FAIL"  # visible fail -> WRONG
    assert m(40, 9, set())["decision"] == "INCONCLUSIVE"  # < 10 junior answers


def test_classify_correctable_edges():
    assert ft.classify(True, None) == "CORRECT"
    assert ft.classify(True, {"visible": False, "hidden": [False]}) == "CORRECT"  # the hidden verdict decides CORRECT
    assert ft.classify(False, {"visible": True, "hidden": [True, False]}) == "CORRECTABLE"  # exactly 50 %
    assert ft.classify(False, {"visible": True, "hidden": [True, True, True, False, False, False]}) == "CORRECTABLE"
    assert ft.classify(False, {"visible": True, "hidden": [True, True, True, False, False, False, False]}) == "WRONG"  # 3/7
    assert ft.classify(False, {"visible": True, "hidden": [True] * 4 + [False] * 3}) == "CORRECTABLE"  # 4/7
    assert ft.classify(False, {"visible": False, "hidden": [True, True, True, False]}) == "WRONG"  # visible fail
    assert ft.classify(False, None) == "WRONG" and ft.classify(None, None) == "WRONG"  # no data: fail closed
    assert ft.classify(False, {"visible": True, "hidden": []}) == "WRONG"


def test_parse_tags_and_defaults():
    assert ft.parse_tags("p080") == {"quantum": "p080", "bio": "p080"}
    assert ft.parse_tags("quantum=p080,bio=p070") == {"quantum": "p080", "bio": "p070"}
    assert ft.parse_tags("") == {"quantum": "", "bio": ""}
    assert ft.DEFAULT_CALIBRATION_TAG == "quantum=p080,bio=p070" and ft.DEFAULT_NUM_PREDICT == 2048
    with pytest.raises(SystemExit):
        ft.parse_tags("quantum=p080")


def test_dry_run_classifies_near_misses_as_correctable_at_exactly_half():
    tasks = [_task(i, "bio") for i in range(12)]
    be = ft.DryBackend(tasks)
    out = ft.run(tasks, be, {"bio": None}, lambda i: be.hid.get(i), split_fn=be.assert_split)
    a4 = out["metrics"]["all"]["a4"]
    n_wrong_code = sum(1 for t in tasks if be.hid[t["task_id"]] is False)
    # wrong_code passes 1 of the 2 hidden asserts (exactly 50 %) and the visible one: CORRECTABLE
    assert a4["correctable"] == n_wrong_code and a4["wrong"] == 0 and a4["correct"] == 12 - n_wrong_code
    assert all(o["a4_class"] in ("CORRECT", "CORRECTABLE") and o["per_assert"] is not None for o in out["outcomes"])


def test_wilson_bounds():
    lo, hi = ft.wilson(16, 80)
    assert 0.12 < lo < 0.2 < hi < 0.31
    assert ft.wilson(0, 0) is None


def test_freezer_drops_reused_names_and_near_duplicate_text():
    t_new = _task(1, "bio") | {"entry_point": "brand_new_fn", "prompt": "Compute the Wallace melting temperature of a primer.",
                               "reference_code": "def brand_new_fn(s):\n    return 2 * (s.count('A') + s.count('T'))\n"}
    t_name = _task(2, "bio") | {"entry_point": "weight"}
    t_text = _task(3, "bio") | {"entry_point": "zz_unique", "prompt": "Write `weight(observed, strength=50.0)`. Trust given to the observation, between 0 and 1."}
    corp = [("candidates_v3/x", "def weight(observed, strength=50.0):\n    return 1\n"),
            ("candidates_v3/y", "Write `weight(observed, strength=50.0)`. Trust given to the observation, between 0 and 1.")]
    rep = fr.overlap([t_new, t_name, t_text], corp)
    assert rep[t_new["task_id"]]["drop_reasons"] == []
    assert any("entry point" in r for r in rep[t_name["task_id"]]["drop_reasons"])
    assert any("prompt jaccard" in r for r in rep[t_text["task_id"]]["drop_reasons"])


def test_frozen_request_set_has_its_sha_and_dry_runs():
    req = ft.load_requests()
    assert len(req["tasks"]) == 80 and req["n_by_domain"] == {"quantum": 40, "bio": 40} and req["dropped"] == []
    assert all(t["controls"]["pass"] for t in req["tasks"])
    be = ft.DryBackend(req["tasks"])
    out = ft.run(req["tasks"], be, {"quantum": CAL, "bio": None}, lambda i: be.hid.get(i))
    assert out["complete"] and out["metrics"]["bio"]["junior"] == 40  # owner rule: GWAYA alone for an uncalibrated bio judge


def test_infrastructure_error_in_a_batch_makes_the_run_aborted_report_only():
    tasks = [_task(i, "quantum") for i in range(40)]

    class LeaseLostOnBatch2(ft.DryBackend):
        n = 0

        def lease_acquire(self, h):
            self.n += 1
            return self.n == 1

    be = LeaseLostOnBatch2(tasks)
    out = ft.run(tasks, be, {"quantum": CAL}, lambda i: be.hid.get(i))
    assert out["metrics"]["decision"] == "ABORTED" and out["metrics"]["report_only"]
    assert out["batches"][1]["gpu_error"] == "lease_unavailable" and "stopped" in out["batches"][2]


def test_judge_prompt_follows_the_dpo_v4_template_and_is_used_by_the_backend():
    from hivemind.jepa import junior_companion_backends as jb

    req = ft.load_requests()
    for t in req["tasks"]:
        jp = jb.judge_prompt(t["prompt"], t["reference_code"], t["entry_point"])
        assert jp.startswith(t["prompt"].rstrip() + "\n```python\ndef " + t["entry_point"] + "(") and jp.endswith(":\n")

    seen = []

    class J:
        def score(self, prompt, code, domain):
            seen.append(prompt)
            return {"ok": True, "score": -0.5}

    rb = jb.RealBackend(ollama=jb.OllamaHTTP(), leases=jb.SharedLeases(), gwaya=None, judge=J(), frontier=jb.FrontierStub(),
                        domains={"p": "quantum"}, judge_prompts={"p": "p\n```python\ndef f(x):\n"})
    assert rb.judge_score("p", "def f(x):\n    return x\n", "quantum") == -0.5 and seen == ["p\n```python\ndef f(x):\n"]


class _FakeGate:
    ACCEPTED = "ACCEPTED"

    def __init__(self, passing):
        self.passing, self.calls = passing, []

    def gate(self, code, tests, setup, timeout_s, mem_mb, audit):
        from types import SimpleNamespace

        self.calls.append((code, list(tests), setup, timeout_s, mem_mb, audit))
        ok = tests[0] in self.passing
        return SimpleNamespace(accepted=ok, verdict="ACCEPTED" if ok else "REJECTED_TEST")


def _fake_v3b(gate):
    from types import SimpleNamespace

    class ArmClient:
        def __init__(self, client, arm, num_gpu):
            self.client, self.arm, self.num_gpu = client, arm, num_gpu

        def body(self, messages, options, keep_alive):
            return {"model": self.arm, "messages": list(messages), "options": {**(options or {}), "num_gpu": self.num_gpu},
                    "think": False, "keep_alive": keep_alive}

    return SimpleNamespace(Arm=lambda *a: "qwen3.5:9b", ArmClient=ArmClient,
                           oll=SimpleNamespace(Client=lambda timeout: object()), CLIENT_TIMEOUT_S=1,
                           stage_a=SimpleNamespace(gate_mod=gate, gl=SimpleNamespace(GATE_TIMEOUT_S=10, GATE_MEM_MB=2048)))


def test_gwaya_runner_num_predict_overrides_only_the_limit():
    from hivemind.jepa import junior_companion_backends as jb

    gw = jb.GwayaRunner(ollama=jb.OllamaHTTP(), v3b=_fake_v3b(_FakeGate(set())), num_predict=2048)
    b = gw._client("qwen3.5:9b").body([{"role": "user", "content": "x"}],
                                       {"num_ctx": 4096, "num_predict": 512, "seed": 7, "temperature": 0.0}, "5m")
    assert b["options"] == {"num_ctx": 4096, "num_predict": 2048, "seed": 7, "temperature": 0.0, "num_gpu": 999}
    assert b["think"] is False
    gw0 = jb.GwayaRunner(ollama=jb.OllamaHTTP(), v3b=_fake_v3b(_FakeGate(set())))  # None: the loop's own 512 stays
    assert gw0._client("m").body([], {"num_predict": 512}, "5m")["options"]["num_predict"] == 512


def test_gwaya_runner_assert_split_runs_each_assert_alone_in_the_gate():
    from hivemind.jepa import junior_companion_backends as jb

    t = _task(1, "bio") | {"hidden_asserts": ["assert a", "assert b", "assert c", "assert d"], "visible_assert": "assert a"}
    gate = _FakeGate({"assert a", "assert b"})
    gw = jb.GwayaRunner(ollama=jb.OllamaHTTP(), v3b=_fake_v3b(gate))
    assert gw.assert_split(t) is None  # no accepted code
    gw.rows[t["task_id"]] = {"accepted": True, "code": "def f1(x): return x", "hidden": False,
                             "gen": {"calls": 3, "length_stops": 3}}
    sp = gw.assert_split(t)
    assert sp["visible"] is True and sp["hidden"] == [True, True, False, False]
    assert [c[1] for c in gate.calls] == [["assert a"], ["assert a"], ["assert b"], ["assert c"], ["assert d"]]
    assert all(c[2:] == ("", 10, 2048, True) for c in gate.calls)  # same sandbox call as the whole-set verdict
    assert ft.classify(gw.hidden(t["task_id"]), sp) == "CORRECTABLE"  # 2 of 4 = exactly 50 %
    assert gw.assert_split(t) is sp and len(gate.calls) == 5  # cached in the row (lands in the receipt)
    gw.rows["other"] = {"accepted": False, "gen": {"calls": 4, "length_stops": 1}}
    assert gw.length_stops([t["task_id"], "other", "missing"]) == {"calls": 7, "length_stops": 4, "tasks_every_draw_cut": 1,
                                                                    "num_predict": None}


def test_real_run_that_never_started_writes_no_receipt_and_exits_75(tmp_path, monkeypatch):
    meas = ft.seal({"status": "COMPLETE", "judges": {"quantum": {"adapter_dir": "q"}, "bio": {"adapter_dir": "b"}}})
    (tmp_path / "m.json").write_text(json.dumps(meas))
    for d, tag in (("quantum", "p080"), ("bio", "p070")):
        rec = ft.seal({"source": "inner_val", "status": "CALIBRATED",
                       "calibration": {"threshold": -3.0, "target_precision": 0.8, "achieved_precision": 0.8, "n_items": 1,
                                       "n_clusters": 1, "n_accepted": 1, "items_sha256": "x"}})
        (tmp_path / f"junior_judge_calibration_{d}_{tag}.json").write_text(json.dumps(rec))
    seen = {}

    class GW:
        def __init__(self, ollama, num_predict):
            seen["num_predict"], self.rows = num_predict, {}

        def hidden(self, i):
            return None

        def assert_split(self, t):
            return None

    monkeypatch.setattr(ft.jb, "GwayaRunner", GW)
    monkeypatch.setattr(ft.jb, "JudgeProcess", lambda adapters, **kw: seen.update(judge_kw=kw))
    monkeypatch.setattr(ft.jb, "RealBackend", lambda **kw: type("B", (), {"judge_refusals": []})())

    def fake_run(tasks, backend, cals, hidden_fn, hard_stop=None, split_fn=None):
        seen["cals"] = cals
        return {"batches": [{"first": 0, "gpu_error": "lease_unavailable"}], "metrics": {}, "outcomes": []}

    monkeypatch.setattr(ft, "run", fake_run)
    rc = ft.main(["--domain", "bio", "--owner-t4-go", "--hard-stop-utc", "2099-01-01T00:00:00+00:00", "--calibration-dir",
                  str(tmp_path), "--measure-receipt", str(tmp_path / "m.json"), "--receipt", str(tmp_path / "r.json")])
    assert rc == 75 and not (tmp_path / "r.json").exists()
    assert seen["num_predict"] == 2048 and seen["cals"]["bio"].threshold == -3.0
    assert seen["judge_kw"] == {"serve_max_tokens": 512}  # the default serving cap is unchanged


def _real_run_inputs(tmp_path):
    meas = ft.seal({"status": "COMPLETE", "judges": {"quantum": {"adapter_dir": "q"}, "bio": {"adapter_dir": "b"}}})
    (tmp_path / "m.json").write_text(json.dumps(meas))
    for d, tag in (("quantum", "p080"), ("bio", "p070")):
        rec = ft.seal({"source": "inner_val", "status": "CALIBRATED",
                       "calibration": {"threshold": -3.0, "target_precision": 0.8, "achieved_precision": 0.8, "n_items": 1,
                                       "n_clusters": 1, "n_accepted": 1, "items_sha256": "x"}})
        (tmp_path / f"junior_judge_calibration_{d}_{tag}.json").write_text(json.dumps(rec))
    return ["--domain", "bio", "--owner-t4-go", "--hard-stop-utc", "2099-01-01T00:00:00+00:00", "--calibration-dir", str(tmp_path),
            "--measure-receipt", str(tmp_path / "m.json")]


@pytest.mark.parametrize("cap", [None, 512, 768, 1024])
def test_judge_serve_cap_is_passed_to_the_judge_and_recorded_in_the_receipt(tmp_path, monkeypatch, cap):
    args, seen = _real_run_inputs(tmp_path), {}

    class GW:
        def __init__(self, ollama, num_predict):
            self.rows = {"jb_x": {"accepted": True}}

        def hidden(self, i):
            return None

        def assert_split(self, t):
            return None

        def length_stops(self, ids):
            return {"calls": 0}

    from hivemind.jepa import junior_companion_backends as jb_real

    real_judge = jb_real.JudgeProcess
    monkeypatch.setattr(ft.jb, "GwayaRunner", GW)
    monkeypatch.setattr(ft.jb, "JudgeProcess", lambda adapters, **kw: seen.update(kw=kw) or real_judge(adapters, popen=None, **kw))
    monkeypatch.setattr(ft.jb, "RealBackend", lambda **kw: seen.update(judge=kw["judge"]) or type("B", (), {"judge_refusals": []})())
    monkeypatch.setattr(ft.jb, "router_domains", lambda prompts: [])
    monkeypatch.setattr(ft, "run", lambda *a, **k: {"batches": [{"first": 0, "gpu_error": None}], "metrics": {"decision": "PASS"},
                                                    "outcomes": [], "complete": True})
    out = tmp_path / "r.json"
    assert ft.main([*args, "--receipt", str(out), *([] if cap is None else ["--judge-serve-cap", str(cap)])]) == 0
    want = 512 if cap is None else cap
    rec = json.loads(out.read_text())
    assert rec["judge_serve_cap"] == want and ft.seal(rec)["receipt_sha256"] == rec["receipt_sha256"]
    assert seen["kw"] == {"serve_max_tokens": want} and seen["judge"].serve_max_tokens == want
    # the cap reaches the worker request; without the serving cap (replay) nothing but the scorer's own 1024 applies
    sent = []
    monkeypatch.setattr(seen["judge"], "request", lambda payload, timeout_s=120.0: sent.append(payload) or {"ok": True})
    seen["judge"].score("p", "c", "bio")
    seen["judge"].score("p", "c", "bio", serve_cap=False)
    assert [s["cap_tokens"] for s in sent] == [want, None] and seen["judge"].max_len == 1024


@pytest.mark.parametrize("bad", ["511", "1025", "0", "abc"])
def test_judge_serve_cap_outside_512_to_1024_is_rejected(tmp_path, bad, capsys):
    with pytest.raises(SystemExit) as exc:
        ft.main(["--dry-run", "--judge-serve-cap", bad])
    assert exc.value.code == 2 and "--judge-serve-cap" in capsys.readouterr().err
    assert ft.serve_cap("512") == 512 and ft.serve_cap("1024") == 1024


def test_dry_run_reports_the_serve_cap_and_defaults_are_unchanged(capsys):
    from hivemind.jepa import junior_companion_backends as jb_real

    assert jb_real.SERVE_MAX_TOKENS == 512 and jb_real.SCORER_MAX_LEN == 1024
    assert jb_real.JudgeProcess({"bio": "b"}).serve_max_tokens == 512
    assert ft.main(["--dry-run", "--domain", "bio"]) == 0
    assert json.loads(capsys.readouterr().out)["judge_serve_cap"] == 512


def test_reference_subprocess_codec_round_trips_exactly():
    import math as _m
    from fractions import Fraction

    import junior_ref_subprocess as jr
    import numpy as np

    vals = [None, True, 0, -3, 2**80, 0.1, -0.0, float("inf"), "s", 1 + 2j, (1, [2.5, (3j,)]), {(1, 2): "a", 3: None},
            {1, 2}, Fraction(1, 3), np.float64(0.1), np.complex128(1j), np.int64(7), np.array([[1 + 1j, 2], [3, 4]]),
            np.array(0.5, dtype=np.float32)]
    back = jr.decode(json.loads(json.dumps(jr.encode(vals))))
    for a, b in zip(vals, back):
        assert type(a) is type(b), (a, b)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
        else:
            assert repr(a) == repr(b)
    assert _m.isnan(jr.decode(json.loads(json.dumps(jr.encode(float("nan"))))))
    with pytest.raises(TypeError):
        jr.encode(object())


def test_reference_function_runs_out_of_process_and_reraises():
    import os

    import junior_ref_subprocess as jr

    f = jr.RefFunction("import os\ndef g(x, y=1):\n    if x < 0:\n        raise ValueError('neg')\n"
                       "    return (os.getpid(), x / 3, complex(x, y))\n", "g", timeout_s=60)
    pid, q, z = f(1.0, y=2)
    assert pid != os.getpid() and q == 1.0 / 3 and z == complex(1.0, 2)
    with pytest.raises(ValueError, match="neg"):
        f(-1)
    with pytest.raises(RuntimeError):
        jr.RefFunction("def g(:\n", "g", timeout_s=60)()


def test_dry_backend_passes_runs_in_a_subprocess_with_timeout():
    code = "def h(x):\n    return x + 1\n"
    assert ft.DryBackend._passes(code, ["assert h(1) == 2", "assert h(2) == 3"])
    assert not ft.DryBackend._passes(code, ["assert h(1) == 2", "assert h(2) == 4"])
    assert not ft.DryBackend._passes("raise SystemExit(3)\n", [])
    assert not ft.DryBackend._passes("while True:\n    pass\n", [], timeout_s=1.0)
