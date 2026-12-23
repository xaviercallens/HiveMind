# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for the junior companion's first-test runner and the request-set freezer (no GPU, no Ollama)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

from hivemind.jepa.junior_companion_t4 import JudgeCalibration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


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


def test_decision_rule():
    class O:
        def __init__(self, i, by):
            self.task_id, self.handled_by, self.reason, self.gwaya = i, by, "r", ["VERIFIED"]

    tasks = [{"task_id": str(i), "domain": "quantum"} for i in range(50)]
    outs = [O(str(i), "junior" if i < 12 else "frontier") for i in range(50)]
    hidden = {str(i): i != 0 for i in range(50)}  # 1 wrong of 12 junior answers
    m = ft.score(outs, tasks, hidden, {})
    assert m["all"]["jacs"] == 11 / 50 and m["decision"] == "PASS"
    hidden["1"] = hidden["2"] = False  # 3 / 12 = 25 % false-accept
    assert ft.score(outs, tasks, hidden, {})["decision"] == "FAIL"
    few = [O(str(i), "junior" if i < 5 else "frontier") for i in range(50)]
    assert ft.score(few, tasks, hidden, {})["decision"] == "INCONCLUSIVE"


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
