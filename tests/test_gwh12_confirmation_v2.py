"""GW-H1/H2 verifier confirmation v2: set freezing, agreement logic, negative controls, resume and hard stop.  CPU only."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
RUNNER = ROOT / "scripts/autoresearch_verify/gw_h1_h2/run_gwh12_verifier_confirmation_v2.py"
_spec = importlib.util.spec_from_file_location("gwh12_v2", RUNNER)
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)

import e15_gate as g  # noqa: E402

needs_sandbox = pytest.mark.skipif(not g.gate_available(), reason="user-namespace sandbox unavailable")
PROMPT = "Write a function to return the elements of a list in ascending order."
VISIBLE = "assert order([3, 1, 2]) == [1, 2, 3]"
GOOD = "def order(x):\n    return sorted(x)\n"
GOOD2 = "def order(x):\n    out = list(x)\n    out.sort()\n    return out\n"
GOOD3 = "def order(x):\n    return sorted(x, key=lambda v: v)\n"
OVERFIT = "def order(x):\n    return [1, 2, 3]\n"


class StubTier:
    """attempt() answers from a dict {idx: code}; every listed code passes the visible test."""

    def __init__(self, codes: dict, accepted: bool = True) -> None:
        self.codes, self.accepted, self.calls = codes, accepted, []

    def attempt(self, p, messages, idx, sample):
        self.calls.append(idx)
        code = self.codes.get(idx)
        return {"code": code or "", "visible": code is not None and self.accepted, "wrapper_ok": True, "hidden": True, "seconds": 1.0, "feedback": ""}


P = SimpleNamespace(messages=[], user_text=PROMPT)


# ---------------------------------------------------------------- the frozen set
def test_fresh_set_is_frozen_and_unused():
    ps = v2.fresh_problems()
    ids = [p.key for p in ps]
    assert len(ids) == v2.N_FRESH == 241 and v2.ids_sha(ids) == v2.FRESH_IDS_SHA256
    assert not set(ids) & v2.used_ids()
    assert all(11 <= p.task_id <= 510 for p in ps)  # MBPP full/test; train/validation are 511+
    assert all(len(p.visible_tests) == 1 for p in ps)


def test_problem_from_earlier_lists_is_refused():
    stage_a_id = json.loads(v2.USED_RECEIPTS[0].read_text())["dev_ids"][0]
    confirm_id = json.loads(v2.USED_RECEIPTS[1].read_text())["per_problem"][0]["key"]
    used = v2.used_ids()
    for bad in (stage_a_id, confirm_id, "mbpp-" + str(next(iter(used)).split("-")[1])):
        assert bad in used
        with pytest.raises(SystemExit, match="already used"):
            v2.refuse_used(["mbpp-174", bad], used)
    v2.refuse_used(["mbpp-174"], used)  # a fresh one passes


def test_prereg_states_the_frozen_values():
    text = v2.PREREG.read_text()
    for needle in (v2.FRESH_IDS_SHA256, v2.LAYER_SHA256, str(v2.FRESH_SEED), "241"):
        assert needle in text


# ---------------------------------------------------------------- agreement
def test_same_program_is_not_agreement():
    # byte-identical, and the same program with other layout/comments: neither counts, both use up a draw
    tier = StubTier({200: GOOD, 201: GOOD + "# again\n", 202: "def order(x):\n\n    return   sorted(x)\n"})
    d = v2.draw_agreeing(tier, P, False, GOOD, 1)
    assert d["codes"] == [] and d["identical_skipped"] == 3 and tier.calls == [200, 201, 202]
    r = v2.agreement(GOOD, d["codes"], 1, PROMPT, VISIBLE, "")
    assert not r.verified and "only 0 of 1" in r.reason


def test_first_candidate_reused_as_its_own_second_is_not_agreement():
    r = v2.agreement(GOOD, [], 1, PROMPT, VISIBLE, "")
    assert not r.verified


def test_three_candidates_needed_on_1_5b():
    assert v2.NEED == {"1.5b": 2, "3b": 1, "7b": 1}
    tier = StubTier({200: GOOD2, 201: GOOD2, 202: GOOD2, 203: GOOD3})
    d = v2.draw_agreeing(tier, P, False, GOOD, 2)
    assert d["codes"] == [GOOD2, GOOD3] and d["identical_skipped"] == 2 and len(tier.calls) == 4
    short = v2.agreement(GOOD, [GOOD2], 2, PROMPT, VISIBLE, "")
    assert not short.verified and "only 1 of 2" in short.reason


def test_budget_is_three_draws_per_needed_candidate():
    tier = StubTier({})
    assert v2.draw_agreeing(tier, P, False, GOOD, 1)["calls"] == 3
    assert v2.draw_agreeing(StubTier({}), P, False, GOOD, 2)["calls"] == 6


def test_unaccepted_draws_are_skipped():
    d = v2.draw_agreeing(StubTier({200: GOOD2}, accepted=False), P, False, GOOD, 1)
    assert d["codes"] == [] and d["not_accepted"] == 3


@needs_sandbox
def test_two_distinct_agreeing_candidates_verify_and_a_disagreeing_third_does_not():
    assert v2.agreement(GOOD, [GOOD2], 1, PROMPT, VISIBLE, "").verified
    assert v2.agreement(GOOD, [GOOD2, GOOD3], 2, PROMPT, VISIBLE, "").verified
    assert not v2.agreement(GOOD, [GOOD2, OVERFIT], 2, PROMPT, VISIBLE, "").verified  # passes the visible test, disagrees on generated inputs


# ---------------------------------------------------------------- policy, decisions
def test_per_tier_policy():
    pol = SimpleNamespace(k_initial_samples_15b=4, max_repair_rounds_15b=0, k_initial_samples_3b=3, max_repair_rounds_3b=1,
                          max_false_verified_rate_15b=0.075, max_false_verified_rate_3b=0.075, max_false_verified_rate_7b=0.055)
    cfg = v2.arm_cfg(pol)
    assert cfg["7b"][0] == cfg["7b"][1] == (3, 3, False)  # E16 loop kept on 7b
    assert cfg["1.5b"][1] == (4, 0, True) and cfg["3b"][1] == (3, 1, True)
    assert [cfg[t][2] for t in v2.TIERS] == [0.075, 0.075, 0.055]


def test_verdicts():
    mk = lambda *d: {f"t{i}": {"a": {"decision": x}} for i, x in enumerate(d)}  # noqa: E731
    assert v2.overall_verdict(mk("PASS", "PASS", "PASS")) == "MET"
    assert v2.overall_verdict(mk("PASS", "INCONCLUSIVE_TOO_FEW_VERIFIED", "PASS")) == "INCONCLUSIVE"
    assert v2.overall_verdict(mk("PASS", "INCONCLUSIVE_TOO_FEW_VERIFIED", "FAIL")) == "NOT_MET"
    assert v2.MIN_VERIFIED == 100 and v2.PRIMARY == "a" and v2.ENDPOINTS == ("visible", "a")


def row(acc, status="VERIFIED", hidden=True, s=1.0):
    return {"accepted": acc, "calls": 1, "seconds": s, "extra_calls": 0, "extra_seconds": 0.0, "hidden": hidden, "a": [status, ""]}


def test_ladder_escalates_and_counts_cost():
    pp = [{"key": "a", "1.5b": {"candidate": row(True)}, "3b": {"candidate": row(True)}, "7b": {"candidate": row(True)}},
          {"key": "b", "1.5b": {"candidate": row(True, "AUDITED")}, "3b": {"candidate": row(True, hidden=False)}, "7b": {"candidate": row(True)}},
          {"key": "c", "1.5b": {"candidate": row(False)}, "3b": {"candidate": row(False)}, "7b": {"candidate": row(True, "AUDITED")}}]
    s = v2.ladder_summary(pp, v2.TIERS)
    assert (s["verified"], s["false_verified"], s["gpu_seconds"]) == (2, 1, 1 + 2 + 3)
    assert s["problems_reaching_tier"] == {"1.5b": 3, "3b": 2, "7b": 1}


# ---------------------------------------------------------------- checkpoint, hard stop
def test_checkpoint_resume_and_header_mismatch(tmp_path):
    path = tmp_path / "r.json.partial.jsonl"
    c = v2.Checkpoint(path, {"x": 1})
    c.add("3b", "mbpp-1", {"accepted": False}, {"accepted": False})
    again = v2.Checkpoint(path, {"x": 1})
    assert ("3b", "mbpp-1") in again.rows
    with pytest.raises(SystemExit, match="different run"):
        v2.Checkpoint(path, {"x": 2})


def test_hard_stop_raises_before_the_next_problem(tmp_path):
    pol = SimpleNamespace(k_initial_samples_15b=4, max_repair_rounds_15b=0, k_initial_samples_3b=3, max_repair_rounds_3b=1,
                          max_false_verified_rate_15b=0.075, max_false_verified_rate_3b=0.075, max_false_verified_rate_7b=0.055)
    ck = v2.Checkpoint(tmp_path / "p.jsonl", {})
    past = datetime.now(timezone.utc) - timedelta(seconds=1)
    with pytest.raises(v2.HardStop):
        v2.measure(object(), [SimpleNamespace(key="mbpp-1")], pol, ck, hard_stop=past)
    assert ck.rows == {}


@needs_sandbox
def test_main_refuses_existing_receipt_and_t4_without_hard_stop(tmp_path):
    r = tmp_path / "r.json"
    r.write_text("{}")
    with pytest.raises(SystemExit, match="exists"):
        v2.main(["--fake", "--receipt", str(r)])
    with pytest.raises(SystemExit, match="hard-stop"):
        v2.main(["--receipt", str(tmp_path / "new.json"), "--owner-t4-go"])


@needs_sandbox
def test_fake_wiring_check_and_resume(tmp_path):
    r = tmp_path / "fake.json"
    assert v2.main(["--fake", "--fake-problems", "2", "--receipt", str(r)]) == 0
    d = json.loads(r.read_text())
    assert d["mode"] == "fake-selfcheck" and set(d["tiers"]) == set(v2.TIERS) and len(d["per_problem"]) == 2
    assert d["verdict"] == "INCONCLUSIVE"  # 2 problems cannot reach the 100-VERIFIED floor
    assert d["tiers"]["7b"]["a"]["candidate"] == d["tiers"]["7b"]["a"]["control"]
    r.unlink()
    assert v2.main(["--fake", "--fake-problems", "2", "--receipt", str(r)]) == 0  # resumes from the partial file
    assert json.loads(r.read_text())["resumed_rows"] == 6


def test_vram_guard_stops_before_generating(tmp_path):
    pol = SimpleNamespace(k_initial_samples_15b=4, max_repair_rounds_15b=0, k_initial_samples_3b=3, max_repair_rounds_3b=1,
                          max_false_verified_rate_15b=0.075, max_false_verified_rate_3b=0.075, max_false_verified_rate_7b=0.055)

    def low() -> None:
        raise v2.HardStop("free VRAM 100 MiB is below the floor")

    ck = v2.Checkpoint(tmp_path / "p.jsonl", {})
    with pytest.raises(v2.HardStop):
        v2.measure(object(), [SimpleNamespace(key="mbpp-1")], pol, ck, guard=low)
    assert ck.rows == {}
