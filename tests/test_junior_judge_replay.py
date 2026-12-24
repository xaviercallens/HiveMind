# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for the judge replay diagnostic (fakes only: no GPU, no lease, no Ollama, no network)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hivemind.jepa import junior_companion_backends as jb  # noqa: E402
from hivemind.jepa.junior_companion_t4 import FLOOR_MIB  # noqa: E402

_spec = importlib.util.spec_from_file_location("junior_judge_replay", ROOT / "scripts" / "junior_judge_replay.py")
jr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jr)

UTC = timezone.utc  # noqa: UP017
EMPTY = 14_912
T0 = datetime(2026, 12, 24, 15, 0, tzinfo=UTC)
#: thresholds the three real runs used (their receipts), plus the two other calibrated tags
REAL_THRESHOLDS = {"quantum": {"p060": -5.2562031745910645, "p070": -4.152673721313477, "p080": -3.0584805011749268},
                   "bio": {"p060": -6.747608184814453, "p070": -5.6195502281188965, "p080": None}}


@pytest.fixture(autouse=True)
def _nothing_real(monkeypatch):
    """No network, and no lease, Ollama, judge process or nvidia-smi unless a test installs a fake."""
    import urllib.request

    def blocked(*a, **k):
        raise AssertionError("real GPU / lease / Ollama / network access in a CPU test")

    monkeypatch.setattr(urllib.request, "urlopen", blocked)
    for name in ("SharedLeases", "OllamaHTTP", "JudgeProcess", "nvidia_free_mib"):
        monkeypatch.setattr(jb, name, blocked)
    monkeypatch.setattr(jr, "mem_available_gb", lambda: 24.0)
    monkeypatch.setattr(jr, "FREE_BACK_WAIT_S", 0.05)


# ------------------------------------------------------------------------------------------- fakes


def tok(text: str) -> int:
    return len(text) // 4


class GPU:
    def __init__(self, other_mib: int = 0):
        self.judge_mib, self.other_mib = 0, other_mib

    def free(self):
        return EMPTY - self.other_mib - self.judge_mib


class FakeLeases:
    def __init__(self, ok=True):
        self.ok, self.is_held, self.released, self.acquired = ok, False, 0, 0

    def acquire(self, info=None):
        self.acquired += 1
        self.is_held = self.ok
        return self.ok

    def release(self):
        self.is_held = False
        self.released += 1

    def held(self):
        return self.is_held


class FakeOllama:
    def __init__(self, resident=()):
        self.resident = list(resident)

    def foreign(self):
        return list(self.resident)


class FakeJudge:
    """Loads 5,700 MiB, then keeps a high-water mark of 1.5 MiB per token of the longest input scored so far."""

    def __init__(self, gpu, *, load_mib=5_700, mib_per_token=1.5, scores=None, tokens=None, before=None, on_score=None):
        self.gpu, self.load_mib, self.mib_per_token = gpu, load_mib, mib_per_token
        self.scores, self.tokens, self.before, self.on_score = scores or {}, tokens or {}, before, on_score
        self.calls: list[tuple] = []
        self.loaded = self.killed = self.unloaded = False

    def load(self):
        self.loaded = True
        self.gpu.judge_mib = self.load_mib
        return {"event": "loaded", "load_s": 1.0}

    def n_tokens(self, prompt, code):
        return self.tokens.get(code, tok(prompt + code))

    def request(self, payload):
        assert payload["op"] == "tokens"
        return {"ok": True, "n_tokens": tok(payload["text"])}

    def score(self, prompt, code, domain, serve_cap=True):
        if self.killed:
            raise jb.JudgeError("judge worker exited (rc=-9)")
        self.calls.append((prompt, code, domain, serve_cap))
        if self.before:
            self.before(self, code)
        n = self.n_tokens(prompt, code)
        if n > jb.SCORER_MAX_LEN:
            return {"ok": False, "reason": f"too_long: {n} > max_len {jb.SCORER_MAX_LEN}", "n_tokens": n}
        self.gpu.judge_mib = max(self.gpu.judge_mib, int(self.load_mib + self.mib_per_token * n))
        if self.on_score:
            self.on_score(self, code)
        return {"ok": True, "score": self.scores.get(code, -2.0 - (len(code) % 7)), "n_tokens": n, "s": 0.25}

    def stats(self):
        return {"ok": True, "torch_peak_allocated_mib": 6_000.0}

    def unload(self):
        self.unloaded = True
        self.gpu.judge_mib = 0
        return -9 if self.killed else 0

    def kill(self):
        self.killed = True
        self.gpu.judge_mib = 0


def cand(run: str, i: int, *, domain="quantum", status="VERIFIED", hidden=True, handled="junior", chars=400) -> dict:
    prompt = f"Write f{i}().\n```python\ndef f{i}():\n"
    code = f"    return {i}  # " + "x" * chars + "\n"
    return {"key": f"{run}:t{i}", "run": run, "domain": domain, "task_id": f"t{i}", "gwaya_status": status, "gwaya_reason": "r",
            "hidden": hidden, "handled": handled, "real_refusal_n_tokens": None, "prompt_sha256": jr.sha256_text(prompt),
            "code_sha256": jr.sha256_text(code), "judge_prompt": prompt, "code": code}


def make_replay(tmp_path, cands, *, gpu=None, leases=None, ollama=None, judge=None, hard_stop=None, clock=None, ram=24.0):
    gpu = gpu or GPU()
    judge = judge or FakeJudge(gpu)
    made = []

    def factory():
        made.append(judge)
        return judge

    ck = jr.Checkpoint(tmp_path / "scores.jsonl", {"h": 1})
    rp = jr.Replay(cands, ck, hard_stop or T0 + timedelta(minutes=45), leases=leases or FakeLeases(), ollama=ollama or FakeOllama(),
                   judge_factory=factory, free_fn=gpu.free, ram_fn=lambda: ram, clock=clock or (lambda: T0), sleep=lambda s: None,
                   watch_period_s=0.01, log=lambda s: None)
    return rp, ck, gpu, judge, made


# ------------------------------------------------------------------------------------------- inputs


def frozen():
    tasks = jr.load_requests()["tasks"]
    recs = {s.run: jr.load_source(s, jr.source_path(s, None)) for s in jr.SOURCES}
    return tasks, recs, jr.build_candidates(recs, tasks)


def test_candidates_of_the_three_frozen_receipts_counts_statuses_and_d1():
    tasks, recs, cands = frozen()
    by_run = {s.run: [c for c in cands if c["run"] == s.run] for s in jr.SOURCES}
    assert {r: len(v) for r, v in by_run.items()} == {"quantum_run1": 27, "quantum_run2": 38, "bio": 40} and len(cands) == 105

    def split(run, status):
        g = [c for c in by_run[run] if c["gwaya_status"] == status]
        return sum(c["hidden"] for c in g), sum(not c["hidden"] for c in g)

    # AUDITED first candidates: hidden-correct / hidden-wrong (the CPU diagnostic D1: G1 / G2)
    assert split("quantum_run1", "AUDITED") == (7, 5) and split("quantum_run2", "AUDITED") == (13, 8) and split("bio", "AUDITED") == (10, 1)
    assert split("quantum_run1", "VERIFIED") == (13, 2) and split("quantum_run2", "VERIFIED") == (16, 1) and split("bio", "VERIFIED") == (28, 1)
    assert {s.run: jr.d1_split(recs[s.run]) for s in jr.SOURCES} == {
        "quantum_run1": {"gwaya_rejected": 25, "G0": 13, "G1": 7, "G2": 5},
        "quantum_run2": {"gwaya_rejected": 23, "G0": 2, "G1": 13, "G2": 8},
        "bio": {"gwaya_rejected": 11, "G0": 0, "G1": 10, "G2": 1}}
    handled = {r: {h: sum(c["handled"] == h for c in v) for h in ("junior", "judge_veto", "gwaya_rejected")} for r, v in by_run.items()}
    assert handled == {"quantum_run1": {"junior": 15, "judge_veto": 0, "gwaya_rejected": 12},
                       "quantum_run2": {"junior": 14, "judge_veto": 3, "gwaya_rejected": 21},
                       "bio": {"junior": 26, "judge_veto": 3, "gwaya_rejected": 11}}
    # only VERIFIED candidates reached the real judge; every status is VERIFIED or AUDITED
    assert all((c["gwaya_status"] == "VERIFIED") == (c["handled"] != "gwaya_rejected") for c in cands)
    assert {c["gwaya_status"] for c in cands} == {"VERIFIED", "AUDITED"}
    assert len({c["key"] for c in cands}) == 105 and all(c["domain"] == ("bio" if c["run"] == "bio" else "quantum") for c in cands)


def test_judge_prompt_is_the_runners_and_the_length_refusals_map_to_the_vetoes():
    tasks, recs, cands = frozen()
    by_id = {t["task_id"]: t for t in tasks}
    for c in cands:
        t = by_id[c["task_id"]]
        assert c["judge_prompt"] == jb.judge_prompt(t["prompt"], t["reference_code"], t["entry_point"])
        assert c["code"] == recs[c["run"]]["gwaya_rows"][c["task_id"]]["code"]
        assert "judge_prompt" not in jr.public(c) and "code" not in jr.public(c)
    refused = {c["key"]: c["real_refusal_n_tokens"] for c in cands if c["real_refusal_n_tokens"] is not None}
    assert refused == {"quantum_run2:jq_ramsey_p1": 716, "quantum_run2:jq_dephasing_channel": 667,
                       "quantum_run2:jq_required_code_distance": 911, "bio:jb_needleman_wunsch_score": 527,
                       "bio:jb_hwe_chi_square": 570, "bio:jb_tm_basic_long_oligo": 534}
    assert all(c["handled"] == "judge_veto" for c in cands if c["key"] in refused)
    # no match when the receipt has a different number of vetoes and refusals
    rec = dict(recs["bio"], judge_refusals=recs["bio"]["judge_refusals"][:2])
    assert jr.refusal_tokens(rec) == {}


def test_run_meta_reads_the_thresholds_the_runs_used():
    _, recs, _ = frozen()
    thr = {d: {t: {"threshold": v} for t, v in tags.items()} for d, tags in REAL_THRESHOLDS.items()}
    meta = {s.run: jr.run_meta(s, recs[s.run], thr) for s in jr.SOURCES}
    assert [(m["threshold_tag"], round(m["threshold"], 3)) for m in meta.values()] == [("p060", -5.256), ("p080", -3.058), ("p070", -5.620)]
    assert [m["real"] for m in meta.values()] == [{"junior": 15, "correct": 13, "wrong": 2}, {"junior": 14, "correct": 13, "wrong": 1},
                                                  {"junior": 26, "correct": 26, "wrong": 0}]
    assert [m["num_predict"] for m in meta.values()] == [512, 2048, 2048]
    thr["bio"]["p070"]["threshold"] = -5.0  # a calibration receipt that is not the one the run used
    with pytest.raises(jr.Refused):
        jr.run_meta(jr.SOURCES[2], recs["bio"], thr)


def test_a_changed_receipt_a_broken_seal_or_a_wrong_count_is_refused(tmp_path):
    src = jr.SOURCES[2]
    raw = jr.source_path(src, None).read_bytes()
    rec = json.loads(raw)
    rec["outcomes"][0]["hidden_correct"] = not rec["outcomes"][0]["hidden_correct"]
    changed = tmp_path / src.original
    changed.write_text(json.dumps(rec))
    with pytest.raises(jr.Refused, match="sha256"):
        jr.load_source(src, jr.source_path(src, tmp_path))
    # the file hash is right but the seal is not the pinned one
    with pytest.raises(jr.Refused, match="seal"):
        jr.load_source(src._replace(file_sha256=hashlib.sha256(changed.read_bytes()).hexdigest()), changed)
    with pytest.raises(jr.Refused):
        jr.load_source(src, tmp_path / "missing.json")
    tasks, recs, _ = frozen()
    short = dict(recs["bio"], outcomes=recs["bio"]["outcomes"][:-1])
    with pytest.raises(jr.Refused, match="expected 40"):
        jr.build_candidates({**recs, "bio": short}, tasks)
    assert jr.main(["--dry-run", "--source-dir", str(tmp_path)]) == 2  # the changed copy stops the dry run too


def test_probe_is_built_inside_the_window_so_that_it_is_scored():
    prompt, code, n = jr.build_probe(tok)
    assert 960 <= n <= 1024 == jb.SCORER_MAX_LEN and tok(prompt + code) == n and prompt == jr.PROBE_PROMPT
    assert tok(prompt + jr.probe_code(code.count("\n"))) > 1024  # one more line would be refused
    with pytest.raises(RuntimeError):
        jr.build_probe(lambda text: 5)  # never reaches the window
    with pytest.raises(RuntimeError):
        jr.build_probe(lambda text: 100 * len(text))  # jumps over it


# ------------------------------------------------------------------------------------------- GPU phase (fakes)


def test_complete_attempt_probes_first_scores_everything_uncapped_and_cleans_up(tmp_path):
    cands = [cand("quantum_run2", i, chars=200 + 300 * i) for i in range(6)] + [cand("bio", 9, domain="bio", chars=5000)]
    rp, ck, gpu, judge, made = make_replay(tmp_path, cands)
    att = rp.run()
    assert att["status"] == "COMPLETE" and att["why"] is None and att["n_pending"] == 7 and att["n_scored"] == 7
    # one probe per adapter before any candidate; nothing is ever scored under the serving cap
    assert [c[2] for c in judge.calls[:2]] == ["bio", "quantum"] and all(c[0] == jr.PROBE_PROMPT for c in judge.calls[:2])
    assert [c[1] for c in judge.calls[2:]] == [c["code"] for c in cands] and all(c[3] is False for c in judge.calls)
    assert [p["domain"] for p in ck.probes] == ["bio", "quantum"] and all(p["ok"] and 960 <= p["n_tokens"] <= 1024 for p in ck.probes)
    assert ck.probes[0]["first_forward_pass"] and not ck.probes[1]["first_forward_pass"]
    # the 5,000-character candidate is over the scorer's 1024 tokens: refused, recorded, never truncated
    long = ck.scores["bio:t9"]
    assert long["ok"] is False and long["n_tokens"] > 1024 and long["score"] is None and "too_long" in long["reason"]
    assert all(ck.scores[c["key"]]["ok"] for c in cands[:6])
    # leases released, judge unloaded, VRAM recorded: before / after the load, minimum in the probe and in scoring
    assert rp.leases.released == 1 and judge.unloaded and not judge.killed and gpu.free() == EMPTY
    assert att["free_before_load_mib"] == EMPTY and att["free_after_load_mib"] == EMPTY - 5_700 and att["after_unload"]["back"]
    v = jr.vram_summary(ck)
    peak = EMPTY - int(5_700 + 1.5 * ck.probes[0]["n_tokens"])
    assert v["min_free_probe_mib"] == peak == v["min_free_scoring_mib"] == v["min_free_overall_mib"] and v["floor_breach"] is None
    assert v["judge_peak_mib"] == EMPTY - peak and v["free_after_unload_mib"] == EMPTY and v["free_after_load_mib"] == EMPTY - 5_700
    # the checkpoint on disk holds the same lines
    back = jr.Checkpoint(ck.path, {"h": 1})
    assert back.scores == ck.scores and len(back.probes) == 2 and [a["status"] for a in back.attempts] == ["COMPLETE"]
    with pytest.raises(jr.Refused, match="header"):
        jr.Checkpoint(ck.path, {"h": 2})


def test_interrupted_attempt_resumes_without_rescoring(tmp_path):
    cands = [cand("quantum_run2", i) for i in range(8)]
    clock = {"now": T0}

    def stop_after_three(judge, code):
        if code == cands[2]["code"]:
            clock["now"] = T0 + timedelta(hours=1)  # past the hard stop

    gpu = GPU()
    rp, ck, _, judge, _ = make_replay(tmp_path, cands, gpu=gpu, judge=FakeJudge(gpu, on_score=stop_after_three),
                                      clock=lambda: clock["now"])
    att = rp.run()
    assert att["status"] == "INTERRUPTED" and "hard stop" in att["why"] and att["n_scored"] == 3
    assert sorted(ck.scores) == [c["key"] for c in cands[:3]] and rp.leases.released == 1 and judge.unloaded
    # second attempt: a fresh judge scores the probe and the five missing candidates only
    rp2, ck2, _, judge2, _ = make_replay(tmp_path, cands)
    assert [c["key"] for c in rp2.pending()] == [c["key"] for c in cands[3:]]
    att2 = rp2.run()
    assert att2["status"] == "COMPLETE" and att2["n_pending"] == 5 and att2["n_scored"] == 5
    assert [c[1] for c in judge2.calls[1:]] == [c["code"] for c in cands[3:]]
    assert [a["status"] for a in ck2.attempts] == ["INTERRUPTED", "COMPLETE"] and len(ck2.scores) == 8 and len(ck2.probes) == 2
    rows = jr.merged_rows(cands, ck2)
    assert all(r["ok"] and "code" not in r and "judge_prompt" not in r for r in rows)
    # a checkpoint line scored on other inputs is refused
    other = [dict(cands[0], code_sha256="0" * 64)] + cands[1:]
    with pytest.raises(jr.Refused, match="other inputs"):
        jr.merged_rows(other, ck2)


@pytest.mark.parametrize("case", ["lease", "foreign", "vram", "ram", "ollama_down"])
def test_never_started_loads_nothing_and_writes_nothing(tmp_path, case):
    cands = [cand("bio", i, domain="bio") for i in range(3)]
    kw: dict = {}
    if case == "lease":
        kw["leases"] = FakeLeases(ok=False)  # held by someone else
    elif case == "foreign":
        kw["ollama"] = FakeOllama(["qwen3.5:9b"])
    elif case == "vram":
        kw["gpu"] = GPU(other_mib=EMPTY - 13_299)  # 13,299 - 9,000 < 4,300
    elif case == "ram":
        kw["ram"] = 9.5
    else:
        class Down:
            def foreign(self):
                raise jb.OllamaError("GET /api/ps: URLError")

        kw["ollama"] = Down()
    rp, ck, gpu, judge, made = make_replay(tmp_path, cands, **kw)
    with pytest.raises(jr.NotStarted):
        rp.run()
    assert made == [] and not judge.loaded and not ck.path.exists() and ck.attempts == []
    assert rp.leases.is_held is False and rp.leases.released == (0 if case == "lease" else 1)


def test_admission_passes_exactly_at_need_plus_floor(tmp_path):
    assert jr.ADMISSION_MIB == 9_000  # the scheduler's 8,000 for the judge + 1,000 for the probe near 1,024 tokens
    rp, ck, gpu, judge, _ = make_replay(tmp_path, [cand("bio", 1, domain="bio")], gpu=GPU(other_mib=EMPTY - 13_300))
    att = rp.run()  # 13,300 - 9,000 = 4,300: admitted, and the headroom after the load is enough for the probe
    assert att["status"] == "COMPLETE" and att["free_after_load_mib"] == 13_300 - 5_700 >= FLOOR_MIB + jr.PROBE_HEADROOM_MIB


def test_floor_breach_kills_the_judge_and_seals_an_aborted_attempt(tmp_path):
    cands = [cand("quantum_run2", i) for i in range(6)]

    def blow_up(judge, code):
        if code == cands[3]["code"]:
            judge.gpu.judge_mib = EMPTY - FLOOR_MIB + 1  # one MiB under the floor

    gpu = GPU()
    rp, ck, _, judge, _ = make_replay(tmp_path, cands, gpu=gpu, judge=FakeJudge(gpu, on_score=blow_up))
    att = rp.run()
    assert att["status"] == "ABORTED" and "floor" in att["why"] and att["floor_breach"]["free_mib"] == FLOOR_MIB - 1
    assert judge.killed and rp.leases.released == 1 and gpu.free() == EMPTY
    assert len(ck.scores) <= 4 and "quantum_run2:t5" not in ck.scores and rp.events[0]["event"] == "floor_breach"
    assert jr.vram_summary(ck)["floor_breach"]["free_mib"] == FLOOR_MIB - 1


def test_headroom_guards_stop_before_the_floor(tmp_path):
    # a load that leaves only 7,212 MiB free: under floor + 3,000, so the ~1,000-token probe is not attempted
    gpu = GPU()
    rp, ck, _, judge, _ = make_replay(tmp_path, [cand("bio", 1, domain="bio")], gpu=gpu, judge=FakeJudge(gpu, load_mib=7_700))
    att = rp.run()
    assert att["status"] == "ABORTED" and "headroom guard" in att["why"] and judge.calls == [] and ck.probes == []
    assert not judge.killed and judge.unloaded and rp.leases.released == 1 and att["floor_breach"] is None
    # a judge that keeps reserving more: stopped at floor + 1,000, the floor itself is never reached
    gpu2 = GPU()

    def creep(judge, code):
        judge.gpu.judge_mib += 900

    cands = [cand("quantum_run2", i) for i in range(12)]
    rp2, ck2, _, judge2, _ = make_replay(tmp_path / "b", cands, gpu=gpu2, judge=FakeJudge(gpu2, on_score=creep))
    att2 = rp2.run()
    assert att2["status"] == "ABORTED" and "headroom guard" in att2["why"] and att2["floor_breach"] is None
    assert 0 < len(ck2.scores) < 12 and min(v for v in att2["min_free_by_phase_mib"].values()) >= FLOOR_MIB


@pytest.mark.parametrize("case", ["lease_lost", "foreign", "judge_error"])
def test_interruptions_that_are_not_vram_keep_the_checkpoint(tmp_path, case):
    cands = [cand("quantum_run2", i) for i in range(5)]
    leases, ollama = FakeLeases(), FakeOllama()

    def trouble(judge, code):
        if code != cands[1]["code"]:
            return
        if case == "lease_lost":
            leases.is_held = False
        elif case == "foreign":
            ollama.resident.append("someone-elses:model")
        else:
            raise jb.JudgeError("judge worker silent for 120 s; killed")

    gpu = GPU()
    rp, ck, _, judge, _ = make_replay(tmp_path, cands, gpu=gpu, leases=leases, ollama=ollama, judge=FakeJudge(gpu, on_score=trouble))
    att = rp.run()
    assert att["status"] == "INTERRUPTED" and att["floor_breach"] is None and judge.unloaded and leases.released == 1
    assert len(ck.scores) == (1 if case == "judge_error" else 2) and not judge.killed
    assert {"lease_lost": "lease no longer held", "foreign": "not evicting", "judge_error": "JudgeError"}[case] in att["why"]


# ------------------------------------------------------------------------------------------- analysis


def row(run, tid, status, hidden, handled, n_tokens, score, *, ok=True, refusal=None, domain="quantum"):
    return {"run": run, "domain": domain, "task_id": tid, "gwaya_status": status, "gwaya_reason": "r", "hidden": hidden,
            "handled": handled, "real_refusal_n_tokens": refusal, "prompt_sha256": "p" + tid, "code_sha256": "c" + tid,
            "ok": ok, "score": score, "n_tokens": n_tokens, "s": 0.3 if ok else None, "reason": None if ok else "too_long: 1100 > max_len 1024"}


def synthetic():
    r = "quantum_run2"
    rows = [row(r, f"v{i}", "VERIFIED", True, "junior", 300, -1.0 - 0.1 * i) for i in range(6)]            # 6 correct junior answers
    rows += [row(r, "vw", "VERIFIED", False, "junior", 400, -2.5)]                                           # 1 wrong junior answer
    rows += [row(r, "long_ok", "VERIFIED", True, "judge_veto", 716, -2.0, refusal=716),                      # too long, kept on score
             row(r, "long_low", "VERIFIED", True, "judge_veto", 911, -4.0, refusal=900),                     # too long, vetoed on score
             row(r, "long_bad", "VERIFIED", False, "judge_veto", 600, -1.5, refusal=600)]                    # too long, kept, wrong
    rows += [row(r, f"a{i}", "AUDITED", True, "gwaya_rejected", 350, s) for i, s in enumerate([-1.0, -2.0, -2.9, -3.5, -5.0])]
    rows += [row(r, f"b{i}", "AUDITED", False, "gwaya_rejected", 350, s) for i, s in enumerate([-2.0, -3.2, -4.5, -6.0, -7.0])]
    rows += [row(r, "a_long", "AUDITED", True, "gwaya_rejected", 800, -2.5),
             row(r, "a_huge", "AUDITED", True, "gwaya_rejected", 1100, None, ok=False)]
    runs = {r: {"domain": "quantum", "n_requests": 40, "threshold_tag": "p080", "threshold": -3.0,
                "real": {"junior": 7, "correct": 6, "wrong": 1}}}
    thresholds = {"quantum": {"p060": {"threshold": -5.5}, "p080": {"threshold": -3.0}, "p090": {"threshold": None}}}
    return rows, thresholds, runs


def test_analysis_a_too_long_candidates_kept_or_vetoed_on_score():
    rows, thresholds, runs = synthetic()
    an = jr.analyze(rows, thresholds, runs)
    assert an["reported_only"] is True and not any(k in json.dumps(an["by_run"]) for k in ("PASS", "FAIL", "decision"))
    a = an["by_run"]["quantum_run2"]["a_too_long"]
    got = {x["task_id"]: (x["n_tokens"], x["kept_on_score"], x["hidden"], x["handled"]) for x in a["too_long"]}
    assert got == {"long_ok": (716, True, True, "judge_veto"), "long_low": (911, False, True, "judge_veto"),
                   "long_bad": (600, True, False, "judge_veto"), "a_long": (800, True, True, "gwaya_rejected")}
    assert all(x["threshold_tag"] == "p080" and x["threshold"] == -3.0 for x in a["too_long"])
    assert a["length_cap_vetoes"] == {"in_run": 3, "scored_here": 3, "kept_on_score": 2, "kept_correct": 1, "kept_wrong": 1,
                                      "vetoed_on_score_correct": 1, "vetoed_on_score_wrong": 0}
    assert [x["task_id"] for x in a["over_scorer_max"]] == ["a_huge"]  # over 1024 tokens: refused, in no "kept" count
    r = an["by_run"]["quantum_run2"]
    assert r["n_candidates"] == 22 and r["n_scored"] == 21 and r["n_refused_over_scorer_max"] == 1 and r["n_missing"] == 0
    assert r["tokens"] == {"max": 1100, "n_over_512": 5, "n_over_1024": 1}


def test_analysis_b_auroc_and_kept_counts_by_gwaya_status():
    rows, thresholds, runs = synthetic()
    b = jr.analyze(rows, thresholds, runs)["by_run"]["quantum_run2"]["b_by_gwaya_status"]
    aud, ver = b["AUDITED"], b["VERIFIED"]
    assert (aud["n"], aud["n_correct"], aud["n_wrong"], aud["n_scored_correct"], aud["n_scored_wrong"], aud["n_not_scored"]) == (12, 7, 5, 6, 5, 1)
    pos, neg = [-1.0, -2.0, -2.9, -3.5, -5.0, -2.5], [-2.0, -3.2, -4.5, -6.0, -7.0]
    want = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / 30
    assert aud["auroc"] == pytest.approx(want) and want == 0.75 and aud["auroc_note"] is None
    assert aud["kept_by_threshold_tag"] == {"p060": {"threshold": -5.5, "run_tag": False, "correct_kept": 6, "wrong_kept": 3},
                                            "p080": {"threshold": -3.0, "run_tag": True, "correct_kept": 4, "wrong_kept": 1}}
    # VERIFIED: 8 correct, 2 wrong -> the AUROC is computed but flagged
    assert (ver["n_correct"], ver["n_wrong"]) == (8, 2) and ver["auroc"] is not None and "too few" in ver["auroc_note"]
    assert ver["kept_by_threshold_tag"]["p080"] == {"threshold": -3.0, "run_tag": True, "correct_kept": 7, "wrong_kept": 2}
    assert jr.auroc([1.0], []) is None and jr.auroc([1.0, 0.0], [0.0]) == 0.75
    empty = jr.analyze([r for r in rows if r["gwaya_status"] == "VERIFIED" and r["hidden"]], thresholds, runs)
    g = empty["by_run"]["quantum_run2"]["b_by_gwaya_status"]
    assert g["VERIFIED"]["auroc"] is None and "too few" in g["VERIFIED"]["auroc_note"] and g["AUDITED"]["n"] == 0


def test_analysis_c_what_if_policies_next_to_the_real_run():
    rows, thresholds, runs = synthetic()
    c = jr.analyze(rows, thresholds, runs)["by_run"]["quantum_run2"]["c_what_if"]
    p = c["policies"]
    assert list(p) == ["real_run", "cap1024_verified_only", "cap1024_judge_on_verified_and_audited", "verified_alone_or_audited_judged"]
    assert (p["real_run"]["junior"], p["real_run"]["correct"], p["real_run"]["wrong"]) == (7, 6, 1)
    # cap 1024, VERIFIED only: the 7 real answers + long_ok + long_bad (long_low is vetoed on score)
    v = p["cap1024_verified_only"]
    assert (v["junior"], v["correct"], v["wrong"], v["wrong_task_ids"]) == (9, 7, 2, ["vw", "long_bad"])
    # ... plus AUDITED at or above -3.0: a0, a1, a2, a_long (correct) and b0 (wrong); a_huge is over 1024 tokens
    j = p["cap1024_judge_on_verified_and_audited"]
    assert (j["junior"], j["correct"], j["wrong"]) == (14, 11, 3) and j["wrong_task_ids"] == ["vw", "long_bad", "b0"]
    assert j["wrong_rate"] == 3 / 14 and j["wrong_wilson95"] == jr.ft.wilson(3, 14) and j["correct_share_of_requests"] == 11 / 40
    # VERIFIED without the judge (all 10), or AUDITED judged (5)
    g = p["verified_alone_or_audited_judged"]
    assert (g["junior"], g["correct"], g["wrong"]) == (15, 12, 3)
    assert c["threshold_tag"] == "p080" and c["n_requests"] == 40 and list(c["other_threshold_tags"]) == ["p060"]
    lo = c["other_threshold_tags"]["p060"]["policies"]["cap1024_judge_on_verified_and_audited"]
    assert (lo["junior"], lo["correct"], lo["wrong"]) == (19, 14, 5)
    none = jr.policy_row(0, 0, 40)
    assert none["wrong_rate"] is None and none["wrong_wilson95"] is None


def test_analysis_consistency_determinism_and_markdown():
    rows, thresholds, runs = synthetic()
    rows[0] = dict(rows[0], score=-3.5)  # a real junior answer the replay would veto: reported
    rows.append(dict(rows[1], task_id="v1_again", score=rows[1]["score"] + 0.25))  # same inputs scored twice
    an = jr.analyze(rows, thresholds, runs)
    k = an["by_run"]["quantum_run2"]["consistency"]
    assert k["junior_answers_not_reproduced"] == ["v0"] and k["vetoes_in_run"] == 3 and k["vetoes_not_reproduced"] == []
    assert k["veto_token_counts_differ"] == ["long_low"]  # 911 here, 900 in the run's refusal
    assert an["determinism"]["identical_inputs_scored_more_than_once"] == 1
    assert an["determinism"]["max_abs_score_difference"] == pytest.approx(0.25)
    md = jr.render_markdown(an)
    assert "reported only" in md and "| `long_ok` | VERIFIED | judge_veto | 716 |" in md and "too few" in md
    assert "| cap1024_verified_only |" in md and "p080*: " in md


# ------------------------------------------------------------------------------------------- CLI


def install(monkeypatch, tmp_path, *, lease_ok=True, before=None, tokens=None, scores=None):
    """Fake leases / Ollama / judge / nvidia-smi behind main(), and sealed calibration + measurement receipts in tmp_path."""
    gpu, leases, judges = GPU(), FakeLeases(ok=lease_ok), []
    monkeypatch.setattr(jb, "nvidia_free_mib", gpu.free)
    monkeypatch.setattr(jb, "SharedLeases", lambda **kw: leases)
    monkeypatch.setattr(jb, "OllamaHTTP", lambda: FakeOllama())

    def judge_process(adapters, **kw):
        judges.append(FakeJudge(gpu, before=before, tokens=tokens, scores=scores))
        judges[-1].adapters = adapters
        return judges[-1]

    monkeypatch.setattr(jb, "JudgeProcess", judge_process)
    cal = tmp_path / "cal"
    cal.mkdir(exist_ok=True)
    pins: dict = {}
    for dom, tags in REAL_THRESHOLDS.items():
        pins[dom] = {}
        for tag, thr in tags.items():
            rec = jr.ft.seal({"domain": dom, "source": "inner_val", "target_precision": int(tag[1:]) / 100, "n_items": 100,
                              "status": "CALIBRATED" if thr is not None else "UNCALIBRATED",
                              "calibration": {"threshold": thr, "achieved_precision": 0.8, "n_accepted": 20} if thr is not None else None})
            (cal / f"junior_judge_calibration_{dom}_{tag}.json").write_text(json.dumps(rec))
            pins[dom][tag] = rec["receipt_sha256"]
    judges_meta = {}
    for dom in ("quantum", "bio"):
        adir = tmp_path / f"adapter_{dom}"
        adir.mkdir(exist_ok=True)
        (adir / "adapter_model.safetensors").write_bytes(dom.encode())
        judges_meta[dom] = {"adapter_dir": str(adir), "seed": "seed1",
                            "adapter_sha256": {"adapter_model.safetensors": hashlib.sha256(dom.encode()).hexdigest()}}
    meas = jr.ft.seal({"status": "COMPLETE", "judges": judges_meta})
    (tmp_path / "measure.json").write_text(json.dumps(meas))
    monkeypatch.setattr(jr, "CAL_SHA256", pins)
    monkeypatch.setattr(jr, "MEASURE_RECEIPT_SHA256", meas["receipt_sha256"])
    args = ["--calibration-dir", str(cal), "--measure-receipt", str(tmp_path / "measure.json")]
    return gpu, leases, judges, args


GO = ["--owner-t4-go", "--hard-stop-utc", "2099-01-01T00:00:00+00:00"]


def test_real_run_with_fakes_seals_a_receipt_and_the_analysis_reads_it(tmp_path, monkeypatch, capsys):
    _, _, cands = frozen()
    vetoed = {c["code"]: c["real_refusal_n_tokens"] for c in cands if c["real_refusal_n_tokens"] is not None}
    gpu, leases, judges, args = install(monkeypatch, tmp_path, tokens=vetoed)
    out = tmp_path / "run" / "replay.json"
    assert jr.main([*GO, "--receipt", str(out), *args]) == 0
    rec = json.loads(out.read_text())
    assert rec["schema"] == jr.SCHEMA and rec["status"] == "COMPLETE" and rec["reported_only"] is True
    assert jr.ft.seal(rec)["receipt_sha256"] == rec["receipt_sha256"]
    assert len(rec["candidates"]) == 105 and all(r["ok"] is not None for r in rec["candidates"])
    assert not any("code" in r or "judge_prompt" in r for r in rec["candidates"])
    assert rec["requests_sha256"] == jr.ft.REQUESTS_SHA256 and {r: v["receipt_sha256"] for r, v in rec["sources"].items()} == {
        s.run: s.receipt_sha256 for s in jr.SOURCES}
    assert rec["scorer"] == {"fn": "heldout_adapter_gate.completion_mean_logp", "base_model": jb.JUDGE_BASE_MODEL, "max_len": 1024,
                             "refuse_truncation": True, "serve_cap": None}
    assert [p["domain"] for p in rec["probes"]] == ["bio", "quantum"] and rec["vram"]["min_free_overall_mib"] >= FLOOR_MIB + 1000
    assert len(judges) == 1 and all(c[3] is False for c in judges[0].calls) and len(judges[0].calls) == 2 + 105
    assert set(judges[0].adapters) == {"quantum", "bio"} and judges[0].unloaded and leases.released == 1 and gpu.free() == EMPTY
    # the six real length-cap vetoes are now scored (513-1024 tokens) with the token counts of the real refusals
    for run, n in (("quantum_run2", 3), ("bio", 3), ("quantum_run1", 0)):
        a = rec["analysis"]["by_run"][run]["a_too_long"]
        assert a["length_cap_vetoes"]["in_run"] == n == a["length_cap_vetoes"]["scored_here"]
        assert rec["analysis"]["by_run"][run]["consistency"]["veto_token_counts_differ"] == []
    assert rec["analysis"]["by_run"]["bio"]["c_what_if"]["policies"]["real_run"]["junior"] == 26
    assert rec["analysis"]["determinism"]["identical_inputs_scored_more_than_once"] == 25
    assert rec["analysis"]["determinism"]["max_abs_score_difference"] == 0.0
    assert rec["runs"]["quantum_run1"]["d1"] == {"gwaya_rejected": 25, "G0": 13, "G1": 7, "G2": 5}
    ck = out.with_name("replay.scores.jsonl")
    assert rec["checkpoint"] == {"path": str(ck), "sha256": jr.sha256_file(ck)}
    capsys.readouterr()
    # --analyze: a pure function of the sealed receipt
    assert jr.main(["--analyze", str(out)]) == 0
    an = json.loads(capsys.readouterr().out)
    assert an["by_run"] == rec["analysis"]["by_run"] and an["receipt"]["receipt_sha256"] == rec["receipt_sha256"]
    assert jr.main(["--analyze", str(out), "--markdown"]) == 0 and "## bio (bio; run threshold p070" in capsys.readouterr().out
    rec["candidates"][0]["score"] = 0.0
    (tmp_path / "edited.json").write_text(json.dumps(rec))
    assert jr.main(["--analyze", str(tmp_path / "edited.json")]) == 2  # the seal no longer holds
    # an existing receipt is never overwritten, and nothing is loaded
    assert jr.main([*GO, "--receipt", str(out), *args]) == 2 and len(judges) == 1 and leases.acquired == 1


def test_main_never_started_exits_75_and_interrupted_exits_3_then_resumes(tmp_path, monkeypatch, capsys):
    out = tmp_path / "replay.json"
    gpu, leases, judges, args = install(monkeypatch, tmp_path, lease_ok=False)
    assert jr.main([*GO, "--receipt", str(out), *args]) == 75
    assert not out.exists() and not jr.checkpoint_path(out).exists() and judges == [] and "NOT STARTED" in capsys.readouterr().out

    def die_at_41(judge, code):
        if len(judge.calls) == 2 + 41:
            raise jb.JudgeError("judge worker exited (rc=4)")

    gpu, leases, judges, args = install(monkeypatch, tmp_path, before=die_at_41)
    assert jr.main([*GO, "--receipt", str(out), *args]) == 3
    assert not out.exists() and "INTERRUPTED" in capsys.readouterr().out and leases.released == 1 and judges[0].unloaded
    lines = [json.loads(ln) for ln in jr.checkpoint_path(out).read_text().splitlines()]
    assert "header" in lines[0] and sum("key" in ln for ln in lines) == 40 and lines[-1]["status"] == "INTERRUPTED"
    gpu, leases, judges, args = install(monkeypatch, tmp_path)
    assert jr.main([*GO, "--receipt", str(out), *args]) == 0
    assert len(judges[0].calls) == 2 + 65  # the probe and the 65 missing candidates, nothing rescored
    rec = json.loads(out.read_text())
    assert rec["status"] == "COMPLETE" and [a["status"] for a in rec["attempts"]] == ["INTERRUPTED", "COMPLETE"]
    assert len(rec["probes"]) == 4 and all(r["ok"] is not None for r in rec["candidates"])


def test_main_floor_breach_seals_an_aborted_receipt_and_exits_1(tmp_path, monkeypatch, capsys):
    def blow_up(judge, code):
        if len(judge.calls) == 2 + 10:
            judge.gpu.judge_mib = EMPTY - 4_000

    gpu, leases, judges, args = install(monkeypatch, tmp_path, before=blow_up)
    out = tmp_path / "replay.json"
    assert jr.main([*GO, "--receipt", str(out), *args]) == 1
    rec = json.loads(out.read_text())
    assert rec["status"] == "ABORTED" and "floor" in rec["why"] and rec["vram"]["floor_breach"]["free_mib"] == 4_000
    assert judges[0].killed and leases.released == 1 and gpu.free() == EMPTY
    assert sum(r["ok"] is None for r in rec["candidates"]) >= 95 and jr.ft.seal(rec)["receipt_sha256"] == rec["receipt_sha256"]
    capsys.readouterr()
    assert jr.main(["--analyze", str(out)]) == 0 and "ABORTED" in capsys.readouterr().out


def test_real_run_refuses_without_the_go_a_future_hard_stop_or_the_pinned_inputs(tmp_path, monkeypatch, capsys):
    gpu, leases, judges, args = install(monkeypatch, tmp_path)
    out = tmp_path / "replay.json"
    assert jr.main(["--receipt", str(out), *args]) == 2
    assert jr.main(["--owner-t4-go", "--receipt", str(out), *args]) == 2
    assert jr.main(["--owner-t4-go", "--hard-stop-utc", "2026-01-01T00:00:00+00:00", "--receipt", str(out), *args]) == 2
    assert jr.main(["--owner-t4-go", "--hard-stop-utc", "2099-01-01T00:00:00", "--receipt", str(out), *args]) == 2  # no offset
    assert jr.parse_utc("2099-01-01T00:00:00Z") == datetime(2099, 1, 1, tzinfo=UTC)
    # an adapter file that is not the measured one
    (tmp_path / "adapter_bio" / "adapter_model.safetensors").write_bytes(b"other")
    assert jr.main([*GO, "--receipt", str(out), *args]) == 2
    # a calibration receipt that is not the pinned one
    monkeypatch.setitem(jr.CAL_SHA256["quantum"], "p080", "0" * 64)
    assert jr.main([*GO, "--receipt", str(out), *args]) == 2
    assert leases.acquired == 0 and judges == [] and not out.exists() and "REFUSED" in capsys.readouterr().err
    # a checkpoint written for other inputs is refused before any GPU step
    gpu, leases, judges, args = install(monkeypatch, tmp_path)
    jr.checkpoint_path(out).write_text(json.dumps({"header": {"schema": "other"}}) + "\n")
    assert jr.main([*GO, "--receipt", str(out), *args]) == 2 and leases.acquired == 0


def test_dry_run_lists_the_candidates_without_gpu_lease_or_ollama(tmp_path, monkeypatch, capsys):
    # the autouse fixture makes any lease / Ollama / judge / nvidia-smi use fail
    assert jr.main(["--dry-run", "--calibration-dir", str(tmp_path), "--measure-receipt", str(tmp_path / "none.json")]) == 3
    rep = json.loads(capsys.readouterr().out)
    assert rep["dry_run"] and rep["ready"] is False and "thresholds_error" in rep and "adapters_error" in rep
    assert rep["n_candidates"] == 105 == len(rep["candidates"]) and rep["identical_inputs_in_two_runs"] == 25
    assert {r: v["candidates"] for r, v in rep["counts"].items()} == {"quantum_run1": 27, "quantum_run2": 38, "bio": 40}
    assert rep["counts"]["quantum_run2"]["by_gwaya_status"] == {"AUDITED": {"n": 21, "hidden_correct": 13, "hidden_wrong": 8},
                                                               "VERIFIED": {"n": 17, "hidden_correct": 16, "hidden_wrong": 1}}
    assert rep["counts"]["bio"]["d1"] == {"gwaya_rejected": 11, "G0": 0, "G1": 10, "G2": 1}
    assert all("code" not in c and c["code_chars"] > 0 for c in rep["candidates"])
    assert rep["admission"] == {"need_mib": 9000, "floor_mib": 4300, "probe_headroom_mib": 3000, "guard_mib": 1000, "min_ram_gb": 10.0}
    # with the sealed inputs in place the thresholds and the runs' figures are listed
    gpu, leases, judges, args = install(monkeypatch, tmp_path)
    monkeypatch.setattr(jb, "nvidia_free_mib", lambda: (_ for _ in ()).throw(AssertionError("nvidia-smi in a dry run")))
    rc = jr.main(["--dry-run", "--receipt", str(tmp_path / "new.json"), *args])
    rep = json.loads(capsys.readouterr().out)
    assert rc in (0, 3) and "thresholds_error" not in rep and "adapters_error" not in rep  # 3 only where the judge venv is absent
    assert rep["thresholds"]["bio"] == REAL_THRESHOLDS["bio"] and rep["runs"]["quantum_run2"]["threshold_tag"] == "p080"
    assert rep["receipt"]["exists"] is False and leases.acquired == 0 and judges == []
