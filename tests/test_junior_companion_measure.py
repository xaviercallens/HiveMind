# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests (fakes only) for the junior-companion real backends and the T4 measurement harness."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import random

import pytest

from hivemind.jepa import junior_companion_backends as jb
from hivemind.jepa.junior_companion_t4 import FLOOR_MIB, JudgeCalibration, JuniorCompanionT4

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("junior_measure", ROOT / "scripts" / "junior_companion_t4_measure.py")
measure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(measure)

UTC = timezone.utc  # noqa: UP017
EMPTY = 14_912


class GPU:
    def __init__(self, foreign_mib=0):
        self.resident: dict[str, int] = {}
        self.foreign_mib = foreign_mib

    def free(self):
        return EMPTY - self.foreign_mib - sum(self.resident.values())


class FakeOllama:
    def __init__(self, gpu, foreign=(), gen_mib=6_293, leak_mib=0):
        self.gpu, self.foreign_models, self.gen_mib, self.leak_mib = gpu, list(foreign), gen_mib, leak_mib
        self.ours: set[str] = set()
        self.unloaded_foreign = False

    def ps(self):
        return list(self.foreign_models) + [m for m in self.gpu.resident if not m.startswith("judge")]

    def foreign(self):
        return [m for m in self.ps() if m not in self.ours]

    def generate(self, model, prompt, **kw):
        self.ours.add(model)
        self.gpu.resident[model] = self.gen_mib
        return {"load_duration": int(2e9), "eval_count": 100, "eval_duration": int(4e9), "done_reason": "stop"}

    def unload(self, model):
        if model not in self.ours:
            self.unloaded_foreign = True
            raise jb.OllamaError("not ours")
        self.gpu.resident.pop(model, None)
        if self.leak_mib:
            self.gpu.resident["leak"] = self.leak_mib
        self.ours.discard(model)
        return True


class FakeJudge:
    def __init__(self, gpu, mib=6_000, leak_mib=0, scores=None):
        self.gpu, self.mib, self.leak_mib, self.scores = gpu, mib, leak_mib, scores or {}
        self.killed = False

    def load(self):
        self.gpu.resident["judge"] = self.mib
        return {"event": "loaded", "load_s": 30.0}

    def request(self, payload):
        if payload["op"] == "tokens":
            return {"ok": True, "n_tokens": len(payload["text"]) // 4}
        return {"ok": True}

    def score(self, prompt, code, domain, serve_cap=True):
        return {"ok": True, "score": self.scores.get(code, -1.0), "n_tokens": len(prompt + code) // 4, "s": 0.3}

    def stats(self):
        return {"ok": True, "torch_peak_allocated_mib": 5_500.0}

    def unload(self):
        self.gpu.resident.pop("judge", None)
        if self.leak_mib:
            self.gpu.resident["judge_leak"] = self.leak_mib
        return 0

    def kill(self):
        self.killed = True
        self.gpu.resident.pop("judge", None)


class FakeLeases:
    def __init__(self, ok=True):
        self.ok, self.is_held, self.released = ok, False, 0

    def acquire(self, info=None):
        self.is_held = self.ok
        return self.ok

    def release(self):
        self.is_held = False
        self.released += 1

    def held(self):
        return self.is_held


def make_inputs(signal=True):
    rng = random.Random(1)
    items, scores = [], {}
    for c in range(12):
        for k in range(6):
            label = int(k < 3)
            code = f"def f{c}_{k}():\n    return {k}\n"
            items.append({"cluster": f"c{c}", "prompt": f"p{c}", "code": code, "label": label})
            scores[code] = (rng.uniform(0.2, 1.0) if label else rng.uniform(-1.0, 0.3)) if signal else rng.uniform(-1, 1)
    rep = measure.auroc(items, [scores[i["code"]] for i in items])
    inp = {"domain": "quantum", "seed": "seed3", "adapter_dir": "/x", "adapter_sha256": {}, "final_receipt_sha256": "f",
           "receipt_inner_auroc": rep, "items": items, "items_sha256": "h"}
    return inp, scores


@pytest.fixture(autouse=True)
def _short_waits(monkeypatch):
    monkeypatch.setattr(measure, "FREE_BACK_WAIT_S", 0.05)
    monkeypatch.setattr(measure, "RAM_WAIT_S", 0.05)


def run_measure(tmp_path, *, judge_mib=6_000, judge_leak=0, foreign=(), lease_ok=True, receipt_auroc=None, hard_stop_s=3600):
    gpu = GPU()
    inp, scores = make_inputs()
    if receipt_auroc is not None:
        inp["receipt_inner_auroc"] = receipt_auroc
    bio = dict(inp, domain="bio", seed="seed1")
    judges: list[FakeJudge] = []

    def factory():
        judges.append(FakeJudge(gpu, judge_mib, judge_leak, scores))
        return judges[-1]

    oll = FakeOllama(gpu, foreign=foreign)
    leases = FakeLeases(lease_ok)
    m = measure.Measure(tmp_path, datetime.now(UTC) + timedelta(seconds=hard_stop_s), ollama=oll, leases=leases,
                        judge_factory=factory, inputs={"quantum": inp, "bio": bio}, free_fn=gpu.free, ram_fn=lambda: 20.0,
                        sleep=lambda s: None, watch_period_s=0.001, log=lambda s: None)
    if not lease_ok:
        with pytest.raises(measure.Abort):
            m.run()
        return None, gpu, oll, leases, judges
    return m.run(), gpu, oll, leases, judges


def test_complete_run_seals_receipts_and_calibrates_both_judges(tmp_path):
    rec, gpu, oll, leases, judges = run_measure(tmp_path)
    assert rec["status"] == "COMPLETE", rec["why"]
    assert rec["min_free_overall_mib"] >= FLOOR_MIB
    assert len(rec["phases"]["c_swap_cycles"]) == 3
    assert all(c["gen_unload"]["ok"] and c["judge_unload"]["ok"] for c in rec["phases"]["c_swap_cycles"])
    ph = rec["phases"]["a_d_judge"]
    assert ph["judge_peak_mib"] == 6_000
    for dom in ("quantum", "bio"):
        cal = json.loads((tmp_path / f"junior_judge_calibration_{dom}.json").read_text())
        assert cal["source"] == "inner_val" and cal["status"] == "CALIBRATED"
        assert measure.seal(cal)["receipt_sha256"] == cal["receipt_sha256"]
    assert leases.released == 1 and not gpu.resident
    sealed = json.loads((tmp_path / "junior_t4_measure_receipt.json").read_text())
    assert measure.seal(sealed)["receipt_sha256"] == sealed["receipt_sha256"]


def test_receipts_are_never_overwritten(tmp_path):
    run_measure(tmp_path)
    with pytest.raises(FileExistsError):
        measure.write_sealed(tmp_path / "junior_t4_measure_receipt.json", {"x": 1})


def test_foreign_model_at_start_is_not_started_without_loading_or_evicting(tmp_path):
    with pytest.raises(measure.NotStarted, match="not evicting"):
        run_measure(tmp_path, foreign=("qwen3:14b",))
    assert not (tmp_path / "junior_t4_measure_receipt.json").exists()


def test_not_started_releases_the_lease_and_loads_nothing(tmp_path):
    gpu, (inp, _) = GPU(foreign_mib=2_000), make_inputs()
    leases, judges = FakeLeases(), []
    m = measure.Measure(tmp_path, datetime.now(UTC) + timedelta(hours=1), ollama=FakeOllama(gpu), leases=leases,
                        judge_factory=lambda: judges.append(1), inputs={"quantum": inp}, free_fn=gpu.free,
                        ram_fn=lambda: 20.0, sleep=lambda s: None, watch_period_s=0.001, log=lambda s: None)
    with pytest.raises(measure.NotStarted, match="at start"):
        m.run()
    assert leases.released == 1 and not judges and not gpu.resident


def test_lease_refused_means_no_gpu_work(tmp_path):
    rec, gpu, oll, leases, judges = run_measure(tmp_path, lease_ok=False)
    assert not judges and not gpu.resident


def test_oversized_judge_breaches_floor_is_killed_and_run_aborts(tmp_path):
    rec, gpu, oll, leases, judges = run_measure(tmp_path, judge_mib=11_000)  # admitted on the 8,000 budget, really 11,000
    assert rec["status"] == "ABORTED" and "floor" in rec["why"]
    assert judges[0].killed and rec["floor_breach"] is not None
    assert not (tmp_path / "junior_judge_calibration_quantum.json").exists()
    assert leases.released == 1


def test_judge_vram_leak_fails_the_swap_cycle(tmp_path):
    rec, *_ = run_measure(tmp_path, judge_leak=1_500)
    assert rec["status"] == "ABORTED" and "did not come back" in rec["why"]


def test_unreproduced_inner_auroc_leaves_the_judge_uncalibrated(tmp_path):
    rec, *_ = run_measure(tmp_path, receipt_auroc=0.5)
    assert rec["phases"]["a_d_judge"]["calibration_quantum"]["status"] == "UNCALIBRATED"


def test_hard_stop_in_the_past_aborts_before_any_load(tmp_path):
    rec, gpu, oll, leases, judges = run_measure(tmp_path, hard_stop_s=-1)
    assert rec["status"] == "ABORTED" and "hard stop" in rec["why"] and not judges


def test_parse_utc_accepts_offsets_and_refuses_naive():
    assert measure.parse_utc("2026-12-23T18:30:00+00:00").hour == 18
    assert measure.parse_utc("2026-12-23T18:30:00Z").hour == 18  # converted, never passed raw to fromisoformat
    with pytest.raises(SystemExit):
        measure.parse_utc("2026-12-23T18:30:00")


# ------------------------------------------------------------------------------------------ backends


def test_ollama_http_refuses_remote_and_unloading_foreign_models():
    with pytest.raises(ValueError):
        jb.OllamaHTTP("http://10.0.0.1:11434")
    o = jb.OllamaHTTP()
    with pytest.raises(jb.OllamaError):
        o.unload("qwen3:14b")


def test_ollama_generate_body_has_think_false_and_num_gpu():
    seen = {}

    class Resp:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self.body

    def opener(req, timeout):
        seen["body"] = json.loads(req.data.decode())
        return Resp(b'{"response": "ok", "eval_count": 1}')

    o = jb.OllamaHTTP(opener=opener)
    o.generate("qwen3.5:9b", "hi", num_gpu=999, think=False)
    assert seen["body"]["think"] is False and seen["body"]["options"]["num_gpu"] == 999
    assert "qwen3.5:9b" in o.ours


def test_judge_process_env_is_offline_and_never_sets_visible_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    jp = jb.JudgeProcess({"quantum": "/q", "bio": "/b"})
    env = jp.env()
    assert "CUDA_VISIBLE_DEVICES" not in env and env["HF_HUB_OFFLINE"] == "1"
    cmd = jp.cmd()
    assert "--max-len" in cmd and cmd[cmd.index("--max-len") + 1] == "1024"
    assert jp.score("p", "c", "rust") == {"ok": False, "reason": "no adapter for domain 'rust'"}


def test_frontier_stub_records_and_never_calls():
    f = jb.FrontierStub()
    out = f.solve({"task_id": "t1"}, "gwaya_rejected")
    assert out["frontier_called"] is False and f.records[0]["task_id"] == "t1"


class _JudgeRefuses:
    def score(self, prompt, code, domain):
        return {"ok": False, "reason": "too_long"}


def test_real_backend_scores_refused_candidates_minus_inf_and_routes_by_declared_domain():
    rb = jb.RealBackend(ollama=jb.OllamaHTTP(), leases=jb.SharedLeases(), gwaya=None, judge=_JudgeRefuses(),  # type: ignore[arg-type]
                        frontier=jb.FrontierStub(), domains={"p": "bio"})
    assert rb.route("p") == "bio" and rb.route("other") == ""
    assert rb.judge_score("p", "code") == float("-inf") and rb.judge_refusals[0]["domain"] == "bio"


def test_gwaya_runner_verdicts_come_from_the_verify_arm_row():
    class V3B:  # only what verify() and hidden() read
        pass

    g = jb.GwayaRunner(ollama=jb.OllamaHTTP(), v3b=V3B())
    g.rows["t"] = {"accepted": True, "code": "c", "a": ["VERIFIED", ""], "hidden": False}
    assert g.verify({"task_id": "t"}, "c") == "VERIFIED"
    assert g.verify({"task_id": "t"}, "other") == "FAILED"
    assert g.hidden("t") is False and g.hidden("missing") is None


# ------------------------------------------------------------------------------------------ per-domain calibration


CALQ = JudgeCalibration(threshold=-0.5, target_precision=0.9, achieved_precision=0.92, n_items=126, n_clusters=16,
                        n_accepted=40, items_sha256="q")


class MiniBackend:
    def __init__(self, domains):
        self.domains, self.scored, self.free = domains, [], EMPTY
        self.res: list[str] = []

    def free_mib(self):
        return self.free

    def lease_acquire(self, h):
        return True

    def lease_release(self):
        pass

    def ollama_resident(self):
        return list(self.res)

    def ollama_load(self, m):
        self.res.append(m)

    def ollama_unload(self, m):
        self.res.remove(m)

    def generate(self, m, t):
        return [f"code-{t['task_id']}"]

    def gwaya_verify(self, t, c):
        return "VERIFIED"

    def judge_load(self):
        pass

    def judge_unload(self):
        pass

    def judge_score(self, p, c, domain=None):
        self.scored.append(domain)
        return 0.0

    def route(self, p):
        return self.domains[p]

    def frontier_solve(self, t, r):
        return {"reason": r}


def test_per_domain_calibrations_quantum_ranked_bio_uncalibrated_generic_gwaya_alone():
    ts = [{"task_id": d, "prompt": d} for d in ("quantum", "bio", "generic")]
    be = MiniBackend({"quantum": "quantum", "bio": "bio", "generic": "generic"})
    jc = JuniorCompanionT4(be, calibrations={"quantum": CALQ, "bio": None})
    out = {o.task_id: o for o in jc.run_batch(ts)["outcomes"]}
    assert out["quantum"].handled_by == "junior" and out["quantum"].judge == "RANKED"
    # owner decision of 2026-12-23: an uncalibrated bio judge -> GWAYA alone (junior), not frontier
    assert out["bio"].handled_by == "junior" and out["bio"].judge == "ABSTAIN_UNCALIBRATED"
    assert out["generic"].handled_by == "junior" and out["generic"].judge == "ABSTAIN_OUT_OF_DOMAIN"
    assert be.scored == ["quantum"]  # the judge scores only calibrated in-domain tasks, with their domain
    assert jc.generator == "qwen3.5:9b"
