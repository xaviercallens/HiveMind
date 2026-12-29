"""X4 x GWAYA end-to-end harness (scripts/x4_gwaya_e2e_eval.py): CPU only, fake Ollama, negative controls."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import e15_gate as gate_mod  # noqa: E402
import e16_fake_ollama as fk  # noqa: E402
import e16_ollama as oll  # noqa: E402
import x4_gwaya_e2e_eval as X  # noqa: E402
from hivemind.jepa.autoresearch_verify import canonical_sha256  # noqa: E402

pytestmark = pytest.mark.skipif(not gate_mod.gate_available(), reason="sandbox gate unavailable on this host")


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def _fake_run(tmp_path, split, name, extra=()):
    return X.main(["--fake", "--split", split, "--receipt", str(tmp_path / name), "--test-ledger", str(tmp_path / "ledger.json"), *extra])


def test_fake_dev_run_writes_hashed_receipt(tmp_path):
    assert _fake_run(tmp_path, "dev", "dev.json", ["--arms", "R,S,T,U"]) == 0
    r = json.loads((tmp_path / "dev.json").read_text())
    assert r["mode"] == "fake-selfcheck" and r["evidence"] is False and r["frontier_fallback"] is False and r["interlock_mode"] == "STAGE0_SAFE_INTERLOCK"
    body = {k: v for k, v in r.items() if k != "receipt_sha256"}
    assert canonical_sha256(body) == r["receipt_sha256"]
    assert set(r["result"]["code"]) == {"R", "S", "T", "U"}
    assert r["result"]["decision"]["U"]["verdict"] == "NOT_RUN"  # no promoted adapter: the base component ships
    assert r["result"]["decision"]["S"]["verdict"] == "INCONCLUSIVE"  # far below the 100-VERIFIED floor


def test_receipt_never_overwritten(tmp_path):
    _fake_run(tmp_path, "dev", "dev.json", ["--arms", "R"])
    with pytest.raises(SystemExit, match="exists"):
        _fake_run(tmp_path, "dev", "dev.json", ["--arms", "R"])


def test_test_split_scored_twice_is_refused(tmp_path):
    assert _fake_run(tmp_path, "test", "t1.json", ["--arms", "R,S"]) == 0
    with pytest.raises(SystemExit, match="consumed"):
        _fake_run(tmp_path, "test", "t2.json", ["--arms", "R,S"])
    assert not (tmp_path / "t2.json").exists()


def test_aborted_test_run_still_consumes_the_split(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(X, "evaluate", boom)
    with pytest.raises(RuntimeError):
        _fake_run(tmp_path, "test", "t1.json", ["--arms", "R"])
    monkeypatch.undo()
    with pytest.raises(SystemExit, match="consumed"):
        _fake_run(tmp_path, "test", "t2.json", ["--arms", "R"])


def test_fake_mode_cannot_use_the_real_ledger(tmp_path):
    with pytest.raises(SystemExit, match="real test ledger"):
        X.main(["--fake", "--split", "test", "--receipt", str(tmp_path / "x.json"), "--test-ledger", str(X.DEFAULT_TEST_LEDGER)])
    assert not X.DEFAULT_TEST_LEDGER.exists()


def test_single_shot_vault_blocks_second_evaluate_in_process():
    from hivemind.jepa.autoresearch_verify import SingleShotHiddenVault

    v = SingleShotHiddenVault("t", ["a"])
    v.evaluate_once(lambda ids: {})
    with pytest.raises(RuntimeError, match="consumed"):
        v.evaluate_once(lambda ids: {})


def test_empty_prompt_refused(tmp_path):
    it = X.Item("k", "code", "   ", ["assert f(1) == 1"], ["assert f(1) == 1"])
    with pytest.raises(X.EvalError, match="empty prompt"):
        it.validate()
    it2 = X.fake_items(1, 0)[0]
    it2.user_text = ""
    it2.split = "dev"
    with pytest.raises(X.EvalError, match="empty prompt"):
        X.evaluate([it2], "dev", ["R"], runner=None)  # refused before the runner is touched


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "http://api.anthropic.com", "http://10.1.2.3:11434", "http://localhost.evil.com:11434", "https://127.0.0.1:11434", "http://0.0.0.0:11434"])
def test_non_loopback_base_url_refused(url):
    with pytest.raises(X.EvalError, match="refusing"):
        X.check_base_url(url)


def test_loopback_base_url_accepted():
    assert X.check_base_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert X.check_base_url("http://localhost:11434/") == "http://localhost:11434"


def test_real_run_needs_owner_go_and_loopback(tmp_path):
    with pytest.raises(SystemExit, match="owner-t4-go"):
        X.main(["--split", "dev", "--receipt", str(tmp_path / "r.json")])
    with pytest.raises(SystemExit, match="refusing"):  # a frontier URL dies before the lease, the sandbox check or any item
        X.main(["--split", "dev", "--owner-t4-go", "--ollama-url", "https://api.openai.com", "--receipt", str(tmp_path / "r.json")])
    assert not (tmp_path / "r.json").exists()


@pytest.mark.parametrize("free,extra,ok", [(None, 0, False), (4299, 0, False), (4300, 0, True), (10000, 6000, False), (10300, 6000, True)])
def test_vram_floor(free, extra, ok):
    if ok:
        X.vram_guard(free, extra)
    else:
        with pytest.raises(X.EvalError, match="VRAM floor"):
            X.vram_guard(free, extra)


def test_foreign_model_is_listed_and_never_unloaded(tmp_path, monkeypatch):
    fake = fk.FakeOllama({}, preloaded=[("other:1b", 2048)])
    url = fake.start()
    try:
        monkeypatch.setattr(X, "probe_free_vram_mib", lambda: 14000)
        a = X.build_parser().parse_args(["--split", "dev", "--receipt", str(tmp_path / "r.json"), "--ollama-url", url])
        with pytest.raises(X.EvalError, match="not evicting"):
            X._run_real(a, [], ["R"], None, {}, lambda runner: {})
        assert "other:1b" in fake.loaded and not fake.ever_unloaded
    finally:
        fake.stop()


def test_real_test_run_needs_a_dev_receipt(tmp_path, monkeypatch):
    items = X.fake_items(243, 0)
    monkeypatch.setattr(X, "mbpp_full_test_items", lambda: items)
    monkeypatch.setattr(X, "FRESH_IDS_SHA256", hashlib.sha256(json.dumps(sorted(i.key for i in items)).encode()).hexdigest())
    monkeypatch.setattr(X, "hashlib_file", lambda p: X.LAYER_SHA256)
    ledger = tmp_path / "ledger.json"
    with pytest.raises(SystemExit, match="dev-receipt"):
        X.main(["--split", "test", "--owner-t4-go", "--arms", "R", "--receipt", str(tmp_path / "r.json"), "--test-ledger", str(ledger)])
    assert not ledger.exists()  # refused before the split was consumed


def test_unpromoted_adapter_never_reaches_the_eval(tmp_path):
    from hivemind.jepa.heldout_adapter_gate import AdapterNotPromotable

    def loader(reg, d):
        raise AdapterNotPromotable("verdict NOT_MET")

    p = tmp_path / "ad.json"
    p.write_text(json.dumps({"quantum_p0": {"registry": "r", "adapter_dir": "d", "tier": "3b", "ollama_tag": "x"}}))
    with pytest.raises(AdapterNotPromotable):
        X.main(["--fake", "--split", "dev", "--receipt", str(tmp_path / "r.json"), "--test-ledger", str(tmp_path / "l.json"), "--promoted-adapters", str(p)], promoted_loader=loader)


def test_promoted_adapter_is_used_only_when_routed(tmp_path):
    items = X.assign_splits(X.fake_items(6, 6), dev_fraction=1.0)
    fake = fk.FakeOllama({i.user_text: i.reference for i in items})
    url = fake.start()
    try:
        router = X.Router()
        promoted = {"quantum_p0": {"tier": "3b", "ollama_tag": "other:1b", "receipt_sha256": "x"}}
        runner = X.Runner(oll.Client(url), router, promoted)
        out = X.evaluate(items, "dev", ["R", "S", "T", "U"], runner, log=lambda m: None)
        used = {k for k, v in out["rows"].items() if v["U"]["adapter_used"]}
        routed_q = {i.key for i in items if router.decide(i.user_text)["adapter_id"] == "quantum_p0"}
        assert used == routed_q and used  # adapter used exactly where the router chose it
        assert all(not v["U"]["adapter_used"] for k, v in out["rows"].items() if k not in routed_q)
        assert out["rows"][next(iter(used))]["T"]["route"]["specialist"] is True
    finally:
        fake.stop()


def test_t_is_identical_to_s_without_adapters(tmp_path):
    items = X.assign_splits(X.fake_items(6, 3), dev_fraction=1.0)
    fake = fk.FakeOllama({i.user_text: i.reference for i in items})
    url = fake.start()
    try:
        out = X.evaluate(items, "dev", ["R", "S", "T"], X.Runner(oll.Client(url), X.Router(), {}), log=lambda m: None)
        for v in out["rows"].values():
            assert {k: v["T"][k] for k in ("accepted", "correct", "false_verified")} == {k: v["S"][k] for k in ("accepted", "correct", "false_verified")}
    finally:
        fake.stop()


def _rows(n, accepted, false):
    return [{"accepted": i < accepted, "correct": i < accepted - false, "false_verified": accepted - false <= i < accepted, "model_seconds": 1.0, "seconds": 1.0, "verdict": "VERIFIED"} for i in range(n)]


def test_decide_rules_on_synthetic_rows():
    r, s_good, s_bad, s_few = _rows(160, 140, 10), _rows(160, 118, 4), _rows(160, 118, 14), _rows(160, 60, 1)
    sm = X.summarise
    good = X.decide({"R": sm(r), "S": sm(s_good)}, {"R": r, "S": s_good}, {})
    assert good["S"]["verdict"] == "PASS", good
    bad = X.decide({"R": sm(r), "S": sm(s_bad)}, {"R": r, "S": s_bad}, {})
    assert bad["S"]["verdict"] == "FAIL"
    few = X.decide({"R": sm(r), "S": sm(s_few)}, {"R": r, "S": s_few}, {})
    assert few["S"]["verdict"] == "INCONCLUSIVE"


def test_splits_are_deterministic_and_disjoint():
    a, b = X.assign_splits(X.fake_items(30, 0)), X.assign_splits(X.fake_items(30, 0))
    assert [i.split for i in a] == [i.split for i in b]
    assert sum(i.split == "dev" for i in a) == 10 and sum(i.split == "test" for i in a) == 20


def test_domain_items_overlapping_training_ids_refused(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps([{"key": "q_train_ghz_n", "domain": "quantum", "prompt": "p", "visible_tests": ["assert f(1)==1"], "all_tests": ["assert f(1)==1"]}]))
    with pytest.raises(X.EvalError, match="spent training ids"):
        X.domain_items_from_file(p, spent_ids=["q_train_ghz_n"])
    ok = X.domain_items_from_file(p)
    assert ok[0].selection_ok is False  # held-out domain items are report-only by default


def test_registry_invariant_and_no_frontier_symbols():
    from hivemind.jepa.autoresearch_verify import assert_specialist_registry_invariant

    assert assert_specialist_registry_invariant() == 11
    src = (ROOT / "scripts" / "x4_gwaya_e2e_eval.py").read_text()
    for banned in ("api.openai.com", "api.anthropic.com", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        assert banned not in src


def test_fresh_mbpp_set_is_243_and_pinned():
    try:
        items = X.mbpp_full_test_items()
    except Exception as exc:  # noqa: BLE001  (offline host without the dataset cache)
        pytest.skip(f"MBPP not available offline: {exc}")
    assert len(items) == X.FRESH_N
    assert hashlib.sha256(json.dumps(sorted(i.key for i in items)).encode()).hexdigest() == X.FRESH_IDS_SHA256


def test_s_that_keeps_too_few_correct_answers_fails():
    r = _rows(160, 140, 10)  # 130 accepted-correct
    s = _rows(160, 100, 2)  # 98 accepted-correct: 75 % retained, FV 2 %
    d = X.decide({"R": X.summarise(r), "S": X.summarise(s)}, {"R": r, "S": s}, {})
    assert d["S"]["verdict"] == "FAIL" and any("too small a share" in x for x in d["S"]["reasons"])


# ------------------------------------------------------------ arm S2 (docs/E_X4_GWAYA_E2E_AMENDMENT_S2.md)
class _Res:
    def __init__(self, tier, verdict="VERIFIED"):
        self.tier, self.verdict, self.code, self.model_seconds = tier, verdict, f"code-{tier}", 2.0


def _s2_runner(monkeypatch, solved, judged):
    """A Runner whose generation and judge are scripted: ``solved`` maps a ladder to a result, ``judged`` maps a tier to a judge status."""
    runner = X.Runner(client=None, router=None, promoted={})
    calls = []

    def solve(prompt, tests, ladder):
        calls.append(("solve", tuple(ladder)))
        return solved[tuple(ladder)]

    def judge(item, tier, code):
        calls.append(("judge", tier, code))
        return {"a_status": judged[tier], "a_reason": "scripted", "extra_seconds": 1.0}

    monkeypatch.setattr(runner.assistant, "solve", solve)
    monkeypatch.setattr(runner, "_run_judge", judge)
    monkeypatch.setattr(X, "hidden_ok", lambda code, item: code == "code-7b")
    return runner, calls


def _r(tier="1.5b", verdict="VERIFIED", hidden=False):
    return {"verdict": verdict, "tier": tier, "code": "code-" + tier, "hidden": hidden, "model_seconds": 1.0, "seconds": 1.0}


def test_s2_goes_on_until_the_judge_confirms(monkeypatch):
    runner, calls = _s2_runner(monkeypatch, {("3b", "7b"): _Res("3b"), ("7b",): _Res("7b")}, {"3b": "AUDITED", "7b": "VERIFIED"})
    e = runner.escalate(X.fake_items(1, 0)[0], _r(), {"a_status": "AUDITED"})
    assert calls == [("solve", ("3b", "7b")), ("judge", "3b", "code-3b"), ("solve", ("7b",)), ("judge", "7b", "code-7b")]
    assert (e["accepted"], e["tier"], e["hidden"], e["extra_seconds"]) == (True, "7b", True, 6.0)
    assert [s["a_status"] for s in e["steps"]] == ["AUDITED", "VERIFIED"]


def test_s2_abstains_when_no_model_is_confirmed(monkeypatch):
    runner, _ = _s2_runner(monkeypatch, {("3b", "7b"): _Res("3b"), ("7b",): _Res("7b")}, {"3b": "AUDITED", "7b": "AUDITED"})
    assert runner.escalate(X.fake_items(1, 0)[0], _r(), {"a_status": "AUDITED"})["accepted"] is False
    runner, calls = _s2_runner(monkeypatch, {("3b", "7b"): _Res("7b", "FAILED")}, {})
    assert runner.escalate(X.fake_items(1, 0)[0], _r(), {"a_status": "AUDITED"})["accepted"] is False
    assert calls == [("solve", ("3b", "7b"))]  # an answer that fails the visible test is never judged


@pytest.mark.parametrize("r,a_status,accepted", [(_r(), "VERIFIED", True), (_r("7b"), "AUDITED", False), (_r("7b", "FAILED"), "AUDITED", False)])
def test_s2_generates_nothing_when_there_is_nothing_to_escalate(monkeypatch, r, a_status, accepted):
    runner, calls = _s2_runner(monkeypatch, {}, {})
    e = runner.escalate(X.fake_items(1, 0)[0], r, {"a_status": a_status})
    assert e["accepted"] is accepted and calls == [] and e["extra_seconds"] == 0.0


def test_s2_full_fake_run_never_accepts_less_than_s(tmp_path):
    assert _fake_run(tmp_path, "dev", "dev.json", ["--arms", "R,S,S2", "--fake-items", "24"]) == 0
    r = json.loads((tmp_path / "dev.json").read_text())
    rows = r["result"]["rows"].values()
    assert all(v["S2"]["accepted"] for v in rows if v["S"]["accepted"])
    assert all(v["S2"]["model_seconds"] >= v["S"]["model_seconds"] for v in rows)
    assert r["config"]["s2_rules"] == X.S2_RULES and r["result"]["decision"]["S2"]["replaces_S"] is False


def test_runs_without_s2_keep_the_registered_config_hash():
    cfg = X.config_dict(["R", "S", "T", "U"], {}, X.Router().policy_sha256)
    assert canonical_sha256(cfg) == "4eda588f27b7c14e877448c20af63dfeef727ebc40322d147ce38141718cc722"  # the hash in the dev receipt of 2026-12-27


def test_s2_replaces_s_only_with_a_pass_and_a_clear_gain():
    r, s, s2_good, s2_same = _rows(160, 140, 10), _rows(160, 112, 4), _rows(160, 134, 5), _rows(160, 113, 4)
    sm = X.summarise

    def d(s2):
        return X.decide({"R": sm(r), "S": sm(s), "S2": sm(s2)}, {"R": r, "S": s, "S2": s2}, {})["S2"]

    assert d(s2_good)["verdict"] == "PASS" and d(s2_good)["replaces_S"] is True
    assert d(s2_same)["replaces_S"] is False
    assert d(_rows(160, 134, 16))["verdict"] == "FAIL"  # more answers, but too many wrong ones


# ------------------------------------------------------------ arm S3 (docs/E_X4_GWAYA_E2E_AMENDMENT_3_S3.md)
def test_s3_accepts_a_small_model_only_when_the_7b_agrees(monkeypatch):
    runner, calls = _s2_runner(monkeypatch, {}, {"7b": "VERIFIED"})
    e = runner.escalate3(X.fake_items(1, 0)[0], _r("1.5b", hidden=True), {"a_status": "VERIFIED"})
    assert calls == [("judge", "7b", "code-1.5b")] and (e["accepted"], e["tier"], e["hidden"]) == (True, "1.5b", True)
    assert e["steps"][0]["cross_check"] == "7b"


def test_s3_refused_cross_check_lets_the_ladder_go_on(monkeypatch):
    runner, calls = _s2_runner(monkeypatch, {("3b", "7b"): _Res("3b"), ("7b",): _Res("7b")}, {"3b": "VERIFIED", "7b": "AUDITED"})
    judged = iter(["AUDITED", "VERIFIED", "AUDITED", "VERIFIED"])  # cross-check of 1.5b, judge 3b, cross-check of 3b, judge 7b
    monkeypatch.setattr(runner, "_run_judge", lambda item, tier, code: calls.append(("judge", tier, code)) or {"a_status": next(judged), "a_reason": "s", "extra_seconds": 1.0})
    e = runner.escalate3(X.fake_items(1, 0)[0], _r("1.5b"), {"a_status": "VERIFIED"})
    assert calls == [("judge", "7b", "code-1.5b"), ("solve", ("3b", "7b")), ("judge", "3b", "code-3b"), ("judge", "7b", "code-3b"), ("solve", ("7b",)), ("judge", "7b", "code-7b")]
    assert (e["accepted"], e["tier"], e["hidden"], e["extra_seconds"]) == (True, "7b", True, 8.0)


@pytest.mark.parametrize("r,a_status,accepted,n_calls", [(_r("7b", hidden=True), "VERIFIED", True, 0), (_r("7b"), "AUDITED", False, 0), (_r("1.5b", "FAILED"), "AUDITED", False, 0)])
def test_s3_needs_no_cross_check_for_the_7b_or_a_failed_answer(monkeypatch, r, a_status, accepted, n_calls):
    runner, calls = _s2_runner(monkeypatch, {}, {})
    e = runner.escalate3(X.fake_items(1, 0)[0], r, {"a_status": a_status})
    assert e["accepted"] is accepted and len(calls) == n_calls
    assert runner.escalate3(X.fake_items(1, 0)[0], r, {"a_status": a_status}) is e  # cached


def test_s3_full_fake_run_and_its_verdict_fields(tmp_path):
    assert _fake_run(tmp_path, "dev", "dev.json", ["--arms", "R,S,S2,S3", "--fake-items", "24"]) == 0
    r = json.loads((tmp_path / "dev.json").read_text())
    assert r["config"]["s3_rules"] == X.S3_RULES and r["problem_set"] == "mbpp-fresh"
    d = r["result"]["decision"]["S3"]
    assert {"verdict", "verdict_at_7_5_percent", "improves_on_S2", "acc_delta_vs_S2", "fv_delta_vs_S2"} <= set(d)
    rows = r["result"]["rows"].values()
    assert all(not v["S3"]["accepted"] or v["R"]["verdict"] == "VERIFIED" for v in rows)


def test_s3_ceiling_is_the_owner_twenty_percent():
    def sm(rows):
        return X.summarise(rows)

    def row(ok, fv):
        return {"accepted": ok or fv, "correct": ok, "false_verified": fv, "model_seconds": 1.0, "seconds": 1.0}
    r = [row(True, False)] * 100 + [row(False, True)] * 30
    s3 = [row(True, False)] * 100 + [row(False, True)] * 15 + [row(False, False)] * 15  # 13 % wrong: above 7.5 %, below 20 %
    d = X.decide({"R": sm(r), "S3": sm(s3)}, {"R": r, "S3": s3}, {})["S3"]
    assert d["verdict"] == "PASS" and d["verdict_at_7_5_percent"] == "FAIL" and "improves_on_S2" not in d


def test_runs_without_s3_keep_the_registered_config_hash():
    assert "s3_rules" not in X.config_dict(["R", "S", "S2"], {}, "")


def test_humaneval_set_is_the_frozen_v3_split_and_has_no_dev(tmp_path):
    items = X.humaneval_items()
    assert len(items) == 160 and {i.split for i in items} == {"test"} and all("check(" in i.all_tests[0] for i in items)
    with pytest.raises(SystemExit, match="no dev split"):
        X.main(["--split", "dev", "--fake", "--problem-set", "humaneval-v3", "--receipt", str(tmp_path / "x.json"), "--test-ledger", str(tmp_path / "l.json")])


def test_humaneval_fake_test_run_wires_through(tmp_path):
    assert _fake_run(tmp_path, "test", "he.json", ["--arms", "R,S,S2,S3", "--problem-set", "humaneval-v3", "--fake-items", "6"]) == 0
    r = json.loads((tmp_path / "he.json").read_text())
    assert r["problem_set"] == "humaneval-v3" and r["n_ids"] == 6 and "train_twin_keys" not in r
    assert sum(v["R"]["correct"] for v in r["result"]["rows"].values()) >= 1


def test_every_humaneval_visible_assert_is_accepted_by_the_assistant():
    # The test run of 28 Dec 2026 stopped on HumanEval/87, whose visible assert spans lines.
    for it in X.humaneval_items():
        X.gl.validate_tests(it.visible_tests)
    assert X.one_line("assert f([\n  1,\n  2]) == 3") == "assert f([1, 2]) == 3" and X.one_line("assert g(1) == 2") == "assert g(1) == 2"


def test_an_item_the_assistant_would_refuse_stops_before_the_split_is_consumed():
    it = X.fake_items(1, 0)[0]
    it.visible_tests = ["assert f([\n1]) == 1"]
    with pytest.raises(X.EvalError, match="single-line"):
        it.validate()
