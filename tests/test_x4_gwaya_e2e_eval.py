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


# ------------------------------------------------------------ arm S3 & under-load VRAM telemetry (docs/E_X4_GWAYA_E2E_AMENDMENT_S3.md)
def test_judge_tier_for_maps_non_top_to_next_larger_tier():
    assert X.judge_tier_for("1.5b") == "3b"
    assert X.judge_tier_for("3b") == "7b"
    assert X.judge_tier_for("7b") == "7b"


def test_runs_without_s3_keep_dec27_and_dec28_registered_config_hashes():
    cfg_r_s_t_u = X.config_dict(["R", "S", "T", "U"], {}, X.Router().policy_sha256)
    assert canonical_sha256(cfg_r_s_t_u) == "4eda588f27b7c14e877448c20af63dfeef727ebc40322d147ce38141718cc722"
    cfg_r_s_s2 = X.config_dict(["R", "S", "S2"], {}, "")
    assert canonical_sha256(cfg_r_s_s2) == "81397aec28203bb4d57abce78d729f1825cc8eec5aa167f44d58a35376e406f1"


def test_runner_guard_tracks_lowest_probed_free_vram_under_load():
    readings = iter([14900, 9861, 8459, 10200])
    runner = X.Runner(client=None, router=None, promoted={}, vram_probe=lambda: next(readings), enforce_vram=True)
    for _ in range(4):
        runner._guard()
    assert runner.min_free_vram_mib == 8459


def test_s3_cross_tier_catches_small_tier_wrong_answer_and_escalates(monkeypatch):
    runner = X.Runner(client=None, router=None, promoted={})
    calls = []

    def solve(prompt, tests, ladder):
        calls.append(("solve", tuple(ladder)))
        return _Res("3b") if ladder == ("3b", "7b") else _Res("7b")

    def cross_judge(item, tier, code):
        j_tier = X.judge_tier_for(tier)
        calls.append(("cross_judge", tier, j_tier, code))
        # 3b refutes wrong 1.5b answer; 7b refutes wrong 3b answer; 7b confirms correct 7b answer
        return {"a_status": "VERIFIED" if tier == "7b" else "AUDITED", "a_reason": "scripted", "extra_seconds": 1.5}

    monkeypatch.setattr(runner.assistant, "solve", solve)
    monkeypatch.setattr(runner, "_run_cross_tier_judge", cross_judge)
    monkeypatch.setattr(X, "hidden_ok", lambda code, item: code == "code-7b")

    e3 = runner.escalate_cross_tier(X.fake_items(1, 0)[0], _r("1.5b", "VERIFIED", hidden=False))
    assert calls == [
        ("cross_judge", "1.5b", "3b", "code-1.5b"),
        ("solve", ("3b", "7b")),
        ("cross_judge", "3b", "7b", "code-3b"),
        ("solve", ("7b",)),
        ("cross_judge", "7b", "7b", "code-7b"),
    ]
    assert (e3["accepted"], e3["tier"], e3["hidden"]) == (True, "7b", True)
    assert [(s["tier"], s["judge_tier"], s["a_status"]) for s in e3["steps"]] == [
        ("1.5b", "3b", "AUDITED"),
        ("3b", "7b", "AUDITED"),
        ("7b", "7b", "VERIFIED"),
    ]


def test_s3_abstains_immediately_when_r_failed_and_full_fake_run_succeeds(tmp_path):
    runner = X.Runner(client=None, router=None, promoted={})
    e3 = runner.escalate_cross_tier(X.fake_items(1, 0)[0], _r("7b", "FAILED", hidden=False))
    assert e3["accepted"] is False and e3["steps"] == [] and e3["extra_seconds"] == 0.0

    assert _fake_run(tmp_path, "dev", "dev_s3.json", ["--arms", "R,S2,S3", "--fake-items", "12"]) == 0
    rec = json.loads((tmp_path / "dev_s3.json").read_text())
    assert rec["config"]["s3_rules"] == X.S3_RULES
    assert "S3" in rec["result"]["decision"] and "replaces_S2" in rec["result"]["decision"]["S3"]


def test_s3_replaces_s2_only_when_passing_with_lower_false_verified_rate():
    r = _rows(160, 140, 14)       # 126 ok, 14 wrong (10.0%)
    s2 = _rows(160, 134, 11)      # 123 ok, 11 wrong (8.2%)
    s3_good = _rows(160, 130, 6)  # 124 ok, 6 wrong (4.6% <= 7.5% & < S2)
    s3_worse = _rows(160, 130, 12)
    sm = X.summarise

    d_good = X.decide({"R": sm(r), "S2": sm(s2), "S3": sm(s3_good)}, {"R": r, "S2": s2, "S3": s3_good}, {})["S3"]
    assert d_good["verdict"] == "PASS" and d_good["replaces_S2"] is True
    d_bad = X.decide({"R": sm(r), "S2": sm(s2), "S3": sm(s3_worse)}, {"R": r, "S2": s2, "S3": s3_worse}, {})["S3"]
    assert d_bad["verdict"] == "FAIL" and d_bad["replaces_S2"] is False


def test_device_profile_rtx2070_vram_floor_and_parser_defaults():
    p_def = X.build_parser().parse_args(["--split", "dev", "--receipt", "r.json"])
    assert p_def.device_profile == "t4" and p_def.lease_tool is None
    p_rtx = X.build_parser().parse_args(["--split", "dev", "--receipt", "r.json", "--device-profile", "rtx2070", "--lease-tool", "l.py"])
    assert p_rtx.device_profile == "rtx2070" and p_rtx.lease_tool == Path("l.py")

    # T4 floor refuses 3000 MiB; RTX 2070 floor (1536 MiB) accepts 2200 MiB and refuses 1200 MiB
    with pytest.raises(X.EvalError):
        X.vram_guard(3000)
    X.vram_guard(2200, min_free_mib=X.RTX2070_MIN_FREE_VRAM_MIB)
    with pytest.raises(X.EvalError):
        X.vram_guard(1200, min_free_mib=X.RTX2070_MIN_FREE_VRAM_MIB)

    readings = iter([5400, 2400, 1950])
    runner = X.Runner(client=None, router=None, promoted={}, vram_probe=lambda: next(readings), enforce_vram=True,
                      min_free_vram_floor_mib=X.RTX2070_MIN_FREE_VRAM_MIB)
    for _ in range(3):
        runner._guard()
    assert runner.min_free_vram_mib == 1950

