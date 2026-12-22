"""GWAYA verifier confirmation v3 (HumanEval): frozen file, decision table, ladder accounting, fake run, resume, refusals.  CPU only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
RUNNER = ROOT / "scripts/autoresearch_verify/gw_h1_h2/run_gwh12_verifier_confirmation_v3.py"
_spec = importlib.util.spec_from_file_location("gwh12_v3", RUNNER)
v3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v3)

import e15_gate as g  # noqa: E402
from e16_fake_ollama import FakeOllama  # noqa: E402

needs_sandbox = pytest.mark.skipif(not g.gate_available(), reason="user-namespace sandbox unavailable")
try:
    v3.split_mod.cached_parquet()
    HAVE_PARQUET = True
except SystemExit:
    HAVE_PARQUET = False
needs_parquet = pytest.mark.skipif(not HAVE_PARQUET, reason="HumanEval parquet not in the local HF cache")
VOLATILE = ("started_utc", "finished_utc", "resumed_rows", "receipt_sha256")


def strip_wall(obj):
    """Drop wall-clock fields (they differ between runs); everything else must be identical."""
    if isinstance(obj, dict):
        return {k: strip_wall(v) for k, v in obj.items() if k not in ("wall_s", "wall_seconds") and k not in VOLATILE}
    if isinstance(obj, list):
        return [strip_wall(x) for x in obj]
    return obj


# ---------------------------------------------------------------- the frozen file
def test_frozen_file_loads_and_matches_prereg():
    split = v3.load_split()
    ps = v3.problems_from(split)
    assert len(ps) == 160 and ps[0].key == split["problems"][0]["task_id"]
    p, rec = ps[0], split["problems"][0]
    assert p.visible_tests == [rec["visible_assert"]] and p.all_tests == [rec["hidden_verdict_test"]] and p.setup == rec["setup"]
    assert p.user_text == rec["prompt"] and "Your code should pass this test:\n" + rec["visible_assert"] in p.messages[-1]["content"]
    assert rec["hidden_verdict_test"].rstrip().endswith(f"check({rec['entry_point']})")
    he10 = next(x for x in ps if x.key == "HumanEval/10")
    assert "def is_palindrome" in he10.setup  # frozen helper-aware setup, not humaneval_setup()


def test_sha_refusal(tmp_path):
    raw = v3.SPLIT_FILE.read_bytes()
    bad = tmp_path / "split.json"
    bad.write_bytes(raw.replace(b'"order_seed":20261223', b'"order_seed":20261224'))
    assert hashlib.sha256(bad.read_bytes()).hexdigest() != v3.SPLIT_SHA256
    with pytest.raises(SystemExit, match="not the pre-registered"):
        v3.load_split(bad)
    with pytest.raises(SystemExit, match="not the pre-registered"):
        v3.main(["--problems-file", str(bad), "--fake", "--receipt", str(tmp_path / "r.json")])
    with pytest.raises(SystemExit, match="outside the frozen split"):
        v3.refuse_unknown_ids(["HumanEval/32"], v3.load_split())  # excluded by the split rule


def test_prereg_states_the_frozen_values():
    text = v3.PREREG.read_text()
    for needle in (v3.SPLIT_SHA256, v3.IDS_SHA256, v3.LAYER_SHA256, v3.PARQUET_SHA256, "VERIFIED ≥ 70", "1000 × false ≤ 75 × VERIFIED", "10,000", "20261223"):
        assert needle in text, needle
    assert (v3.FLOOR, v3.GUARD_NUM, v3.GUARD_DEN, v3.BOOT_N, v3.BOOT_SEED) == (70, 75, 1000, 10_000, 20261223)
    assert v3.NEED == {"3b": 1, "7b": 1} and v3.TIERS == ("3b", "7b") and v3.MIN_FREE_MIB == 4300


# ---------------------------------------------------------------- decision table
@pytest.mark.parametrize("verified,false,expected", [
    (69, 0, "INCONCLUSIVE"), (70, 0, "PASS"),  # floor edge
    (70, 5, "PASS"), (70, 6, "FAIL"),  # guard edge at 70: 7.1 % passes, 8.6 % fails
    (89, 6, "PASS"), (89, 7, "FAIL"), (110, 8, "PASS"), (110, 9, "FAIL"),
    (120, 9, "PASS"), (120, 10, "FAIL"),  # exactly 7.5 % passes (integer comparison)
    (0, 0, "INCONCLUSIVE"), (69, 69, "INCONCLUSIVE"),
])
def test_decision_table(verified, false, expected):
    assert v3.decide(verified, false) == expected


def test_overall_verdict():
    mk = lambda *d: dict(zip(v3.CONFIGS, d))  # noqa: E731
    assert v3.overall_verdict(mk("PASS", "PASS", "PASS"), True) == "MET"
    assert v3.overall_verdict(mk("PASS", "FAIL", "PASS"), True) == "NOT_MET"
    assert v3.overall_verdict(mk("INCONCLUSIVE", "FAIL", "PASS"), True) == "NOT_MET"
    assert v3.overall_verdict(mk("INCONCLUSIVE", "PASS", "PASS"), True) == "INCONCLUSIVE"
    assert v3.overall_verdict(mk("PASS", "PASS", "PASS"), False) == "ABORTED"
    assert v3.overall_verdict(mk("FAIL", "PASS", "PASS"), False) == "ABORTED"


def row(acc, status="VERIFIED", hidden=True, s=1.0):
    return {"accepted": acc, "calls": 1, "seconds": s, "extra_calls": 1 if acc else 0, "extra_seconds": 0.0, "hidden": hidden, "a": [status, ""],
            "others": ["x"] if status == "VERIFIED" else [], "identical_skipped": 0}


def synth(spec):
    """spec: list of (3b row, 7b row)."""
    return [{"key": f"HumanEval/{i}", "3b": {"candidate": a}, "7b": {"candidate": b}} for i, (a, b) in enumerate(spec)]


def test_ladder_accounting():
    pp = synth([
        (row(True), row(True)),  # 3b VERIFIED: ladder stops at 3b
        (row(True, "AUDITED"), row(True, hidden=False)),  # 3b audited -> 7b VERIFIED but wrong
        (row(False), row(True, "AUDITED")),  # nobody VERIFIED; 7b accepted (visible-only VERIFIED)
        (row(True, hidden=False), row(True)),  # 3b false-VERIFIED: the ladder keeps it (does not climb)
        (row(False), row(False)),
    ])
    ev = v3.evaluate(pp, 5)
    c = ev["configurations"]
    assert (c["3b_alone"]["verified"], c["3b_alone"]["false_verified"]) == (2, 1)
    assert (c["7b_alone"]["verified"], c["7b_alone"]["false_verified"]) == (3, 1)
    assert (c["ladder_3b_7b"]["verified"], c["ladder_3b_7b"]["false_verified"]) == (3, 2)
    assert c["ladder_3b_7b"]["ladder_summary"]["problems_reaching_tier"] == {"3b": 5, "7b": 3}
    assert c["ladder_3b_7b"]["ladder_summary"]["gpu_seconds"] == 5 + 3
    ro = c["ladder_3b_7b"]["reported_only"]
    assert ro["a"]["acc"] == 1 / 5 and ro["visible_only"]["verified"] == 4  # visible-only ladder climbs on "not accepted"
    assert ev["reported_only"]["delta_acc_ladder_minus_7b"]["delta"] == pytest.approx(1 / 5 - 2 / 5)
    assert ev["verdict"] == "INCONCLUSIVE" and all(x["decision"] == "INCONCLUSIVE" for x in c.values())


def test_reported_metrics_never_gate():
    # 70 VERIFIED, 5 false on every configuration: PASS whatever ACC / Delta ACC / retained say
    spec = [(row(True, hidden=i >= 5), row(True, hidden=i >= 5)) for i in range(70)] + [(row(False), row(False))] * 90
    ev = v3.evaluate(synth(spec), 160)
    assert ev["verdict"] == "MET" and ev["reported_only"]["delta_acc_ladder_minus_7b"]["delta"] == 0
    spec6 = [(row(True, hidden=i >= 6), row(True, hidden=i >= 6)) for i in range(70)] + [(row(False), row(False))] * 90
    assert v3.evaluate(synth(spec6), 160)["verdict"] == "NOT_MET"


def test_incomplete_rows_are_aborted():
    pp = synth([(row(True), row(True))] * 3)
    del pp[2]["7b"]
    ev = v3.evaluate(pp, 3)
    assert ev["verdict"] == "ABORTED" and ev["configurations"] == {}
    assert v3.evaluate(synth([(row(True), row(True))] * 3), 4)["verdict"] == "ABORTED"


def test_paired_bootstrap_is_deterministic():
    a, b = [1, 0, 1, 1, 0] * 32, [1, 0, 0, 1, 0] * 32
    r1, r2 = v3.paired_bootstrap(a, b), v3.paired_bootstrap(a, b)
    assert r1 == r2 and r1["n_boot"] == 10_000 and r1["seed"] == 20261223
    assert r1["delta"] == pytest.approx(0.2) and r1["ci95"][0] <= r1["delta"] <= r1["ci95"][1] and r1["ci95"][0] < r1["ci95"][1]


# ---------------------------------------------------------------- T4 safety (mocked; no GPU, no lease)
def test_refuses_when_a_foreign_model_is_loaded():
    fake = FakeOllama({}, preloaded=[("other:1b", 2048)])
    client = v3.oll.Client(fake.start())
    try:
        with pytest.raises(SystemExit, match="did not load"):
            v3.preflight(client, lambda: 15000, v3.MIN_FREE_START_MIB)
        guard = v3.make_guard(client, {"qwen2.5-coder:3b"}, lambda: 15000)
        with pytest.raises(v3.HardStop, match="did not load"):
            guard()
        assert "other:1b" in [m["name"] for m in client.ps()]  # never evicted
    finally:
        fake.stop()


def test_preflight_and_guard_vram_floor():
    fake = FakeOllama({})
    client = v3.oll.Client(fake.start())
    try:
        assert v3.preflight(client, lambda: 10_300, v3.MIN_FREE_START_MIB) == 10_300
        with pytest.raises(SystemExit, match="free VRAM"):
            v3.preflight(client, lambda: 10_299, v3.MIN_FREE_START_MIB)
        with pytest.raises(SystemExit, match="free VRAM"):
            v3.preflight(client, lambda: None, v3.MIN_FREE_START_MIB)
        v3.make_guard(client, set(), lambda: 4300)()
        with pytest.raises(v3.HardStop, match="4300"):
            v3.make_guard(client, set(), lambda: 4299)()
    finally:
        fake.stop()


def test_hard_stop_before_next_problem(tmp_path):
    pol = SimpleNamespace(k_initial_samples_15b=4, max_repair_rounds_15b=0, k_initial_samples_3b=3, max_repair_rounds_3b=1,
                          max_false_verified_rate_15b=0.075, max_false_verified_rate_3b=0.075, max_false_verified_rate_7b=0.055)
    ck = v3.v2.Checkpoint(tmp_path / "p.jsonl", {})
    with pytest.raises(v3.HardStop):
        v3.measure(object(), [SimpleNamespace(key="HumanEval/0")], pol, ck, hard_stop=datetime.now(timezone.utc) - timedelta(seconds=1))
    assert ck.rows == {}


def test_t4_refusals_without_go_or_hard_stop(tmp_path):
    with pytest.raises(SystemExit, match="hard-stop"):
        v3.main(["--receipt", str(tmp_path / "r.json"), "--owner-t4-go"])
    with pytest.raises(SystemExit, match="owner-t4-go"):
        v3.main(["--receipt", str(tmp_path / "r.json"), "--hard-stop-utc", (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat()])
    with pytest.raises(SystemExit, match="only with --fake"):
        v3.main(["--receipt", str(tmp_path / "r.json"), "--fake-problems", "3"])


# ---------------------------------------------------------------- fake end to end, resume, overwrite
@needs_sandbox
@needs_parquet
def test_fake_end_to_end_resume_and_overwrite(tmp_path):
    full = tmp_path / "full" / "fake.json"
    assert v3.main(["--fake", "--fake-problems", "4", "--receipt", str(full)]) == 0
    d = json.loads(full.read_text())
    assert d["mode"] == "fake-selfcheck" and d["split_sha256"] == v3.SPLIT_SHA256 and len(d["per_problem"]) == 4
    assert set(d["configurations"]) == set(v3.CONFIGS) and d["verdict"] == "INCONCLUSIVE"  # 4 problems cannot reach the floor of 70
    assert d["configurations"]["7b_alone"]["verified"] >= 1  # the wiring really verifies something
    sealed = d.pop("receipt_sha256")
    assert v3.judge.canonical_sha256(d) == sealed

    with pytest.raises(SystemExit, match="exists"):  # one receipt only, never overwritten
        v3.main(["--fake", "--fake-problems", "4", "--receipt", str(full)])
    with pytest.raises(FileExistsError):
        v3.write_receipt(full, {"x": 1})
    assert json.loads(full.read_text())["receipt_sha256"] == sealed

    # interrupted after 3 rows, then resumed with the same command: identical result
    part = tmp_path / "part" / "fake.json"
    calls = {"n": 0}

    def stop_after_3() -> None:
        calls["n"] += 1
        if calls["n"] > 3:
            raise v3.HardStop("test stop")

    assert v3.main(["--fake", "--fake-problems", "4", "--receipt", str(part)], _guard=stop_after_3) == 3
    assert not part.exists() and len(part.with_name(part.name + ".partial.jsonl").read_text().splitlines()) == 1 + 3
    assert v3.main(["--fake", "--fake-problems", "4", "--receipt", str(part)]) == 0
    r = json.loads(part.read_text())
    assert r["resumed_rows"] == 3
    assert strip_wall(r) == strip_wall(json.loads(full.read_text()))


@needs_sandbox
@needs_parquet
def test_exploratory_14b_requires_gating_receipt_and_takes_unverified_only(tmp_path):
    gate_r = tmp_path / "g.json"
    with pytest.raises(SystemExit, match="only after the gating receipt"):
        v3.main(["--fake", "--exploratory-14b", "--hard-stop-14b-utc", (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(), "--receipt", str(gate_r)])
    assert v3.main(["--fake", "--fake-problems", "6", "--receipt", str(gate_r)]) == 0
    gating = v3.load_gating_receipt(gate_r)
    ps = v3.problems_from(v3.load_split())[:6]
    todo = v3.exploratory_problems(gating, ps)
    lad = {r["key"]: v3.config_outcomes([r], ("3b", "7b"), "a")[0]["verified"] for r in gating["per_problem"]}
    assert [p.key for p in todo] == [p.key for p in ps if not lad[p.key]] and len(todo) >= 1
    before = gate_r.read_bytes()
    assert v3.main(["--fake", "--fake-problems", "6", "--exploratory-14b", "--hard-stop-14b-utc",
                    (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(), "--receipt", str(gate_r)]) == 0
    assert gate_r.read_bytes() == before  # the gating receipt is never touched
    ex = json.loads(gate_r.with_name("g.exploratory_14b.json").read_text())
    assert ex["label"].startswith("EXPLORATORY") and ex["problems_reached"] == len(todo) and ex["gating_verdict"] == gating["verdict"]


# ---------------------------------------------------------------- added after review: ABORTED receipt, lease loss, 2 h lead, real 14b input
def test_hard_stop_lead_for_a_fresh_start():
    now = datetime(2026, 12, 22, 20, 0, tzinfo=timezone.utc)
    v3.check_hard_stop_lead(now + timedelta(hours=2), 0, now)
    with pytest.raises(SystemExit, match="2 h ahead"):
        v3.check_hard_stop_lead(now + timedelta(hours=2) - timedelta(seconds=1), 0, now)
    v3.check_hard_stop_lead(now + timedelta(minutes=5), 17, now)  # a resume only needs a future stop
    with pytest.raises(SystemExit, match="future"):
        v3.check_hard_stop_lead(now, 17, now)


def test_guard_stops_when_the_lease_is_lost():
    fake = FakeOllama({})
    client = v3.oll.Client(fake.start())
    try:
        v3.make_guard(client, set(), lambda: 15000, lambda: True)()
        with pytest.raises(v3.HardStop, match="lease"):
            v3.make_guard(client, set(), lambda: 15000, lambda: False)()
    finally:
        fake.stop()


@needs_sandbox
@needs_parquet
def test_seal_aborted_receipt_is_terminal(tmp_path):
    r = tmp_path / "ab.json"
    with pytest.raises(SystemExit, match="checkpoint of a stopped run"):
        v3.main(["--fake", "--fake-problems", "3", "--seal-aborted", "--receipt", str(r)])
    calls = {"n": 0}

    def stop_after_4() -> None:
        calls["n"] += 1
        if calls["n"] > 4:
            raise v3.HardStop("test stop")

    assert v3.main(["--fake", "--fake-problems", "3", "--receipt", str(r)], _guard=stop_after_4) == 3  # 3b done, 1 of 3 on 7b
    assert v3.main(["--fake", "--fake-problems", "3", "--seal-aborted", "--receipt", str(r)]) == 0
    d = json.loads(r.read_text())
    assert d["verdict"] == "ABORTED" and d["configurations"] == {} and d["rows_measured"] == {"3b": 3, "7b": 1}
    sealed = d.pop("receipt_sha256")
    assert v3.judge.canonical_sha256(d) == sealed
    with pytest.raises(SystemExit, match="exists"):  # sealing ABORTED is terminal: no resume over it
        v3.main(["--fake", "--fake-problems", "3", "--receipt", str(r)])


@needs_sandbox
@needs_parquet
def test_real_14b_refuses_a_fake_gating_receipt(tmp_path):
    gate_r = tmp_path / "g.json"
    assert v3.main(["--fake", "--fake-problems", "2", "--receipt", str(gate_r)]) == 0
    a = SimpleNamespace(receipt=gate_r, fake=False)
    with pytest.raises(SystemExit, match="160-problem T4 gating receipt"):
        v3.run_14b(a, v3.load_split(), [], None)
