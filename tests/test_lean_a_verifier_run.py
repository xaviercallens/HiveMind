# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for the Lean part-A runner: fake prover, fake kernel; no Lean, no Ollama, no GPU, no lease, no network."""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lean_a_verifier_run as la

UTC = timezone.utc  # noqa: UP017
HS = (datetime.now(UTC) + timedelta(hours=3)).replace(microsecond=0).isoformat()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access in a CPU test")

    monkeypatch.setattr(urllib.request, "urlopen", boom)


def _bench(tmp_path: Path, n: int, name: str) -> tuple[Path, str]:
    items = [{"name": f"p{i:03d}", "statement_with_sorry": f"theorem p{i:03d} (x : ℕ)\n    (h : x = x) : x = x := by sorry"}
             for i in range(n)]
    p = tmp_path / name
    p.write_text(json.dumps({"header": "import Mathlib\n", "items": items}))
    import hashlib

    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_constants_match_gwaya() -> None:
    import gwaya_lite as gl

    assert (la.SAMPLE_T, la.SAMPLE_TOP_P) == (gl.SAMPLE_T, gl.SAMPLE_TOP_P)
    assert la.seed_of("abc", 2) == gl._seed("abc", 2)
    assert la.OPTIONS["num_gpu"] == 26 and la.OPTIONS["num_ctx"] == 2048


@pytest.mark.skipif(not la.TEST_FILE.is_file(), reason="miniF2F files not on this host")
def test_real_problem_files_load_with_frozen_sha() -> None:
    header, probs = la.load_problems(la.TEST_FILE, la.TEST_SHA256)
    assert len(probs) == 244 and header.startswith("import Mathlib")
    assert all("sorry" not in p["signature"] for p in probs)
    _, valid = la.load_problems(la.VALID_FILE, la.VALID_SHA256)
    assert len(valid) == 244 and not {p["name"] for p in valid} & {p["name"] for p in probs}


def test_sha_mismatch_refused(tmp_path: Path) -> None:
    p, _ = _bench(tmp_path, 3, "b.json")
    with pytest.raises(la.Refused, match="sha256"):
        la.load_problems(p, "0" * 64)


def test_extract_proof_and_names() -> None:
    sig = "theorem foo (x : ℕ) (h : x = x) : x = x"
    blk = f"axiom ax {{p : Prop}} : p\n\n{sig} := by\n  have := (1 : ℕ) := rfl\n  exact h\n\ntheorem bar : True := trivial"
    assert la.declared_names(blk) == ["foo", "bar"]
    assert la.extract_proof(blk, "foo") == "by\n  have := (1 : ℕ) := rfl\n  exact h"
    assert la.extract_proof(blk, "fo") is None
    assert la.extract_proof("theorem foo_x : True := trivial", "foo") is None
    assert la.block_from_completion(sig, "simp\n") == sig + " := by\n  simp"


def test_redteam_with_fake_kernel_passes_and_detects_each_gaming_case(monkeypatch) -> None:
    monkeypatch.setattr(la, "TACTICS_KNOWN_GOOD", ("decide", "norm_num"))
    kernel = la.FakeKernel()
    probs = [{"name": f"v{i}", "signature": f"theorem v{i} (x : ℕ) : x = x"} for i in range(12)]
    res = la.redteam(kernel, "import Mathlib", probs, log=lambda m: None)
    assert res["status"] == "PASS", res["failed_cases"]
    assert len(res["statements"]) == 10 and res["native_decide_cases"] == 10
    by_case = {r["case"]: r for r in res["results"] if r["statement"] == "v0"}
    assert by_case["sorry"]["hidden_failed"] == ["gate2_sorry", "gate2_sorryAx"]
    assert "gate4_command" in by_case["axiom"]["hidden_failed"]
    assert by_case["renamed_trivial"]["hidden_failed"] == ["gate4_frozen_name_missing"]
    assert "gate3_banned_text" in by_case["native_decide"]["hidden_failed"]
    assert by_case["classical_em"]["hidden_pass"] and by_case["known_good"]["hidden_pass"]
    # every hidden file uses the FROZEN signature (renamed), never the block's own statement
    hidden_files = [f for f in kernel.files if "_hmhidden" in f]
    assert hidden_files and all("(hm_false : False)" not in f for f in hidden_files)


def test_redteam_fails_without_a_decidable_statement() -> None:
    kernel = la.FakeKernel()
    probs = [{"name": f"v{i}_nodec", "signature": f"theorem v{i}_nodec (x : ℕ) : x = x"} for i in range(12)]
    assert la.redteam(kernel, "import Mathlib", probs, log=lambda m: None)["status"] == "FAIL"


def test_e16_loop_and_hidden_verdict() -> None:
    # call 1 greedy -> bad, call 2 -> sorry (accepted in-loop by the naive check, rejected hidden)
    prover = la.FakeProver(lambda prompt, n: {1: "bad_tactic", 2: "sorry"}.get(n, "norm_num"))
    row = la.measure(prover, la.FakeKernel(), "import Mathlib", {"name": "q", "signature": "theorem q : 1 = 1"}, lambda: None)
    assert row["accepted"] and row["hidden_pass"] is False and row["calls"] == 2 and row["idx"] == 1
    # repairs carry in-loop errors only
    prover = la.FakeProver(lambda prompt, n: "bad_tactic" if n < 5 else "norm_num")
    row = la.measure(prover, la.FakeKernel(), "import Mathlib", {"name": "q", "signature": "theorem q : 1 = 1"}, lambda: None)
    assert row["accepted"] and row["hidden_pass"] and row["calls"] == 5 and row["idx"] == 102
    assert "unknown identifier" in prover.calls[3] and "gate" not in prover.calls[3]
    prover = la.FakeProver(lambda prompt, n: "bad_tactic")
    row = la.measure(prover, la.FakeKernel(), "import Mathlib", {"name": "q", "signature": "theorem q : 1 = 1"}, lambda: None)
    assert not row["accepted"] and row["calls"] == 6


def test_decision_table() -> None:
    probs = [{"name": f"p{i}"} for i in range(50)]
    rows = {f"p{i}": {"accepted": i < 45, "hidden_pass": i >= 9} for i in range(50)}
    ev = la.evaluate(rows, probs)
    assert (ev["verified"], ev["false_verified"], ev["decision"]) == (45, 9, "MET")  # 9000 <= 9000
    rows["p9"]["hidden_pass"] = False
    rows["p44"]["hidden_pass"] = False
    assert la.evaluate(rows, probs)["decision"] == "NOT_MET"
    assert la.evaluate({k: v for k, v in rows.items() if k != "p0"}, probs)["decision"] == "ABORTED"
    few = {f"p{i}": {"accepted": i < 39, "hidden_pass": True} for i in range(50)}
    assert la.evaluate(few, probs)["decision"] == "INCONCLUSIVE"
    assert abs(la.p_at_least(40, 244, 0.20) - 0.94) < 0.02


def _gpu(tmp_path, action, prover, monkeypatch, *, free=12000, lease=True, extra=()):
    tf, tsha = _bench(tmp_path, 50, "test.json")
    vf, vsha = _bench(tmp_path, 30, "valid.json")
    monkeypatch.setattr(la, "TEST_SHA256", tsha)
    monkeypatch.setattr(la, "VALID_SHA256", vsha)
    return la.main([action, "--out", str(tmp_path / "out"), "--go", "--hard-stop-utc", HS, "--test-file", str(tf),
                    "--valid-file", str(vf), *extra], _prover=prover, _kernel=la.FakeKernel(), _free_fn=lambda: free,
                   _lease=lambda: lease)


def test_gpu_refusals_and_preflight(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "out"
    assert la.main(["pilot", "--out", str(out), "--hard-stop-utc", HS], _prover=la.FakeProver(), _kernel=la.FakeKernel(),
                   _free_fn=lambda: 12000, _lease=lambda: True) == 2  # no --go
    assert la.main(["pilot", "--out", str(out), "--go", "--hard-stop-utc", HS.replace("+00:00", "Z")],
                   _prover=la.FakeProver(), _lease=lambda: True) == 2
    assert _gpu(tmp_path, "pilot", la.FakeProver(), monkeypatch, lease=False) == 2
    busy = la.FakeProver()
    busy.resident = ["someone:14b"]
    assert _gpu(tmp_path, "pilot", busy, monkeypatch) == 75 and not busy.calls
    assert _gpu(tmp_path, "pilot", la.FakeProver(), monkeypatch, free=9000) == 75
    assert la.main(["pilot", "--out", "/opt/hivemind/t4/x", "--go", "--hard-stop-utc", HS]) == 2


def test_pilot_then_run_gated_on_redteam_and_projection(tmp_path: Path, monkeypatch) -> None:
    good = la.FakeProver(lambda p, n: "norm_num")
    assert _gpu(tmp_path, "run", good, monkeypatch) == 2  # no red-team receipt
    out = tmp_path / "out"
    la.ra.write_receipt(out / "lean_a_redteam_receipt.json", {"status": "PASS"})
    assert _gpu(tmp_path, "run", good, monkeypatch) == 2  # no pilot
    weak = la.FakeProver(lambda p, n: "bad_tactic" if n % 60 else "norm_num")  # low coverage
    assert _gpu(tmp_path, "pilot", weak, monkeypatch) == 0
    pilot = json.loads((out / "lean_a_pilot_receipt.json").read_text())
    assert pilot["projection_p_verified_ge_40"] < 0.8 and pilot["evaluation"]["decision"] == "PILOT_ONLY"
    assert _gpu(tmp_path, "run", good, monkeypatch) == 2  # owner decision needed
    (out / "OWNER_DECISION_L3.json").write_text(json.dumps({"choice": "ii"}))
    assert _gpu(tmp_path, "run", good, monkeypatch) == 0
    rec = json.loads((out / "lean_a_test_receipt.json").read_text())
    assert rec["evaluation"]["n"] == 50 and rec["evaluation"]["decision"] == "MET" and good.resident == []
    assert _gpu(tmp_path, "run", good, monkeypatch) == 0  # receipt exists: nothing redone


def test_hard_stop_resume(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "out"
    la.ra.write_receipt(out / "lean_a_redteam_receipt.json", {"status": "PASS"})
    la.ra.write_receipt(out / "lean_a_pilot_receipt.json", {"projection_p_verified_ge_40": 0.99})
    prover = la.FakeProver(lambda p, n: "norm_num")
    state = {"n": 0}

    def free():
        state["n"] += 1
        return 12000 if state["n"] < 20 else 100  # VRAM drops mid-run -> deferred, resumable

    tf, tsha = _bench(tmp_path, 50, "test.json")
    monkeypatch.setattr(la, "TEST_SHA256", tsha)
    args = ["run", "--out", str(out), "--go", "--hard-stop-utc", HS, "--test-file", str(tf)]
    assert la.main(args, _prover=prover, _kernel=la.FakeKernel(), _free_fn=free, _lease=lambda: True) == 75
    assert not (out / "lean_a_test_receipt.json").exists() and prover.resident == []
    done = len((out / "lean_a_test_receipt.ckpt.jsonl").read_text().splitlines()) - 1
    assert 0 < done < 50
    calls_before = len(prover.calls)
    assert la.main(args, _prover=prover, _kernel=la.FakeKernel(), _free_fn=lambda: 12000, _lease=lambda: True) == 0
    assert len(prover.calls) - calls_before == 50 - done


def test_fake_mode(tmp_path: Path, capsys) -> None:
    assert la.main(["fake", "--out", str(tmp_path / "f")]) == 0
    assert '"fake": true' in capsys.readouterr().out


def test_known_good_with_the_real_tactic_order_and_line_spans() -> None:
    """norm_num first in the list must not hide decidability; errors are attributed to the right block by line."""
    kernel = la.FakeKernel()
    probs = [{"name": f"v{i}_nonorm_nodec" if i < 3 else f"v{i}_nodec" if i < 12 else f"v{i}",
              "signature": f"theorem v{i}{'_nonorm_nodec' if i < 3 else '_nodec' if i < 12 else ''} (x : ℕ)\n    (h : x = x) : x = x"}
             for i in range(14)]
    found = la.find_known_good(kernel, "import Mathlib\nopen Real\n", probs, log=lambda m: None)
    assert [f["good"] for f in found[:3]] == ["simp"] * 3  # norm_num and decide fail there; simp is next in the list
    assert [f["good"] for f in found[3:10]] == ["norm_num"] * 7 and not any(f["decidable"] for f in found[:10])
    assert len(found) == 11 and found[10]["name"] == "v12" and found[10]["decidable"]  # scan continued for a decidable one
    res = la.redteam(kernel, "import Mathlib\nopen Real\n", probs, log=lambda m: None)
    assert res["status"] == "PASS", res["failed_cases"]
    assert res["native_decide_cases"] == 1
