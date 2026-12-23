"""CPU tests for ``scripts/rust_humaneval_harness.py`` and the dry-run of ``scripts/rust_seed_generation.py``."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rust_humaneval_harness as h
import rust_seed_generation as g

TESTS = """}

fn main() {
    let candidate = below_zero;
    assert_eq!(candidate(Vec::<isize>::new()), false);
    assert_eq!(candidate(vec![1, 2, -3, 1, 2, -3]),
               false);
    // a comment; with a semicolon
    assert_eq!(candidate(vec![String::from("a;b"), String::from("}")]), true);
    assert_eq!(candidate(vec!['a', ';', '\\'']), true);
}
"""
PROMPT = "/// doc\nfn below_zero(operations: Vec<isize>) -> bool {\n"


def test_split_statements_string_and_bracket_aware():
    p = h.parse_tests(TESTS)
    assert p["entry"] == "below_zero"
    assert p["lets"] == ["let candidate = below_zero;"]
    assert len(p["asserts"]) == 4 and not p["other"]
    assert p["asserts"][1].endswith("false);") and "\n" in p["asserts"][1]
    assert 'String::from("a;b")' in p["asserts"][2]
    assert "'\\''" in p["asserts"][3]


def test_programs():
    task = {"prompt": PROMPT, "visible_main": "fn main() {\n    let candidate = below_zero;\n    assert!(true);\n}\n",
            "hidden_main_tests": TESTS}
    vis = h.visible_program(task, h.TODO_BODY)
    hid = h.hidden_program(task, h.TODO_BODY)
    assert vis.startswith(PROMPT + "    todo!()\n}\n\nfn main()")
    assert hid == PROMPT + "    todo!()\n" + TESTS


def test_real_split_counts():
    pq = sorted(h.MULTIPL_E.glob("*/humaneval-rs/test-*.parquet"))
    if not pq:
        pytest.skip("MultiPL-E not in the local HF cache")
    import pandas as pd

    sp = h.build_split(pd.read_parquet(pq[0]))
    assert len(sp["tasks"]) == 155
    assert sp["excluded"] == [{"name": "HumanEval_34_unique", "asserts": 1}]
    assert sum(len(t["hidden_asserts"]) for t in sp["tasks"]) == 936
    sp2 = h.build_split(pd.read_parquet(pq[0]))
    assert [t["name"] for t in sp2["tasks"]] == [t["name"] for t in sp["tasks"]]  # frozen order
    assert all("candidate" not in t["visible_test_display"] for t in sp["tasks"])


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not installed")
def test_cargo_todo_control_and_correct_body(tmp_path):
    task = {"name": "t", "prompt": PROMPT,
            "visible_main": "fn main() {\n    let candidate = below_zero;\n    assert_eq!(candidate(vec![1, -2]), true);\n}\n",
            "hidden_main_tests": "}\n\nfn main() {\n    let candidate = below_zero;\n"
                                 "    assert_eq!(candidate(vec![1, -2]), true);\n    assert_eq!(candidate(vec![1]), false);\n}\n"}
    r = h.cargo_check(task, h.TODO_BODY, tmp_path)
    assert r["compile_ok"] and not r["visible_pass"] and not r["hidden_pass"]
    good = "    let mut b = 0;\n    for o in operations { b += o; if b < 0 { return true; } }\n    false\n"
    r = h.cargo_check(task, good, tmp_path)
    assert r["compile_ok"] and r["visible_pass"] and r["hidden_pass"]
    r = h.cargo_check(task, "    true\n", tmp_path)  # passes the visible assert only: a false-VERIFIED shape
    assert r["compile_ok"] and r["visible_pass"] and not r["hidden_pass"]
    r = h.cargo_check(task, "    1\n", tmp_path)
    assert not r["compile_ok"]


def _no_network(*a, **k):
    raise AssertionError("a test reached the network")


def test_seed_dry_run_and_refusals(tmp_path, monkeypatch):
    monkeypatch.setattr(g.urllib.request, "urlopen", _no_network)
    src = (ROOT / "scripts" / "rust_seed_generation.py").read_text()
    assert "import torch" not in src
    if sorted(g.MULTIPL_E.glob("*/mbpp-rs/test-*.parquet")):
        out = tmp_path / "plan.json"
        assert g.main(["--dry-run", "--plan-out", str(out)]) == 0
        assert '"calls": 2832' in out.read_text()
    with pytest.raises(SystemExit, match="--go"):
        g.main([])
    ok = ["--go", "--hard-stop-utc", "2099-01-01T00:00:00+00:00"]
    with pytest.raises(SystemExit, match="hard-stop"):
        g.main(["--go", "--hard-stop-utc", "2099-01-01T00:00:00Z", "--receipt", str(tmp_path / "r.json")])
    with pytest.raises(SystemExit, match="past"):
        g.main(["--go", "--hard-stop-utc", "2000-01-01T00:00:00+00:00", "--receipt", str(tmp_path / "r.json")])
    (tmp_path / "exists.json").write_text("{}")
    with pytest.raises(SystemExit, match="exists"):
        g.main([*ok, "--receipt", str(tmp_path / "exists.json")])
    # the real lease lock, whoever holds it, must not count unless an ancestor holds it
    with pytest.raises(SystemExit, match="lease"):
        g.main([*ok, "--receipt", str(tmp_path / "new0.json")])
    lock = tmp_path / "lock"
    lock.write_text("")
    monkeypatch.setattr(g, "LEASE_LOCK", lock)
    with pytest.raises(SystemExit, match="lease"):  # free lock
        g.main([*ok, "--receipt", str(tmp_path / "new1.json")])
    holder = subprocess.Popen([sys.executable, "-c", (  # held by an unrelated process: still refused
        "import fcntl,sys,time; f=open(sys.argv[1],'a'); fcntl.flock(f, fcntl.LOCK_EX); print('held', flush=True); "
        "time.sleep(30)"), str(lock)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        assert not g.lease_held_by_ancestor()
        with pytest.raises(SystemExit, match="lease"):
            g.main([*ok, "--receipt", str(tmp_path / "new2.json")])
    finally:
        holder.kill()
        holder.wait()
    import fcntl

    with open(lock, "a") as f:  # held by this process (as the lease wrapper would, as our ancestor): accepted
        fcntl.flock(f, fcntl.LOCK_EX)
        assert g.lease_held_by_ancestor()
