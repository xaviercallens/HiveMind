"""scripts/x3_after_baseline.sh with fakes: CPU, no GPU, no trainer. The G0'' check is the real scripts/jepax3_g0pp.py --check."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SH = ROOT / "scripts" / "x3_after_baseline.sh"
CHECKER = ROOT / "scripts" / "jepax3_g0pp.py"
sys.path.insert(0, str(ROOT / "scripts"))
_SPEC = importlib.util.spec_from_file_location("jepax3_g0pp", CHECKER)
g = importlib.util.module_from_spec(_SPEC)
sys.modules["jepax3_g0pp"] = g
_SPEC.loader.exec_module(g)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_receipt(path: Path, data: Path, tok: Path, verdict="G0_PP_PASS", s_pass=True, tamper=False) -> None:
    r = {"schema": g.SCHEMA, "verdict": verdict, "condition_s": {"pass": s_pass}, "views_sha256": sha(data / "views.jsonl"),
         "tokenizer_sha256": sha(tok), "baselines": {"tfidf_char_3_5": {"r1": 0.5}}}
    r["receipt_sha256"] = hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()
    if tamper:
        r["condition_s"]["pass"] = True
        r["verdict"] = "G0_PP_PASS"
    path.write_text(json.dumps(r))


BASELINE_OK = json.dumps({"schema": "hivemind.jepa_x.rescore.v1", "verdict": "BASELINE_RECORDED", "per_seed": [{"seed": s} for s in range(1, 6)]})


@pytest.fixture
def world(tmp_path):
    repo = tmp_path / "repo"
    (repo / "artifacts" / "experiments").mkdir(parents=True)
    base = tmp_path / "baseline"
    base.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    (data / "views.jsonl").write_text('{"a": 1}\n')
    tok = tmp_path / "tokenizer.json"
    tok.write_text("{}")
    trainer = tmp_path / "trainer.py"
    trainer.write_text("import sys, time, pathlib\npathlib.Path(sys.argv[0]).with_suffix('.args').write_text(' '.join(sys.argv[1:]))\n"
                       "time.sleep(float(__import__('os').environ.get('FAKE_SLEEP', '0')))\n"
                       "raise SystemExit(int(__import__('os').environ.get('FAKE_RC', '0')))\n")
    return dict(repo=repo, base=base, data=data, tok=tok, trainer=trainer, tmp=tmp_path)


def run(w, *extra, hard_stop="+30 seconds", env=None, dry=False):
    cmd = ["bash", str(SH), "--hard-stop", hard_stop, "--repo", str(w["repo"]), "--baseline-dir", str(w["base"]), "--data", str(w["data"]),
           "--tokenizer", str(w["tok"]), "--python", sys.executable, "--trainer", str(w["trainer"]), "--checker", str(CHECKER),
           "--out", str(w["tmp"] / "out"), "--pause-file", str(w["tmp"] / "PAUSE"), "--log", str(w["tmp"] / "log" / "run.log"),
           "--poll", "1", "--no-cuda-check", "--ollama-ps", "true", *extra]
    if dry:
        cmd.append("--dry-run")
    return subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **(env or {})}, timeout=60)


def launched(w) -> bool:
    return w["trainer"].with_suffix(".args").exists()


def test_refuses_when_pause_file_exists(world):
    (world["tmp"] / "PAUSE").write_text("")
    assert run(world).returncode == 10 and not launched(world)


def test_times_out_without_baseline_receipt(world):
    r = run(world, hard_stop="+2 seconds")
    assert r.returncode == 75 and not launched(world)


def test_baseline_present_but_no_g0pp_receipt_does_not_launch(world):
    (world["base"] / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json").write_text(BASELINE_OK)
    r = run(world)
    assert r.returncode == 11 and not launched(world)
    assert (world["repo"] / "artifacts" / "experiments" / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json").exists()  # copied for the trainer


def test_partial_baseline_json_is_not_a_receipt(world):
    (world["base"] / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json").write_text('{"half": ')
    assert run(world, hard_stop="+2 seconds").returncode == 75


@pytest.mark.parametrize("content", [
    json.dumps({"partial": True, "per_seed": [{"seed": 1}]}),            # what the X3-0 script writes after each seed
    json.dumps({"verdict": "NOT_RUN", "per_seed": [{"seed": 1}]}),       # final receipt of an incomplete baseline
    json.dumps({"verdict": "BASELINE_RECORDED", "partial": True}),
    "{}", "[]",
])
def test_incomplete_baseline_receipt_never_launches(world, content):
    """Regression (2026-12-22 08:55Z): a per-seed partial receipt was accepted and X3-2 was launched during X3-0."""
    (world["base"] / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json").write_text(content)
    make_receipt(world["repo"] / "artifacts" / "experiments" / "E_JEPAX3_GOODVIEWS_G0PP_2026-12-21.json", world["data"], world["tok"])
    r = run(world, hard_stop="+3 seconds")
    assert r.returncode == 75 and not launched(world)
    assert not (world["repo"] / "artifacts" / "experiments" / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json").exists()  # nothing partial is copied


def test_launches_once_the_partial_receipt_becomes_complete(world):
    f = world["base"] / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json"
    f.write_text(json.dumps({"partial": True, "per_seed": [{"seed": 1}]}))
    make_receipt(world["repo"] / "artifacts" / "experiments" / "E_JEPAX3_GOODVIEWS_G0PP_2026-12-21.json", world["data"], world["tok"])
    import threading
    threading.Timer(3.0, lambda: f.write_text(BASELINE_OK)).start()
    r = run(world)
    assert r.returncode == 0 and launched(world), r.stdout + r.stderr
    copied = world["repo"] / "artifacts" / "experiments" / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json"
    assert json.loads(copied.read_text())["verdict"] == "BASELINE_RECORDED"


@pytest.mark.parametrize("kw", [dict(verdict="NOT_RUN", s_pass=False), dict(tamper=True, verdict="NOT_RUN", s_pass=False)])
def test_failed_or_tampered_g0pp_receipt_does_not_launch(world, kw):
    (world["base"] / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json").write_text(BASELINE_OK)
    make_receipt(world["repo"] / "artifacts" / "experiments" / "E_JEPAX3_GOODVIEWS_G0PP_2026-12-21.json", world["data"], world["tok"], **kw)
    assert run(world).returncode == 11 and not launched(world)


def test_receipt_for_other_data_does_not_launch(world):
    (world["base"] / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json").write_text(BASELINE_OK)
    make_receipt(world["repo"] / "artifacts" / "experiments" / "E_JEPAX3_GOODVIEWS_G0PP_2026-12-21.json", world["data"], world["tok"])
    (world["data"] / "views.jsonl").write_text('{"a": 2}\n')
    assert run(world).returncode == 11 and not launched(world)


def test_passing_g0pp_launches_trainer_with_expected_arguments(world):
    (world["base"] / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json").write_text(BASELINE_OK)
    make_receipt(world["repo"] / "artifacts" / "experiments" / "E_JEPAX3_GOODVIEWS_G0PP_2026-12-21.json", world["data"], world["tok"])
    r = run(world, dry=True)
    assert r.returncode == 0 and not launched(world) and "DRY RUN" in r.stderr
    r = run(world)
    assert r.returncode == 0 and launched(world)
    args = world["trainer"].with_suffix(".args").read_text()
    assert f"--tokenizer {world['tok']}" in args and f"--data {world['data']}" in args and "--receipt" in args and "--smoke" not in args


def test_trainer_return_code_is_propagated_and_hard_stop_kills_it(world):
    (world["base"] / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json").write_text(BASELINE_OK)
    make_receipt(world["repo"] / "artifacts" / "experiments" / "E_JEPAX3_GOODVIEWS_G0PP_2026-12-21.json", world["data"], world["tok"])
    assert run(world, env={"FAKE_RC": "2"}).returncode == 2
    r = run(world, hard_stop="+4 seconds", env={"FAKE_SLEEP": "30"})
    assert r.returncode == 124


def test_check_mode_roundtrip(world, tmp_path):
    p = tmp_path / "r.json"
    make_receipt(p, world["data"], world["tok"])
    assert g.check_receipt(p, world["data"] / "views.jsonl", world["tok"])["pass"]
