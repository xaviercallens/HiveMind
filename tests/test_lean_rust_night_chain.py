# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for the lean-rust-night chain: no subprocess, no Ollama, no lease, no GPU (all injected)."""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import lean_rust_night_chain as ch

UTC = timezone.utc  # noqa: UP017


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access in a CPU test")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(ch.subprocess, "run", boom)


class Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def now(self) -> datetime:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += timedelta(seconds=s)


def _windows(clock: Clock, done: Path) -> ch.Windows:
    return ch.Windows(ch.parse_utc(ch.NIGHT_END), ch.parse_utc(ch.DAY_OPEN), ch.parse_utc(ch.DAY_END), done, clock.now)


def test_windows_absolute_times(tmp_path: Path) -> None:
    done = tmp_path / "DONE"
    c = Clock(datetime(2026, 12, 23, 19, 0, tzinfo=UTC))
    w = _windows(c, done)
    kind, hs = w.current()
    assert kind == "night" and ch.iso(hs) == "2026-12-24T06:20:00+00:00"
    c.t = datetime(2026, 12, 24, 6, 25, tzinfo=UTC)
    assert w.current() == ("wait", None)
    done.write_text("")
    assert w.current()[0] == "day"  # the junior marker opens the day window before 13:00
    done.unlink()
    c.t = datetime(2026, 12, 24, 13, 0, tzinfo=UTC)
    assert w.current() == ("day", datetime(2026, 12, 24, 22, 50, tzinfo=UTC))
    c.t = datetime(2026, 12, 24, 22, 55, tzinfo=UTC)
    assert w.current() == ("over", None)
    with pytest.raises(SystemExit):
        ch.parse_utc("2026-12-24T06:30:00Z")


def _fake_world(tmp_path: Path, clock: Clock, *, outcomes: dict[str, list[int]], resident=None, lease_free=True):
    """A run() that creates each sub-step's receipt on exit 0 and records the calls."""
    paths = ch.Paths(tmp_path / "out")
    for attr in ("lean_nm", "seeds", "rust_nm"):
        setattr(paths, attr, tmp_path / attr)
    calls: list[tuple[str, str]] = []
    leases: list[str] = []

    def write(p: Path, doc: dict) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc))

    def make_done(name: str) -> None:
        if name == "lean_b_assemble":
            (paths.lean_nm).mkdir(parents=True, exist_ok=True)
            (paths.lean_nm / "labels.jsonl").write_text("x\n")
            import hashlib

            write(paths.lean_nm / "assembled" / "manifest.json", {"labels_sha256": hashlib.sha256(b"x\n").hexdigest()})
        elif name == "lean_b_dpo":
            write(paths.lean_b / "lean4" / "final.json", {})
            write(paths.lean_b / "lean4" / "e1_report.json", {})
        elif name == "lean_a_redteam":
            write(paths.lean_a / "lean_a_redteam_receipt.json", {"status": "PASS"})
        elif name == "lean_a_pilot":
            write(paths.lean_a / "lean_a_pilot_receipt.json", {})
        elif name == "lean_a_test":
            write(paths.lean_a / "lean_a_test_receipt.json", {})
        elif name == "rust_seed":
            write(paths.seeds / "mbpp-rs.receipt.json", {"status": "COMPLETE"})
        elif name == "rust_label":
            write(paths.rust_nm / "assembled" / "manifest.json", {"status": "PASS"})
        elif name == "rust_b_dpo":
            write(paths.rust_b / "rust" / "final.json", {})
            write(paths.rust_b / "rust" / "e1_report.json", {})
        elif name == "rust_a":
            write(paths.rust_a / "rust_a_receipt.json", {})

    def run(cmd, *, gpu, name):
        calls.append((name, ch.iso(clock.now())))
        assert ch.iso(clock.now()) < "2026-12-24T06:20:00+00:00" or ch.iso(clock.now()) >= "2026-12-24T13:00:00+00:00"
        hs = cmd[cmd.index("--hard-stop-utc") + 1] if "--hard-stop-utc" in cmd else None
        assert hs is None or hs.endswith("+00:00")
        rc = outcomes.get(name, [0]).pop(0) if outcomes.get(name) else 0
        clock.sleep(ch.ESTIMATE_H.get(name.split("_dpo")[0], 0.5) * 600)
        if rc == 0:
            make_done(name)
        if rc == 75 and hs:  # the runner worked until its own hard stop, then deferred
            clock.t = max(clock.t, ch.parse_utc(hs))
        return rc

    probes = {"resident": lambda: list(resident or []), "lease_status": lambda: {"free": lease_free, "holder": "other"},
              "lease_acquire": lambda purpose, ttl: leases.append(purpose) or True, "lease_release": lambda: None,
              "pause": lambda: False}
    chain = ch.Chain(paths, _windows(clock, tmp_path / "DONE"), run=run, sleep=clock.sleep, probes=probes,
                     log=lambda m: None)
    return chain, calls, leases, paths


def test_order_and_completion(tmp_path: Path) -> None:
    clock = Clock(datetime(2026, 12, 23, 19, 0, tzinfo=UTC))
    chain, calls, leases, paths = _fake_world(tmp_path, clock, outcomes={})
    assert chain.run() == 0
    assert [c[0] for c in calls] == ["lean_b_assemble", "lean_b_dpo", "lean_a_redteam", "lean_a_pilot", "lean_a_test",
                                     "rust_seed", "rust_label", "rust_b_dpo", "rust_a"]
    assert len(leases) == 6  # every T4 sub-step under the shared lease; CPU ones not
    st = json.loads(paths.state.read_text())["steps"]
    assert all(v["status"] == "DONE" for v in st.values())
    assert (paths.out / "CHAIN_FINISHED").is_file()
    calls.clear()
    assert chain.run() == 0 and calls == []  # idempotent


def test_deferred_at_night_end_resumes_after_junior(tmp_path: Path) -> None:
    clock = Clock(datetime(2026, 12, 24, 5, 0, tzinfo=UTC))
    # rust_seed hits the night hard stop once (75), then finishes in the day window
    chain, calls, _, _ = _fake_world(tmp_path, clock, outcomes={"lean_b_dpo": [0], "rust_seed": [75, 0]})
    assert chain.run() == 0
    seeds = [t for n, t in calls if n == "rust_seed"]
    assert len(seeds) == 2 and seeds[1] >= "2026-12-24T13:00:00+00:00"


def test_failure_skips_dependants_only(tmp_path: Path) -> None:
    clock = Clock(datetime(2026, 12, 23, 19, 0, tzinfo=UTC))
    chain, calls, _, paths = _fake_world(tmp_path, clock, outcomes={"rust_seed": [2], "lean_b_dpo": [2]})
    assert chain.run() == 0
    st = {k: v["status"] for k, v in json.loads(paths.state.read_text())["steps"].items()}
    assert st == {"lean_b": "FAILED", "lean_a": "DONE", "rust_seed": "FAILED", "rust_label": "SKIPPED",
                  "rust_b": "SKIPPED", "rust_a": "DONE"}


def test_redteam_fail_blocks_lean_a_gpu(tmp_path: Path) -> None:
    clock = Clock(datetime(2026, 12, 23, 19, 0, tzinfo=UTC))
    chain, calls, _, paths = _fake_world(tmp_path, clock, outcomes={})
    paths.lean_a.mkdir(parents=True)
    (paths.lean_a / "lean_a_redteam_receipt.json").write_text(json.dumps({"status": "FAIL"}))
    assert chain.run(["lean_a"]) == 0
    assert calls == [] and json.loads(paths.state.read_text())["steps"]["lean_a"]["status"] == "FAILED"


def test_waits_for_foreign_model_and_never_runs_over_it(tmp_path: Path) -> None:
    clock = Clock(datetime(2026, 12, 24, 5, 30, tzinfo=UTC))
    chain, calls, _, _ = _fake_world(tmp_path, clock, outcomes={}, resident=["qwen3:14b"])
    assert chain.run(["rust_a"]) == 75  # the model stays resident through both windows: nothing runs, PENDING
    assert calls == []


def test_dry_run_prints_without_running(tmp_path: Path, capsys) -> None:
    assert ch.main(["--dry-run", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "dry run: nothing executed" in out and "rust_seed_generation.py" in out and "Z\"" not in out


def test_step_env_has_toolchains_and_no_gpu_for_cpu_steps() -> None:
    env = ch._env(False)
    assert ".cargo/bin" in env["PATH"] and ".elan/bin" in env["PATH"] and env["CUDA_VISIBLE_DEVICES"] == ""
    assert "CUDA_VISIBLE_DEVICES" not in ch._env(True) and ch._env(True)["HF_HUB_OFFLINE"] == "1"
