#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Chain ``lean-rust-night``: the Lean then Rust parts of the Lean/Rust extension on the T4, in pre-registered order.

Owner (23 Dec 2026): "prévois Lean et après Rust pendant la nuit si la GPU est libre, sinon demain après-midi après les
vrais tests end-to-end junior Hermes". Pre-registration: ``docs/E_LEAN_RUST_EXTENSION_PREREGISTRATION.md`` §11.

Run from a FROZEN checkout of origin/main by ``verified_runs/lean_rust_night/launch.sh`` (which first waits for the
units ``gwaya-v3b-after-dpo``, ``junior-t4-measure`` and ``lean-nearmiss-build`` to be inactive and checks that PR #1264
is merged). Steps, in order (each resumable; a finished step is recognised by its receipt and skipped):

  1. lean_b     CPU: make sure ``lean_nearmiss_v1/assembled`` matches ``labels.jsonl`` (else re-run the builder's
                assemble); T4: ``dpo_lean_rust_run.py run --data lean_v1`` (3 seeds, held-out once, E1 reported only)
  2. lean_a     CPU: red-team suite (P-L2); T4: coverage pilot on miniF2F-valid (P-L3); T4: the 244 miniF2F-test run
  3. rust_seed  T4: ``rust_seed_generation.py`` on mbpp-rs (354 x 8 samples; owner go for P-B6 given 23 Dec)
  4. rust_label CPU: ``build_rust_nearmiss_v1.py --stage all`` (cargo-test labels, assembly)
  5. rust_b     T4: ``dpo_lean_rust_run.py run --data rust_v1``
  6. rust_a     T4: ``rust_a_verifier_run.py`` on humaneval-rs

Time windows (absolute UTC, never "today"):
  * tonight: until ``--night-end`` (default 2026-12-24T06:30:00+00:00); every step gets a hard stop 10 min earlier so
    models are unloaded and leases released by then;
  * tomorrow: opens when ``verified_runs/junior_e2e/DONE`` exists or at ``--day-open`` (2026-12-24T13:00:00+00:00),
    whichever comes first; closes at ``--day-end`` (default 2026-12-24T23:00:00+00:00).
  A step that is deferred (exit 75) at the end of a window resumes in the next one. A step that fails (any other exit) is
  recorded and the chain moves on to the steps that do not depend on it (rust_label needs rust_seed, rust_b needs
  rust_label); the owner decides about the failed one.

Before every T4 step: no Ollama model resident that this chain did not start (read-only ``/api/ps``; never evicted), the
shared lease ``gpu_lease.py`` free; the chain then holds it (holder ``lean-rust-night``, pid of the chain, TTL to the
step's hard stop) for the whole step and releases it after. The HiveMind T4 flock is taken by ``t4_gpu_lease.py run``
(Ollama steps) or by the DPO runner's own trainer wrapper (DPO steps). VRAM floor 4,300 MiB in every runner.
``$HOME/ops/PAUSE`` stops the chain between steps.

``--dry-run``: prints the windows, the gates and every command, runs nothing and makes no Ollama call.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

UTC = timezone.utc  # noqa: UP017 - py3.10
REPO = Path(__file__).resolve().parents[1]
D = Path("/mnt/disks/disk-socrateai-local-1")
DATA = D / "hivemind_lean4_jepa"
OUT = DATA / "lean_rust_night_20261223"
LEASE = D / "gpu_lease" / "gpu_lease.py"
JUNIOR_DONE = D / "agora_control" / "verified_runs" / "junior_e2e" / "DONE"
PY = "/home/callensxavier_gmail_com/venv/bin/python"
PY_TORCH = "/mnt/disks/disk-socrateai-local-1/offload_from_boot/autoevolve-venv/bin/python3.11"
HOLDER = "lean-rust-night"
EX_TEMPFAIL = 75
STOP_MARGIN = timedelta(minutes=10)
RETRY_S = 300

NIGHT_END = "2026-12-24T06:30:00+00:00"
DAY_OPEN = "2026-12-24T13:00:00+00:00"
DAY_END = "2026-12-24T23:00:00+00:00"

#: rough T4 / CPU estimates (prereg §0, §5; +25 % margins included there)
ESTIMATE_H = {"lean_b": 2.5, "lean_a": 0.5 + 0.25 + 4.5, "rust_seed": 2.0, "rust_label": 0.75, "rust_b": 2.4, "rust_a": 0.75}
STEPS = ("lean_b", "lean_a", "rust_seed", "rust_label", "rust_b", "rust_a")
DEPENDS = {"rust_label": "rust_seed", "rust_b": "rust_label"}


def parse_utc(s: str) -> datetime:
    if s.endswith("Z"):
        raise SystemExit(f"{s}: use +00:00, not Z (py3.10 fromisoformat)")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        raise SystemExit(f"{s}: needs an explicit +00:00 offset")
    return dt


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat()  # always +00:00, never Z


class Paths:
    def __init__(self, out: Path) -> None:
        self.out = Path(out)
        self.lean_nm = DATA / "lean_nearmiss_v1"
        self.lean_b = self.out / "lean_b"
        self.lean_a = self.out / "lean_a"
        self.seeds = DATA / "rust_seeds_v1"
        self.rust_nm = DATA / "rust_nearmiss_v1"
        self.rust_b = self.out / "rust_b"
        self.rust_a = self.out / "rust_a"
        self.state = self.out / "chain_state.json"
        self.log = self.out / "chain.log"


# ---------------------------------------------------------------- windows


class Windows:
    def __init__(self, night_end: datetime, day_open: datetime, day_end: datetime, junior_done: Path = JUNIOR_DONE,
                 now_fn: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.night_end, self.day_open, self.day_end, self.done, self.now = night_end, day_open, day_end, junior_done, now_fn

    def current(self) -> tuple[str, datetime | None]:
        """('night'|'day', hard stop) when a GPU window is open now; ('wait', None) before the day window; ('over', None)."""
        now = self.now()
        if now < self.night_end - STOP_MARGIN:
            return "night", self.night_end - STOP_MARGIN
        if now >= self.day_end - STOP_MARGIN:
            return "over", None
        if now >= self.day_open or self.done.exists():
            return "day", self.day_end - STOP_MARGIN
        return "wait", None


# ---------------------------------------------------------------- probes (read-only)


def ollama_resident() -> list[str] | None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=10) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except Exception:  # noqa: BLE001
        return None


def lease_status() -> dict[str, Any]:
    try:
        cp = subprocess.run([PY, str(LEASE), "status"], capture_output=True, text=True, timeout=30, check=False)
        return json.loads(cp.stdout)
    except Exception as exc:  # noqa: BLE001
        return {"free": False, "error": repr(exc)}


def lease_acquire(purpose: str, ttl: int) -> bool:
    cp = subprocess.run([PY, str(LEASE), "acquire", "--holder", HOLDER, "--purpose", purpose, "--ttl", str(ttl),
                         "--pid", str(os.getpid())], capture_output=True, text=True, timeout=60, check=False)
    return cp.returncode == 0


def lease_release() -> None:
    subprocess.run([PY, str(LEASE), "release", "--holder", HOLDER], capture_output=True, text=True, timeout=60, check=False)


# ---------------------------------------------------------------- steps


def _env(cuda: bool) -> dict[str, str]:
    home = Path.home()
    path = ":".join([str(home / ".cargo" / "bin"), str(home / ".elan" / "bin"), os.environ.get("PATH", "/usr/bin:/bin")])
    env = dict(os.environ, PYTHONPATH="src", HF_HUB_OFFLINE="1", PYTHONHASHSEED="0", PATH=path)  # user units lack cargo/elan
    if cuda:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _leased(need_mib: int, cmd: list[str]) -> list[str]:
    return [PY, "scripts/t4_gpu_lease.py", "run", "--need-mib", str(need_mib), "--wait-s", "600", "--", *cmd]


def _json(p: Path) -> dict[str, Any] | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def lean_assembled_current(p: Paths) -> bool:
    import hashlib

    m = _json(p.lean_nm / "assembled" / "manifest.json")
    lab = p.lean_nm / "labels.jsonl"
    return bool(m) and lab.is_file() and m.get("labels_sha256") == hashlib.sha256(lab.read_bytes()).hexdigest()


def substeps(step: str, p: Paths, hs: str) -> list[dict[str, Any]]:
    """The sub-commands of a step: (name, gpu?, done-check, command). Each is skipped once its done-check holds."""
    if step == "lean_b":
        return [
            {"name": "lean_b_assemble", "gpu": False, "done": lambda: lean_assembled_current(p),
             "cmd": [PY, "scripts/build_lean_nearmiss_v1.py", "--stage", "assemble", "--out", str(p.lean_nm)]},
            {"name": "lean_b_dpo", "gpu": True, "done": lambda: (p.lean_b / "lean4" / "final.json").is_file()
             and (p.lean_b / "lean4" / "e1_report.json").is_file(),
             "cmd": [PY_TORCH, "scripts/dpo_lean_rust_run.py", "run", "--data", "lean_v1", "--out-dir", str(p.lean_b),
                     "--hard-stop-utc", hs, "--wait-s", "600"]},
        ]
    if step == "lean_a":
        a = [PY, "scripts/lean_a_verifier_run.py"]
        return [
            {"name": "lean_a_redteam", "gpu": False, "done": lambda: (p.lean_a / "lean_a_redteam_receipt.json").is_file(),
             "require": lambda: None if (_json(p.lean_a / "lean_a_redteam_receipt.json") or {}).get("status") == "PASS"
             else "red-team suite (P-L2) did not PASS: Lean A not started (see lean_a_redteam_receipt.json)",
             "cmd": [*a, "redteam", "--out", str(p.lean_a)]},
            {"name": "lean_a_pilot", "gpu": True, "done": lambda: (p.lean_a / "lean_a_pilot_receipt.json").is_file(),
             "cmd": _leased(7500, [*a, "pilot", "--out", str(p.lean_a), "--go", "--hard-stop-utc", hs])},
            {"name": "lean_a_test", "gpu": True, "done": lambda: (p.lean_a / "lean_a_test_receipt.json").is_file(),
             "cmd": _leased(7500, [*a, "run", "--out", str(p.lean_a), "--go", "--hard-stop-utc", hs])},
        ]
    if step == "rust_seed":
        rc = p.seeds / "mbpp-rs.receipt.json"
        return [{"name": "rust_seed", "gpu": True, "done": lambda: (_json(rc) or {}).get("status") == "COMPLETE",
                 "cmd": _leased(6000, [PY, "scripts/rust_seed_generation.py", "--set", "mbpp-rs", "--go",
                                       "--hard-stop-utc", hs, "--receipt", str(rc)])}]
    if step == "rust_label":
        return [{"name": "rust_label", "gpu": False,
                 "done": lambda: (_json(p.rust_nm / "assembled" / "manifest.json") or {}).get("status") in ("PASS", "FAIL"),
                 "cmd": [PY, "scripts/build_rust_nearmiss_v1.py", "--stage", "all", "--out", str(p.rust_nm), "--seeds",
                         str(p.seeds), "--workers", "4", "--deadline", hs]}]
    if step == "rust_b":
        return [{"name": "rust_b_dpo", "gpu": True, "done": lambda: (p.rust_b / "rust" / "final.json").is_file()
                 and (p.rust_b / "rust" / "e1_report.json").is_file(),
                 "cmd": [PY_TORCH, "scripts/dpo_lean_rust_run.py", "run", "--data", "rust_v1", "--out-dir", str(p.rust_b),
                         "--hard-stop-utc", hs, "--wait-s", "600"]}]
    if step == "rust_a":
        rc = p.rust_a / "rust_a_receipt.json"
        return [{"name": "rust_a", "gpu": True, "done": rc.is_file,
                 "cmd": _leased(6000, [PY, "scripts/rust_a_verifier_run.py", "--go", "--hard-stop-utc", hs, "--receipt",
                                       str(rc), "--work", str(p.rust_a / "work")])}]
    raise ValueError(step)


# ---------------------------------------------------------------- chain


class Chain:
    def __init__(self, paths: Paths, windows: Windows, *, run: Callable[..., int] | None = None,
                 sleep: Callable[[float], None] = time.sleep, probes: dict[str, Callable[..., Any]] | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        self.p, self.w, self.sleep = paths, windows, sleep
        self.p.out.mkdir(parents=True, exist_ok=True)
        self.run_cmd = run or self._run
        pr = probes or {}
        self.resident = pr.get("resident", ollama_resident)
        self.lstatus = pr.get("lease_status", lease_status)
        self.lacquire = pr.get("lease_acquire", lease_acquire)
        self.lrelease = pr.get("lease_release", lease_release)
        self.pause = pr.get("pause", lambda: (Path.home() / "ops" / "PAUSE").exists())
        self.log = log or self._log
        self.state: dict[str, Any] = _json(self.p.state) or {"steps": {}}

    def _log(self, msg: str) -> None:
        line = f"{iso(datetime.now(UTC))} {msg}"
        print(line, flush=True)
        with self.p.log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _save(self) -> None:
        tmp = self.p.state.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.p.state)

    def _run(self, cmd: list[str], *, gpu: bool, name: str) -> int:
        logf = self.p.out / f"{name}.log"
        with logf.open("a", encoding="utf-8") as f:
            f.write(f"\n=== {iso(datetime.now(UTC))} {' '.join(cmd)}\n")
            f.flush()
            return subprocess.run(cmd, cwd=REPO, env=_env(gpu), stdout=f, stderr=subprocess.STDOUT, check=False).returncode

    def mark(self, step: str, status: str, detail: str = "") -> None:
        self.state["steps"][step] = {"status": status, "detail": detail, "at": iso(datetime.now(UTC))}
        self._save()
        self.log(f"{step}: {status} {detail}")

    def wait_window(self) -> tuple[str, datetime] | None:
        last = ""
        while True:
            if self.pause():
                self.log("PAUSE file present: chain stops (resumable)")
                return None
            kind, hs = self.w.current()
            if kind in ("night", "day"):
                return kind, hs
            if kind == "over":
                return None
            if last != kind:
                self.log("night window over; waiting for the junior end-to-end tests (DONE marker) or 13:00 UTC")
                last = kind
            self.sleep(120)

    def gpu_ready(self) -> str | None:
        """None when a T4 step may start now, else why not."""
        res = self.resident()
        if res is None:
            return "Ollama /api/ps unreadable"
        if res:
            return f"Ollama model(s) resident that this chain did not load: {res} (never evicted)"
        st = self.lstatus()
        if not st.get("free", False) and st.get("holder") != HOLDER:
            return f"shared GPU lease held by {st.get('holder')}"
        return None

    def run_sub(self, sub: dict[str, Any], hs: datetime) -> int:
        if not sub["gpu"]:
            return self.run_cmd(sub["cmd"], gpu=False, name=sub["name"])
        ttl = int((hs - datetime.now(UTC)).total_seconds()) + 900
        if not self.lacquire(f"{sub['name']} (Lean/Rust extension, PR #1264)", max(ttl, 600)):
            return EX_TEMPFAIL
        try:
            return self.run_cmd(sub["cmd"], gpu=True, name=sub["name"])
        finally:
            self.lrelease()

    def run(self, steps: Sequence[str] = STEPS) -> int:
        for step in steps:
            prev = self.state["steps"].get(step, {}).get("status")
            if prev in ("DONE", "FAILED", "SKIPPED"):
                self.log(f"{step}: already {prev}")
                continue
            dep = DEPENDS.get(step)
            if dep and self.state["steps"].get(dep, {}).get("status") != "DONE":
                self.mark(step, "SKIPPED", f"needs {dep} DONE (is {self.state['steps'].get(dep, {}).get('status')})")
                continue
            if step == "rust_b" and (_json(self.p.rust_nm / "assembled" / "manifest.json") or {}).get("status") != "PASS":
                self.mark(step, "SKIPPED", "Rust B builder status is not PASS (owner decides)")
                continue
            failed = None
            for sub in substeps(step, self.p, "<hs>"):
                while not sub["done"]():
                    win = self.wait_window()
                    if win is None:
                        self.mark(step, "PENDING", f"no window left at {sub['name']}")
                        return EX_TEMPFAIL
                    kind, hs = win
                    sub = next(s for s in substeps(step, self.p, iso(hs)) if s["name"] == sub["name"])
                    if sub["gpu"]:
                        why = self.gpu_ready()
                        if why:
                            self.log(f"{sub['name']}: waiting ({why})")
                            self.sleep(RETRY_S)
                            continue
                    self.log(f"{sub['name']}: start in the {kind} window, hard stop {iso(hs)}")
                    rc = self.run_sub(sub, hs)
                    self.log(f"{sub['name']}: exit {rc}")
                    if rc == 0 and sub["done"]():
                        break
                    if rc in (0, EX_TEMPFAIL):
                        if rc == 0:  # exit 0 without the done-receipt: treat as deferred, never loop fast
                            self.log(f"{sub['name']}: exit 0 but its receipt is absent; retrying later")
                        self.sleep(RETRY_S)
                        continue
                    failed = f"{sub['name']} exit {rc} (see {self.p.out / (sub['name'] + '.log')})"
                    break
                if failed:
                    break
                req = sub.get("require")
                why = req() if req else None
                if why:
                    failed = why
                    break
            if failed:
                self.mark(step, "FAILED", failed)
            else:
                self.mark(step, "DONE")
        self.log("chain finished: " + json.dumps({k: v["status"] for k, v in self.state["steps"].items()}))
        if list(steps) == list(STEPS):
            (self.p.out / "CHAIN_FINISHED").write_text(iso(datetime.now(UTC)) + "\n", encoding="utf-8")
        return 0


def dry_run(p: Paths, w: Windows) -> int:
    kind, hs = w.current()
    hs_s = iso(hs) if hs else "<window hard stop>"
    print(json.dumps({"now": iso(datetime.now(UTC)), "window_now": kind, "hard_stop_now": hs_s,
                      "night_end": iso(w.night_end), "day_open": iso(w.day_open), "day_end": iso(w.day_end),
                      "junior_done_marker": str(w.done), "junior_done_present": w.done.exists(), "out": str(p.out),
                      "estimates_h": ESTIMATE_H}, indent=1))
    for step in STEPS:
        for sub in substeps(step, p, hs_s):
            print(f"[{step}] {sub['name']} gpu={sub['gpu']} done={sub['done']()}\n    {' '.join(sub['cmd'])}")
    print("dry run: nothing executed, no Ollama call, no lease taken")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--night-end", default=NIGHT_END)
    ap.add_argument("--day-open", default=DAY_OPEN)
    ap.add_argument("--day-end", default=DAY_END)
    ap.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if str(Path(a.out).resolve()).startswith("/opt/hivemind/t4"):
        raise SystemExit("refused: output under /opt/hivemind/t4")
    w = Windows(parse_utc(a.night_end), parse_utc(a.day_open), parse_utc(a.day_end))
    p = Paths(a.out)
    if a.dry_run:
        return dry_run(p, w)
    return Chain(p, w).run(a.steps)


if __name__ == "__main__":
    raise SystemExit(main())
