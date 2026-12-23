#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Rust part-A GWAYA verifier run on MultiPL-E ``humaneval-rs`` (pre-registration §3.1 Rust, §3.2, §3.3, §3.5, §3.6).

One configuration: ``qwen2.5-coder:7b-instruct`` on local Ollama, E16 loop (k = 3: index 0 greedy, indices 1-2 sampled;
then up to 3 repairs from the last failing attempt), on the 155 tasks of the frozen split
``artifacts/experiments/E_LEAN_RUST_RUST_A_SPLIT_2026-12-23.json`` (sha256 pinned below), in its frozen order.

- **VERIFIED**: the candidate compiles with ``rustc`` (edition 2021, ``-O``, 10 s compile limit) and the *visible*
  program (``let candidate = <entry>;`` + the first assert) exits 0 within 10 s.
- **Hidden verdict**: the full MultiPL-E ``main`` (every assert), built and run in a separate process and a separate
  directory. It is computed only for VERIFIED candidates and never shown to the model.
- **False-VERIFIED** = VERIFIED and hidden fails. Decision (§3.6): VERIFIED < 40 -> INCONCLUSIVE;
  ``1000 * false <= 200 * VERIFIED`` -> MET, else NOT_MET; a run stopped before every task was measured is ABORTED.

How a model reply becomes a program (deterministic rule):
1. code = the first fenced block tagged ``rust``/``rs``, else the first fenced block, else the whole reply;
2. if code defines ``fn <entry>(`` ("full" mode): any ``fn main() { ... }`` in it is removed, every ``use`` line of the
   MultiPL-E prompt that the code does not already contain verbatim is prepended, and the program is
   code + the visible ``main`` (or + the MultiPL-E tests without their leading ``}``);
3. otherwise ("body" mode): the code is the function body: ``prompt + code + "}"`` + main, exactly as
   ``rust_humaneval_harness.visible_program`` / ``hidden_program``.

Modes:
- ``--fake``: CPU wiring check with an in-process fake client and fake compiler. Not evidence. No GPU, no network.
- real: ``--go`` + ``--hard-stop-utc`` (ISO ``+00:00``) + a new ``--receipt``; must run under ``scripts/t4_gpu_lease.py``
  (the lease lock held by an ancestor), e.g.::

    python scripts/t4_gpu_lease.py run --need-mib 6000 --wait-s 0 -- \
      python scripts/rust_a_verifier_run.py --go --hard-stop-utc 2026-12-24T06:15:00+00:00 \
      --receipt /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/rust_a_v1/rust_a_receipt.json

Exit codes: 0 receipt written (any verdict) or already present; 75 deferred (hard stop, VRAM floor, foreign model,
preflight), resumable from the checkpoint; 2 refused. ``--seal-aborted`` writes an ABORTED receipt from the checkpoint
(owner decision only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UTC = timezone.utc  # noqa: UP017 - py3.10

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import rust_humaneval_harness as harness

SPLIT_FILE = REPO_ROOT / "artifacts" / "experiments" / "E_LEAN_RUST_RUST_A_SPLIT_2026-12-23.json"
SPLIT_SHA256 = "642fc30d19e183ac6aa7912528441afca06b73d216181c9660625d05dc0adbf8"
TODO_CONTROL = REPO_ROOT / "artifacts" / "experiments" / "E_LEAN_RUST_RUST_A_TODO_CONTROL_2026-12-23.json"
REF_CONTROL = REPO_ROOT / "artifacts" / "experiments" / "E_LEAN_RUST_RUST_A_REFERENCE_CONTROL_2026-12-23.json"
DEFAULT_WORK = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/rust_a_v1/work")
PROTECTED = "/opt/hivemind/t4"
SCHEMA = "hivemind.lean_rust_extension.rust_a_receipt/1"
CKPT_SCHEMA = "hivemind.lean_rust_extension.rust_a_checkpoint/1"

MODEL = "qwen2.5-coder:7b-instruct"
K, REPAIRS = 3, 3
NUM_CTX, NUM_PREDICT, KEEP_ALIVE = 4096, 512, "5m"
SAMPLE_T, SAMPLE_TOP_P = 0.7, 0.95  # gwaya_lite.SAMPLE_T / SAMPLE_TOP_P (checked in the tests)
COMPILE_TIMEOUT_S, RUN_TIMEOUT_S = 10.0, 10.0
FLOOR_VERIFIED = 40
GUARD_NUM, GUARD_DEN = 200, 1000  # 1000 * false <= 200 * verified
MIN_FREE_MIB = 4300
DEFAULT_NEED_MIB = 6000
EX_TEMPFAIL = 75
MIN_REFERENCES = 10

SYSTEM = ("You are an expert Rust programmer. Complete the Rust function. Reply with exactly one ```rust code block "
          "containing the complete function.")


class Refused(Exception):
    """Exit 2."""


class Deferred(Exception):
    """Exit 75: stop now, resumable from the checkpoint."""


# ---------------------------------------------------------------- split, prompts, code extraction
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_split(path: Path = SPLIT_FILE, want_sha: str = SPLIT_SHA256) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    got = sha256_bytes(raw)
    if got != want_sha:
        raise Refused(f"split {path} sha256 {got[:16]}... != pinned {want_sha[:16]}...: not the frozen split")
    doc = json.loads(raw)
    if doc.get("tasks") != len(doc.get("items", [])):
        raise Refused("split file task count does not match its items")
    return doc


def seed_of(prompt: str, idx: int) -> int:
    """gwaya_lite._seed (same formula; checked in the tests)."""
    return int(hashlib.sha256(f"{prompt}|{idx}".encode()).hexdigest()[:8], 16) % (2 ** 31)


def user_text(task: dict[str, Any]) -> str:
    return task["prompt"] + "\nYour code should pass this test:\n" + task["visible_test_display"]


def build_messages(task: dict[str, Any]) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(task)}]


def repair_messages(messages: Sequence[dict[str, str]], code: str, feedback: str) -> list[dict[str, str]]:
    """gwaya_lite.repair_messages with Rust fences. ``feedback`` comes from the visible check only."""
    prev = f"```rust\n{code}\n```" if code.strip() else "(no ```rust code block was found in your previous reply)"
    user = (messages[1]["content"] + "\n\nYour previous attempt:\n" + prev + "\n\nVerification feedback: " + feedback +
            "\n\nFix the solution. Reply with exactly one ```rust code block containing the complete corrected solution.")
    return [dict(messages[0]), {"role": "user", "content": user}]


_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)


def extract_rust(text: str) -> str:
    blocks = _FENCE_RE.findall(text or "")
    for tag, body in blocks:
        if tag.lower() in ("rust", "rs"):
            return body
    if blocks:
        return blocks[0][1]
    return text or ""


def _remove_fn_main(code: str) -> str:
    m = re.search(r"(^|\n)[ \t]*(pub\s+)?fn\s+main\s*\(\s*\)\s*\{", code)
    if not m:
        return code
    i, depth = m.end(), 1
    while i < len(code) and depth:
        depth += {"{": 1, "}": -1}.get(code[i], 0)
        i += 1
    return code[: m.start()] + code[i:]


def candidate_programs(task: dict[str, Any], code: str) -> tuple[str, str, str]:
    """(mode, visible source, hidden source) by the module docstring's rule."""
    entry = task["entry"]
    if re.search(r"\bfn\s+" + re.escape(entry) + r"\s*(<[^>]*>)?\s*\(", code):
        body = _remove_fn_main(code).rstrip() + "\n"
        uses = [ln for ln in task["prompt"].splitlines() if ln.strip().startswith("use ") and ln.strip() not in body]
        full = ("\n".join(uses) + "\n" if uses else "") + body
        tests = task["hidden_main_tests"]
        tail = tests[tests.index("}") + 1:] if tests.lstrip().startswith("}") else tests
        return "full", full + "\n" + task["visible_main"], full + tail
    return "body", harness.visible_program(task, code), harness.hidden_program(task, code)


def assert_lines(src: str, task: dict[str, Any]) -> dict[int, int]:
    """1-based source line -> assert index (0 = visible assert, 1.. = hidden asserts) inside ``fn main``."""
    asserts = [task["visible_assert"], *task["hidden_asserts"]]
    lines = src.split("\n")
    start = next((i for i, ln in enumerate(lines) if re.match(r"\s*fn\s+main\s*\(", ln)), 0)
    out: dict[int, int] = {}
    used: set[int] = set()
    for i in range(start, len(lines)):
        s = lines[i].strip()
        for j, a in enumerate(asserts):
            if j not in used and s == a.strip():
                out[i + 1] = j
                used.add(j)
                break
    return out


_PANIC_LOC_RE = re.compile(r"\.rs:(\d+):\d+")


# ---------------------------------------------------------------- compiler
class RustcChecker:
    """rustc (edition 2021, -O) + run, each source in its own fresh directory under ``work``."""

    def __init__(self, work: Path) -> None:
        guard_path(work)
        self.work = Path(work)

    def _build_run(self, src: str, tag: str) -> dict[str, Any]:
        self.work.mkdir(parents=True, exist_ok=True)
        d = Path(tempfile.mkdtemp(prefix=f"{tag}_", dir=self.work))
        try:
            (d / "main.rs").write_text(src, encoding="utf-8")
            try:
                cp = subprocess.run(["rustc", "--edition", "2021", "-O", "-o", str(d / "prog"), str(d / "main.rs")],
                                    capture_output=True, text=True, timeout=COMPILE_TIMEOUT_S, check=False, cwd=d)
            except subprocess.TimeoutExpired:
                return {"compile_ok": False, "pass": False, "feedback": "compilation timed out (10 s)"}
            if cp.returncode != 0:
                errs = [b for b in cp.stderr.split("\n\n") if b.lstrip().startswith("error")]
                return {"compile_ok": False, "pass": False,
                        "feedback": ("compilation failed:\n" + "\n\n".join(errs[:3] or [cp.stderr]))[:1500]}
            try:
                r = subprocess.run([str(d / "prog")], capture_output=True, text=True, timeout=RUN_TIMEOUT_S, check=False, cwd=d)
            except subprocess.TimeoutExpired:
                return {"compile_ok": True, "pass": False, "feedback": "the test run timed out (10 s)", "stderr": "timeout"}
            ok = r.returncode == 0
            return {"compile_ok": True, "pass": ok, "stderr": r.stderr[-800:],
                    "feedback": "" if ok else ("the test failed:\n" + r.stderr.strip()[-800:])}
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def visible(self, task: dict[str, Any], code: str) -> dict[str, Any]:
        mode, vsrc, _ = candidate_programs(task, code)
        return {**self._build_run(vsrc, "vis"), "mode": mode}

    def hidden(self, task: dict[str, Any], code: str) -> dict[str, Any]:
        _, _, hsrc = candidate_programs(task, code)
        r = self._build_run(hsrc, "hid")
        failed = None
        if r["compile_ok"] and not r["pass"]:
            m = _PANIC_LOC_RE.search(r.get("stderr", ""))
            if m:
                failed = assert_lines(hsrc, task).get(int(m.group(1)))
        return {"hidden_pass": r["pass"], "hidden_compile_ok": r["compile_ok"], "failed_assert_index": failed,
                "hidden_stderr_head": (r.get("stderr") or r.get("feedback") or "").strip()[:200]}


def child_cpu_s() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


# ---------------------------------------------------------------- loop
def attempt(client: Any, checker: Any, task: dict[str, Any], messages: list[dict[str, str]], idx: int, sample: bool) -> dict[str, Any]:
    opts: dict[str, Any] = {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "seed": seed_of(user_text(task), idx),
                            "temperature": SAMPLE_T if sample else 0.0}
    if sample:
        opts["top_p"] = SAMPLE_TOP_P
    res = client.chat(MODEL, messages, opts, KEEP_ALIVE)
    code = extract_rust(res["text"])
    c0 = child_cpu_s()
    v = checker.visible(task, code) if code.strip() else {"compile_ok": False, "pass": False, "mode": "empty",
                                                          "feedback": "no code was found in the reply"}
    return {"code": code, "visible": bool(v["pass"]), "compile_ok": bool(v["compile_ok"]), "mode": v.get("mode"),
            "feedback": v.get("feedback", ""), "idx": idx,
            "gpu_s": max(0, int(res.get("total_duration", 0)) - int(res.get("load_duration", 0))) / 1e9,
            "cpu_s": child_cpu_s() - c0}


def e16_loop(client: Any, checker: Any, task: dict[str, Any], guard: Callable[[], None]) -> dict[str, Any]:
    """Same structure as run_gwh12_verifier_confirmation.loop (wrapper off): k initial, then repairs from the last failure."""
    calls, gpu_s, cpu_s = 0, 0.0, 0.0
    messages = build_messages(task)
    greedy = None

    def step(msgs: list[dict[str, str]], idx: int, sample: bool) -> dict[str, Any]:
        nonlocal calls, gpu_s, cpu_s
        guard()
        a = attempt(client, checker, task, msgs, idx, sample)
        calls, gpu_s, cpu_s = calls + 1, gpu_s + a["gpu_s"], cpu_s + a["cpu_s"]
        return a

    def done(a: dict[str, Any] | None) -> dict[str, Any]:
        return {"accepted": a is not None, "calls": calls, "gpu_s": round(gpu_s, 3), "cpu_s": round(cpu_s, 3),
                "code": a["code"] if a else None, "accepted_idx": a["idx"] if a else None, "mode": a["mode"] if a else None}

    for idx in range(K):
        a = step(messages, idx, idx > 0)
        greedy = greedy or a
        if a["visible"]:
            return done(a)
    last = greedy
    for r in range(1, REPAIRS + 1):
        a = step(repair_messages(messages, last["code"], last["feedback"]), 100 + r, False)
        if a["visible"]:
            return done(a)
        last = a
    return done(None)


def measure_task(client: Any, checker: Any, task: dict[str, Any], guard: Callable[[], None]) -> dict[str, Any]:
    t0 = time.monotonic()
    row = e16_loop(client, checker, task, guard)
    if row["accepted"]:
        c0 = child_cpu_s()
        row.update(checker.hidden(task, row["code"]))
        row["cpu_s"] = round(row["cpu_s"] + child_cpu_s() - c0, 3)
    row["wall_s"] = round(time.monotonic() - t0, 3)
    return row


# ---------------------------------------------------------------- statistics and decision
def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 6), round(min(1.0, c + h), 6)]


def decide(verified: int, false: int, complete: bool) -> str:
    if not complete:
        return "ABORTED"
    if verified < FLOOR_VERIFIED:
        return "INCONCLUSIVE"
    return "MET" if GUARD_DEN * false <= GUARD_NUM * verified else "NOT_MET"


def evaluate(rows: dict[str, dict[str, Any]], tasks: Sequence[dict[str, Any]], *, stop_reason: str | None = None) -> dict[str, Any]:
    names = [t["name"] for t in tasks]
    done = [rows[n] for n in names if n in rows]
    n, complete = len(names), len(done) == len(names) and stop_reason is None
    verified = sum(1 for r in done if r["accepted"])
    false_rows = [(nm, rows[nm]) for nm in names if nm in rows and rows[nm]["accepted"] and not rows[nm].get("hidden_pass")]
    false = len(false_rows)
    acc = verified - false
    by_assert: dict[str, int] = {}
    for _, r in false_rows:
        k = "compile" if not r.get("hidden_compile_ok", True) else str(r.get("failed_assert_index"))
        by_assert[k] = by_assert.get(k, 0) + 1
    return {
        "decision": decide(verified, false, complete), "complete": complete, "stop_reason": stop_reason,
        "n_tasks": n, "measured": len(done), "verified": verified, "false_verified": false,
        "guard": f"{GUARD_DEN} * false <= {GUARD_NUM} * verified", "guard_holds": GUARD_DEN * false <= GUARD_NUM * verified,
        "floor_verified": FLOOR_VERIFIED,
        "false_verified_rate": round(false / verified, 6) if verified else None,
        "false_verified_wilson95": wilson(false, verified),
        "coverage": round(verified / n, 6) if n else None, "coverage_wilson95": wilson(verified, n),
        "acc": round(acc / n, 6) if n else None, "acc_wilson95": wilson(acc, n),
        "false_cases": [{"name": nm, "failed_assert_index": r.get("failed_assert_index"),
                         "hidden_compile_ok": r.get("hidden_compile_ok"), "stderr_head": r.get("hidden_stderr_head", "")[:160]}
                        for nm, r in false_rows],
        "false_by_assert_index": by_assert,
        "gpu_seconds": round(sum(r["gpu_s"] for r in done), 1), "rustc_cpu_seconds": round(sum(r["cpu_s"] for r in done), 1),
        "calls": sum(r["calls"] for r in done),
    }


# ---------------------------------------------------------------- checkpoint, receipt
class Checkpoint:
    def __init__(self, path: Path, header: dict[str, Any]) -> None:
        guard_path(path)
        self.path, self.rows = Path(path), {}
        if self.path.exists():
            lines = [json.loads(ln) for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines or lines[0].get("header") != header:
                raise Refused(f"{path} belongs to a different run (header differs); not resuming")
            for ln in lines[1:]:
                self.rows[ln["name"]] = ln["row"]
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("x", encoding="utf-8") as f:
                f.write(json.dumps({"header": header}, sort_keys=True) + "\n")

    def add(self, name: str, row: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"name": name, "row": row}, sort_keys=True) + "\n")
            f.flush()
        self.rows[name] = row


def seal(doc: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    out["receipt_sha256"] = sha256_bytes(json.dumps(out, sort_keys=True, separators=(",", ":")).encode())
    return out


def write_receipt(path: Path, doc: dict[str, Any]) -> dict[str, Any]:
    guard_path(path)
    sealed = seal(doc)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(json.dumps(sealed, indent=1, sort_keys=True) + "\n")
    return sealed


def guard_path(p: Path) -> None:
    r = str(Path(p).expanduser().resolve())
    if r == PROTECTED or r.startswith(PROTECTED + "/"):
        raise Refused(f"refused: {r} is under protected {PROTECTED}/")


# ---------------------------------------------------------------- T4 safety
def nvidia_free_mib() -> int | None:
    import t4_gpu_lease

    return t4_gpu_lease.nvidia_free_mib()


def lease_held_by_ancestor() -> bool:
    import rust_seed_generation

    return rust_seed_generation.lease_held_by_ancestor()


def resident_models(client: Any) -> list[str]:
    return [m["name"] for m in client.ps()]


def preflight(client: Any, free_fn: Callable[[], int | None], need_mib: int) -> None:
    resident = resident_models(client)
    if resident:
        raise Deferred(f"model(s) resident at start ({resident}); not evicting them")
    free = free_fn()
    if free is None or free - need_mib < MIN_FREE_MIB:
        raise Deferred(f"free VRAM {free} MiB - {need_mib} MiB needed < {MIN_FREE_MIB} MiB floor")


def make_guard(client: Any, free_fn: Callable[[], int | None], hard_stop: datetime | None,
               now_fn: Callable[[], datetime] = lambda: datetime.now(UTC)) -> Callable[[], None]:
    def guard() -> None:
        if hard_stop is not None and now_fn() >= hard_stop:
            raise Deferred(f"hard stop {hard_stop.isoformat()} reached")
        f = free_fn()
        if f is None or f < MIN_FREE_MIB:
            raise Deferred(f"free VRAM {f} MiB is below the {MIN_FREE_MIB} MiB floor")
        foreign = [n for n in resident_models(client) if n != MODEL]
        if foreign:
            raise Deferred(f"a model this run did not load is resident ({foreign})")
    return guard


def unload_ours(client: Any) -> None:
    try:
        if MODEL in resident_models(client):
            client.unload(MODEL)
    except Exception:  # noqa: BLE001 - best effort; never touches another model
        pass


def check_controls(todo: Path = TODO_CONTROL, refs: Path = REF_CONTROL) -> dict[str, Any]:
    """P-R3: the todo!() control passes nothing; >= 10 hand-written references pass visible and hidden."""
    try:
        t = json.loads(Path(todo).read_text(encoding="utf-8"))["summary"]
        r = json.loads(Path(refs).read_text(encoding="utf-8"))["summary"]
    except (OSError, ValueError, KeyError) as exc:
        raise Refused(f"control files unreadable: {exc}") from exc
    if t.get("split_sha256") != SPLIT_SHA256 or r.get("split_sha256") != SPLIT_SHA256:
        raise Refused("a control file was made on a different split")
    if t.get("checked") != 155 or t.get("visible_pass") != 0 or t.get("hidden_pass") != 0:
        raise Refused(f"todo!() control not clean: {t}")
    if int(r.get("both_pass", 0)) < MIN_REFERENCES or r.get("both_pass") != r.get("checked"):
        raise Refused(f"reference control: need >= {MIN_REFERENCES} references passing visible and hidden, got {r}")
    return {"todo_control_sha256": sha256_bytes(Path(todo).read_bytes()),
            "reference_control_sha256": sha256_bytes(Path(refs).read_bytes()), "references_passing": r["both_pass"]}


def parse_utc(text: str) -> datetime:
    if not text or text.endswith("Z"):
        raise Refused("--hard-stop-utc must be ISO with +00:00 (not 'Z': py3.10 fromisoformat)")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise Refused("--hard-stop-utc needs an explicit +00:00 offset")
    return dt


# ---------------------------------------------------------------- fake backend (CPU wiring only)
class FakeClient:
    """Fake Ollama: the reply for (task, idx) is ``outcomes[name][idx]``, a (visible, hidden) pair encoded as a marker."""

    def __init__(self, outcomes: dict[str, list[tuple[bool, bool]]] | None = None, *, foreign: list[str] | None = None) -> None:
        self.outcomes, self.foreign, self.calls, self.loaded = outcomes or {}, list(foreign or []), [], set()

    def chat(self, model: str, messages: Sequence[dict[str, str]], options: dict[str, Any], keep_alive: Any) -> dict[str, Any]:
        self.calls.append({"model": model, "messages": [dict(m) for m in messages], "options": dict(options)})
        self.loaded.add(model)
        user = messages[1]["content"]
        name = next((n for n in self.outcomes if f"__task:{n}__" in user), None)
        seq = self.outcomes.get(name, [])
        i = sum(1 for c in self.calls if f"__task:{name}__" in c["messages"][1]["content"]) - 1
        vis, hid = seq[i] if i < len(seq) else (False, False)
        return {"text": f"```rust\n    // FAKE visible={int(vis)} hidden={int(hid)}\n    0\n```", "total_duration": int(1e9),
                "load_duration": 0}

    def ps(self) -> list[dict[str, Any]]:
        return [{"name": n} for n in sorted(self.loaded | set(self.foreign))]

    def unload(self, model: str) -> bool:
        self.loaded.discard(model)
        return True


class FakeChecker:
    def visible(self, task: dict[str, Any], code: str) -> dict[str, Any]:
        ok = "visible=1" in code
        return {"compile_ok": True, "pass": ok, "mode": "body", "feedback": "" if ok else "the test failed: fake"}

    def hidden(self, task: dict[str, Any], code: str) -> dict[str, Any]:
        ok = "hidden=1" in code
        return {"hidden_pass": ok, "hidden_compile_ok": True, "failed_assert_index": None if ok else 1,
                "hidden_stderr_head": "" if ok else "fake"}


def fake_tasks(n: int) -> list[dict[str, Any]]:
    return [{"name": f"T{i}", "entry": f"f{i}", "prompt": f"/// __task:T{i}__\nfn f{i}() -> i32 {{\n",
             "visible_assert": "assert_eq!(candidate(), 0);", "visible_test_display": f"assert_eq!(f{i}(), 0);",
             "hidden_asserts": ["assert_eq!(candidate(), 1);"],
             "visible_main": f"fn main() {{\n    let candidate = f{i};\n    assert_eq!(candidate(), 0);\n}}\n",
             "hidden_main_tests": f"}}\n\nfn main() {{\n    let candidate = f{i};\n    assert_eq!(candidate(), 0);\n    assert_eq!(candidate(), 1);\n}}\n"}
            for i in range(n)]


REFERENCES = REPO_ROOT / "artifacts" / "experiments" / "E_LEAN_RUST_RUST_A_REFERENCES_2026-12-23.json"


def check_references(refs_path: Path, out_path: Path, work: Path, *, split_path: Path = SPLIT_FILE) -> dict[str, Any]:
    """P-R3 on CPU: each hand-written body through the harness (cargo) AND through this runner's rustc path."""
    guard_path(out_path)
    split = load_split(split_path)
    by_name = {t["name"]: t for t in split["items"]}
    refs = json.loads(Path(refs_path).read_text(encoding="utf-8"))
    unknown = sorted(set(refs) - set(by_name))
    if unknown:
        raise Refused(f"references for tasks not in the split: {unknown}")
    work.mkdir(parents=True, exist_ok=True)
    checker = RustcChecker(work / "rustc")
    results = []
    for name in sorted(refs):
        t, body = by_name[name], refs[name]
        h = harness.cargo_check(t, body, work / "cargo")
        v = checker.visible(t, body)
        hid = checker.hidden(t, body)
        results.append({"name": name, "harness": h, "runner_visible_pass": v["pass"], "runner_mode": v["mode"],
                        "runner_hidden_pass": hid["hidden_pass"],
                        "both_pass": bool(h.get("visible_pass") and h.get("hidden_pass") and v["pass"] and hid["hidden_pass"])})
    summary = {"checked": len(results), "both_pass": sum(r["both_pass"] for r in results), "split_sha256": SPLIT_SHA256,
               "references_sha256": sha256_bytes(Path(refs_path).read_bytes()),
               "rustc": subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=False).stdout.strip(),
               "cargo": subprocess.run(["cargo", "--version"], capture_output=True, text=True, check=False).stdout.strip(),
               "rule": "hand-written bodies (P-R3); pass = visible and hidden pass under the harness (cargo) and the runner (rustc)"}
    doc = {"summary": summary, "results": results}
    Path(out_path).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------- driver
def run(*, tasks: Sequence[dict[str, Any]], client: Any, checker: Any, guard: Callable[[], None], ckpt: Checkpoint,
        receipt: Path, base: dict[str, Any], log: Callable[[str], None] = lambda m: print(m, file=sys.stderr, flush=True)) -> dict[str, Any]:
    """Measure every task not in the checkpoint; on ``Deferred`` the checkpoint stays and the exception propagates."""
    try:
        for i, t in enumerate(tasks):
            if t["name"] in ckpt.rows:
                continue
            ckpt.add(t["name"], measure_task(client, checker, t, guard))
            if (i + 1) % 16 == 0:
                log(f"rust_a: {i + 1}/{len(tasks)} measured")  # counts only, no rates before the end
    finally:
        unload_ours(client)
    ev = evaluate(ckpt.rows, tasks)
    return write_receipt(receipt, {**base, **ev, "finished_utc": datetime.now(UTC).replace(microsecond=0).isoformat()})


def main(argv: Sequence[str] | None = None, *, _client: Any = None, _checker: Any = None, _free_fn: Callable[[], int | None] | None = None,
         _tasks: Sequence[dict[str, Any]] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if list(argv)[:1] == ["check-references"]:
        cp = argparse.ArgumentParser(description="P-R3 reference control (CPU, cargo + rustc; no model)")
        cp.add_argument("cmd")
        cp.add_argument("--refs", type=Path, default=REFERENCES)
        cp.add_argument("--out", type=Path, default=REF_CONTROL)
        cp.add_argument("--work", type=Path, default=DEFAULT_WORK.parent / "ref_check_work")
        c = cp.parse_args(argv)
        try:
            s = check_references(c.refs, c.out, c.work)
        except Refused as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(s))
        return 0 if s["both_pass"] == s["checked"] >= MIN_REFERENCES else 1
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: <receipt>.ckpt.jsonl")
    ap.add_argument("--split", type=Path, default=SPLIT_FILE)
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--go", action="store_true", help="owner go for the T4 run")
    ap.add_argument("--hard-stop-utc", default="")
    ap.add_argument("--need-mib", type=int, default=DEFAULT_NEED_MIB)
    ap.add_argument("--fake", action="store_true", help="CPU wiring check (fake client + fake compiler); not evidence")
    ap.add_argument("--fake-tasks", type=int, default=12)
    ap.add_argument("--seal-aborted", action="store_true", help="owner decision: write an ABORTED receipt from the checkpoint")
    a = ap.parse_args(argv)
    ckpt_path = a.checkpoint or a.receipt.with_suffix(".ckpt.jsonl")
    try:
        guard_path(a.receipt)
        guard_path(ckpt_path)
        if a.receipt.exists():
            print(f"receipt {a.receipt} already present: nothing to do (never overwritten)", file=sys.stderr)
            return 0
        hard_stop = parse_utc(a.hard_stop_utc) if (a.hard_stop_utc or not a.fake) else None
        if a.fake:
            tasks = list(_tasks) if _tasks is not None else fake_tasks(a.fake_tasks)
            client = _client or FakeClient({t["name"]: [(True, i % 7 != 0)] for i, t in enumerate(tasks)})
            checker = _checker or FakeChecker()
            free_fn = _free_fn or (lambda: 15000)
            base = {"schema": SCHEMA, "fake": True, "note": "CPU wiring check; not evidence", "model": MODEL}
            split_sha = "fake"
        else:
            if not a.go:
                raise Refused("the real run needs --go (owner go)")
            if hard_stop <= datetime.now(UTC):
                raise Refused("--hard-stop-utc is in the past")
            split = load_split(a.split)
            tasks = list(_tasks) if _tasks is not None else split["items"]
            controls = check_controls()
            if not a.seal_aborted and not lease_held_by_ancestor():
                raise Refused("not running under scripts/t4_gpu_lease.py (the lease lock is not held by an ancestor)")
            if _client is None:
                import e16_ollama

                client = e16_ollama.Client()
            else:
                client = _client
            checker = _checker or RustcChecker(a.work)
            free_fn = _free_fn or nvidia_free_mib
            split_sha = SPLIT_SHA256
            base = {"schema": SCHEMA, "fake": False, "model": MODEL, "split_sha256": SPLIT_SHA256, "controls": controls,
                    "rustc": subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=False).stdout.strip(),
                    "hard_stop_utc": hard_stop.isoformat()}
        header = {"schema": CKPT_SCHEMA, "split_sha256": split_sha, "model": MODEL, "fake": bool(a.fake),
                  "config": {"k": K, "repairs": REPAIRS, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "sample_t": SAMPLE_T,
                             "sample_top_p": SAMPLE_TOP_P, "compile_timeout_s": COMPILE_TIMEOUT_S, "run_timeout_s": RUN_TIMEOUT_S},
                  "tasks": [t["name"] for t in tasks]}
        base["config"] = header["config"]
        ckpt = Checkpoint(ckpt_path, header)
        if a.seal_aborted:
            ev = evaluate(ckpt.rows, tasks, stop_reason="sealed ABORTED by owner decision (--seal-aborted)")
            write_receipt(a.receipt, {**base, **ev})
            print(json.dumps({k: ev[k] for k in ("decision", "measured", "n_tasks")}))
            return 0
        if not ckpt.rows:
            preflight(client, free_fn, a.need_mib)
        guard = make_guard(client, free_fn, hard_stop)
        rec = run(tasks=tasks, client=client, checker=checker, guard=guard, ckpt=ckpt, receipt=a.receipt, base=base)
        print(json.dumps({k: rec[k] for k in ("decision", "verified", "false_verified", "n_tasks", "receipt_sha256")}))
        return 0
    except Deferred as exc:
        print(f"DEFERRED (resumable from the checkpoint, no verdict): {exc}", file=sys.stderr)
        return EX_TEMPFAIL
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
