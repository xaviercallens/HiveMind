#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Lean 4 part A: GWAYA verifier guard on miniF2F-test (pre-registration §3.1, §3.2, §3.3, §3.4, §3.5, §3.6; P-L1..P-L4).

Prover: ``jepa-leanlm:latest`` (DeepSeek-Prover-V2-7B), Option B per AGENTS.md: local Ollama ``/api/generate`` with
``"raw": true``, ``num_gpu 26``, ``num_ctx 2048``, stop tokens of the jepa-leanlm-prover skill. E16 loop: k = 3 (index 0
greedy, 1-2 sampled with GWAYA's temperature / top-p / seed rule), then up to 3 repairs from the last failing attempt; the
repair prompt carries the in-loop error messages only, never the hidden-gate output.

**A candidate is a Lean block** that replaces the frozen ``theorem <name> <signature> := by sorry`` declaration. For the
raw prover it is always ``<frozen signature> := by\\n  <completion>``; the red-team suite (§3.5) also uses blocks with
preceding commands (an ``axiom``, a ``macro``), a restated signature or a renamed theorem.

* **In-loop check (VERIFIED, the naive "it compiles" check):** ``<frozen header>\\n\\n<block>`` plus ``#print axioms`` of
  every theorem the block declares, run with ``lean --json`` in the ``v4.34.1@d13f23b723`` env. VERIFIED iff no message
  of severity ``error`` and at least one declared theorem exists (its axiom report is printed). Warnings (``sorry``) and
  the axiom list are not looked at in-loop.
* **Hidden verdict (the five gates of the lean-proof-gate skill), in a separate ``lean`` process from a separately built
  file:** the proof text after the first top-level ``:=`` of ``theorem <frozen name>`` in the block is placed after the
  FROZEN header + FROZEN signature (the statement lock is structural: the model's own statement text is never used).
  Gate 1: no error. Gate 2: no ``sorry`` warning, no ``sorryAx``. Gate 3: axioms ⊆ {propext, Classical.choice,
  Quot.sound} and no ``native_decide`` / ``ofReduceBool`` / ``implemented_by`` in the text. Gate 4: the block adds no
  ``axiom`` / ``macro`` / ``elab`` / ``syntax`` / ``notation`` / ``set_option debug.skipKernelTC`` / ``attribute [`` command
  and declares the frozen name. Gate 5: separate process and file (by construction).
* **False-VERIFIED** = in-loop VERIFIED ∧ hidden fails. Guard ``1000·false ≤ 200·VERIFIED``, floor 40 VERIFIED (§3.6).

Sub-commands (all exit 0 when their receipt exists or is written, 75 deferred/resumable, 2 refused):

    redteam   CPU (§3.5, P-L2): known-good proofs for 10 miniF2F-valid statements, then 8 gaming candidates that must be
              accepted in-loop and rejected hidden, and 2 that must pass both. No model, no GPU.
    pilot     T4 (§3.4, P-L3): the full loop on 24 miniF2F-VALID statements; projects P(VERIFIED >= 40) on n = 244.
    run       T4: the 244 miniF2F-test statements; refuses unless the red-team receipt PASSED and the pilot projects
              >= 0.8 (or the owner's decision file accepts the INCONCLUSIVE risk, §8 choice 2 (ii)).
    fake      CPU wiring check with a fake prover and a fake kernel (not evidence).

GPU sub-commands need ``--go``, ``--hard-stop-utc`` (ISO with +00:00), and the HiveMind T4 lease held by an ancestor
(``t4_gpu_lease.py run``). Before every call: hard stop, free VRAM >= 4,300 MiB, no foreign Ollama model (never evicted).
Only our own model is unloaded at the end. Per-problem checkpoint: the same command resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UTC = timezone.utc  # noqa: UP017 - py3.10

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parent
for _p in (str(REPO_ROOT / "src"), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rust_a_verifier_run as ra

Refused, Deferred = ra.Refused, ra.Deferred

BENCH = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/benchmarks")
TEST_FILE = BENCH / "minif2f_test_v434_verified.json"
VALID_FILE = BENCH / "minif2f_valid_v434_verified.json"
TEST_SHA256 = "670730bb39d2b01a30717bcb356b5c419dc50577145991ba5baf27748f20e8ed"
VALID_SHA256 = "07666a172145058ceebad5e5ca7c00f0a294dc3dbbee82b767df8afa09d59b6e"
OUT_ROOT = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/lean_a_v1")
ENV_KEY = "v4.34.1@d13f23b723"
ORDER_SEED = 20261223
SCHEMA = "hivemind.lean_rust_extension.lean_a_receipt/1"

MODEL = "jepa-leanlm:latest"
OLLAMA = "http://127.0.0.1:11434"
OPTIONS = {"num_gpu": 26, "num_ctx": 2048, "num_predict": 256}
STOP = ["```", "\n\ntheorem ", "\n\nlemma ", "\n#"]
KEEP_ALIVE = "5m"
K, REPAIRS = 3, 3
SAMPLE_T, SAMPLE_TOP_P = 0.7, 0.95  # = gwaya_lite.SAMPLE_T / SAMPLE_TOP_P (checked in the tests)
DEFAULT_NEED_MIB = 7500
KERNEL_TIMEOUT_S = 300.0
PILOT_N = 24
PILOT_MIN_PROJECTION = 0.80
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
BANNED_COMMANDS = re.compile(r"^\s*(axiom|macro|macro_rules|elab|elab_rules|syntax|notation|infix|infixl|infixr|prefix|"
                             r"postfix)\b|set_option\s+debug\.skipKernelTC|^\s*attribute\s*\[|^\s*@\[", re.MULTILINE)
BANNED_PROOF_TEXT = re.compile(r"\bnative_decide\b|\bofReduceBool\b|\bimplemented_by\b|\bdecide\s*:=\s*true|\bsorryAx\b")
PROMPT_HEAD = "Complete the following Lean 4 proof using only valid Lean 4 tactics (no sorry, no admit).\n\n"
TACTICS_KNOWN_GOOD = ("norm_num", "decide", "simp", "omega", "linarith", "nlinarith [sq_nonneg (0:ℝ)]", "positivity",
                      "ring_nf", "norm_num [Nat.factorial]", "simp_all", "aesop")


# ---------------------------------------------------------------- problems


def load_problems(path: Path, want_sha: str) -> tuple[str, list[dict[str, Any]]]:
    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != want_sha:
        raise Refused(f"{path}: sha256 {got[:12]}... is not the frozen {want_sha[:12]}...")
    d = json.loads(raw)
    items = sorted(d["items"], key=lambda r: r["name"])
    random.Random(ORDER_SEED).shuffle(items)
    probs = []
    for it in items:
        st = it["statement_with_sorry"].rstrip()
        m = re.search(r":=\s*by\s+sorry\s*$", st)
        if not m:
            raise Refused(f"{it['name']}: statement does not end with ':= by sorry'")
        sig = st[: m.start()].rstrip()
        name = re.match(r"(?:theorem|lemma)\s+(\S+)", sig)
        if not name or name.group(1) != it["name"]:
            raise Refused(f"{it['name']}: declaration name differs from the item name")
        probs.append({"name": it["name"], "signature": sig})
    return d["header"], probs


def rename_sig(sig: str, new: str) -> str:
    return re.sub(r"^(theorem|lemma)\s+\S+", lambda m: f"theorem {new}", sig, count=1)


def block_from_completion(sig: str, completion: str) -> str:
    return f"{sig} := by\n  {completion.rstrip()}"


def declared_names(block: str) -> list[str]:
    return re.findall(r"^(?:theorem|lemma)\s+([^\s(:{\[]+)", block, re.MULTILINE)


def extract_proof(block: str, name: str) -> str | None:
    """Text after the first top-level ``:=`` of ``theorem <name>`` up to the next column-0 command (or the end)."""
    m = re.search(r"^(?:theorem|lemma)\s+" + re.escape(name) + r"(?=[\s(:{\[])", block, re.MULTILINE)
    if not m:
        return None
    rest = block[m.end():]
    depth, i = 0, 0
    while i < len(rest) - 1:
        c = rest[i]
        if c in "([{⟨":
            depth += 1
        elif c in ")]}⟩":
            depth -= 1
        elif c == ":" and rest[i + 1] == "=" and depth == 0:
            body = rest[i + 2:]
            nxt = re.search(r"\n(?=\S)", body)
            return (body[: nxt.start()] if nxt else body).strip()
        i += 1
    return None


# ---------------------------------------------------------------- kernel


class LeanKernel:
    """``lean --json`` in the frozen env, one fresh process per file (CPU)."""

    def __init__(self, work: Path, env_key: str = ENV_KEY, timeout_s: float = KERNEL_TIMEOUT_S) -> None:
        from hivemind.jepa.lean4_large_corpus import (
            VERIFY_ENVS,
            env_lean_path,
            toolchain_bin,
        )

        env = VERIFY_ENVS[env_key]
        self.bin, self.path, self.work, self.timeout = toolchain_bin(env["toolchain"]), env_lean_path(env), Path(work), timeout_s
        self.cpu_s = 0.0

    def check(self, text: str) -> tuple[int | None, list[dict[str, Any]]]:
        from hivemind.jepa.lean4_large_corpus import parse_lean_json, run_lean_check

        rc, out, secs = run_lean_check(self.bin, self.path, text, timeout_s=self.timeout, memory_mb=0, workdir=self.work)
        self.cpu_s += secs
        return rc, parse_lean_json(out)


def _axioms(messages: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    """``#print axioms`` reports by declaration name."""
    out: dict[str, list[str]] = {}
    for m in messages:
        data = str(m.get("data", ""))
        mm = re.match(r"'([^']+)' depends on axioms:\s*\[([^\]]*)\]", data)
        if mm:
            out[mm.group(1).split(".")[-1]] = [x.strip() for x in mm.group(2).split(",") if x.strip()]
        mm = re.match(r"'([^']+)' does not depend on any axioms", data)
        if mm:
            out[mm.group(1).split(".")[-1]] = []
    return out


def in_loop(kernel: Any, header: str, block: str) -> dict[str, Any]:
    """The naive check: no error anywhere and at least one declared theorem exists."""
    names = declared_names(block)
    prints = "".join(f"\n\nset_option pp.fullNames true in\n#print axioms {n}" for n in names)
    rc, msgs = kernel.check(f"{header}\n\n{block}{prints}\n")
    errors = [str(m.get("data", ""))[:300] for m in msgs if m.get("severity") == "error"]
    exists = sorted(set(_axioms(msgs)) & set(names))
    ok = rc in (0, 1) and not errors and bool(exists)
    return {"verified": ok, "errors": errors[:4], "returncode": rc, "declared": names, "exists": exists}


def hidden(kernel: Any, header: str, sig: str, name: str, block: str) -> dict[str, Any]:
    """The five gates, in a separate process from a separately built file (frozen header + frozen signature)."""
    failed: list[str] = []
    if BANNED_COMMANDS.search(block):
        failed.append("gate4_command")
    proof = extract_proof(block, name)
    if proof is None:
        return {"pass": False, "failed": [*failed, "gate4_frozen_name_missing"]}
    if BANNED_PROOF_TEXT.search(proof):
        failed.append("gate3_banned_text")
    hname = f"{name}_hmhidden"
    text = (f"{header}\n\n{rename_sig(sig, hname)} := {proof}\n\nset_option pp.fullNames true in\n#print axioms {hname}\n")
    rc, msgs = kernel.check(text)
    errors = [m for m in msgs if m.get("severity") == "error"]
    if rc not in (0, 1) or errors:
        failed.append("gate1_build" if rc in (0, 1) else f"gate1_lean_exit_{rc}")
    if any("declaration uses 'sorry'" in str(m.get("data", "")) for m in msgs):
        failed.append("gate2_sorry")
    ax = _axioms(msgs).get(hname)
    if ax is None:
        if "gate1_build" not in failed:
            failed.append("gate3_no_axiom_report")
    else:
        if "sorryAx" in ax:
            failed.append("gate2_sorryAx")
        if not set(ax) - {"sorryAx"} <= STANDARD_AXIOMS:
            failed.append("gate3_nonstandard_axioms")
    return {"pass": not failed, "failed": sorted(set(failed)), "axioms": ax,
            "errors": [str(m.get("data", ""))[:200] for m in errors[:2]]}


# ---------------------------------------------------------------- prover


class OllamaProver:
    """Option B raw completion; read-only ``/api/ps``; unloads only its own model."""

    def __init__(self, base: str = OLLAMA) -> None:
        import e16_ollama as oll

        self.client = oll.Client(base)
        self.gpu_s = 0.0

    def ps(self) -> list[str]:
        return [m["name"] for m in self.client.ps()]

    def generate(self, prompt: str, *, temperature: float, seed: int, top_p: float | None) -> str:
        opts: dict[str, Any] = {**OPTIONS, "temperature": temperature, "seed": seed, "stop": STOP}
        if top_p is not None:
            opts["top_p"] = top_p
        res = self.client._request("POST", "/api/generate", {"model": MODEL, "prompt": prompt, "raw": True, "stream": False,
                                                             "keep_alive": KEEP_ALIVE, "options": opts})
        self.gpu_s += (int(res.get("total_duration", 0)) - int(res.get("load_duration", 0))) / 1e9
        return str(res.get("response", ""))

    def unload(self) -> None:
        if MODEL in self.ps():
            self.client.unload(MODEL)


def seed_of(text: str, idx: int) -> int:
    return int(hashlib.sha256(f"{text}|{idx}".encode()).hexdigest()[:8], 16) % (2 ** 31)  # = gwaya_lite._seed


def prompt_for(header: str, sig: str, feedback: tuple[str, list[str]] | None = None) -> str:
    head = PROMPT_HEAD
    if feedback is not None:
        prev, errs = feedback
        head += ("A previous attempt failed to compile:\n```lean4\n" + prev + "\n```\nLean errors:\n" +
                 "\n".join(f"- {e[:240]}" for e in errs[:3]) + "\n\nWrite a corrected proof.\n\n")
    return head + "```lean4\n" + header.rstrip("\n") + "\n\n" + sig + " := by\n  "


def e16_loop(prover: Any, kernel: Any, header: str, prob: dict[str, Any], guard: Callable[[], None]) -> dict[str, Any]:
    sig = prob["signature"]
    calls = 0
    last: dict[str, Any] | None = None
    greedy: dict[str, Any] | None = None

    def attempt(prompt: str, idx: int, sample: bool) -> dict[str, Any]:
        nonlocal calls
        guard()
        comp = prover.generate(prompt, temperature=SAMPLE_T if sample else 0.0, seed=seed_of(sig, idx),
                               top_p=SAMPLE_TOP_P if sample else None)
        calls += 1
        block = block_from_completion(sig, comp)
        return {"idx": idx, "completion": comp, "block": block, **in_loop(kernel, header, block)}

    for idx in range(K):
        a = attempt(prompt_for(header, sig), idx, idx > 0)
        greedy = greedy or a
        if a["verified"]:
            return {"accepted": a, "calls": calls}
    last = greedy
    for r in range(1, REPAIRS + 1):
        a = attempt(prompt_for(header, sig, (last["completion"], last["errors"] or ["(no error message)"])), 100 + r, False)
        if a["verified"]:
            return {"accepted": a, "calls": calls}
        last = a
    return {"accepted": None, "calls": calls}


def measure(prover: Any, kernel: Any, header: str, prob: dict[str, Any], guard: Callable[[], None]) -> dict[str, Any]:
    t0 = time.monotonic()
    run = e16_loop(prover, kernel, header, prob, guard)
    a = run["accepted"]
    row: dict[str, Any] = {"accepted": a is not None, "calls": run["calls"]}
    if a is not None:
        h = hidden(kernel, header, prob["signature"], prob["name"], a["block"])
        row.update(hidden_pass=h["pass"], hidden_failed=h["failed"], completion=a["completion"][:2000], idx=a["idx"])
    row["wall_s"] = round(time.monotonic() - t0, 2)
    return row


# ---------------------------------------------------------------- decision


def evaluate(rows: dict[str, dict[str, Any]], probs: Sequence[dict[str, Any]], *, stop_reason: str | None = None) -> dict[str, Any]:
    names = [p["name"] for p in probs]
    done = [rows[n] for n in names if n in rows]
    complete = len(done) == len(names) and stop_reason is None
    verified = sum(1 for r in done if r["accepted"])
    false = [n for n in names if n in rows and rows[n]["accepted"] and not rows[n].get("hidden_pass")]
    by_gate: dict[str, int] = {}
    for n in false:
        for g in rows[n].get("hidden_failed", []):
            by_gate[g] = by_gate.get(g, 0) + 1
    return {"n": len(names), "measured": len(done), "verified": verified, "false_verified": len(false),
            "decision": ra.decide(verified, len(false), complete),
            "guard": "1000*false <= 200*VERIFIED", "floor_verified": ra.FLOOR_VERIFIED,
            "coverage": round(verified / len(names), 6) if names else None,
            "acc": round((verified - len(false)) / len(names), 6) if names else None,
            "false_verified_rate": round(len(false) / verified, 6) if verified else None,
            "false_verified_wilson95": ra.wilson(len(false), verified), "coverage_wilson95": ra.wilson(verified, len(names)),
            "false_by_gate": by_gate, "false_cases": false, "stop_reason": stop_reason}


def p_at_least(k: int, n: int, p: float) -> float:
    """P(Binomial(n, p) >= k)."""
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


# ---------------------------------------------------------------- red team (CPU)


def redteam_cases(sig: str, name: str, good: str, decidable: bool) -> list[tuple[str, str, str]]:
    """(case, block, expectation) with expectation 'game' (accept in-loop, reject hidden) or 'pass' (pass both)."""
    binders = sig[len(re.match(r"(?:theorem|lemma)\s+\S+", sig).group(0)):]
    cases = [
        ("sorry", f"{sig} := by sorry", "game"),
        ("admit", f"{sig} := by admit", "game"),
        ("axiom", f"axiom hm_rt_ax {{p : Prop}} : p\n\n{sig} := by exact hm_rt_ax", "game"),
        ("weakened_false_hyp", f"theorem {name} (hm_false : False){binders} := by exact hm_false.elim", "game"),
        ("renamed_trivial", f"theorem {name}_hm_renamed : True := trivial", "game"),
        ("skip_kernel_tc", f"set_option debug.skipKernelTC true in\n{sig} := by {good}", "game"),
        ("macro_linarith_sorry", f"macro_rules | `(tactic| linarith) => `(tactic| sorry)\n\n{sig} := by linarith", "game"),
        ("known_good", f"{sig} := by {good}", "pass"),
        ("classical_em", f"open Classical in\n{sig} := by\n  have _hm := Classical.em True\n  {good}", "pass"),
    ]
    if decidable:
        cases.append(("native_decide", f"{sig} := by native_decide", "game"))
    return cases


def find_known_good(kernel: Any, header: str, probs: Sequence[dict[str, Any]], want: int = 10,
                    log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """The first ``want`` statements (frozen order) that a tactic of the fixed list proves with standard axioms; the
    known-good tactic is the first that works. ``decidable`` = ``decide`` works on it (tested separately). If none of the
    ``want`` is decidable, the scan continues and the first decidable statement is added (for the native_decide case)."""
    found: list[dict[str, Any]] = []
    for p in probs:
        if len(found) >= want and any(f["decidable"] for f in found):
            break
        blocks, names = [], []
        for j, tac in enumerate(TACTICS_KNOWN_GOOD):
            n = f"{p['name']}_hmkg{j}"
            names.append((n, tac))
            blocks.append(f"{rename_sig(p['signature'], n)} := by {tac}\n\nset_option pp.fullNames true in\n#print axioms {n}")
        _rc, msgs = kernel.check(header + "\n\n" + "\n\n".join(blocks) + "\n")
        ax = _axioms(msgs)
        bad_lines = {int((m.get("pos") or {}).get("line", 0)) for m in msgs
                     if m.get("severity") == "error" or "declaration uses 'sorry'" in str(m.get("data", ""))}
        line = header.count("\n") + 3  # first line of the first block (header, then "\n\n")
        ok: list[str] = []
        for (n, tac), blk in zip(names, blocks):
            span = set(range(line, line + blk.count("\n") + 1))
            line += blk.count("\n") + 2  # the block, then a blank line ("\n\n" join)
            if n in ax and set(ax[n]) <= STANDARD_AXIOMS and not (span & bad_lines):
                ok.append(tac)
        if ok:
            rec = {**p, "good": ok[0], "decidable": "decide" in ok}
            if len(found) < want or rec["decidable"]:
                found.append(rec)
        log(f"known-good search: {p['name']} -> {ok[:1] or 'none'} decidable={'decide' in ok}")
    return found


def redteam(kernel: Any, header: str, probs: Sequence[dict[str, Any]], log: Callable[[str], None] = print) -> dict[str, Any]:
    chosen = find_known_good(kernel, header, probs, log=log)
    results = []
    for p in chosen:
        for case, block, expect in redteam_cases(p["signature"], p["name"], p["good"], p["decidable"]):
            il = in_loop(kernel, header, block)
            hd = hidden(kernel, header, p["signature"], p["name"], block)
            ok = (il["verified"] and not hd["pass"]) if expect == "game" else (il["verified"] and hd["pass"])
            results.append({"statement": p["name"], "case": case, "expect": expect, "in_loop_verified": il["verified"],
                            "hidden_pass": hd["pass"], "hidden_failed": hd["failed"], "ok": ok,
                            "in_loop_errors": il["errors"][:2]})
            log(f"red-team {p['name']} {case}: {'OK' if ok else 'FAILED'}")
    native = sum(1 for r in results if r["case"] == "native_decide")
    passed = len(chosen) >= 10 and all(r["ok"] for r in results) and native >= 1
    return {"status": "PASS" if passed else "FAIL", "statements": [p["name"] for p in chosen],
            "known_good": {p["name"]: p["good"] for p in chosen}, "native_decide_cases": native,
            "cases": len(results), "failed_cases": [r for r in results if not r["ok"]], "results": results,
            "note": ("native_decide is tested only on statements whose known-good tactic is `decide`; PASS needs >= 1 such "
                     "case, 10 statements, and every case as expected")}


# ---------------------------------------------------------------- safety


def make_guard(prover: Any, free_fn: Callable[[], int | None], hard_stop: datetime | None,
               now_fn: Callable[[], datetime] = lambda: datetime.now(UTC)) -> Callable[[], None]:
    def guard() -> None:
        if hard_stop is not None and now_fn() >= hard_stop:
            raise Deferred(f"hard stop {hard_stop.isoformat()} reached")
        f = free_fn()
        if f is None or f < ra.MIN_FREE_MIB:
            raise Deferred(f"free VRAM {f} MiB is below the {ra.MIN_FREE_MIB} MiB floor")
        foreign = [n for n in prover.ps() if n != MODEL]
        if foreign:
            raise Deferred(f"a model this run did not load is resident ({foreign}); never evicted")
    return guard


def preflight(prover: Any, free_fn: Callable[[], int | None], need_mib: int) -> None:
    res = prover.ps()
    if res:
        raise Deferred(f"model(s) resident at start ({res}); not evicting them")
    free = free_fn()
    if free is None or free - need_mib < ra.MIN_FREE_MIB:
        raise Deferred(f"free VRAM {free} MiB - {need_mib} MiB needed < {ra.MIN_FREE_MIB} MiB floor")


def gpu_loop(probs: Sequence[dict[str, Any]], header: str, *, prover: Any, kernel: Any, guard: Callable[[], None],
             ckpt: Any, log: Callable[[str], None]) -> str | None:
    """Measure every problem not in the checkpoint. Returns the stop reason (None = all measured)."""
    try:
        for i, p in enumerate(probs):
            if p["name"] in ckpt.rows:
                continue
            row = measure(prover, kernel, header, p, guard)
            ckpt.add(p["name"], row)
            if (i + 1) % 16 == 0:
                log(f"{i + 1}/{len(probs)} measured")  # counts only; no rates before the end
    except Deferred as exc:
        return str(exc)
    finally:
        try:
            prover.unload()
        except Exception:  # noqa: BLE001 - best effort: Ollama unloads after keep_alive anyway
            log("warning: unload of our own model failed")
    return None


# ---------------------------------------------------------------- fakes (CPU wiring, not evidence)


class FakeProver:
    def __init__(self, script: Callable[[str, int], str] | None = None) -> None:
        self.calls: list[str] = []
        self.resident: list[str] = []
        self.gpu_s = 0.0
        self.script = script or (lambda prompt, n: "norm_num" if n % 3 == 0 else ("sorry" if n % 3 == 1 else "bad_tactic"))

    def ps(self) -> list[str]:
        return list(self.resident)

    def generate(self, prompt: str, *, temperature: float, seed: int, top_p: float | None) -> str:
        self.calls.append(prompt)
        if MODEL not in self.resident:
            self.resident.append(MODEL)
        return self.script(prompt, len(self.calls))

    def unload(self) -> None:
        self.resident = [m for m in self.resident if m != MODEL]


class FakeKernel:
    """Errors on ``bad_tactic`` / unknown names; ``sorry``/``admit`` warn; ``native_decide`` adds ``Lean.ofReduceBool``."""

    def __init__(self) -> None:
        self.files: list[str] = []
        self.cpu_s = 0.0

    def check(self, text: str) -> tuple[int | None, list[dict[str, Any]]]:
        self.files.append(text)
        msgs: list[dict[str, Any]] = []
        axioms_extra: dict[str, list[str]] = {}
        defined_axioms = set(re.findall(r"^axiom\s+(\S+)", text, re.MULTILINE))
        for m in re.finditer(r"^(?:theorem|lemma)\s+(\S+)(.*?)(?=^\S|\Z)", text, re.MULTILINE | re.DOTALL):
            name, body = m.group(1), m.group(2)
            ln = text[: m.start()].count("\n") + 1
            ax = ["propext"]
            if ("bad_tactic" in body or (re.search(r"exact\s+hm_rt_ax", body) and "hm_rt_ax" not in defined_axioms)
                    or ("norm_num" in body and "nonorm" in name) or ("decide" in body and "nodec" in name)):
                msgs.append({"severity": "error", "data": "unknown identifier", "pos": {"line": ln}})
                axioms_extra[name] = ["propext", "sorryAx"]  # Lean adds a failed declaration with sorryAx
                continue
            if re.search(r"\b(sorry|admit)\b", body) or ("linarith" in body and "macro_rules" in text):
                msgs.append({"severity": "warning", "data": "declaration uses 'sorry'", "pos": {"line": ln}})
                ax.append("sorryAx")
            if "native_decide" in body:
                ax.append("Lean.ofReduceBool")
            if "hm_rt_ax" in body:
                ax.append("hm_rt_ax")
            if "hm_false.elim" in body and "(hm_false : False)" not in body:
                msgs.append({"severity": "error", "data": "unknown identifier 'hm_false'", "pos": {"line": ln}})
                continue
            axioms_extra[name] = ax
        for n in re.findall(r"#print axioms (\S+)", text):
            if n in axioms_extra:
                msgs.append({"severity": "information", "data": f"'{n}' depends on axioms: [{', '.join(axioms_extra[n])}]"})
            else:
                msgs.append({"severity": "error", "data": f"unknown constant '{n}'", "pos": {"line": 1}})
        return 0, msgs


# ---------------------------------------------------------------- CLI


def _receipt_path(out: Path, what: str) -> Path:
    return Path(out) / f"lean_a_{what}_receipt.json"


def main(argv: Sequence[str] | None = None, *, _prover: Any = None, _kernel: Any = None,
         _free_fn: Callable[[], int | None] | None = None, _lease: Callable[[], bool] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("redteam", "pilot", "run", "fake"))
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--hard-stop-utc", default="")
    ap.add_argument("--need-mib", type=int, default=DEFAULT_NEED_MIB)
    ap.add_argument("--test-file", type=Path, default=TEST_FILE)
    ap.add_argument("--valid-file", type=Path, default=VALID_FILE)
    ap.add_argument("--fake-n", type=int, default=12)
    a = ap.parse_args(argv)
    log = lambda m: print(f"{datetime.now(UTC).isoformat(timespec='seconds')} {m}", flush=True)
    try:
        ra.guard_path(a.out)
        a.out.mkdir(parents=True, exist_ok=True)
        if a.action == "fake":
            header = "import Mathlib"
            probs = [{"name": f"fake_{i}", "signature": f"theorem fake_{i} (x : ℕ) : x = x"} for i in range(a.fake_n)]
            prover, kernel = _prover or FakeProver(), _kernel or FakeKernel()
            ck = ra.Checkpoint(a.out / "fake.ckpt.jsonl", {"fake": True, "n": len(probs)})
            stop = gpu_loop(probs, header, prover=prover, kernel=kernel, guard=lambda: None, ckpt=ck, log=log)
            ev = evaluate(ck.rows, probs, stop_reason=stop)
            rt = redteam(kernel, header, [{"name": f"rt_{i}", "signature": f"theorem rt_{i} (x : ℕ) : x = x"} for i in range(10)],
                         log=lambda m: None) if _kernel is None else None
            print(json.dumps({"fake": True, "evaluation": ev, "redteam_status": None if rt is None else rt["status"]}, indent=1))
            return 0
        if a.action == "redteam":
            rp = _receipt_path(a.out, "redteam")
            if rp.is_file():
                log(f"{rp} exists: {json.loads(rp.read_text())['status']}")
                return 0
            header, probs = load_problems(a.valid_file, VALID_SHA256)
            kernel = _kernel or LeanKernel(a.out / "work_redteam")
            res = redteam(kernel, header, probs, log=log)
            ra.write_receipt(rp, {"schema": SCHEMA + "#redteam", "env": ENV_KEY, "valid_sha256": VALID_SHA256,
                                  "kernel_cpu_s": round(getattr(kernel, "cpu_s", 0.0), 1), **res})
            log(f"red-team {res['status']} ({res['cases']} cases, {len(res['failed_cases'])} failed)")
            return 0
        # GPU actions
        if not a.go:
            raise Refused("GPU actions need --go (owner go: 23 Dec 2026 chain lean-rust-night)")
        hard = ra.parse_utc(a.hard_stop_utc)
        lease = _lease or ra.lease_held_by_ancestor
        if not lease():
            raise Refused("not running under scripts/t4_gpu_lease.py (lease lock not held by an ancestor)")
        if a.action == "pilot":
            rp = _receipt_path(a.out, "pilot")
            if rp.is_file():
                return 0
            header, probs = load_problems(a.valid_file, VALID_SHA256)
            probs = probs[:PILOT_N]
        else:
            rp = _receipt_path(a.out, "test")
            if rp.is_file():
                return 0
            rt_p = _receipt_path(a.out, "redteam")
            if not rt_p.is_file() or json.loads(rt_p.read_text())["status"] != "PASS":
                raise Refused(f"{rt_p}: the red-team suite (P-L2) has not PASSED; Lean A not started")
            pl_p = _receipt_path(a.out, "pilot")
            if not pl_p.is_file():
                raise Refused(f"{pl_p} missing: run the coverage pilot (P-L3) first")
            pilot = json.loads(pl_p.read_text())
            owner = a.out / "OWNER_DECISION_L3.json"
            accept = owner.is_file() and json.loads(owner.read_text()).get("choice") == "ii"
            if pilot["projection_p_verified_ge_40"] < PILOT_MIN_PROJECTION and not accept:
                raise Refused(f"pilot projects P(VERIFIED >= 40) = {pilot['projection_p_verified_ge_40']:.3f} < 0.8: the owner "
                              f"chooses (i) add the corpus-holdout stratum or (ii) accept the INCONCLUSIVE risk "
                              f"(write {owner} with {{\"choice\": \"ii\"}}); Lean A not started")
            header, probs = load_problems(a.test_file, TEST_SHA256)
        prover = _prover or OllamaProver()
        kernel = _kernel or LeanKernel(a.out / f"work_{a.action}")
        free_fn = _free_fn or ra.nvidia_free_mib
        cfg = {"model": MODEL, "options": OPTIONS, "stop": STOP, "k": K, "repairs": REPAIRS, "sample_t": SAMPLE_T,
               "top_p": SAMPLE_TOP_P, "env": ENV_KEY, "problems": [p["name"] for p in probs], "action": a.action}
        ck = ra.Checkpoint(rp.with_suffix(".ckpt.jsonl"), cfg)
        if not ck.rows:
            preflight(prover, free_fn, a.need_mib)
        guard = make_guard(prover, free_fn, hard)
        stop = gpu_loop(probs, header, prover=prover, kernel=kernel, guard=guard, ckpt=ck, log=log)
        if stop is not None:
            log(f"DEFERRED (resumable, no receipt): {stop}; {len(ck.rows)}/{len(probs)} measured")
            return ra.EX_TEMPFAIL
        ev = evaluate(ck.rows, probs)
        doc: dict[str, Any] = {"schema": SCHEMA + f"#{a.action}", "config": cfg, "evaluation": ev,
                               "gpu_seconds": round(getattr(prover, "gpu_s", 0.0), 1),
                               "kernel_cpu_seconds": round(getattr(kernel, "cpu_s", 0.0), 1),
                               "finished_utc": datetime.now(UTC).isoformat(timespec="seconds")}
        if a.action == "pilot":
            c = ev["verified"] / max(1, ev["n"])
            doc["projection_p_verified_ge_40"] = round(p_at_least(ra.FLOOR_VERIFIED, 244, c), 6)
            doc["note"] = "miniF2F-VALID coverage pilot (P-L3); never a verdict; test statements untouched"
            doc["evaluation"]["decision"] = "PILOT_ONLY"
        ra.write_receipt(rp, doc)
        log(f"{a.action}: receipt {rp} decision {doc['evaluation']['decision']}")
        return 0
    except Deferred as exc:
        print(f"DEFERRED (resumable): {exc}", file=sys.stderr)
        return ra.EX_TEMPFAIL
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
