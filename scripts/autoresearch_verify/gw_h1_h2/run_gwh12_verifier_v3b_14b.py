#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""GW-H1/H2 verifier trial v3b (GWAYA, HumanEval): newer open-weight models, one arm per run, on the frozen v3 split.

Pre-registration: ``docs/E_GWH12_VERIFIER_V3B_14B_PREREGISTRATION.md``.  The v3 runner (and through it v2) is imported, never edited:
``load_split``, ``make_problem``, ``decide`` (floor 70; v3b's own guard ``1000 * false <= 100 * VERIFIED``, owner 2026-12-23), ``config_summary``, ``paired_bootstrap``,
``preflight``, ``make_guard``, ``write_receipt`` (exclusive create), ``canonical_check``, ``v2.verify_arm`` (E16 loop + judge A) and
``v2.Checkpoint`` are reused as they are.

Arms (owner decision 2026-12-23 ~08:00 UTC): ``qwen3.5:9b`` GATING (MET iff it PASSes), ``qwen3:14b`` secondary (judged by the guard,
never gating), ``qwen2.5-coder:14b`` reported only (optional).  The v3 ``qwen2.5-coder:7b-instruct`` result (114 VERIFIED, 6 false) is
the reference, read from the sealed v3 receipt, never re-run.

What is new here (and why it is not in v3): a routing client that sends ``think`` (top-level Ollama field) and ``options.num_gpu``
(``e16_ollama.Client.chat`` drops both), strips any thinking text before code extraction, and records token counts per row; a
capacity probe that picks ``num_gpu`` before any problem is scored, keeping free VRAM >= 4,300 MiB; the lease holder ``gwaya-v3b``.

Modes: ``--fake`` (CPU wiring check against the in-process fake Ollama; not evidence), ``--canonical-check`` (v3's CPU control,
no model), and the T4 run (``--owner-t4-go``; owner go required, never run by tests).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, NamedTuple

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gwh12_confirm_v3_for_v3b", HERE / "run_gwh12_verifier_confirmation_v3.py")
v3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v3)

v2, stage_a, layer, gl, oll, data, judge = v3.v2, v3.stage_a, v3.layer, v3.gl, v3.oll, v3.data, v3.judge
REPO_ROOT = v3.REPO_ROOT
PREREG = REPO_ROOT / "docs/E_GWH12_VERIFIER_V3B_14B_PREREGISTRATION.md"
SCHEMA = "hivemind.autoresearch_verify.gw_h1_h2.verifier_v3b.v1"
LEASE_HOLDER = "gwaya-v3b"
N_PROBLEMS = v3.N_PROBLEMS
FLOOR, GUARD_DEN = v3.FLOOR, v3.GUARD_DEN  # 70 VERIFIED
GUARD_NUM = 100  # owner decision 2026-12-23: modest guard, false-VERIFIED <= 10 % (1000 * false <= 100 * VERIFIED); v3 used 75


def guard_pass(verified: int, false: int) -> bool:
    return GUARD_DEN * false <= GUARD_NUM * verified


def decide(verified: int, false: int) -> str:
    if verified < FLOOR:
        return "INCONCLUSIVE"
    return "PASS" if guard_pass(verified, false) else "FAIL"
BOOT_N, BOOT_SEED = v3.BOOT_N, v3.BOOT_SEED  # 10,000 resamples, seed 20261223
NEED = 1  # one further accepted, distinct candidate must agree (judge A), as v3's 7b tier
MIN_FREE_MIB = v3.MIN_FREE_MIB  # 4,300 MiB, AGENTS.md
PROBE_MARGIN_MIB = 300  # the probe keeps free VRAM >= 4,300 + 300 MiB during a context-filling generation
MIN_FREE_START_MIB = 10_300  # nothing resident and at least this much free before an arm starts (as v3)
MIN_HARD_STOP_LEAD_S, MAX_HARD_STOP_LEAD_S = 3 * 3600, 6 * 3600  # a fresh arm start: hard stop 3 h to 6 h ahead
CLIENT_TIMEOUT_S = 1500.0  # > OLLAMA_LOAD_TIMEOUT (20 min): a cold partial-offload load took 237 s at 30 layers
ALLOWED_OPTIONS = ("num_ctx", "temperature", "top_p", "seed", "num_predict")


class Arm(NamedTuple):  # NamedTuple, not dataclass: this module is loaded by path, outside sys.modules
    model: str
    role: str  # "gating" | "secondary" | "reported_only"
    think: bool | None  # sent as the top-level Ollama ``think`` field; None = field omitted (model without thinking support)
    ladder: tuple[int, ...]  # num_gpu values tried in ascending order by the capacity probe (999 = all layers)


ARMS = {
    "qwen3.5_9b": Arm("qwen3.5:9b", "gating", False, (24, 32, 999)),
    "qwen3_14b": Arm("qwen3:14b", "secondary", False, (24, 28, 32, 36, 40, 999)),
    "qwen2.5-coder_14b": Arm("qwen2.5-coder:14b", "reported_only", None, (40, 44, 46, 999)),
}
GATING_ARM = "qwen3.5_9b"

# the v3 reference (qwen2.5-coder:7b-instruct alone): sealed receipt of the v3 T4 run, PR #1260
REFERENCE_FILE = REPO_ROOT / "artifacts/experiments/E_GWH12_VERIFIER_CONFIRMATION_V3_T4_HUMANEVAL_2026-12-23.json"
REFERENCE_FILE_SHA256 = "8dd3ed933cec7596168ac5da685fba3abe486b8cfc128d40475ae4ce7a9518c1"
REFERENCE_RECEIPT_SHA256 = "4d67b5c080b6e4fd30fb0b4a3199468a731cadcc578c082ee5522693b2360144"
REFERENCE_7B = (114, 6)  # 7b alone: VERIFIED, false-VERIFIED (v3 receipt)

# fixed capacity-probe prompt: not a HumanEval problem; about 3,000 tokens so the 4,096 context is mostly filled
PROBE_PROMPT = ("Below is an inventory list. Reply with the single word DONE and nothing else.\n"
                + "".join(f"item {i:04d}: crate of {i % 7 + 1} spare bolts, shelf {i % 13}, checked\n" for i in range(220)))
PROBE_OPTIONS = {"num_ctx": stage_a.CTX, "num_predict": 64, "temperature": 0.0, "seed": 0}
HardStop = v3.HardStop


# ---------------------------------------------------------------- thinking text
def strip_thinking(content: str) -> tuple[str, int]:
    """(text after the thinking block, thinking characters).  Text after the last ``</think>`` is kept; an unterminated ``<think>``
    (cut by num_predict) leaves no text.  Pre-registered rule: the draw is scored on what remains; leaks are counted, never gate."""
    if "</think>" in content:
        head, tail = content.rsplit("</think>", 1)
        return tail, len(head.replace("<think>", "").strip())
    if "<think>" in content:
        return "", len(content.split("<think>", 1)[1].strip())
    return content, 0


# ---------------------------------------------------------------- routing client (think + num_gpu + token counts)
class ArmClient:
    """Every chat goes to ``arm.model`` with ``options.num_gpu`` and (if set) top-level ``think``; ``stage_a.Tier`` drives it unchanged."""

    COUNTERS = ("calls", "eval_count", "eval_ns", "prompt_eval_count", "thinking_draws", "thinking_chars", "length_stops")

    def __init__(self, client: Any, arm: Arm, num_gpu: int) -> None:
        self.client, self.arm, self.num_gpu = client, arm, num_gpu
        self.counters = {k: 0 for k in self.COUNTERS}

    def body(self, messages: list, options: dict | None, keep_alive: Any) -> dict:
        opts = {k: v for k, v in (options or {}).items() if k in ALLOWED_OPTIONS}
        opts["num_gpu"] = self.num_gpu
        b: dict[str, Any] = {"model": self.arm.model, "messages": list(messages), "stream": False, "options": opts, "keep_alive": keep_alive}
        if self.arm.think is not None:
            b["think"] = self.arm.think
        return b

    def chat(self, model: str, messages: list, options: dict | None = None, keep_alive: Any = "5m") -> dict:
        del model  # the tier name Tier passes is ignored: one model per arm
        t0 = time.monotonic()
        d = self.client._request("POST", "/api/chat", self.body(messages, options, keep_alive))  # noqa: SLF001
        if "error" in d:
            raise oll.OllamaError(f"chat {self.arm.model}: {str(d['error'])[:200]}")
        msg = d.get("message") or {}
        text, tag_chars = strip_thinking(str(msg.get("content", "")))
        think_chars = len(str(msg.get("thinking") or "").strip()) + tag_chars
        res: dict[str, Any] = {"text": text, "done_reason": d.get("done_reason"), "model": d.get("model", self.arm.model), "wall_s": time.monotonic() - t0,
                               "thinking_chars": think_chars}
        for f in oll.TIMING_FIELDS:
            res[f] = int(d.get(f, 0) or 0)
        c = self.counters
        c["calls"] += 1
        c["eval_count"] += res["eval_count"]
        c["eval_ns"] += res["eval_duration"]
        c["prompt_eval_count"] += res["prompt_eval_count"]
        c["thinking_draws"] += think_chars > 0
        c["thinking_chars"] += think_chars
        c["length_stops"] += res["done_reason"] == "length"
        return res

    def snapshot(self) -> dict:
        return dict(self.counters)


def model_digest(client: Any, model: str) -> str | None:
    for m in client._request("GET", "/api/tags", timeout=30).get("models", []):  # noqa: SLF001
        if str(m.get("name") or m.get("model")) == model:
            return str(m.get("digest") or "") or None
    return None


# ---------------------------------------------------------------- capacity probe (before any problem is scored)
PROBE_MAX_REFINE_LOADS = 10  # one-layer refinement steps after the coarse ladder stops


def probe_num_gpu(try_load: Callable[[int], dict], unload: Callable[[], None], ladder: tuple[int, ...], think: bool | None,
                  floor: int = MIN_FREE_MIB, margin: int = PROBE_MARGIN_MIB) -> tuple[int, list[dict]]:
    """Largest ``num_gpu`` whose load + one context-filling generation keeps free VRAM >= floor + margin (owner: all layers if the
    floor holds, else the largest value that keeps it).

    Phase 1 climbs ``ladder`` (ascending).  Phase 2, if the climb stopped on a skipped or breached step and the model is not fully on
    the GPU, climbs one layer at a time from the best kept value towards that step (at most ``PROBE_MAX_REFINE_LOADS`` loads).
    ``try_load(n)`` loads the model at ``num_gpu = n`` (after unloading it) and runs the fixed probe prompt; it returns
    ``free_min_mib`` (minimum free VRAM polled during load and generation), ``size_mib``, ``size_vram_mib`` (from ``ps``) and ``thinking_chars``.
    Before each step its free VRAM is predicted (marginal MiB per layer from the last two kept steps, else size_vram / n, capped by the
    bytes still on the CPU); a step predicted below floor + margin is never loaded.  An actual breach is unloaded at once and the best
    kept value is reloaded; if the first step breaches, the arm is refused (fail closed).  With ``think`` False, any thinking text
    refuses the arm.  The model is left loaded at the chosen value."""
    log: list[dict] = []
    kept: list[dict] = []
    state = {"loaded_at": None}
    need = floor + margin

    def predicted(n: int) -> float:
        b = kept[-1]
        remaining = b["size_mib"] - b["size_vram_mib"]
        if len(kept) >= 2 and b["n"] > kept[-2]["n"] and b["size_vram_mib"] > kept[-2]["size_vram_mib"]:
            per_layer = (b["size_vram_mib"] - kept[-2]["size_vram_mib"]) / (b["n"] - kept[-2]["n"])
        else:
            per_layer = b["size_vram_mib"] / b["n"]
        return b["free_min_mib"] - min(remaining, (n - b["n"]) * per_layer)

    def step(n: int) -> str:
        """'kept' | 'full' (kept, fully on GPU) | 'skipped' | 'breach'."""
        if kept:
            p = predicted(n)
            if p < need:
                log.append({"num_gpu": n, "skipped": f"predicted free {p:.0f} MiB < {need} MiB"})
                return "skipped"
        m = try_load(n)
        state["loaded_at"] = n
        entry = {"num_gpu": n, **{k: m.get(k) for k in ("free_min_mib", "size_mib", "size_vram_mib", "thinking_chars", "load_s", "eval_tok_per_s")}}
        log.append(entry)
        if think is False and (m.get("thinking_chars") or 0) > 0:
            unload()
            raise SystemExit(f"think:false not honoured at the capacity probe ({m.get('thinking_chars')} thinking characters); arm refused")
        free = m.get("free_min_mib")
        if free is None or free < need:
            unload()
            state["loaded_at"] = None
            entry["breach"] = True
            return "breach"
        kept.append({**m, "n": n})
        if m["size_vram_mib"] >= m["size_mib"]:
            entry["fully_on_gpu"] = True
            return "full"
        return "kept"

    stopped_at = None
    for n in ladder:
        r = step(n)
        if r == "full":
            break
        if r in ("skipped", "breach"):
            stopped_at = n
            break
    if not kept:
        raise SystemExit(f"capacity probe: even num_gpu={ladder[0]} leaves less than {need} MiB free; arm refused")
    if stopped_at is not None:  # phase 2: one layer at a time between the best kept value and the step that did not fit
        loads = 0
        n = kept[-1]["n"] + 1
        while n < stopped_at and loads < PROBE_MAX_REFINE_LOADS:
            r = step(n)
            loads += r != "skipped"
            if r != "kept":
                break
            n += 1
    best = kept[-1]
    if state["loaded_at"] != best["n"]:
        m = try_load(best["n"])
        log.append({"num_gpu": best["n"], "reload": True, "free_min_mib": m.get("free_min_mib")})
        if m.get("free_min_mib") is None or m["free_min_mib"] < need:
            unload()
            raise SystemExit("capacity probe: the chosen num_gpu no longer keeps the floor on reload; arm refused")
    return best["n"], log


def make_try_load(client: Any, arm: Arm, vram_probe: Callable[[], int | None], poll_s: float = 0.5) -> Callable[[int], dict]:
    """Real probe step: unload, then chat the fixed prompt at ``num_gpu = n`` while a thread polls free VRAM."""

    def try_load(n: int) -> dict:
        client.unload(arm.model)
        samples: list[int] = []
        stop = threading.Event()

        def poll() -> None:
            while not stop.is_set():
                f = vram_probe()
                if f is not None:
                    samples.append(f)
                stop.wait(poll_s)

        th = threading.Thread(target=poll, daemon=True)
        th.start()
        try:
            res = ArmClient(client, arm, n).chat(arm.model, [{"role": "user", "content": PROBE_PROMPT}], PROBE_OPTIONS, "10m")
        finally:
            stop.set()
            th.join(timeout=10)
        after = vram_probe()
        if after is not None:
            samples.append(after)
        ps = [m for m in client.ps() if m["name"] == arm.model]
        size = ps[0]["size_mib"] if ps else 0.0
        vram = ps[0]["size_vram_mib"] if ps else 0.0
        return {"free_min_mib": min(samples) if samples else None, "size_mib": round(size, 1), "size_vram_mib": round(vram, 1),
                "thinking_chars": res["thinking_chars"], "load_s": round(res["load_duration"] / 1e9, 1),
                "eval_tok_per_s": round(res["eval_count"] / (res["eval_duration"] / 1e9), 2) if res["eval_duration"] else None}

    return try_load


# ---------------------------------------------------------------- the v3 7b reference (never re-run)
def load_reference(path: Path = REFERENCE_FILE, split: dict | None = None, file_sha: str = REFERENCE_FILE_SHA256,
                   receipt_sha: str = REFERENCE_RECEIPT_SHA256, expect_7b: tuple[int, int] | None = REFERENCE_7B) -> dict:
    """task_id -> the 7b candidate row of the sealed v3 receipt.  Refuses any other file."""
    if not path.exists():
        raise SystemExit(f"v3 reference receipt {path} is missing (PR #1260 must be merged or the file supplied)")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != file_sha:
        raise SystemExit(f"{path} is not the pre-registered v3 receipt (file sha256 differs)")
    rec = json.loads(raw)
    sealed = rec.pop("receipt_sha256", None)
    if sealed != receipt_sha or judge.canonical_sha256(rec) != sealed:
        raise SystemExit("v3 reference receipt seal does not match")
    if rec.get("split_sha256") != v3.SPLIT_SHA256 or not rec.get("complete") or rec.get("mode") != "t4-confirmation":
        raise SystemExit("v3 reference is not a complete T4 receipt on the frozen split")
    rows = {pr["key"]: pr["7b"]["candidate"] for pr in rec["per_problem"]}
    if split is not None and set(rows) != {p["task_id"] for p in split["problems"]}:
        raise SystemExit("v3 reference does not cover exactly the 160 frozen problems")
    if expect_7b is not None:
        c = rec["configurations"]["7b_alone"]
        if (c["verified"], c["false_verified"]) != expect_7b:
            raise SystemExit("v3 reference 7b counts differ from the pre-registration")
    return rows


def ratio_bootstrap(fa: list[int], va: list[int], fb: list[int], vb: list[int], n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """Delta FV = sum(fa)/sum(va) - sum(fb)/sum(vb), problems resampled (same indices for both arms); 95 % percentile interval.
    Resamples where either arm has no VERIFIED are dropped and counted.  Reported only."""
    n = len(fa)

    def rate(f: list[int], v: list[int], idx: Any) -> float | None:
        den = sum(v[i] for i in idx)
        return sum(f[i] for i in idx) / den if den else None

    every = range(n)
    ra, rb = rate(fa, va, every), rate(fb, vb, every)
    if n == 0 or ra is None or rb is None:
        return {"delta": None, "ci95": None, "n_boot": n_boot, "seed": seed}
    rng = random.Random(seed)
    stats, dropped = [], 0
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        a, b = rate(fa, va, idx), rate(fb, vb, idx)
        if a is None or b is None:
            dropped += 1
            continue
        stats.append(a - b)
    stats.sort()
    k = len(stats)
    ci = [stats[int(0.025 * k)], stats[max(0, int(0.975 * k) - 1)]] if k else None
    return {"delta": ra - rb, "ci95": ci, "n_boot": n_boot, "seed": seed, "dropped_resamples": dropped,
            "method": "percentile, ratio of sums, problems resampled with replacement (paired)"}


def compare_to_reference(rows: list[dict], arm: str, ref: dict | None) -> dict | None:
    """Arm vs v3 7b alone, paired by problem id (only ids measured in both).  Reported only."""
    if ref is None:
        return None
    keys = [r["key"] for r in rows if arm in r and r["key"] in ref]
    a = [r[arm]["candidate"] for r in rows if arm in r and r["key"] in ref]
    b = [ref[k] for k in keys]

    def ind(rs: list[dict]) -> tuple[list[int], list[int], list[int]]:
        ver = [int(v3.is_verified(r, "a")) for r in rs]
        cor = [int(v and bool(r.get("hidden"))) for v, r in zip(ver, rs)]
        return ver, cor, [v - c for v, c in zip(ver, cor)]

    va, ca, fa = ind(a)
    vb, cb, fb = ind(b)
    both = {"both_verified": sum(x and y for x, y in zip(va, vb)), "arm_only": sum(x and not y for x, y in zip(va, vb)),
            "reference_only": sum(y and not x for x, y in zip(va, vb)), "neither": sum(not x and not y for x, y in zip(va, vb)),
            "false_in_both": sum(x and y for x, y in zip(fa, fb))}
    return {"reference": "v3 qwen2.5-coder:7b-instruct alone (receipt " + REFERENCE_RECEIPT_SHA256[:8] + "), not re-run", "n_paired": len(keys),
            "arm": {"verified": sum(va), "false_verified": sum(fa)}, "reference_counts": {"verified": sum(vb), "false_verified": sum(fb)},
            "delta_acc": v3.paired_bootstrap(ca, cb), "delta_false_verified_rate": ratio_bootstrap(fa, va, fb, vb), "verified_overlap": both}


# ---------------------------------------------------------------- measurement and evaluation
def measure_arm(aclient: ArmClient, arm: str, problems: list, ckpt: Any, hard_stop: datetime | None = None, log: Callable = print,
                guard: Callable[[], None] | None = None) -> list[dict]:
    """The E16 loop (k=3, repairs=3, no wrapper audit) + judge A (need = 1) on every problem, one checkpoint row per problem."""
    tier = stage_a.Tier(aclient, "7b")  # the tier name only picks the model, which ArmClient overrides
    rows = []
    for i, p in enumerate(problems):
        done = ckpt.rows.get((arm, p.key))
        if done is None:
            if hard_stop is not None and datetime.now(timezone.utc) >= hard_stop:
                raise HardStop(f"hard stop reached in arm {arm} at problem {i}/{len(problems)}")
            if guard is not None:
                guard()
            before = aclient.snapshot()
            t0 = time.monotonic()
            row = v2.verify_arm(tier, p, stage_a.BASE_K, stage_a.BASE_REPAIRS, False, NEED)
            row["wall_s"] = round(time.monotonic() - t0, 3)
            after = aclient.snapshot()
            row["gen"] = {k: after[k] - before[k] for k in ArmClient.COUNTERS}
            ckpt.add(arm, p.key, None, row)
        else:
            row = done["candidate"]
        rows.append({"key": p.key, arm: {"candidate": row}})
        if (i + 1) % 16 == 0:
            log(f"{arm}: {i + 1}/{len(problems)}")  # counts only, no rates before the end
    return rows


def gen_stats(rows: list[dict], arm: str) -> dict:
    g = {k: sum(r[arm]["candidate"].get("gen", {}).get(k, 0) for r in rows) for k in ArmClient.COUNTERS}
    g["tokens_per_s"] = round(g["eval_count"] / (g["eval_ns"] / 1e9), 2) if g["eval_ns"] else None
    g["thinking_draw_rate"] = g["thinking_draws"] / g["calls"] if g["calls"] else None
    return g


def evaluate_arm(rows: list[dict], arm: str, n_expected: int, ref: dict | None) -> dict:
    complete = len(rows) == n_expected and all(arm in r for r in rows)
    role = ARMS[arm].role
    out: dict[str, Any] = {"arm": arm, "model": ARMS[arm].model, "role": role, "complete": complete, "n_expected": n_expected, "problems_measured": len(rows)}
    if complete:
        g = v2.ladder_summary(rows, (arm,))
        a = v3.config_summary(rows, (arm,), "a")
        vis = v3.config_summary(rows, (arm,), "visible")
        assert (a["verified"], a["false_verified"]) == (g["verified"], g["false_verified"])
        decision = decide(g["verified"], g["false_verified"])
        out.update(decision=decision, verified=g["verified"], false_verified=g["false_verified"],
                   guard=f"{GUARD_DEN}*{g['false_verified']} <= {GUARD_NUM}*{g['verified']}: {guard_pass(g['verified'], g['false_verified'])}", floor=FLOOR,
                   reported_only={"a": a, "visible_only": vis, "retained": (a["acc"] / vis["acc"]) if vis["acc"] else None})
    else:
        decision = None
    if role == "gating":
        out["verdict"] = "ABORTED" if not complete else {"PASS": "MET", "FAIL": "NOT_MET", "INCONCLUSIVE": "INCONCLUSIVE"}[decision]
    else:
        out["verdict"] = None
        out["note"] = f"{role}: judged by the guard and reported; never gating, never changes the v3b verdict"
    out["tier_stats"] = v3.tier_stats([r[arm]["candidate"] for r in rows if arm in r])
    out["generation"] = gen_stats([r for r in rows if arm in r], arm)
    out["vs_v3_7b"] = compare_to_reference(rows, arm, ref)
    return out


# ---------------------------------------------------------------- T4 safety, lease, time
def lease_cmd(action: str, purpose: str = "", ttl: int = 0) -> list[str]:
    cmd = [sys.executable, str(stage_a.SHARED_LEASE), action, "--holder", LEASE_HOLDER]
    if action == "acquire":
        cmd += ["--purpose", purpose, "--ttl", str(ttl), "--pid", str(os.getpid())]
    return cmd


def shared_lease_held() -> bool:
    got = subprocess.run(lease_cmd("status")[:3], capture_output=True, text=True)
    try:
        st = json.loads(got.stdout)
    except ValueError:
        return False
    return got.returncode == 0 and not st.get("free", True) and st.get("holder") == LEASE_HOLDER


class GpuLease:
    """Shared lease (``gpu_lease.py``, holder ``gwaya-v3b``) and the HiveMind T4 lease, both released on exit."""

    def __init__(self, purpose: str, ttl: int) -> None:
        self.purpose, self.ttl, self.hm = purpose, ttl, None

    def __enter__(self) -> "GpuLease":
        got = subprocess.run(lease_cmd("acquire", self.purpose, self.ttl), capture_output=True, text=True)
        if got.returncode != 0:
            raise SystemExit(f"shared GPU lease refused: {got.stdout}{got.stderr}")
        self.hm = stage_a.hm_lease.Lease()
        if not self.hm.try_acquire({"holder": LEASE_HOLDER, "pid": os.getpid()}):
            subprocess.run(lease_cmd("release"), check=False)
            raise SystemExit("HiveMind T4 lease is held")
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.hm is not None:
            self.hm.release()
        subprocess.run(lease_cmd("release"), check=False)


def parse_utc(s: str | None) -> datetime | None:
    """ISO time; a trailing ``Z`` is rewritten to ``+00:00`` first (Python 3.10 ``fromisoformat`` rejects ``Z``); naive = UTC."""
    if not s:
        return None
    s = s.strip()
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    t = datetime.fromisoformat(s)
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def check_hard_stop_lead(hard_stop: datetime, resumed_rows: int, now: datetime | None = None) -> None:
    now = now or datetime.now(timezone.utc)
    lead = (hard_stop - now).total_seconds()
    if lead <= 0:
        raise SystemExit("--hard-stop-utc must be in the future")
    if resumed_rows == 0 and lead < MIN_HARD_STOP_LEAD_S:
        raise SystemExit("a fresh arm start needs --hard-stop-utc at least 3 h ahead")
    if lead > MAX_HARD_STOP_LEAD_S:
        raise SystemExit("--hard-stop-utc may be at most 6 h ahead (cost cap)")


def dirty_tree() -> bool:
    return bool(stage_a.git("status", "--porcelain", "--", "scripts", "src", "third_party", str(PREREG.relative_to(REPO_ROOT))))


def load_gating_receipt(path: Path, fake: bool) -> dict:
    if not path.exists():
        raise SystemExit(f"non-gating arms run only after the gating receipt exists ({path} missing)")
    rec = json.loads(path.read_text())
    sealed = rec.pop("receipt_sha256", None)
    if sealed is None or judge.canonical_sha256(rec) != sealed:
        raise SystemExit("gating receipt is not sealed or its sha256 does not match")
    if rec.get("schema") != SCHEMA or rec.get("arm") != GATING_ARM or rec.get("split_sha256") != v3.SPLIT_SHA256:
        raise SystemExit("not a v3b gating receipt")
    if not fake and (rec.get("mode") != "t4-run" or rec.get("n_expected") != N_PROBLEMS):
        raise SystemExit("a real non-gating arm needs the sealed 160-problem T4 gating receipt, not a fake one")
    rec["receipt_sha256"] = sealed
    return rec


# ---------------------------------------------------------------- fake Ollama (CPU wiring only)
FAKE_TOTAL_MIB = 15_360


def make_fake(problems: list, split: dict, think_leak: str = "") -> Any:
    """v3's fake (canonical solutions as references) + the v3b tags + a log of every /api/chat body.  ``think_leak``: "draws" prefixes
    every answer to a problem prompt (not the probe prompt) with a thinking block containing a wrong code fence (the stripping rule must
    ignore it); "all" does it on the probe prompt too (the probe must refuse the arm)."""
    fake = v3.make_fake(problems, split)
    base_tags, base_chat = fake.tag_names, fake.chat
    fake.tag_names = lambda: [*base_tags(), *(a.model for a in ARMS.values())]  # type: ignore[method-assign]
    fake.bodies = []

    def chat(body: dict) -> Any:
        fake.bodies.append(body)
        code, obj = base_chat(body)
        is_probe = any(PROBE_PROMPT == m.get("content") for m in body.get("messages") or [])
        if code == 200 and (think_leak == "all" or (think_leak == "draws" and not is_probe)):
            obj["message"]["content"] = "<think>\n```python\ndef wrong():\n    return None\n```\n</think>\n" + obj["message"]["content"]
        return code, obj

    fake.chat = chat  # type: ignore[method-assign]
    return fake


# ---------------------------------------------------------------- receipts
def rows_from_checkpoint(ckpt: Any, problems: list, arm: str) -> list[dict]:
    return [{"key": p.key, arm: {"candidate": ckpt.rows[(arm, p.key)]["candidate"]}} for p in problems if (arm, p.key) in ckpt.rows]


def read_header(path: Path) -> dict | None:
    if not path.exists():
        return None
    first = path.read_text().splitlines()[0]
    return json.loads(first).get("header")


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None, *, _guard: Callable[[], None] | None = None, _think_leak: str = "") -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", choices=list(ARMS), default=GATING_ARM)
    ap.add_argument("--ollama-url", default=oll.DEFAULT_URL)
    ap.add_argument("--receipt", type=Path)
    ap.add_argument("--gating-receipt", type=Path, help="required for a non-gating arm: the sealed qwen3.5:9b receipt")
    ap.add_argument("--reference-receipt", type=Path, default=REFERENCE_FILE)
    ap.add_argument("--problems-file", type=Path, default=v3.SPLIT_FILE)
    ap.add_argument("--owner-t4-go", action="store_true")
    ap.add_argument("--hard-stop-utc", help="ISO UTC (+00:00), 3-6 h ahead for a fresh start; no new problem after it; resumable")
    ap.add_argument("--fake", action="store_true", help="CPU wiring check against the fake Ollama (no GPU, no lease; not evidence)")
    ap.add_argument("--fake-problems", type=int, default=None)
    ap.add_argument("--canonical-check", action="store_true", help="v3's CPU control: the 160 canonical solutions through the sandbox")
    ap.add_argument("--seal-aborted", action="store_true", help="terminal: write the receipt of an incomplete checkpoint (gating: ABORTED)")
    a = ap.parse_args(argv)

    split = v3.load_split(a.problems_file)
    problems = v3.problems_from(split)
    if a.canonical_check:
        res = v3.canonical_check(split)
        print(json.dumps(res, indent=1))
        return 0 if res["all_pass"] == res["n"] else 1
    if a.receipt is None:
        raise SystemExit("--receipt is required")
    if a.fake_problems is not None and not a.fake:
        raise SystemExit("--fake-problems only with --fake (a T4 run is always the 160 problems)")
    arm_name, arm = a.arm, ARMS[a.arm]
    hard_stop = parse_utc(a.hard_stop_utc)
    if not a.fake and not a.seal_aborted:
        if hard_stop is None:
            raise SystemExit("--hard-stop-utc is required for a T4 run")
        if not a.owner_t4_go:
            raise SystemExit("refusing to use the T4 without --owner-t4-go")
    if a.receipt.exists():
        raise SystemExit(f"{a.receipt} exists: one receipt per arm; not overwriting")
    gating = None
    if arm.role != "gating":
        if a.gating_receipt is None:
            raise SystemExit("--gating-receipt is required for a non-gating arm (the gating arm runs and is sealed first)")
        gating = load_gating_receipt(a.gating_receipt, a.fake)

    if a.fake and a.reference_receipt == REFERENCE_FILE and not REFERENCE_FILE.exists():
        ref = None  # fake wiring check without the v3 receipt: comparison reported as absent
    else:
        ref = load_reference(a.reference_receipt, split)

    policy = judge._load_candidate_policy(HERE / "gwaya_escalation_policy.py")  # noqa: SLF001
    hostile = judge.run_hostile_gwaya_audit_guard()
    if not hostile["guard_passed"]:
        raise SystemExit("hostile AST guard failed")
    if not stage_a.gate_mod.gate_available():
        raise SystemExit("sandbox gate unavailable")
    if hashlib.sha256(Path(layer.__file__).read_bytes()).hexdigest() != v3.LAYER_SHA256:
        raise SystemExit("gwaya_property_layer.py differs from the pre-registered layer")
    dirty = dirty_tree()
    if dirty and not a.fake:
        raise SystemExit("scripts/, src/, third_party/ or the pre-registration has uncommitted changes")
    del policy  # the arms use the E16 loop; the GWAYA policy file is loaded only to check it is intact

    if a.fake:
        problems = problems[: a.fake_problems or 6]
    ck_path = a.receipt.with_name(a.receipt.name + ".partial.jsonl")
    old = read_header(ck_path)
    if a.seal_aborted and old is None:
        raise SystemExit("--seal-aborted needs the checkpoint of a stopped run")
    commit = stage_a.git("rev-parse", "HEAD")
    mode = "fake-selfcheck" if a.fake else "t4-run"

    fake = None
    if a.fake:
        fake = make_fake(problems, split, think_leak=_think_leak)
        client = oll.Client(fake.start())

        def vram_probe() -> int | None:
            return FAKE_TOTAL_MIB - fake.gpu_read()
        lease_held = None
    else:
        client = oll.Client(a.ollama_url, timeout=CLIENT_TIMEOUT_S)
        vram_probe = judge.probe_free_vram_mib
        lease_held = shared_lease_held
    loaded: set = set()
    try:
        if arm.model not in client.tags():
            raise SystemExit(f"{arm.model} is not pulled in Ollama")
        static = {"schema": SCHEMA, "arm": arm_name, "model": arm.model, "role": arm.role, "think": arm.think, "model_digest": model_digest(client, arm.model),
                  "ollama_version": client.version(), "split_sha256": v3.SPLIT_SHA256, "ids_sha256": v3.IDS_SHA256, "layer_sha256": v3.LAYER_SHA256,
                  "runner_commit": commit, "mode": mode, "n_problems": len(problems),
                  "loop": {"k": stage_a.BASE_K, "repairs": stage_a.BASE_REPAIRS, "wrapper_audit": False, "need": NEED, "num_ctx": stage_a.CTX, "num_predict": stage_a.NUM_PREDICT},
                  "reference_receipt_sha256": REFERENCE_RECEIPT_SHA256 if ref is not None else None,
                  "gating_receipt_sha256": gating["receipt_sha256"] if gating else None}
        if old is not None:  # resume or seal: num_gpu and the probe log come from the checkpoint, never re-probed
            header = {**static, "num_gpu": old.get("num_gpu"), "probe": old.get("probe")}
            ckpt = v2.Checkpoint(ck_path, header)  # refuses a checkpoint whose header differs
        else:
            ckpt = None
            header = dict(static)
        v3.refuse_unknown_ids([k for _, k in (ckpt.rows if ckpt else {})], split)
        receipt: dict[str, Any] = {**{k: v for k, v in static.items()}, "split_file": str(v3.SPLIT_FILE.relative_to(REPO_ROOT)), "ids": [p.key for p in problems],
                                   "floor": FLOOR, "guard": f"PASS iff {GUARD_DEN}*false <= {GUARD_NUM}*VERIFIED", "runner_dirty": dirty,
                                   "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest() if PREREG.exists() else None,
                                   "hostile_block_rate": hostile["block_rate"], "started_utc": datetime.now(timezone.utc).isoformat(),
                                   "resumed_rows": len(ckpt.rows) if ckpt else 0}

        if a.seal_aborted:
            rows = rows_from_checkpoint(ckpt, problems, arm_name)
            ev = evaluate_arm(rows, arm_name, len(problems), ref)
            if ev["complete"]:
                raise SystemExit("the checkpoint is complete: run the normal command to write the real receipt")
            receipt.update(header)
            receipt.update(ev)
            receipt.update(per_problem=rows, finished_utc=datetime.now(timezone.utc).isoformat())
            sha = v3.write_receipt(a.receipt, receipt)
            print(json.dumps({"arm": arm_name, "verdict": ev["verdict"], "problems_measured": len(rows), "receipt_sha256": sha}, indent=1))
            return 0

        if not a.fake:
            check_hard_stop_lead(hard_stop, len(ckpt.rows) if ckpt else 0)
        receipt["free_vram_before_mib"] = v3.preflight(client, vram_probe, MIN_FREE_START_MIB if not a.fake else 0)
        guard = _guard if _guard is not None else v3.make_guard(client, loaded, vram_probe, lease_held)

        def run() -> list[dict]:
            nonlocal ckpt, header
            loaded.add(arm.model)  # before the probe loads it, so the guard never calls our own model foreign
            try_load = make_try_load(client, arm, vram_probe, poll_s=0.5 if not a.fake else 0.01)
            if ckpt is None:
                num_gpu, probe_log = probe_num_gpu(try_load, lambda: client.unload(arm.model), arm.ladder, arm.think)
                header = {**header, "num_gpu": num_gpu, "probe": probe_log}
                ckpt = v2.Checkpoint(ck_path, header)
            else:  # resume: reload at the recorded num_gpu and re-check the floor only
                m = try_load(header["num_gpu"])
                if m["free_min_mib"] is None or m["free_min_mib"] < MIN_FREE_MIB + PROBE_MARGIN_MIB:
                    client.unload(arm.model)
                    raise SystemExit("resume: the recorded num_gpu no longer keeps the floor; not resuming")
            aclient = ArmClient(client, arm, header["num_gpu"])
            return measure_arm(aclient, arm_name, problems, ckpt, hard_stop, log=lambda m: print(m, flush=True), guard=guard)

        try:
            if a.fake:
                rows = run()
            else:
                ttl = int((hard_stop - datetime.now(timezone.utc)).total_seconds()) + 600
                with GpuLease(f"GWAYA v3b {arm.model}", ttl):
                    rows = run()
        except HardStop as e:
            n = len(ckpt.rows) if ckpt else 0
            print(f"STOPPED: {e}; {n} rows kept in {ck_path}; no receipt (resume with the same command, or --seal-aborted)", flush=True)
            return 3
        finally:
            v3.unload_ours(client, loaded)
        receipt["still_resident_after_unload"] = [m["name"] for m in client.ps() if m["name"] in loaded]
        receipt["free_vram_after_mib"] = vram_probe()
    finally:
        if fake is not None:
            fake.stop()

    receipt.update(num_gpu=header["num_gpu"], probe=header["probe"])
    receipt.update(evaluate_arm(rows, arm_name, len(problems), ref))
    receipt["per_problem"] = rows
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    sha = v3.write_receipt(a.receipt, receipt)
    print(json.dumps({"arm": arm_name, "model": arm.model, "role": arm.role, "verdict": receipt["verdict"], "decision": receipt.get("decision"),
                      "verified": receipt.get("verified"), "false_verified": receipt.get("false_verified"), "num_gpu": header["num_gpu"],
                      "receipt_sha256": sha}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
