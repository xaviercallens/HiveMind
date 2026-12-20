#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""GW-H1 + GW-H2 Stage A: paired live measurement of the candidate escalation policy against the E16 loop.

The frozen judge's ``--mode t4-live`` only smoke-tests Ollama and scores no problem; this runner does the Stage-A measurement
of ``program.md`` and imports the frozen guards from the judge instead of editing it.

* Dev set: ``--max-problems`` decontaminated ``mbpp-train`` problems drawn with a fixed seed.  The E16 eval split (sanitized, n=257)
  is NOT used: the candidate policy was derived from its per-problem outcomes.
* Control: the E16 loop (3 initial candidates, 3 repair rounds per tier).  Candidate: ``CANDIDATE_POLICY``
  (``k_initial_samples`` = total initial candidates, greedy included).  Both share every generation that has the same seed and prompt,
  so the comparison is paired.
* VERIFIED = gate accepted on the visible test.  Hidden outcome = all tests.  False-VERIFIED = VERIFIED and hidden failure.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import e15_data as data  # noqa: E402
import e15_gate as gate_mod  # noqa: E402
import e16_ollama as oll  # noqa: E402
import gwaya_lite as gl  # noqa: E402
import t4_gpu_lease as hm_lease  # noqa: E402
from hivemind.jepa.autoresearch_verify import audit_gwaya_candidate_with_wrapper  # noqa: E402

_spec = importlib.util.spec_from_file_location("gwh12_judge", HERE / "run_gw_h1_h2_judge.py")
judge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(judge)

TIERS = ("1.5b", "3b", "7b")
CTX, NUM_PREDICT, DEV_SEED = 4096, 512, 20261220
BASE_K, BASE_REPAIRS = 3, 3
SHARED_LEASE = Path("/mnt/disks/disk-socrateai-local-1/gpu_lease/gpu_lease.py")


class Tier:
    """Lazy, cached generations for one tier: every (problem, step) is generated and scored once."""

    def __init__(self, client: oll.Client, tier: str) -> None:
        self.client, self.tier, self.cache = client, tier, {}

    def attempt(self, p: Any, messages: list, idx: int, sample: bool) -> dict:
        key = (p.key, idx, sample, hashlib.sha256(json.dumps(messages).encode()).hexdigest())
        if key in self.cache:
            return self.cache[key]
        opts: dict[str, Any] = {"num_ctx": CTX, "seed": gl._seed(p.user_text, idx), "num_predict": NUM_PREDICT,
                                "temperature": gl.SAMPLE_T if sample else 0.0}
        if sample:
            opts["top_p"] = gl.SAMPLE_TOP_P
        res = self.client.chat(gl.TIER_MODELS[self.tier], messages, opts, "5m")
        code = data.extract_code(res["text"]) or ""
        visible = gate_mod.gate(code, p.visible_tests, p.setup, gl.GATE_TIMEOUT_S, gl.GATE_MEM_MB, True)
        if visible.verdict == gate_mod.UNVERIFIED:
            raise RuntimeError(f"gate unavailable on {p.key}: {visible.test_error}")
        hidden_ok = False
        if visible.accepted:
            hidden_ok = gate_mod.gate(code, p.all_tests, p.setup, gl.GATE_TIMEOUT_S, gl.GATE_MEM_MB, True).accepted
        wrapper_ok, _ = audit_gwaya_candidate_with_wrapper(code, "python")
        out = {"code": code, "visible": visible.accepted, "hidden": hidden_ok, "wrapper_ok": wrapper_ok,
               "feedback": visible.feedback(), "timeout": "tim" in visible.test_error.lower() and "out" in visible.test_error.lower(),
               "seconds": (res["total_duration"] - res["load_duration"]) / 1e9}
        self.cache[key] = out
        return out

    def loop(self, p: Any, k: int, repairs: int, wrapper: bool) -> dict:
        seconds, timeouts, calls, greedy = 0.0, 0, 0, None

        def step(messages: list, idx: int, sample: bool) -> dict:
            nonlocal seconds, timeouts, calls
            a = self.attempt(p, messages, idx, sample)
            seconds, timeouts, calls = seconds + a["seconds"], timeouts + a["timeout"], calls + 1
            return a

        def accepted(a: dict) -> bool:
            return a["visible"] and (a["wrapper_ok"] or not wrapper)

        def done(a: dict | None) -> dict:
            return {"verified": a is not None, "hidden": bool(a and a["hidden"]), "seconds": seconds, "timeouts": timeouts, "calls": calls}

        for idx in range(k):
            a = step(p.messages, idx, idx > 0)
            greedy = greedy or a
            if accepted(a):
                return done(a)
        last = greedy
        for r in range(1, repairs + 1):
            # repair seeds sit after the initial candidates of the E16 loop, so round r is shared by both arms
            a = step(gl.repair_messages(p.messages, last["code"], last["feedback"]), 100 + r, False)
            if accepted(a):
                return done(a)
            last = a
        return done(None)


def summarise(rows: list[dict], penalty: float) -> dict:
    n = len(rows)
    ver = sum(r["verified"] for r in rows)
    false = sum(r["verified"] and not r["hidden"] for r in rows)
    secs, tos = sum(r["seconds"] for r in rows), sum(r["timeouts"] for r in rows)
    return {"n": n, "visible_pass_at_1": ver / n, "hidden_pass_at_1": sum(r["hidden"] for r in rows) / n, "verified": ver,
            "false_verified": false, "false_verified_rate": false / ver if ver else 0.0, "gpu_seconds": round(secs, 2),
            "timeouts": tos, "calls": sum(r["calls"] for r in rows),
            "penalized_efficiency": (ver / n) / (secs + tos * penalty) if secs else 0.0}


def ladder(per_tier: dict[str, list[dict]]) -> list[dict]:
    """Escalate on visible failure; cost accumulates over the tiers tried."""
    out = []
    for rows in zip(*(per_tier[t] for t in TIERS)):
        acc = {"verified": False, "hidden": False, "seconds": 0.0, "timeouts": 0, "calls": 0}
        for r in rows:
            for key in ("seconds", "timeouts", "calls"):
                acc[key] += r[key]
            if r["verified"]:
                acc["verified"], acc["hidden"] = True, r["hidden"]
                break
        out.append(acc)
    return out


def dev_problems(n: int) -> list:
    train, _ = data.decontaminate(data.load_mbpp_train(), data.load_mbpp_eval())
    return random.Random(DEV_SEED).sample(sorted(train, key=lambda p: p.key), n)


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def measure(client: oll.Client, problems: list, policy: Any, log: Any = print) -> dict:
    cfg = {"1.5b": (policy.k_initial_samples_15b, policy.max_repair_rounds_15b, policy.max_false_verified_rate_15b),
           "3b": (policy.k_initial_samples_3b, policy.max_repair_rounds_3b, policy.max_false_verified_rate_3b),
           "7b": (policy.k_initial_samples_7b, policy.max_repair_rounds_7b, policy.max_false_verified_rate_7b)}
    control: dict[str, list[dict]] = {}
    cand: dict[str, list[dict]] = {}
    for name in TIERS:
        tier = Tier(client, name)
        control[name], cand[name] = [], []
        for i, p in enumerate(problems):
            control[name].append(tier.loop(p, BASE_K, BASE_REPAIRS, wrapper=False))
            cand[name].append(tier.loop(p, cfg[name][0], cfg[name][1], wrapper=True))
            if (i + 1) % 8 == 0:
                log(f"{name}: {i + 1}/{len(problems)}")
        client.unload(gl.TIER_MODELS[name])
    pen = policy.timeout_penalty_seconds
    result: dict[str, Any] = {"tiers": {}}
    for name in TIERS:
        c, k = summarise(control[name], pen), summarise(cand[name], pen)
        result["tiers"][name] = {
            "control": c, "candidate": k,
            "pass_non_regression": k["visible_pass_at_1"] >= c["visible_pass_at_1"] - 0.01,
            "false_verified_within_limit": k["false_verified_rate"] <= cfg[name][2],
            "efficiency_ratio": k["penalized_efficiency"] / c["penalized_efficiency"] if c["penalized_efficiency"] else None,
        }
    result["ladder"] = {"control": summarise(ladder(control), pen), "candidate": summarise(ladder(cand), pen)}
    result["per_problem"] = [{"key": p.key, **{t: {"control": control[t][i], "candidate": cand[t][i]} for t in TIERS}}
                             for i, p in enumerate(problems)]
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-problems", type=int, default=64)
    ap.add_argument("--ollama-url", default=oll.DEFAULT_URL)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--owner-t4-go", action="store_true")
    ap.add_argument("--fake", action="store_true", help="CPU self-check against e16_fake_ollama (no GPU, no lease)")
    a = ap.parse_args(argv)

    policy = judge._load_candidate_policy(HERE / "gwaya_escalation_policy.py")
    hostile = judge.run_hostile_gwaya_audit_guard()
    if not hostile["guard_passed"]:
        raise SystemExit("hostile AST guard failed")
    if not gate_mod.gate_available():
        raise SystemExit("sandbox gate unavailable")
    problems = dev_problems(a.max_problems)
    ids = [p.key for p in problems]
    receipt: dict[str, Any] = {
        "schema": "hivemind.autoresearch_verify.gw_h1_h2.stage_a.v1", "mode": "fake-selfcheck" if a.fake else "t4-stage-a",
        "policy": policy.to_dict(), "dev_split": "mbpp-train-decontaminated", "dev_seed": DEV_SEED, "dev_ids": ids,
        "dev_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(), "runner_commit": git("rev-parse", "HEAD"),
        "runner_dirty": bool(git("status", "--porcelain", "--", "scripts", "src")), "hostile_block_rate": hostile["block_rate"],
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }

    if a.fake:
        from e16_fake_ollama import FakeOllama  # noqa: PLC0415
        fake = FakeOllama({p.user_text: "def f():\n    return 0\n" for p in problems})
        url = fake.start()
        try:
            receipt.update(measure(oll.Client(url), problems, policy))
        finally:
            fake.stop()
    else:
        if not a.owner_t4_go:
            raise SystemExit("refusing to use the T4 without --owner-t4-go")
        client = oll.Client(a.ollama_url)
        foreign = [m["name"] for m in client.ps() if m["name"] not in gl.TIER_MODELS.values()]
        if foreign:
            raise SystemExit(f"another model is resident ({foreign}); not evicting it")
        free = judge.probe_free_vram_mib()
        if free is None or free < judge.T4_MIN_FREE_VRAM_MIB + 6000:
            raise SystemExit(f"not enough free VRAM for the 7b tier above the floor: {free} MiB")
        holder = "hivemind-gwh12"
        import os  # noqa: PLC0415
        got = subprocess.run([sys.executable, str(SHARED_LEASE), "acquire", "--holder", holder, "--purpose", "GW-H1/H2 Stage A",
                              "--ttl", "5400", "--pid", str(os.getpid())], capture_output=True, text=True)
        if got.returncode != 0:
            raise SystemExit(f"shared GPU lease refused: {got.stdout}{got.stderr}")
        lease = hm_lease.Lease()
        try:
            if not lease.try_acquire({"holder": holder, "pid": os.getpid()}):
                raise SystemExit("HiveMind T4 lease is held")
            receipt["free_vram_before_mib"] = free
            receipt.update(measure(client, problems, policy, log=lambda m: print(m, flush=True)))
        finally:
            for model in gl.TIER_MODELS.values():
                try:
                    client.unload(model)
                except oll.OllamaError:
                    pass
            lease.release()
            subprocess.run([sys.executable, str(SHARED_LEASE), "release", "--holder", holder], check=False)
        receipt["free_vram_after_mib"] = judge.probe_free_vram_mib()

    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    receipt["receipt_sha256"] = judge.canonical_sha256(receipt)
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    brief = {t: {arm: v[arm] for arm in ("control", "candidate")} | {k: v[k] for k in ("pass_non_regression", "false_verified_within_limit", "efficiency_ratio")}
             for t, v in receipt["tiers"].items()}
    print(json.dumps({"tiers": brief, "ladder": receipt["ladder"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
