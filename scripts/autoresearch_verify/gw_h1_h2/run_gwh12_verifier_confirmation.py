#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""GW-H1/H2 verifier confirmation run on fresh problems.  See the pre-registration
``docs/E_GWH12_VERIFIER_CONFIRMATION_PREREGISTRATION.md``.

Same tiers, loops, seeds-per-prompt and guard thresholds as Stage A (``run_gw_h1_h2_stage_a.py``, imported, not edited).
Added: (B) property tests and (A) differential testing on each loop's accepted candidate (``gwaya_property_layer``), with up to
``EXTRA_DRAWS`` further samples from the original prompt to find the second candidate.  The receipt stores the candidate code.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gwh12_stage_a", HERE / "run_gw_h1_h2_stage_a.py")
stage_a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage_a)

import gwaya_property_layer as layer  # noqa: E402  (stage_a put scripts/ on sys.path)

REPO_ROOT, TIERS, gl, oll, data, judge = stage_a.REPO_ROOT, stage_a.TIERS, stage_a.gl, stage_a.oll, stage_a.data, stage_a.judge
FRESH_SEED, N_FRESH = 20261221, 398
FRESH_IDS_SHA256 = "95cca862b3c8dab78620dc1afd24ea8b2c10157911aee6fba214bad289e7c29c"
LAYER_SHA256 = "a92145968a826cbec1e38638bc387d2c8bca4a01f79cb16df6b23a1f71c5fcd6"
USED_RECEIPT = REPO_ROOT / "artifacts/experiments/E_AUTORESEARCH_GWH12_T4_STAGE_A_2026-12-20.json"
EXTRA_DRAWS, EXTRA_IDX = 3, 200  # extra sample indices: apart from the initial (0..k) and repair (100+r) ones
MIN_VERIFIED = 100
ENDPOINTS = ("visible", "b", "a", "ab")
PRIMARY = "ab"
LEASE_TTL_S = 21600


def fresh_problems() -> list:
    train, _ = data.decontaminate(data.load_mbpp_train(), data.load_mbpp_eval())
    used = set(json.loads(USED_RECEIPT.read_text())["dev_ids"])
    used_text = {data.normalise_text(p.user_text) for p in train if p.key in used}
    fresh = sorted((p for p in train if p.key not in used and data.normalise_text(p.user_text) not in used_text), key=lambda p: p.key)
    random.Random(FRESH_SEED).shuffle(fresh)
    return fresh


def loop(tier: Any, p: Any, k: int, repairs: int, wrapper: bool) -> dict:
    """Stage A's loop (same prompts, indices and order), returning the accepted candidate itself."""
    greedy, calls, seconds = None, 0, 0.0

    def step(messages: list, idx: int, sample: bool) -> dict:
        nonlocal calls, seconds
        a = tier.attempt(p, messages, idx, sample)
        calls, seconds = calls + 1, seconds + a["seconds"]
        return a

    def accepted(a: dict) -> bool:
        return a["visible"] and (a["wrapper_ok"] or not wrapper)

    def done(a: dict | None) -> dict:
        return {"accepted": a, "calls": calls, "seconds": seconds}

    for idx in range(k):
        a = step(p.messages, idx, idx > 0)
        greedy = greedy or a
        if accepted(a):
            return done(a)
    last = greedy
    for r in range(1, repairs + 1):
        a = step(gl.repair_messages(p.messages, last["code"], last["feedback"]), 100 + r, False)
        if accepted(a):
            return done(a)
        last = a
    return done(None)


def verify_arm(tier: Any, p: Any, k: int, repairs: int, wrapper: bool) -> dict:
    run = loop(tier, p, k, repairs, wrapper)
    a = run["accepted"]
    row: dict[str, Any] = {"accepted": a is not None, "calls": run["calls"], "seconds": run["seconds"], "extra_calls": 0, "extra_seconds": 0.0}
    if a is None:
        return row
    second = None
    for j in range(EXTRA_DRAWS):
        s = tier.attempt(p, p.messages, EXTRA_IDX + j, True)
        row["extra_calls"] += 1
        row["extra_seconds"] += s["seconds"]
        if s["visible"] and (s["wrapper_ok"] or not wrapper):
            second = s["code"]
            break
    args = (p.user_text, p.visible_tests[0], p.setup)
    b = layer.property_check(a["code"], *args)
    diff = layer.differential_check(a["code"], second, *args)
    ab = layer.combine([b, diff])
    row.update(hidden=a["hidden"], code=a["code"], second_code=second, second_identical=second == a["code"],
               b=[b.status, b.reason[:80]], a=[diff.status, diff.reason[:80]], ab=[ab.status, ab.reason[:80]])
    return row


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    if not n:
        return None
    ph, z2 = k / n, z * z
    mid, half = ph + z2 / (2 * n), z * math.sqrt(ph * (1 - ph) / n + z2 / (4 * n * n))
    return [(mid - half) / (1 + z2 / n), (mid + half) / (1 + z2 / n)]


def summarise(rows: list[dict], endpoint: str) -> dict:
    ver = [r for r in rows if r["accepted"] and (endpoint == "visible" or r[endpoint][0] == layer.VERIFIED)]
    false = sum(not r["hidden"] for r in ver)
    return {"n": len(rows), "visible_pass_at_1": sum(r["accepted"] for r in rows) / len(rows), "verified": len(ver), "false_verified": false,
            "false_verified_rate": false / len(ver) if ver else None, "false_verified_wilson95": wilson(false, len(ver)),
            "true_verified": len(ver) - false,
            "second_identical_among_verified": sum(bool(r.get("second_identical")) for r in ver)}


def decide(candidate: dict, control: dict, limit: float) -> str:
    """Stage A's two guards with unchanged thresholds, plus a floor on VERIFIED so that verifying nothing cannot pass."""
    if candidate["verified"] < MIN_VERIFIED:
        return "INCONCLUSIVE_TOO_FEW_VERIFIED"
    ok = candidate["visible_pass_at_1"] >= control["visible_pass_at_1"] - 0.01 and candidate["false_verified_rate"] <= limit
    return "PASS" if ok else "FAIL"


def measure(client: Any, problems: list, policy: Any, log: Any = print) -> dict:
    cfg = {"1.5b": (policy.k_initial_samples_15b, policy.max_repair_rounds_15b, policy.max_false_verified_rate_15b),
           "3b": (policy.k_initial_samples_3b, policy.max_repair_rounds_3b, policy.max_false_verified_rate_3b),
           "7b": (policy.k_initial_samples_7b, policy.max_repair_rounds_7b, policy.max_false_verified_rate_7b)}
    tiers, per_problem = {}, {p.key: {"key": p.key} for p in problems}
    for name in TIERS:
        tier = stage_a.Tier(client, name)
        control, cand = [], []
        for i, p in enumerate(problems):
            control.append(verify_arm(tier, p, stage_a.BASE_K, stage_a.BASE_REPAIRS, False))
            cand.append(verify_arm(tier, p, cfg[name][0], cfg[name][1], True))
            per_problem[p.key][name] = {"control": control[-1], "candidate": cand[-1]}
            if (i + 1) % 16 == 0:
                log(f"{name}: {i + 1}/{len(problems)}")
        client.unload(gl.TIER_MODELS[name])
        tiers[name] = {e: {"control": summarise(control, e), "candidate": summarise(cand, e), "limit": cfg[name][2]} for e in ENDPOINTS}
        for e in ENDPOINTS:
            tiers[name][e]["decision"] = decide(tiers[name][e]["candidate"], tiers[name][e]["control"], cfg[name][2])
    return {"tiers": tiers, "primary_endpoint": PRIMARY,
            "primary_pass": all(t[PRIMARY]["decision"] == "PASS" for t in tiers.values()), "per_problem": list(per_problem.values())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ollama-url", default=oll.DEFAULT_URL)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--owner-t4-go", action="store_true")
    ap.add_argument("--fake", action="store_true", help="CPU wiring check against e16_fake_ollama (no GPU, no lease; not evidence)")
    ap.add_argument("--fake-problems", type=int, default=8)
    a = ap.parse_args(argv)

    policy = judge._load_candidate_policy(HERE / "gwaya_escalation_policy.py")
    hostile = judge.run_hostile_gwaya_audit_guard()
    if not hostile["guard_passed"]:
        raise SystemExit("hostile AST guard failed")
    if not stage_a.gate_mod.gate_available():
        raise SystemExit("sandbox gate unavailable")
    if hashlib.sha256(Path(layer.__file__).read_bytes()).hexdigest() != LAYER_SHA256:
        raise SystemExit("gwaya_property_layer.py differs from the pre-registered layer")
    problems = fresh_problems()
    ids = [p.key for p in problems]
    ids_sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    if len(ids) != N_FRESH or ids_sha != FRESH_IDS_SHA256:
        raise SystemExit(f"fresh set differs from the pre-registration: n={len(ids)} sha256={ids_sha}")
    dirty = bool(stage_a.git("status", "--porcelain", "--", "scripts", "src", "third_party"))
    if dirty and not a.fake:
        raise SystemExit("scripts/, src/ or third_party/ has uncommitted changes")
    receipt: dict[str, Any] = {
        "schema": "hivemind.autoresearch_verify.gw_h1_h2.verifier_confirmation.v1", "mode": "fake-selfcheck" if a.fake else "t4-confirmation",
        "policy": policy.to_dict(), "split": "mbpp-train-decontaminated minus Stage-A dev_ids", "seed": FRESH_SEED, "ids_sha256": ids_sha,
        "runner_commit": stage_a.git("rev-parse", "HEAD"), "runner_dirty": dirty, "hostile_block_rate": hostile["block_rate"],
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }

    if a.fake:
        from e16_fake_ollama import FakeOllama  # noqa: PLC0415
        problems = problems[: a.fake_problems]
        fake = FakeOllama({p.user_text: p.reference for p in problems})
        url = fake.start()
        try:
            receipt.update(measure(oll.Client(url), problems, policy))
        finally:
            fake.stop()
    else:
        if not a.owner_t4_go:
            raise SystemExit("refusing to use the T4 without --owner-t4-go")
        if a.receipt.exists():
            raise SystemExit(f"{a.receipt} exists: one confirmation run only")
        client = oll.Client(a.ollama_url)
        foreign = [m["name"] for m in client.ps() if m["name"] not in gl.TIER_MODELS.values()]
        if foreign:
            raise SystemExit(f"another model is resident ({foreign}); not evicting it")
        free = judge.probe_free_vram_mib()
        if free is None or free < judge.T4_MIN_FREE_VRAM_MIB + 6000:
            raise SystemExit(f"not enough free VRAM for the 7b tier above the floor: {free} MiB")
        holder = "hivemind-gwh12-confirm"
        got = subprocess.run([sys.executable, str(stage_a.SHARED_LEASE), "acquire", "--holder", holder, "--purpose", "GW-H1/H2 verifier confirmation",
                              "--ttl", str(LEASE_TTL_S), "--pid", str(os.getpid())], capture_output=True, text=True)
        if got.returncode != 0:
            raise SystemExit(f"shared GPU lease refused: {got.stdout}{got.stderr}")
        lease = stage_a.hm_lease.Lease()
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
            subprocess.run([sys.executable, str(stage_a.SHARED_LEASE), "release", "--holder", holder], check=False)
        receipt["free_vram_after_mib"] = judge.probe_free_vram_mib()

    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    receipt["receipt_sha256"] = judge.canonical_sha256(receipt)
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"tiers": receipt["tiers"], "primary_pass": receipt["primary_pass"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
