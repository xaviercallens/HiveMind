#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""GW-H1/H2 verifier confirmation v2 on the 243 (minus text duplicates) MBPP ``full/test`` problems outside ``sanitized/test``.

Pre-registration: ``docs/E_GWH12_VERIFIER_CONFIRMATION_V2_PREREGISTRATION.md``.  Reuses the v1 runner (imported, not edited) and
Stage A's loop, tiers and gates.  Differences from v1: VERIFIED := differential testing (A) on every tier, B dropped; per-tier
policy (1.5b/3b: the candidate policy, 7b: the E16 loop); 1.5b needs agreement of THREE distinct accepted candidates, the other tiers two;
a second/third candidate that is the same program as an earlier one is not agreement; resumable; hard stop.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gwh12_confirm_v1", HERE / "run_gwh12_verifier_confirmation.py")
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)

stage_a, layer, gl, oll, data, judge = v1.stage_a, v1.layer, v1.gl, v1.oll, v1.data, v1.judge
REPO_ROOT, TIERS = v1.REPO_ROOT, v1.TIERS
PREREG = REPO_ROOT / "docs/E_GWH12_VERIFIER_CONFIRMATION_V2_PREREGISTRATION.md"
USED_RECEIPTS = (v1.USED_RECEIPT, REPO_ROOT / "artifacts/experiments/E_AUTORESEARCH_GWH12_VERIFIER_CONFIRMATION_T4.json")
FULL_TEST = "full/test-00000-of-00001.parquet"
FRESH_SEED = 20261222
FRESH_IDS_SHA256 = "c4b02065c63807e3aef1137befeb68e1f3d670453f9b3ec55f637ea0b478b7bf"
N_FRESH = 241
LAYER_SHA256 = v1.LAYER_SHA256
EXTRA_IDX = v1.EXTRA_IDX
NEED = {"1.5b": 2, "3b": 1, "7b": 1}  # further accepted, distinct candidates that must agree with the first
MIN_VERIFIED = v1.MIN_VERIFIED
ENDPOINTS = ("visible", "a")
PRIMARY = "a"
SCHEMA = "hivemind.autoresearch_verify.gw_h1_h2.verifier_confirmation_v2.v1"


class HardStop(Exception):
    """The hard-stop time passed; the checkpoint is kept, no receipt is written."""


# ---------------------------------------------------------------- the fresh set
def used_ids() -> set[str]:
    """Keys of every problem that Stage A, the v1 confirmation or E16 (sanitized/test) put through a model."""
    used = {p.key for p in data.load_mbpp_eval()}
    used |= set(json.loads(USED_RECEIPTS[0].read_text())["dev_ids"])
    used |= {r["key"] for r in json.loads(USED_RECEIPTS[1].read_text())["per_problem"]}
    return used


def refuse_used(ids: list[str], used: set[str]) -> None:
    hit = sorted(set(ids) & used)
    if hit:
        raise SystemExit(f"problem(s) already used by E16, Stage A or the v1 confirmation: {hit[:5]}")


def fresh_problems() -> list:
    full = data._read(data.MBPP_REPO, FULL_TEST)  # noqa: SLF001
    allp = [data._mbpp_problem(r, "mbpp-full-test", "text") for _, r in full.iterrows()]  # noqa: SLF001
    san = data.load_mbpp_eval()
    san_ids = {p.task_id for p in san}
    used = used_ids()
    by_id = {p.task_id: p for p in allp}
    seen_text = {data.normalise_text(p.user_text) for p in san} | {data.normalise_text(by_id[t].user_text) for t in san_ids if t in by_id}
    seen_text |= {data.normalise_text(p.user_text) for p in data.load_mbpp_train() if p.key in used}
    fresh = sorted((p for p in allp if p.task_id not in san_ids and data.normalise_text(p.user_text) not in seen_text), key=lambda p: p.task_id)
    random.Random(FRESH_SEED).shuffle(fresh)
    refuse_used([p.key for p in fresh], used)
    return fresh


def ids_sha(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


# ---------------------------------------------------------------- agreement
def program_key(code: str) -> str:
    """Two samples are the same program if their ASTs are equal (comments and layout do not make a different candidate)."""
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return "text:" + code.strip()


def draw_agreeing(tier: Any, p: Any, wrapper: bool, first: str, need: int) -> dict:
    """Up to 3*need further samples (indices 200..) from the original prompt; keep those that are accepted AND a different program from
    the first candidate and from each other.  Identical programs are skipped (they are not agreement) and use up a draw."""
    seen, got = {program_key(first)}, []
    out = {"codes": got, "calls": 0, "seconds": 0.0, "identical_skipped": 0, "not_accepted": 0}
    for j in range(3 * need):
        if len(got) == need:
            break
        s = tier.attempt(p, p.messages, EXTRA_IDX + j, True)
        out["calls"] += 1
        out["seconds"] += s["seconds"]
        if not (s["visible"] and (s["wrapper_ok"] or not wrapper)):
            out["not_accepted"] += 1
        elif program_key(s["code"]) in seen:
            out["identical_skipped"] += 1
        else:
            seen.add(program_key(s["code"]))
            got.append(s["code"])
    return out


def agreement(first: str, others: list[str], need: int, prompt: str, visible: str, setup: str) -> Any:
    """A: VERIFIED only if ``need`` distinct accepted candidates exist and each agrees with the first on the generated inputs."""
    if len(others) < need:
        return layer.LayerResult(layer.AUDITED, f"only {len(others)} of {need} further distinct accepted candidates")
    return layer.combine([layer.differential_check(first, o, prompt, visible, setup) for o in others])


def verify_arm(tier: Any, p: Any, k: int, repairs: int, wrapper: bool, need: int) -> dict:
    run = v1.loop(tier, p, k, repairs, wrapper)
    a = run["accepted"]
    row: dict[str, Any] = {"accepted": a is not None, "calls": run["calls"], "seconds": run["seconds"], "extra_calls": 0, "extra_seconds": 0.0}
    if a is None:
        return row
    d = draw_agreeing(tier, p, wrapper, a["code"], need)
    res = agreement(a["code"], d["codes"], need, p.user_text, p.visible_tests[0], p.setup)
    row.update(extra_calls=d["calls"], extra_seconds=d["seconds"], hidden=a["hidden"], code=a["code"], others=d["codes"],
               identical_skipped=d["identical_skipped"], a=[res.status, res.reason[:80]])
    return row


# ---------------------------------------------------------------- summaries and decisions
def arm_cfg(policy: Any) -> dict:
    """(k, repairs, wrapper) of the control (E16 loop) and candidate arm per tier.  7b keeps the E16 loop: its candidate arm IS the control."""
    base = (stage_a.BASE_K, stage_a.BASE_REPAIRS, False)
    return {"1.5b": (base, (policy.k_initial_samples_15b, policy.max_repair_rounds_15b, True), policy.max_false_verified_rate_15b),
            "3b": (base, (policy.k_initial_samples_3b, policy.max_repair_rounds_3b, True), policy.max_false_verified_rate_3b),
            "7b": (base, base, policy.max_false_verified_rate_7b)}


def tier_seconds(row: dict) -> float:
    return row["seconds"] + row["extra_seconds"]


def ladder_summary(per_problem: list[dict], order: tuple[str, ...]) -> dict:
    """What a user gets: escalate up the tiers (candidate arm) until a tier is VERIFIED; cost accumulates.  Reported only."""
    verified = false = 0
    secs = 0.0
    used = {t: 0 for t in order}
    for pr in per_problem:
        for t in order:
            r = pr[t]["candidate"]
            secs += tier_seconds(r)
            used[t] += 1
            if r["accepted"] and r["a"][0] == layer.VERIFIED:
                verified += 1
                false += not r["hidden"]
                break
    n = len(per_problem)
    return {"tiers": list(order), "n": n, "verified": verified, "coverage": verified / n if n else None, "false_verified": false,
            "false_verified_rate": false / verified if verified else None, "false_verified_wilson95": v1.wilson(false, verified),
            "true_verified": verified - false, "gpu_seconds": round(secs, 1), "problems_reaching_tier": used}


def overall_verdict(tiers: dict) -> str:
    d = [t[PRIMARY]["decision"] for t in tiers.values()]
    if all(x == "PASS" for x in d):
        return "MET"
    return "NOT_MET" if any(x == "FAIL" for x in d) else "INCONCLUSIVE"


# ---------------------------------------------------------------- checkpoint
class Checkpoint:
    def __init__(self, path: Path, header: dict) -> None:
        self.path, self.rows = path, {}
        if path.exists():
            lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if not lines or lines[0].get("header") != header:
                raise SystemExit(f"{path} belongs to a different run (header differs); not resuming")
            self.rows = {(r["tier"], r["key"]): r for r in lines[1:]}
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"header": header}) + "\n")

    def add(self, tier: str, key: str, control: dict, candidate: dict) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps({"tier": tier, "key": key, "control": control, "candidate": candidate}) + "\n")
        self.rows[(tier, key)] = {"control": control, "candidate": candidate}


def measure(client: Any, problems: list, policy: Any, ckpt: Checkpoint, hard_stop: datetime | None = None, log: Any = print, guard: Any = None) -> dict:
    cfg = arm_cfg(policy)
    tiers, per_problem = {}, {p.key: {"key": p.key} for p in problems}
    for name in TIERS:
        tier = stage_a.Tier(client, name)
        (ck, cr, cw), (kk, kr, kw), limit = cfg[name]
        control, cand = [], []
        for i, p in enumerate(problems):
            done = ckpt.rows.get((name, p.key))
            if done is None:
                if hard_stop is not None and datetime.now(timezone.utc) >= hard_stop:
                    raise HardStop(f"hard stop reached in tier {name} at problem {i}/{len(problems)}")
                if guard is not None:
                    guard()  # raises HardStop when the VRAM headroom is gone
                c = verify_arm(tier, p, ck, cr, cw, NEED[name])
                k = verify_arm(tier, p, kk, kr, kw, NEED[name])
                ckpt.add(name, p.key, c, k)
            else:
                c, k = done["control"], done["candidate"]
            control.append(c)
            cand.append(k)
            per_problem[p.key][name] = {"control": c, "candidate": k}
            if (i + 1) % 16 == 0:
                log(f"{name}: {i + 1}/{len(problems)}")  # progress only; no rates are printed before the run is complete
        client.unload(gl.TIER_MODELS[name])
        tiers[name] = {e: {"control": v1.summarise(control, e), "candidate": v1.summarise(cand, e), "limit": limit} for e in ENDPOINTS}
        for e in ENDPOINTS:
            tiers[name][e]["decision"] = v1.decide(tiers[name][e]["candidate"], tiers[name][e]["control"], limit)
    rows = list(per_problem.values())
    return {"tiers": tiers, "primary_endpoint": PRIMARY, "verdict": overall_verdict(tiers), "primary_pass": overall_verdict(tiers) == "MET",
            "ladder_from_1.5b": ladder_summary(rows, TIERS), "ladder_from_3b": ladder_summary(rows, ("3b", "7b")),
            "seven_b_alone": ladder_summary(rows, ("7b",)), "per_problem": rows}


def make_fake(problems: list) -> Any:
    from e16_fake_ollama import FakeOllama  # noqa: PLC0415

    class DistinctSamples(FakeOllama):
        """Sampled (T > 0) correct answers get a distinct harmless module-level constant, so that agreement between different programs is exercised."""

        def _answer(self, model: str, content: str, temperature: float, seed: int) -> str:
            text = super()._answer(model, content, temperature, seed)
            if temperature > 0 and text.startswith("```python\n"):
                text = text.replace("```python\n", f"```python\n_V = {seed}\n", 1)
            return text

    return DistinctSamples({p.user_text: p.reference for p in problems})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ollama-url", default=oll.DEFAULT_URL)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--owner-t4-go", action="store_true")
    ap.add_argument("--hard-stop-utc", help="ISO time (UTC), required for a T4 run: no new problem is started after it; the run stays resumable")
    ap.add_argument("--fake", action="store_true", help="CPU wiring check against e16_fake_ollama (no GPU, no lease; not evidence)")
    ap.add_argument("--fake-problems", type=int, default=6)
    a = ap.parse_args(argv)

    policy = judge._load_candidate_policy(HERE / "gwaya_escalation_policy.py")  # noqa: SLF001
    hostile = judge.run_hostile_gwaya_audit_guard()
    if not hostile["guard_passed"]:
        raise SystemExit("hostile AST guard failed")
    if not stage_a.gate_mod.gate_available():
        raise SystemExit("sandbox gate unavailable")
    if hashlib.sha256(Path(layer.__file__).read_bytes()).hexdigest() != LAYER_SHA256:
        raise SystemExit("gwaya_property_layer.py differs from the pre-registered layer")
    hard_stop = None
    if a.hard_stop_utc:
        hard_stop = datetime.fromisoformat(a.hard_stop_utc)
        hard_stop = hard_stop if hard_stop.tzinfo else hard_stop.replace(tzinfo=timezone.utc)
    if not a.fake and (hard_stop is None or hard_stop <= datetime.now(timezone.utc)):
        raise SystemExit("--hard-stop-utc is required for a T4 run and must be in the future")
    problems = fresh_problems()
    ids = [p.key for p in problems]
    sha = ids_sha(ids)
    if len(ids) != N_FRESH or sha != FRESH_IDS_SHA256:
        raise SystemExit(f"fresh set differs from the pre-registration: n={len(ids)} sha256={sha}")
    dirty = bool(stage_a.git("status", "--porcelain", "--", "scripts", "src", "third_party", str(PREREG.relative_to(REPO_ROOT))))
    if dirty and not a.fake:
        raise SystemExit("scripts/, src/, third_party/ or the pre-registration has uncommitted changes")
    if not a.fake and not PREREG.exists():
        raise SystemExit("pre-registration missing")
    if a.receipt.exists():
        raise SystemExit(f"{a.receipt} exists: one confirmation run only")
    commit = stage_a.git("rev-parse", "HEAD")
    header = {"schema": SCHEMA, "ids_sha256": sha, "layer_sha256": LAYER_SHA256, "runner_commit": commit, "policy": policy.to_dict(),
              "mode": "fake-selfcheck" if a.fake else "t4-confirmation"}
    ckpt = Checkpoint(a.receipt.with_name(a.receipt.name + ".partial.jsonl"), header)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "mode": header["mode"], "policy": policy.to_dict(), "split": "mbpp full/test minus sanitized/test minus text duplicates",
        "seed": FRESH_SEED, "ids": ids, "ids_sha256": sha, "layer_sha256": LAYER_SHA256, "need": NEED, "runner_commit": commit, "runner_dirty": dirty,
        "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest() if PREREG.exists() else None, "hostile_block_rate": hostile["block_rate"],
        "started_utc": datetime.now(timezone.utc).isoformat(), "resumed_rows": len(ckpt.rows),
    }

    if a.fake:
        problems = problems[: a.fake_problems]
        fake = make_fake(problems)
        url = fake.start()
        try:
            receipt.update(measure(oll.Client(url), problems, policy, ckpt, hard_stop))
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
        holder = "hivemind-gwh12-confirm-v2"
        ttl = int((hard_stop - datetime.now(timezone.utc)).total_seconds()) + 600
        got = subprocess.run([sys.executable, str(stage_a.SHARED_LEASE), "acquire", "--holder", holder, "--purpose", "GW-H1/H2 verifier confirmation v2",
                              "--ttl", str(ttl), "--pid", str(os.getpid())], capture_output=True, text=True)
        if got.returncode != 0:
            raise SystemExit(f"shared GPU lease refused: {got.stdout}{got.stderr}")
        lease = stage_a.hm_lease.Lease()
        try:
            if not lease.try_acquire({"holder": holder, "pid": os.getpid()}):
                raise SystemExit("HiveMind T4 lease is held")
            receipt["free_vram_before_mib"] = free
            def vram_guard() -> None:
                f = judge.probe_free_vram_mib()
                if f is None or f < judge.T4_MIN_FREE_VRAM_MIB:
                    raise HardStop(f"free VRAM {f} MiB is below the {judge.T4_MIN_FREE_VRAM_MIB} MiB floor")

            receipt.update(measure(client, problems, policy, ckpt, hard_stop, log=lambda m: print(m, flush=True), guard=vram_guard))
        except HardStop as e:
            print(f"STOPPED: {e}; {len(ckpt.rows)} rows kept in {ckpt.path}; no receipt (resume with the same command)", flush=True)
            return 3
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
    print(json.dumps({"verdict": receipt["verdict"], "tiers": {t: {e: v[e]["decision"] for e in ENDPOINTS} for t, v in receipt["tiers"].items()},
                      "ladder_from_1.5b": receipt["ladder_from_1.5b"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
