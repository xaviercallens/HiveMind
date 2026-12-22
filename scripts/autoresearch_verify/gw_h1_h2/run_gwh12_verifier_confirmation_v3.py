#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""GW-H1/H2 verifier confirmation v3 (GWAYA, HumanEval): 3b alone, 7b alone and the ladder 3b -> 7b on the frozen 160-problem split.

Pre-registration: ``docs/E_GWH12_VERIFIER_CONFIRMATION_V3_PREREGISTRATION.md``.  The v2 runner is imported, never edited: its
``verify_arm`` (loop + judge A), ``draw_agreeing``, ``agreement``, ``arm_cfg``, ``ladder_summary`` and ``Checkpoint`` are reused as they are.

Differences from v2 (all from the pre-registration):
* problems come from ``artifacts/experiments/GWAYA_V3_HUMANEVAL_SPLIT.json`` (sha256 frozen below), with its frozen ``setup``, visible
  assert and hidden verdict; no control arm; only the 3b and 7b tiers (per-tier policy unchanged from v2, need = 1 on both);
* three gating configurations computed from the same rows; one integer guard ``1000 * false <= 75 * VERIFIED`` and one floor VERIFIED >= 70;
* reported-only metrics (ACC, paired-bootstrap Delta ACC ladder vs 7b, Wilson intervals, visible-only, retained) never gate;
* an exploratory 14b arm, never gating, written to its own receipt only after the gating receipt exists.

Modes: ``--fake`` (CPU wiring check against the in-process fake Ollama; not evidence), ``--canonical-check`` (the 160 canonical solutions
through the E15 sandbox; no model), and the T4 run (``--owner-t4-go``; owner go required, never run by tests).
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
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gwh12_confirm_v2", HERE / "run_gwh12_verifier_confirmation_v2.py")
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
_spec_split = importlib.util.spec_from_file_location("gwaya_v3_split", HERE / "prepare_humaneval_v3_split.py")
split_mod = importlib.util.module_from_spec(_spec_split)
_spec_split.loader.exec_module(split_mod)

v1, stage_a, layer, gl, oll, data, judge = v2.v1, v2.stage_a, v2.layer, v2.gl, v2.oll, v2.data, v2.judge
REPO_ROOT = v2.REPO_ROOT
PREREG = REPO_ROOT / "docs/E_GWH12_VERIFIER_CONFIRMATION_V3_PREREGISTRATION.md"
SPLIT_FILE = REPO_ROOT / "artifacts/experiments/GWAYA_V3_HUMANEVAL_SPLIT.json"
SPLIT_SHA256 = "03aececdfd3727fbed902103bcdec42e04741ebfbb2fe70d8445c64ee3f1b8eb"
IDS_SHA256 = "a3545e0cf0aed2ae4d018432bc70e3183230ba0a9c59701ad8662dba6c6bb8d9"
PARQUET_SHA256 = "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"
N_PROBLEMS = 160
LAYER_SHA256 = v2.LAYER_SHA256
TIERS = ("3b", "7b")
NEED = {t: v2.NEED[t] for t in TIERS}  # 1 further accepted, distinct candidate on both tiers
CONFIGS = {"3b_alone": ("3b",), "7b_alone": ("7b",), "ladder_3b_7b": ("3b", "7b")}
FLOOR = 70  # VERIFIED >= FLOOR, else INCONCLUSIVE
GUARD_NUM, GUARD_DEN = 75, 1000  # PASS iff GUARD_DEN * false <= GUARD_NUM * VERIFIED  (FV <= 7.5 %)
BOOT_N, BOOT_SEED = 10_000, 20261223
MIN_FREE_START_MIB = 10_300  # prereg section 11.3
MIN_HARD_STOP_LEAD_S = 2 * 3600  # prereg section 12: a fresh T4 start needs a hard stop >= 2 h ahead
MIN_FREE_MIB = judge.T4_MIN_FREE_VRAM_MIB  # 4,300 MiB, AGENTS.md
MODEL_14B, MIN_FREE_START_14B_MIB, MAX_14B_HOURS = "qwen2.5-coder:14b", 9_458 + 4_300, 3
LEASE_HOLDER = "gwaya-v3"
SCHEMA = "hivemind.autoresearch_verify.gw_h1_h2.verifier_confirmation_v3.v1"
SCHEMA_14B = "hivemind.autoresearch_verify.gw_h1_h2.verifier_confirmation_v3.exploratory_14b.v1"
HardStop = v2.HardStop


# ---------------------------------------------------------------- the frozen problem set
def load_split(path: Path = SPLIT_FILE) -> dict:
    """Refuse any file whose sha256 is not the pre-registered one, or whose ids differ from the frozen list."""
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != SPLIT_SHA256:
        raise SystemExit(f"problem file {path} has sha256 {sha}, not the pre-registered {SPLIT_SHA256}; refusing")
    split = json.loads(raw)
    ids = [p["task_id"] for p in split["problems"]]
    if len(ids) != N_PROBLEMS or len(set(ids)) != N_PROBLEMS or v2.ids_sha(ids) != IDS_SHA256:
        raise SystemExit("problem ids differ from the pre-registration")
    return split


def make_problem(rec: dict) -> Any:
    """``e15_data.Problem`` as section 11.2: visible = [visible assert], all = [hidden verdict], setup = the frozen per-problem setup."""
    p = data.Problem(key=rec["task_id"], source="humaneval-v3", task_id=rec["task_id"], user_text=rec["prompt"], visible_tests=[rec["visible_assert"]],
                     all_tests=[rec["hidden_verdict_test"]], setup=rec["setup"], entry_point=rec["entry_point"])
    p.messages = data.build_messages(rec["prompt"], rec["visible_assert"])
    return p


def problems_from(split: dict) -> list:
    return [make_problem(r) for r in split["problems"]]


def refuse_unknown_ids(ids: list[str], split: dict) -> None:
    known = {p["task_id"] for p in split["problems"]}
    bad = sorted(set(ids) - known)
    if bad:
        raise SystemExit(f"problem id(s) outside the frozen split: {bad[:5]}")


def canonical_solutions(split: dict) -> dict[str, str]:
    """task_id -> prompt + canonical_solution, from the cached parquet (never downloaded; sha256 checked).  CPU modes only."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    src = split_mod.cached_parquet()
    if split_mod.sha256_hex(src.read_bytes()) != PARQUET_SHA256 or split["source"]["parquet_sha256"] != PARQUET_SHA256:
        raise SystemExit("HumanEval parquet differs from the pre-registered source")
    import pandas as pd  # noqa: PLC0415

    by_id = {str(r["task_id"]): r for _, r in pd.read_parquet(src).iterrows()}
    out = {}
    for rec in split["problems"]:
        r = by_id[rec["task_id"]]
        if str(r["prompt"]) != rec["prompt"]:
            raise SystemExit(f"prompt of {rec['task_id']} differs from the frozen split")
        out[rec["task_id"]] = str(r["prompt"]) + str(r["canonical_solution"])
    return out


# ---------------------------------------------------------------- decisions (integers only)
def guard_pass(verified: int, false: int) -> bool:
    return GUARD_DEN * false <= GUARD_NUM * verified


def decide(verified: int, false: int) -> str:
    if verified < FLOOR:
        return "INCONCLUSIVE"
    return "PASS" if guard_pass(verified, false) else "FAIL"


def overall_verdict(decisions: dict[str, str], complete: bool) -> str:
    """ABORTED takes precedence (an incomplete measurement is a stop, not a verdict), then NOT_MET, INCONCLUSIVE, MET."""
    if not complete:
        return "ABORTED"
    d = list(decisions.values())
    if any(x == "FAIL" for x in d):
        return "NOT_MET"
    if any(x == "INCONCLUSIVE" for x in d):
        return "INCONCLUSIVE"
    return "MET" if d and all(x == "PASS" for x in d) else "INCONCLUSIVE"


# ---------------------------------------------------------------- configurations and reported metrics
def is_verified(r: dict, endpoint: str) -> bool:
    return bool(r["accepted"]) and (endpoint == "visible" or r["a"][0] == layer.VERIFIED)


def config_outcomes(per_problem: list[dict], order: tuple[str, ...], endpoint: str) -> list[dict]:
    """Per problem: the row a user gets (first tier of ``order`` that is VERIFIED under ``endpoint``, else the last tier tried)."""
    out = []
    for pr in per_problem:
        secs = wall = 0.0
        got = None
        for t in order:
            r = pr[t]["candidate"]
            secs += v2.tier_seconds(r)
            wall += r.get("wall_s", 0.0)
            if is_verified(r, endpoint):
                got = (t, r)
                break
        out.append({"verified": got is not None, "correct": bool(got and got[1]["hidden"]), "tier": got[0] if got else None, "gpu_s": secs, "wall_s": wall})
    return out


def config_summary(per_problem: list[dict], order: tuple[str, ...], endpoint: str) -> dict:
    o = config_outcomes(per_problem, order, endpoint)
    n = len(o)
    ver = sum(x["verified"] for x in o)
    acc = sum(x["verified"] and x["correct"] for x in o)
    false = ver - acc
    return {"n": n, "verified": ver, "false_verified": false, "true_verified": acc,
            "false_verified_rate": false / ver if ver else None, "false_verified_wilson95": v1.wilson(false, ver),
            "coverage": ver / n if n else None, "coverage_wilson95": v1.wilson(ver, n), "acc": acc / n if n else None, "acc_wilson95": v1.wilson(acc, n),
            "gpu_seconds": round(sum(x["gpu_s"] for x in o), 1), "wall_seconds": round(sum(x["wall_s"] for x in o), 1)}


def paired_bootstrap(a: list[int], b: list[int], n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """Delta = mean(a) - mean(b) with problems resampled (paired); 95 % percentile interval.  Reported only."""
    n = len(a)
    if n == 0:
        return {"delta": None, "ci95": None, "n_boot": n_boot, "seed": seed}
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    stats = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]
    return {"delta": sum(d) / n, "ci95": [lo, hi], "n_boot": n_boot, "seed": seed, "method": "percentile, problems resampled with replacement"}


def tier_stats(rows: list[dict]) -> dict:
    n = len(rows)
    acc = [r for r in rows if r["accepted"]]
    return {"n": n, "visible_pass_at_1": len(acc) / n if n else None, "loop_calls": sum(r["calls"] for r in rows), "extra_calls": sum(r["extra_calls"] for r in rows),
            "same_program_draws": sum(r.get("identical_skipped", 0) for r in acc),
            "non_accepted_draws": sum(r["extra_calls"] - len(r.get("others", [])) - r.get("identical_skipped", 0) for r in acc),
            "gpu_seconds": round(sum(v2.tier_seconds(r) for r in rows), 1), "wall_seconds": round(sum(r.get("wall_s", 0.0) for r in rows), 1)}


def evaluate(per_problem: list[dict], n_expected: int) -> dict:
    """Gating decisions (judge A, ``ladder_summary``) plus every reported-only metric of section 5."""
    complete = len(per_problem) == n_expected and all(t in pr for pr in per_problem for t in TIERS)
    configs: dict[str, Any] = {}
    decisions: dict[str, str] = {}
    if complete:
        for name, order in CONFIGS.items():
            gate_counts = v2.ladder_summary(per_problem, order)
            a = config_summary(per_problem, order, "a")
            assert (a["verified"], a["false_verified"]) == (gate_counts["verified"], gate_counts["false_verified"])
            vis = config_summary(per_problem, order, "visible")
            decisions[name] = decide(gate_counts["verified"], gate_counts["false_verified"])
            configs[name] = {"tiers": list(order), "decision": decisions[name], "verified": gate_counts["verified"], "false_verified": gate_counts["false_verified"],
                             "guard": f"{GUARD_DEN}*{gate_counts['false_verified']} <= {GUARD_NUM}*{gate_counts['verified']}: {guard_pass(gate_counts['verified'], gate_counts['false_verified'])}",
                             "floor": FLOOR, "ladder_summary": gate_counts,
                             "reported_only": {"a": a, "visible_only": vis, "retained": (a["acc"] / vis["acc"]) if vis["acc"] else None}}
        lad = [int(x["verified"] and x["correct"]) for x in config_outcomes(per_problem, CONFIGS["ladder_3b_7b"], "a")]
        seven = [int(x["verified"] and x["correct"]) for x in config_outcomes(per_problem, CONFIGS["7b_alone"], "a")]
        delta = paired_bootstrap(lad, seven)
    else:
        delta = None
    tiers = {t: tier_stats([pr[t]["candidate"] for pr in per_problem if t in pr]) for t in TIERS}
    return {"verdict": overall_verdict(decisions, complete), "complete": complete, "n_expected": n_expected, "configurations": configs,
            "reported_only": {"delta_acc_ladder_minus_7b": delta, "tiers": tiers,
                              "note": "ACC, Delta ACC, Wilson intervals, visible-only, retained, pass@1 and timings never change a verdict (prereg section 7)"}}


# ---------------------------------------------------------------- measurement
def measure(client: Any, problems: list, policy: Any, ckpt: Any, hard_stop: datetime | None = None, log: Callable = print,
            guard: Callable[[], None] | None = None, loaded: set | None = None) -> list[dict]:
    """3b on all problems, then 7b on all problems (candidate arm only), one checkpoint row per (tier, problem).  Returns per-problem rows."""
    cfg = v2.arm_cfg(policy)
    loaded = set() if loaded is None else loaded
    per_problem = {p.key: {"key": p.key} for p in problems}
    for name in TIERS:
        tier = stage_a.Tier(client, name)
        k, repairs, wrapper = cfg[name][1]
        for i, p in enumerate(problems):
            done = ckpt.rows.get((name, p.key))
            if done is None:
                if hard_stop is not None and datetime.now(timezone.utc) >= hard_stop:
                    raise HardStop(f"hard stop reached in tier {name} at problem {i}/{len(problems)}")
                if guard is not None:
                    guard()  # raises HardStop (VRAM floor, foreign model)
                loaded.add(gl.TIER_MODELS[name])
                t0 = time.monotonic()
                row = v2.verify_arm(tier, p, k, repairs, wrapper, NEED[name])
                row["wall_s"] = round(time.monotonic() - t0, 3)
                ckpt.add(name, p.key, None, row)
            else:
                row = done["candidate"]
            per_problem[p.key][name] = {"candidate": row}
            if (i + 1) % 16 == 0:
                log(f"{name}: {i + 1}/{len(problems)}")  # counts only, no rates before the end
        if gl.TIER_MODELS[name] in loaded:
            client.unload(gl.TIER_MODELS[name])
    return list(per_problem.values())


# ---------------------------------------------------------------- T4 safety
def foreign_models(client: Any, ours: set) -> list[str]:
    return [m["name"] for m in client.ps() if m["name"] not in ours]


def preflight(client: Any, vram_probe: Callable[[], int | None], min_free: int) -> int:
    """Refuse to start if any model is resident (this run has loaded none yet) or free VRAM is below ``min_free``."""
    resident = foreign_models(client, set())
    if resident:
        raise SystemExit(f"model(s) resident that this run did not load ({resident}); not evicting them")
    free = vram_probe()
    if free is None or free < min_free:
        raise SystemExit(f"free VRAM {free} MiB < {min_free} MiB required at start")
    return free


def shared_lease_held() -> bool:
    """True iff ``gpu_lease.py status`` reports the shared lease held by this runner's holder."""
    got = subprocess.run([sys.executable, str(stage_a.SHARED_LEASE), "status"], capture_output=True, text=True)
    try:
        st = json.loads(got.stdout)
    except ValueError:
        return False
    return got.returncode == 0 and not st.get("free", True) and st.get("holder") == LEASE_HOLDER


def make_guard(client: Any, ours: set, vram_probe: Callable[[], int | None], lease_held: Callable[[], bool] | None = None) -> Callable[[], None]:
    def guard() -> None:
        if lease_held is not None and not lease_held():
            raise HardStop(f"the shared GPU lease is no longer held by {LEASE_HOLDER}")
        f = vram_probe()
        if f is None or f < MIN_FREE_MIB:
            raise HardStop(f"free VRAM {f} MiB is below the {MIN_FREE_MIB} MiB floor")
        foreign = foreign_models(client, ours)
        if foreign:
            raise HardStop(f"a model this run did not load is resident ({foreign})")
    return guard


class GpuLease:
    """Shared lease (``gpu_lease.py``) and the HiveMind T4 lease, both released on exit."""

    def __init__(self, purpose: str, ttl: int) -> None:
        self.purpose, self.ttl, self.hm = purpose, ttl, None

    def __enter__(self) -> "GpuLease":
        got = subprocess.run([sys.executable, str(stage_a.SHARED_LEASE), "acquire", "--holder", LEASE_HOLDER, "--purpose", self.purpose,
                              "--ttl", str(self.ttl), "--pid", str(os.getpid())], capture_output=True, text=True)
        if got.returncode != 0:
            raise SystemExit(f"shared GPU lease refused: {got.stdout}{got.stderr}")
        self.hm = stage_a.hm_lease.Lease()
        if not self.hm.try_acquire({"holder": LEASE_HOLDER, "pid": os.getpid()}):
            subprocess.run([sys.executable, str(stage_a.SHARED_LEASE), "release", "--holder", LEASE_HOLDER], check=False)
            raise SystemExit("HiveMind T4 lease is held")
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.hm is not None:
            self.hm.release()
        subprocess.run([sys.executable, str(stage_a.SHARED_LEASE), "release", "--holder", LEASE_HOLDER], check=False)


def unload_ours(client: Any, loaded: set) -> None:
    for model in sorted(loaded):
        try:
            client.unload(model)
        except oll.OllamaError:
            pass


def write_receipt(path: Path, receipt: dict) -> str:
    """Seal (``receipt_sha256`` over the canonical JSON without that field) and write with exclusive create: never overwrites."""
    receipt["receipt_sha256"] = judge.canonical_sha256(receipt)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(receipt, indent=1) + "\n")
    return receipt["receipt_sha256"]


def check_hard_stop_lead(hard_stop: datetime, resumed_rows: int, now: datetime | None = None) -> None:
    """A fresh start (no checkpoint rows) needs the hard stop at least 2 h ahead; a resume only needs it in the future."""
    now = now or datetime.now(timezone.utc)
    if hard_stop <= now:
        raise SystemExit("--hard-stop-utc must be in the future")
    if resumed_rows == 0 and (hard_stop - now).total_seconds() < MIN_HARD_STOP_LEAD_S:
        raise SystemExit("a fresh T4 start needs --hard-stop-utc at least 2 h ahead (prereg section 12)")


def parse_utc(s: str | None) -> datetime | None:
    if not s:
        return None
    t = datetime.fromisoformat(s)
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def dirty_tree() -> bool:
    return bool(stage_a.git("status", "--porcelain", "--", "scripts", "src", "third_party", str(PREREG.relative_to(REPO_ROOT))))


# ---------------------------------------------------------------- fake Ollama (CPU wiring only)
def make_fake(problems: list, split: dict, with_14b: bool = False) -> Any:
    """``v2.make_fake`` keyed on the stripped prompt (the user turn starts with ``prompt.strip()``); references = prompt + canonical solution."""
    refs = canonical_solutions(split)
    fake = v2.make_fake([type("P", (), {"user_text": p.user_text.strip(), "reference": refs[p.key]})() for p in problems])
    if with_14b:
        base = fake.tag_names
        fake.tag_names = lambda: [*base(), MODEL_14B]  # type: ignore[method-assign]
    return fake


# ---------------------------------------------------------------- canonical-solution control
def canonical_check(split: dict, log: Callable = print) -> dict:
    """Every canonical solution through the E15 sandbox gate (audit on, as ``Tier.attempt``): visible assert, hidden verdict, hidden asserts."""
    if not stage_a.gate_mod.gate_available():
        raise SystemExit("sandbox gate unavailable")
    refs = canonical_solutions(split)
    fails, n_vis = [], 0
    n_hid = n_asserts = 0
    for i, rec in enumerate(split["problems"]):
        code = refs[rec["task_id"]]
        g = stage_a.gate_mod.gate
        vis = g(code, [rec["visible_assert"]], rec["setup"], gl.GATE_TIMEOUT_S, gl.GATE_MEM_MB, True)
        hid = g(code, [rec["hidden_verdict_test"]], rec["setup"], gl.GATE_TIMEOUT_S, gl.GATE_MEM_MB, True)
        ha = g(code, list(rec["hidden_asserts"]), rec["setup"], gl.GATE_TIMEOUT_S, gl.GATE_MEM_MB, True)
        n_vis += vis.accepted
        n_hid += hid.accepted
        n_asserts += ha.accepted
        if not (vis.accepted and hid.accepted and ha.accepted):
            fails.append({"task_id": rec["task_id"], "visible": vis.verdict, "hidden_verdict": hid.verdict, "hidden_asserts": ha.verdict,
                          "error": (vis.test_error or hid.test_error or ha.test_error)[:200]})
        if (i + 1) % 40 == 0:
            log(f"canonical: {i + 1}/{len(split['problems'])}")
    n = len(split["problems"])
    return {"n": n, "visible_pass": n_vis, "hidden_verdict_pass": n_hid, "hidden_asserts_pass": n_asserts,
            "all_pass": n - len(fails), "failures": fails, "gate": "e15_gate.gate(audit=True), user-namespace sandbox", "split_sha256": SPLIT_SHA256}


# ---------------------------------------------------------------- exploratory 14b arm (never gating)
class _ModelClient:
    """Routes every chat to one model, so ``stage_a.Tier`` (which names models by tier) can drive 14b without being edited."""

    def __init__(self, client: Any, model: str) -> None:
        self.client, self.model = client, model

    def chat(self, model: str, *a: Any, **k: Any) -> Any:
        del model
        return self.client.chat(self.model, *a, **k)


def exploratory_problems(gating: dict, problems: list) -> list:
    """The problems the ladder 3b -> 7b did not VERIFY, in the section 3 order."""
    rows = {r["key"]: r for r in gating["per_problem"]}
    out = []
    for p in problems:
        if p.key not in rows:  # only in --fake, where the gating receipt covers a prefix of the order
            continue
        o = config_outcomes([rows[p.key]], CONFIGS["ladder_3b_7b"], "a")[0]
        if not o["verified"]:
            out.append(p)
    return out


def load_gating_receipt(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"the exploratory 14b arm runs only after the gating receipt exists ({path} missing)")
    rec = json.loads(path.read_text())
    sealed = rec.pop("receipt_sha256", None)
    if sealed is None or judge.canonical_sha256(rec) != sealed:
        raise SystemExit("gating receipt is not sealed or its sha256 does not match")
    if rec.get("split_sha256") != SPLIT_SHA256 or not rec.get("complete"):
        raise SystemExit("gating receipt is not a complete v3 receipt")
    rec["receipt_sha256"] = sealed
    return rec


def measure_14b(client: Any, problems: list, ckpt: Any, hard_stop: datetime, guard: Callable[[], None] | None, log: Callable = print) -> list[dict]:
    tier = stage_a.Tier(_ModelClient(client, MODEL_14B), "7b")
    k, repairs, wrapper = stage_a.BASE_K, stage_a.BASE_REPAIRS, False  # E16 loop, need = 1
    rows = []
    for i, p in enumerate(problems):
        done = ckpt.rows.get(("14b", p.key))
        if done is None:
            if datetime.now(timezone.utc) >= hard_stop:
                log(f"14b hard stop at {i}/{len(problems)}")
                break
            if guard is not None:
                guard()
            t0 = time.monotonic()
            row = v2.verify_arm(tier, p, k, repairs, wrapper, 1)
            row["wall_s"] = round(time.monotonic() - t0, 3)
            ckpt.add("14b", p.key, None, row)
        else:
            row = done["candidate"]
        rows.append({"key": p.key, "14b": {"candidate": row}})
    return rows


def run_14b(a: argparse.Namespace, split: dict, problems: list, policy: Any) -> int:
    gating = load_gating_receipt(a.receipt)
    if not a.fake and (gating.get("mode") != "t4-confirmation" or gating.get("n_expected") != N_PROBLEMS):
        raise SystemExit("the real 14b arm needs the sealed 160-problem T4 gating receipt, not a fake or partial one")
    out = a.receipt.with_name(a.receipt.stem + ".exploratory_14b.json")
    if out.exists():
        raise SystemExit(f"{out} exists: one exploratory run only")
    hard_stop = parse_utc(a.hard_stop_14b_utc)
    now = datetime.now(timezone.utc)
    if hard_stop is None or hard_stop <= now or (not a.fake and (hard_stop - now).total_seconds() > MAX_14B_HOURS * 3600):
        raise SystemExit(f"--hard-stop-14b-utc is required, in the future and at most {MAX_14B_HOURS} h ahead")
    todo = exploratory_problems(gating, problems)
    if a.fake:
        todo = todo[: a.fake_problems]
    header = {"schema": SCHEMA_14B, "gating_receipt_sha256": gating["receipt_sha256"], "split_sha256": SPLIT_SHA256, "runner_commit": stage_a.git("rev-parse", "HEAD"),
              "mode": "fake-selfcheck" if a.fake else "t4-exploratory"}
    ckpt = v2.Checkpoint(out.with_name(out.name + ".partial.jsonl"), header)
    loaded: set = set()
    if a.fake:
        fake = make_fake(todo, split, with_14b=True)
        url = fake.start()
        try:
            rows = measure_14b(oll.Client(url), todo, ckpt, hard_stop, None)
        finally:
            fake.stop()
    else:
        if not a.owner_t4_go:
            raise SystemExit("refusing to use the T4 without --owner-t4-go")
        client = oll.Client(a.ollama_url)
        free = preflight(client, judge.probe_free_vram_mib, MIN_FREE_START_14B_MIB)
        ttl = int((hard_stop - now).total_seconds()) + 600
        with GpuLease("GWAYA v3 exploratory 14b", ttl):
            loaded.add(MODEL_14B)
            try:
                rows = measure_14b(client, todo, ckpt, hard_stop, make_guard(client, loaded, judge.probe_free_vram_mib, shared_lease_held),
                                   log=lambda m: print(m, flush=True))
            except HardStop as e:
                print(f"14b STOPPED: {e}; rows kept in {ckpt.path}", flush=True)
                rows = [{"key": k[1], "14b": {"candidate": r["candidate"]}} for k, r in ckpt.rows.items()]
            finally:
                unload_ours(client, loaded)
        header["free_vram_before_mib"] = free
    s = config_summary(rows, ("14b",), "a") if rows else None
    receipt = {**header, "label": "EXPLORATORY - never gating, never changes the v3 verdict", "gating_verdict": gating["verdict"],
               "problems_eligible": len(todo), "problems_reached": len(rows), "summary_a": s, "per_problem": rows,
               "finished_utc": datetime.now(timezone.utc).isoformat()}
    sha = write_receipt(out, receipt)
    print(json.dumps({"exploratory_14b": out.name, "reached": len(rows), "eligible": len(todo), "receipt_sha256": sha}, indent=1))
    return 0


def rows_from_checkpoint(ckpt: Any, problems: list) -> list[dict]:
    out = []
    for p in problems:
        pr = {"key": p.key}
        for t in TIERS:
            if (t, p.key) in ckpt.rows:
                pr[t] = {"candidate": ckpt.rows[(t, p.key)]["candidate"]}
        if len(pr) > 1:
            out.append(pr)
    return out


def seal_aborted(path: Path, receipt: dict, ckpt: Any, problems: list) -> int:
    """Terminal: the measurement stopped before all problems of both tiers; report it as ABORTED (no configuration is decided)."""
    if not ckpt.rows:
        raise SystemExit(f"no checkpoint rows in {ckpt.path}; nothing to seal")
    rows = rows_from_checkpoint(ckpt, problems)
    ev = evaluate(rows, len(problems))
    if ev["complete"]:
        raise SystemExit("the checkpoint is complete: run the normal command to write the real receipt")
    receipt.update(ev)
    receipt["rows_measured"] = {t: sum(t in r for r in rows) for t in TIERS}
    receipt["per_problem"] = rows
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    sha = write_receipt(path, receipt)
    print(json.dumps({"verdict": receipt["verdict"], "rows_measured": receipt["rows_measured"], "receipt_sha256": sha}, indent=1))
    return 0


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None, *, _guard: Callable[[], None] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ollama-url", default=oll.DEFAULT_URL)
    ap.add_argument("--receipt", type=Path)
    ap.add_argument("--problems-file", type=Path, default=SPLIT_FILE)
    ap.add_argument("--owner-t4-go", action="store_true")
    ap.add_argument("--hard-stop-utc", help="ISO time (UTC), required for a T4 run: no new problem after it; resumable from the checkpoint")
    ap.add_argument("--fake", action="store_true", help="CPU wiring check against the fake Ollama (no GPU, no lease; not evidence)")
    ap.add_argument("--fake-problems", type=int, default=None)
    ap.add_argument("--canonical-check", action="store_true", help="CPU control: the 160 canonical solutions through the E15 sandbox (no model)")
    ap.add_argument("--exploratory-14b", action="store_true", help="never gating; only after the gating receipt exists")
    ap.add_argument("--hard-stop-14b-utc")
    ap.add_argument("--seal-aborted", action="store_true",
                    help="terminal: write an ABORTED receipt from an incomplete checkpoint (same header required); the run can no longer be resumed")
    a = ap.parse_args(argv)

    split = load_split(a.problems_file)
    problems = problems_from(split)
    if a.canonical_check:
        res = canonical_check(split)
        print(json.dumps(res, indent=1))
        return 0 if res["all_pass"] == res["n"] else 1
    if a.receipt is None:
        raise SystemExit("--receipt is required")
    if a.fake_problems is not None and not a.fake:
        raise SystemExit("--fake-problems only with --fake (a T4 run is always the 160 problems)")
    hard_stop = parse_utc(a.hard_stop_utc)
    if not a.exploratory_14b and not a.seal_aborted:
        if not a.fake and (hard_stop is None or hard_stop <= datetime.now(timezone.utc)):
            raise SystemExit("--hard-stop-utc is required for a T4 run and must be in the future")
        if not a.fake and not a.owner_t4_go:
            raise SystemExit("refusing to use the T4 without --owner-t4-go")
    if not a.exploratory_14b and a.receipt.exists():
        raise SystemExit(f"{a.receipt} exists: one confirmation run only; not overwriting")

    policy = judge._load_candidate_policy(HERE / "gwaya_escalation_policy.py")  # noqa: SLF001
    hostile = judge.run_hostile_gwaya_audit_guard()
    if not hostile["guard_passed"]:
        raise SystemExit("hostile AST guard failed")
    if not stage_a.gate_mod.gate_available():
        raise SystemExit("sandbox gate unavailable")
    if hashlib.sha256(Path(layer.__file__).read_bytes()).hexdigest() != LAYER_SHA256:
        raise SystemExit("gwaya_property_layer.py differs from the pre-registered layer")
    dirty = dirty_tree()
    if dirty and not a.fake:
        raise SystemExit("scripts/, src/, third_party/ or the pre-registration has uncommitted changes")
    if a.exploratory_14b:
        return run_14b(a, split, problems, policy)

    if a.fake:
        problems = problems[: a.fake_problems or 6]
    if a.seal_aborted and not a.receipt.with_name(a.receipt.name + ".partial.jsonl").exists():
        raise SystemExit("--seal-aborted needs the checkpoint of a stopped run")
    commit = stage_a.git("rev-parse", "HEAD")
    header = {"schema": SCHEMA, "split_sha256": SPLIT_SHA256, "ids_sha256": IDS_SHA256, "layer_sha256": LAYER_SHA256, "runner_commit": commit,
              "policy": policy.to_dict(), "mode": "fake-selfcheck" if a.fake else "t4-confirmation", "n_problems": len(problems)}
    ckpt = v2.Checkpoint(a.receipt.with_name(a.receipt.name + ".partial.jsonl"), header)
    refuse_unknown_ids([k for _, k in ckpt.rows], split)
    if not a.fake and not a.seal_aborted:
        check_hard_stop_lead(hard_stop, len(ckpt.rows))
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "mode": header["mode"], "policy": policy.to_dict(), "split_file": str(SPLIT_FILE.relative_to(REPO_ROOT)), "split_sha256": SPLIT_SHA256,
        "ids": [p.key for p in problems], "ids_sha256": IDS_SHA256, "layer_sha256": LAYER_SHA256, "need": NEED, "tiers": list(TIERS),
        "tier_models": {t: gl.TIER_MODELS[t] for t in TIERS}, "floor": FLOOR, "guard": f"PASS iff {GUARD_DEN}*false <= {GUARD_NUM}*VERIFIED",
        "runner_commit": commit, "runner_dirty": dirty, "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest() if PREREG.exists() else None,
        "hostile_block_rate": hostile["block_rate"], "started_utc": datetime.now(timezone.utc).isoformat(), "resumed_rows": len(ckpt.rows),
    }

    loaded: set = set()
    if a.seal_aborted:
        return seal_aborted(a.receipt, receipt, ckpt, problems)
    if a.fake:
        fake = make_fake(problems, split)
        url = fake.start()
        client = oll.Client(url)
        guard = _guard
        try:
            per_problem = measure(client, problems, policy, ckpt, hard_stop, guard=guard, loaded=loaded)
        except HardStop as e:
            print(f"STOPPED: {e}; {len(ckpt.rows)} rows kept in {ckpt.path}; no receipt (resume with the same command)", flush=True)
            return 3
        finally:
            fake.stop()
    else:
        client = oll.Client(a.ollama_url)
        free = preflight(client, judge.probe_free_vram_mib, MIN_FREE_START_MIB)
        ttl = int((hard_stop - datetime.now(timezone.utc)).total_seconds()) + 600
        with GpuLease("GWAYA verifier confirmation v3 (HumanEval)", ttl):
            receipt["free_vram_before_mib"] = free
            try:
                per_problem = measure(client, problems, policy, ckpt, hard_stop, log=lambda m: print(m, flush=True),
                                      guard=make_guard(client, loaded, judge.probe_free_vram_mib, shared_lease_held), loaded=loaded)
            except HardStop as e:
                print(f"STOPPED: {e}; {len(ckpt.rows)} rows kept in {ckpt.path}; no receipt (resume with the same command)", flush=True)
                return 3
            finally:
                unload_ours(client, loaded)
        receipt["free_vram_after_mib"] = judge.probe_free_vram_mib()

    receipt.update(evaluate(per_problem, len(problems)))
    receipt["per_problem"] = per_problem
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    sha = write_receipt(a.receipt, receipt)
    print(json.dumps({"verdict": receipt["verdict"], "mode": receipt["mode"], "n": len(problems),
                      "configurations": {k: {"decision": v["decision"], "verified": v["verified"], "false_verified": v["false_verified"]}
                                         for k, v in receipt["configurations"].items()},
                      "receipt_sha256": sha}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
