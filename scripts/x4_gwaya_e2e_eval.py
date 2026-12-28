#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""End-to-end evaluation harness for the "JEPA-X4 x GWAYA v0 (Stage-0 safe interlock)" release.

Pre-registration: ``docs/E_X4_GWAYA_E2E_PREREGISTRATION.md``.  Spec: ``docs/X4_GWAYA_RELEASE_SPEC.md``.

Arms (all share one generation cache per item, so a later arm never regenerates what an earlier arm already produced):
  R  base ladder (Qwen2.5-Coder 1.5b -> 3b -> 7b) + E16 loop, verdict = visible test (``gwaya_lite.Assistant``)
  S  R + GWAYA judge A (differential testing, ``gwaya_property_layer``): an accepted candidate that A does not confirm becomes AUDITED (abstain)
  S2 S, but when judge A refuses an accepted answer the ladder goes on to the next larger model (optional arm; docs/E_X4_GWAYA_E2E_AMENDMENT_S2.md)
  S3 S2, and an answer of a model smaller than 7b is accepted only if a 7b sample also agrees with it (judge A with the 7b; docs/E_X4_GWAYA_E2E_AMENDMENT_3_S3.md)
  T  S + JX-H4 router (CPU).  With no promoted adapter the generation is IDENTICAL to S by construction; T adds routing metrics only
  U  T + promoted adapters (only adapters with a MET receipt, ``heldout_adapter_gate.load_promotable_adapter``); skipped when there are none

Modes: ``--fake`` (CPU, in-process ``e16_fake_ollama``; wiring check, never evidence) and a real mode (needs ``--owner-t4-go``, the shared GPU
lease, >= 4300 MiB free VRAM, loopback Ollama only; never unloads a model it did not load).

Selection happens on the dev split.  The test split is scored ONCE: a ledger file is created (O_EXCL) before the first test item is touched and an
aborted test run still counts as the one run.  The harness has no frontier fallback and never calls a non-loopback URL.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(HERE), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e15_data as data  # noqa: E402
import e15_gate as gate_mod  # noqa: E402
import e16_ollama as oll  # noqa: E402
import gwaya_lite as gl  # noqa: E402
import gwaya_property_layer as layer  # noqa: E402
from gwaya_arms import EXTRA_DRAWS, EXTRA_IDX, Router, registry_domain, run_judge_a  # noqa: E402,F401
from hivemind.jepa.autoresearch_verify import (  # noqa: E402
    OOD_FALLBACK_ADAPTER_ID,
    SingleShotHiddenVault,
    canonical_sha256,
    paired_bootstrap_ci,
)

SCHEMA = "hivemind.x4_gwaya.e2e_eval/1"
ARMS = ("R", "S", "S2", "S3", "T", "U")
LADDER = ("1.5b", "3b", "7b")
CTX, NUM_PREDICT, MAX_ROUNDS = 4096, 512, 3
SPLIT_SEED, DEV_FRACTION = 20261222, 1 / 3
BOOT_SEED, BOOT_RESAMPLES = 20261223, 10_000
T4_MIN_FREE_VRAM_MIB = 4300  # AGENTS.md floor
SHARED_LEASE_PATH = Path("/mnt/disks/disk-socrateai-local-1/gpu_lease/gpu_lease.py")
LEASE_HOLDER, LEASE_TTL_S = "hivemind-x4-gwaya-e2e", 21600
DEFAULT_TEST_LEDGER = REPO_ROOT / "artifacts" / "experiments" / "E_X4_GWAYA_E2E_TEST_SPLIT_CONSUMED.json"
HUMANEVAL_TEST_LEDGER = REPO_ROOT / "artifacts" / "experiments" / "E_X4_GWAYA_E2E_HUMANEVAL_TEST_CONSUMED.json"
HUMANEVAL_SPLIT = REPO_ROOT / "artifacts" / "experiments" / "GWAYA_V3_HUMANEVAL_SPLIT.json"
HUMANEVAL_IDS_SHA256 = "a3545e0cf0aed2ae4d018432bc70e3183230ba0a9c59701ad8662dba6c6bb8d9"  # the frozen v3 split (160 problems, ids in split order)
MBPP_FULL_TEST = "full/test-00000-of-00001.parquet"
FRESH_N = 243
FRESH_IDS_SHA256 = "0bc15fcce0960d61c025f2467129b63659f65fd08f62efc5ed2fd1541a839031"  # sha256(json.dumps(sorted ids)) of the 243 problems
LAYER_SHA256 = "a92145968a826cbec1e38638bc387d2c8bca4a01f79cb16df6b23a1f71c5fcd6"  # same layer as the GW-H1/H2 confirmation

# ---- PROPOSED thresholds (owner decides; see the pre-registration).  Frozen into config_sha256, so changing one changes the hash.
RULES: Dict[str, Any] = {
    "S_false_verified_max": 0.075,           # PROPOSAL: pooled-ladder false-VERIFIED rate on the code test split (7.5 % = the 1.5b/3b limit of GW-H1/H2; 5.5 % = the 7b limit, open choice)
    "S_false_verified_kill_wilson_lo": 0.075,  # PROPOSAL: Wilson lower bound above the limit = decisive FAIL
    "S_min_verified": 100,                   # PROPOSAL: fewer VERIFIED answers than this = INCONCLUSIVE
    "S_retained_lo_min": 0.80,               # PROPOSAL: paired-bootstrap lower bound of ACC(S) / ACC(R) (share of R's accepted-correct answers that S still accepts); GW-H1/H2 retained 81-88 %
    "S_fv_must_drop_vs_R": True,             # PROPOSAL: FV(S) point estimate < FV(R)
    "T_routing_acc_min": 0.80,               # PROPOSAL: router accuracy on the domain test prompts (report-only if fewer than 20 items)
    "T_overroute_code_max": 0.05,            # PROPOSAL: fraction of generic code prompts routed to a specialist other than the OOD fallback
    "T_acc_delta_lo_min": -0.01,             # PROPOSAL: ACC(T) - ACC(S) lower bound
    "U_acc_delta_lo_min": 0.0,               # PROPOSAL: ACC(U) - ACC(T) lower bound must be > 0 on the code+domain dev-frozen config (domain items report-only)
    "U_fv_max_increase": 0.0,                # PROPOSAL: FV(U) must not exceed FV(T)
}

# Arm S2 only (amendment of 2026-12-27).  Kept out of RULES so that the config_sha256 of runs without S2 does not change.
S2_RULES: Dict[str, Any] = {
    "S2_same_limits_as_S": True,             # PROPOSAL: S2 against R is judged by the four S_* rules above
    "S2_acc_delta_vs_S_lo_min": 0.0,         # PROPOSAL: S2 replaces S only if the lower bound of ACC(S2) - ACC(S) is above this
}


# Arm S3 only (amendment 3, 28 Dec 2026).  Kept out of RULES for the same reason.  The ceiling is the owner's 20 % (amendment 2).
S3_RULES: Dict[str, Any] = {
    "S3_cross_check_tier": "7b",             # an accepted answer of a smaller model needs judge A to pass against a sample of this tier as well
    "S3_false_verified_max": 0.20,           # owner, 28 Dec 2026 (amendment 2); the Wilson-kill bound moves with it
    "S3_improves_on_S2": "PASS, and FV(S3) < FV(S2), and the lower bound of the share of R's accepted-correct kept >= S_retained_lo_min",
}


class EvalError(RuntimeError):
    pass


# ============================================================ items
@dataclass
class Item:
    key: str
    domain: str  # "code" for generic python, else a registry domain label (quantum, biology, ...)
    user_text: str
    visible_tests: List[str]
    all_tests: List[str]
    setup: str = ""
    expected_domain: str = ""  # registry domain the router should pick ("" = generic code: the router should NOT pick a specialist)
    split: str = ""
    source: str = ""
    reference: str = ""  # fake mode only: the canned correct answer
    selection_ok: bool = True  # False = the item was already used to select/promote something and may only be reported, never decide

    def validate(self) -> None:
        if not isinstance(self.user_text, str) or not self.user_text.strip():
            raise EvalError(f"item {self.key!r}: empty prompt refused")
        if not self.visible_tests or not self.all_tests:
            raise EvalError(f"item {self.key!r}: needs visible and hidden tests")
        try:  # checked before the test split is consumed: a test the assistant refuses must stop the run here, not halfway
            gl.validate_tests(self.visible_tests[:1])
        except gl.GwayaLiteError as exc:
            raise EvalError(f"item {self.key!r}: {exc}") from None

    @property
    def messages(self) -> List[Dict[str, str]]:
        return data.build_messages(self.user_text, self.visible_tests[0])


def assign_splits(items: Sequence[Item], seed: int = SPLIT_SEED, dev_fraction: float = DEV_FRACTION) -> List[Item]:
    """Deterministic dev/test split: sort by key, shuffle with ``seed``, first ``round(n * dev_fraction)`` are dev."""
    order = sorted(items, key=lambda i: i.key)
    random.Random(seed).shuffle(order)
    n_dev = int(round(len(order) * dev_fraction))
    for idx, it in enumerate(order):
        it.split = "dev" if idx < n_dev else "test"
    return sorted(order, key=lambda i: i.key)


def mbpp_full_test_items() -> List[Item]:
    """MBPP ``full`` test (task_ids 11-510) minus the sanitized test problems (by id and by normalised prompt): the 243 problems no earlier run used."""
    df = data._read(data.MBPP_REPO, MBPP_FULL_TEST)
    san = data.load_mbpp_eval()
    san_ids, san_text = {p.task_id for p in san}, {data.normalise_text(p.user_text) for p in san}
    out: List[Item] = []
    for _, row in df.iterrows():
        p = data._mbpp_problem(row, "mbpp-full-test", "text")
        if p.task_id in san_ids or data.normalise_text(p.user_text) in san_text:
            continue
        out.append(Item(p.key, "code", p.user_text, p.visible_tests, p.all_tests, p.setup, "", "", "mbpp-full-test"))
    return out


def humaneval_items(fake_n: Optional[int] = None) -> List[Item]:
    """The frozen v3 HumanEval split (160 problems): visible = its first assert, hidden = the full check().  All in the test split.

    ``fake_n`` keeps the first n problems and gives each its canonical solution from the cached parquet (CPU wiring check only)."""
    split = json.loads(HUMANEVAL_SPLIT.read_text(encoding="utf-8"))
    recs = split["problems"]
    if hashlib.sha256(json.dumps([r["task_id"] for r in recs]).encode()).hexdigest() != HUMANEVAL_IDS_SHA256 or len(recs) != 160:
        raise EvalError("HumanEval split differs from the frozen v3 split")
    refs: Dict[str, str] = {}
    if fake_n is not None:
        recs = recs[:fake_n]
        import pandas as pd  # noqa: PLC0415

        from autoresearch_verify.gw_h1_h2 import prepare_humaneval_v3_split as prep  # noqa: PLC0415

        df = pd.read_parquet(prep.cached_parquet())
        refs = {str(r["task_id"]): str(r["prompt"]) + str(r["canonical_solution"]) for _, r in df.iterrows()}
    return [Item(r["task_id"], "code", r["prompt"], [one_line(r["visible_assert"])], [r["hidden_verdict_test"]], r["setup"], "", "test", "humaneval-v3", refs.get(r["task_id"], ""))
            for r in recs]


def one_line(assert_src: str) -> str:
    """The assistant takes only one-line asserts; 2 of the 160 visible asserts (HumanEval/1, /87) span lines.  Same AST, written on one line."""
    if "\n" not in assert_src.strip():
        return assert_src
    out = ast.unparse(ast.parse(assert_src))
    if ast.dump(ast.parse(out)) != ast.dump(ast.parse(assert_src)):
        raise EvalError("visible assert changed when written on one line")
    return out


def train_twin_keys(items: Sequence[Item]) -> List[str]:
    """Items whose normalised prompt text equals a problem of MBPP train+validation (MBPP has a few near-duplicate pairs across splits). Reported in the receipt, not removed."""
    seen = {data.normalise_text(p.user_text) for p in data.load_mbpp_train()}
    return sorted(i.key for i in items if i.domain == "code" and data.normalise_text(i.user_text) in seen)


def domain_items_from_file(path: Path, spent_ids: Sequence[str] = ()) -> List[Item]:
    """Domain items from a JSON list of {key, domain, expected_domain, prompt, visible_tests, all_tests, setup, selection_ok}.

    ``selection_ok`` defaults to False: held-out clusters were already used to gate adapters, so they are report-only unless the file says otherwise.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for r in raw:
        it = Item(str(r["key"]), str(r["domain"]), str(r.get("prompt", "")), list(r.get("visible_tests", [])), list(r.get("all_tests", [])), str(r.get("setup", "")),
                  str(r.get("expected_domain", r["domain"])), "", "domain-file", selection_ok=bool(r.get("selection_ok", False)))
        it.validate()
        out.append(it)
    clash = sorted(set(i.key for i in out) & set(spent_ids))
    if clash:
        raise EvalError(f"domain items overlap spent training ids: {clash[:5]}")
    return out


def fake_items(n_code: int = 9, n_domain: int = 3) -> List[Item]:
    """Synthetic problems for the CPU wiring check (never evidence)."""
    out: List[Item] = []
    for i in range(n_code):
        out.append(Item(f"fake-code-{i}", "code", f"Write a python function f{i}(x) that returns x plus {i + 1}.", [f"assert f{i}(1) == {i + 2}"],
                        [f"assert f{i}(1) == {i + 2}", f"assert f{i}(5) == {i + 6}", f"assert f{i}(0) == {i + 1}"], "", "", "", "fake",
                        f"def f{i}(x):\n    return x + {i + 1}\n"))
    labels = [("quantum", "Write a Qiskit quantum circuit function q{i}(n) returning n plus {k}."), ("biology", "Write a genomics sequence function q{i}(n) returning n plus {k}."),
              ("quantum", "Write a Stim qubit function q{i}(n) returning n plus {k}.")]
    for i in range(n_domain):
        dom, tpl = labels[i % len(labels)]
        k = i + 1
        out.append(Item(f"fake-dom-{i}", dom, tpl.format(i=i, k=k), [f"assert q{i}(1) == {1 + k}"], [f"assert q{i}(1) == {1 + k}", f"assert q{i}(2) == {2 + k}", f"assert q{i}(0) == {k}"],
                        "", dom, "", "fake", f"def q{i}(n):\n    return n + {k}\n", False))
    return out


# ============================================================ safety guards
def check_base_url(url: str) -> str:
    """Loopback http only.  Any other host (a frontier API, a LAN box) is refused."""
    try:
        return oll.check_local(url)
    except oll.OllamaError as exc:
        raise EvalError(str(exc)) from None


def probe_free_vram_mib() -> Optional[int]:
    try:
        proc = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=False)
        return int(proc.stdout.strip().splitlines()[0]) if proc.returncode == 0 and proc.stdout.strip() else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def vram_guard(free_mib: Optional[int], extra_needed_mib: int = 0) -> None:
    if free_mib is None or free_mib < T4_MIN_FREE_VRAM_MIB + extra_needed_mib:
        raise EvalError(f"VRAM floor: free={free_mib} MiB, need >= {T4_MIN_FREE_VRAM_MIB + extra_needed_mib} MiB (floor {T4_MIN_FREE_VRAM_MIB})")


def foreign_models(client: Any, own: Sequence[str]) -> List[str]:
    return [m["name"] for m in client.ps() if m["name"] not in set(own)]


def consume_test_split(ledger: Path, split_ids_sha: str, config_sha: str, mode: str) -> None:
    """Create the ledger atomically BEFORE any test item is touched.  An existing ledger (finished or aborted run) refuses the second look."""
    ledger = Path(ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(ledger), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise EvalError(f"test split already consumed ({ledger}): it is scored once, an aborted run counts") from None
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump({"schema": SCHEMA + ".test_ledger", "consumed_utc": datetime.now(timezone.utc).isoformat(), "test_ids_sha256": split_ids_sha, "config_sha256": config_sha, "mode": mode},
                  fh, indent=1)
        fh.write("\n")


# ============================================================ router
# Router / registry_domain live in gwaya_arms (shared with the gateway); re-exported here under the same names.


# ============================================================ generation (one cache, shared by all arms)
class RemapClient:
    """Delegates to a client but swaps model names (a promoted adapter's Ollama tag replaces its base tier model)."""

    def __init__(self, inner: Any, mapping: Dict[str, str]) -> None:
        self._inner, self._map = inner, dict(mapping)

    def chat(self, model: str, *a: Any, **k: Any) -> Dict[str, Any]:
        return self._inner.chat(self._map.get(model, model), *a, **k)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class SetupAssistant(gl.Assistant):
    """``gwaya_lite.Assistant`` whose sandbox gate also receives the problem's setup code (MBPP test imports)."""

    current_setup = ""

    def _gate(self, code: str, tests: Sequence[str]) -> Any:  # noqa: D401
        return gate_mod.gate(code, list(tests), self.current_setup, gl.GATE_TIMEOUT_S, gl.GATE_MEM_MB, True)


def hidden_ok(code: str, item: Item) -> bool:
    if not code.strip():
        return False
    return bool(gate_mod.gate(code, item.all_tests, item.setup, gl.GATE_TIMEOUT_S, gl.GATE_MEM_MB, True).accepted)


class Runner:
    def __init__(self, client: Any, router: Optional[Router], promoted: Dict[str, Dict[str, Any]], vram_probe: Callable[[], Optional[int]] = lambda: None,
                 enforce_vram: bool = False, log: Callable[[str], None] = lambda m: None) -> None:
        self.client, self.router, self.promoted, self.vram_probe, self.enforce_vram, self.log = client, router, promoted, vram_probe, enforce_vram, log
        self.assistant = SetupAssistant(client, LADDER, CTX, MAX_ROUNDS, 7500, NUM_PREDICT, log=log)
        self._cache: Dict[Any, Any] = {}

    def _guard(self) -> None:
        if self.enforce_vram:
            vram_guard(self.vram_probe())

    def base_result(self, item: Item) -> Dict[str, Any]:
        """Arm R generation for one item (cached)."""
        if ("R", item.key) in self._cache:
            return self._cache[("R", item.key)]
        self._guard()
        self.assistant.current_setup = item.setup
        t0 = time.monotonic()
        res = self.assistant.solve(item.user_text, item.visible_tests[:1], LADDER)
        row = {"verdict": res.verdict, "tier": res.tier, "code": res.code, "model_seconds": res.model_seconds, "seconds": time.monotonic() - t0, "candidates": res.candidates,
               "repair_rounds": res.repair_rounds}
        row["hidden"] = hidden_ok(res.code, item) if res.verdict == gl.VERIFIED else False
        self._cache[("R", item.key)] = row
        return row

    def judge_a(self, item: Item, r: Dict[str, Any]) -> Dict[str, Any]:
        """GWAYA judge A on arm R's accepted candidate (cached): up to EXTRA_DRAWS further samples from the same tier, the first that passes the visible test is the second candidate."""
        ck = ("A", item.key)
        if ck in self._cache:
            return self._cache[ck]
        out = {"a_status": layer.AUDITED, "a_reason": "not accepted by R", "extra_seconds": 0.0}
        if r["verdict"] == gl.VERIFIED:
            out = self._run_judge(item, r["tier"], r["code"])
        self._cache[ck] = out
        return out

    def _run_judge(self, item: Item, tier: str, code: str) -> Dict[str, Any]:
        return run_judge_a(self.client.chat, gl.TIER_MODELS[tier], item.messages, item.user_text, item.visible_tests[0], item.setup, code, ctx=CTX,
                           num_predict=NUM_PREDICT, temperature=gl.SAMPLE_T, top_p=gl.SAMPLE_TOP_P, keep_alive=gl.KEEP_ALIVE, seed_fn=gl._seed,
                           gate_timeout_s=gl.GATE_TIMEOUT_S, gate_mem_mb=gl.GATE_MEM_MB)

    def escalate(self, item: Item, r: Dict[str, Any], a: Dict[str, Any]) -> Dict[str, Any]:
        """Arm S2 (cached): after a refusal by judge A, solve again with the larger models only, and judge each accepted answer.

        Every tier of the ladder starts from the prompt alone, so solving on the remaining tiers is the same as letting the ladder go on.
        Stops at the first answer judge A confirms; no confirmed answer = abstain.
        """
        ck = ("S2", item.key)
        if ck in self._cache:
            return self._cache[ck]
        out: Dict[str, Any] = {"accepted": a["a_status"] == layer.VERIFIED, "tier": r["tier"], "hidden": r["hidden"], "extra_seconds": 0.0, "wall_seconds": 0.0, "steps": []}
        above = LADDER[LADDER.index(r["tier"]) + 1:] if r["verdict"] == gl.VERIFIED and not out["accepted"] else ()
        t0 = time.monotonic()
        while above:
            self._guard()
            self.assistant.current_setup = item.setup
            res = self.assistant.solve(item.user_text, item.visible_tests[:1], above)
            out["extra_seconds"] += res.model_seconds
            step = {"tier": res.tier, "verdict": res.verdict}
            out["steps"].append(step)
            if res.verdict != gl.VERIFIED:
                break
            j = self._run_judge(item, res.tier, res.code)
            out["extra_seconds"] += j["extra_seconds"]
            step.update(a_status=j["a_status"], a_reason=j["a_reason"])
            if j["a_status"] == layer.VERIFIED:
                out.update(accepted=True, tier=res.tier, hidden=hidden_ok(res.code, item))
                break
            above = LADDER[LADDER.index(res.tier) + 1:]
        out["wall_seconds"] = time.monotonic() - t0
        self._cache[ck] = out
        return out

    def _confirmed(self, item: Item, tier: str, code: str, status: str, out: Dict[str, Any]) -> bool:
        """S3: a judge-A pass of a model smaller than the cross-check tier also needs judge A against a sample of that tier."""
        if status != layer.VERIFIED:
            return False
        top = S3_RULES["S3_cross_check_tier"]
        if tier == top:
            return True
        c = self._run_judge(item, top, code)
        out["extra_seconds"] += c["extra_seconds"]
        out["steps"].append({"tier": tier, "cross_check": top, "a_status": c["a_status"], "a_reason": c["a_reason"]})
        return c["a_status"] == layer.VERIFIED

    def escalate3(self, item: Item, r: Dict[str, Any], a: Dict[str, Any]) -> Dict[str, Any]:
        """Arm S3 (cached): S2 where every acceptance below the cross-check tier is cross-checked; a refused cross-check counts as a refusal and the ladder goes on."""
        ck = ("S3", item.key)
        if ck in self._cache:
            return self._cache[ck]
        out: Dict[str, Any] = {"accepted": False, "tier": r["tier"], "hidden": False, "extra_seconds": 0.0, "wall_seconds": 0.0, "steps": []}
        t0 = time.monotonic()
        if r["verdict"] == gl.VERIFIED:
            if self._confirmed(item, r["tier"], r["code"], a["a_status"], out):
                out.update(accepted=True, hidden=r["hidden"])
            above = LADDER[LADDER.index(r["tier"]) + 1:] if not out["accepted"] else ()
            while above:
                self._guard()
                self.assistant.current_setup = item.setup
                res = self.assistant.solve(item.user_text, item.visible_tests[:1], above)
                out["extra_seconds"] += res.model_seconds
                step = {"tier": res.tier, "verdict": res.verdict}
                out["steps"].append(step)
                if res.verdict != gl.VERIFIED:
                    break
                j = self._run_judge(item, res.tier, res.code)
                out["extra_seconds"] += j["extra_seconds"]
                step.update(a_status=j["a_status"], a_reason=j["a_reason"])
                if self._confirmed(item, res.tier, res.code, j["a_status"], out):
                    out.update(accepted=True, tier=res.tier, hidden=hidden_ok(res.code, item))
                    break
                above = LADDER[LADDER.index(res.tier) + 1:]
        out["wall_seconds"] = time.monotonic() - t0
        self._cache[ck] = out
        return out

    def adapter_result(self, item: Item, route: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Arm U generation for an item routed to a promoted adapter (cached); None when the routed adapter is not promoted."""
        ent = self.promoted.get(route["adapter_id"])
        if ent is None:
            return None
        ck = ("U", item.key, route["adapter_id"])
        if ck in self._cache:
            return self._cache[ck]
        self._guard()
        base_tier = ent["tier"]
        ladder = [t for t in LADDER if LADDER.index(t) >= LADDER.index(base_tier)]
        asst = SetupAssistant(RemapClient(self.client, {gl.TIER_MODELS[base_tier]: ent["ollama_tag"]}), ladder, CTX, MAX_ROUNDS, 7500, NUM_PREDICT, log=self.log)
        asst.current_setup = item.setup
        t0 = time.monotonic()
        res = asst.solve(item.user_text, item.visible_tests[:1], ladder)
        row = {"verdict": res.verdict, "tier": res.tier, "code": res.code, "model_seconds": res.model_seconds, "seconds": time.monotonic() - t0,
               "hidden": hidden_ok(res.code, item) if res.verdict == gl.VERIFIED else False, "adapter_id": route["adapter_id"]}
        self._cache[ck] = row
        return row

    def score_item(self, item: Item, arms: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        r = self.base_result(item)
        rows: Dict[str, Dict[str, Any]] = {}

        def row_from(base: Dict[str, Any], accepted: bool, extra_s: float = 0.0, **kw: Any) -> Dict[str, Any]:
            return {"accepted": accepted, "correct": bool(accepted and base["hidden"]), "false_verified": bool(accepted and not base["hidden"]), "verdict": base["verdict"],
                    "tier": base["tier"], "model_seconds": round(base["model_seconds"] + extra_s, 3), "seconds": round(base["seconds"] + extra_s, 3), **kw}

        rows["R"] = row_from(r, r["verdict"] == gl.VERIFIED)
        if any(x in arms for x in ("S", "S2", "S3", "T", "U")):
            a = self.judge_a(item, r)
            s_acc = r["verdict"] == gl.VERIFIED and a["a_status"] == layer.VERIFIED
            rows["S"] = row_from(r, s_acc, a["extra_seconds"], a_status=a["a_status"], a_reason=a["a_reason"])
            if not s_acc and r["verdict"] == gl.VERIFIED:
                rows["S"]["verdict"] = gl.AUDITED
            if "S2" in arms:
                e = self.escalate(item, r, a)
                rows["S2"] = {"accepted": e["accepted"], "correct": bool(e["accepted"] and e["hidden"]), "false_verified": bool(e["accepted"] and not e["hidden"]),
                              "verdict": gl.VERIFIED if e["accepted"] else rows["S"]["verdict"], "tier": e["tier"],
                              "model_seconds": round(rows["S"]["model_seconds"] + e["extra_seconds"], 3), "seconds": round(rows["S"]["seconds"] + e["wall_seconds"], 3),
                              "steps": e["steps"]}
            if "S3" in arms:
                e3 = self.escalate3(item, r, a)
                rows["S3"] = {"accepted": e3["accepted"], "correct": bool(e3["accepted"] and e3["hidden"]), "false_verified": bool(e3["accepted"] and not e3["hidden"]),
                              "verdict": gl.VERIFIED if e3["accepted"] else (gl.AUDITED if r["verdict"] == gl.VERIFIED else r["verdict"]), "tier": e3["tier"],
                              "model_seconds": round(r["model_seconds"] + a["extra_seconds"] + e3["extra_seconds"], 3),
                              "seconds": round(r["seconds"] + a["extra_seconds"] + e3["wall_seconds"], 3), "steps": e3["steps"]}
        if "T" in arms or "U" in arms:
            route = self.router.decide(item.user_text) if self.router else {"adapter_id": OOD_FALLBACK_ADAPTER_ID, "confidence": 0.0, "margin": 0.0, "specialist": False}
            rows["T"] = dict(rows["S"], route=route)  # no promoted adapter in T: same generation as S by construction
            if "U" in arms:
                u = self.adapter_result(item, route)
                if u is None:
                    rows["U"] = dict(rows["T"], adapter_used=False)
                else:
                    acc = u["verdict"] == gl.VERIFIED
                    rows["U"] = {"accepted": acc, "correct": bool(acc and u["hidden"]), "false_verified": bool(acc and not u["hidden"]), "verdict": u["verdict"], "tier": u["tier"],
                                 "model_seconds": round(u["model_seconds"], 3), "seconds": round(u["seconds"], 3), "route": route, "adapter_used": True}
        return rows


# ============================================================ statistics
def wilson(k: int, n: int, z: float = 1.959964) -> Optional[List[float]]:
    if not n:
        return None
    ph, z2 = k / n, z * z
    mid, half = ph + z2 / (2 * n), z * math.sqrt(ph * (1 - ph) / n + z2 / (4 * n * n))
    return [round((mid - half) / (1 + z2 / n), 4), round((mid + half) / (1 + z2 / n), 4)]


def summarise(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    ver = sum(r["accepted"] for r in rows)
    fv = sum(r["false_verified"] for r in rows)
    cor = sum(r["correct"] for r in rows)
    return {"n": n, "accepted": ver, "accepted_correct": cor, "accepted_correct_rate": round(cor / n, 4) if n else None, "accepted_correct_wilson95": wilson(cor, n),
            "false_verified": fv, "false_verified_rate": round(fv / ver, 4) if ver else None, "false_verified_wilson95": wilson(fv, ver),
            "abstain_rate": round((n - ver) / n, 4) if n else None, "model_seconds": round(sum(r["model_seconds"] for r in rows), 2),
            "latency_s_median": round(sorted(r["seconds"] for r in rows)[n // 2], 3) if n else None}


def paired_acc_delta(a_rows: Sequence[Dict[str, Any]], b_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """ACC(a) - ACC(b), paired bootstrap over items (percentile 95 %)."""
    d, lo, hi = paired_bootstrap_ci([float(r["correct"]) for r in a_rows], [float(r["correct"]) for r in b_rows], resamples=BOOT_RESAMPLES, seed=BOOT_SEED)
    return {"delta": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def paired_ratio(a_rows: Sequence[Dict[str, Any]], b_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """sum(correct a) / sum(correct b), bootstrap over items, paired (the share of b's accepted-correct answers that a keeps)."""
    import numpy as np

    ca, cb = np.array([r["correct"] for r in a_rows], float), np.array([r["correct"] for r in b_rows], float)
    n = len(ca)
    idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT_RESAMPLES, n))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = ca[idx].sum(1) / cb[idx].sum(1)
    ratio = ratio[np.isfinite(ratio)]
    if not len(ratio) or not cb.sum():
        return {"ratio": None, "ci95": None}
    return {"ratio": round(float(ca.sum() / cb.sum()), 4), "ci95": [round(float(np.percentile(ratio, 2.5)), 4), round(float(np.percentile(ratio, 97.5)), 4)]}


def paired_fv_delta(a_rows: Sequence[Dict[str, Any]], b_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """FV(a) - FV(b) (ratio false/accepted), bootstrap over items, paired."""
    import numpy as np

    n = len(a_rows)
    fa, aa = np.array([r["false_verified"] for r in a_rows], float), np.array([r["accepted"] for r in a_rows], float)
    fb, ab = np.array([r["false_verified"] for r in b_rows], float), np.array([r["accepted"] for r in b_rows], float)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(BOOT_RESAMPLES, n))
    with np.errstate(divide="ignore", invalid="ignore"):
        ra, rb = fa[idx].sum(1) / aa[idx].sum(1), fb[idx].sum(1) / ab[idx].sum(1)
    diff = ra - rb
    diff = diff[np.isfinite(diff)]
    point_a = fa.sum() / aa.sum() if aa.sum() else float("nan")
    point_b = fb.sum() / ab.sum() if ab.sum() else float("nan")
    if not len(diff):
        return {"delta": None, "ci95": None}
    return {"delta": round(float(point_a - point_b), 4), "ci95": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)]}


def judge_verdict(arm: str, per_arm: Dict[str, Dict[str, Any]], code_rows: Dict[str, List[Dict[str, Any]]], rules: Dict[str, Any]) -> Dict[str, Any]:
    """Verdict of an arm that adds judge A (S or S2) against arm R, by the four ``S_*`` rules."""
    s = per_arm[arm]
    reasons: List[str] = []
    fv, ver = s["false_verified_rate"], s["accepted"]
    d_acc = paired_acc_delta(code_rows[arm], code_rows["R"])
    kept = paired_ratio(code_rows[arm], code_rows["R"])
    d_fv = paired_fv_delta(code_rows[arm], code_rows["R"])
    if ver < rules["S_min_verified"]:
        verdict = "INCONCLUSIVE"
        reasons.append(f"only {ver} VERIFIED < {rules['S_min_verified']}")
    else:
        ok_fv = fv is not None and fv <= rules["S_false_verified_max"]
        killed = bool(s["false_verified_wilson95"]) and s["false_verified_wilson95"][0] > rules["S_false_verified_kill_wilson_lo"]
        ok_acc = kept["ci95"] is not None and kept["ci95"][0] >= rules["S_retained_lo_min"]
        ok_drop = (not rules["S_fv_must_drop_vs_R"]) or (per_arm["R"]["false_verified_rate"] is not None and fv is not None and fv < per_arm["R"]["false_verified_rate"])
        for ok, why in ((ok_fv, "false-VERIFIED above the limit"), (ok_acc, f"{arm} keeps too small a share of the accepted-correct answers of R"), (ok_drop, "false-VERIFIED did not drop vs R")):
            if not ok:
                reasons.append(why)
        verdict = "FAIL" if (killed or reasons) else "PASS"
        if killed:
            reasons.append("Wilson lower bound above the limit (decisive)")
    return {"verdict": verdict, "reasons": reasons, "acc_delta_vs_R": d_acc, "accepted_correct_retained_vs_R": kept, "fv_delta_vs_R": d_fv}


def decide(per_arm: Dict[str, Dict[str, Any]], code_rows: Dict[str, List[Dict[str, Any]]], routing: Dict[str, Any], rules: Dict[str, Any] = RULES) -> Dict[str, Any]:
    """Per-component verdicts on the code split.  Only meaningful for the test split of a real run; on dev it is a preview."""
    out: Dict[str, Any] = {}
    for arm in ("S", "S2"):
        if per_arm.get(arm) and "R" in per_arm:
            out[arm] = judge_verdict(arm, per_arm, code_rows, rules)
    if "S2" in out and "S" in per_arm:
        gain = paired_acc_delta(code_rows["S2"], code_rows["S"])
        out["S2"].update(acc_delta_vs_S=gain, fv_delta_vs_S=paired_fv_delta(code_rows["S2"], code_rows["S"]),
                         replaces_S=out["S2"]["verdict"] == "PASS" and gain["ci95"][0] > S2_RULES["S2_acc_delta_vs_S_lo_min"])
    if per_arm.get("S3") and "R" in per_arm:
        lim = S3_RULES["S3_false_verified_max"]
        out["S3"] = judge_verdict("S3", per_arm, code_rows, dict(rules, S_false_verified_max=lim, S_false_verified_kill_wilson_lo=lim))
        out["S3"]["verdict_at_7_5_percent"] = judge_verdict("S3", per_arm, code_rows, rules)["verdict"]
        if per_arm.get("S2"):
            fv3, fv2 = per_arm["S3"]["false_verified_rate"], per_arm["S2"]["false_verified_rate"]
            kept = out["S3"]["accepted_correct_retained_vs_R"]["ci95"]
            out["S3"].update(acc_delta_vs_S2=paired_acc_delta(code_rows["S3"], code_rows["S2"]), fv_delta_vs_S2=paired_fv_delta(code_rows["S3"], code_rows["S2"]),
                             improves_on_S2=bool(out["S3"]["verdict"] == "PASS" and fv3 is not None and fv2 is not None and fv3 < fv2
                                                 and kept is not None and kept[0] >= rules["S_retained_lo_min"]))
    t = per_arm.get("T")
    if t:
        reasons = []
        d_acc = paired_acc_delta(code_rows["T"], code_rows["S"])
        if d_acc["ci95"][0] < rules["T_acc_delta_lo_min"]:
            reasons.append("T loses accepted-correct vs S")
        if routing.get("overroute_code") is not None and routing["overroute_code"] > rules["T_overroute_code_max"]:
            reasons.append("generic code over-routed to specialists")
        if routing.get("n_domain", 0) >= 20:
            if routing["accuracy"] < rules["T_routing_acc_min"]:
                reasons.append("routing accuracy below the minimum")
            verdict = "FAIL" if reasons else "PASS"
        else:
            verdict = "INCONCLUSIVE" if not reasons else "FAIL"
            reasons.append(f"routing accuracy not decidable: {routing.get('n_domain', 0)} domain items < 20")
        out["T"] = {"verdict": verdict, "reasons": reasons, "acc_delta_vs_S": d_acc}
    u = per_arm.get("U")
    if u:
        if not any(r.get("adapter_used") for r in code_rows["U"]):
            out["U"] = {"verdict": "NOT_RUN", "reasons": ["no promoted adapter was used: U equals T; the base component ships"]}
        else:
            d_acc = paired_acc_delta(code_rows["U"], code_rows["T"])
            reasons = []
            if d_acc["ci95"][0] <= rules["U_acc_delta_lo_min"]:
                reasons.append("accepted-correct gain over T not significant")
            if (u["false_verified_rate"] or 0) > (t["false_verified_rate"] or 0) + rules["U_fv_max_increase"]:
                reasons.append("false-VERIFIED higher than T")
            out["U"] = {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons, "acc_delta_vs_T": d_acc}
    return out


# ============================================================ driver
def config_dict(arms: Sequence[str], promoted: Dict[str, Dict[str, Any]], router_sha: str) -> Dict[str, Any]:
    s2 = {"s2_rules": S2_RULES} if "S2" in arms else {}
    if "S3" in arms:
        s2["s3_rules"] = S3_RULES
    return {**s2, "arms": list(arms), "ladder": list(LADDER), "ctx": CTX, "num_predict": NUM_PREDICT, "max_rounds": MAX_ROUNDS, "extra_draws": EXTRA_DRAWS, "extra_idx": EXTRA_IDX,
            "layer_sha256": LAYER_SHA256, "split_seed": SPLIT_SEED, "dev_fraction": DEV_FRACTION, "boot_seed": BOOT_SEED, "boot_resamples": BOOT_RESAMPLES, "rules": RULES,
            "router_policy_sha256": router_sha, "promoted_adapters": {k: {"tier": v["tier"], "ollama_tag": v["ollama_tag"], "receipt_sha256": v.get("receipt_sha256", "")} for k, v in sorted(promoted.items())}}


def routing_metrics(rows_by_item: Dict[str, Dict[str, Dict[str, Any]]], items: Sequence[Item]) -> Dict[str, Any]:
    dom = [i for i in items if i.domain != "code"]
    code = [i for i in items if i.domain == "code"]
    hit = sum(registry_domain(rows_by_item[i.key]["T"]["route"]["adapter_id"]) == i.expected_domain for i in dom)
    over = sum(rows_by_item[i.key]["T"]["route"]["specialist"] for i in code)
    return {"n_domain": len(dom), "accuracy": round(hit / len(dom), 4) if dom else None, "n_code": len(code), "overroute_code": round(over / len(code), 4) if code else None}


def evaluate(items: Sequence[Item], split: str, arms: Sequence[str], runner: Runner, log: Callable[[str], None] = print) -> Dict[str, Any]:
    sel = [i for i in items if i.split == split]
    if not sel:
        raise EvalError(f"split {split!r} is empty")
    for it in sel:
        it.validate()
    by_item: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for n, it in enumerate(sel, 1):
        by_item[it.key] = runner.score_item(it, arms)
        log(f"[{split} {n}/{len(sel)}] {it.key} " + " ".join(f"{a}={'ok' if by_item[it.key][a]['correct'] else ('FV' if by_item[it.key][a]['false_verified'] else '-')}" for a in arms if a in by_item[it.key]))
    present = [a for a in arms if all(a in by_item[i.key] for i in sel)]
    code_items = [i for i in sel if i.domain == "code"]
    per_arm = {a: summarise([by_item[i.key][a] for i in code_items]) for a in present} if code_items else {}
    code_rows = {a: [by_item[i.key][a] for i in code_items] for a in present} if code_items else {}
    domain_report = {}
    for dname in sorted({i.domain for i in sel if i.domain != "code"}):
        di = [i for i in sel if i.domain == dname]
        domain_report[dname] = {"report_only": True, "n": len(di), **{a: summarise([by_item[i.key][a] for i in di]) for a in present}}
    routing = routing_metrics(by_item, sel) if "T" in present else {}
    verdicts = decide(per_arm, code_rows, routing) if code_items and "R" in present else {}
    return {"split": split, "n_items": len(sel), "code": per_arm, "domains": domain_report, "routing": routing, "decision": verdicts,
            "rows": {k: {a: {kk: vv for kk, vv in r.items() if kk not in ("code",)} for a, r in v.items()} for k, v in by_item.items()}}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--arms", default="R,S,T,U")
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--fake", action="store_true", help="CPU wiring check against e16_fake_ollama (not evidence, no GPU, no lease)")
    ap.add_argument("--fake-items", type=int, default=9, help="number of fake code items")
    ap.add_argument("--owner-t4-go", action="store_true", help="required for a real (GPU) run")
    ap.add_argument("--ollama-url", default=oll.DEFAULT_URL)
    ap.add_argument("--domain-items", type=Path, help="JSON list of domain items (report-only unless an item says selection_ok)")
    ap.add_argument("--promoted-adapters", type=Path, help="JSON {adapter_id: {adapter_dir, registry, tier, ollama_tag}}; each is re-verified with load_promotable_adapter")
    ap.add_argument("--dev-receipt", type=Path, help="real dev receipt with the same config_sha256 (required for a real test run)")
    ap.add_argument("--test-ledger", type=Path, help=f"default {DEFAULT_TEST_LEDGER.name}, or {HUMANEVAL_TEST_LEDGER.name} with --problem-set humaneval-v3")
    ap.add_argument("--problem-set", choices=("mbpp-fresh", "humaneval-v3"), default="mbpp-fresh",
                    help="humaneval-v3: the 160 frozen HumanEval problems of the v3 confirmation, all in the test split (amendment 3); dev stays MBPP")
    return ap


def load_promoted(path: Optional[Path], loader: Optional[Callable[..., Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
    if not path:
        return {}
    if loader is None:
        from hivemind.jepa.heldout_adapter_gate import load_promotable_adapter as loader  # noqa: PLC0415
    out = {}
    for aid, ent in json.loads(Path(path).read_text(encoding="utf-8")).items():
        reg = loader(Path(ent["registry"]), Path(ent["adapter_dir"]))  # raises AdapterNotPromotable: an unpromoted adapter never reaches the eval
        out[aid] = {"tier": ent["tier"], "ollama_tag": ent["ollama_tag"], "receipt_sha256": str(reg.get("receipt_file_sha256", ""))}
    return out


def main(argv: Optional[Sequence[str]] = None, *, promoted_loader: Optional[Callable[..., Dict[str, Any]]] = None) -> int:
    a = build_parser().parse_args(argv)
    if a.test_ledger is None:
        a.test_ledger = HUMANEVAL_TEST_LEDGER if a.problem_set == "humaneval-v3" else DEFAULT_TEST_LEDGER
    if a.problem_set == "humaneval-v3" and a.split != "test":
        raise SystemExit("humaneval-v3 has no dev split: select on the MBPP dev split")
    arms = [x.strip().upper() for x in a.arms.split(",") if x.strip()]
    if any(x not in ARMS for x in arms) or "R" not in arms:
        raise SystemExit(f"--arms must be a subset of {ARMS} containing R")
    arms = [x for x in ARMS if x in arms]
    if a.fake and a.test_ledger.resolve() == DEFAULT_TEST_LEDGER.resolve():
        raise SystemExit("--fake must not use the real test ledger: pass --test-ledger <tmp path>")
    if not a.fake and not a.owner_t4_go:
        raise SystemExit("refusing a real run without --owner-t4-go")
    if a.receipt.exists():
        raise SystemExit(f"{a.receipt} exists: receipts are never overwritten")
    try:
        url_ok = None if a.fake else check_base_url(a.ollama_url)
        promoted = load_promoted(a.promoted_adapters, promoted_loader)
        router = Router() if ("T" in arms or "U" in arms) else None
        if not gate_mod.gate_available():
            raise EvalError("sandbox gate unavailable (fail closed)")
        if hashlib_file(Path(layer.__file__)) != LAYER_SHA256 and not a.fake:
            raise EvalError("gwaya_property_layer.py differs from the registered layer")
        if a.problem_set == "humaneval-v3":
            items = humaneval_items(a.fake_items if a.fake else None)
        elif a.fake:
            items = fake_items(a.fake_items)
        else:
            items = mbpp_full_test_items()
            code_ids_sha = hashlib.sha256(json.dumps(sorted(i.key for i in items)).encode()).hexdigest()
            if len(items) != FRESH_N or code_ids_sha != FRESH_IDS_SHA256:
                raise EvalError(f"fresh MBPP set differs from the pre-registration: n={len(items)} sha256={code_ids_sha}")
            twins = train_twin_keys(items)
            if a.domain_items:
                items += domain_items_from_file(a.domain_items)
        for it in items:
            it.validate()
        items = assign_splits(items) if a.problem_set == "mbpp-fresh" else items
        sel_ids = [i.key for i in items if i.split == a.split]
        ids_sha = hashlib.sha256(json.dumps(sel_ids).encode()).hexdigest()
        cfg = config_dict(arms, promoted, router.policy_sha256 if router else "")
        cfg_sha = canonical_sha256(cfg)
        receipt: Dict[str, Any] = {"schema": SCHEMA, "mode": "fake-selfcheck" if a.fake else "t4-real", "evidence": not a.fake, "split": a.split, "config": cfg,
                                   "config_sha256": cfg_sha, "ids_sha256": ids_sha, "n_ids": len(sel_ids), "frontier_fallback": False, "interlock_mode": "STAGE0_SAFE_INTERLOCK",
                                   "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "scripts", "src", "third_party")),
                                   "started_utc": datetime.now(timezone.utc).isoformat()}
        receipt["problem_set"] = a.problem_set
        if not a.fake and a.problem_set == "mbpp-fresh":
            receipt["train_twin_keys"] = twins  # prompt text equal to an MBPP train problem; kept in the set, reported for a sensitivity check
        if a.split == "test":
            if not a.fake:
                if not a.dev_receipt or not a.dev_receipt.exists():
                    raise EvalError("a real test run needs --dev-receipt (frozen config scored on dev first)")
                dev = json.loads(a.dev_receipt.read_text(encoding="utf-8"))
                if dev.get("mode") != "t4-real" or dev.get("split") != "dev" or dev.get("config_sha256") != cfg_sha:
                    raise EvalError("dev receipt is not a real dev run of this frozen config")
                if receipt["dirty"]:
                    raise EvalError("scripts/, src/ or third_party/ has uncommitted changes")
            vault = SingleShotHiddenVault("x4_gwaya_e2e_test", sel_ids)  # in-process second line of defence: one evaluate_once per process
            consume_test_split(a.test_ledger, ids_sha, cfg_sha, receipt["mode"])
        run = _run_fake if a.fake else _run_real
        body = (lambda runner: vault.evaluate_once(lambda _ids: evaluate(items, "test", arms, runner))["result"]) if a.split == "test" else (lambda runner: evaluate(items, "dev", arms, runner))
        receipt.update(run(a, items, arms, router, promoted, body))
        del url_ok
    except EvalError as exc:
        raise SystemExit(f"refused: {exc}") from None
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"mode": receipt["mode"], "split": a.split, "decision": receipt.get("result", {}).get("decision"), "receipt_sha256": receipt["receipt_sha256"]}, indent=1))
    return 0


def hashlib_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _run_fake(a: argparse.Namespace, items: Sequence[Item], arms: Sequence[str], router: Optional[Router], promoted: Dict[str, Dict[str, Any]], body: Callable[[Runner], Any]) -> Dict[str, Any]:
    from e16_fake_ollama import FakeOllama  # noqa: PLC0415

    fake = FakeOllama({i.user_text.strip(): i.reference for i in items})  # the user turn starts with the stripped prompt (HumanEval prompts start with a newline)
    url = fake.start()
    try:
        runner = Runner(oll.Client(check_base_url(url)), router, promoted)
        return {"result": body(runner)}
    finally:
        fake.stop()


def _run_real(a: argparse.Namespace, items: Sequence[Item], arms: Sequence[str], router: Optional[Router], promoted: Dict[str, Dict[str, Any]], body: Callable[[Runner], Any]) -> Dict[str, Any]:
    client = oll.Client(check_base_url(a.ollama_url))
    own = list(gl.TIER_MODELS.values()) + [v["ollama_tag"] for v in promoted.values()]
    foreign = foreign_models(client, own)
    if foreign:
        raise EvalError(f"another model is resident ({foreign}); not evicting it")
    free = probe_free_vram_mib()
    vram_guard(free, 6000)  # room for the 7b tier above the floor
    if not SHARED_LEASE_PATH.exists():
        raise EvalError("shared GPU lease script not found")
    got = subprocess.run([sys.executable, str(SHARED_LEASE_PATH), "acquire", "--holder", LEASE_HOLDER, "--purpose", "X4xGWAYA e2e evaluation", "--ttl", str(LEASE_TTL_S),
                          "--pid", str(os.getpid())], capture_output=True, text=True)
    if got.returncode != 0:
        raise EvalError(f"shared GPU lease refused: {got.stdout}{got.stderr}")
    import t4_gpu_lease as hm_lease  # noqa: PLC0415  (HiveMind-side T4 lease, taken in addition to the shared one, as the GW-H1/H2 runners do)

    lease = hm_lease.Lease()
    try:
        if not lease.try_acquire({"holder": LEASE_HOLDER, "pid": os.getpid()}):
            raise EvalError("HiveMind T4 lease is held by someone else")
        runner = Runner(client, router, promoted, probe_free_vram_mib, True, lambda m: print(m, flush=True))
        out = {"free_vram_before_mib": free, "result": body(runner)}
    finally:
        for model in own:  # only models this run may have loaded; a foreign model was refused above and is never touched
            try:
                client.unload(model)
            except oll.OllamaError:
                pass
        lease.release()
        subprocess.run([sys.executable, str(SHARED_LEASE_PATH), "release", "--holder", LEASE_HOLDER], check=False)
    out["free_vram_after_mib"] = probe_free_vram_mib()
    return out


if __name__ == "__main__":
    raise SystemExit(main())
