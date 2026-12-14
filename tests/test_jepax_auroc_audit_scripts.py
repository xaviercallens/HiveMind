# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Pure-function tests for the 2026-12-13 JEPA-X AUROC audit scripts (no model, no GPU, no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


trap = _load("benchmark_lean_trap_v3")
cve = _load("rescore_cve_dpo_dedup")

SIGS = [
    "theorem a1 (n : Nat) : n + 0 = n",
    "theorem a2 (n : Nat) : 0 + n = n",
    "theorem b1 (x y : Nat) (h : x ≤ y) : x ≤ y + 1",
    "theorem c1 (p q : Prop) (hp : p) (hq : q) : p ∧ q",
    "theorem d1 (m : Nat) : m * 1 = m",
    "theorem e1 (s : List Nat) : s.length = s.length",
    "theorem f1 (a b : Nat) : a + b = b + a",
    "theorem g1 (k : Nat) (h : 0 < k) : 1 ≤ k",
]
PROOFS = [
    ":= by\n  simp [Nat.add_zero]",
    ":= by\n  rw [Nat.zero_add]",
    ":= by\n  apply Nat.le_succ_of_le\n  exact h",
    ":= by\n  constructor\n  exact hp\n  exact hq",
    ":= by\n  rw [Nat.mul_one]",
    ":= by\n  rfl",
    ":= by\n  rw [Nat.add_comm]",
    ":= by\n  omega",
]


def test_build_traps_one_per_theorem_never_valid_and_never_forbidden() -> None:
    traps = trap.build_traps(SIGS, PROOFS)
    assert len(traps) == len(SIGS)
    forbidden = {f.strip() for f in trap.FORBIDDEN_TRAPS}
    for i, t in enumerate(traps):
        assert t["family"] in trap.FAMILIES
        assert (t["sig"], t["proof"]) != (SIGS[i], PROOFS[i])
        assert t["proof"].strip() not in forbidden
        if t["family"] == "swap_nearest":
            assert t["proof"] != PROOFS[i] and t["sig"] == SIGS[i]
        if t["family"] == "stmt_mutation":
            assert t["proof"] == PROOFS[i] and t["sig"] != SIGS[i]


def test_build_traps_is_deterministic() -> None:
    assert trap.build_traps(SIGS, PROOFS) == trap.build_traps(SIGS, PROOFS)


def test_auroc_and_ci_bounds() -> None:
    assert trap.auroc([2.0, 3.0], [0.0, 1.0]) == 1.0
    assert trap.auroc([0.0], [1.0]) == 0.0
    assert trap.auroc([1.0], [1.0]) == 0.5
    r = trap.auroc_with_ci([2.0, 3.0, 4.0], [0.0, 1.0, 2.5], n_boot=200)
    assert r["n_traps"] == 3 and r["n_valid"] == 3
    assert 0.0 <= r["ci95"][0] <= r["auroc"] <= r["ci95"][1] <= 1.0


def test_near_duplicate_profile_flags_copies() -> None:
    train = [{"item_id": "t0", "prompt": "Write a safe strcpy in C", "chosen": "strncpy(dst, src, n - 1); dst[n-1] = 0;"}]
    test = [
        {"item_id": "x0", "prompt": "Write a safe strcpy in C", "chosen": "strncpy(dst, src, n - 1); dst[n-1] = 0;"},
        {"item_id": "x1", "prompt": "Parse XML without external entities", "chosen": "parser.resolve_entities = False"},
    ]
    prof = cve.near_duplicate_profile(train, test)
    assert prof[0]["max_prompt_jaccard"] == 1.0 and prof[0]["max_chosen_jaccard"] == 1.0
    assert prof[1]["max_chosen_jaccard"] < 0.3


def test_subset_metrics() -> None:
    rc = [1.0, 2.0, 3.0, 0.5]
    rr = [0.0, 0.5, 1.0, 1.0]
    m = cve.subset_metrics(rc, rr, [0, 1, 2], n_boot=200)
    assert m["n_pairs"] == 3 and m["pref_acc"] == 1.0 and m["dpo_reward_auroc"] == pytest.approx(round(8.5 / 9, 4), abs=1e-4)  # one tie counts 0.5
    assert cve.subset_metrics(rc, rr, []) == {"n_pairs": 0}


run9 = _load("run_jepa_leanlm_trap_v3_t4")


def _items():
    return [{"view_a": s, "view_b": p, "sig_sha256": str(i)} for i, (s, p) in enumerate(zip(SIGS, PROOFS))]


def test_run9_negative_is_never_the_valid_proof_and_is_deterministic() -> None:
    import random

    pool = _items()
    for i, it in enumerate(pool):
        a = run9.make_v3_negative(it, pool, random.Random(i))
        b = run9.make_v3_negative(it, pool, random.Random(i))
        assert a == b and a != it["view_b"] and a.strip()
        assert a.strip() not in {f.strip() for f in trap.FORBIDDEN_TRAPS}


def test_run9_families_restricted_to_proof_side() -> None:
    traps = trap.build_traps(SIGS, PROOFS, families=run9.TRAIN_FAMILIES)
    assert {t["planned_family"] for t in traps} <= set(run9.TRAIN_FAMILIES)
    assert all(t["sig"] == SIGS[t["index"]] for t in traps)
