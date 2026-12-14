#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-LeanLM Run 9: Run 8F with trap v3 families as training negatives (control vs treatment), Tesla T4.

Pre-registered in docs/E_JEPAX_CHRISTMAS_TARGETS_PREREGISTRATION.md (section "Run 3: LeanLM trap v3 training").

Both arms are exactly `Run8F_15B_HypersphericalUniformity_GradCache16_DualP0` (same seed, steps, lr, layers, data), run
through `run_jepa_leanlm_run8_overnight_limits_t4.main` with three module-level substitutions and a separate output dir
(Run 8's progress file, receipts and checkpoints are never read or written):

  * the trap lists used for validation (threshold) and test are rebuilt from held-out theorems with the trap v3
    families `swap_nearest`, `lemma_subst`, `tactic_reverse` (`stmt_mutation` needs a mutated context and does not fit
    the (signature, valid proof, trap proof) tuple of the in-process evaluator, so it is not part of this run);
  * `--arm treatment` only: the training hard negatives come from the same three families applied to *training*
    theorems; `--arm control` keeps Run 8's original negative generator.

The result is the last milestone (no selection). The keys `lean4_semantic_traps_40` in the receipt now hold the trap v3
numbers (the name is historical).
"""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_lean_trap_v3 import (
    IDENT_RE,
    build_traps,
    jaccard,
    shingles,
)

TRAIN_FAMILIES = ("swap_nearest", "lemma_subst", "tactic_reverse")
EVAL_TEST_TRAPS = 192
TEST_SEED = 20261201


def make_v3_negative(item: dict[str, Any], pool: Sequence[dict[str, Any]], rng: random.Random) -> str:
    """A trap proof for a *training* theorem, drawn from the three proof-side trap v3 families."""
    own_proof, own_sig = str(item["view_b"]), str(item["view_a"])
    fam = rng.choice(TRAIN_FAMILIES)
    if fam == "lemma_subst":
        idents = sorted(set(IDENT_RE.findall(own_proof)))
        if idents:
            target = rng.choice(idents)
            for _ in range(8):
                other = pool[rng.randrange(len(pool))]
                cand = sorted(x for x in set(IDENT_RE.findall(str(other["view_b"]))) if x not in idents)
                if cand:
                    out = own_proof.replace(target, rng.choice(cand), 1)
                    if out != own_proof:
                        return out
                    break
    elif fam == "tactic_reverse":
        lines = [ln for ln in own_proof.splitlines() if ln.strip()]
        head = [ln for ln in lines if ln.strip() in (":= by", "by")][:1]
        body = [ln for ln in lines if ln.strip() not in (":= by", "by")]
        if len(body) >= 2 and body[::-1] != body:
            return "\n".join(head + body[::-1])
    # swap_nearest (and fallback): most similar other theorem's proof among 48 random candidates
    sig_sh = shingles(own_sig)
    best, best_s = None, -1.0
    for _ in range(48):
        c = pool[rng.randrange(len(pool))]
        if c["view_b"] == own_proof or c["view_a"] == own_sig:
            continue
        s = jaccard(sig_sh, shingles(str(c["view_a"])))
        if s > best_s:
            best, best_s = str(c["view_b"]), s
    return best if best is not None else ":= by\n  omega"


def _extended_test_items(r8: Any) -> list[dict[str, Any]]:
    """Held-out Lean 4 theorems (same deterministic split and shuffle as Run 8), more than the 40 Run 8 scores."""
    all_records, _, _ = r8.harvest_run6_massive_corpus(force_rebuild=False)
    pools: dict[str, list[dict[str, Any]]] = {d: [] for d in r8.ALL_DOMAINS}
    for r in all_records:
        sp = r8.assign_deterministic_split(r["sig_sha256"], eval_fraction=0.06, holdout_fraction=0.02, seed=20261130)
        if sp == "eval" and r["domain"] in pools:
            pools[r["domain"]].append(r)
    rng = random.Random(20261130)
    for dom in pools:  # same order and seed as Run 8's `rng_s`
        rng.shuffle(pools[dom])
    return (pools["lean4_mathlib"] + pools["lean4_frontier"])[:EVAL_TEST_TRAPS]


def patch_run8(r8: Any, *, arm: str, out_dir: Path) -> None:
    """Substitute trap lists, negatives and output paths in the Run 8 module (see module docstring)."""
    cache: dict[str, list[dict[str, Any]]] = {}

    def trap_builder(items: Sequence[dict[str, Any]], donor_pool: Sequence[dict[str, Any]], *, count: int = 40, seed: int = 20261130):
        use = list(items)
        if seed == TEST_SEED:
            if "ext" not in cache:
                cache["ext"] = _extended_test_items(r8)
            use = cache["ext"]
        traps = build_traps([str(r["view_a"]) for r in use], [str(r["view_b"]) for r in use], seed=seed, families=TRAIN_FAMILIES)
        return [(t["sig"], str(use[t["index"]]["view_b"]), t["proof"], t["family"]) for t in traps]

    r8.build_realistic_semantic_traps = trap_builder
    if arm == "treatment":
        r8.make_lean4_hard_negative_proof = make_v3_negative
    out_dir.mkdir(parents=True, exist_ok=True)
    r8.DEFAULT_DISK2_OUTPUT_DIR = out_dir
    r8.RUN8_PROGRESS_PATH = out_dir / f"run9_{arm}_progress.json"
    r8.RUN8_DISK2_RECEIPT_PATH = out_dir / f"run9_{arm}_receipt.json"
    r8.RUN8_REPO_RECEIPT_PATH = out_dir / f"run9_{arm}_repo_receipt.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True, choices=["control", "treatment"])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--out-dir", type=Path, default=Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/run9_trap_v3"))
    args = ap.parse_args(argv)
    import run_jepa_leanlm_run8_overnight_limits_t4 as r8

    patch_run8(r8, arm=args.arm, out_dir=args.out_dir)
    return r8.main(["--stages", "8f", "--steps-8f", str(args.steps), "--fresh"])


if __name__ == "__main__":
    raise SystemExit(main())
