#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-LeanLM Run 4 (Run 10 driver): Order-sensitive pooling + mixed trap negatives on Tesla T4.

Fixes the three bottlenecks diagnosed in Run 3 (`E_JEPAX_RUN3_TRAP_V3_{CONTROL,TREATMENT}_2026-12-16.json`):
  1. **Mean-pooling permutation blindness:** Run 3 used `masked_mean_pool`, leaving `tactic_reverse`
     AUROC at chance (`0.482` control / `0.493` treatment). Here we replace `r8.masked_mean_pool` with
     `order_sensitive_pooling.make_run8_pool_adapter(mode)` (default `mean_last_hybrid`, preserving
     exact `(B, d)` shape & `ker(V_0)` compatibility while flipping directional slope under reversal).
  2. **Under-training at 400 steps:** Run 3 control was still climbing (`0.6197` at step 200 ->
     `0.6375` at step 400; CVE norm AUROC `0.8573 -> 0.8746`). Default steps raised to `1000` (fits
     inside a single ~2.5 h T4 Spot window) and sequence length up to `256`.
  3. **CVE DPO dilution under 100% trap negatives:** Run 3 treatment dropped CVE DPO AUROC from
     `0.8502` to `0.8099` (`-0.0403`). Here `--trap-neg-ratio` defaults to `0.5` (50% original Run 8
     negatives + 50% Trap v3 negatives drawn strictly from the training split).

Writes strictly into an isolated output directory (`run10_order_sensitive/` by default) so Run 8,
Run 9, and `/opt/hivemind/t4/` are never modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hivemind.jepa.order_sensitive_pooling import (  # noqa: E402
    ORDER_SENSITIVE_POOL_MODES,
    make_run8_pool_adapter,
    measure_reversal_sensitivity,
)

DEFAULT_OUT_DIR = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/run10_order_sensitive")
PROTECTED_T4_PREFIX = "/opt/hivemind/t4"


def _guard_out_dir(out_dir: Path) -> None:
    resolved = str(out_dir.expanduser().resolve())
    if resolved == PROTECTED_T4_PREFIX or resolved.startswith(PROTECTED_T4_PREFIX + "/"):
        raise ValueError(f"REFUSED: output directory '{resolved}' touches protected {PROTECTED_T4_PREFIX}/.")


def patch_run8_order_sensitive(
    r8: Any,
    *,
    arm: str,
    pool_mode: str,
    trap_neg_ratio: float,
    out_dir: Path,
) -> None:
    """Apply Run 3 trap-v3 eval patching plus order-sensitive pooling & mixed hard negatives."""
    import run_jepa_leanlm_trap_v3_t4 as r3

    orig_neg_fn = r8.make_lean4_hard_negative_proof
    # Reuse Run 3's held-out 192-trap eval builder (control mode leaves neg fn intact initially).
    r3.patch_run8(r8, arm="control", out_dir=out_dir)

    if arm == "treatment" and trap_neg_ratio > 0.0:

        def _mixed_negative(item: dict[str, Any], pool: Sequence[dict[str, Any]], rng: random.Random) -> str:
            if rng.random() < trap_neg_ratio:
                return r3.make_v3_negative(item, pool, rng)
            return orig_neg_fn(item, pool, rng)

        r8.make_lean4_hard_negative_proof = _mixed_negative

    if pool_mode != "mean":
        r8.masked_mean_pool = make_run8_pool_adapter(pool_mode)

    tag = f"run10_{arm}_{pool_mode}"
    r8.RUN8_PROGRESS_PATH = out_dir / f"{tag}_progress.json"
    r8.RUN8_DISK2_RECEIPT_PATH = out_dir / f"{tag}_receipt.json"
    r8.RUN8_REPO_RECEIPT_PATH = out_dir / f"{tag}_repo_receipt.json"


def build_dry_run_report(args: argparse.Namespace) -> dict[str, Any]:
    rng = np.random.default_rng(20261217)
    probe_h = rng.standard_normal((4, 8, 32)).astype(np.float32)
    probe_m = np.ones((4, 8), dtype=np.float32)
    probe_m[:, 6:] = 0.0
    sens = measure_reversal_sensitivity(
        probe_h,
        probe_m,
        mode="mean_last_hybrid" if args.pool_mode == "mean" else args.pool_mode,
    )
    return {
        "schema": "hivemind.jepa_leanlm.run4_order_sensitive_plan/1",
        "dry_run": True,
        "arm": args.arm,
        "pool_mode": args.pool_mode,
        "steps": int(args.steps),
        "trap_neg_ratio": float(args.trap_neg_ratio),
        "out_dir": str(args.out_dir),
        "symmetry_probe": sens,
        "preregistered_gate": {
            "eval_traps": 192,
            "wave2_overall_auroc_min": 0.72,
            "wave2_tactic_reverse_min": 0.65,
            "max_cve_dpo_drop": 0.02,
            "max_dual_prose_nll_delta": 0.005,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", required=True, choices=["control", "treatment"])
    ap.add_argument("--pool-mode", default="mean_last_hybrid", choices=[*ORDER_SENSITIVE_POOL_MODES, "mean"])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--trap-neg-ratio", type=float, default=0.5)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if not (0.0 <= args.trap_neg_ratio <= 1.0):
        print("REFUSED: --trap-neg-ratio must be in [0.0, 1.0].", file=sys.stderr)
        return 2
    if not (10 <= args.steps <= 5000):
        print("REFUSED: --steps must be in [10, 5000].", file=sys.stderr)
        return 2
    try:
        _guard_out_dir(args.out_dir)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps(build_dry_run_report(args), indent=2, sort_keys=True))
        return 0

    import run_jepa_leanlm_run8_overnight_limits_t4 as r8

    patch_run8_order_sensitive(
        r8,
        arm=args.arm,
        pool_mode=args.pool_mode,
        trap_neg_ratio=float(args.trap_neg_ratio),
        out_dir=args.out_dir,
    )
    return int(r8.main(["--stages", "8f", "--steps-8f", str(args.steps), "--fresh"]))


if __name__ == "__main__":
    raise SystemExit(main())
