#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Run 9 (5 seeds): Run 8F recipe, control negatives, balanced LeanMaster corpus as extra TRAINING data only.

Pre-registered in docs/E_LEANLM_RUN9_5SEED_PREREGISTRATION.md. Trap sets and donors are those of Run 8 (the extra records are
appended after they are built). Usage: one seed per call, e.g. --seed 20261202 --corpus <balanced.jsonl> --out-dir <dir>.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    os.environ["RUN9_SEED"] = str(args.seed)
    os.environ["RUN9_CORPUS"] = str(args.corpus)
    import run_jepa_leanlm_run9_r8_copy as r8copy

    sys.modules["run_jepa_leanlm_run8_overnight_limits_t4"] = r8copy
    import run_jepa_leanlm_trap_v3_t4 as tv3

    return tv3.main(["--arm", "control", "--steps", str(args.steps), "--out-dir", str(args.out_dir)])


if __name__ == "__main__":
    raise SystemExit(main())
