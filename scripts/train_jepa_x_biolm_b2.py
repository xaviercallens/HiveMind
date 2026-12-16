#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Amendment B2 (docs/E_JEPAX_BIO_QUANTUM_RESCORE_PREREGISTRATION.md): BioLM training with >=12-task validation gate.

Fail-closed wrapper around the validated ker(V_0) BioLM training loop:
  1. Validates the B2 task payload BEFORE loading any model or allocating GPU VRAM:
       - refuses unless len(validation) >= 12 AND len(test_ext) >= 8;
       - verifies tasks_sha256 integrity and difflib dedup (< 0.85 to historical test tasks);
       - refuses any task leaking split == "test".
  2. Supports `--check-only` for fast CPU pre-flight validation in CI or prior to launching a Spot GPU.
  3. When run on GPU (without `--check-only`), delegates to `train_jepa_x_biolm_b1.main(...)` with the
     verified B2 task payload so checkpoint selection runs strictly on the >=12-task validation split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parent
for _p in (str(SCRIPTS), str(SCRIPTS.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_biolm_b2_tasks import (  # noqa: E402
    MIN_EXT_TASKS_B2,
    MIN_VAL_TASKS_B2,
    validate_b2_payload,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks-json", required=True, type=Path)
    ap.add_argument("--start-checkpoint", type=Path, default=None)
    ap.add_argument("--out-checkpoint", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--min-val-tasks", type=int, default=MIN_VAL_TASKS_B2)
    ap.add_argument("--min-ext-tasks", type=int, default=MIN_EXT_TASKS_B2)
    ap.add_argument("--max-iters", type=int, default=4)
    ap.add_argument("--gpu-budget-seconds", type=float, default=9000.0)
    ap.add_argument("--stage-a-steps", type=int, default=20)
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--min-free-vram-mib", type=int, default=11800)
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="Validate Amendment B2 pre-flight gates on CPU without loading any model or GPU.",
    )
    args = ap.parse_args(argv)

    if not args.tasks_json.is_file():
        print(f"ERROR: tasks JSON not found: {args.tasks_json}", file=sys.stderr)
        return 2

    payload = json.loads(args.tasks_json.read_text(encoding="utf-8"))
    try:
        gate = validate_b2_payload(
            payload,
            min_val_tasks=args.min_val_tasks,
            min_ext_tasks=args.min_ext_tasks,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.check_only:
        print(json.dumps({"amendment": "B2", "mode": "check_only", **gate}, indent=2))
        return 0

    missing = [
        flag
        for flag, val in (
            ("--start-checkpoint", args.start_checkpoint),
            ("--out-checkpoint", args.out_checkpoint),
            ("--out", args.out),
        )
        if val is None
    ]
    if missing:
        print(f"ERROR: missing required flags for training run: {', '.join(missing)}", file=sys.stderr)
        return 2

    import train_jepa_x_biolm_b1 as b1_driver

    return int(
        b1_driver.main(
            [
                "--tasks-json",
                str(args.tasks_json),
                "--start-checkpoint",
                str(args.start_checkpoint),
                "--out-checkpoint",
                str(args.out_checkpoint),
                "--out",
                str(args.out),
                "--max-iters",
                str(args.max_iters),
                "--gpu-budget-seconds",
                str(args.gpu_budget_seconds),
                "--stage-a-steps",
                str(args.stage_a_steps),
                "--num-samples",
                str(args.num_samples),
                "--min-free-vram-mib",
                str(args.min_free_vram_mib),
            ]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
