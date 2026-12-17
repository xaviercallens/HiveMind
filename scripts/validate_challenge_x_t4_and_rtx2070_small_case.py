#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CLI Runner for T4 (16 GB) + Consumer RTX 2070 (8 GB) Small-Case JEPA-X Validation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hivemind.jepa.small_case_gpu_validator import (  # noqa: E402
    check_gpu_execution_gate,
    fuse_and_validate_two_node_bricks,
    run_small_case_specialist_brick,
    seal_validation_receipt,
)

DRYRUN_RECEIPT_OUT = REPO_ROOT / "artifacts" / "experiments" / "CHALLENGE_X_T4_RTX2070_SMALL_CASE_DRYRUN_RECEIPT.json"
LIVE_RECEIPT_OUT = REPO_ROOT / "artifacts" / "experiments" / "CHALLENGE_X_T4_RTX2070_SMALL_CASE_RECEIPT.json"


def _strip_tensors(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k != "artifacts"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CHALLENGE-X4 Small-Case RTX 2070 + Tesla T4 Validator")
    parser.add_argument(
        "--role",
        choices=["cpu-dry-run", "rtx2070-8gb", "t4-16gb"],
        default="cpu-dry-run",
    )
    parser.add_argument("--unlock-t4", action="store_true", help="Required after embargo date when T4 is free.")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--output", type=Path, default=None, help="Optional explicit receipt output path.")
    args = parser.parse_args(argv)

    if args.role == "cpu-dry-run":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    gate = check_gpu_execution_gate(args.role, unlock_t4=args.unlock_t4)
    device = gate["device"]
    amp_dtype = str(gate["precision_policy"]["autocast_dtype"])

    brick_rtx = run_small_case_specialist_brick(
        role=args.role,
        domain="rtx2070_controllm_reachy",
        device=device,
        steps=args.steps,
        d_model=args.d_model,
        seed=42,
        amp_dtype=amp_dtype,
    )
    brick_t4 = run_small_case_specialist_brick(
        role=args.role,
        domain="t4_lean4_monge",
        device=device,
        steps=args.steps,
        d_model=args.d_model,
        seed=137,
        v0_shared=brick_rtx["artifacts"]["v0"],
        amp_dtype=amp_dtype,
    )
    fusion = fuse_and_validate_two_node_bricks(brick_rtx, brick_t4)

    receipt = seal_validation_receipt(
        {
            "schema": "hivemind.jepa_x.t4_rtx2070_small_case_receipt/1",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "role": args.role,
            "gate": gate,
            "brick_rtx2070": _strip_tensors(brick_rtx),
            "brick_t4": _strip_tensors(brick_t4),
            "two_node_fusion": fusion,
        }
    )
    out_path = args.output or (DRYRUN_RECEIPT_OUT if args.role == "cpu-dry-run" else LIVE_RECEIPT_OUT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
