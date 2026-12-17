#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Executable Step-by-Step JEPA-X^2 Continuous Campaign Runner (GPU-Train / CPU-Infer).

Drives planning, FinOps budgeting, warm-start checkpoint auditing, Stage-2 CPU Python
oracle verification, and exact GPU-train / CPU-infer command emission in strict canonical order:
  1. lean4 -> 2. python -> 3. rust_verus -> 4. bio -> 5. phys -> 6. quantum
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import python_jepa_x2_oracle_verifier as py_oracle  # noqa: E402

from hivemind.jepa.jepa_x2_continuous_pipeline import (  # noqa: E402
    build_continuous_campaign_plan_receipt,
    build_stage_commands,
    resolve_ordered_stages,
)

DEFAULT_RECEIPT_PATH = (
    REPO_ROOT
    / "artifacts"
    / "experiments"
    / "JEPA_X2_CONTINUOUS_CAMPAIGN_PLAN_RECEIPT_2026-12-16.json"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="JEPA-X^2 6-Stage Continuous Campaign Orchestrator.")
    parser.add_argument(
        "--mode",
        choices=("plan", "emit-gpu-commands", "cpu-infer-verify"),
        default="plan",
    )
    parser.add_argument("--gpu", choices=("t4", "l4", "local_rtx2070"), default="t4")
    parser.add_argument(
        "--stages",
        default="",
        help="Comma-separated subset of lean4,python,rust_verus,bio,phys,quantum (default: all 6 in order).",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args()

    stage_list = [s.strip() for s in args.stages.split(",") if s.strip()] or None
    specs = resolve_ordered_stages(stage_list)

    if args.mode == "emit-gpu-commands":
        cmds = [build_stage_commands(s, gpu_profile=args.gpu) for s in specs]
        print(json.dumps({"gpu_profile": args.gpu, "stages": cmds}, indent=2))
        return 0

    py_check = py_oracle.run_self_check()
    py_summary = {
        "total_tasks": py_check["total_tasks"],
        "reference_passed": py_check["reference_passed"],
        "decoy_rejected": py_check["decoy_rejected"],
        "all_verified": py_check["all_verified"],
        "gpu_vram_mib": py_check["gpu_vram_mib"],
    }
    if args.mode == "cpu-infer-verify":
        print(json.dumps(py_summary, indent=2))
        return 0 if py_check["all_verified"] else 1

    receipt = build_continuous_campaign_plan_receipt(
        repo_root=REPO_ROOT,
        gpu_profile=args.gpu,
        stages=[s.domain_key for s in specs],
        python_oracle_summary=py_summary,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote sealed JEPA-X^2 continuous campaign receipt to {args.output} (sha256={receipt['receipt_sha256'][:16]}...)")
    print(
        f"FinOps ({args.gpu}): {receipt['finops_audit_selected']['total_max_gpu_hours']}h max -> "
        f"${receipt['finops_audit_selected']['est_total_campaign_usd']:.2f} / "
        f"${receipt['finops_audit_selected']['monthly_budget_usd']:.2f} "
        f"({receipt['finops_audit_selected']['budget_utilization_pct']}% of monthly budget)"
    )
    print(
        f"Stage 2 Python CPU Oracle: {py_summary['reference_passed']}/{py_summary['total_tasks']} ref pass, "
        f"{py_summary['decoy_rejected']}/{py_summary['total_tasks']} decoy reject"
    )
    return 0 if (receipt["finops_audit_selected"]["compliant"] and py_summary["all_verified"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
