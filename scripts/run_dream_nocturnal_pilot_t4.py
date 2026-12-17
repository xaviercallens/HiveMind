#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Two-phase nocturnal Dream pilot runner (Tesla T4, fail-closed, dry-run by default).

Implements the owner-approved two-phase Dream policy (2026-12-17):
  - Phase A (`--phase self_learn`, default): oracle-verified local student traces ONLY, paired
    with a mandatory 50/50 balanced shuffled-label negative control arm.
  - Phase B (`--phase teacher_student`): requires BOTH `--owner-approved-pilot` AND a valid,
    SHA-256-sealed `--prereg` JSON (`max_pairs <= 250`, `max_teacher_ratio <= 0.50`, Phase A
    baseline receipt present). Preserves the 2026-12-04 freeze on ad-hoc teacher distillation.

Safety invariants (AGENTS.md):
  - Dry-run is the default; GPU training runs ONLY with `--execute`.
  - Dry-run NEVER appends to `artifacts/telemetry/dream_distillation_runs.jsonl` (so the 4-hour
    progress reporter never reports a planned run as an executed live run).
  - Refuses execution if `--hold-file` exists (exit code 2).
  - Refuses any output or log path touching `/opt/hivemind/t4/`.
  - Live execution requires `>= 4,300 MiB` free VRAM on `nvidia-smi` and caps total runtime at
    `--max-gpu-seconds <= 7200` (split 50/50 between treatment and shuffled-control arms).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.dream_pilot_gate import (  # noqa: E402
    DREAM_PHASES,
    DREAM_PLAN_SCHEMA,
    DREAM_RUN_SCHEMA,
    MAX_GPU_SECONDS_CAP,
    MIN_FREE_VRAM_MIB,
    PHASE_B_MAX_PAIRS_CAP,
    PHASE_B_MAX_TEACHER_RATIO,
    build_treatment_and_control_candidates,
    evaluate_dream_ratchet,
    filter_dream_traces,
    guard_output_path,
    seal_sha256,
    validate_phase_b_preregistration,
)
from hivemind.jepa.openweight_cascade_monitor import export_cascade_to_dream_jsonl  # noqa: E402

SUPPORTED_DOMAINS: tuple[str, ...] = ("bio", "gwaya", "lean4", "python", "quantum", "rust_verus")
DEFAULT_CASCADE_LOG = ROOT / "artifacts" / "telemetry" / "openweight_cascade_events.jsonl"
DEFAULT_DREAM_LOG = ROOT / "artifacts" / "telemetry" / "dream_distillation_runs.jsonl"
DPO_DRIVER = ROOT / "scripts" / "train_jepa_x2_nearmiss_dpo_t4.py"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows)
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    safe = guard_output_path(path)
    safe.parent.mkdir(parents=True, exist_ok=True)
    with safe.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _check_live_vram() -> int:
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi is None:
        raise RuntimeError("nvidia-smi not found; refusing live GPU Dream execution on CPU-only host.")
    out = subprocess.check_output(
        [nvsmi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0].strip()
    free_mib = int(out)
    if free_mib < MIN_FREE_VRAM_MIB:
        raise RuntimeError(f"REFUSED: T4 free VRAM {free_mib} MiB < {MIN_FREE_VRAM_MIB} MiB floor.")
    return free_mib


def _handle_record_ratchet(args: argparse.Namespace) -> int:
    for flag in ("run_id", "treatment_auroc", "treatment_ci_low", "base_auroc", "control_auroc"):
        if getattr(args, flag) in (None, ""):
            print(f"REFUSED: --record-ratchet requires --{flag.replace('_', '-')}.", file=sys.stderr)
            return 2
    verdict = evaluate_dream_ratchet(
        treatment_auroc=float(args.treatment_auroc),
        treatment_ci_low=float(args.treatment_ci_low),
        base_auroc=float(args.base_auroc),
        control_auroc=float(args.control_auroc),
        heldout_regressions=int(args.heldout_regressions),
    )
    entry = seal_sha256(
        {
            "schema": DREAM_RUN_SCHEMA,
            "recorded_at_utc": _utc_now(),
            "run_id": str(args.run_id),
            "phase": args.phase,
            "domain": args.domain,
            "status": "SCORED",
            **verdict,
        }
    )
    _append_jsonl(args.dream_log, entry)
    print(json.dumps(entry, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", default="self_learn", choices=list(DREAM_PHASES))
    ap.add_argument("--domain", default="python", choices=list(SUPPORTED_DOMAINS))
    ap.add_argument("--cascade-log", type=Path, default=DEFAULT_CASCADE_LOG)
    ap.add_argument("--dream-log", type=Path, default=DEFAULT_DREAM_LOG)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "dream_runs" / "latest")
    ap.add_argument("--hold-file", type=Path, default=None, help="if this file exists, exit 2 (BLOCKED)")
    ap.add_argument("--prereg", type=Path, default=None, help="SHA-256-sealed Phase B preregistration JSON")
    ap.add_argument("--owner-approved-pilot", action="store_true", help="explicit owner gate for Phase B")
    ap.add_argument("--scale", default="3b", choices=["1.5b", "3b", "7b"])
    ap.add_argument("--mode", default="simpo", choices=["simpo", "norm_dpo"])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--max-pairs", type=int, default=PHASE_B_MAX_PAIRS_CAP)
    ap.add_argument("--max-teacher-ratio", type=float, default=PHASE_B_MAX_TEACHER_RATIO)
    ap.add_argument("--min-pairs", type=int, default=24)
    ap.add_argument("--allow-small-batch", action="store_true", help="allow >= 2 pairs in dry-run smoke checks")
    ap.add_argument("--max-gpu-seconds", type=int, default=3600)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--execute", action="store_true", help="launch live T4 training for treatment + shuffled control")
    ap.add_argument("--record-ratchet", action="store_true", help="record an audited held-out ratchet verdict to --dream-log")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--treatment-auroc", type=float, default=None)
    ap.add_argument("--treatment-ci-low", type=float, default=None)
    ap.add_argument("--base-auroc", type=float, default=None)
    ap.add_argument("--control-auroc", type=float, default=None)
    ap.add_argument("--heldout-regressions", type=int, default=0)
    args = ap.parse_args(argv)

    if args.record_ratchet:
        return _handle_record_ratchet(args)

    if args.hold_file is not None and args.hold_file.exists():
        print(f"BLOCKED_HOLD_FILE: operator hold file present at {args.hold_file}", file=sys.stderr)
        return 2
    if not (120 <= int(args.max_gpu_seconds) <= MAX_GPU_SECONDS_CAP):
        print(f"REFUSED: --max-gpu-seconds must be in [120, {MAX_GPU_SECONDS_CAP}].", file=sys.stderr)
        return 2
    try:
        out_dir = guard_output_path(args.output_dir)
        guard_output_path(args.dream_log)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    prereg_doc: dict[str, Any] | None = None
    max_pairs = int(args.max_pairs)
    max_teacher_ratio = float(args.max_teacher_ratio)
    if args.phase == "teacher_student":
        if not args.owner_approved_pilot:
            print("REFUSED: Phase B (teacher_student) requires --owner-approved-pilot.", file=sys.stderr)
            return 2
        if args.prereg is None or not args.prereg.is_file():
            print("REFUSED: Phase B (teacher_student) requires an existing --prereg JSON file.", file=sys.stderr)
            return 2
        try:
            prereg_doc = json.loads(args.prereg.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"REFUSED: unreadable --prereg JSON: {exc}", file=sys.stderr)
            return 2
        errs = validate_phase_b_preregistration(prereg_doc)
        if errs:
            print("REFUSED: invalid Phase B preregistration: " + "; ".join(errs), file=sys.stderr)
            return 2
        max_pairs = min(max_pairs, int(prereg_doc["max_pairs"]))
        max_teacher_ratio = min(max_teacher_ratio, float(prereg_doc["max_teacher_ratio"]))

    raw_rows = _read_jsonl(args.cascade_log)
    try:
        selected, filter_stats = filter_dream_traces(
            raw_rows,
            phase=args.phase,
            domain=args.domain,
            max_pairs=max_pairs,
            max_teacher_ratio=max_teacher_ratio,
        )
    except ValueError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    min_req = 2 if (not args.execute and args.allow_small_batch) else int(args.min_pairs)
    if len(selected) < min_req:
        print(
            f"BLOCKED_INSUFFICIENT_TRACES: kept {len(selected)} < required {min_req} ({json.dumps(filter_stats, sort_keys=True)}).",
            file=sys.stderr,
        )
        return 2

    treatment_rows, control_rows, pair_meta = build_treatment_and_control_candidates(selected, seed=int(args.seed))
    out_dir.mkdir(parents=True, exist_ok=True)
    export_counts = export_cascade_to_dream_jsonl(selected, out_dir / "exports")
    trt_path = out_dir / "treatment_candidates.jsonl"
    ctrl_path = out_dir / "shuffled_control_candidates.jsonl"
    _write_jsonl(trt_path, treatment_rows)
    _write_jsonl(ctrl_path, control_rows)

    per_arm_budget = int(args.max_gpu_seconds) // 2
    run_id = f"dream_{args.phase}_{args.domain}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    plan = seal_sha256(
        {
            "schema": DREAM_PLAN_SCHEMA,
            "run_id": run_id,
            "created_at_utc": _utc_now(),
            "execute": bool(args.execute),
            "phase": args.phase,
            "domain": args.domain,
            "scale": args.scale,
            "mode": args.mode,
            "steps": int(args.steps),
            "per_arm_gpu_seconds": per_arm_budget,
            "min_free_vram_mib": MIN_FREE_VRAM_MIB,
            "prereg_sha256": prereg_doc.get("prereg_sha256") if prereg_doc else None,
            "filter_stats": filter_stats,
            "export_counts": export_counts,
            "pair_meta": pair_meta,
            "treatment_candidates": str(trt_path),
            "control_candidates": str(ctrl_path),
        }
    )
    plan_path = out_dir / f"dream_{args.phase}_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if not args.execute:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    free_mib = _check_live_vram()
    arm_results: dict[str, Any] = {}
    for arm_name, cand_path in (("treatment", trt_path), ("shuffled_control", ctrl_path)):
        arm_out = out_dir / f"arm_{arm_name}"
        cmd = [
            sys.executable,
            str(DPO_DRIVER),
            "--domain",
            args.domain,
            "--candidates",
            str(cand_path),
            "--output-dir",
            str(arm_out),
            "--scale",
            args.scale,
            "--mode",
            args.mode,
            "--steps",
            str(int(args.steps)),
            "--max-gpu-seconds",
            str(per_arm_budget),
            "--seed",
            str(int(args.seed)),
        ]
        proc = subprocess.run(cmd, cwd=ROOT, check=False)
        arm_results[arm_name] = {"returncode": int(proc.returncode), "output_dir": str(arm_out)}
        if proc.returncode != 0:
            break

    both_ok = all(r.get("returncode") == 0 for r in arm_results.values()) and len(arm_results) == 2
    run_entry = seal_sha256(
        {
            "schema": DREAM_RUN_SCHEMA,
            "run_id": run_id,
            "recorded_at_utc": _utc_now(),
            "phase": args.phase,
            "domain": args.domain,
            "status": "AWAITING_HELDOUT_SCORE" if both_ok else "ARM_FAILED",
            "ratchet_passed": False,
            "live_free_vram_mib_at_start": free_mib,
            "plan_sha256": plan["receipt_sha256"],
            "filter_stats": filter_stats,
            "arms": arm_results,
        }
    )
    _append_jsonl(args.dream_log, run_entry)
    print(json.dumps(run_entry, indent=2, sort_keys=True))
    return 0 if both_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
