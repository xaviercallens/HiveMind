#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Wave 4 GWAYA-RFT v2 (3B/7B) Tesla T4 Orchestrator reusing the PR #1176 GWAYA bridge.

Scales HiveMind E15 (1.5B, MBPP 65.76% -> 73.93%) to the E16-measured 3B (80.16%) and 7B (85.60%)
tiers (targeting >= 90.0% MBPP-sanitized with Arm A3 + RFT v2), strictly filtering preference
pairs through `evaluate_gwaya_stage0_gate` so trivial placeholders never enter training.

Enforces AGENTS.md guardrails: `/opt/hivemind/t4/` refusal, `>= 4,300 MiB` free VRAM headroom
via `select_gwaya_jepa_x2_plan`, and `<= 21,600s` FinOps GPU ceiling.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.gwaya_jepa_x2_bridge import (  # noqa: E402
    GWAYA_MODEL_TIERS,
    T4_MIN_FREE_VRAM_MIB,
    build_gwaya_dpo_preference_pair,
    select_gwaya_jepa_x2_plan,
)

PROTECTED_T4_PREFIX = "/opt/hivemind/t4"
MAX_GPU_SECONDS_CAP = 21_600


def _guard_out_dir(path: Path) -> None:
    resolved = str(path.expanduser().resolve())
    if resolved == PROTECTED_T4_PREFIX or resolved.startswith(PROTECTED_T4_PREFIX + "/"):
        raise ValueError(f"REFUSED: output path '{resolved}' touches protected {PROTECTED_T4_PREFIX}/.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tier", default="gwaya-lite-7b", choices=sorted(GWAYA_MODEL_TIERS))
    ap.add_argument("--vram-free-mib", type=int, default=11_000)
    ap.add_argument("--raw-pairs-jsonl", type=Path, default=None, help="Optional raw {prompt, accepted, rejected, language} JSONL to filter")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--mode", default="simpo", choices=["simpo", "norm_dpo"])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--max-gpu-seconds", type=int, default=9000)
    ap.add_argument("--allow-exploratory-qwen35", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if not (60 <= args.max_gpu_seconds <= MAX_GPU_SECONDS_CAP):
        print(f"REFUSED: --max-gpu-seconds must be in [60, {MAX_GPU_SECONDS_CAP}].", file=sys.stderr)
        return 2
    try:
        _guard_out_dir(args.output_dir)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    spec = GWAYA_MODEL_TIERS[args.tier]
    if spec.evidence_status == "exploratory_gwenlaya_v4" and not args.allow_exploratory_qwen35:
        print(f"REFUSED: tier '{args.tier}' is exploratory; pass --allow-exploratory-qwen35 explicitly.", file=sys.stderr)
        return 2

    plan_obj = select_gwaya_jepa_x2_plan(
        "Write verified Python/Rust/Lean code passing deterministic oracle tests",
        vram_free_mib=int(args.vram_free_mib),
        allow_exploratory_qwen35=bool(args.allow_exploratory_qwen35),
    )
    headroom_after = int(args.vram_free_mib) - spec.est_vram_mib_4096

    verified_pairs: list[dict[str, Any]] = []
    rejected_count = 0
    if args.raw_pairs_jsonl is not None:
        if not args.raw_pairs_jsonl.is_file():
            print(f"REFUSED: --raw-pairs-jsonl not found: {args.raw_pairs_jsonl}", file=sys.stderr)
            return 2
        for raw in args.raw_pairs_jsonl.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            try:
                vp = build_gwaya_dpo_preference_pair(
                    prompt=str(row["prompt"]),
                    accepted_code=str(row["accepted"]),
                    rejected_code=str(row["rejected"]),
                    language=str(row.get("language") or "python"),
                )
                verified_pairs.append(vp)
            except ValueError:
                rejected_count += 1

    scale = "1.5b" if spec.param_billions < 2.5 else ("3b" if spec.param_billions < 5.0 else "7b")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    filtered_path = args.output_dir / "gwaya_verified_candidates.jsonl"
    if verified_pairs:
        lines: list[str] = []
        for idx, vp in enumerate(verified_pairs):
            lines.append(json.dumps({"id": f"g{idx}_pos", "cluster": f"g{idx}", "label": 1, "prompt": vp["prompt"], "code": vp["chosen"]}))
            lines.append(json.dumps({"id": f"g{idx}_neg", "cluster": f"g{idx}", "label": 0, "prompt": vp["prompt"], "code": vp["rejected"]}))
        filtered_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    train_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_jepa_x2_nearmiss_dpo_t4.py"),
        "--domain", "gwaya",
        "--candidates", str(filtered_path),
        "--output-dir", str(args.output_dir / "dpo_run"),
        "--scale", scale,
        "--backbone", spec.hf_backbone,
        "--mode", args.mode,
        "--steps", str(args.steps),
        "--max-gpu-seconds", str(args.max_gpu_seconds),
    ]

    receipt: dict[str, Any] = {
        "schema": "hivemind.gwaya.rft_v2_plan/1",
        "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "dry_run": bool(args.dry_run),
        "requested_tier": args.tier,
        "hf_backbone": spec.hf_backbone,
        "scale": scale,
        "est_vram_mib_4096": spec.est_vram_mib_4096,
        "vram_free_mib": int(args.vram_free_mib),
        "headroom_after_load_mib": headroom_after,
        "meets_vram_floor": bool(headroom_after >= T4_MIN_FREE_VRAM_MIB),
        "planner_recommendation": plan_obj.to_dict(),
        "verified_pairs_kept": len(verified_pairs),
        "raw_pairs_rejected_by_gate": rejected_count,
        "train_cmd": train_cmd,
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    (args.output_dir / "gwaya_rft_v2_plan.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.dry_run:
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0
    if not verified_pairs:
        print("REFUSED: supply --raw-pairs-jsonl with verified non-placeholder pairs for live RFT v2.", file=sys.stderr)
        return 2
    if headroom_after < T4_MIN_FREE_VRAM_MIB:
        print(
            f"REFUSED: tier '{args.tier}' leaves only {headroom_after} MiB headroom (< {T4_MIN_FREE_VRAM_MIB} MiB). "
            "Pause background governor or select a smaller tier.",
            file=sys.stderr,
        )
        return 1
    return int(subprocess.run(train_cmd, check=False).returncode)


if __name__ == "__main__":
    raise SystemExit(main())
