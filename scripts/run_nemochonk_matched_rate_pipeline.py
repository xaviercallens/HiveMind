#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only matched-factorised-rate audit CLI (two-sided checks, H1.6 A2-RoPE, H1.5 KLT+E8 vs Leech)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.compress.nemochonk_lattice_pipeline import run_full_matched_rate_audit  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--receipt",
        type=Path,
        default=ROOT / "artifacts" / "experiments" / "E_M5_MATCHED_RATE_KLT_E8_A2_LEECH_2026-12-25.json",
    )
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    report = run_full_matched_rate_audit()
    elapsed_s = round(time.perf_counter() - t0, 3)
    report["recorded_at_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    report["cpu_wall_seconds"] = elapsed_s

    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "schema": report["schema"],
        "t4_gpu_used_mib": report["t4_gpu_used_mib"],
        "cpu_wall_seconds": elapsed_s,
        "receipt_sha256": report["receipt_sha256"],
        "two_sided_passed": {
            "Z": report["two_sided_decoder_verification"]["Z"]["passed"],
            "A2": report["two_sided_decoder_verification"]["A2"]["passed"],
            "E8": report["two_sided_decoder_verification"]["E8"]["passed"],
            "Leech_G24": report["two_sided_decoder_verification"]["Leech_G24"]["matches_expected_enumerator"],
        },
        "h16_a2_rope_kv": {
            "z2_bpd": report["h16_a2_rope_kv"]["z2"]["measured_bpd"],
            "a2_bpd": report["h16_a2_rope_kv"]["a2"]["measured_bpd"],
            "rel_mse_a2_over_z2": report["h16_a2_rope_kv"]["rel_mse_a2_over_z2"],
            "a2_gain_db_over_z2": report["h16_a2_rope_kv"]["a2_gain_db_over_z2"],
            "passed": report["h16_a2_rope_kv"]["a2_beats_z2_at_matched_rate"],
        },
        "moe_2_0_bpd": report["matched_rate_moe_2_0_bpd"],
        "moe_1_5_bpd": report["matched_rate_moe_1_5_bpd"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
