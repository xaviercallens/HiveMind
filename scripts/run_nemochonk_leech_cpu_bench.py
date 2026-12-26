#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only empirical benchmark CLI for exact Leech (Lambda_24) vs E8 vs Z quantization targeting Nano-Light-31%."""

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

from hivemind.compress.leech_quantizer import build_t4_and_rtx2070_nano_light_31pct_plan  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--receipt",
        type=Path,
        default=ROOT / "artifacts" / "experiments" / "E_M5_LEECH_NANO_LIGHT_CPU_BENCH_2026-12-25.json",
    )
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    report = build_t4_and_rtx2070_nano_light_31pct_plan()
    elapsed_s = round(time.perf_counter() - t0, 3)
    report["recorded_at_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    report["cpu_bench_wall_seconds"] = elapsed_s

    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "schema": report["schema"],
        "t4_gpu_used_mib": report["t4_gpu_used_mib"],
        "cpu_bench_wall_seconds": elapsed_s,
        "receipt_sha256": report["receipt_sha256"],
        "golay_g24": report["golay_g24_verification"],
        "leech_nsm": report["leech_voronoi_nsm_verification"],
        "bpd_1_5_with_paley_h24": {
            "rel_mse_e8_over_z": report["empirical_benchmarks"]["bpd_1_5_with_paley_h24"]["rel_mse_e8_over_z"],
            "rel_mse_leech_over_z": report["empirical_benchmarks"]["bpd_1_5_with_paley_h24"]["rel_mse_leech_over_z"],
            "rel_mse_leech_over_e8": report["empirical_benchmarks"]["bpd_1_5_with_paley_h24"]["rel_mse_leech_over_e8"],
            "leech_gain_db_over_z": report["empirical_benchmarks"]["bpd_1_5_with_paley_h24"]["leech_gain_db_over_z"],
            "leech_gain_db_over_e8": report["empirical_benchmarks"]["bpd_1_5_with_paley_h24"]["leech_gain_db_over_e8"],
            "leech_beats_e8_and_z": report["empirical_benchmarks"]["bpd_1_5_with_paley_h24"]["leech_beats_e8_and_z"],
        },
        "bpd_1_5_no_hadamard_neg_ctrl": {
            "rel_mse_leech_over_z": report["empirical_benchmarks"]["bpd_1_5_negative_control_no_hadamard"][
                "rel_mse_leech_over_z"
            ],
            "leech_gain_db_over_z": report["empirical_benchmarks"]["bpd_1_5_negative_control_no_hadamard"][
                "leech_gain_db_over_z"
            ],
            "leech_snr_db": report["empirical_benchmarks"]["bpd_1_5_negative_control_no_hadamard"]["lattices"][
                "Leech"
            ]["snr_db"],
            "rot_leech_snr_db": report["empirical_benchmarks"]["bpd_1_5_with_paley_h24"]["lattices"]["Leech"]["snr_db"],
        },
        "bpd_2_0_with_paley_h24": {
            "rel_mse_e8_over_z": report["empirical_benchmarks"]["bpd_2_0_with_paley_h24"]["rel_mse_e8_over_z"],
            "rel_mse_leech_over_z": report["empirical_benchmarks"]["bpd_2_0_with_paley_h24"]["rel_mse_leech_over_z"],
            "leech_gain_db_over_z": report["empirical_benchmarks"]["bpd_2_0_with_paley_h24"]["leech_gain_db_over_z"],
            "leech_gain_db_over_e8": report["empirical_benchmarks"]["bpd_2_0_with_paley_h24"]["leech_gain_db_over_e8"],
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
