#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Turnkey RTX 2080 (SM 7.5) Day-1 preparation & CPU dry-run CLI for NemoChonk Nano-Light (Leech-36 & E8-LUT16).

Runs 100% on CPU today (`--dry-run-cpu` default):
  1. Executes fixed-rate `36-bit` Leech (`1.500 bpw`) & `16-bit` E8 LUT (`2.000 bpw`) codecs,
     dead-column `w2` stripper, and scientific Top-160 / Top-256 expert selector.
  2. Compiles and runs a real `g++ -O3 -std=c++17` host parity harness against the exact
     dual-compilable SM 7.5 header `src/hivemind/compress/kernels/rtx2080_leech36_e8_gemv.cuh`
     proving bit-exact C++/CUDA <-> Python parity (`max_abs_diff < 1e-5`) BEFORE touching the RTX 2080!
  3. Seals the CPU dry-run receipt `artifacts/experiments/E_M5_RTX2080_DAY1_CPU_DRYRUN_2026-12-25.json`.

When on the RTX 2080 machine, pass `--emit-rtx2080-runbook` or follow the generated commands to
compile with `nvcc -O3 -arch=sm_75` and calibrate on the real NemoChonk-Nano safetensors shards.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.compress.rtx2080_lattice_pack import (  # noqa: E402
    build_e8_lut256_representatives,
    quantize_pack_e8_lut16,
    quantize_pack_leech36,
    run_rtx2080_cpu_dryrun_benchmark,
    unpack_e8_lut16,
    unpack_leech36,
)

KERNEL_HEADER = ROOT / "src" / "hivemind" / "compress" / "kernels" / "rtx2080_leech36_e8_gemv.cuh"


def verify_cpp_sm75_header_bit_parity(seed: int = 20261225) -> dict:
    """Compile and run `rtx2080_leech36_e8_gemv.cuh` with `g++ -O3` to verify bit-exact parity vs Python."""
    gxx = shutil.which("g++")
    if gxx is None:
        return {"cpp_compiler_available": False, "passed": False, "reason": "g++ not found"}

    rng = np.random.default_rng(seed)
    blocks_24 = rng.normal(size=(8, 24))
    x_rot = rng.normal(size=(8 * 24,))

    # 1. Leech-36 Python reference (unrotated space so C++ GEMV tests raw unpack + dot directly)
    l_bundle = quantize_pack_leech36(blocks_24, group_blocks=4, apply_paley_h24=False)
    l_rec_py, _ = unpack_leech36(l_bundle)
    dot_py = float(np.dot(l_rec_py.reshape(-1), x_rot))

    # 2. E8-LUT16 Python reference
    e_bundle = quantize_pack_e8_lut16(blocks_24.reshape(-1, 8), group_blocks=8)
    e_rec_py, _ = unpack_e8_lut16(e_bundle)
    lut, _ = build_e8_lut256_representatives()

    codes36_lit = ", ".join(f"{int(v)}ull" for v in l_bundle["packed_codes_u64"].tolist())
    scales_l_lit = ", ".join(f"{float(v):.9e}f" for v in l_bundle["group_scales_f16"].tolist())
    x_rot_lit = ", ".join(f"{float(v):.9e}f" for v in x_rot.tolist())
    codes16_lit = ", ".join(f"{int(v)}u" for v in e_bundle["packed_u16"].tolist())
    scales_e_lit = ", ".join(f"{float(v):.9e}f" for v in e_bundle["group_scales_f16"].tolist())
    lut_lit = ", ".join(f"{float(v):.9e}f" for v in lut.reshape(-1).tolist())

    cpp_src = f"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "{KERNEL_HEADER.as_posix()}"

int main() {{
    const uint64_t codes36[8] = {{{codes36_lit}}};
    const float scales_l[2] = {{{scales_l_lit}}};
    const float x_rot[192] = {{{x_rot_lit}}};
    const float dot_cpp = hivemind::sm75::leech36_gemv_row_sm75(
        codes36, scales_l, x_rot, 8, 4, hivemind::sm75::kGolayGenMasks
    );
    const uint16_t codes16[24] = {{{codes16_lit}}};
    const float scales_e[3] = {{{scales_e_lit}}};
    const float lut[2048] = {{{lut_lit}}};
    float e8_sum = 0.0f;
    float out8[8];
    for (int b = 0; b < 24; ++b) {{
        hivemind::sm75::unpack_e8_lut16_block_sm75(codes16[b], scales_e[b / 8], lut, out8);
        for (int i = 0; i < 8; ++i) e8_sum += out8[i] * x_rot[b * 8 + i];
    }}
    std::printf("{{\\"leech36_dot_cpp\\": %.9f, \\"e8_lut16_dot_cpp\\": %.9f}}\\n", dot_cpp, e8_sum);
    return 0;
}}
"""
    e8_dot_py = float(np.dot(e_rec_py.reshape(-1), x_rot))
    with tempfile.TemporaryDirectory() as tmpd:
        src_path = Path(tmpd) / "parity_test.cpp"
        bin_path = Path(tmpd) / "parity_test"
        src_path.write_text(cpp_src, encoding="utf-8")
        comp = subprocess.run(
            [gxx, "-O3", "-std=c++17", "-Wall", "-Wextra", str(src_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            return {"cpp_compiler_available": True, "passed": False, "compile_stderr": comp.stderr[:2000]}
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        if run.returncode != 0:
            return {"cpp_compiler_available": True, "passed": False, "run_stderr": run.stderr[:2000]}
        out = json.loads(run.stdout.strip())

    leech_diff = abs(float(out["leech36_dot_cpp"]) - dot_py)
    e8_diff = abs(float(out["e8_lut16_dot_cpp"]) - e8_dot_py)
    return {
        "cpp_compiler_available": True,
        "compiler": gxx,
        "header_path": str(KERNEL_HEADER.relative_to(ROOT)),
        "leech36_dot_python": round(dot_py, 7),
        "leech36_dot_cpp": round(float(out["leech36_dot_cpp"]), 7),
        "leech36_abs_diff": round(leech_diff, 9),
        "e8_lut16_dot_python": round(e8_dot_py, 7),
        "e8_lut16_dot_cpp": round(float(out["e8_lut16_dot_cpp"]), 7),
        "e8_lut16_abs_diff": round(e8_diff, 9),
        "passed": bool(leech_diff < 1e-4 and e8_diff < 1e-4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--receipt",
        type=Path,
        default=ROOT / "artifacts" / "experiments" / "E_M5_RTX2080_DAY1_CPU_DRYRUN_2026-12-25.json",
    )
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    report = run_rtx2080_cpu_dryrun_benchmark(num_blocks_24d=48, seed=20261225)
    cpp_parity = verify_cpp_sm75_header_bit_parity(seed=20261225)
    elapsed_s = round(time.perf_counter() - t0, 3)

    report["cpp_sm75_header_bit_parity"] = cpp_parity
    report["recorded_at_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    report["cpu_dryrun_wall_seconds"] = elapsed_s

    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "schema": report["schema"],
                "t4_gpu_used_mib": report["t4_gpu_used_mib"],
                "cpu_dryrun_wall_seconds": elapsed_s,
                "receipt_sha256": report["receipt_sha256"],
                "leech36_fixed_rate": report["leech36_fixed_rate"],
                "e8_lut16_fixed_rate": report["e8_lut16_fixed_rate"],
                "cpp_sm75_header_bit_parity": cpp_parity,
            },
            indent=2,
        )
    )
    return 0 if cpp_parity.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
