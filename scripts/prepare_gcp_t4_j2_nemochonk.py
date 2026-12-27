#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU preflight (today) and fail-closed `--run-on-t4-require-gpu` launcher (J+2, 2026-12-27) for GCP Tesla T4.

Default mode (`--preflight-cpu`):
  - Runs 100% on CPU (`t4_gpu_used_mib = 0`), validates all AGENTS.md / GCP cost / VRAM / daytime-window /
    protected-path guards, verifies the anti-CPU-fallback receipt gate, and seals
    `artifacts/experiments/E_M5_GCP_T4_J2_PREFLIGHT_2026-12-25.json`.

J+2 T4 mode (`--run-on-t4-require-gpu`, ONLY on `socreateai-agora-hermes-node1` during `07:00-16:00 UTC`):
  - Fail-closed hardware guard: refuses to start (exit 2, zero silent CPU fallback!) unless:
      1. `nvidia-smi` reports a real `Tesla T4` with `>= 4,300 MiB` free VRAM (`AGENTS.md`).
      2. Current UTC hour is inside `07:00-16:00 UTC`.
      3. `--work-dir` is outside `/opt/hivemind/t4`.
      4. `--autostop-armed` is explicitly passed (enforcing Spot VM auto-stop).
      5. `nvcc` is present to compile `rtx2080_leech36_e8_gemv.cuh` with `-O3 -arch=sm_75`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.compress.gcp_t4_nemochonk_preflight import (  # noqa: E402
    T4_MIN_FREE_VRAM_MIB,
    build_gcp_t4_j2_readiness_bundle,
    check_protected_path_guard,
    check_t4_daytime_window_utc,
    validate_t4_gpu_execution_receipt,
)

KERNEL_HEADER = ROOT / "src" / "hivemind" / "compress" / "kernels" / "rtx2080_leech36_e8_gemv.cuh"


def _probe_live_t4_nvidia_smi() -> dict:
    """Query `nvidia-smi` for real Tesla T4 device name and free/used VRAM (fail-closed)."""
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi is None:
        return {"ok": False, "reason": "nvidia-smi not found (CPU host — refusing silent fallback)"}
    proc = subprocess.run(
        [nvsmi, "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "reason": f"nvidia-smi failed (rc={proc.returncode})"}
    first = [tok.strip() for tok in proc.stdout.strip().splitlines()[0].split(",")]
    if len(first) < 4:
        return {"ok": False, "reason": f"unexpected nvidia-smi output: {proc.stdout[:120]}"}
    name, total_mib, used_mib, free_mib = first[0], int(first[1]), int(first[2]), int(first[3])
    if "t4" not in name.lower():
        return {"ok": False, "reason": f"GPU '{name}' is not a Tesla T4"}
    if free_mib < T4_MIN_FREE_VRAM_MIB:
        return {
            "ok": False,
            "reason": f"free VRAM {free_mib} MiB < {T4_MIN_FREE_VRAM_MIB} MiB AGENTS.md floor",
        }
    return {
        "ok": True,
        "device_name": name,
        "total_vram_mib": total_mib,
        "used_vram_mib": used_mib,
        "free_vram_mib": free_mib,
    }


def _run_live_t4_sm75_smoke_bench(work_dir: Path, autostop_armed: bool, producer: str, verifier: str) -> int:
    """Execute fail-closed real Tesla T4 `nvcc -arch=sm_75` Leech-36 GEMV benchmark."""
    now_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    path_guard = check_protected_path_guard([str(work_dir)])
    if not path_guard["passed"]:
        print(f"FAIL-CLOSED: protected directory violation: {path_guard['violations']}", file=sys.stderr)
        return 2
    window = check_t4_daytime_window_utc(now_utc)
    if not window["passed"]:
        print(f"FAIL-CLOSED: outside T4 daytime window {window['allowed_window_utc']} (now={now_utc})", file=sys.stderr)
        return 2
    if not autostop_armed:
        print("FAIL-CLOSED: --autostop-armed is required on GCP Spot Tesla T4", file=sys.stderr)
        return 2
    probe = _probe_live_t4_nvidia_smi()
    if not probe["ok"]:
        print(f"FAIL-CLOSED: {probe['reason']}", file=sys.stderr)
        return 2
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        print("FAIL-CLOSED: nvcc not found on T4 host", file=sys.stderr)
        return 2

    work_dir.mkdir(parents=True, exist_ok=True)
    cu_src = f"""
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include "{KERNEL_HEADER.as_posix()}"

int main() {{
    const int out_rows = 4096;
    const int num_blocks_24 = 128; // 3072 input dim
    const int group_blocks = 12;
    const int groups_per_row = (num_blocks_24 + group_blocks - 1) / group_blocks;

    uint64_t* d_codes = nullptr;
    float* d_scales = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    uint32_t* d_gen = nullptr;

    size_t codes_bytes = static_cast<size_t>(out_rows) * num_blocks_24 * sizeof(uint64_t);
    size_t scales_bytes = static_cast<size_t>(out_rows) * groups_per_row * sizeof(float);
    size_t x_bytes = static_cast<size_t>(num_blocks_24) * 24 * sizeof(float);
    size_t y_bytes = static_cast<size_t>(out_rows) * sizeof(float);

    if (cudaMalloc(&d_codes, codes_bytes) != cudaSuccess) return 3;
    if (cudaMalloc(&d_scales, scales_bytes) != cudaSuccess) return 3;
    if (cudaMalloc(&d_x, x_bytes) != cudaSuccess) return 3;
    if (cudaMalloc(&d_y, y_bytes) != cudaSuccess) return 3;
    if (cudaMalloc(&d_gen, sizeof(hivemind::sm75::kGolayGenMasks)) != cudaSuccess) return 3;

    cudaMemset(d_codes, 0, codes_bytes);
    cudaMemset(d_scales, 0, scales_bytes);
    cudaMemset(d_x, 0, x_bytes);
    cudaMemcpy(d_gen, hivemind::sm75::kGolayGenMasks, sizeof(hivemind::sm75::kGolayGenMasks), cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    dim3 block(128);
    dim3 grid((out_rows + block.x - 1) / block.x);

    hivemind::sm75::leech36_gemv_kernel_sm75<<<grid, block>>>(
        d_codes, d_scales, d_x, d_y, out_rows, num_blocks_24, group_blocks, d_gen
    );
    cudaDeviceSynchronize();

    const int iters = 50;
    cudaEventRecord(ev0);
    for (int it = 0; it < iters; ++it) {{
        hivemind::sm75::leech36_gemv_kernel_sm75<<<grid, block>>>(
            d_codes, d_scales, d_x, d_y, out_rows, num_blocks_24, group_blocks, d_gen
        );
    }}
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::printf(
        "{{\\"avg_kernel_ms\\": %.4f, \\"cuda_free_mib\\": %zu, \\"cuda_total_mib\\": %zu}}\\n",
        ms / iters,
        free_b / (1024 * 1024),
        total_b / (1024 * 1024)
    );
    cudaFree(d_codes); cudaFree(d_scales); cudaFree(d_x); cudaFree(d_y); cudaFree(d_gen);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(dir=str(work_dir)) as tmpd:
        cu_path = Path(tmpd) / "bench_sm75_t4.cu"
        bin_path = Path(tmpd) / "bench_sm75_t4"
        cu_path.write_text(cu_src, encoding="utf-8")
        comp = subprocess.run(
            [nvcc, "-O3", "-arch=sm_75", "-std=c++17", str(cu_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            print(f"FAIL-CLOSED: nvcc compilation failed:\n{comp.stderr[:2000]}", file=sys.stderr)
            return 2
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        if run.returncode != 0:
            print(f"FAIL-CLOSED: T4 kernel run failed:\n{run.stderr[:2000]}", file=sys.stderr)
            return 2
        metrics = json.loads(run.stdout.strip())

    end_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    cuda_used = int(metrics["cuda_total_mib"] - metrics["cuda_free_mib"])
    receipt = {
        "schema": "hivemind.mistral5.gcp_t4_sm75_hardware_receipt.v1",
        "cuda_active": True,
        "device_name": probe["device_name"],
        "mode": "t4_sm75_leech36_bench",
        "execution_backend": "cuda_sm75",
        "peak_vram_mib": cuda_used,
        "min_free_vram_mib": int(metrics["cuda_free_mib"]),
        "avg_kernel_ms": float(metrics["avg_kernel_ms"]),
        "vm_autostop": {
            "autostop_armed": True,
            "start_utc": now_utc,
            "end_utc": end_utc,
            "job_exit_code": 0,
        },
        "producer": producer,
        "verifier": verifier,
    }
    verdict = validate_t4_gpu_execution_receipt(receipt, min_vram_mib=100)
    blob = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
    out_file = work_dir / "t4_sm75_hardware_receipt.json"
    out_file.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"receipt_path": str(out_file), "validation": verdict, "receipt": receipt}, indent=2))
    return 0 if verdict["passed"] else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--receipt",
        type=Path,
        default=ROOT / "artifacts" / "experiments" / "E_M5_GCP_T4_J2_PREFLIGHT_2026-12-25.json",
    )
    ap.add_argument("--scheduled-utc", default="2026-12-27T08:00:00+00:00")
    ap.add_argument("--planned-hours", type=float, default=2.0)
    ap.add_argument("--work-dir", type=Path, default=Path("/var/tmp/hivemind_m5_t4"))
    ap.add_argument("--run-on-t4-require-gpu", action="store_true")
    ap.add_argument("--autostop-armed", action="store_true")
    ap.add_argument("--producer", default="claude-t4-socreateai-agora-hermes-node1")
    ap.add_argument("--verifier", default="agy-cpu-v2")
    args = ap.parse_args(argv)

    if args.run_on_t4_require_gpu:
        return _run_live_t4_sm75_smoke_bench(
            work_dir=args.work_dir,
            autostop_armed=args.autostop_armed,
            producer=args.producer,
            verifier=args.verifier,
        )

    bundle = build_gcp_t4_j2_readiness_bundle(
        scheduled_utc=args.scheduled_utc,
        planned_hours=args.planned_hours,
        work_dir=str(args.work_dir),
    )
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "schema": bundle["schema"],
                "t4_gpu_used_mib": bundle["t4_gpu_used_mib"],
                "scheduled_target_date_utc": bundle["scheduled_target_date_utc"],
                "all_preflight_checks_passed": bundle["all_preflight_checks_passed"],
                "t4_vram_budget_guard": bundle["t4_vram_budget_guard"],
                "gcp_spot_cost_guard": bundle["gcp_spot_cost_guard"],
                "receipt_sha256": bundle["receipt_sha256"],
            },
            indent=2,
        )
    )
    return 0 if bundle["all_preflight_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
