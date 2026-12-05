#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Time one Crowd-v1 MoE OpenDiLoCo round on a rented GPU and compare it with the T4.

Runs the real worker (`scripts/gcp_t4_crowd_diloco_worker.py`, the full 1 B Crowd-v1 base from Hugging Face) twice
with the E-MOE-C3 recipe (seq 128, 16 inner steps, two learners): once for 1 round, once for N+1 rounds. The time
per round is (t[N+1] - t[1]) / N, so model download, load and warm-up are not counted in it. Writes a JSON receipt
with the GPU, the torch build, the dtype the worker chose, the timings and the cost per round and per 30-round arm.

    python deploy/cloud_gpu/bench_moe_round.py --price-per-hour 1.19 --provider runpod-community --out /workspace/bench.json

Data: synthetic tokens by default (compute only, no dataset traffic). `--real-data` reads public dataset rows like
the T4 campaigns did, which adds fetch time and is the closer comparison.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
WORKER = REPO / "scripts" / "gcp_t4_crowd_diloco_worker.py"
# E-MOE-C3 recipe (docs/E_MOE_C3_PREREGISTRATION.md); data offset 0, no checkpoint written during timing
RECIPE = ["--mode", "moe-opendiloco-round", "--seq-len", "128", "--inner-steps", "16", "--lr", "4e-4",
          "--outer-lr", "0.2", "--outer-lr-decay", "0.5", "--outer-lr-growth", "1.25", "--outer-lr-min", "0.02",
          "--eval-windows", "224", "--stop-after-rejections", "0", "--no-save-safetensors"]
REAL_DATA = ["--real-data", "--max-rows-per-source", "5000", "--train-tokens-per-expert", "262144",
             "--heldout-tokens-per-expert", "8192"]
# Measured on the GCP Tesla T4 (fp16), E-MOE-C3 arm D, 24 Nov 2026: 30 rounds in 90 min with real data
T4_MINUTES_PER_ROUND = 3.0


def per_round_seconds(t_one: float, t_many: float, extra_rounds: int) -> float:
    """Seconds per round from a 1-round run and a (1 + extra_rounds)-round run, setup cancelled out."""
    if extra_rounds < 1:
        raise ValueError("extra_rounds must be >= 1")
    if t_many <= t_one:
        raise ValueError("the longer run must take longer than the 1-round run")
    return (t_many - t_one) / extra_rounds


def costs(sec_per_round: float, price_per_hour: float, rounds_per_arm: int = 30) -> dict:
    hours_per_round = sec_per_round / 3600.0
    return {"usd_per_round": round(hours_per_round * price_per_hour, 4),
            "usd_per_arm": round(hours_per_round * rounds_per_arm * price_per_hour, 3),
            "minutes_per_arm": round(sec_per_round * rounds_per_arm / 60.0, 1),
            "speedup_vs_t4": round(T4_MINUTES_PER_ROUND * 60.0 / sec_per_round, 2)}


def run_worker(rounds: int, work_dir: Path, cache_dir: Path, real: bool, log: Path) -> float:
    data = []
    if real:
        tok = cache_dir / "tokenizer.json"  # fetched with the base weights by the synthetic run
        if not tok.exists():
            raise SystemExit(f"--real-data needs {tok}: run the synthetic benchmark first (it downloads it)")
        data = [*REAL_DATA, "--tokenizer-json", str(tok), "--data-cache-dir", str(work_dir.parent / "rows")]
    cmd = [sys.executable, str(WORKER), *RECIPE, *data, "--rounds", str(rounds),
           "--work-dir", str(work_dir), "--cache-dir", str(cache_dir)]
    env = {**os.environ, "PYTHONPATH": f"{REPO / 'src'}:{REPO}"}
    t0 = time.monotonic()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode
    dt = time.monotonic() - t0
    if rc != 0:
        raise SystemExit(f"worker failed (rc {rc}) for {rounds} rounds; see {log}")
    return dt


def gpu_info() -> dict:
    info: dict = {}
    try:
        import torch

        info.update(torch=torch.__version__, cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(0)
            info.update(gpu=torch.cuda.get_device_name(0), capability=f"{cap[0]}.{cap[1]}",
                        worker_dtype="bfloat16" if cap[0] >= 8 else "float16",
                        vram_gib=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
    except ImportError:
        info["torch"] = None
    try:
        info["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                             "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        info["nvidia_smi"] = None
    return info


def git_commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--price-per-hour", type=float, required=True, help="what the pod costs, USD per hour")
    ap.add_argument("--provider", required=True, help="label only, e.g. runpod-community, vast-ondemand")
    ap.add_argument("--extra-rounds", type=int, default=5)
    ap.add_argument("--real-data", action="store_true")
    ap.add_argument("--work-root", type=Path, default=Path("/workspace/hm_bench"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/hf_cache/crowd_v1"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    info = gpu_info()
    if not info.get("cuda_available"):
        print("refused: no CUDA GPU visible", file=sys.stderr)
        return 2
    args.work_root.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t_one = run_worker(1, args.work_root / "r1", args.cache_dir, args.real_data, args.work_root / "r1.log")
    t_many = run_worker(1 + args.extra_rounds, args.work_root / "rN", args.cache_dir, args.real_data,
                        args.work_root / "rN.log")
    sec = per_round_seconds(t_one, t_many, args.extra_rounds)
    receipt = {
        "schema": "hivemind.cloud_gpu_bench.v1",
        "provider": args.provider,
        "price_per_hour_usd": args.price_per_hour,
        "started_utc": started,
        "host": platform.node(),
        "repo_commit": git_commit(),
        "data": "real public dataset rows" if args.real_data else "synthetic tokens",
        "recipe": "E-MOE-C3: seq 128, 16 inner steps, 2 learners, lr 4e-4",
        "gpu": info,
        "seconds_one_round_run": round(t_one, 1),
        "seconds_multi_round_run": round(t_many, 1),
        "extra_rounds": args.extra_rounds,
        "seconds_per_round": round(sec, 1),
        "t4_reference_minutes_per_round": T4_MINUTES_PER_ROUND,
        **costs(sec, args.price_per_hour),
        "caveat": "one pod, one run; synthetic tokens time compute only; the T4 reference used real data",
    }
    args.out.write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("provider", "seconds_per_round", "speedup_vs_t4", "usd_per_arm")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
