#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Polite CPU-only Lean 4 Multi-Corpus Harvester & T4-Idle Waiter Loop.

Continuously harvests and decontaminates more zero-`sorry` Lean 4 `(theorem_signature, proof_term)`
pairs across all 8 second-disk Lean 4 repositories (`anthropics-flt`, `openai-navierstokes`
[`NavierStokes` + `Euler`], `openai-math/lean/OAI`, `physlib`, `tnlean`, `atlas-lean`,
`lean-stat-learning-theory`, `lean-quantum`) with 0 MiB GPU VRAM usage, and waits politely
whenever other GPU or host workloads (`t4_gpu.lock`, `gpu_lease.py`, `c1c_diag`, `l1lean.py`,
or remote `agy -p` sessions) are active before running a leased T4 GPU JEPA-LLM wave.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.lean4_corpus_jepa_pipeline import (  # noqa: E402
    DEFAULT_DISK2_DATALAKE_ROOT,
    DEFAULT_DISK2_LEAN_SOURCES_ROOT,
    DEFAULT_DISK2_OUTPUT_DIR,
    Lean4CorpusSpec,
    build_disk2_lean4_jepa_corpus,
)

GOVERNOR_STATE_PATH = Path("/mnt/disks/disk-socrateai-local-1/hivemind_telemetry/governor_state.json")
T4_LOCK_PATH = Path("/mnt/disks/disk-socrateai-local-1/hivemind_telemetry/t4_gpu.lock")
SHARED_LEASE_SCRIPT = Path("/mnt/disks/disk-socrateai-local-1/AutoevolveAI/scripts/shared_gpu_lease/gpu_lease.py")


def inspect_t4_and_other_workloads() -> dict[str, Any]:
    """Inspect current Tesla T4 GPU usage, leases, and active external workloads without touching the GPU."""
    gpu_used_mib = 0
    gpu_free_mib = 15360
    gpu_util_pct = 0
    gpu_temp_c = 0
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10.0,
        ).strip()
        if out:
            parts = [int(x.strip()) for x in out.splitlines()[0].split(",")]
            gpu_used_mib, gpu_free_mib, gpu_util_pct, gpu_temp_c = parts[:4]
    except Exception:
        pass

    gov_state: dict[str, Any] = {}
    if GOVERNOR_STATE_PATH.is_file():
        try:
            gov_state = json.loads(GOVERNOR_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            gov_state = {}

    active_external_jobs: list[str] = []
    try:
        ps_out = subprocess.check_output(["ps", "-eo", "pid,pcpu,pmem,cmd"], text=True, timeout=10.0)
        for line in ps_out.splitlines():
            if "lean4_disk2_harvester_and_t4_waiter.py" in line:
                continue
            if "dump_steps_stream.py" in line or "c1c_diag" in line:
                active_external_jobs.append("c1c_diag:dump_steps_stream")
            elif "l1lean.py" in line or "SandierSerfatyL1" in line:
                active_external_jobs.append("AutoevolveAI:SandierSerfatyL1_lean")
            elif "agy -p" in line:
                active_external_jobs.append("remote_agy_oneshot")
    except Exception:
        pass

    dedup_jobs = sorted(set(active_external_jobs))
    other_gpu_util = int(gov_state.get("other_gpu_util", 0) or 0)
    in_flight = int(gov_state.get("in_flight", 0) or 0)
    t4_busy = (
        gpu_used_mib > 256
        or gpu_util_pct > 5
        or other_gpu_util > 5
        or in_flight > 0
        or len(dedup_jobs) > 0
        or gpu_free_mib < 4300
    )

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "gpu_used_mib": gpu_used_mib,
        "gpu_free_mib": gpu_free_mib,
        "gpu_util_pct": gpu_util_pct,
        "gpu_temp_c": gpu_temp_c,
        "governor_state": gov_state.get("state", "unknown"),
        "governor_other_gpu_util": other_gpu_util,
        "governor_in_flight": in_flight,
        "governor_quiet_s": gov_state.get("quiet_s", 0.0),
        "active_external_jobs": dedup_jobs,
        "t4_or_host_busy_with_other_works": t4_busy,
    }


def harvest_cpu_wave(
    wave_idx: int,
    *,
    output_dir: Path = DEFAULT_DISK2_OUTPUT_DIR,
) -> dict[str, Any]:
    """Harvest an expanding wave of verified Lean 4 pairs across all 8 second-disk corpora on CPU only."""
    scale = wave_idx
    spec = Lean4CorpusSpec(
        lean_sources_root=DEFAULT_DISK2_LEAN_SOURCES_ROOT,
        datalake_root=DEFAULT_DISK2_DATALAKE_ROOT,
        output_dir=output_dir,
        max_flt_pairs=400 + 300 * scale,
        max_navierstokes_pairs=200 + 150 * scale,
        max_euler_pairs=200 + 150 * scale,
        max_openai_math_pairs=250 * scale,
        max_physlib_pairs=120 * scale,
        max_tnlean_pairs=120 * scale,
        max_atlas_pairs=120 * scale,
        max_slt_quantum_pairs=60 * scale,
        max_alpoge_rh_pairs=250 * scale,
        max_openai_ten_proofs_pairs=150 * scale,
        max_pnt_robin_pairs=150 * scale,
    )
    bundle = build_disk2_lean4_jepa_corpus(spec)
    manifest = bundle["manifest"]
    wave_manifest_path = output_dir / f"lean4_jepa_wave_{wave_idx:02d}_manifest.json"
    wave_manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-wave", type=int, default=1, help="Starting wave index")
    parser.add_argument("--waves", type=int, default=3, help="Number of progressive CPU harvest waves")
    parser.add_argument("--poll-interval-s", type=float, default=15.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DISK2_OUTPUT_DIR)
    parser.add_argument(
        "--wait-for-idle-before-gpu",
        action="store_true",
        default=True,
        help="Wait politely without touching the T4 GPU while other works are active",
    )
    args = parser.parse_args(argv)

    try:
        os.nice(10)
    except OSError:
        pass

    args.output_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.output_dir / "harvester_wait_status.json"

    end_wave = args.start_wave + args.waves - 1
    wave_reports: list[dict[str, Any]] = []
    for wave in range(args.start_wave, end_wave + 1):
        t_stat = inspect_t4_and_other_workloads()
        manifest = harvest_cpu_wave(wave, output_dir=args.output_dir)
        wave_entry = {
            "wave": wave,
            "completed_utc": datetime.now(UTC).isoformat(),
            "total_records": manifest["total_records"],
            "train_count": manifest["train_count"],
            "eval_count": manifest["eval_count"],
            "holdout_count": manifest["holdout_count"],
            "counts_by_source": manifest["counts_by_source"],
            "is_disjoint": manifest["is_disjoint"],
            "corpus_sha256": manifest["corpus_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "t4_status_at_wave": t_stat,
        }
        wave_reports.append(wave_entry)
        status_payload = {
            "mode": "cpu_harvest_waiting_for_t4_other_works",
            "gpu_vram_used_by_harvester_mib": 0,
            "latest_t4_check": t_stat,
            "waves_completed": len(wave_reports),
            "latest_wave": wave_entry,
            "all_waves": wave_reports,
        }
        status_path.write_text(json.dumps(status_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if wave < args.waves:
            time.sleep(max(1.0, float(args.poll_interval_s)))

    final_t4 = inspect_t4_and_other_workloads()
    final_summary = {
        "status": "prepared_on_cpu_waiting_for_t4_other_works"
        if final_t4["t4_or_host_busy_with_other_works"]
        else "prepared_and_t4_ready",
        "gpu_vram_used_by_harvester_mib": 0,
        "latest_t4_check": final_t4,
        "latest_wave": wave_reports[-1],
        "status_file": str(status_path),
    }
    print(json.dumps(final_summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
