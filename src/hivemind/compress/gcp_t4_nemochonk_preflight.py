# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Fail-closed GCP Tesla T4 (J+2, 2026-12-27) preflight, cost guard & GPU receipt validator for NemoChonk Nano-Light.

Prepares everything possible 100% on CPU (`t4_gpu_used_mib = 0`) so that in 2 days
(`2026-12-27`, daytime window `07:00-16:00 UTC`) the exact same `SM 7.5` Turing Leech-36 / E8-LUT16
header (`src/hivemind/compress/kernels/rtx2080_leech36_e8_gemv.cuh`) can run safely on
`socreateai-agora-hermes-node1` (`us-east4-b`, `n1-standard-8` + `1x nvidia-tesla-t4` Spot) with:

  1. Protected-directory fail-closed guard: refuses any path under `/opt/hivemind/t4`.
  2. VRAM headroom guard (matching `AGENTS.md` and Lean 4 `nano_light_31pct_t4_vram_guard`):
     enforces `>= 4,300 MiB` free VRAM out of `15,360 MiB` (`nano-light-31pct-leech-1.5bpw` =
     `9,431 MiB` weights + `512 MiB` FP8/A2-RoPE KV & runtime = `9,943 MiB`, leaving `5,417 MiB` free
     with 100% VRAM residency and 0 DDR4 offload).
  3. Daytime UTC window guard: allows `07:00-16:00 UTC`, blocks night hours (`17:00-07:00 UTC`).
  4. GCP Spot cost guard pinned to `scripts/d1_cost_estimate.py` unit prices (`$0.076/h` VM +
     `$0.110/h` T4 + `$0.005/h` ephemeral IP = `$0.191/h`, rejecting On-Demand & reserved static IPs).
  5. Hardware GPU receipt & VM auto-stop validator (anti silent CPU fallback / `LL-42-e`,
     requiring `cuda_active: true`, `Tesla T4`, `peak_vram_mib >= min_vram_mib`,
     `min_free_vram_mib >= 4300`, `autostop_armed: true`, and `producer != verifier`).

Zero GPU execution happens during CPU preflight (`t4_gpu_used_mib = 0`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import PurePosixPath
from typing import Any, Sequence

GCP_T4_PREFLIGHT_SCHEMA: str = "hivemind.mistral5.gcp_t4_j2_preflight.v1"

# Pinned GCP infrastructure constants (AGENTS.md & gcp-cost-autoscaler-ops)
GCP_PROJECT_ID: str = "gen-lang-client-0625573011"
GCP_T4_VM_NAME: str = "socreateai-agora-hermes-node1"
GCP_T4_ZONE: str = "us-east4-b"
GCP_T4_MACHINE_TYPE: str = "n1-standard-8"
GCP_T4_GPU_TYPE: str = "nvidia-tesla-t4"
GCP_MONTHLY_BUDGET_USD: float = 150.0

# Protected directory & VRAM headroom floor (AGENTS.md Section 1)
T4_PROTECTED_DIR: str = "/opt/hivemind/t4"
T4_TOTAL_VRAM_MIB: int = 15_360
T4_MIN_FREE_VRAM_MIB: int = 4_300
T4_MAX_ALLOWED_USED_MIB: int = T4_TOTAL_VRAM_MIB - T4_MIN_FREE_VRAM_MIB  # 11,060 MiB

# Daytime execution window (UTC): 07:00 <= hour < 16:00 (blocks night 17:00-07:00 UTC)
T4_WINDOW_START_HOUR_UTC: int = 7
T4_WINDOW_END_HOUR_UTC: int = 16

# Pinned approximate Spot rates from scripts/d1_cost_estimate.py (USD/hour)
SPOT_N1_STANDARD_8_USD_H: float = 0.076
SPOT_TESLA_T4_USD_H: float = 0.110
EPHEMERAL_EXTERNAL_IP_USD_H: float = 0.005
SPOT_T4_NODE_TOTAL_USD_H: float = round(
    SPOT_N1_STANDARD_8_USD_H + SPOT_TESLA_T4_USD_H + EPHEMERAL_EXTERNAL_IP_USD_H, 4
)  # 0.191 USD/h

# NemoChonk Nano-Light-31% (160/512 experts, Leech-36 1.500 bpw payload) T4 VRAM budget
NANO_LIGHT_31PCT_WEIGHTS_MIB: int = 9_431  # 9.21 GiB (matches Lean 4 nano_light_31pct_t4_vram_guard)
NANO_LIGHT_31PCT_KV_RUNTIME_MIB: int = 512  # FP8/A2-RoPE KV cache + CUDA context

FORBIDDEN_FALLBACK_MARKERS: tuple[str, ...] = (
    "fallback",
    "cpu_exact",
    "dry_run",
    "dryrun",
    "smoke",
    "stub",
    "simulated",
)


def _normalize_posix_path(raw: str) -> PurePosixPath:
    """Resolve `.` and `..` segments lexically on a POSIX path without touching host filesystem."""
    p = PurePosixPath(raw)
    parts: list[str] = []
    for part in p.parts:
        if part in ("", "."):
            continue
        if part == "..":
            if parts and parts[-1] != "/":
                parts.pop()
            continue
        parts.append(part)
    if not parts:
        return PurePosixPath("/")
    return PurePosixPath(*parts)


def check_protected_path_guard(candidate_paths: Sequence[str]) -> dict[str, Any]:
    """Fail closed if any candidate work/output/cache path falls inside `/opt/hivemind/t4`."""
    protected = _normalize_posix_path(T4_PROTECTED_DIR)
    violations: list[str] = []
    checked: list[str] = []
    for raw in candidate_paths:
        norm = _normalize_posix_path(str(raw))
        checked.append(str(norm))
        if norm == protected or protected in norm.parents:
            violations.append(str(norm))
    return {
        "protected_dir": str(protected),
        "checked_paths": checked,
        "violations": violations,
        "passed": len(violations) == 0,
    }


def check_t4_vram_budget(
    *,
    model_vram_mib: int = NANO_LIGHT_31PCT_WEIGHTS_MIB,
    kv_and_runtime_mib: int = NANO_LIGHT_31PCT_KV_RUNTIME_MIB,
    existing_used_mib: int = 0,
) -> dict[str, Any]:
    """Verify projected Tesla T4 VRAM leaves `>= 4,300 MiB` free (AGENTS.md & Lean 4 floor)."""
    if model_vram_mib < 0 or kv_and_runtime_mib < 0 or existing_used_mib < 0:
        raise ValueError("VRAM quantities must be non-negative")
    projected_used = int(existing_used_mib + model_vram_mib + kv_and_runtime_mib)
    projected_free = int(T4_TOTAL_VRAM_MIB - projected_used)
    headroom_above_floor = int(projected_free - T4_MIN_FREE_VRAM_MIB)
    return {
        "total_vram_mib": T4_TOTAL_VRAM_MIB,
        "min_free_floor_mib": T4_MIN_FREE_VRAM_MIB,
        "existing_used_mib": int(existing_used_mib),
        "model_vram_mib": int(model_vram_mib),
        "kv_and_runtime_mib": int(kv_and_runtime_mib),
        "projected_used_mib": projected_used,
        "projected_free_mib": projected_free,
        "headroom_above_floor_mib": headroom_above_floor,
        "fully_vram_resident_zero_offload": projected_free >= T4_MIN_FREE_VRAM_MIB,
        "passed": projected_free >= T4_MIN_FREE_VRAM_MIB,
    }


def check_t4_daytime_window_utc(utc_iso: str) -> dict[str, Any]:
    """Enforce the Agora-Hermes T4 daytime window (`07:00-16:00 UTC`; night `17:00-07:00 UTC` forbidden)."""
    dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt_utc = dt.astimezone(timezone.utc)
    in_window = T4_WINDOW_START_HOUR_UTC <= dt_utc.hour < T4_WINDOW_END_HOUR_UTC
    return {
        "utc_timestamp": dt_utc.replace(microsecond=0).isoformat(),
        "utc_hour": dt_utc.hour,
        "allowed_window_utc": f"{T4_WINDOW_START_HOUR_UTC:02d}:00-{T4_WINDOW_END_HOUR_UTC:02d}:00 UTC",
        "passed": in_window,
    }


def estimate_gcp_t4_spot_run_cost(
    duration_hours: float,
    *,
    monthly_budget_usd: float = GCP_MONTHLY_BUDGET_USD,
    current_monthly_spend_usd: float = 0.0,
    provisioning_model: str = "SPOT",
    static_ip_attached: bool = False,
) -> dict[str, Any]:
    """Estimate marginal GCP Spot cost for a bounded T4 run and enforce AGENTS.md cost rules."""
    if duration_hours <= 0.0:
        raise ValueError("duration_hours must be > 0")
    if current_monthly_spend_usd < 0.0 or monthly_budget_usd <= 0.0:
        raise ValueError("Budget and spend must be valid non-negative/positive values")

    is_spot = provisioning_model.upper() == "SPOT"
    run_cost = round(duration_hours * SPOT_T4_NODE_TOTAL_USD_H, 4)
    projected_monthly = round(current_monthly_spend_usd + run_cost, 2)
    violations: list[str] = []
    if not is_spot:
        violations.append(f"provisioning_model={provisioning_model} violates SPOT-only policy")
    if static_ip_attached:
        violations.append("reserved static external IP violates zero-static-IP policy ($7.30/mo penalty)")
    if projected_monthly > monthly_budget_usd:
        violations.append(f"projected monthly spend ${projected_monthly:.2f} exceeds ${monthly_budget_usd:.2f} cap")

    return {
        "project_id": GCP_PROJECT_ID,
        "vm_name": GCP_T4_VM_NAME,
        "zone": GCP_T4_ZONE,
        "machine_type": GCP_T4_MACHINE_TYPE,
        "gpu_type": GCP_T4_GPU_TYPE,
        "provisioning_model": provisioning_model.upper(),
        "duration_hours": round(duration_hours, 2),
        "hourly_spot_rate_usd": SPOT_T4_NODE_TOTAL_USD_H,
        "estimated_run_cost_usd": run_cost,
        "monthly_budget_usd": monthly_budget_usd,
        "projected_monthly_spend_usd": projected_monthly,
        "static_ip_attached": static_ip_attached,
        "violations": violations,
        "passed": len(violations) == 0,
    }


def validate_t4_gpu_execution_receipt(
    receipt: dict[str, Any],
    *,
    min_vram_mib: int = 100,
) -> dict[str, Any]:
    """Fail-closed GPU receipt & auto-stop validator (blocks silent CPU fallback per LL-42-e)."""
    reasons: list[str] = []

    if receipt.get("cuda_active") is not True:
        reasons.append("cuda_active must be explicitly true")

    device = str(receipt.get("device_name", ""))
    if "t4" not in device.lower():
        reasons.append(f"device_name '{device}' does not identify a Tesla T4 GPU")

    mode_blob = f"{receipt.get('mode', '')} {receipt.get('execution_backend', '')}".lower()
    for marker in FORBIDDEN_FALLBACK_MARKERS:
        if marker in mode_blob:
            reasons.append(f"forbidden non-GPU/fallback marker '{marker}' present in receipt")

    peak_vram = receipt.get("peak_vram_mib")
    if not isinstance(peak_vram, (int, float)) or peak_vram < min_vram_mib:
        reasons.append(f"peak_vram_mib={peak_vram} below minimum real-GPU threshold {min_vram_mib} MiB")

    min_free = receipt.get("min_free_vram_mib")
    if not isinstance(min_free, (int, float)) or min_free < T4_MIN_FREE_VRAM_MIB:
        reasons.append(f"min_free_vram_mib={min_free} violates AGENTS.md {T4_MIN_FREE_VRAM_MIB} MiB floor")

    autostop = receipt.get("vm_autostop", {})
    if not isinstance(autostop, dict) or autostop.get("autostop_armed") is not True:
        reasons.append("vm_autostop.autostop_armed must be true")
    if not autostop.get("start_utc") or not autostop.get("end_utc"):
        reasons.append("vm_autostop requires start_utc and end_utc timestamps")
    if not isinstance(autostop.get("job_exit_code"), int) or isinstance(autostop.get("job_exit_code"), bool):
        reasons.append("vm_autostop.job_exit_code must be an integer")

    producer = str(receipt.get("producer", "")).strip()
    verifier = str(receipt.get("verifier", "")).strip()
    if not producer or not verifier or producer == verifier:
        reasons.append("independent verification requires non-empty producer != verifier")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }


def build_gcp_t4_j2_readiness_bundle(
    *,
    scheduled_utc: str = "2026-12-27T08:00:00+00:00",
    planned_hours: float = 2.0,
    work_dir: str = "/var/tmp/hivemind_m5_t4",
    existing_vram_used_mib: int = 0,
) -> dict[str, Any]:
    """Build and self-seal the 100% CPU J+2 GCP Tesla T4 readiness bundle (zero GPU used today)."""
    path_guard = check_protected_path_guard([work_dir, f"{work_dir}/shards", f"{work_dir}/receipts"])
    vram_guard = check_t4_vram_budget(
        model_vram_mib=NANO_LIGHT_31PCT_WEIGHTS_MIB,
        kv_and_runtime_mib=NANO_LIGHT_31PCT_KV_RUNTIME_MIB,
        existing_used_mib=existing_vram_used_mib,
    )
    window_guard = check_t4_daytime_window_utc(scheduled_utc)
    cost_guard = estimate_gcp_t4_spot_run_cost(
        planned_hours,
        monthly_budget_usd=GCP_MONTHLY_BUDGET_USD,
        provisioning_model="SPOT",
        static_ip_attached=False,
    )

    # Negative-control self-check: confirm validator catches LL-42-e silent CPU fallback
    silent_cpu_fallback_sample = {
        "cuda_active": False,
        "device_name": "CPU",
        "mode": "cpu_exact_p0_fallback",
        "peak_vram_mib": 0,
        "min_free_vram_mib": 15_360,
        "vm_autostop": {"autostop_armed": False, "start_utc": "", "end_utc": "", "job_exit_code": 0},
        "producer": "claude-t4",
        "verifier": "claude-t4",
    }
    neg_check = validate_t4_gpu_execution_receipt(silent_cpu_fallback_sample)

    # Positive-control schema template (NOT an execution result — template only for J+2)
    valid_t4_schema_sample = {
        "cuda_active": True,
        "device_name": "NVIDIA Tesla T4",
        "mode": "t4_sm75_leech36_bench",
        "execution_backend": "cuda_sm75",
        "peak_vram_mib": NANO_LIGHT_31PCT_WEIGHTS_MIB + NANO_LIGHT_31PCT_KV_RUNTIME_MIB,
        "min_free_vram_mib": T4_TOTAL_VRAM_MIB - (NANO_LIGHT_31PCT_WEIGHTS_MIB + NANO_LIGHT_31PCT_KV_RUNTIME_MIB),
        "vm_autostop": {
            "autostop_armed": True,
            "start_utc": "2026-12-27T08:00:00+00:00",
            "end_utc": "2026-12-27T09:45:00+00:00",
            "job_exit_code": 0,
        },
        "producer": "claude-t4-socreateai-agora-hermes-node1",
        "verifier": "agy-cpu-v2",
    }
    pos_check = validate_t4_gpu_execution_receipt(valid_t4_schema_sample)

    all_preflight_passed = bool(
        path_guard["passed"]
        and vram_guard["passed"]
        and window_guard["passed"]
        and cost_guard["passed"]
        and (not neg_check["passed"])
        and pos_check["passed"]
    )

    bundle: dict[str, Any] = {
        "schema": GCP_T4_PREFLIGHT_SCHEMA,
        "mode": "cpu_preflight_only_scheduled_j_plus_2",
        "t4_gpu_used_mib": 0,
        "cuda_active": False,
        "scheduled_target_date_utc": scheduled_utc,
        "target_model_profile": "nano-light-31pct-leech-1.5bpw (160/512 scientific experts, 9.21 GiB)",
        "license_mode": "scientific_research_local_harness",
        "shared_sm75_kernel_header": "src/hivemind/compress/kernels/rtx2080_leech36_e8_gemv.cuh",
        "nvcc_compile_command": (
            "nvcc -O3 -arch=sm_75 -std=c++17 -I. "
            "<bench_sm75_t4.cu> -o /var/tmp/hivemind_m5_t4/bench_sm75_t4"
        ),
        "protected_path_guard": path_guard,
        "t4_vram_budget_guard": vram_guard,
        "daytime_window_guard": window_guard,
        "gcp_spot_cost_guard": cost_guard,
        "receipt_validator_self_test": {
            "rejects_silent_cpu_fallback_ll42e": not neg_check["passed"],
            "silent_cpu_fallback_rejection_count": len(neg_check["reasons"]),
            "accepts_valid_t4_autostop_schema": pos_check["passed"],
        },
        "all_preflight_checks_passed": all_preflight_passed,
    }
    blob = json.dumps(bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    bundle["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
    return bundle
