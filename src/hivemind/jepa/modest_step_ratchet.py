# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Fail-closed modest-step improvement ratchet, disjoint holdout pool guard, and GPU receipt auditor.

Implements HiveMind's modest-and-regular progress discipline (stdlib-only, deterministic):
  1. ``verify_disjoint_holdout_pool``: guarantees zero overlap against Loop-1 anchors, reserves,
     or spent test splits (e.g. #1334 162-problem MBPP split) and seals ``pool_sha256``.
  2. ``audit_gpu_receipt_floor``: enforces real GPU execution (peak VRAM > 0), hardware VRAM
     floors (RTX 2070 >= 1,536 MiB free; Tesla T4 >= 4,300 MiB free), no bf16 on sm_75, and
     Producer != Verifier separation.
  3. ``evaluate_modest_step_ratchet``: grades incremental candidate gains (default >= +2.0% with
     paired 95% bootstrap CI > 0 and zero false-VERIFIED regression) into a sealed verdict.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any

SCHEMA = "hivemind.jepa.modest_step_ratchet/1"

HARDWARE_FLOORS: dict[str, dict[str, Any]] = {
    "rtx2070": {"min_free_mib": 1536, "max_used_mib": 6656, "bf16_allowed": False},
    "t4": {"min_free_mib": 4300, "max_used_mib": 11060, "bf16_allowed": False},
}


def canonical_sha256(obj: dict[str, Any]) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def wilson_ci95(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact Wilson 95% confidence interval for a binomial proportion."""
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError(f"Invalid binomial counts: successes={successes}, trials={trials}")
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def verify_disjoint_holdout_pool(
    candidate_ids: list[str],
    forbidden_pools: dict[str, set[str] | list[str]],
    *,
    min_size: int = 12,
) -> dict[str, Any]:
    """Verify a candidate evaluation pool has no duplicates, meets min_size, and has 0 overlap."""
    reasons: list[str] = []
    if len(candidate_ids) < min_size:
        reasons.append(f"pool too small: {len(candidate_ids)} < {min_size}")
    if len(set(candidate_ids)) != len(candidate_ids):
        reasons.append("candidate pool contains duplicate task IDs")
    cand_set = set(candidate_ids)
    overlaps: dict[str, list[str]] = {}
    for pool_name, forbidden in sorted(forbidden_pools.items()):
        hit = sorted(cand_set & set(forbidden))
        if hit:
            overlaps[pool_name] = hit
            reasons.append(f"overlap with {pool_name}: {len(hit)} task(s)")
    ordered = sorted(cand_set)
    pool_sha256 = hashlib.sha256(json.dumps(ordered, ensure_ascii=True).encode("utf-8")).hexdigest()
    result: dict[str, Any] = {
        "schema": SCHEMA + ".pool_check",
        "ok": not reasons,
        "count": len(ordered),
        "min_size": min_size,
        "overlaps": overlaps,
        "reasons": reasons,
        "pool_sha256": pool_sha256,
        "owner_freeze_required": True,
    }
    result["check_sha256"] = canonical_sha256(result)
    return result


def audit_gpu_receipt_floor(
    receipt: dict[str, Any],
    *,
    device_profile: str = "rtx2070",
) -> dict[str, Any]:
    """Fail-closed audit of GPU execution honesty, VRAM floor, precision, and Producer != Verifier."""
    if device_profile not in HARDWARE_FLOORS:
        raise ValueError(f"Unsupported device_profile: {device_profile!r}")
    floor = HARDWARE_FLOORS[device_profile]
    reasons: list[str] = []

    peak_mib = receipt.get("peak_vram_mib")
    min_free_mib = receipt.get("min_free_vram_mib")
    if not isinstance(peak_mib, (int, float)) or peak_mib <= 0:
        reasons.append("silent CPU fallback suspected: peak_vram_mib must be > 0")
    elif peak_mib > floor["max_used_mib"]:
        reasons.append(f"peak_vram_mib {peak_mib} exceeds {device_profile} cap {floor['max_used_mib']}")

    if not isinstance(min_free_mib, (int, float)) or min_free_mib < floor["min_free_mib"]:
        reasons.append(f"min_free_vram_mib {min_free_mib} below {device_profile} floor {floor['min_free_mib']}")

    if receipt.get("bf16_used") is True and not floor["bf16_allowed"]:
        reasons.append(f"bf16 is forbidden on {device_profile} (sm_75)")

    producer = receipt.get("producer")
    verifier = receipt.get("verifier")
    if producer and verifier and str(producer).strip() == str(verifier).strip():
        reasons.append("Producer == Verifier violation: independent V2 harness required")

    out: dict[str, Any] = {
        "schema": SCHEMA + ".gpu_audit",
        "device_profile": device_profile,
        "ok": not reasons,
        "reasons": reasons,
        "floor": floor,
    }
    out["audit_sha256"] = canonical_sha256(out)
    return out


def evaluate_modest_step_ratchet(
    baseline_ok: list[bool | int],
    candidate_ok: list[bool | int],
    *,
    baseline_fv_rate: float,
    candidate_fv_rate: float,
    min_modest_gain: float = 0.02,
    max_fv_increase: float = 0.0,
    max_fv_ceiling: float = 0.075,
    n_boot: int = 2000,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Grade one modest candidate step against baseline using paired bootstrap + fail-closed safety gates."""
    n = len(baseline_ok)
    if n == 0 or len(candidate_ok) != n:
        raise ValueError("baseline_ok and candidate_ok must be non-empty equal-length sequences")
    if not (0.0 <= baseline_fv_rate <= 1.0 and 0.0 <= candidate_fv_rate <= 1.0):
        raise ValueError("false-VERIFIED rates must be in [0.0, 1.0]")

    b = [1 if bool(x) else 0 for x in baseline_ok]
    c = [1 if bool(x) else 0 for x in candidate_ok]
    b_rate, c_rate = sum(b) / n, sum(c) / n
    delta = c_rate - b_rate

    rng = random.Random(seed)
    diffs = sorted(sum(c[i] - b[i] for i in (rng.randrange(n) for _ in range(n))) / n for _ in range(n_boot))
    lo = diffs[int(0.025 * (n_boot - 1))]
    hi = diffs[int(0.975 * (n_boot - 1))]

    reasons: list[str] = []
    if delta < min_modest_gain:
        reasons.append(f"gain {delta:.4f} below modest threshold {min_modest_gain:.4f}")
    if lo <= 0.0:
        reasons.append(f"paired bootstrap CI95 lower bound {lo:.4f} <= 0 (not significant)")
    if candidate_fv_rate > baseline_fv_rate + max_fv_increase + 1e-12:
        reasons.append(f"false-VERIFIED regressed: {candidate_fv_rate:.4f} > {baseline_fv_rate + max_fv_increase:.4f}")
    if candidate_fv_rate > max_fv_ceiling + 1e-12:
        reasons.append(f"false-VERIFIED {candidate_fv_rate:.4f} exceeds ceiling {max_fv_ceiling:.4f}")

    verdict: dict[str, Any] = {
        "schema": SCHEMA + ".verdict",
        "decision": "KEEP_AND_ADVANCE" if not reasons else "REVERT_FAIL_CLOSED",
        "n_items": n,
        "baseline_rate": round(b_rate, 4),
        "baseline_wilson_ci95": list(wilson_ci95(sum(b), n)),
        "candidate_rate": round(c_rate, 4),
        "candidate_wilson_ci95": list(wilson_ci95(sum(c), n)),
        "delta": round(delta, 4),
        "paired_delta_ci95": [round(lo, 4), round(hi, 4)],
        "baseline_fv_rate": round(baseline_fv_rate, 4),
        "candidate_fv_rate": round(candidate_fv_rate, 4),
        "reasons": reasons,
        "no_tier_self_promoted": True,
        "owner_merge_only": True,
    }
    verdict["verdict_sha256"] = canonical_sha256(verdict)
    return verdict
