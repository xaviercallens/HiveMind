#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Daily CPU-safe Autonomous Progress Loop for CHALLENGE-X1..X4 (Before 2026-12-31).

Checks pause sentinel (`~/ops/PAUSE`), enforces T4 embargo & external-PID headroom
safety before touching CUDA, verifies live milestone gates across Lean 4 (`T27`-`T28`),
Reachy Mini (`LeRobotDataset`), Crash Elastoplastic Oracle (`Mistral Crash Dynamics`
bridge), and `E_CPU_4` (`N=24` Sparse Top-2), and writes an attested JSON receipt.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hivemind.jepa.crash_elastoplastic_oracle import verify_all_crash_tasks  # noqa: E402
from hivemind.jepa.reachy_mini_jepa import (  # noqa: E402
    LATENT_DIM,
    ReachyMiniBridge,
    ReachyMiniJEPAWorldModel,
    plan_reachy_action_mpc,
    to_lerobot_episode_frames,
)

GOALS_PATH = REPO_ROOT / "artifacts" / "experiments" / "CHALLENGE_X_EOY_2026_GOALS.json"
RECEIPT_OUT = REPO_ROOT / "artifacts" / "experiments" / "CHALLENGE_X_DAILY_LOOP_RECEIPT.json"
LEAN_SPEC_PATH = REPO_ROOT / "lean4" / "JepaLeanMMLeCunSpec.lean"
PILOT_RECEIPT_PATH = REPO_ROOT / "artifacts" / "experiments" / "JEPA_X_CPU_HYPOTHESES_PILOT_RECEIPT.json"
PAUSE_SENTINEL = Path.home() / "ops" / "PAUSE"


def _probe_gpu_readonly(embargo_until_utc: str, min_free_mib: int) -> dict[str, Any]:
    now_dt = datetime.now(timezone.utc)
    embargo_dt = datetime.fromisoformat(embargo_until_utc.replace("Z", "+00:00"))
    embargo_active = now_dt < embargo_dt
    info: dict[str, Any] = {
        "checked_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "t4_embargo_until_utc": embargo_until_utc,
        "t4_embargo_active": embargo_active,
        "free_vram_mib": None,
        "external_compute_pids": 0,
        "t4_ready_for_small_case": False,
    }
    try:
        mem_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        apps_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        if mem_out:
            parts = [p.strip() for p in mem_out.splitlines()[0].split(",")]
            free_mib = int(float(parts[1]))
            ext_pids = len([ln for ln in apps_out.splitlines() if ln.strip()])
            info["free_vram_mib"] = free_mib
            info["external_compute_pids"] = ext_pids
            info["t4_ready_for_small_case"] = (
                not embargo_active and ext_pids == 0 and free_mib >= min_free_mib
            )
    except Exception:
        info["nvidia_smi_available"] = False
    return info


def _audit_lean_spec_static() -> dict[str, Any]:
    txt = LEAN_SPEC_PATH.read_text(encoding="utf-8")
    thm_names = re.findall(r"(?m)^theorem\s+([A-Za-z0-9_']+)", txt)
    code_only = re.sub(r"/-[!-]?[\s\S]*?-/", "", txt)
    non_comment_lines = [ln for ln in code_only.splitlines() if not ln.strip().startswith("--")]
    sorry_hits = sum(1 for ln in non_comment_lines if re.search(r"\bsorry\b", ln))
    has_t27 = "sparse_topk_router_preserves_protected_subspace" in thm_names
    has_t28 = "orthogonal_specialist_gram_cross_term_vanishes" in thm_names
    has_t29 = "welch_grassmann_frame_packing_bound" in thm_names
    has_t30 = "crowded_subspace_forces_nonzero_coherence" in thm_names
    return {
        "theorem_count": len(thm_names),
        "has_t27_sparse_topk": has_t27,
        "has_t28_orthogonal_gram": has_t28,
        "has_t29_welch_grassmann": has_t29,
        "has_t30_crowded_coherence": has_t30,
        "zero_sorry_clean": sorry_hits == 0,
    }


def _verify_reachy_multi_posture_episodes(n_episodes: int = 12) -> dict[str, Any]:
    model = ReachyMiniJEPAWorldModel(latent_dim=LATENT_DIM, hidden_dim=96)
    model.eval()
    safe_eps = 0
    total_frames = 0
    min_cbf = float("inf")
    for idx in range(n_episodes):
        az = math.radians(-130.0 + (260.0 * idx) / max(n_episodes - 1, 1))
        el = math.radians(-10.0 + 20.0 * ((idx % 3) / 2.0))
        target = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
        with ReachyMiniBridge(mode="dop853_twin") as bridge:
            ep_min = float("inf")
            for step in range(4):
                mpc = plan_reachy_action_mpc(
                    model,
                    bridge.twin_state.q,
                    bridge.twin_state.dq,
                    target,
                    num_candidates=24,
                    horizon=2,
                    exact_cbf_shield=True,
                    seed=700 + idx * 10 + step,
                )
                rec = bridge.dispatch_target(mpc["q_des"], dt=0.14, target_gaze_xyz=target, enforce_cbf=True)
                ep_min = min(ep_min, float(rec["min_cbf_margin"]))
            frames = to_lerobot_episode_frames(bridge.history, episode_index=idx, fps=25.0)
            total_frames += len(frames)
            min_cbf = min(min_cbf, ep_min)
            if ep_min >= 0.0:
                safe_eps += 1
    return {
        "episodes_tested": n_episodes,
        "non_clamping_safe_episodes": safe_eps,
        "all_safe": safe_eps == n_episodes,
        "lerobot_frames_exported": total_frames,
        "min_cbf_margin": round(min_cbf, 4),
    }


def run_daily_loop(*, pause_sentinel: Path = PAUSE_SENTINEL) -> dict[str, Any]:
    """Run one deterministic CPU-safe daily progress iteration across CHALLENGE-X1..X4."""
    if pause_sentinel.exists():
        return {
            "schema": "hivemind.jepa_x.challenge_x_daily_loop_receipt/1",
            "status": "PAUSED_BY_SENTINEL",
            "pause_sentinel": str(pause_sentinel),
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    goals = json.loads(GOALS_PATH.read_text(encoding="utf-8"))
    gpu_probe = _probe_gpu_readonly(
        goals["t4_embargo_until_utc"],
        int(goals["t4_min_free_vram_mib"]),
    )
    lean_audit = _audit_lean_spec_static()
    reachy_check = _verify_reachy_multi_posture_episodes(n_episodes=12)
    crash_check = verify_all_crash_tasks()

    e4_n24_sparse = None
    if PILOT_RECEIPT_PATH.exists():
        pilot = json.loads(PILOT_RECEIPT_PATH.read_text(encoding="utf-8"))
        e4 = pilot.get("experiments", {}).get("E_CPU_4_REAL_7B_SUBSPACE_CROWDING_N24", {})
        e4_n24_sparse = e4.get("scaling_by_N", {}).get("24", {}).get("mean_target_cosine_sparse_top2")

    dryrun_path = REPO_ROOT / "artifacts" / "experiments" / "CHALLENGE_X_T4_RTX2070_SMALL_CASE_DRYRUN_RECEIPT.json"
    m41_ok = False
    if dryrun_path.is_file():
        dry = json.loads(dryrun_path.read_text(encoding="utf-8"))
        b_rtx = dry.get("brick_rtx2070") or {}
        b_t4 = dry.get("brick_t4") or {}
        fus = dry.get("two_node_fusion") or {}
        m41_ok = bool(
            fus.get("all_orthogonality_gates_passed")
            and float(b_rtx.get("rankme_effective_dim", 0.0)) > 20.0
            and float(b_t4.get("rankme_effective_dim", 0.0)) > 20.0
            and b_rtx.get("amp_dtype") is not None
        )

    m42_t4_half_path = REPO_ROOT / "artifacts" / "experiments" / "CHALLENGE_X_M42_T4_HALF_RECEIPT_2026-12-13.json"
    m42_status = "QUEUED_UNTIL_T4_FREE" if not gpu_probe["t4_ready_for_small_case"] else "READY_TO_EXECUTE"
    if m42_t4_half_path.is_file():
        t4_rec = json.loads(m42_t4_half_path.read_text(encoding="utf-8"))
        r1 = float((t4_rec.get("brick_rtx2070") or {}).get("rankme_effective_dim", 0.0))
        r2 = float((t4_rec.get("brick_t4") or {}).get("rankme_effective_dim", 0.0))
        if r1 <= 20.0 or r2 <= 20.0:
            m42_status = "RERUN_REQUIRED_RANKME_AND_RTX2070"

    m12_achieved = (
        lean_audit["has_t29_welch_grassmann"]
        and lean_audit["has_t30_crowded_coherence"]
        and lean_audit["zero_sorry_clean"]
    )
    milestone_status = {
        "M1.1_lean_t27_t28": "ACHIEVED" if (lean_audit["has_t27_sparse_topk"] and lean_audit["has_t28_orthogonal_gram"] and lean_audit["zero_sorry_clean"]) else "PENDING",
        "M1.2_lean_welch_grassmann_t29_t30": "ACHIEVED" if m12_achieved else "PENDING",
        "M2.1_reachy_12ep_lerobot": "ACHIEVED" if reachy_check["all_safe"] else "PENDING",
        "M3.1_crash_elastoplastic_8tasks": "ACHIEVED" if crash_check["all_verified"] else "PENDING",
        "M4.1_gated_gpu_small_case_harness": "ACHIEVED" if m41_ok else "PENDING_PR2_VALIDATION",
        "M4.2_t4_and_rtx2070_real_gpu_run": m42_status,
    }

    next_actions = []
    if not gpu_probe["t4_ready_for_small_case"]:
        next_actions.append(
            "Re-run M4.2 on T4 (fp16 autocast + RankMe > 20 gate now wired) and RTX 2070 once XAVGAMSRV is reachable."
        )
    else:
        next_actions.append(
            "T4 unlocked & free: execute scripts/validate_challenge_x_t4_and_rtx2070_small_case.py --role t4-16gb --unlock-t4 and open milestone PR."
        )
    if m12_achieved:
        next_actions.append(
            "CHALLENGE-X1 (M1.3/W4): certify T23 vs Sparse Top-k + TSV-M SVD energy envelope across N in {6,12,18,24,32} trained GPU bricks."
        )
    else:
        next_actions.append(
            "CHALLENGE-X1 (W2): prove Grassmannian Welch/Rankin frame-packing lower bound for N > 24 in JepaLeanMMLeCunSpec.lean."
        )
    next_actions.extend(
        [
            "CHALLENGE-X2 (W3): run MuJoCo reachy-mini-daemon --sim + ReachyMiniBridge(mode='sdk') closed-loop recording & launch l'X student onboarding.",
            "CHALLENGE-X3 (W3): prepare Jan 2027 Mistral Crash Dynamics 1.5B evaluation harness & P_0 physics-critic adapter slot.",
            "JEPA-X Audit Closure: train LeanLM against the 4 trap v3 families (validation-only selection) and prepare BioLM B2 amendment (>=12 validation tasks).",
        ]
    )

    receipt: dict[str, Any] = {
        "schema": "hivemind.jepa_x.challenge_x_daily_loop_receipt/1",
        "status": "OK",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_vram_used_by_loop_mib": 0,
        "gpu_probe_readonly": gpu_probe,
        "challenge_x1_lean_spec": lean_audit,
        "challenge_x2_reachy_lerobot": reachy_check,
        "challenge_x3_crash_oracle": {
            "tasks_total": crash_check["tasks_total"],
            "reference_passed": crash_check["reference_passed"],
            "decoy_rejected": crash_check["decoy_rejected"],
            "all_verified": crash_check["all_verified"],
        },
        "challenge_x4_n24_sparse_top2_cosine": e4_n24_sparse,
        "milestone_status": milestone_status,
        "next_daily_actions": next_actions,
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return receipt


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    receipt = run_daily_loop()
    RECEIPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_OUT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
