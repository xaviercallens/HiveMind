#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Train & benchmark JEPA-ReachyMini-v1 strictly on CPU (0 MiB GPU VRAM).

Applies two key engineering upgrades validated by our CPU laboratory pilot:
  1. Pre-normalization O(D) SIGReg + unit per-slice variance uniformity on latent_dim=64.
  2. Lie-tangent incremental action parametrization (`q_des = q_t + act * _STEP_SCALE`)
     coupled with sharp boundary calibration on non-clamping CBF margins, evaluated
     honestly across a 4-way active-perception benchmark:
       - `naive_head_only_unclamped`
       - `daemon_silent_clamp_baseline`
       - `jepa_reachy_mini_v1_learned_mpc` (100% learned JEPA critic, exact_cbf_shield=False)
       - `jepa_reachy_mini_v1_cbf_shielded` (JEPA MPC + analytical Lagrange/Stewart shield)
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hivemind.jepa.reachy_mini_jepa import (  # noqa: E402
    _STEP_SCALE,
    MAX_BODY_YAW_RAD,
    MAX_HEAD_YAW_RAD,
    MAX_NECK_YAW_DIFF_RAD,
    OBS_DIM,
    ReachyMiniBridge,
    ReachyMiniJEPAWorldModel,
    ReachyMiniState,
    build_reachy_observation,
    camera_gaze_unit_vector,
    plan_reachy_action_mpc,
    sigreg_prenorm_epps_pulley_loss,
    step_reachy_dop853_dynamics,
    to_lerobot_episode_frames,
)

CKPT_OUT = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/jepa_reachy_mini_v1_p0_cpu.pt")
RECEIPT_OUT = REPO_ROOT / "artifacts" / "experiments" / "JEPA_REACHY_MINI_V1_CPU_RECEIPT.json"


def _compute_rankme(z: torch.Tensor) -> tuple[float, float]:
    """Return (RankMe effective dimension, collapsed_dims_pct)."""
    zc = z - z.mean(dim=0, keepdim=True)
    _, s, _ = torch.linalg.svd(zc, full_matrices=False)
    s2 = s * s
    p = s2 / s2.sum().clamp_min(1e-12)
    rankme = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())
    stds = z.std(dim=0, unbiased=False)
    dead_pct = 100.0 * float((stds < 1e-2).float().mean().item())
    return rankme, dead_pct


def _binary_auroc(scores: np.ndarray, labels_pos: np.ndarray) -> float:
    """Exact rank-based AUROC without sklearn dependency."""
    pos = scores[labels_pos]
    neg = scores[~labels_pos]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float((diff > 0).sum() + 0.5 * (diff == 0).sum())
    return wins / float(len(pos) * len(neg))


def _generate_tangent_transitions(
    n_samples: int, seed: int, *, friction_scale: float = 1.0, dt: float = 0.14
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    obs0_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    obs1_list: list[np.ndarray] = []
    cbf1_list: list[float] = []
    gaze1_list: list[float] = []

    for i in range(n_samples):
        body0 = float(rng.uniform(-0.85 * MAX_BODY_YAW_RAD, 0.85 * MAX_BODY_YAW_RAD))
        head0 = float(
            np.clip(
                body0 + rng.uniform(-0.9 * MAX_NECK_YAW_DIFF_RAD, 0.9 * MAX_NECK_YAW_DIFF_RAD),
                -0.95 * MAX_HEAD_YAW_RAD,
                0.95 * MAX_HEAD_YAW_RAD,
            )
        )
        pitch0 = float(rng.uniform(-0.30, 0.30))
        roll0 = float(rng.uniform(-0.20, 0.20))
        q0 = np.array(
            [
                rng.uniform(-0.005, 0.005),
                rng.uniform(-0.005, 0.005),
                rng.uniform(-0.005, 0.005),
                roll0,
                pitch0,
                head0,
                body0,
                rng.uniform(-0.5, 0.5),
                rng.uniform(-0.5, 0.5),
            ],
            dtype=np.float64,
        )
        dq0 = rng.normal(0.0, 0.25, size=9).astype(np.float64)
        dq0[0:3] *= 0.04

        az = float(rng.uniform(-0.92 * MAX_HEAD_YAW_RAD, 0.92 * MAX_HEAD_YAW_RAD))
        el = float(rng.uniform(-0.24, 0.24))
        target_xyz = np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
            dtype=np.float64,
        )
        cue = float(rng.uniform(0.0, 1.0))

        mode = i % 3
        if mode == 0:
            # Coordinated body + head tracking tangent step (alpha_body in [0.55, 0.95])
            alpha_body = float(rng.uniform(0.55, 0.95))
            b_goal = float(np.clip(az * alpha_body, -0.92 * MAX_BODY_YAW_RAD, 0.92 * MAX_BODY_YAW_RAD))
            h_goal = float(np.clip(az, -0.95 * MAX_HEAD_YAW_RAD, 0.95 * MAX_HEAD_YAW_RAD))
            desired = np.array([0.0, 0.0, 0.0, 0.0, el, h_goal, b_goal, 0.0, 0.0], dtype=np.float64)
            act_norm = np.clip((desired - q0) / _STEP_SCALE, -1.0, 1.0).astype(np.float32)
            act_norm[3:] = np.clip(act_norm[3:] + rng.normal(0.0, 0.08, size=6).astype(np.float32), -1.0, 1.0)
        elif mode == 1:
            # Uncoordinated / head-heavy or boundary-crossing step
            alpha_body = float(rng.uniform(0.0, 0.35))
            b_goal = float(np.clip(az * alpha_body, -0.92 * MAX_BODY_YAW_RAD, 0.92 * MAX_BODY_YAW_RAD))
            h_goal = float(np.clip(az, -0.95 * MAX_HEAD_YAW_RAD, 0.95 * MAX_HEAD_YAW_RAD))
            desired = np.array([0.0, 0.0, 0.0, 0.0, el, h_goal, b_goal, 0.0, 0.0], dtype=np.float64)
            act_norm = np.clip((desired - q0) / _STEP_SCALE, -1.0, 1.0).astype(np.float32)
            act_norm[3:6] = np.clip(act_norm[3:6] + rng.normal(0.0, 0.35, size=3).astype(np.float32), -1.2, 1.2)
        else:
            # Broad random local step perturbations
            act_norm = rng.uniform(-1.05, 1.05, size=9).astype(np.float32)
            act_norm[0:3] *= 0.25

        q_des = q0 + (act_norm * _STEP_SCALE).astype(np.float64)
        state1, dyn1 = step_reachy_dop853_dynamics(
            ReachyMiniState(q=q0, dq=dq0), q_des, dt=dt, friction_scale=friction_scale
        )
        gaze_cos1 = float(np.dot(camera_gaze_unit_vector(state1.q), target_xyz))
        obs0 = build_reachy_observation(q0, dq0, target_xyz, audio_cue=cue)
        obs1 = build_reachy_observation(state1.q, state1.dq, target_xyz, audio_cue=cue)

        obs0_list.append(obs0)
        act_list.append(act_norm)
        obs1_list.append(obs1)
        cbf1_list.append(float(np.clip(dyn1["min_cbf_margin"], -2.0, 1.0)))
        gaze1_list.append(gaze_cos1)

    return {
        "obs0": torch.from_numpy(np.stack(obs0_list)),
        "act": torch.from_numpy(np.stack(act_list)),
        "obs1": torch.from_numpy(np.stack(obs1_list)),
        "cbf1": torch.tensor(cbf1_list, dtype=torch.float32),
        "gaze1": torch.tensor(gaze1_list, dtype=torch.float32),
    }


def _evaluate_4way_active_perception(
    model: ReachyMiniJEPAWorldModel,
    *,
    n_episodes: int = 36,
    horizon_steps: int = 8,
    dt: float = 0.14,
) -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    targets: list[np.ndarray] = []
    for k in range(n_episodes):
        sign = 1.0 if (k % 2 == 0) else -1.0
        az = sign * math.radians(float(rng.uniform(75.0, 145.0)))
        el = math.radians(float(rng.uniform(-12.0, 12.0)))
        targets.append(
            np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
        )

    strategies: dict[str, dict[str, Any]] = {}
    lerobot_sample: list[dict[str, Any]] = []

    strat_order = (
        "naive_head_only_unclamped",
        "daemon_silent_clamp_baseline",
        "jepa_reachy_mini_v1_learned_mpc",
        "jepa_reachy_mini_v1_cbf_shielded",
    )
    for strat in strat_order:
        safe_eps = 0
        final_deg_errs: list[float] = []
        min_cbfs: list[float] = []
        plan_times_ms: list[float] = []

        for ep_idx, t_xyz in enumerate(targets):
            bridge = ReachyMiniBridge(mode="dop853_twin")
            ep_min_cbf = float("inf")
            az_t = math.atan2(float(t_xyz[1]), float(t_xyz[0]))
            el_t = math.asin(float(np.clip(t_xyz[2], -0.5, 0.5)))

            for step_i in range(horizon_steps):
                t_start = time.perf_counter()
                if strat == "naive_head_only_unclamped":
                    q_des = np.array([0.0, 0.0, 0.0, 0.0, el_t, az_t, 0.0, 0.2, -0.2], dtype=np.float64)
                elif strat == "daemon_silent_clamp_baseline":
                    # Simulates Pollen daemon silently clamping head_yaw to [-65 deg, +65 deg] with static body_yaw=0
                    clamped_az = float(np.clip(az_t, -0.98 * MAX_NECK_YAW_DIFF_RAD, 0.98 * MAX_NECK_YAW_DIFF_RAD))
                    q_des = np.array([0.0, 0.0, 0.0, 0.0, el_t, clamped_az, 0.0, 0.2, -0.2], dtype=np.float64)
                elif strat == "jepa_reachy_mini_v1_learned_mpc":
                    mpc = plan_reachy_action_mpc(
                        model,
                        bridge.twin_state.q,
                        bridge.twin_state.dq,
                        t_xyz,
                        audio_cue=0.6,
                        num_candidates=72,
                        horizon=3,
                        safety_floor=0.22,
                        exact_cbf_shield=False,
                        seed=1000 + ep_idx * 10 + step_i,
                    )
                    q_des = mpc["q_des"]
                else:
                    mpc = plan_reachy_action_mpc(
                        model,
                        bridge.twin_state.q,
                        bridge.twin_state.dq,
                        t_xyz,
                        audio_cue=0.6,
                        num_candidates=72,
                        horizon=3,
                        safety_floor=0.22,
                        exact_cbf_shield=True,
                        seed=1000 + ep_idx * 10 + step_i,
                    )
                    q_des = mpc["q_des"]

                plan_times_ms.append((time.perf_counter() - t_start) * 1000.0)
                rec = bridge.dispatch_target(
                    q_des,
                    dt=dt,
                    target_gaze_xyz=t_xyz,
                    enforce_cbf=False,
                )
                ep_min_cbf = min(ep_min_cbf, float(rec["min_cbf_margin"]))

            final_cos = float(np.dot(camera_gaze_unit_vector(bridge.twin_state.q), t_xyz))
            final_err_deg = math.degrees(math.acos(float(np.clip(final_cos, -1.0, 1.0))))
            final_deg_errs.append(final_err_deg)
            min_cbfs.append(ep_min_cbf)
            if ep_min_cbf >= 0.0:
                safe_eps += 1
            if strat == "jepa_reachy_mini_v1_cbf_shielded" and ep_idx == 0:
                lerobot_sample = to_lerobot_episode_frames(bridge.history, episode_index=0, fps=25.0)

        strategies[strat] = {
            "episodes": n_episodes,
            "non_clamping_safe_episodes": safe_eps,
            "non_clamping_safe_rate_pct": round(100.0 * safe_eps / float(n_episodes), 2),
            "mean_final_gaze_deg_error": round(float(np.mean(final_deg_errs)), 2),
            "min_observed_cbf_margin": round(float(np.min(min_cbfs)), 4),
            "mean_plan_ms_cpu": round(float(np.mean(plan_times_ms)), 3),
        }

    return {
        "horizon_steps": horizon_steps,
        "step_dt_seconds": dt,
        "strategies": strategies,
        "lerobot_sample_frames": len(lerobot_sample),
        "lerobot_frame_keys": sorted(lerobot_sample[0].keys()) if lerobot_sample else [],
    }


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)

    train_ds = _generate_tangent_transitions(2400, seed=42, friction_scale=1.0, dt=0.14)
    test_ds = _generate_tangent_transitions(400, seed=137, friction_scale=1.0, dt=0.14)
    adapt_ds = _generate_tangent_transitions(320, seed=2026, friction_scale=1.35, dt=0.14)

    model = ReachyMiniJEPAWorldModel(hidden_dim=192)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)

    n_train = train_ds["obs0"].shape[0]
    bsz = 128
    epochs = 180
    for _ in range(epochs):
        perm = torch.randperm(n_train)
        for s_idx in range(0, n_train, bsz):
            idx = perm[s_idx : s_idx + bsz]
            if len(idx) < 16:
                continue
            z0 = model.encode(train_ds["obs0"][idx])
            with torch.no_grad():
                z1_target = model.encode(train_ds["obs1"][idx])
            z1_pred, cbf_pred, gaze_pred = model.predict_next(z0, train_ds["act"][idx])

            loss_pred = F.smooth_l1_loss(z1_pred, z1_target)
            loss_sigreg = sigreg_prenorm_epps_pulley_loss(z0, num_slices=64, num_knots=9)
            cbf_true = train_ds["cbf1"][idx]
            loss_cbf = 2.0 * F.smooth_l1_loss(cbf_pred, cbf_true) + 0.5 * F.binary_cross_entropy_with_logits(
                6.0 * cbf_pred, (cbf_true >= 0.05).float()
            )
            loss_gaze = 1.5 * F.smooth_l1_loss(gaze_pred, train_ds["gaze1"][idx])
            loss = loss_pred + 0.40 * loss_sigreg + loss_cbf + loss_gaze

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        z0_test = model.encode(test_ds["obs0"])
        z1_test_true = model.encode(test_ds["obs1"])
        z1_test_pred, cbf_test_pred, gaze_test_pred = model.predict_next(z0_test, test_ds["act"])

        rankme, dead_dims_pct = _compute_rankme(z0_test)
        latent_cos = float(F.cosine_similarity(z1_test_pred, z1_test_true, dim=-1).mean().item())
        cbf_mae = float(torch.abs(cbf_test_pred - test_ds["cbf1"]).mean().item())
        gaze_mae = float(torch.abs(gaze_test_pred - test_ds["gaze1"]).mean().item())

        y_safe_true = test_ds["cbf1"].numpy() >= 0.0
        y_safe_pred = cbf_test_pred.numpy() >= 0.0
        cbf_acc_pct = 100.0 * float((y_safe_true == y_safe_pred).mean())
        unsafe_auroc = _binary_auroc(-cbf_test_pred.numpy(), ~y_safe_true)

        safe_mask = train_ds["cbf1"] >= 0.05
        obs_safe = train_ds["obs0"][safe_mask]
        z_safe = model.encode(obs_safe)
        dyn_safe = torch.cat([z_safe, train_ds["act"][safe_mask]], dim=-1)
        _, _, vt_obs = torch.linalg.svd(obs_safe, full_matrices=False)
        _, _, vt_dyn = torch.linalg.svd(dyn_safe, full_matrices=False)
        v0_obs = vt_obs[:12, :]
        v0_dyn = vt_dyn[:16, :]

    for p in model.parameters():
        p.requires_grad_(False)
    model.attach_p0_adapters(v0_obs=v0_obs, v0_dyn=v0_dyn, rank=8)
    adapter_params = list(model.p0_encoder_adapter.parameters()) + list(model.p0_predictor_adapter.parameters())  # type: ignore[union-attr]
    opt_p0 = torch.optim.AdamW(adapter_params, lr=2e-3)
    for _ in range(80):
        z0_a = model.encode(adapt_ds["obs0"])
        z1_a_true = model.encode(adapt_ds["obs1"]).detach()
        z1_a_pred, cbf_a_pred, gaze_a_pred = model.predict_next(z0_a, adapt_ds["act"])
        loss_a = (
            F.smooth_l1_loss(z1_a_pred, z1_a_true)
            + F.smooth_l1_loss(cbf_a_pred, adapt_ds["cbf1"])
            + F.smooth_l1_loss(gaze_a_pred, adapt_ds["gaze1"])
        )
        opt_p0.zero_grad()
        loss_a.backward()
        opt_p0.step()

    model.eval()
    p0_enc_leak = model.p0_encoder_adapter.annihilation_norm()  # type: ignore[union-attr]
    p0_dyn_leak = model.p0_predictor_adapter.annihilation_norm()  # type: ignore[union-attr]
    max_p0_leak = max(p0_enc_leak, p0_dyn_leak)

    bench = _evaluate_4way_active_perception(model, n_episodes=36, horizon_steps=8, dt=0.14)
    elapsed = round(time.perf_counter() - t0, 2)

    CKPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "hivemind.jepa_x.reachy_mini_v1_ckpt/1",
            "model_state_dict": model.state_dict(),
            "latent_dim": model.latent_dim,
            "obs_dim": model.obs_dim,
            "act_dim": model.act_dim,
        },
        CKPT_OUT,
    )

    receipt: dict[str, Any] = {
        "schema": "hivemind.jepa_x.reachy_mini_v1_cpu_receipt/1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_vram_mib": 0,
        "elapsed_seconds": elapsed,
        "checkpoint_path": str(CKPT_OUT),
        "dataset": {
            "train_dop853_transitions": int(train_ds["obs0"].shape[0]),
            "heldout_test_transitions": int(test_ds["obs0"].shape[0]),
            "sim2real_friction_adapt_transitions": int(adapt_ds["obs0"].shape[0]),
        },
        "heldout_world_model_metrics": {
            "sigreg_mode": "pre_normalization_lambda_0.40_unit_slice_var",
            "intrinsic_obs_dim": OBS_DIM,
            "latent_dim": model.latent_dim,
            "rankme_effective_dim": round(rankme, 3),
            "collapsed_dims_pct": round(dead_dims_pct, 3),
            "next_latent_cosine": round(latent_cos, 4),
            "cbf_margin_mae": round(cbf_mae, 4),
            "cbf_safe_accuracy_pct": round(cbf_acc_pct, 2),
            "unsafe_breach_auroc": round(unsafe_auroc, 4),
            "gaze_cosine_mae": round(gaze_mae, 4),
            "p0_encoder_annihilation_norm": float(f"{p0_enc_leak:.3e}"),
            "p0_predictor_annihilation_norm": float(f"{p0_dyn_leak:.3e}"),
            "max_p0_annihilation_norm": float(f"{max_p0_leak:.3e}"),
        },
        "wide_azimuth_active_perception_benchmark": bench,
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True).encode("utf-8")
    ).hexdigest()

    RECEIPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_OUT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
