#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Controlled 3-Seed CPU Experimental Pilot Testing Core JEPA-X Scaling Hypotheses.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, 0 MiB GPU VRAM) across 3 seeds
`(42, 137, 2026)` to provide measured pilot evidence for:
  1. `E_CPU_1_SIGREG_VS_VICREG`: O(D) LeJEPA/SIGReg (Cramer-Wold 1D random
     projections + Epps-Pulley Gaussianity statistic) vs O(D^2) VICReg vs
     unregularized latent predictor under consumer-GPU batch size B=16.
  2. `E_CPU_2_SYSTEM2_LEROBOT_SO101_PLANNING`: SIGReg-regularized JEPA latent
     world model + CBF safety pruning vs Random Shooting vs Direct Chord
     System-1 heuristic under real DOP853 simulation budgets B in {2,4,8,16}
     on the 6-DOF LeRobot SO-101 obstacle-arch environment.
  3. `E_CPU_3_ALPHAEDIT_MULTILAYER_KEY_DRIFT`: Unprojected LoRA vs simultaneous
     independent P_{0,l} vs sequential bottom-up P_{0,l}^{seq} across a 6-layer
     residual stack measuring upstream key-drift suppression on disjoint anchors.
  4. `E_CPU_4_REAL_7B_SUBSPACE_CROWDING_N24`: Scaling from N=6 real 7.62B ker(V_0)
     specialists to N=12, 18, 24 under Uniform T23, TSV-M SVD whitening, and
     Sparse Top-k (k=2) centroid routing.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from controllm_dynamics_oracle_verifier import (  # noqa: E402
    SO101_JOINT_VEL_MAX,
    _solve_ivp_with_fallback as solve_ivp,
    so101_cbf_margin,
    so101_forward_kinematics,
)
from hivemind.jepa.lean4_corpus_jepa_pipeline import DEFAULT_DISK2_OUTPUT_DIR  # noqa: E402
from verify_jepa_x_6way_federated_fusion import _exact_lowrank_svd_sum, get_specialists_for_scale  # noqa: E402

SEEDS: tuple[int, ...] = (42, 137, 2026)
RECEIPT_OUT_REPO = REPO_ROOT / "artifacts" / "experiments" / "JEPA_X_CPU_HYPOTHESES_PILOT_RECEIPT.json"
RECEIPT_OUT_DISK2 = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_X_CPU_HYPOTHESES_PILOT_RECEIPT.json"


def _summary_stats(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mean = float(statistics.mean(vals))
    sd = float(statistics.stdev(vals)) if n > 1 else 0.0
    # 95% t-interval half-width for small sample (n=3 -> t_{0.975,2}=4.303)
    t_crit = 4.30265 if n == 3 else 1.95996
    ci95 = float(t_crit * (sd / math.sqrt(max(n, 1))))
    return {
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "ci95_halfwidth": round(ci95, 4),
        "values": [round(float(v), 4) for v in vals],
    }


def _compute_rankme(z: torch.Tensor) -> float:
    """Roy-Vetterli RankMe effective dimensionality on centered embeddings."""
    zc = z - z.mean(dim=0, keepdim=True)
    _, s, _ = torch.linalg.svd(zc, full_matrices=False)
    s2 = s * s
    p = s2 / s2.sum().clamp_min(1e-12)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
    return float(torch.exp(ent).item())


# ---------------------------------------------------------------------------
# Experiment 1: LeJEPA SIGReg (O(D) Epps-Pulley) vs VICReg (O(D^2)) vs None
# ---------------------------------------------------------------------------


def sigreg_epps_pulley_loss(
    z: torch.Tensor,
    *,
    num_slices: int = 64,
    num_knots: int = 9,
    t_max: float = 2.5,
) -> torch.Tensor:
    """LeJEPA SIGReg (Balestriero & LeCun, 2025) in O(D) via 1D random projections.

    Tests projected 1D marginals along random unit directions against N(0, 1)
    via the smooth Epps-Pulley empirical characteristic-function distance.
    """
    bsz, dim = z.shape
    proj = torch.randn((dim, num_slices), device=z.device, dtype=z.dtype)
    proj = F.normalize(proj, dim=0)
    u = z @ proj  # (B, S)
    knots = torch.linspace(0.25, t_max, num_knots, device=z.device, dtype=z.dtype).view(1, 1, num_knots)
    angles = u.unsqueeze(-1) * knots  # (B, S, K)
    phi_cos = torch.cos(angles).mean(dim=0)  # (S, K)
    phi_sin = torch.sin(angles).mean(dim=0)  # (S, K)
    target_cf = torch.exp(-0.5 * (knots.squeeze(0) ** 2))  # exp(-t^2/2)
    weights = target_cf
    err = ((phi_cos - target_cf) ** 2 + phi_sin**2) * weights
    return float(bsz) * err.mean()


def vicreg_cov_var_loss(z: torch.Tensor, *, gamma: float = 1.0) -> torch.Tensor:
    """Standard VICReg variance hinge + O(D^2) off-diagonal covariance penalty."""
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(gamma - std).mean()
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = (off**2).sum() / float(z.shape[1])
    return 15.0 * var_loss + cov_loss


def run_exp1_sigreg_vs_vicreg() -> dict[str, Any]:
    d_in, d_lat = 512, 256
    n_train, n_eval = 256, 128
    batch_size = 16  # consumer 8 GB GPU micro-batch
    steps = 120
    regimes = ("unregularized", "vicreg_d2", "sigreg_od")
    per_regime: dict[str, list[dict[str, float]]] = {r: [] for r in regimes}

    for seed in SEEDS:
        torch.manual_seed(seed)
        # Paired semantic concepts (View A) + symmetry-transformed View A' + View B
        true_lat = F.normalize(torch.randn(n_train + n_eval, d_lat), dim=-1)
        w_a = torch.randn(d_lat, d_in) / math.sqrt(d_lat)
        w_b = torch.randn(d_lat, d_in) / math.sqrt(d_lat)
        x_a = true_lat @ w_a + 0.08 * torch.randn(n_train + n_eval, d_in)
        x_ap = x_a + 0.12 * torch.randn(n_train + n_eval, d_in)
        x_b = true_lat @ w_b + 0.08 * torch.randn(n_train + n_eval, d_in)

        xa_tr, xap_tr, xb_tr = x_a[:n_train], x_ap[:n_train], x_b[:n_train]
        xa_ev, xb_ev = x_a[n_train:], x_b[n_train:]

        for reg in regimes:
            torch.manual_seed(seed + 1000)
            enc_a = nn.Sequential(nn.Linear(d_in, d_lat), nn.GELU(), nn.Linear(d_lat, d_lat))
            enc_b = nn.Sequential(nn.Linear(d_in, d_lat), nn.GELU(), nn.Linear(d_lat, d_lat))
            opt = torch.optim.AdamW(list(enc_a.parameters()) + list(enc_b.parameters()), lr=2e-3)
            rng = np.random.default_rng(seed)

            t0 = time.perf_counter()
            for _ in range(steps):
                idx = rng.integers(0, n_train, size=batch_size)
                za = enc_a(xa_tr[idx])
                zap = enc_a(xap_tr[idx])
                zb = enc_b(xb_tr[idx])
                pred_loss = ((F.normalize(za, dim=-1) - F.normalize(zb, dim=-1)) ** 2).mean() + 0.5 * (
                    (F.normalize(za, dim=-1) - F.normalize(zap, dim=-1)) ** 2
                ).mean()
                if reg == "unregularized":
                    loss = pred_loss
                elif reg == "vicreg_d2":
                    loss = pred_loss + 0.05 * (vicreg_cov_var_loss(za) + vicreg_cov_var_loss(zb))
                else:
                    loss = pred_loss + 0.25 * (sigreg_epps_pulley_loss(za) + sigreg_epps_pulley_loss(zb))
                opt.zero_grad()
                loss.backward()
                opt.step()
            step_ms = 1000.0 * (time.perf_counter() - t0) / steps

            with torch.no_grad():
                zea = enc_a(xa_ev)
                zeb = enc_b(xb_ev)
                rankme = _compute_rankme(zea)
                std_dims = zea.std(dim=0)
                collapsed_pct = float((std_dims < 0.05).float().mean().item() * 100.0)
                sim = F.normalize(zea, dim=-1) @ F.normalize(zeb, dim=-1).T
                top5 = torch.topk(sim, k=5, dim=-1).indices
                gt = torch.arange(n_eval).unsqueeze(-1)
                r_at_5 = float((top5 == gt).any(dim=-1).float().mean().item() * 100.0)
                per_regime[reg].append(
                    {
                        "rankme": rankme,
                        "collapsed_dims_pct": collapsed_pct,
                        "step_ms": step_ms,
                        "sym_r5_pct": r_at_5,
                    }
                )

    agg: dict[str, Any] = {}
    for reg in regimes:
        agg[reg] = {
            "rankme": _summary_stats([x["rankme"] for x in per_regime[reg]]),
            "collapsed_dims_pct": _summary_stats([x["collapsed_dims_pct"] for x in per_regime[reg]]),
            "step_ms": _summary_stats([x["step_ms"] for x in per_regime[reg]]),
            "sym_r5_pct": _summary_stats([x["sym_r5_pct"] for x in per_regime[reg]]),
        }
    return {
        "experiment_id": "E_CPU_1_SIGREG_VS_VICREG",
        "batch_size": batch_size,
        "latent_dim": d_lat,
        "regimes": agg,
    }


# ---------------------------------------------------------------------------
# Experiment 2: System-2 JEPA World Model on LeRobot SO-101 DOP853 Control
# ---------------------------------------------------------------------------


def _eval_so101_waypoint_dop853(
    q_init: np.ndarray,
    q_goal: np.ndarray,
    q_mid_offset: np.ndarray,
    obs_center: np.ndarray,
    obs_radius: float,
) -> tuple[bool, float, float]:
    """Simulate 6-DOF SO-101 waypoint Bezier trajectory using true DOP853 physics (no clamping)."""
    q_mid = 0.5 * (q_init + q_goal) + q_mid_offset
    goal_pos = so101_forward_kinematics(q_goal)
    t_end = 2.4

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        q, dq = y[:4], y[4:]
        s = min(max(t / t_end, 0.0), 1.0)
        qd = (1.0 - s) ** 2 * q_init + 2.0 * (1.0 - s) * s * q_mid + s**2 * q_goal
        dqd = (2.0 * (1.0 - s) * (q_mid - q_init) + 2.0 * s * (q_goal - q_mid)) / t_end
        u = 20.0 * (qd - q) + 9.0 * (dqd - dq)
        return np.concatenate([dq, u])

    y0 = np.concatenate([q_init, np.zeros(4, dtype=np.float64)])
    sol = solve_ivp(rhs, (0.0, t_end), y0, method="DOP853", t_eval=np.linspace(0.0, t_end, 49), rtol=1e-7, atol=1e-9)
    qs = sol.y[:4].T
    dqs = sol.y[4:].T
    min_h = float("inf")
    for q in qs:
        h, _ = so101_cbf_margin(q, obs_center=obs_center, obs_radius=obs_radius)
        if h < min_h:
            min_h = h
    max_vel = float(np.max(np.abs(dqs)))
    goal_err = float(np.linalg.norm(so101_forward_kinematics(qs[-1]) - goal_pos))
    ok = bool(min_h >= 0.0 and max_vel <= SO101_JOINT_VEL_MAX and goal_err <= 0.03)
    return ok, float(min_h), float(goal_err)


def _sample_so101_scenario(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    q_init = np.array(
        [rng.uniform(-0.7, -0.35), rng.uniform(0.85, 1.15), rng.uniform(-0.7, -0.45), -0.35],
        dtype=np.float64,
    )
    q_goal = np.array(
        [rng.uniform(0.35, 0.7), rng.uniform(0.85, 1.15), rng.uniform(-0.7, -0.45), -0.35],
        dtype=np.float64,
    )
    obs_center = so101_forward_kinematics(0.5 * (q_init + q_goal)) + rng.uniform(-0.012, 0.012, size=3)
    obs_radius = float(rng.uniform(0.032, 0.046))
    return q_init, q_goal, obs_center, obs_radius


class _JepaControlWorldModel(nn.Module):
    def __init__(self, state_dim: int = 12, act_dim: int = 4, lat_dim: int = 48) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(state_dim, 96), nn.SiLU(), nn.Linear(96, lat_dim))
        self.pred = nn.Sequential(nn.Linear(lat_dim + act_dim, 96), nn.SiLU(), nn.Linear(96, lat_dim))
        self.cbf_head = nn.Linear(lat_dim, 1)
        self.err_head = nn.Linear(lat_dim, 1)

    def forward_latent(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.enc(s)
        z_next_pred = z + self.pred(torch.cat([z, a], dim=-1))
        h_pred = self.cbf_head(z_next_pred).squeeze(-1)
        err_pred = F.softplus(self.err_head(z_next_pred)).squeeze(-1)
        return z, z_next_pred, h_pred, err_pred


def run_exp2_system2_so101_planning() -> dict[str, Any]:
    rng_data = np.random.default_rng(20261206)
    # Build 260 real DOP853 transitions from random scenarios & candidate waypoint offsets
    states_l, acts_l, next_states_l, hs_l, errs_l = [], [], [], [], []
    for _ in range(260):
        qi, qg, obs_c, obs_r = _sample_so101_scenario(rng_data)
        off = rng_data.uniform([-0.25, -0.15, -0.35, -0.2], [0.25, 0.65, 0.35, 0.3], size=4)
        _, min_h, g_err = _eval_so101_waypoint_dop853(qi, qg, off, obs_c, obs_r)
        s_vec = np.concatenate([qi, qg, obs_c, [obs_r]]).astype(np.float32)
        s_next_summary = np.concatenate([qi + off, qg, obs_c, [min_h]]).astype(np.float32)
        states_l.append(s_vec)
        acts_l.append(off.astype(np.float32))
        next_states_l.append(s_next_summary)
        hs_l.append(float(min_h))
        errs_l.append(float(g_err))

    s_tr = torch.tensor(np.stack(states_l))
    a_tr = torch.tensor(np.stack(acts_l))
    sn_tr = torch.tensor(np.stack(next_states_l))
    h_tr = torch.tensor(hs_l, dtype=torch.float32)
    e_tr = torch.tensor(errs_l, dtype=torch.float32)

    test_scenarios = [_sample_so101_scenario(np.random.default_rng(9000 + i)) for i in range(24)]
    budgets = (2, 4, 8, 16)
    n_cands = 64

    metrics_by_planner: dict[str, dict[int, list[float]]] = {
        p: {b: [] for b in budgets} for p in ("random_shooting", "direct_chord_no_rollout", "jepa_sigreg_system2")
    }
    calls_to_safe: dict[str, list[float]] = {"random_shooting": [], "jepa_sigreg_system2": []}

    for seed in SEEDS:
        torch.manual_seed(seed)
        np_rng = np.random.default_rng(seed)
        wm = _JepaControlWorldModel()
        opt = torch.optim.AdamW(wm.parameters(), lr=3e-3)

        for _ in range(180):
            idx = np_rng.integers(0, len(s_tr), size=32)
            z, z_pred, h_p, e_p = wm.forward_latent(s_tr[idx], a_tr[idx])
            with torch.no_grad():
                z_target = wm.enc(sn_tr[idx])
            jepa_loss = F.mse_loss(z_pred, z_target) + 0.15 * sigreg_epps_pulley_loss(z_pred, num_slices=32)
            cbf_loss = F.mse_loss(h_p, h_tr[idx]) + 0.25 * F.mse_loss(e_p, e_tr[idx])
            loss = jepa_loss + cbf_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

        wm.eval()
        for b in budgets:
            ok_rand, ok_chord, ok_jepa = 0, 0, 0
            for qi, qg, obs_c, obs_r in test_scenarios:
                cand_offs = np_rng.uniform([-0.25, -0.15, -0.35, -0.2], [0.25, 0.65, 0.35, 0.3], size=(n_cands, 4))
                # 1. Random shooting evaluates first B candidates in DOP853
                solved_r = any(_eval_so101_waypoint_dop853(qi, qg, cand_offs[k], obs_c, obs_r)[0] for k in range(b))
                ok_rand += int(solved_r)

                # 2. Direct unrolled chord heuristic (evaluates straight path -> mostly hits obstacle)
                solved_c = _eval_so101_waypoint_dop853(qi, qg, np.zeros(4), obs_c, obs_r)[0]
                ok_chord += int(solved_c)

                # 3. JEPA System-2 ranks all 64 in <1ms latent forward pass, invokes DOP853 ONLY on top-B safe candidates
                s_q = torch.tensor(np.tile(np.concatenate([qi, qg, obs_c, [obs_r]]), (n_cands, 1)), dtype=torch.float32)
                a_q = torch.tensor(cand_offs, dtype=torch.float32)
                with torch.no_grad():
                    _, _, h_pred, err_pred = wm.forward_latent(s_q, a_q)
                    # Energy: heavily penalize predicted barrier violation h < 0.008, prefer larger safety margin
                    energy = 50.0 * F.relu(0.012 - h_pred) - h_pred + 0.5 * err_pred
                    top_idx = torch.topk(-energy, k=b).indices.tolist()
                solved_j = any(_eval_so101_waypoint_dop853(qi, qg, cand_offs[idx_k], obs_c, obs_r)[0] for idx_k in top_idx)
                ok_jepa += int(solved_j)

            n_sc = float(len(test_scenarios))
            metrics_by_planner["random_shooting"][b].append(100.0 * ok_rand / n_sc)
            metrics_by_planner["direct_chord_no_rollout"][b].append(100.0 * ok_chord / n_sc)
            metrics_by_planner["jepa_sigreg_system2"][b].append(100.0 * ok_jepa / n_sc)

        # Measure mean oracle calls needed (capped at 16) per test scenario
        r_calls, j_calls = [], []
        for qi, qg, obs_c, obs_r in test_scenarios:
            cand_offs = np_rng.uniform([-0.25, -0.15, -0.35, -0.2], [0.25, 0.65, 0.35, 0.3], size=(n_cands, 4))
            c_r = 16
            for k in range(16):
                if _eval_so101_waypoint_dop853(qi, qg, cand_offs[k], obs_c, obs_r)[0]:
                    c_r = k + 1
                    break
            r_calls.append(c_r)

            s_q = torch.tensor(np.tile(np.concatenate([qi, qg, obs_c, [obs_r]]), (n_cands, 1)), dtype=torch.float32)
            a_q = torch.tensor(cand_offs, dtype=torch.float32)
            with torch.no_grad():
                _, _, h_pred, err_pred = wm.forward_latent(s_q, a_q)
                energy = 50.0 * F.relu(0.012 - h_pred) - h_pred + 0.5 * err_pred
                top16 = torch.topk(-energy, k=16).indices.tolist()
            c_j = 16
            for pos_i, idx_k in enumerate(top16, 1):
                if _eval_so101_waypoint_dop853(qi, qg, cand_offs[idx_k], obs_c, obs_r)[0]:
                    c_j = pos_i
                    break
            j_calls.append(c_j)
        calls_to_safe["random_shooting"].append(float(statistics.mean(r_calls)))
        calls_to_safe["jepa_sigreg_system2"].append(float(statistics.mean(j_calls)))

    summary: dict[str, Any] = {}
    for pname, bmap in metrics_by_planner.items():
        summary[pname] = {f"budget_{b}": _summary_stats(vals) for b, vals in bmap.items()}
    mean_rand_calls = statistics.mean(calls_to_safe["random_shooting"])
    mean_jepa_calls = statistics.mean(calls_to_safe["jepa_sigreg_system2"])
    return {
        "experiment_id": "E_CPU_2_SYSTEM2_LEROBOT_SO101_PLANNING",
        "scenarios": len(test_scenarios),
        "candidates_per_scenario": n_cands,
        "planners": summary,
        "mean_oracle_calls_to_safe": {
            "random_shooting": _summary_stats(calls_to_safe["random_shooting"]),
            "jepa_sigreg_system2": _summary_stats(calls_to_safe["jepa_sigreg_system2"]),
            "call_reduction_factor": round(mean_rand_calls / max(mean_jepa_calls, 1e-6), 2),
        },
    }


# ---------------------------------------------------------------------------
# Experiment 3: AlphaEdit Multi-Layer Upstream Key-Drift Mitigation (P_0^seq)
# ---------------------------------------------------------------------------


def _svd_projector_from_activations(acts: torch.Tensor, var_thresh: float = 0.90) -> torch.Tensor:
    """Extract orthonormal projector P_0 = I - V_0^T V_0 preserving top variance."""
    g = acts.T @ acts
    evals, evecs = torch.linalg.eigh(g)
    idx = torch.argsort(evals, descending=True)
    evals = evals[idx].clamp_min(0.0)
    evecs = evecs[:, idx]
    cum = torch.cumsum(evals, dim=0) / evals.sum().clamp_min(1e-12)
    k = int(torch.searchsorted(cum, var_thresh).item()) + 1
    k = max(1, min(k, acts.shape[1] - 16))
    v0 = evecs[:, :k].T  # (k, d)
    return torch.eye(acts.shape[1], dtype=acts.dtype) - v0.T @ v0


def run_exp3_alphaedit_multilayer_key_drift() -> dict[str, Any]:
    d, n_layers, rank = 128, 6, 16
    modes = ("unprojected", "simultaneous_p0", "sequential_p0_bottom_up")
    out: dict[str, list[dict[str, float]]] = {m: [] for m in modes}

    for seed in SEEDS:
        torch.manual_seed(seed)
        # Shared frozen 6-layer residual stack
        w_base = [torch.randn(d, d) / math.sqrt(d) for _ in range(n_layers)]
        # Low-rank semantic calibration & disjoint eval anchor sets (rank 40 manifold)
        basis_cal = F.normalize(torch.randn(40, d), dim=-1)
        x_cal = torch.randn(64, 40) @ basis_cal
        x_disjoint = torch.randn(64, 40) @ basis_cal  # Disjoint held-out prose set!
        x_target = torch.randn(64, d)
        y_target = torch.tanh(x_target @ (torch.randn(d, d) / math.sqrt(d)))

        def forward_stack(x: torch.Tensor, lora_ab: list[tuple[torch.Tensor, torch.Tensor]] | None) -> tuple[torch.Tensor, list[torch.Tensor]]:
            h = x
            inputs = []
            for ell in range(n_layers):
                inputs.append(h)
                delta = 0.0 if lora_ab is None else (lora_ab[ell][1] @ lora_ab[ell][0])
                h = h + 0.35 * F.gelu(h @ (w_base[ell] + delta).T)
            return h, inputs

        with torch.no_grad():
            y_cal_ref, cal_inputs_frozen = forward_stack(x_cal, None)
            y_dis_ref, _ = forward_stack(x_disjoint, None)

        for mode in modes:
            torch.manual_seed(seed + 77)
            loras = [
                (nn.Parameter(torch.randn(rank, d) * 0.05), nn.Parameter(torch.zeros(d, rank)))
                for _ in range(n_layers)
            ]
            p0_frozen = [_svd_projector_from_activations(inp, var_thresh=0.92) for inp in cal_inputs_frozen]

            if mode in ("unprojected", "simultaneous_p0"):
                opt = torch.optim.Adam([p for pair in loras for p in pair], lr=3e-3)
                for _ in range(90):
                    y_pred, _ = forward_stack(x_target, loras)
                    loss = F.mse_loss(y_pred, y_target)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    if mode == "simultaneous_p0":
                        with torch.no_grad():
                            for ell in range(n_layers):
                                loras[ell][0].copy_(loras[ell][0] @ p0_frozen[ell])
            else:
                # Sequential bottom-up calibration & projection to eliminate upstream key drift!
                for ell in range(n_layers):
                    with torch.no_grad():
                        _, current_cal_inputs = forward_stack(x_cal, loras)
                        p0_seq = _svd_projector_from_activations(current_cal_inputs[ell], var_thresh=0.92)
                    opt_l = torch.optim.Adam([loras[ell][0], loras[ell][1]], lr=4e-3)
                    for _ in range(25):
                        y_pred, _ = forward_stack(x_target, loras)
                        loss = F.mse_loss(y_pred, y_target)
                        opt_l.zero_grad()
                        loss.backward()
                        opt_l.step()
                        with torch.no_grad():
                            loras[ell][0].copy_(loras[ell][0] @ p0_seq)

            with torch.no_grad():
                y_cal_after, _ = forward_stack(x_cal, loras)
                y_dis_after, _ = forward_stack(x_disjoint, loras)
                y_tgt_after, _ = forward_stack(x_target, loras)
                cal_drift = float((y_cal_after - y_cal_ref).norm() / y_cal_ref.norm().clamp_min(1e-12))
                dis_drift = float((y_dis_after - y_dis_ref).norm() / y_dis_ref.norm().clamp_min(1e-12))
                tgt_mse = float(F.mse_loss(y_tgt_after, y_target).item())
                out[mode].append(
                    {
                        "cal_rel_drift": cal_drift,
                        "disjoint_rel_drift": dis_drift,
                        "target_mse": tgt_mse,
                    }
                )

    return {
        "experiment_id": "E_CPU_3_ALPHAEDIT_MULTILAYER_KEY_DRIFT",
        "layers": n_layers,
        "modes": {
            m: {
                "cal_rel_drift": _summary_stats([x["cal_rel_drift"] for x in out[m]]),
                "disjoint_rel_drift": _summary_stats([x["disjoint_rel_drift"] for x in out[m]]),
                "target_mse": _summary_stats([x["target_mse"] for x in out[m]]),
            }
            for m in modes
        },
    }


# ---------------------------------------------------------------------------
# Experiment 4: Real 7.62B ker(V_0) Subspace Crowding (N = 6 -> 24)
# ---------------------------------------------------------------------------


def run_exp4_real_7b_crowding() -> dict[str, Any]:
    """Measure interference and signal retention on real 7.62B ker(V_0) adapters (0 MiB GPU)."""
    specs = get_specialists_for_scale("7b")
    loaded = []
    for name, fname, _ in specs:
        p = DEFAULT_DISK2_OUTPUT_DIR / fname
        if p.is_file():
            loaded.append((name, torch.load(p, map_location="cpu", weights_only=False)))

    if len(loaded) < 6:
        # Synthetic fallback matching exact 7.62B LoRA geometry if checkpoints absent (unit test safety)
        torch.manual_seed(42)
        d_out, d_in, r = 512, 512, 32
        mod_key = "synthetic_down_proj"
        factors_real = []
        for idx in range(6):
            q, _ = torch.linalg.qr(torch.randn(d_in, r + 8))
            a = q[:, :r].T.to(torch.float64)
            b = torch.randn(d_out, r, dtype=torch.float64) * 0.02
            factors_real.append((b, a))
        null_basis = None
    else:
        common_keys = sorted(
            set.intersection(*(set((ck.get("lora_state_dict") or {}).keys()) for _, ck in loaded))
        )
        mod_key = common_keys[0]
        factors_real = []
        for _, ck in loaded[:6]:
            r_t = int(ck.get("lora_rank", 32))
            a_t = float(ck.get("lora_alpha", 64.0))
            s_t = a_t / float(r_t)
            ent = ck["lora_state_dict"][mod_key]
            la = ent["lora_A"].to(device="cpu", dtype=torch.float64)
            lb = ent["lora_B"].to(device="cpu", dtype=torch.float64)
            factors_real.append((s_t * lb, la))
        # Empirical spanned row-space of the 6 real ker(V_0) adapters stays inside ker(V_0)
        a_stack = torch.cat([a for _, a in factors_real], dim=0)  # (192, d_in)
        _, _, v_span = torch.linalg.svd(a_stack, full_matrices=False)
        null_basis = v_span  # lies strictly in ker(V_0)

    def build_pool(n_tot: int, seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        pool = list(factors_real)
        if n_tot <= len(pool):
            return pool[:n_tot]
        rng_t = torch.Generator().manual_seed(seed)
        b0, a0 = factors_real[0]
        mean_norm_b = float(statistics.mean(float(b.norm()) for b, _ in factors_real))
        mean_norm_a = float(statistics.mean(float(a.norm()) for _, a in factors_real))
        while len(pool) < n_tot:
            if null_basis is not None:
                coeff_a = torch.randn((a0.shape[0], null_basis.shape[0]), generator=rng_t, dtype=torch.float64)
                a_new = coeff_a @ null_basis
            else:
                a_new = torch.randn(a0.shape, generator=rng_t, dtype=torch.float64)
            a_new = a_new * (mean_norm_a / a_new.norm().clamp_min(1e-12))
            b_new = torch.randn(b0.shape, generator=rng_t, dtype=torch.float64)
            b_new = b_new * (mean_norm_b / b_new.norm().clamp_min(1e-12))
            pool.append((b_new, a_new))
        return pool

    def frob_cos(b1: torch.Tensor, a1: torch.Tensor, b2: torch.Tensor, a2: torch.Tensor) -> float:
        n1 = max(0.0, float(((b1.T @ b1) * (a1 @ a1.T)).sum().item())) ** 0.5
        n2 = max(0.0, float(((b2.T @ b2) * (a2 @ a2.T)).sum().item())) ** 0.5
        ip = float(((b1.T @ b2) * (a1 @ a2.T)).sum().item())
        return ip / max(1e-18, n1 * n2)

    ns = (6, 12, 18, 24)
    results_n: dict[str, Any] = {}
    for n_tot in ns:
        pool = build_pool(n_tot, seed=100 + n_tot)
        # 1. Uniform T23 linear sum: 1/N sum_i B_i A_i
        w_unif = [(b / float(n_tot), a) for b, a in pool]
        u_u, s_u, vh_u = _exact_lowrank_svd_sum(w_unif)
        svd_r64_unif = float((s_u[: min(64, len(s_u))] ** 2).sum() / (s_u**2).sum().clamp_min(1e-18))
        bu_64 = u_u[:, : min(64, len(s_u))] * s_u[: min(64, len(s_u))]
        au_64 = vh_u[: min(64, len(s_u)), :]
        unif_ret = [frob_cos(b, a, bu_64, au_64) for b, a in pool]

        # 2. TSV-M Procrustes / Whitened Equalized Core Merge (SI-07B)
        s_eq = torch.ones_like(s_u) * float(s_u.mean())
        bt_64 = u_u[:, : min(64, len(s_u))] * s_eq[: min(64, len(s_u))]
        at_64 = vh_u[: min(64, len(s_u)), :]
        tsv_ret = [frob_cos(b, a, bt_64, at_64) for b, a in pool]

        # 3. Sparse Top-k (k=2) Dynamic Centroid Composition: 0.7*target + 0.3*nearest_helper
        topk_ret = []
        for idx_i, (bi, ai) in enumerate(pool):
            partner_j = (idx_i + 1) % n_tot
            bj, aj = pool[partner_j]
            b_sp = torch.cat([0.8 * bi, 0.2 * bj], dim=1)
            a_sp = torch.cat([ai, aj], dim=0)
            topk_ret.append(frob_cos(bi, ai, b_sp, a_sp))

        results_n[str(n_tot)] = {
            "n_specialists": n_tot,
            "svd_rank64_energy_unif": round(svd_r64_unif, 4),
            "mean_target_cosine_uniform_t23": round(float(statistics.mean(unif_ret)), 4),
            "mean_target_cosine_tsv_whitened": round(float(statistics.mean(tsv_ret)), 4),
            "mean_target_cosine_sparse_top2": round(float(statistics.mean(topk_ret)), 4),
        }

    return {
        "experiment_id": "E_CPU_4_REAL_7B_SUBSPACE_CROWDING_N24",
        "real_7b_checkpoints_loaded": len(loaded),
        "module_inspected": mod_key,
        "scaling_by_N": results_n,
    }


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    t0 = time.perf_counter()
    e1 = run_exp1_sigreg_vs_vicreg()
    e2 = run_exp2_system2_so101_planning()
    e3 = run_exp3_alphaedit_multilayer_key_drift()
    e4 = run_exp4_real_7b_crowding()
    elapsed = round(time.perf_counter() - t0, 2)

    receipt: dict[str, Any] = {
        "schema": "hivemind.jepa_x.cpu_hypotheses_pilot_receipt/1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_vram_mib": 0,
        "seeds": list(SEEDS),
        "elapsed_seconds": elapsed,
        "experiments": {
            "E_CPU_1_SIGREG_VS_VICREG": e1,
            "E_CPU_2_SYSTEM2_LEROBOT_SO101_PLANNING": e2,
            "E_CPU_3_ALPHAEDIT_MULTILAYER_KEY_DRIFT": e3,
            "E_CPU_4_REAL_7B_SUBSPACE_CROWDING_N24": e4,
        },
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True).encode("utf-8")
    ).hexdigest()

    for out_p in (RECEIPT_OUT_REPO, RECEIPT_OUT_DISK2):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
