# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only (`0 MiB` GPU) 3-seed concept validation suite for JEPA-X^2 -> X^3/X^4 evolution.

Empirically tests four algorithmic building blocks audited from 2025-2026 JEPA literature and
Loop-1 / WSP-0 findings BEFORE consuming any Tesla T4 GPU time:

  V1. `SADL` (`arXiv:2611.21596`) vs `pre_norm_sigreg` (`L1`) vs `post_norm_sigreg` (negative control):
      Measures raw encoder `RankMe(H)`, projector `RankMe(Z)`, and dead dimensions under nominal LR
      and hostile `4x LR` stress in small-batch regime (`B=32`, 3 seeds `3072, 3073, 3074`).
  V2. `JEPA-DNA` (`arXiv:2602.17162v4`) 2-stage encoder freeze (`freeze_encoder_steps`) + `ker(V_0)` `P_0`:
      Measures initial encoder drift, final EMA target alignment, and exact `||Delta W V_0^T||_F < 1e-6`
      comparing simultaneous unfreezing vs predictor warm-up first.
  V3. `JEPA-DNA` Table 13 optimizer ablation (`SGDM momentum=0.9` vs `AdamW` on EMA/JEPA branch):
      Measures 3-seed mean & inter-seed std of held-out latent cosine alignment and `RankMe(H)`.
  V4. `INTACT` (`arXiv:2607.26056`) isomorphic intent-to-action head + `Guarded-A-CBF` on Reachy Mini:
      Trains $G_eta([z_t, m_t, z_t * m_t, a_{t-1}])$ with asymmetric gradients on real `ReachyMiniState`
      non-clamping kinematics (`hivemind.jepa.reachy_mini_jepa`) and compares unshielded `INTACT-Direct`
      vs `INTACT + Guarded-A-CBF` on CPU latency (ms/step), safety rate, and gaze error.

Honest reporting: all measured metrics (positive or negative) are recorded verbatim with SHA-256 sealing.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY
from hivemind.jepa.reachy_mini_jepa import (
    ACT_DIM,
    OBS_DIM,
    P0NullSpaceAdapter,
    ReachyMiniState,
    build_reachy_observation,
    camera_gaze_unit_vector,
    compute_reachy_cbf_margins,
    sigreg_prenorm_epps_pulley_loss,
)

CONCEPT_VALIDATOR_SCHEMA: str = "hivemind.jepax2.cpu_concept_validation.v1"
EXPECTED_SPECIALIST_COUNT: int = 11
DEFAULT_SEEDS: tuple[int, ...] = (3072, 3073, 3074)


def compute_rankme_effective_rank(embeddings: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute RankMe effective rank exp(-sum p_i log p_i) from singular values of centered embeddings."""
    x = embeddings.detach().to(dtype=torch.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D tensor with >=2 rows, got {tuple(x.shape)}")
    x_centered = x - x.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(x_centered)
    total = float(svals.sum().item())
    if total <= eps:
        return 1.0
    probs = (svals / total).clamp(min=eps)
    entropy = -float((probs * torch.log(probs)).sum().item())
    return float(math.exp(entropy))


def compute_dead_dims_pct(embeddings: torch.Tensor, std_tol: float = 1e-3) -> float:
    """Percentage of latent dimensions with batch standard deviation below `std_tol`."""
    stds = embeddings.detach().to(dtype=torch.float32).std(dim=0, unbiased=False)
    dead = int((stds < std_tol).sum().item())
    return round(100.0 * dead / float(max(1, stds.numel())), 2)


def compute_sadl_supply_demand_loss(
    h_encoder: torch.Tensor,
    z_projector: torch.Tensor,
    *,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, float, float]:
    """One-sided SADL (`arXiv:2611.21596`) encoder supply-vs-demand regularizer (0 extra trainable params).

    Compares detached projector sample variation `q` (demand) against raw encoder sample variation &
    energy retention `k` (supply), penalizing `H` strictly when `k < q`:
      `S(H, sg(Z)) = [log(q + eps) - log(k + eps)]_+^2`.
    """
    z_det = z_projector.detach()
    z_c = z_det - z_det.mean(dim=0, keepdim=True)
    h_c = h_encoder - h_encoder.mean(dim=0, keepdim=True)

    # Demand q: normalized sample-difference spread in projector output Z (detached)
    z_energy = (z_det.pow(2).mean() + eps)
    q_exc = (z_c.pow(2).mean() / z_energy).clamp(min=eps, max=1.0)
    z_std_ok = (z_det.std(dim=0, unbiased=False).clamp(max=1.0).mean()).clamp(min=eps)
    q_demand = (q_exc * z_std_ok).detach()

    # Supply k: fraction of raw encoder energy carried by inter-sample variation (not shared mean)
    h_energy = h_encoder.pow(2).mean() + eps
    k_exc = (h_c.pow(2).mean() / h_energy).clamp(min=eps, max=1.0)
    # Cross-covariance transfer fraction between centered H and detached Z
    bsz = max(1, h_c.shape[0] - 1)
    h_norm = F.normalize(h_c, dim=0, eps=eps)
    z_norm = F.normalize(z_c, dim=0, eps=eps)
    cross = (h_norm.T @ z_norm) / float(bsz)
    k_tr = cross.pow(2).mean().sqrt().clamp(min=eps, max=1.0)
    k_supply = torch.minimum(k_exc, k_tr)

    gap = F.relu(torch.log(q_demand + eps) - torch.log(k_supply + eps))
    loss = gap.pow(2)
    return loss, float(q_demand.item()), float(k_supply.item())


def compute_deterministic_vicreg_loss(z_det: torch.Tensor, *, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """JEPA-DNA (`arXiv:2602.17162v4` §3.3.3) deterministic VICReg variance + off-diagonal covariance loss."""
    bsz, dim = z_det.shape
    z_c = z_det - z_det.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_c.var(dim=0, unbiased=False) + eps)
    l_var = F.relu(gamma - std).mean()
    cov = (z_c.T @ z_c) / float(max(1, bsz - 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    l_cov = off_diag.pow(2).sum() / float(dim)
    return l_var + 0.04 * l_cov


class _SmallEncoderProjector(nn.Module):
    def __init__(self, in_dim: int = 24, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
        )
        # Shared-mean bias initialization mimicking SADL paper diagnosis (~dominant shared component)
        with torch.no_grad():
            self.encoder[-1].bias.fill_(8.0)
        self.projector = nn.Sequential(
            nn.BatchNorm1d(latent_dim),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        z = self.projector(h)
        return h, z


def run_v1_sadl_vs_sigreg_cpu(
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    steps: int = 45,
    batch_size: int = 32,
) -> dict[str, Any]:
    """V1: Compare post-norm SIGReg (neg control), pre-norm SIGReg, and pre-norm SIGReg + SADL across LR regimes."""
    regimes = {"nominal_lr_1e3": 1e-3, "stress_lr_4e3": 4e-3}
    arms = ("post_norm_sigreg_only", "pre_norm_sigreg_only", "pre_norm_sigreg_plus_sadl")
    results: dict[str, dict[str, Any]] = {}

    for reg_name, lr in regimes.items():
        results[reg_name] = {}
        for arm in arms:
            rankme_h_list: list[float] = []
            rankme_z_list: list[float] = []
            dead_h_list: list[float] = []
            supply_list: list[float] = []

            for seed in seeds:
                torch.manual_seed(seed)
                net = _SmallEncoderProjector(in_dim=24, latent_dim=32)
                opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)

                # Synthetic multi-view paired inputs sharing an underlying 16D factor
                gen = torch.Generator().manual_seed(seed + 100)
                factors = torch.randn((batch_size * 4, 16), generator=gen)
                mix = torch.randn((16, 24), generator=gen) / math.sqrt(16.0)
                x1_pool = factors @ mix + 0.08 * torch.randn((batch_size * 4, 24), generator=gen)
                x2_pool = factors @ mix + 0.08 * torch.randn((batch_size * 4, 24), generator=gen)

                last_k = 0.0
                for step in range(steps):
                    lo = (step * batch_size) % (batch_size * 4)
                    x1 = x1_pool[lo : lo + batch_size]
                    x2 = x2_pool[lo : lo + batch_size]
                    h1, z1 = net(x1)
                    _h2, z2 = net(x2)
                    pred_loss = F.mse_loss(F.normalize(z1, dim=-1), F.normalize(z2.detach(), dim=-1))

                    if arm == "post_norm_sigreg_only":
                        reg_loss = 0.25 * sigreg_prenorm_epps_pulley_loss(F.normalize(z1, dim=-1), num_slices=32)
                        sadl_loss, _, last_k = compute_sadl_supply_demand_loss(h1, z1)
                        total = pred_loss + reg_loss
                    elif arm == "pre_norm_sigreg_only":
                        reg_loss = 0.25 * sigreg_prenorm_epps_pulley_loss(h1, num_slices=32)
                        _, _, last_k = compute_sadl_supply_demand_loss(h1, z1)
                        total = pred_loss + reg_loss
                    else:
                        reg_loss = 0.25 * sigreg_prenorm_epps_pulley_loss(h1, num_slices=32)
                        sadl_loss, _, last_k = compute_sadl_supply_demand_loss(h1, z1)
                        total = pred_loss + reg_loss + 0.15 * sadl_loss

                    opt.zero_grad(set_to_none=True)
                    total.backward()
                    opt.step()

                net.eval()
                with torch.no_grad():
                    h_eval, z_eval = net(x1_pool)
                    rankme_h_list.append(compute_rankme_effective_rank(h_eval))
                    rankme_z_list.append(compute_rankme_effective_rank(z_eval))
                    dead_h_list.append(compute_dead_dims_pct(h_eval))
                    supply_list.append(last_k)

            results[reg_name][arm] = {
                "mean_rankme_h": round(float(np.mean(rankme_h_list)), 3),
                "std_rankme_h": round(float(np.std(rankme_h_list)), 3),
                "mean_rankme_z": round(float(np.mean(rankme_z_list)), 3),
                "mean_dead_dims_h_pct": round(float(np.mean(dead_h_list)), 2),
                "mean_encoder_supply_k": round(float(np.mean(supply_list)), 4),
            }

    return {
        "experiment": "V1_SADL_VS_POSTNORM_COLLAPSE",
        "seeds": list(seeds),
        "regimes": results,
    }


def run_v2_jepa_dna_2stage_freeze_and_ker_v0_cpu(
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    total_steps: int = 60,
    freeze_steps: int = 20,
) -> dict[str, Any]:
    """V2: Validate JEPA-DNA 2-stage predictor warmup (`freeze_encoder_steps`) with `ker(V_0)` `P_0` adapter."""
    arms = ("joint_from_step0", "two_stage_freeze_predictor_warmup")
    out: dict[str, Any] = {}

    for arm in arms:
        early_drifts: list[float] = []
        final_cosines: list[float] = []
        p0_leaks: list[float] = []
        rankmes: list[float] = []

        for seed in seeds:
            torch.manual_seed(seed)
            gen = torch.Generator().manual_seed(seed + 200)
            in_dim, lat_dim = 32, 32
            v0 = torch.randn((8, in_dim), generator=gen)

            base_enc = nn.Linear(in_dim, lat_dim, bias=False)
            for p in base_enc.parameters():
                p.requires_grad_(False)
            p0_adapter = P0NullSpaceAdapter(in_dim, lat_dim, v0, rank=8)
            predictor = nn.Sequential(
                nn.Linear(lat_dim, 64),
                nn.GELU(),
                nn.Linear(64, lat_dim),
            )
            # Re-masking learnable latent mask token (JEPA-DNA §3.2)
            mask_token = nn.Parameter(torch.randn(lat_dim) * 0.05)

            # EMA target copy of adapter
            ema_a = p0_adapter.lora_A.detach().clone()
            ema_b = p0_adapter.lora_B.detach().clone()

            # Synthetic structured sequence views + anchor prose inputs in span(V_0)
            x_data = torch.randn((96, in_dim), generator=gen)
            x_masked = x_data.clone()
            x_masked[:, :8] = 0.0

            def encode_ctx(
                x_in: torch.Tensor,
                _base: nn.Linear = base_enc,
                _adp: P0NullSpaceAdapter = p0_adapter,
            ) -> torch.Tensor:
                return _base(x_in) + _adp(x_in)

            def encode_ema(
                x_in: torch.Tensor,
                _base: nn.Linear = base_enc,
                _adp: P0NullSpaceAdapter = p0_adapter,
                _ea: torch.Tensor = ema_a,
                _eb: torch.Tensor = ema_b,
            ) -> torch.Tensor:
                proj_x = x_in @ _adp.p0.T
                return _base(x_in) + F.linear(F.linear(proj_x, _ea), _eb)

            with torch.no_grad():
                h_init = encode_ctx(x_data).clone()

            opt = torch.optim.SGD(
                list(p0_adapter.parameters()) + list(predictor.parameters()) + [mask_token],
                lr=0.05,
                momentum=0.9,
                weight_decay=1e-3,
            )

            early_drift = 0.0
            for step in range(total_steps):
                freeze_now = arm == "two_stage_freeze_predictor_warmup" and step < freeze_steps
                for p in p0_adapter.parameters():
                    p.requires_grad_(not freeze_now)

                h_ctx = encode_ctx(x_masked)
                # Latent re-masking: inject learned [MASK] vector before predictor
                h_in = h_ctx + 0.15 * mask_token.unsqueeze(0)
                z_pred = predictor(h_in)
                with torch.no_grad():
                    z_tgt = encode_ema(x_data)

                l_jepa = (1.0 - F.cosine_similarity(z_pred, z_tgt, dim=-1)).mean()
                # Deterministic VICReg branch on unmasked inputs (JEPA-DNA §3.3.3)
                h_det = encode_ctx(x_data)
                l_vicreg = compute_deterministic_vicreg_loss(h_det)
                loss = l_jepa + 0.10 * l_vicreg

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                # Update EMA weights
                with torch.no_grad():
                    ema_a.mul_(0.98).add_(p0_adapter.lora_A.detach(), alpha=0.02)
                    ema_b.mul_(0.98).add_(p0_adapter.lora_B.detach(), alpha=0.02)
                    if step == freeze_steps - 1:
                        early_drift = float(torch.linalg.norm(encode_ctx(x_data) - h_init).item() / math.sqrt(x_data.numel()))

            with torch.no_grad():
                h_final = encode_ctx(x_data)
                z_pred_f = predictor(encode_ctx(x_masked) + 0.15 * mask_token.unsqueeze(0))
                z_tgt_f = encode_ema(x_data)
                final_cos = float(F.cosine_similarity(z_pred_f, z_tgt_f, dim=-1).mean().item())
                early_drifts.append(early_drift)
                final_cosines.append(final_cos)
                p0_leaks.append(p0_adapter.annihilation_norm())
                rankmes.append(compute_rankme_effective_rank(h_final))

        out[arm] = {
            "mean_early_encoder_drift": round(float(np.mean(early_drifts)), 6),
            "mean_final_ema_cosine": round(float(np.mean(final_cosines)), 4),
            "std_final_ema_cosine": round(float(np.std(final_cosines)), 4),
            "max_p0_annihilation_norm": float(f"{max(p0_leaks):.3e}"),
            "mean_rankme_h": round(float(np.mean(rankmes)), 3),
        }

    return {
        "experiment": "V2_JEPA_DNA_2STAGE_FREEZE_AND_KER_V0",
        "seeds": list(seeds),
        "arms": out,
    }


def run_v3_sgdm_vs_adamw_ema_cpu(
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    steps: int = 80,
) -> dict[str, Any]:
    """V3: JEPA-DNA Table 13 ablation — `SGDM (momentum=0.9)` vs `AdamW` on EMA latent predictor alignment."""
    arms = ("sgdm_momentum_0p9", "adamw_default")
    summary: dict[str, Any] = {}

    for arm in arms:
        val_cosines: list[float] = []
        rankmes: list[float] = []

        for seed in seeds:
            torch.manual_seed(seed)
            gen = torch.Generator().manual_seed(seed + 300)
            dim = 32
            x_tr = torch.randn((128, dim), generator=gen)
            x_tr_masked = x_tr.clone()
            x_tr_masked[:, ::3] = 0.0
            x_va = torch.randn((64, dim), generator=gen)
            x_va_masked = x_va.clone()
            x_va_masked[:, ::3] = 0.0

            enc = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, dim))
            ema_enc = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, dim))
            ema_enc.load_state_dict(enc.state_dict())
            for p in ema_enc.parameters():
                p.requires_grad_(False)

            pred = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, dim))
            params = list(enc.parameters()) + list(pred.parameters())
            if arm == "sgdm_momentum_0p9":
                opt: torch.optim.Optimizer = torch.optim.SGD(params, lr=0.05, momentum=0.9, weight_decay=0.01)
            else:
                opt = torch.optim.AdamW(params, lr=5e-4, betas=(0.9, 0.999), weight_decay=0.05)

            for step in range(steps):
                lo = (step * 32) % 128
                xm = x_tr_masked[lo : lo + 32]
                xu = x_tr[lo : lo + 32]
                h_ctx = enc(xm)
                z_hat = pred(h_ctx)
                with torch.no_grad():
                    z_tgt = ema_enc(xu)
                l_jepa = (1.0 - F.cosine_similarity(z_hat, z_tgt, dim=-1)).mean()
                l_vr = compute_deterministic_vicreg_loss(enc(xu))
                loss = l_jepa + 0.10 * l_vr
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                with torch.no_grad():
                    for p_ctx, p_ema in zip(enc.parameters(), ema_enc.parameters(), strict=True):
                        p_ema.mul_(0.99).add_(p_ctx.detach(), alpha=0.01)

            with torch.no_grad():
                z_hat_va = pred(enc(x_va_masked))
                z_tgt_va = ema_enc(x_va)
                val_cosines.append(float(F.cosine_similarity(z_hat_va, z_tgt_va, dim=-1).mean().item()))
                rankmes.append(compute_rankme_effective_rank(ema_enc(x_va)))

        summary[arm] = {
            "mean_val_ema_cosine": round(float(np.mean(val_cosines)), 4),
            "std_val_ema_cosine": round(float(np.std(val_cosines)), 4),
            "mean_ema_rankme": round(float(np.mean(rankmes)), 3),
        }

    return {
        "experiment": "V3_JEPA_DNA_SGDM_VS_ADAMW_EMA",
        "seeds": list(seeds),
        "arms": summary,
    }


class _IntactReachyHead(nn.Module):
    """INTACT (`arXiv:2607.26056`) shared isomorphic intent-to-action head over Reachy Mini latents."""

    def __init__(self, obs_dim: int = OBS_DIM, lat_dim: int = 32, act_dim: int = ACT_DIM) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(obs_dim, 64), nn.GELU(), nn.Linear(64, lat_dim))
        # Input grammar x_t(m_t) = [z_t, m_t, z_t * m_t, a_{t-1}]
        self.action_head = nn.Sequential(
            nn.Linear(lat_dim * 3 + act_dim, 64),
            nn.GELU(),
            nn.Linear(64, act_dim),
            nn.Tanh(),
        )

    def predict_action(self, z_t: torch.Tensor, intent_m: torch.Tensor, prev_a: torch.Tensor) -> torch.Tensor:
        x_in = torch.cat([z_t, intent_m, z_t * intent_m, prev_a], dim=-1)
        return self.action_head(x_in)


def _step_reachy_kinematic(state: ReachyMiniState, act_norm: np.ndarray) -> ReachyMiniState:
    """Apply incremental joint step with normalized action clipped to [-1, 1] (no joint-envelope clamping)."""
    step_scale = np.array([0.008, 0.008, 0.008, 0.14, 0.14, 0.22, 0.45, 0.25, 0.25], dtype=np.float64)
    q_next = state.q + np.clip(act_norm, -1.0, 1.0) * step_scale
    dq_next = (q_next - state.q) / 0.14
    return ReachyMiniState(q=q_next, dq=dq_next)


def run_v4_intact_guarded_cbf_reachy_cpu(*, seed: int = 3072) -> dict[str, Any]:
    """V4: Train INTACT isomorphic head on CPU and compare Direct (neg control) vs Guarded-A-CBF on Reachy Mini."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # 1. Build 180 safe Reachy Mini transitions targeting large azimuths (+/- 75..135 deg)
    obs_t_list, obs_next_list, obs_goal_list, act_list, prev_act_list = [], [], [], [], []
    step_scale = np.array([0.008, 0.008, 0.008, 0.14, 0.14, 0.22, 0.45, 0.25, 0.25], dtype=np.float64)

    for _ in range(180):
        az = float(rng.choice([-1.0, 1.0]) * rng.uniform(math.radians(75.0), math.radians(135.0)))
        target_dir = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
        cur = ReachyMiniState.neutral()
        goal_q = np.zeros(9, dtype=np.float64)
        # Co-rotate body_yaw + head_yaw safely within physical envelope
        goal_q[6] = np.clip(az * 0.72, -2.4, 2.4)
        goal_q[5] = np.clip(az - goal_q[6], -0.75, 0.75)
        goal_st = ReachyMiniState(q=goal_q, dq=np.zeros(9, dtype=np.float64))
        prev_a = np.zeros(9, dtype=np.float64)

        for _step in range(3):
            delta = goal_st.q - cur.q
            a_cmd = np.clip(delta / step_scale, -1.0, 1.0)
            nxt = _step_reachy_kinematic(cur, a_cmd)
            obs_t_list.append(build_reachy_observation(cur.q, cur.dq, target_dir))
            obs_next_list.append(build_reachy_observation(nxt.q, nxt.dq, target_dir))
            obs_goal_list.append(build_reachy_observation(goal_st.q, goal_st.dq, target_dir))
            act_list.append(a_cmd)
            prev_act_list.append(prev_a.copy())
            prev_a = a_cmd
            cur = nxt

    o_t = torch.tensor(np.asarray(obs_t_list), dtype=torch.float32)
    o_n = torch.tensor(np.asarray(obs_next_list), dtype=torch.float32)
    o_g = torch.tensor(np.asarray(obs_goal_list), dtype=torch.float32)
    a_gt = torch.tensor(np.asarray(act_list), dtype=torch.float32)
    a_prev = torch.tensor(np.asarray(prev_act_list), dtype=torch.float32)

    # 2. Train INTACT isomorphic head (attached local intent + detached goal intent + pre-norm SIGReg)
    model = _IntactReachyHead()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _epoch in range(45):
        z_t = model.encoder(o_t)
        z_n = model.encoder(o_n)
        z_g = model.encoder(o_g)
        m_local = z_n - z_t  # attached physical successor
        m_goal = z_g.detach() - z_t  # detached deployment goal
        a_local = model.predict_action(z_t, m_local, a_prev)
        a_goal = model.predict_action(z_t, m_goal, a_prev)
        loss = (
            F.mse_loss(a_local, a_gt)
            + F.mse_loss(a_goal, a_gt)
            + 0.15 * sigreg_prenorm_epps_pulley_loss(z_t, num_slices=32)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()

    # 3. Evaluate on 12 held-out large-azimuth targets (+/- 80..135 deg)
    targets_deg = [-135, -120, -105, -95, -85, -80, 80, 85, 95, 105, 120, 135]
    eval_modes: dict[str, Any] = {}

    for mode in ("intact_direct_unshielded", "intact_guarded_a_cbf"):
        eval_rng = np.random.default_rng(seed + 400)
        safe_count = 0
        gaze_errs_deg: list[float] = []
        min_cbf_all = float("inf")
        step_latencies_ms: list[float] = []

        for deg in targets_deg:
            az = math.radians(float(deg))
            target_dir = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
            goal_q = np.zeros(9, dtype=np.float64)
            goal_q[6] = np.clip(az * 0.72, -2.4, 2.4)
            goal_q[5] = np.clip(az - goal_q[6], -0.75, 0.75)
            goal_obs = torch.tensor(
                build_reachy_observation(goal_q, np.zeros(9, dtype=np.float64), target_dir),
                dtype=torch.float32,
            ).unsqueeze(0)

            st = ReachyMiniState.neutral()
            prev_a_vec = torch.zeros((1, ACT_DIM), dtype=torch.float32)
            ep_safe = True

            for _step in range(5):
                t0 = time.perf_counter()
                cur_obs = torch.tensor(
                    build_reachy_observation(st.q, st.dq, target_dir),
                    dtype=torch.float32,
                ).unsqueeze(0)
                with torch.no_grad():
                    z_t = model.encoder(cur_obs)
                    z_g = model.encoder(goal_obs)
                    a_dir = model.predict_action(z_t, z_g - z_t, prev_a_vec).squeeze(0).numpy()

                if mode == "intact_direct_unshielded":
                    chosen_a = a_dir
                else:
                    # Guarded A: evaluate Direct + 8 local perturbations, fail-closed CBF shield
                    cands = (
                        [a_dir]
                        + [np.clip(a_dir + eval_rng.normal(0.0, 0.15, size=ACT_DIM), -1.0, 1.0) for _ in range(8)]
                        + [np.zeros(ACT_DIM, dtype=np.float64)]
                    )
                    best_a = np.zeros(ACT_DIM, dtype=np.float64)
                    best_score = -1e9
                    for cand in cands:
                        nxt_c = _step_reachy_kinematic(st, cand)
                        margins = compute_reachy_cbf_margins(nxt_c.q)
                        if margins["min_margin"] >= 0.0:
                            gaze_c = camera_gaze_unit_vector(nxt_c.q)
                            align = float(np.dot(gaze_c, target_dir))
                            if align > best_score:
                                best_score = align
                                best_a = cand
                    chosen_a = best_a

                step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                st = _step_reachy_kinematic(st, chosen_a)
                prev_a_vec = torch.tensor(chosen_a, dtype=torch.float32).unsqueeze(0)
                m_now = float(compute_reachy_cbf_margins(st.q)["min_margin"])
                min_cbf_all = min(min_cbf_all, m_now)
                if m_now < 0.0:
                    ep_safe = False

            if ep_safe:
                safe_count += 1
            final_gaze = camera_gaze_unit_vector(st.q)
            cos_err = float(np.clip(np.dot(final_gaze, target_dir), -1.0, 1.0))
            gaze_errs_deg.append(math.degrees(math.acos(cos_err)))

        eval_modes[mode] = {
            "safe_episodes": f"{safe_count}/{len(targets_deg)}",
            "safe_rate_pct": round(100.0 * safe_count / float(len(targets_deg)), 2),
            "min_observed_cbf_margin": round(min_cbf_all, 4),
            "mean_gaze_error_deg": round(float(np.mean(gaze_errs_deg)), 2),
            "median_step_latency_ms": round(float(np.median(step_latencies_ms)), 3),
        }

    return {
        "experiment": "V4_INTACT_ISOMORPHIC_GUARDED_CBF_REACHY",
        "seed": seed,
        "targets_evaluated": len(targets_deg),
        "modes": eval_modes,
    }


_VOLATILE_RECEIPT_TOP_KEYS = frozenset({"receipt_sha256", "cpu_wall_seconds", "recorded_at_utc"})


def compute_concept_validation_receipt_sha256(report: dict[str, Any]) -> str:
    """Compute the deterministic SHA-256 seal of a CPU concept validation receipt (excluding wall timings)."""
    v4 = report["v4_intact_guarded_cbf_reachy"]
    v4_det = {
        **v4,
        "modes": {
            mode_k: {k: val for k, val in mode_v.items() if k != "median_step_latency_ms"}
            for mode_k, mode_v in v4["modes"].items()
        },
    }
    det_payload = {
        k: v
        for k, v in report.items()
        if k not in _VOLATILE_RECEIPT_TOP_KEYS
    }
    det_payload["v4_intact_guarded_cbf_reachy"] = v4_det
    blob = json.dumps(det_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def run_all_jepax2_cpu_concept_validations() -> dict[str, Any]:
    """Execute all 4 CPU concept validations and return a SHA-256 self-sealed receipt (`0 MiB` GPU)."""
    if len(JEPA_X_SPECIALIST_REGISTRY) != EXPECTED_SPECIALIST_COUNT:
        raise RuntimeError(
            f"JEPA_X_SPECIALIST_REGISTRY invariant violated: expected {EXPECTED_SPECIALIST_COUNT}"
        )

    t0 = time.perf_counter()
    v1 = run_v1_sadl_vs_sigreg_cpu()
    v2 = run_v2_jepa_dna_2stage_freeze_and_ker_v0_cpu()
    v3 = run_v3_sgdm_vs_adamw_ema_cpu()
    v4 = run_v4_intact_guarded_cbf_reachy_cpu()
    wall_s = round(time.perf_counter() - t0, 3)

    report: dict[str, Any] = {
        "schema": CONCEPT_VALIDATOR_SCHEMA,
        "mode": "cpu_only_concept_validation",
        "t4_gpu_used_mib": 0,
        "cuda_active": False,
        "specialist_registry_count": len(JEPA_X_SPECIALIST_REGISTRY),
        "v1_sadl_vs_sigreg": v1,
        "v2_jepa_dna_2stage_freeze_ker_v0": v2,
        "v3_sgdm_vs_adamw_ema": v3,
        "v4_intact_guarded_cbf_reachy": v4,
    }
    report["receipt_sha256"] = compute_concept_validation_receipt_sha256(report)
    report["cpu_wall_seconds"] = wall_s
    return report
