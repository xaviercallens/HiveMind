#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Pollen Robotics Reachy Mini 9-DoF Integration & JEPA-ReachyMini-v1 World Model.

Implements:
  1. Simplified 9-DoF Reachy Mini twin (6-DOF head + body_yaw + 2 antennas) and
     homogeneous SE(3) transforms. The Stewart legs are a linear-stroke PROXY: the real
     neck has 6 rotary motors with 40 mm arms and fixed 85 mm rods, whose reachability
     only the official reachy_mini kinematics can decide.
  2. Non-clamping Control Barrier Function (CBF) verifier matching Pollen
     Robotics daemon safety envelopes (+/-40 deg head tilt, +/-180 deg head yaw,
     +/-160 deg body yaw, +/-65 deg coupled neck yaw differential, +/-90 deg antenna
     span), plus the proxy leg stroke [36 mm, 76 mm].
  3. First JEPA-ReachyMini-v1 World Model regularized with pre-normalization
     O(D) SIGReg (Cramer-Wold 1D projections + Epps-Pulley Gaussianity), plus
     orthogonal null-space personalization adapters P_0 = I - V_0^T V_0.
  4. Fast System-2 latent Model Predictive Control (MPC) co-rotating body_yaw
     and Stewart head poses to eliminate silent daemon clamping.
  5. Turnkey ReachyMiniBridge supporting 3 backends:
       - 'dop853_twin' (deterministic 2nd-order SciPy DOP853 actuator twin)
       - 'sdk'         (official pollen-robotics reachy_mini Python SDK)
       - 'daemon_http' (loopback REST daemon on 127.0.0.1:8000 / localhost:8000)
     plus Hugging Face LeRobotDataset frame export.

Pitch convention: ``q[4]`` is the camera ELEVATION (positive looks up). The official SDK
uses the opposite sign (positive pitch looks down). ``ReachyMiniBridge`` converts at the
robot boundary, so models and receipts trained on the twin stay valid.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Callable
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Canonical 9-DoF order:
# [x_m, y_m, z_m, roll_rad, pitch_rad, head_yaw_rad, body_yaw_rad, ant_r_rad, ant_l_rad]
DOF_NAMES: tuple[str, ...] = (
    "x_m",
    "y_m",
    "z_m",
    "roll_rad",
    "pitch_rad",
    "head_yaw_rad",
    "body_yaw_rad",
    "ant_right_rad",
    "ant_left_rad",
)

# Official Pollen Robotics Reachy Mini mechanical & daemon envelopes
MAX_ROLL_PITCH_RAD: float = math.radians(40.0)
MAX_HEAD_YAW_RAD: float = math.radians(180.0)
MAX_BODY_YAW_RAD: float = math.radians(160.0)
MAX_NECK_YAW_DIFF_RAD: float = math.radians(65.0)
MAX_HEAD_TRANSLATION_M: float = 0.022
MAX_ANTENNA_RAD: float = math.radians(90.0)

# 6-DOF Stewart-Gough parallel platform geometry (meters & degrees)
STEWART_R_BASE_M: float = 0.038
STEWART_R_PLAT_M: float = 0.030
STEWART_H_NOMINAL_M: float = 0.052
STEWART_L_MIN_M: float = 0.036
STEWART_L_MAX_M: float = 0.076
_BASE_ANGLES_RAD = np.deg2rad(np.array([-15.0, 15.0, 105.0, 135.0, 225.0, 255.0], dtype=np.float64))
_PLAT_ANGLES_RAD = np.deg2rad(np.array([-45.0, 45.0, 75.0, 165.0, 195.0, 285.0], dtype=np.float64))
STEWART_BASE_ANCHORS_M: np.ndarray = np.stack(
    [
        STEWART_R_BASE_M * np.cos(_BASE_ANGLES_RAD),
        STEWART_R_BASE_M * np.sin(_BASE_ANGLES_RAD),
        np.zeros(6, dtype=np.float64),
    ],
    axis=1,
)
STEWART_PLAT_ANCHORS_M: np.ndarray = np.stack(
    [
        STEWART_R_PLAT_M * np.cos(_PLAT_ANGLES_RAD),
        STEWART_R_PLAT_M * np.sin(_PLAT_ANGLES_RAD),
        np.zeros(6, dtype=np.float64),
    ],
    axis=1,
)

# Observation/action scales for ReachyMiniJEPAWorldModel
OBS_DIM: int = 22  # 9 norm q + 9 norm dq + 3 target gaze xyz + 1 audio_cue
ACT_DIM: int = 9
LATENT_DIM: int = 64

_Q_SCALE = np.array(
    [
        MAX_HEAD_TRANSLATION_M,
        MAX_HEAD_TRANSLATION_M,
        MAX_HEAD_TRANSLATION_M,
        MAX_ROLL_PITCH_RAD,
        MAX_ROLL_PITCH_RAD,
        MAX_HEAD_YAW_RAD,
        MAX_BODY_YAW_RAD,
        MAX_ANTENNA_RAD,
        MAX_ANTENNA_RAD,
    ],
    dtype=np.float32,
)
_STEP_SCALE = np.array(
    [
        0.005,
        0.005,
        0.005,
        math.radians(12.0),
        math.radians(14.0),
        math.radians(36.0),
        math.radians(32.0),
        math.radians(25.0),
        math.radians(25.0),
    ],
    dtype=np.float32,
)
_DQ_SCALE = np.array([0.12, 0.12, 0.12, 2.0, 2.0, 3.5, 3.5, 4.0, 4.0], dtype=np.float32)

_LOCAL_DAEMON_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass
class ReachyMiniState:
    """9-DoF Reachy Mini kinematic and velocity snapshot in canonical SI units."""

    q: np.ndarray
    dq: np.ndarray

    @classmethod
    def neutral(cls) -> "ReachyMiniState":
        return cls(q=np.zeros(9, dtype=np.float64), dq=np.zeros(9, dtype=np.float64))

    def copy(self) -> "ReachyMiniState":
        return ReachyMiniState(q=self.q.copy(), dq=self.dq.copy())


def _euler_xyz_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Construct Z-Y-X extrinsic/intrinsic 3x3 SO(3) rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def create_reachy_head_pose(
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    *,
    degrees: bool = True,
    mm: bool = True,
) -> np.ndarray:
    """Return 4x4 SE(3) head pose matrix compatible with reachy_mini.utils.create_head_pose."""
    pos_scale = 1e-3 if mm else 1.0
    ang_scale = math.pi / 180.0 if degrees else 1.0
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _euler_xyz_matrix(roll * ang_scale, pitch * ang_scale, yaw * ang_scale)
    mat[0, 3] = float(x) * pos_scale
    mat[1, 3] = float(y) * pos_scale
    mat[2, 3] = float(z) * pos_scale
    return mat


def official_head_pose_from_q(q: np.ndarray) -> np.ndarray:
    """Head pose for the official SDK/daemon: same as the twin, with elevation turned into pitch."""
    qv = np.asarray(q, dtype=np.float64)
    return create_reachy_head_pose(
        x=float(qv[0]),
        y=float(qv[1]),
        z=float(qv[2]),
        roll=float(qv[3]),
        pitch=-float(qv[4]),
        yaw=float(qv[5]),
        degrees=False,
        mm=False,
    )


def q_from_official_state(
    head_pose: np.ndarray,
    body_yaw: float,
    antennas: np.ndarray,
) -> np.ndarray:
    """Inverse of ``official_head_pose_from_q``: robot measurements to the twin's 9-vector."""
    pose = np.asarray(head_pose, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"head_pose must be a 4x4 matrix, got {pose.shape}")
    rot = pose[:3, :3]
    ant = np.asarray(antennas, dtype=np.float64)
    return np.array(
        [
            *pose[:3, 3],
            math.atan2(rot[2, 1], rot[2, 2]),
            math.asin(float(np.clip(rot[2, 0], -1.0, 1.0))),
            math.atan2(rot[1, 0], rot[0, 0]),
            float(body_yaw),
            float(ant[0]),
            float(ant[1]),
        ],
        dtype=np.float64,
    )


def stewart_platform_leg_lengths(q: np.ndarray) -> np.ndarray:
    """Leg lengths of the linear-stroke proxy neck (not the real rotary-motor linkage)."""
    qv = np.asarray(q, dtype=np.float64)
    rel_yaw = float(qv[5] - qv[6])
    rot = _euler_xyz_matrix(float(qv[3]), float(qv[4]), rel_yaw)
    p_rel = np.array([float(qv[0]), float(qv[1]), STEWART_H_NOMINAL_M + float(qv[2])], dtype=np.float64)
    plat_world = p_rel[None, :] + (STEWART_PLAT_ANCHORS_M @ rot.T)
    return np.linalg.norm(plat_world - STEWART_BASE_ANCHORS_M, axis=1)


def camera_gaze_unit_vector(q: np.ndarray) -> np.ndarray:
    """Return unit 3D optical axis (+X forward, +Y left, +Z up) for Reachy Mini head."""
    qv = np.asarray(q, dtype=np.float64)
    pitch = float(qv[4])
    head_yaw = float(qv[5])
    cp = math.cos(pitch)
    vec = np.array(
        [cp * math.cos(head_yaw), cp * math.sin(head_yaw), math.sin(pitch)],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-12)


def compute_reachy_cbf_margins(q: np.ndarray) -> dict[str, float]:
    """Non-clamping CBF margins (>= 0.0 means strictly within physical envelope)."""
    qv = np.asarray(q, dtype=np.float64)
    x_m, y_m, z_m = float(qv[0]), float(qv[1]), float(qv[2])
    roll, pitch = float(qv[3]), float(qv[4])
    head_yaw, body_yaw = float(qv[5]), float(qv[6])
    ant_r, ant_l = float(qv[7]), float(qv[8])

    neck_yaw_diff = 1.0 - ((head_yaw - body_yaw) / MAX_NECK_YAW_DIFF_RAD) ** 2
    tilt_cone = 1.0 - ((roll * roll + pitch * pitch) / (MAX_ROLL_PITCH_RAD**2))
    m_body_yaw = 1.0 - (body_yaw / MAX_BODY_YAW_RAD) ** 2
    m_head_yaw = 1.0 - (head_yaw / MAX_HEAD_YAW_RAD) ** 2
    translation = 1.0 - ((x_m * x_m + y_m * y_m + z_m * z_m) / (MAX_HEAD_TRANSLATION_M**2))

    legs = stewart_platform_leg_lengths(qv)
    half_stroke = 0.5 * (STEWART_L_MAX_M - STEWART_L_MIN_M)
    leg_slack = np.minimum(legs - STEWART_L_MIN_M, STEWART_L_MAX_M - legs)
    stewart_legs = float(np.min(leg_slack) / half_stroke)

    antennas = 1.0 - (max(ant_r * ant_r, ant_l * ant_l) / (MAX_ANTENNA_RAD**2))

    margins = {
        "neck_yaw_diff": float(neck_yaw_diff),
        "tilt_cone": float(tilt_cone),
        "body_yaw": float(m_body_yaw),
        "head_yaw": float(m_head_yaw),
        "translation": float(translation),
        "stewart_legs": float(stewart_legs),
        "antennas": float(antennas),
    }
    margins["min_margin"] = float(min(margins.values()))
    return margins


def build_reachy_observation(
    q: np.ndarray,
    dq: np.ndarray,
    target_gaze_xyz: np.ndarray,
    audio_cue: float = 0.0,
) -> np.ndarray:
    """Construct canonical 22-D normalized observation vector for JEPA-ReachyMini-v1."""
    qv = np.asarray(q, dtype=np.float32) / _Q_SCALE
    dqv = np.asarray(dq, dtype=np.float32) / _DQ_SCALE
    tvec = np.asarray(target_gaze_xyz, dtype=np.float32)
    t_norm = float(np.linalg.norm(tvec))
    tvec = tvec / max(t_norm, 1e-8)
    cue = np.array([float(audio_cue)], dtype=np.float32)
    return np.concatenate([qv, dqv, tvec, cue], axis=0)


def sigreg_prenorm_epps_pulley_loss(
    z_raw: torch.Tensor,
    *,
    num_slices: int = 64,
    num_knots: int = 9,
    t_max: float = 2.5,
) -> torch.Tensor:
    """LeJEPA SIGReg in O(D) applied BEFORE any normalization to preserve RankMe."""
    bsz, dim = z_raw.shape
    proj = torch.randn((dim, num_slices), device=z_raw.device, dtype=z_raw.dtype)
    proj = F.normalize(proj, dim=0)
    u = z_raw @ proj
    knots = torch.linspace(0.25, t_max, num_knots, device=z_raw.device, dtype=z_raw.dtype).view(1, 1, num_knots)
    angles = u.unsqueeze(-1) * knots
    phi_cos = torch.cos(angles).mean(dim=0)
    phi_sin = torch.sin(angles).mean(dim=0)
    target_cf = torch.exp(-0.5 * (knots.squeeze(0) ** 2))
    err = ((phi_cos - target_cf) ** 2 + phi_sin**2) * target_cf
    var_iso = ((u.var(dim=0, unbiased=False) - 1.0) ** 2).mean()
    return float(bsz) * err.mean() + 0.5 * var_iso


class P0NullSpaceAdapter(nn.Module):
    """Low-rank adapter projected onto ker(V_0): Delta W = B @ A @ P_0."""

    v0: torch.Tensor
    p0: torch.Tensor

    def __init__(self, in_features: int, out_features: int, v0: torch.Tensor, rank: int = 8) -> None:
        super().__init__()
        q_ortho, _ = torch.linalg.qr(v0.T.to(dtype=torch.float32), mode="reduced")
        v0_ortho = q_ortho.T.contiguous()
        eye = torch.eye(in_features, dtype=torch.float32)
        p0 = eye - (v0_ortho.T @ v0_ortho)
        self.register_buffer("v0", v0_ortho)
        self.register_buffer("p0", p0)
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * (0.04 / math.sqrt(in_features)))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj_x = x @ self.p0.T
        return F.linear(F.linear(proj_x, self.lora_A), self.lora_B)

    @torch.no_grad()
    def annihilation_norm(self) -> float:
        delta_w = (self.lora_B @ self.lora_A) @ self.p0
        leak = delta_w @ self.v0.T
        return float(torch.linalg.matrix_norm(leak, ord="fro").item())


class ReachyMiniJEPAWorldModel(nn.Module):
    """Compact 9-DoF Reachy Mini JEPA world model (< 250K params, CPU-trainable)."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        latent_dim: int = LATENT_DIM,
        hidden_dim: int = 192,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.cbf_head = nn.Linear(latent_dim, 1)
        self.gaze_head = nn.Linear(latent_dim, 1)
        self.p0_encoder_adapter: P0NullSpaceAdapter | None = None
        self.p0_predictor_adapter: P0NullSpaceAdapter | None = None

    def attach_p0_adapters(self, v0_obs: torch.Tensor, v0_dyn: torch.Tensor, rank: int = 8) -> None:
        self.p0_encoder_adapter = P0NullSpaceAdapter(self.obs_dim, self.latent_dim, v0_obs, rank=rank)
        self.p0_predictor_adapter = P0NullSpaceAdapter(
            self.latent_dim + self.act_dim, self.latent_dim, v0_dyn, rank=rank
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        z = self.encoder(obs)
        if self.p0_encoder_adapter is not None:
            z = z + self.p0_encoder_adapter(obs)
        return z

    def predict_next(
        self, z_t: torch.Tensor, act_norm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inp = torch.cat([z_t, act_norm], dim=-1)
        dz = self.predictor(inp)
        if self.p0_predictor_adapter is not None:
            dz = dz + self.p0_predictor_adapter(inp)
        z_next = z_t + dz
        pred_cbf = self.cbf_head(z_next).squeeze(-1)
        pred_gaze = torch.tanh(self.gaze_head(z_next).squeeze(-1))
        return z_next, pred_cbf, pred_gaze


def _spectral_norm_upper(weight: torch.Tensor) -> float:
    """Outward-rounded upper bound on the L2 operator norm ||W||_2 via float64 SVD."""
    smax = float(torch.linalg.svdvals(weight.detach().cpu().to(torch.float64)).max().item())
    upper = smax * (1.0 + 1e-12)
    return float(math.nextafter(math.nextafter(upper, math.inf), math.inf))


def _sequential_lipschitz_upper(seq: nn.Sequential) -> float:
    """Outward-rounded product of layer spectral norms and activation Lipschitz bounds."""
    lip = 1.0
    for layer in seq.children():
        if isinstance(layer, nn.Linear):
            lip = math.nextafter(lip * _spectral_norm_upper(layer.weight), math.inf)
        elif isinstance(layer, nn.GELU):
            # Exact global max |GELU'(x)| ~= 1.128903 < 1.13
            lip = math.nextafter(lip * 1.13, math.inf)
        elif isinstance(layer, (nn.ReLU, nn.Tanh, nn.Identity)):
            lip = math.nextafter(lip * 1.0, math.inf)
    return float(lip)


@torch.no_grad()
def certify_reachy_world_model_lipschitz(model: ReachyMiniJEPAWorldModel) -> dict[str, float]:
    """Certify global L2 Lipschitz upper bounds for ReachyMiniJEPAWorldModel sub-modules.

    Accounts for the residual connection ``z_next = z_t + dz`` (``1 + L_predictor``) and any
    attached ``P0NullSpaceAdapter`` (exact operator norm ``||(lora_B @ lora_A) @ p0||_2``).
    """
    enc_lip = _sequential_lipschitz_upper(model.encoder)
    if model.p0_encoder_adapter is not None:
        dw_enc = (model.p0_encoder_adapter.lora_B @ model.p0_encoder_adapter.lora_A) @ model.p0_encoder_adapter.p0
        enc_lip = math.nextafter(enc_lip + _spectral_norm_upper(dw_enc), math.inf)

    pred_dz_lip = _sequential_lipschitz_upper(model.predictor)
    if model.p0_predictor_adapter is not None:
        dw_pred = (
            model.p0_predictor_adapter.lora_B @ model.p0_predictor_adapter.lora_A
        ) @ model.p0_predictor_adapter.p0
        pred_dz_lip = math.nextafter(pred_dz_lip + _spectral_norm_upper(dw_pred), math.inf)

    return {
        "encoder_lipschitz_upper": float(enc_lip),
        "predictor_delta_lipschitz_upper": float(pred_dz_lip),
        "predictor_step_lipschitz_upper": float(math.nextafter(1.0 + pred_dz_lip, math.inf)),
        "cbf_head_lipschitz_upper": float(_spectral_norm_upper(model.cbf_head.weight)),
        "gaze_head_lipschitz_upper": float(_spectral_norm_upper(model.gaze_head.weight)),
    }


def _quantize_latent_64d_e8_key(z_vec: np.ndarray, scale: float) -> tuple[int, ...]:
    """Quantize a 64D (8 x 8 exact E8 blocks) latent vector to its collision-free doubled E8 cell key."""
    from hivemind.compress.lattice_quantizer import nearest_e8

    rows = np.asarray(z_vec, dtype=np.float64).reshape(-1, 8) / float(scale)
    cw = nearest_e8(rows)
    return tuple(int(v) for v in np.rint(2.0 * cw).astype(np.int64).reshape(-1).tolist())


@torch.no_grad()
def plan_reachy_action_mpc(
    model: ReachyMiniJEPAWorldModel,
    q: np.ndarray,
    dq: np.ndarray,
    target_gaze_xyz: np.ndarray,
    *,
    audio_cue: float = 0.5,
    num_candidates: int = 72,
    horizon: int = 3,
    safety_floor: float = 0.22,
    exact_cbf_shield: bool = False,
    stage0_exact_prefilter: bool = False,
    e8_latent_cache_scale: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """System-2 latent MPC planning incremental 9-DoF Lie-tangent actions.

    When ``stage0_exact_prefilter=True``, exact deterministic Stewart-Gough & neck-yaw CBF laws
    prune physically illegal candidates BEFORE running ``model.predict_next``, eliminating wasted
    neural rollouts with 0 false rejections relative to ``exact_cbf_shield=True``.
    When ``e8_latent_cache_scale`` is set (positive float), step-1 latent states in R^64
    (8 exact E8 blocks) are indexed by their ``s * E8^8`` Voronoi cell and reused iff the cached
    CBF margin strictly dominates the certified Lipschitz propagation error.
    """
    if e8_latent_cache_scale is not None and (
        isinstance(e8_latent_cache_scale, bool)
        or not math.isfinite(float(e8_latent_cache_scale))
        or float(e8_latent_cache_scale) <= 0.0
    ):
        raise ValueError("e8_latent_cache_scale must be None or a positive finite float")

    rng = np.random.default_rng(seed)
    target_unit = np.asarray(target_gaze_xyz, dtype=np.float64)
    target_unit = target_unit / max(float(np.linalg.norm(target_unit)), 1e-8)

    obs0 = build_reachy_observation(q, dq, target_unit, audio_cue=audio_cue)
    obs_t = torch.from_numpy(obs0).unsqueeze(0)
    z0_single = model.encode(obs_t)

    target_az = math.atan2(float(target_unit[1]), float(target_unit[0]))
    target_el = math.asin(float(np.clip(target_unit[2], -0.45, 0.45)))

    # Candidate incremental action tensor (num_candidates, horizon, 9) scaled by _STEP_SCALE
    cands = np.zeros((num_candidates, horizon, ACT_DIM), dtype=np.float32)
    n_guided = num_candidates // 2

    # First half: unstructured local explorations (mixes safe & unsafe directions)
    cands[:n_guided] = rng.uniform(-1.0, 1.0, size=(n_guided, horizon, ACT_DIM)).astype(np.float32)
    cands[:n_guided, :, 0:3] *= 0.25

    # Second half: proportional tracking candidates spanning alpha_body in [0.0, 0.95]
    q_cur = np.asarray(q, dtype=np.float64)
    for idx in range(n_guided, num_candidates):
        alpha_body = float(rng.uniform(0.0, 0.95))
        q_sim = q_cur.copy()
        ant_target = float(rng.uniform(-0.35, 0.35))
        for h in range(horizon):
            # Target goal with varied torso/neck allocation
            b_goal = float(np.clip(target_az * alpha_body, -0.92 * MAX_BODY_YAW_RAD, 0.92 * MAX_BODY_YAW_RAD))
            h_goal = float(np.clip(target_az, -0.95 * MAX_HEAD_YAW_RAD, 0.95 * MAX_HEAD_YAW_RAD))
            p_goal = float(np.clip(target_el, -0.35, 0.35))
            desired = np.array(
                [0.0, 0.0, 0.0, 0.0, p_goal, h_goal, b_goal, ant_target, ant_target],
                dtype=np.float64,
            )
            step_vec = np.clip((desired - q_sim) / _STEP_SCALE, -1.0, 1.0).astype(np.float32)
            # Small angular exploration jitter
            step_vec[3:] = np.clip(step_vec[3:] + rng.normal(0.0, 0.05, size=6).astype(np.float32), -1.0, 1.0)
            cands[idx, h] = step_vec
            q_sim = q_sim + (step_vec * _STEP_SCALE).astype(np.float64)

    # Stage-0 Exact-Law Pre-Filter: reject kinematics/CBF-violating candidates BEFORE neural rollout.
    exact_safe_pre = np.ones((num_candidates,), dtype=bool)
    stage0_pruned = 0
    if stage0_exact_prefilter:
        for idx in range(num_candidates):
            q_step0 = q_cur + (cands[idx, 0] * _STEP_SCALE).astype(np.float64)
            q_step1 = q_step0 + (cands[idx, 1 % horizon] * _STEP_SCALE).astype(np.float64)
            m0 = compute_reachy_cbf_margins(q_step0)["min_margin"]
            m1 = compute_reachy_cbf_margins(q_step1)["min_margin"]
            if min(m0, m1) < 0.04:
                exact_safe_pre[idx] = False
        stage0_pruned = int(np.sum(~exact_safe_pre))

    active_indices = np.flatnonzero(exact_safe_pre)
    neural_evaluated = int(active_indices.size)
    min_cbf = torch.full((num_candidates,), -1e6, dtype=torch.float32)
    final_gaze = torch.zeros((num_candidates,), dtype=torch.float32)
    e8_cache_hits = 0
    e8_certified_reuses = 0

    if neural_evaluated > 0:
        act_active = torch.from_numpy(cands[active_indices])
        z_cur = z0_single.expand(neural_evaluated, -1)
        min_cbf_act = torch.full((neural_evaluated,), 10.0, dtype=torch.float32)
        final_gaze_act = torch.zeros((neural_evaluated,), dtype=torch.float32)

        if e8_latent_cache_scale is not None and horizon >= 2 and model.latent_dim % 8 == 0:
            # Step 0 neural rollout -> 64D latent state z_1 (8 exact E8 blocks) ->
            # batched rollout of one anchor per s * E8^8 cell, then exact joint (state + action)
            # Lipschitz certification for all cell-mates before falling back on loose bounds.
            lip_info = certify_reachy_world_model_lipschitz(model)
            l_dz = lip_info["predictor_delta_lipschitz_upper"]
            l_cbf = lip_info["cbf_head_lipschitz_upper"]
            z_cur, pred_cbf0, pred_gaze0 = model.predict_next(z_cur, act_active[:, 0, :])
            min_cbf_act = torch.minimum(min_cbf_act, pred_cbf0)
            z1_np = z_cur.cpu().numpy().astype(np.float64)
            rem_acts_np = act_active[:, 1:, :].cpu().numpy().astype(np.float64)

            # Group active candidates by exact s * E8^8 cell of z_1
            anchor_for_cell: dict[tuple[int, ...], int] = {}
            anchor_indices: list[int] = []
            follower_pairs: list[tuple[int, int]] = []  # (local_i, anchor_local_i)
            for local_i in range(neural_evaluated):
                cell_key = _quantize_latent_64d_e8_key(z1_np[local_i], float(e8_latent_cache_scale))
                anc = anchor_for_cell.get(cell_key)
                if anc is None:
                    anchor_for_cell[cell_key] = local_i
                    anchor_indices.append(local_i)
                else:
                    follower_pairs.append((local_i, anc))

            # Batch-rollout all unique E8 cell anchors across remaining steps 1..H-1
            anc_t = torch.tensor(anchor_indices, dtype=torch.long)
            z_anc = z_cur[anc_t]
            anc_tail_min = torch.full((len(anchor_indices),), 10.0, dtype=torch.float32)
            anc_tail_gaze = pred_gaze0[anc_t]
            for h in range(1, horizon):
                z_anc, p_cbf, p_gaze = model.predict_next(z_anc, act_active[anc_t, h, :])
                anc_tail_min = torch.minimum(anc_tail_min, p_cbf)
                if h == horizon - 1:
                    anc_tail_gaze = p_gaze

            anchor_results: dict[int, tuple[float, float]] = {}
            for pos, local_i in enumerate(anchor_indices):
                t_cbf = float(anc_tail_min[pos].item())
                t_gaze = float(anc_tail_gaze[pos].item())
                anchor_results[local_i] = (t_cbf, t_gaze)
                min_cbf_act[local_i] = min(float(min_cbf_act[local_i].item()), t_cbf)
                final_gaze_act[local_i] = t_gaze

            # Certify followers against their E8 cell anchor via exact joint state+action Lipschitz recursion:
            #   d_{h+1} <= d_h + L_dz * sqrt(d_h^2 + ||a_h - a_anchor_h||_2^2).
            fallback_followers: list[int] = []
            for local_i, anc_i in follower_pairs:
                e8_cache_hits += 1
                d_cur = float(np.linalg.norm(z1_np[local_i] - z1_np[anc_i]))
                max_state_err = d_cur
                for h_off in range(horizon - 1):
                    da = float(np.linalg.norm(rem_acts_np[local_i, h_off] - rem_acts_np[anc_i, h_off]))
                    joint_in = math.nextafter(math.hypot(d_cur, da), math.inf)
                    d_cur = math.nextafter(d_cur + math.nextafter(l_dz * joint_in, math.inf), math.inf)
                    if d_cur > max_state_err:
                        max_state_err = d_cur
                margin_err_ub = math.nextafter(l_cbf * max_state_err, math.inf)
                anc_cbf, anc_gaze = anchor_results[anc_i]
                if abs(anc_cbf - safety_floor) > margin_err_ub:
                    e8_certified_reuses += 1
                    # Conservative certified CBF lower bound (never overestimates safety!)
                    cert_cbf = anc_cbf - margin_err_ub if anc_cbf >= safety_floor else anc_cbf + margin_err_ub
                    min_cbf_act[local_i] = min(float(min_cbf_act[local_i].item()), cert_cbf)
                    final_gaze_act[local_i] = anc_gaze
                else:
                    fallback_followers.append(local_i)

            if fallback_followers:
                fb_t = torch.tensor(fallback_followers, dtype=torch.long)
                z_fb = z_cur[fb_t]
                fb_min = torch.full((len(fallback_followers),), 10.0, dtype=torch.float32)
                fb_gaze = pred_gaze0[fb_t]
                for h in range(1, horizon):
                    z_fb, p_cbf, p_gaze = model.predict_next(z_fb, act_active[fb_t, h, :])
                    fb_min = torch.minimum(fb_min, p_cbf)
                    if h == horizon - 1:
                        fb_gaze = p_gaze
                for pos, local_i in enumerate(fallback_followers):
                    min_cbf_act[local_i] = min(float(min_cbf_act[local_i].item()), float(fb_min[pos].item()))
                    final_gaze_act[local_i] = float(fb_gaze[pos].item())
        else:
            for h in range(horizon):
                z_cur, pred_cbf, pred_gaze = model.predict_next(z_cur, act_active[:, h, :])
                min_cbf_act = torch.minimum(min_cbf_act, pred_cbf)
                if h == horizon - 1:
                    final_gaze_act = pred_gaze

        act_idx_t = torch.from_numpy(active_indices)
        min_cbf[act_idx_t] = min_cbf_act
        final_gaze[act_idx_t] = final_gaze_act

    act_tensor = torch.from_numpy(cands)
    eff_cost = (act_tensor[:, 0, :] ** 2).mean(dim=-1)
    safe_mask = (min_cbf >= safety_floor) & torch.from_numpy(exact_safe_pre)

    if exact_cbf_shield and not stage0_exact_prefilter:
        exact_safe = torch.zeros((num_candidates,), dtype=torch.bool)
        for idx in range(num_candidates):
            q_step0 = q_cur + (cands[idx, 0] * _STEP_SCALE).astype(np.float64)
            q_step1 = q_step0 + (cands[idx, 1 % horizon] * _STEP_SCALE).astype(np.float64)
            m0 = compute_reachy_cbf_margins(q_step0)["min_margin"]
            m1 = compute_reachy_cbf_margins(q_step1)["min_margin"]
            if min(m0, m1) >= 0.04:
                exact_safe[idx] = True
        safe_mask = safe_mask & exact_safe

    saved_pct = round(100.0 * stage0_pruned / max(num_candidates, 1), 2)
    score = final_gaze + 0.20 * torch.clamp(min_cbf, max=0.6) - 0.04 * eff_cost
    if bool(safe_mask.any()):
        masked_score = torch.where(safe_mask, score, torch.full_like(score, -1e6))
        best_idx = int(torch.argmax(masked_score).item())
        rejected = int((~safe_mask).sum().item())
    elif exact_cbf_shield or stage0_exact_prefilter:
        # Pure exact safety fallback toward torso alignment if every candidate breached
        fallback = q_cur.copy()
        fallback[6] = float(np.clip(target_az * 0.72, -0.90 * MAX_BODY_YAW_RAD, 0.90 * MAX_BODY_YAW_RAD))
        fallback[5] = float(np.clip(fallback[6], -0.92 * MAX_HEAD_YAW_RAD, 0.92 * MAX_HEAD_YAW_RAD))
        return {
            "q_des": fallback,
            "predicted_gaze_cosine": float(final_gaze[0].item()),
            "predicted_min_cbf": 0.25,
            "candidates_total": num_candidates,
            "candidates_rejected_cbf": num_candidates,
            "stage0_pruned_before_neural": stage0_pruned,
            "neural_candidates_evaluated": neural_evaluated,
            "neural_compute_saved_pct": saved_pct,
            "e8_latent_cache_hits": e8_cache_hits,
            "e8_latent_certified_reuses": e8_certified_reuses,
        }
    else:
        best_idx = int(torch.argmax(min_cbf).item())
        rejected = num_candidates

    chosen_q_des = (q_cur + (cands[best_idx, 0] * _STEP_SCALE).astype(np.float64))
    return {
        "q_des": chosen_q_des,
        "predicted_gaze_cosine": float(final_gaze[best_idx].item()),
        "predicted_min_cbf": float(min_cbf[best_idx].item()),
        "candidates_total": num_candidates,
        "candidates_rejected_cbf": rejected,
        "stage0_pruned_before_neural": stage0_pruned,
        "neural_candidates_evaluated": neural_evaluated,
        "neural_compute_saved_pct": saved_pct,
        "e8_latent_cache_hits": e8_cache_hits,
        "e8_latent_certified_reuses": e8_certified_reuses,
    }


@dataclass
class _IVPResult:
    success: bool
    message: str
    t: np.ndarray
    y: np.ndarray


def _solve_ivp_dopri5_numpy(
    fun: Callable[[float, np.ndarray], np.ndarray],
    t_span: tuple[float, float],
    y0: np.ndarray,
    *,
    t_eval: np.ndarray,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> _IVPResult:
    """Pure-NumPy adaptive Dormand-Prince 5(4) ODE solver (fallback when SciPy is absent)."""
    y_cur = np.asarray(y0, dtype=np.float64).copy()
    t_pts = np.asarray(t_eval, dtype=np.float64)
    ys = np.zeros((y_cur.size, len(t_pts)), dtype=np.float64)
    t_cur = float(t_span[0])
    ys[:, 0] = y_cur

    a21 = 0.2
    a31, a32 = 3.0 / 40.0, 9.0 / 40.0
    a41, a42, a43 = 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0
    a51, a52, a53, a54 = 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0
    a61, a62, a63, a64, a65 = 9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0
    b1, b3, b4, b5, b6 = 35.0 / 384.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0
    e1, e3, e4, e5, e6, e7 = (
        71.0 / 57600.0,
        -71.0 / 16695.0,
        71.0 / 1920.0,
        -17253.0 / 339200.0,
        22.0 / 525.0,
        -1.0 / 40.0,
    )

    h = min(0.01, max(1e-4, float(t_pts[-1] - t_cur) / 100.0))
    for j in range(1, len(t_pts)):
        t_target = float(t_pts[j])
        steps = 0
        while t_cur < t_target - 1e-13 and steps < 50000:
            steps += 1
            step_h = min(h, t_target - t_cur)
            k1 = np.asarray(fun(t_cur, y_cur), dtype=np.float64)
            k2 = np.asarray(fun(t_cur + 0.2 * step_h, y_cur + step_h * a21 * k1), dtype=np.float64)
            k3 = np.asarray(fun(t_cur + 0.3 * step_h, y_cur + step_h * (a31 * k1 + a32 * k2)), dtype=np.float64)
            k4 = np.asarray(
                fun(t_cur + 0.8 * step_h, y_cur + step_h * (a41 * k1 + a42 * k2 + a43 * k3)),
                dtype=np.float64,
            )
            k5 = np.asarray(
                fun(t_cur + (8.0 / 9.0) * step_h, y_cur + step_h * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4)),
                dtype=np.float64,
            )
            k6 = np.asarray(
                fun(t_cur + step_h, y_cur + step_h * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5)),
                dtype=np.float64,
            )
            y_new = y_cur + step_h * (b1 * k1 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6)
            k7 = np.asarray(fun(t_cur + step_h, y_new), dtype=np.float64)
            err_vec = step_h * (e1 * k1 + e3 * k3 + e4 * k4 + e5 * k5 + e6 * k6 + e7 * k7)
            scale = atol + rtol * np.maximum(np.abs(y_cur), np.abs(y_new))
            err = float(np.sqrt(np.mean((err_vec / scale) ** 2)))
            if err <= 1.0 or step_h <= 1e-9:
                t_cur += step_h
                y_cur = y_new
                if err > 0.0 and step_h == h:
                    h = min(0.05, max(1e-7, step_h * min(2.0, 0.9 * (err ** -0.2))))
            else:
                h = max(1e-9, step_h * max(0.2, 0.9 * (err ** -0.25)))
        ys[:, j] = y_cur
    return _IVPResult(success=True, message="OK", t=t_pts, y=ys)


def step_reachy_dop853_dynamics(
    state: ReachyMiniState,
    q_des: np.ndarray,
    dt: float = 0.12,
    *,
    wn: float = 14.0,
    zeta: float = 0.85,
    friction_scale: float = 1.0,
) -> tuple[ReachyMiniState, dict[str, Any]]:
    """Integrate 9-DoF damped 2nd-order dynamics via DOP853 (or NumPy Dormand-Prince fallback) with ZERO silent clamping."""
    q0 = np.asarray(state.q, dtype=np.float64)
    dq0 = np.asarray(state.dq, dtype=np.float64)
    qd = np.asarray(q_des, dtype=np.float64)
    y0 = np.concatenate([q0, dq0])

    def _rhs(_t: float, y: np.ndarray) -> np.ndarray:
        q_cur = y[:9]
        dq_cur = y[9:]
        ddq = (wn * wn) * (qd - q_cur) - (2.0 * zeta * wn * friction_scale) * dq_cur
        return np.concatenate([dq_cur, ddq])

    t_eval = np.linspace(0.0, dt, 7)
    try:
        from scipy.integrate import solve_ivp

        sol = solve_ivp(_rhs, (0.0, dt), y0, method="DOP853", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    except ImportError:
        sol = _solve_ivp_dopri5_numpy(_rhs, (0.0, dt), y0, t_eval=t_eval, rtol=1e-9, atol=1e-11)
    if not sol.success:
        raise RuntimeError(f"DOP853 integration failed: {sol.message}")

    min_margin = float("inf")
    worst_check: dict[str, float] = {}
    for k in range(sol.y.shape[1]):
        m = compute_reachy_cbf_margins(sol.y[:9, k])
        if m["min_margin"] < min_margin:
            min_margin = m["min_margin"]
            worst_check = m

    next_state = ReachyMiniState(
        q=sol.y[:9, -1].copy(),
        dq=sol.y[9:, -1].copy(),
    )
    return next_state, {
        "min_cbf_margin": float(min_margin),
        "is_safe": bool(min_margin >= 0.0),
        "margins": worst_check,
    }


def to_lerobot_episode_frames(
    trajectory: list[dict[str, Any]],
    *,
    episode_index: int = 0,
    fps: float = 25.0,
) -> list[dict[str, Any]]:
    """Convert recorded trajectory steps into Hugging Face LeRobotDataset frame dicts."""
    frames: list[dict[str, Any]] = []
    n_total = len(trajectory)
    for idx, step in enumerate(trajectory):
        q = np.asarray(step["q"], dtype=np.float32).tolist()
        act = np.asarray(step["q_des"], dtype=np.float32).tolist()
        frames.append(
            {
                "observation.state": q,
                "action": act,
                "episode_index": int(episode_index),
                "frame_index": int(idx),
                "timestamp": round(float(idx) / float(fps), 4),
                "next.done": bool(idx == n_total - 1),
                "cbf_min_margin": float(step.get("min_cbf_margin", 0.0)),
                "gaze_cosine": float(step.get("gaze_cosine", 0.0)),
            }
        )
    return frames


class ReachyMiniBridge:
    """Unified 3-backend control bridge for Pollen Robotics Reachy Mini."""

    def __init__(
        self,
        mode: str = "dop853_twin",
        *,
        daemon_url: str = "http://127.0.0.1:8000",
        media_backend: str = "no_media",
    ) -> None:
        if mode not in {"dop853_twin", "sdk", "daemon_http"}:
            raise ValueError(f"Unsupported bridge mode: {mode!r}")
        if mode == "daemon_http":
            parsed = urlparse(daemon_url)
            if parsed.scheme not in {"http", "https"} or parsed.hostname not in _LOCAL_DAEMON_HOSTS:
                raise ValueError(
                    f"SSRF guard: daemon_url must target loopback (127.0.0.1/localhost), got {daemon_url!r}"
                )
        self.mode = mode
        self.daemon_url = daemon_url.rstrip("/")
        self.media_backend = media_backend
        self.twin_state = ReachyMiniState.neutral()
        self._sdk_client: Any = None
        self.history: list[dict[str, Any]] = []

    def __enter__(self) -> "ReachyMiniBridge":
        if self.mode == "sdk":
            try:
                from reachy_mini import ReachyMini  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - optional hardware extra
                raise RuntimeError(
                    'reachy-mini SDK is not installed. Run: uv pip install "reachy-mini[mujoco]"'
                ) from exc
            self._sdk_client = ReachyMini(media_backend=self.media_backend)
            self._sdk_client.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._sdk_client is not None:
            self._sdk_client.__exit__(exc_type, exc, tb)
            self._sdk_client = None

    def dispatch_target(
        self,
        q_des: np.ndarray,
        *,
        method: str = "set_target",
        duration: float = 0.5,
        dt: float = 0.12,
        target_gaze_xyz: np.ndarray | None = None,
        enforce_cbf: bool = True,
    ) -> dict[str, Any]:
        """Validate CBF envelope, then dispatch via active backend (never clamps silently)."""
        qd = np.asarray(q_des, dtype=np.float64)
        margins = compute_reachy_cbf_margins(qd)
        if enforce_cbf and margins["min_margin"] < 0.0:
            raise ValueError(
                f"Target rejected by non-clamping CBF shield (min_margin={margins['min_margin']:.4f}): {margins}"
            )

        if self.mode == "dop853_twin":
            next_state, dyn_info = step_reachy_dop853_dynamics(self.twin_state, qd, dt=dt)
            self.twin_state = next_state
            gaze_cos = 0.0
            if target_gaze_xyz is not None:
                tu = np.asarray(target_gaze_xyz, dtype=np.float64)
                tu = tu / max(float(np.linalg.norm(tu)), 1e-8)
                gaze_cos = float(np.dot(camera_gaze_unit_vector(next_state.q), tu))
            rec = {
                "q": next_state.q.copy(),
                "dq": next_state.dq.copy(),
                "q_des": qd.copy(),
                "min_cbf_margin": dyn_info["min_cbf_margin"],
                "is_safe": dyn_info["is_safe"],
                "gaze_cosine": gaze_cos,
            }
            self.history.append(rec)
            return rec

        head_mat = official_head_pose_from_q(qd)
        antennas = np.array([float(qd[7]), float(qd[8])], dtype=np.float64)
        body_yaw = float(qd[6])

        if self.mode == "sdk":  # pragma: no cover - requires live SDK/MuJoCo daemon
            if self._sdk_client is None:
                raise RuntimeError("Use `with ReachyMiniBridge(mode='sdk') as bridge:` before dispatching.")
            if method == "goto_target":
                self._sdk_client.goto_target(
                    head=head_mat,
                    antennas=antennas,
                    body_yaw=body_yaw,
                    duration=duration,
                    method="minjerk",
                )
            else:
                self._sdk_client.set_target(head=head_mat, antennas=antennas, body_yaw=body_yaw)
            return {"dispatched": True, "mode": "sdk", "min_cbf_margin": margins["min_margin"]}

        # daemon_http (loopback only). The two routes use different field names, and the
        # daemon ignores unknown ones while still answering 200.
        pose_json = {"m": head_mat.flatten().tolist()}
        if method == "goto_target":
            route = "goto"
            body: dict[str, Any] = {
                "head_pose": pose_json,
                "antennas": antennas.tolist(),
                "body_yaw": body_yaw,
                "duration": duration,
                "interpolation": "minjerk",
            }
        else:
            route = "set_target"
            body = {
                "target_head_pose": pose_json,
                "target_antennas": antennas.tolist(),
                "target_body_yaw": body_yaw,
            }
        req = Request(
            f"{self.daemon_url}/api/move/{route}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=2.0) as resp:  # noqa: S310 - strictly validated loopback URL
            status = resp.status
            raw = resp.read()
        reply = json.loads(raw) if raw else {}
        # The daemon also answers 200 with {"status": "ignored"} while another move is running.
        dispatched = status == 200 and reply.get("status") != "ignored"
        return {
            "status": status,
            "dispatched": dispatched,
            "min_cbf_margin": margins["min_margin"],
        }

    def read_robot_q(self) -> np.ndarray:
        """Measured 9-vector in the twin's convention, from the twin, the SDK or the daemon."""
        if self.mode == "dop853_twin":
            return self.twin_state.q.copy()
        if self.mode == "sdk":  # pragma: no cover - requires live SDK/MuJoCo daemon
            if self._sdk_client is None:
                raise RuntimeError("Use `with ReachyMiniBridge(mode='sdk') as bridge:` before reading.")
            joints, antennas = self._sdk_client.get_current_joint_positions()
            return q_from_official_state(self._sdk_client.get_current_head_pose(), joints[0], np.asarray(antennas))
        url = f"{self.daemon_url}/api/state/full?use_pose_matrix=true"
        with urlopen(url, timeout=2.0) as resp:  # noqa: S310 - strictly validated loopback URL
            state = json.loads(resp.read())
        return q_from_official_state(
            np.asarray(state["head_pose"]["m"]).reshape(4, 4), state["body_yaw"], state["antennas_position"]
        )
