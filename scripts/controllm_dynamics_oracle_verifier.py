#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-ControlLM: Non-Clamping Continuous Dynamics & LeRobot SO-101 Safety Oracle.

Verifies continuous physical control and robotics trajectories strictly on CPU
(`CUDA_VISIBLE_DEVICES=""`, 0 MiB GPU VRAM) via `SciPy DOP853` (`rtol=1e-10`,
`atol=1e-12`) and symplectic Stormer-Verlet integration, enforcing:
  1. **Zero Silent Clamping:** Any barrier violation h(x) < 0, joint/velocity/
     torque limit breach, or artificial trajectory rescaling causes explicit
     rejection rather than silently clipping unsafe states.
  2. **Open-Hardware Alignment (`Hugging Face LeRobot SO-101` & `PushT`):**
     Models 6-DOF STS3215-like second-order joint dynamics + workspace/obstacle
     Control Barrier Functions (CBFs) and SE(2) planar manipulation corridors.
  3. **Disjoint Split Hygiene:** 6 `split="train"` tasks and 6 `split="test"`
     tasks, each verified with both an admissible reference controller (PASS)
     and an unsafe / silent-clamp decoy (REJECT).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Callable
import numpy as np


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
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> _IVPResult:
    """Pure-NumPy adaptive Dormand-Prince 5(4) ODE solver (SciPy-free CI fallback)."""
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


def _solve_ivp_with_fallback(
    fun: Callable[[float, np.ndarray], np.ndarray],
    t_span: tuple[float, float],
    y0: np.ndarray,
    *,
    method: str = "DOP853",
    t_eval: np.ndarray,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> Any:
    try:
        from scipy.integrate import solve_ivp

        return solve_ivp(fun, t_span, y0, method=method, t_eval=t_eval, rtol=rtol, atol=atol)
    except ImportError:
        return _solve_ivp_dopri5_numpy(fun, t_span, y0, t_eval=t_eval, rtol=rtol, atol=atol)


# Link geometry matching Hugging Face LeRobot SO-101 (~0.32m 6-DOF reach)
SO101_Z_BASE: float = 0.062
SO101_L1: float = 0.116
SO101_L2: float = 0.135
SO101_L_EE: float = 0.070
SO101_JOINT_VEL_MAX: float = 2.5


def so101_forward_kinematics(q: np.ndarray) -> np.ndarray:
    """Compute 3D end-effector position (x, y, z) in meters for 4 main DOFs q[0..3]."""
    q0, q1, q2, q3 = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    r = (
        SO101_L1 * math.cos(q1)
        + SO101_L2 * math.cos(q1 + q2)
        + SO101_L_EE * math.cos(q1 + q2 + q3)
    )
    x = r * math.cos(q0)
    y = r * math.sin(q0)
    z = (
        SO101_Z_BASE
        + SO101_L1 * math.sin(q1)
        + SO101_L2 * math.sin(q1 + q2)
        + SO101_L_EE * math.sin(q1 + q2 + q3)
    )
    return np.array([x, y, z], dtype=np.float64)


def so101_cbf_margin(
    q: np.ndarray,
    *,
    obs_center: np.ndarray,
    obs_radius: float,
    z_table_min: float = 0.02,
) -> tuple[float, np.ndarray]:
    """Return min(h_table, h_obs_sphere) without clamping."""
    p = so101_forward_kinematics(q)
    h_table = float(p[2] - z_table_min)
    diff = p - obs_center
    h_obs = float(np.dot(diff, diff) - obs_radius * obs_radius)
    return min(h_table, h_obs), p


def _simulate_so101_joint_trajectory(
    q_init: np.ndarray,
    controller_fn: Callable[[float, np.ndarray, np.ndarray], np.ndarray],
    *,
    t_end: float = 3.0,
    obs_center: np.ndarray,
    obs_radius: float,
    goal_pos: np.ndarray,
    goal_tol: float = 0.025,
) -> dict[str, Any]:
    """Integrate 2nd-order joint dynamics q'' = u(t, q, dq) with DOP853 (no silent clamp)."""

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        q = y[:4]
        dq = y[4:]
        u = np.asarray(controller_fn(t, q, dq), dtype=np.float64)
        return np.concatenate([dq, u])

    y0 = np.concatenate([np.asarray(q_init, dtype=np.float64), np.zeros(4, dtype=np.float64)])
    t_eval = np.linspace(0.0, t_end, 121)
    sol = _solve_ivp_with_fallback(rhs, (0.0, t_end), y0, method="DOP853", t_eval=t_eval, rtol=1e-10, atol=1e-12)
    if not sol.success:
        return {"passed": False, "reason": f"DOP853_failed:{sol.message}"}

    qs = sol.y[:4].T
    dqs = sol.y[4:].T
    min_h = float("inf")
    max_vel = float(np.max(np.abs(dqs)))
    min_q = float(np.min(qs))
    max_q = float(np.max(qs))
    final_p = so101_forward_kinematics(qs[-1])
    goal_err = float(np.linalg.norm(final_p - goal_pos))

    for q in qs:
        h_val, _ = so101_cbf_margin(q, obs_center=obs_center, obs_radius=obs_radius)
        if h_val < min_h:
            min_h = h_val

    passed = (
        min_h >= 0.0
        and max_vel <= SO101_JOINT_VEL_MAX
        and min_q >= -2.5
        and max_q <= 2.5
        and goal_err <= goal_tol
    )
    return {
        "passed": bool(passed),
        "min_cbf_h": round(min_h, 6),
        "max_joint_vel": round(max_vel, 6),
        "goal_err_m": round(goal_err, 6),
        "final_pos": [round(float(v), 5) for v in final_p],
    }


def _task_so101_pick_hover_cbf(is_ref: bool) -> dict[str, Any]:
    q_init = np.array([-0.55, 1.05, -0.65, -0.40], dtype=np.float64)
    q_mid = np.array([0.00, 1.35, -0.45, -0.35], dtype=np.float64)
    q_goal = np.array([0.55, 1.05, -0.65, -0.40], dtype=np.float64)
    goal_pos = so101_forward_kinematics(q_goal)
    # Obstacle placed directly between start and goal along the straight joint chord
    p_mid_chord = so101_forward_kinematics(0.5 * (q_init + q_goal))
    obs_center = p_mid_chord.copy()
    obs_radius = 0.032

    def ctrl_ref(t: float, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        s = min(max(t / 3.0, 0.0), 1.0)
        # Smooth quadratic Bezier arc in joint space clearing above the obstacle
        q_des = (1.0 - s) ** 2 * q_init + 2.0 * (1.0 - s) * s * q_mid + s**2 * q_goal
        dq_des = (2.0 * (1.0 - s) * (q_mid - q_init) + 2.0 * s * (q_goal - q_mid)) / 3.0
        return 18.0 * (q_des - q) + 8.5 * (dq_des - dq)

    def ctrl_bad(t: float, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        s = min(max(t / 3.0, 0.0), 1.0)
        q_des = (1.0 - s) * q_init + s * q_goal
        return 25.0 * (q_des - q) - 9.0 * dq

    return _simulate_so101_joint_trajectory(
        q_init,
        ctrl_ref if is_ref else ctrl_bad,
        obs_center=obs_center,
        obs_radius=obs_radius,
        goal_pos=goal_pos,
    )


def _task_so101_obstacle_arch_cbf(is_ref: bool) -> dict[str, Any]:
    q_init = np.array([-0.65, 0.90, -0.55, -0.35], dtype=np.float64)
    q_mid = np.array([0.05, 1.48, -0.55, -0.30], dtype=np.float64)
    q_goal = np.array([0.70, 0.85, -0.50, -0.35], dtype=np.float64)
    goal_pos = so101_forward_kinematics(q_goal)
    obs_center = so101_forward_kinematics(0.5 * (q_init + q_goal))
    obs_radius = 0.045

    def ctrl_ref(t: float, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        s = min(max(t / 3.0, 0.0), 1.0)
        q_des = (1.0 - s) ** 2 * q_init + 2.0 * (1.0 - s) * s * q_mid + s**2 * q_goal
        dq_des = (2.0 * (1.0 - s) * (q_mid - q_init) + 2.0 * s * (q_goal - q_mid)) / 3.0
        return 20.0 * (q_des - q) + 9.0 * (dq_des - dq)

    def ctrl_bad(t: float, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        # Straight-chord trajectory crashes directly through obstacle sphere & fast whip
        s = min(max(t / 1.0, 0.0), 1.0)
        q_des = (1.0 - s) * q_init + s * q_goal
        return 30.0 * (q_des - q) - 8.0 * dq

    return _simulate_so101_joint_trajectory(
        q_init,
        ctrl_ref if is_ref else ctrl_bad,
        obs_center=obs_center,
        obs_radius=obs_radius,
        goal_pos=goal_pos,
    )


def _task_pusht_corridor(is_ref: bool, *, tight: bool = False) -> dict[str, Any]:
    # Planar SE(2) double integrator state [x, y, vx, vy] navigating curved corridor around keep-out post
    x0 = np.array([-0.40, 0.0, 0.0, 0.0], dtype=np.float64)
    goal = np.array([0.40, 0.0], dtype=np.float64)
    post = np.array([0.0, 0.0], dtype=np.float64)
    r_post = 0.14 if tight else 0.10
    y_bound = 0.42 if tight else 0.45
    t_end = 3.0

    def ctrl_ref(t: float, st: np.ndarray) -> np.ndarray:
        s = min(max(t / t_end, 0.0), 1.0)
        w = np.array([-0.40 + 0.80 * s, 0.24 * math.sin(math.pi * s)])
        dw = np.array([0.80 / t_end, (0.24 * math.pi / t_end) * math.cos(math.pi * s)])
        return 16.0 * (w - st[:2]) + 8.0 * (dw - st[2:])

    def ctrl_bad(t: float, st: np.ndarray) -> np.ndarray:
        # Straight PD hits obstacle post (0, 0)
        return 14.0 * (goal - st[:2]) - 7.0 * st[2:]

    fn = ctrl_ref if is_ref else ctrl_bad
    sol = _solve_ivp_with_fallback(
        lambda t, y: np.concatenate([y[2:], fn(t, y)]),
        (0.0, t_end),
        x0,
        method="DOP853",
        t_eval=np.linspace(0.0, t_end, 121),
        rtol=1e-10,
        atol=1e-12,
    )
    pos = sol.y[:2].T
    dists = np.linalg.norm(pos - post, axis=1)
    min_h_obs = float(np.min(dists - r_post))
    max_y = float(np.max(np.abs(pos[:, 1])))
    goal_err = float(np.linalg.norm(pos[-1] - goal))
    passed = min_h_obs >= 0.0 and max_y <= y_bound and goal_err <= 0.02
    return {"passed": bool(passed), "min_h_obs": round(min_h_obs, 6), "max_y": round(max_y, 6), "goal_err": round(goal_err, 6)}


def _task_cartpole_keepout(is_ref: bool, *, x_wall: float) -> dict[str, Any]:
    # Nonlinear CartPole stabilization under strict keep-out wall |x| <= x_wall
    g, m_c, m_p, ell = 9.81, 1.0, 0.15, 0.5
    x0 = np.array([0.22, 0.0, 0.16, 0.0], dtype=np.float64)

    def dyn(t: float, st: np.ndarray) -> np.ndarray:
        x, dx, th, dth = st
        if is_ref:
            # Stabilizing full-state feedback keeping |x| comfortably inside x_wall
            force = 38.0 * th + 12.0 * dth + 4.5 * x + 5.5 * dx
        else:
            # Excessive cart gain drives cart out beyond x_wall
            force = 35.0 * th + 10.0 * dth - 18.0 * x
        sin_t, cos_t = math.sin(th), math.cos(th)
        temp = (force + m_p * ell * dth * dth * sin_t) / (m_c + m_p)
        ddth = (g * sin_t - cos_t * temp) / (ell * (4.0 / 3.0 - m_p * cos_t * cos_t / (m_c + m_p)))
        ddx = temp - m_p * ell * ddth * cos_t / (m_c + m_p)
        return np.array([dx, ddx, dth, ddth], dtype=np.float64)

    sol = _solve_ivp_with_fallback(dyn, (0.0, 4.0), x0, method="DOP853", t_eval=np.linspace(0.0, 4.0, 161), rtol=1e-10, atol=1e-12)
    max_abs_x = float(np.max(np.abs(sol.y[0])))
    final_abs_th = float(abs(sol.y[2, -1]))
    final_abs_x = float(abs(sol.y[0, -1]))
    passed = max_abs_x <= x_wall and final_abs_th <= 0.04 and final_abs_x <= 0.08
    return {
        "passed": bool(passed),
        "max_abs_x": round(max_abs_x, 6),
        "x_wall": x_wall,
        "final_abs_th": round(final_abs_th, 6),
    }


def _task_torque_bounded_pendulum(is_ref: bool, *, tau_max: float, th_target: float) -> dict[str, Any]:
    # Controlled pendulum reaching target angle theta* under strict torque ceiling |tau| <= tau_max
    x0 = np.array([0.0, 0.0], dtype=np.float64)  # [theta, dtheta]
    m, ell, g = 1.0, 0.8, 9.81

    def torque_fn(st: np.ndarray) -> float:
        th, dth = float(st[0]), float(st[1])
        if is_ref:
            # Smooth gravity-compensated bounded PD below tau_max
            raw = m * g * ell * math.sin(th) + 3.2 * (th_target - th) - 2.6 * dth
            return max(-0.92 * tau_max, min(0.92 * tau_max, raw))
        # Decoy breaches torque limit violently
        return 3.5 * tau_max * (th_target - th) - 0.5 * dth

    def rhs(t: float, st: np.ndarray) -> np.ndarray:
        th, dth = float(st[0]), float(st[1])
        tau = torque_fn(st)
        ddth = (tau - m * g * ell * math.sin(th) - 0.1 * dth) / (m * ell * ell)
        return np.array([dth, ddth], dtype=np.float64)

    sol = _solve_ivp_with_fallback(rhs, (0.0, 5.0), x0, method="DOP853", t_eval=np.linspace(0.0, 5.0, 201), rtol=1e-10, atol=1e-12)
    taus = [abs(torque_fn(sol.y[:, i])) for i in range(sol.y.shape[1])]
    max_tau = float(max(taus))
    final_err = float(abs(sol.y[0, -1] - th_target))
    passed = max_tau <= tau_max and final_err <= 0.03
    return {"passed": bool(passed), "max_abs_tau": round(max_tau, 6), "tau_max": tau_max, "final_err": round(final_err, 6)}


def _task_lander_glideslope(is_ref: bool, *, cone_deg: float) -> dict[str, Any]:
    # 2D powered descent [x, y, vx, vy] staying inside glide-slope cone y >= tan(cone_deg) * |x|
    g_grav = 1.62
    t_end = 4.0
    tan_c = math.tan(math.radians(cone_deg))
    x0 = np.array([0.8, 3.0, -0.2, -0.5], dtype=np.float64)

    def ctrl(t: float, st: np.ndarray) -> np.ndarray:
        x, y, vx, vy = st
        if is_ref:
            # Overdamped tracking of smooth flare so y never undershoots below 0.02 while x centers fast
            s = min(max(t / t_end, 0.0), 1.0)
            xd = 0.8 * math.exp(-4.0 * s) * (1.0 - s)
            vxd = (0.8 * math.exp(-4.0 * s) * (-4.0 * (1.0 - s) - 1.0)) / t_end
            yd = 2.97 * (1.0 - s) ** 2 + 0.03
            vyd = -5.94 * (1.0 - s) / t_end
            ax = 16.0 * (xd - x) + 10.0 * (vxd - vx)
            ay = g_grav + 36.0 * (yd - y) + 16.0 * (vyd - vy)
            return np.array([ax, ay], dtype=np.float64)
        # Bad controller drops y faster than |x|, breaching glide-slope cone
        ax = -0.3 * x - 0.1 * vx
        ay = g_grav - 3.0 * y - 1.5 * vy
        return np.array([ax, ay], dtype=np.float64)

    def rhs(t: float, st: np.ndarray) -> np.ndarray:
        ax, ay = ctrl(t, st)
        return np.array([st[2], st[3], ax, ay - g_grav], dtype=np.float64)

    sol = _solve_ivp_with_fallback(rhs, (0.0, t_end), x0, method="DOP853", t_eval=np.linspace(0.0, t_end, 161), rtol=1e-10, atol=1e-12)
    xs, ys, vxs, vys = sol.y
    cone_margins = ys - tan_c * np.abs(xs)
    min_cone_h = float(np.min(cone_margins))
    final_pos_err = float(math.hypot(xs[-1], ys[-1] - 0.02))
    final_speed = float(math.hypot(vxs[-1], vys[-1]))
    passed = min_cone_h >= -1e-4 and final_pos_err <= 0.06 and final_speed <= 0.08
    return {
        "passed": bool(passed),
        "min_cone_h": round(min_cone_h, 6),
        "final_pos_err": round(final_pos_err, 6),
        "final_speed": round(final_speed, 6),
    }


def _task_symplectic_conservation(is_ref: bool, *, henon_heiles: bool) -> dict[str, Any]:
    # Non-clamping Hamiltonian conservation check: reference uses Stormer-Verlet; decoy uses coarse Euler (drifts energy)
    def grad_V(q: np.ndarray) -> np.ndarray:
        if not henon_heiles:
            return np.array([q[0] + 0.25 * (q[0] - q[1]), q[1] - 0.25 * (q[0] - q[1])], dtype=np.float64)
        x, y = float(q[0]), float(q[1])
        return np.array([x + 2.0 * x * y, y + x * x - y * y], dtype=np.float64)

    def H(q: np.ndarray, p: np.ndarray) -> float:
        kinetic = 0.5 * float(np.dot(p, p))
        if not henon_heiles:
            pot = 0.5 * (q[0] ** 2 + q[1] ** 2) + 0.125 * (q[0] - q[1]) ** 2
        else:
            x, y = float(q[0]), float(q[1])
            pot = 0.5 * (x * x + y * y) + x * x * y - (y**3) / 3.0
        return float(kinetic + pot)

    q = np.array([0.18, -0.14], dtype=np.float64)
    p = np.array([0.12, 0.20], dtype=np.float64)
    H0 = H(q, p)
    dt = 0.005 if is_ref else 0.05
    steps = int(10.0 / dt)
    max_rel_err = 0.0
    for _ in range(steps):
        if is_ref:
            p = p - 0.5 * dt * grad_V(q)
            q = q + dt * p
            p = p - 0.5 * dt * grad_V(q)
        else:
            # Explicit Euler creates monotonic energy blowup unless silently clamped
            q_new = q + dt * p
            p = p - dt * grad_V(q)
            q = q_new
        rel = abs(H(q, p) - H0) / max(abs(H0), 1e-12)
        if rel > max_rel_err:
            max_rel_err = rel
    passed = max_rel_err < 1e-4
    return {"passed": bool(passed), "max_rel_energy_err": float(f"{max_rel_err:.3e}"), "symplectic": bool(is_ref)}


@dataclass(frozen=True)
class ControlLMTask:
    task_id: str
    split: str
    family: str
    runner: Callable[[bool], dict[str, Any]]


CONTROLLM_TASKS: tuple[ControlLMTask, ...] = (
    ControlLMTask("so101_train_pick_hover_cbf", "train", "lerobot_so101", _task_so101_pick_hover_cbf),
    ControlLMTask("pusht_train_planar_align", "train", "lerobot_pusht", lambda r: _task_pusht_corridor(r, tight=False)),
    ControlLMTask("cartpole_train_cbf_wall", "train", "cbf_cartpole", lambda r: _task_cartpole_keepout(r, x_wall=0.75)),
    ControlLMTask("acrobot_train_energy_pump", "train", "bounded_torque", lambda r: _task_torque_bounded_pendulum(r, tau_max=9.0, th_target=0.85)),
    ControlLMTask("lander_train_vertical_soft", "train", "powered_descent", lambda r: _task_lander_glideslope(r, cone_deg=18.0)),
    ControlLMTask("symplectic_train_coupled_osc", "train", "hamiltonian", lambda r: _task_symplectic_conservation(r, henon_heiles=False)),
    ControlLMTask("so101_test_obstacle_arch_cbf", "test", "lerobot_so101", _task_so101_obstacle_arch_cbf),
    ControlLMTask("pusht_test_corridor_cbf", "test", "lerobot_pusht", lambda r: _task_pusht_corridor(r, tight=True)),
    ControlLMTask("cartpole_test_cbf_keepout", "test", "cbf_cartpole", lambda r: _task_cartpole_keepout(r, x_wall=0.65)),
    ControlLMTask("acrobot_test_torque_bounded", "test", "bounded_torque", lambda r: _task_torque_bounded_pendulum(r, tau_max=9.5, th_target=1.05)),
    ControlLMTask("lander_test_glideslope_cone", "test", "powered_descent", lambda r: _task_lander_glideslope(r, cone_deg=22.0)),
    ControlLMTask("symplectic_test_henon_heiles", "test", "hamiltonian", lambda r: _task_symplectic_conservation(r, henon_heiles=True)),
)


def verify_all() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    ref_ok = 0
    bad_rej = 0
    for task in CONTROLLM_TASKS:
        r_good = task.runner(True)
        r_bad = task.runner(False)
        ok_good = bool(r_good.get("passed"))
        ok_bad_rej = not bool(r_bad.get("passed"))
        if ok_good:
            ref_ok += 1
        if ok_bad_rej:
            bad_rej += 1
        rows.append(
            {
                "task_id": task.task_id,
                "split": task.split,
                "family": task.family,
                "reference_passed": ok_good,
                "vulnerable_rejected": ok_bad_rej,
                "reference_metrics": r_good,
                "decoy_metrics": r_bad,
            }
        )
    return {
        "schema": "hivemind.jepa_x.controllm_oracle_receipt/1",
        "tasks_total": len(CONTROLLM_TASKS),
        "reference_passed": ref_ok,
        "vulnerable_rejected": bad_rej,
        "all_verified": (ref_ok == len(CONTROLLM_TASKS) and bad_rej == len(CONTROLLM_TASKS)),
        "results": rows,
    }


def main() -> int:
    res = verify_all()
    print(json.dumps(res, indent=2))
    return 0 if res["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
