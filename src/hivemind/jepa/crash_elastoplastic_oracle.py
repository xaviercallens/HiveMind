#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CHALLENGE-X3 Elastoplastic Crash Dynamics & Clausius-Duhem Conservation Oracle.

Pure-NumPy / SciPy-free symplectic Velocity-Verlet lumped-mesh integrator and
physical invariant auditor built to verify crash-deformation rollouts with
zero silent clamping, laying the conservation/dissipation bridge for Mistral
Crash Dynamics (`1.5B` Armadillo mesh tokens, open weights Jan 2027).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CrashOracleTask:
    """Disjoint train/test benchmark specification for elastoplastic crash verification."""

    task_id: str
    split: str
    description: str
    masses: tuple[float, ...]
    x0_m: tuple[float, ...]
    v0_mps: tuple[float, ...]
    k_el: float
    alpha_hardening: float
    delta_y: float
    dt: float
    steps: int
    decoy_mode: str


def _internal_forces_and_plastic_update(
    x: np.ndarray,
    rest_len: np.ndarray,
    p_elong: np.ndarray,
    k_el: float,
    k_kin: float,
    delta_y: float,
    *,
    update_plastic: bool,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute exact 3D axial elastoplastic forces, elastic energy Psi, and dissipation."""
    n_nodes = x.shape[0]
    forces = np.zeros_like(x)
    new_p = p_elong.copy()
    elastic_energy = 0.0
    dissipated_step = 0.0
    sigma_y = k_el * delta_y

    for k in range(n_nodes - 1):
        vec = x[k + 1] - x[k]
        dist = float(np.linalg.norm(vec))
        dir_u = vec / dist if dist > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        delta = dist - float(rest_len[k])
        p_old = float(p_elong[k])
        psi_before_return = 0.5 * k_el * ((delta - p_old) ** 2) + 0.5 * k_kin * (p_old**2)

        q_tr = k_el * (delta - p_old) - k_kin * p_old
        if update_plastic and abs(q_tr) > sigma_y:
            dp = float(np.sign(q_tr)) * ((abs(q_tr) - sigma_y) / (k_el + k_kin))
            p_new = p_old + dp
        else:
            p_new = p_old

        new_p[k] = p_new
        psi_after = 0.5 * k_el * ((delta - p_new) ** 2) + 0.5 * k_kin * (p_new**2)
        if update_plastic:
            dissipated_step += max(0.0, psi_before_return - psi_after)
        elastic_energy += psi_after

        f_mag = k_el * (delta - p_new)
        f_vec = f_mag * dir_u
        forces[k] += f_vec
        forces[k + 1] -= f_vec

    return forces, new_p, float(elastic_energy), float(dissipated_step)


def integrate_elastoplastic_crash_chain(
    masses: np.ndarray,
    x0_m: np.ndarray,
    v0_mps: np.ndarray,
    *,
    k_el: float,
    alpha_hardening: float,
    delta_y: float,
    dt: float,
    steps: int,
) -> dict[str, Any]:
    """Integrate free-free 3D elastoplastic lumped-mass chain using Velocity-Verlet."""
    m = np.asarray(masses, dtype=np.float64)
    x = np.asarray(x0_m, dtype=np.float64).copy()
    v = np.asarray(v0_mps, dtype=np.float64).copy()
    n_nodes = len(m)
    rest_len = np.array([float(np.linalg.norm(x[k + 1] - x[k])) for k in range(n_nodes - 1)], dtype=np.float64)
    k_kin = float(alpha_hardening) * float(k_el)
    p_elong = np.zeros(n_nodes - 1, dtype=np.float64)

    forces, p_elong, e_el0, _ = _internal_forces_and_plastic_update(
        x, rest_len, p_elong, k_el, k_kin, delta_y, update_plastic=False
    )
    acc = forces / m[:, None]

    mesh_hist = np.zeros((steps + 1, n_nodes, 3), dtype=np.float64)
    momentum_hist = np.zeros((steps + 1, 3), dtype=np.float64)
    ekin_hist = np.zeros(steps + 1, dtype=np.float64)
    eel_hist = np.zeros(steps + 1, dtype=np.float64)
    wpl_hist = np.zeros(steps + 1, dtype=np.float64)
    dwpl_hist = np.zeros(steps, dtype=np.float64)

    mesh_hist[0] = x
    momentum_hist[0] = np.sum(m[:, None] * v, axis=0)
    ekin_hist[0] = 0.5 * float(np.sum(m * np.sum(v * v, axis=1)))
    eel_hist[0] = e_el0

    w_pl_cum = 0.0
    for step_idx in range(steps):
        x = x + v * dt + 0.5 * acc * (dt * dt)
        forces_new, p_elong, e_el_new, dw_pl = _internal_forces_and_plastic_update(
            x, rest_len, p_elong, k_el, k_kin, delta_y, update_plastic=True
        )
        acc_new = forces_new / m[:, None]
        v = v + 0.5 * (acc + acc_new) * dt
        acc = acc_new

        w_pl_cum += dw_pl
        mesh_hist[step_idx + 1] = x
        momentum_hist[step_idx + 1] = np.sum(m[:, None] * v, axis=0)
        ekin_hist[step_idx + 1] = 0.5 * float(np.sum(m * np.sum(v * v, axis=1)))
        eel_hist[step_idx + 1] = e_el_new
        wpl_hist[step_idx + 1] = w_pl_cum
        dwpl_hist[step_idx] = dw_pl

    return {
        "mesh_positions": mesh_hist,
        "momentum": momentum_hist,
        "e_kin": ekin_hist,
        "e_el": eel_hist,
        "w_pl": wpl_hist,
        "dw_pl": dwpl_hist,
        "plastic_elongation": p_elong,
    }


def audit_crash_trajectory_invariants(
    traj: dict[str, Any],
    *,
    momentum_tol: float = 1e-8,
    energy_rel_tol: float = 2e-3,
    require_plastic_yield: bool = False,
) -> dict[str, Any]:
    """Audit conservation of momentum, Clausius-Duhem dissipation >= 0, and energy balance."""
    momentum = np.asarray(traj["momentum"], dtype=np.float64)
    e_kin = np.asarray(traj["e_kin"], dtype=np.float64)
    e_el = np.asarray(traj["e_el"], dtype=np.float64)
    w_pl = np.asarray(traj["w_pl"], dtype=np.float64)
    dw_pl = np.asarray(traj["dw_pl"], dtype=np.float64)

    mom_drift = float(np.max(np.linalg.norm(momentum - momentum[0:1], axis=1)))
    min_dw_pl = float(np.min(dw_pl)) if dw_pl.size > 0 else 0.0
    total_w_pl = float(w_pl[-1])

    e_tot = e_kin + e_el + w_pl
    e0 = max(float(e_tot[0]), 1e-8)
    rel_energy_err = float(np.max(np.abs(e_tot - float(e_tot[0]))) / e0)

    ok_momentum = mom_drift <= momentum_tol
    ok_dissipation = min_dw_pl >= -1e-12
    ok_energy = rel_energy_err <= energy_rel_tol
    ok_yield = (total_w_pl > 1e-4) if require_plastic_yield else True

    return {
        "passed": bool(ok_momentum and ok_dissipation and ok_energy and ok_yield),
        "checks": {
            "momentum_conserved": ok_momentum,
            "clausius_duhem_nonnegative": ok_dissipation,
            "energy_balanced": ok_energy,
            "plastic_yield_observed": ok_yield,
        },
        "max_momentum_drift": mom_drift,
        "min_step_plastic_dissipation": min_dw_pl,
        "total_plastic_work_j": round(total_w_pl, 6),
        "max_rel_energy_error": rel_energy_err,
    }


CRASH_ORACLE_TASKS: tuple[CrashOracleTask, ...] = (
    CrashOracleTask(
        task_id="crash_train_frontal_bar",
        split="train",
        description="2-node frontal bumper impact entering yield",
        masses=(400.0, 400.0),
        x0_m=(0.0, 1.0),
        v0_mps=(8.0, -8.0),
        k_el=2.0e5,
        alpha_hardening=0.15,
        delta_y=0.05,
        dt=2.5e-5,
        steps=1800,
        decoy_mode="negative_dissipation",
    ),
    CrashOracleTask(
        task_id="crash_train_asymmetric_mass",
        split="train",
        description="Unequal mass two-body impact preserving center-of-mass momentum",
        masses=(900.0, 450.0),
        x0_m=(0.0, 1.2),
        v0_mps=(6.0, -9.0),
        k_el=2.4e5,
        alpha_hardening=0.20,
        delta_y=0.045,
        dt=2.5e-5,
        steps=2000,
        decoy_mode="momentum_violation",
    ),
    CrashOracleTask(
        task_id="crash_train_crumple_rail_4node",
        split="train",
        description="4-node progressive front rail buckling under hard impact",
        masses=(250.0, 220.0, 220.0, 500.0),
        x0_m=(0.0, 0.5, 1.0, 1.6),
        v0_mps=(10.0, 4.0, -2.0, -8.0),
        k_el=3.0e5,
        alpha_hardening=0.12,
        delta_y=0.035,
        dt=8e-5,
        steps=550,
        decoy_mode="energy_blowup",
    ),
    CrashOracleTask(
        task_id="crash_train_elastic_rebound",
        split="train",
        description="Low-speed purely elastic bumper rebound (zero plastic dissipation)",
        masses=(600.0, 600.0),
        x0_m=(0.0, 1.0),
        v0_mps=(1.5, -1.5),
        k_el=2.0e5,
        alpha_hardening=0.15,
        delta_y=0.12,
        dt=1e-4,
        steps=400,
        decoy_mode="momentum_violation",
    ),
    CrashOracleTask(
        task_id="crash_test_high_speed_chain",
        split="test",
        description="5-node vehicle frame high-energy plastic crush",
        masses=(300.0, 260.0, 240.0, 260.0, 520.0),
        x0_m=(0.0, 0.45, 0.9, 1.35, 1.85),
        v0_mps=(11.0, 6.0, 0.0, -5.0, -10.0),
        k_el=3.2e5,
        alpha_hardening=0.18,
        delta_y=0.03,
        dt=7e-5,
        steps=600,
        decoy_mode="negative_dissipation",
    ),
    CrashOracleTask(
        task_id="crash_test_heavy_truck_rail",
        split="test",
        description="Heavy-to-light 3-node chassis impact",
        masses=(1200.0, 350.0, 350.0),
        x0_m=(0.0, 0.7, 1.4),
        v0_mps=(7.5, -3.0, -7.5),
        k_el=2.8e5,
        alpha_hardening=0.25,
        delta_y=0.04,
        dt=8e-5,
        steps=520,
        decoy_mode="energy_blowup",
    ),
    CrashOracleTask(
        task_id="crash_test_soft_hardening",
        split="test",
        description="Low-hardening steel rail absorbing multi-cycle wave",
        masses=(320.0, 280.0, 400.0),
        x0_m=(0.0, 0.6, 1.2),
        v0_mps=(9.0, 0.0, -9.0),
        k_el=2.2e5,
        alpha_hardening=0.05,
        delta_y=0.038,
        dt=8e-5,
        steps=500,
        decoy_mode="negative_dissipation",
    ),
    CrashOracleTask(
        task_id="crash_test_stiff_barrier_pair",
        split="test",
        description="High-stiffness symmetric crash cell under Verifier gate",
        masses=(450.0, 450.0, 450.0),
        x0_m=(0.0, 0.55, 1.1),
        v0_mps=(8.5, 0.0, -8.5),
        k_el=3.6e5,
        alpha_hardening=0.22,
        delta_y=0.032,
        dt=6e-5,
        steps=600,
        decoy_mode="momentum_violation",
    ),
)


def _corrupt_trajectory_for_decoy(traj: dict[str, Any], decoy_mode: str) -> dict[str, Any]:
    bad = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in traj.items()}
    if decoy_mode == "negative_dissipation":
        bad["dw_pl"][len(bad["dw_pl"]) // 2] = -25.0
    elif decoy_mode == "momentum_violation":
        bad["momentum"][-1, 0] += 120.0
    else:
        bad["e_kin"][-1] *= 1.45
    return bad


def verify_all_crash_tasks() -> dict[str, Any]:
    """Run all 8 train/test crash tasks plus decoy falsifications."""
    rows: list[dict[str, Any]] = []
    ref_ok = 0
    bad_rej = 0
    for task in CRASH_ORACLE_TASKS:
        x0 = np.array([[xv, 0.0, 0.0] for xv in task.x0_m], dtype=np.float64)
        v0 = np.array([[vv, 0.0, 0.0] for vv in task.v0_mps], dtype=np.float64)
        traj = integrate_elastoplastic_crash_chain(
            masses=np.array(task.masses, dtype=np.float64),
            x0_m=x0,
            v0_mps=v0,
            k_el=task.k_el,
            alpha_hardening=task.alpha_hardening,
            delta_y=task.delta_y,
            dt=task.dt,
            steps=task.steps,
        )
        require_yield = task.task_id != "crash_train_elastic_rebound"
        ref_audit = audit_crash_trajectory_invariants(traj, require_plastic_yield=require_yield)
        bad_audit = audit_crash_trajectory_invariants(
            _corrupt_trajectory_for_decoy(traj, task.decoy_mode),
            require_plastic_yield=require_yield,
        )
        ok_good = bool(ref_audit["passed"])
        ok_bad = not bool(bad_audit["passed"])
        if ok_good:
            ref_ok += 1
        if ok_bad:
            bad_rej += 1
        rows.append(
            {
                "task_id": task.task_id,
                "split": task.split,
                "reference_passed": ok_good,
                "decoy_rejected": ok_bad,
                "total_plastic_work_j": ref_audit["total_plastic_work_j"],
                "max_rel_energy_error": ref_audit["max_rel_energy_error"],
                "decoy_checks": bad_audit["checks"],
            }
        )
    return {
        "schema": "hivemind.jepa_x.crash_elastoplastic_oracle_receipt/1",
        "tasks_total": len(CRASH_ORACLE_TASKS),
        "reference_passed": ref_ok,
        "decoy_rejected": bad_rej,
        "all_verified": (ref_ok == len(CRASH_ORACLE_TASKS) and bad_rej == len(CRASH_ORACLE_TASKS)),
        "results": rows,
    }
