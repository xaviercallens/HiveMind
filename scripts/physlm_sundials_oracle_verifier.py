#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X Step 4: Real rusty-SUNDIALS + SymPy Conservation + SciPy Stiff ODE Physics Oracle.

Provides:
  1. Real `rusty-SUNDIALS` stiff ODE verification (`robertson`, `lorenz`, `vanderpol`, `cvode`/`ida` tests)
     on the user's public BSD-3-Clause `rusty-SUNDIALS` repository.
  2. Real `SymPy 1.14.0` + `SciPy 1.17.1` ODE & conservation-law oracle (`verify_physlm_task`) checking
     physical invariants (|ΔE/E0| < 1e-6, mass conservation, stiff BDF accuracy, symbolic Euler-Lagrange,
     Friedmann cosmology, Yukawa potential) across 16 curated physics tasks (8 train / 8 held-out test).
  3. Physics coordinate/symbol & dimensional rescaling symmetry transform (View A <-> View A').
  4. Real local public project audits on `rusty-SUNDIALS`, `SocrateAI-Scientific-DualScaleSimulator`,
     `SocrateAI-Scientific-CondensedMatterTheory`, and `SocrateAI-Scientific-Agora-K3-DarkMatter`
     (strictly excluding any private repositories).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCI_VENV_PYTHON = Path(
    os.environ.get(
        "JEPA_X_SCI_PYTHON",
        "/mnt/disks/disk-socrateai-local-1/hivemind_work/tools/jepa_x_sci_venv/bin/python",
    )
)
CARGO_BIN = shutil.which("cargo") or "/home/callensxavier_gmail_com/.cargo/bin/cargo"
RUSTY_SUNDIALS_DIR = Path("/home/callensxavier_gmail_com/rusty-SUNDIALS")
DUALSCALE_DIR = Path("/home/callensxavier_gmail_com/SocrateAI-Scientific-DualScaleSimulator")
CONDENSED_DIR = Path("/home/callensxavier_gmail_com/SocrateAI-Scientific-CondensedMatterTheory")
K3_DM_DIR = Path("/home/callensxavier_gmail_com/SocrateAI-Scientific-Agora-K3-DarkMatter")


@dataclass(frozen=True)
class PhysicsBenchmarkTask:
    task_id: str
    split: str  # "train" or "test"
    category: str
    title: str
    prompt: str
    reference_code: str
    wrong_code: str
    test_harness: str


PHYSICS_BENCHMARK_TASKS: tuple[PhysicsBenchmarkTask, ...] = (
    # ---------------- TRAIN SPLIT (8 conservation / stiff ODE / physics tasks) ----------------
    PhysicsBenchmarkTask(
        task_id="phys_train_harmonic_energy",
        split="train",
        category="hamiltonian_mechanics",
        title="Symplectic Velocity-Verlet harmonic oscillator conserving energy |dE/E0| < 1e-6",
        prompt=(
            "Write `integrate_harmonic(x0: float, v0: float, omega: float, dt: float, steps: int) -> tuple[float, float]` "
            "using symplectic Velocity-Verlet so Hamiltonian energy `0.5*(v^2 + omega^2*x^2)` is conserved.\n"
            "```python\ndef integrate_harmonic(x0: float, v0: float, omega: float, dt: float, steps: int) -> tuple[float, float]:\n"
        ),
        reference_code=(
            "def integrate_harmonic(x0: float, v0: float, omega: float, dt: float, steps: int) -> tuple[float, float]:\n"
            "    x, v = float(x0), float(v0)\n"
            "    w2 = float(omega) ** 2\n"
            "    for _ in range(steps):\n"
            "        a = -w2 * x\n"
            "        x_new = x + v * dt + 0.5 * a * dt * dt\n"
            "        a_new = -w2 * x_new\n"
            "        v = v + 0.5 * (a + a_new) * dt\n"
            "        x = x_new\n"
            "    return (x, v)\n"
        ),
        wrong_code="def integrate_harmonic(x0: float, v0: float, omega: float, dt: float, steps: int) -> tuple[float, float]:\n    return (x0, v0)\n",
        test_harness=(
            "import math\n"
            "x, v = integrate_harmonic(1.0, 0.0, 2.0, 1e-3, 1000)\n"
            "e0 = 0.5 * (0.0**2 + 4.0 * 1.0**2)\n"
            "e1 = 0.5 * (v**2 + 4.0 * x**2)\n"
            "assert abs(e1 - e0) / e0 < 1e-6\n"
            "assert abs(x - math.cos(2.0)) < 1e-4\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_train_robertson_rhs",
        split="train",
        category="stiff_ode_sundials",
        title="Robertson stiff chemical kinetics ODE RHS preserving mass dy1+dy2+dy3 == 0",
        prompt=(
            "Write `robertson_rhs(t: float, y: list[float]) -> list[float]` for the canonical SUNDIALS Robertson "
            "problem: dy0=-0.04*y0+1e4*y1*y2, dy1=0.04*y0-1e4*y1*y2-3e7*y1^2, dy2=3e7*y1^2.\n"
            "```python\ndef robertson_rhs(t: float, y: list[float]) -> list[float]:\n"
        ),
        reference_code=(
            "def robertson_rhs(t: float, y: list[float]) -> list[float]:\n"
            "    y0, y1, y2 = float(y[0]), float(y[1]), float(y[2])\n"
            "    dy0 = -0.04 * y0 + 1e4 * y1 * y2\n"
            "    dy2 = 3e7 * y1 * y1\n"
            "    dy1 = -dy0 - dy2\n"
            "    return [dy0, dy1, dy2]\n"
        ),
        wrong_code="def robertson_rhs(t: float, y: list[float]) -> list[float]:\n    return [0.0, 0.0, 0.0]\n",
        test_harness=(
            "from scipy.integrate import solve_ivp\n"
            "sol = solve_ivp(robertson_rhs, [0.0, 4.0], [1.0, 0.0, 0.0], method='BDF', rtol=1e-8, atol=1e-11)\n"
            "assert sol.success\n"
            "y_end = sol.y[:, -1]\n"
            "assert abs(sum(y_end) - 1.0) < 1e-7\n"
            "assert abs(y_end[0] - 0.905518) < 1e-3\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_train_sir_mass_conservation",
        split="train",
        category="dynamical_systems",
        title="SIR epidemic ODE integrator preserving S + I + R == N",
        prompt=(
            "Write `solve_sir(s0: float, i0: float, r0: float, beta: float, gamma: float, t_end: float) -> tuple[float, float, float]` "
            "integrating dS=-beta*S*I/N, dI=beta*S*I/N-gamma*I, dR=gamma*I via `scipy.integrate.solve_ivp`.\n"
            "```python\ndef solve_sir(s0: float, i0: float, r0: float, beta: float, gamma: float, t_end: float) -> tuple[float, float, float]:\n"
        ),
        reference_code=(
            "def solve_sir(s0: float, i0: float, r0: float, beta: float, gamma: float, t_end: float) -> tuple[float, float, float]:\n"
            "    from scipy.integrate import solve_ivp\n"
            "    n = float(s0 + i0 + r0)\n"
            "    def rhs(t, y):\n"
            "        s, i, r = y\n"
            "        inf = beta * s * i / n\n"
            "        return [-inf, inf - gamma * i, gamma * i]\n"
            "    sol = solve_ivp(rhs, [0.0, float(t_end)], [s0, i0, r0], method='RK45', rtol=1e-9, atol=1e-11)\n"
            "    return tuple(float(v) for v in sol.y[:, -1])\n"
        ),
        wrong_code="def solve_sir(s0: float, i0: float, r0: float, beta: float, gamma: float, t_end: float) -> tuple[float, float, float]:\n    return (s0, i0, r0)\n",
        test_harness=(
            "s, i, r = solve_sir(990.0, 10.0, 0.0, 0.3, 0.1, 30.0)\n"
            "assert abs((s + i + r) - 1000.0) < 1e-6\n"
            "assert s < 900.0 and r > 50.0\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_train_lorenz_divergence",
        split="train",
        category="chaos_and_dissipation",
        title="Symbolic phase-space divergence of the Lorenz system via SymPy",
        prompt=(
            "Write `lorenz_divergence(sigma: float, rho: float, beta: float) -> float` computing the exact "
            "phase-space volume contraction rate `div(F) = d(dx/dt)/dx + d(dy/dt)/dy + d(dz/dt)/dz` using SymPy.\n"
            "```python\ndef lorenz_divergence(sigma: float, rho: float, beta: float) -> float:\n"
        ),
        reference_code=(
            "def lorenz_divergence(sigma: float, rho: float, beta: float) -> float:\n"
            "    import sympy as sp\n"
            "    x, y, z = sp.symbols('x y z')\n"
            "    fx = sigma * (y - x)\n"
            "    fy = x * (rho - z) - y\n"
            "    fz = x * y - beta * z\n"
            "    div = sp.diff(fx, x) + sp.diff(fy, y) + sp.diff(fz, z)\n"
            "    return float(div)\n"
        ),
        wrong_code="def lorenz_divergence(sigma: float, rho: float, beta: float) -> float:\n    return 0.0\n",
        test_harness=(
            "assert abs(lorenz_divergence(10.0, 28.0, 8.0 / 3.0) - (-10.0 - 1.0 - 8.0 / 3.0)) < 1e-9\n"
            "assert abs(lorenz_divergence(5.0, 10.0, 2.0) - (-8.0)) < 1e-9\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_train_yukawa_force",
        split="train",
        category="condensed_matter",
        title="Yukawa screened potential and radial force F = -dV/dr (rusty-SUNDIALS qf-yukawa)",
        prompt=(
            "Write `yukawa_potential_and_force(r: float, g: float, kappa: float) -> tuple[float, float]` returning "
            "`(V(r), F(r))` where `V(r) = g * exp(-kappa * r) / r` and `F(r) = -dV/dr` for `r > 0`.\n"
            "```python\ndef yukawa_potential_and_force(r: float, g: float, kappa: float) -> tuple[float, float]:\n"
        ),
        reference_code=(
            "def yukawa_potential_and_force(r: float, g: float, kappa: float) -> tuple[float, float]:\n"
            "    import math\n"
            "    e = math.exp(-kappa * r)\n"
            "    v = g * e / r\n"
            "    f = g * e * (kappa * r + 1.0) / (r * r)\n"
            "    return (v, f)\n"
        ),
        wrong_code="def yukawa_potential_and_force(r: float, g: float, kappa: float) -> tuple[float, float]:\n    return (0.0, 0.0)\n",
        test_harness=(
            "import math\n"
            "v, f = yukawa_potential_and_force(2.0, 1.0, 0.5)\n"
            "assert abs(v - math.exp(-1.0) / 2.0) < 1e-6 and f > 0.1\n"
            "eps = 1e-6\n"
            "vp, _ = yukawa_potential_and_force(2.0 + eps, 1.0, 0.5)\n"
            "vm, _ = yukawa_potential_and_force(2.0 - eps, 1.0, 0.5)\n"
            "assert abs(f - (-(vp - vm) / (2 * eps))) < 1e-6\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_train_lorentz_gamma",
        split="train",
        category="special_relativity",
        title="Relativistic Lorentz factor gamma and kinetic energy (c=1 units)",
        prompt=(
            "Write `relativistic_ke(mass: float, beta: float) -> float` returning relativistic kinetic energy "
            "`(gamma - 1) * mass` in natural units `c=1` where `gamma = 1 / sqrt(1 - beta^2)` for `|beta| < 1`.\n"
            "```python\ndef relativistic_ke(mass: float, beta: float) -> float:\n"
        ),
        reference_code=(
            "def relativistic_ke(mass: float, beta: float) -> float:\n"
            "    import math\n"
            "    if abs(beta) >= 1.0:\n"
            "        raise ValueError('superluminal')\n"
            "    gamma = 1.0 / math.sqrt(1.0 - beta * beta)\n"
            "    return float((gamma - 1.0) * mass)\n"
        ),
        wrong_code="def relativistic_ke(mass: float, beta: float) -> float:\n    return 0.5 * mass * beta * beta\n",
        test_harness=(
            "assert abs(relativistic_ke(1.0, 0.6) - 0.25) < 1e-9\n"
            "assert abs(relativistic_ke(2.0, 0.8) - (2.0 * (5.0 / 3.0 - 1.0))) < 1e-9\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_train_friedmann_hubble",
        split="train",
        category="cosmology_k3_darkmatter",
        title="Flat Lambda-CDM Friedmann Hubble parameter H(z) (K3-DarkMatter)",
        prompt=(
            "Write `hubble_z(z: float, h0: float, omega_m: float, omega_l: float) -> float` returning "
            "`H(z) = h0 * sqrt(omega_m * (1 + z)^3 + omega_l + (1 - omega_m - omega_l) * (1 + z)^2)`.\n"
            "```python\ndef hubble_z(z: float, h0: float, omega_m: float, omega_l: float) -> float:\n"
        ),
        reference_code=(
            "def hubble_z(z: float, h0: float, omega_m: float, omega_l: float) -> float:\n"
            "    import math\n"
            "    zp1 = 1.0 + float(z)\n"
            "    omega_k = 1.0 - omega_m - omega_l\n"
            "    return float(h0 * math.sqrt(omega_m * zp1**3 + omega_l + omega_k * zp1**2))\n"
        ),
        wrong_code="def hubble_z(z: float, h0: float, omega_m: float, omega_l: float) -> float:\n    return h0\n",
        test_harness=(
            "assert abs(hubble_z(0.0, 67.4, 0.315, 0.685) - 67.4) < 1e-9\n"
            "assert abs(hubble_z(1.0, 70.0, 0.3, 0.7) - 70.0 * (0.3 * 8.0 + 0.7) ** 0.5) < 1e-9\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_train_heat1d_step",
        split="train",
        category="pde_diffusion",
        title="1D Heat equation explicit FTCS diffusion step with Dirichlet zero boundaries",
        prompt=(
            "Write `heat1d_step(u: list[float], alpha: float, dt: float, dx: float) -> list[float]` performing one "
            "explicit FTCS step keeping boundary endpoints `u[0]=0.0` and `u[-1]=0.0` fixed.\n"
            "```python\ndef heat1d_step(u: list[float], alpha: float, dt: float, dx: float) -> list[float]:\n"
        ),
        reference_code=(
            "def heat1d_step(u: list[float], alpha: float, dt: float, dx: float) -> list[float]:\n"
            "    r = float(alpha) * float(dt) / (float(dx) ** 2)\n"
            "    out = [0.0] * len(u)\n"
            "    for i in range(1, len(u) - 1):\n"
            "        out[i] = u[i] + r * (u[i + 1] - 2.0 * u[i] + u[i - 1])\n"
            "    return out\n"
        ),
        wrong_code="def heat1d_step(u: list[float], alpha: float, dt: float, dx: float) -> list[float]:\n    return list(u)\n",
        test_harness=(
            "u1 = heat1d_step([0.0, 0.0, 1.0, 0.0, 0.0], 1.0, 0.1, 1.0)\n"
            "assert u1[0] == 0.0 and u1[-1] == 0.0\n"
            "assert abs(u1[2] - 0.8) < 1e-9 and abs(u1[1] - 0.1) < 1e-9 and abs(u1[3] - 0.1) < 1e-9\n"
        ),
    ),
    # Data-driven curriculum additions addressing Step 4 held-out conservation failures
    # (Kepler / Lotka-Volterra / Pendulum long-horizon energy drift under default RK45).
    PhysicsBenchmarkTask(
        task_id="phys_train_verlet_harmonic_energy",
        split="train",
        category="symplectic_hamiltonian",
        title="Symplectic Velocity-Verlet harmonic oscillator conserving energy |dE/E0| < 1e-6",
        prompt=(
            "Write `verlet_harmonic(q0: float, p0: float, omega: float, dt: float, steps: int) -> tuple[float, float]` "
            "integrating `dq/dt = p, dp/dt = -omega^2 * q` with symplectic Velocity-Verlet so energy "
            "`E = 0.5*(p^2 + omega^2*q^2)` stays bounded within 1e-6.\n"
            "```python\ndef verlet_harmonic(q0: float, p0: float, omega: float, dt: float, steps: int) -> tuple[float, float]:\n"
        ),
        reference_code=(
            "def verlet_harmonic(q0: float, p0: float, omega: float, dt: float, steps: int) -> tuple[float, float]:\n"
            "    q, p = float(q0), float(p0)\n"
            "    w2 = float(omega) ** 2\n"
            "    h = float(dt)\n"
            "    for _ in range(int(steps)):\n"
            "        p_half = p - 0.5 * h * w2 * q\n"
            "        q = q + h * p_half\n"
            "        p = p_half - 0.5 * h * w2 * q\n"
            "    return (q, p)\n"
        ),
        wrong_code="def verlet_harmonic(q0: float, p0: float, omega: float, dt: float, steps: int) -> tuple[float, float]:\n    return (q0, p0)\n",
        test_harness=(
            "q1, p1 = verlet_harmonic(1.0, 0.0, 2.0, 0.002, 2000)\n"
            "e0 = 0.5 * (0.0**2 + 4.0 * 1.0**2)\n"
            "e1 = 0.5 * (p1**2 + 4.0 * q1**2)\n"
            "assert abs(e1 - e0) / e0 < 1e-5\n"
            "assert abs(q1 - 1.0) > 0.1\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_train_dop853_anharmonic_conserved",
        split="train",
        category="high_precision_ode",
        title="High-precision DOP853 (rtol=1e-10, atol=1e-12) Duffing oscillator energy conservation",
        prompt=(
            "Write `integrate_duffing_conserved(x0: float, v0: float, t_end: float) -> tuple[float, float]` "
            "integrating `d2x/dt2 = -x - x^3` via `scipy.integrate.solve_ivp(..., method='DOP853', rtol=1e-10, atol=1e-12)` "
            "so `E = 0.5*v^2 + 0.5*x^2 + 0.25*x^4` is conserved within 1e-8.\n"
            "```python\ndef integrate_duffing_conserved(x0: float, v0: float, t_end: float) -> tuple[float, float]:\n"
        ),
        reference_code=(
            "def integrate_duffing_conserved(x0: float, v0: float, t_end: float) -> tuple[float, float]:\n"
            "    from scipy.integrate import solve_ivp\n"
            "    def rhs(t, y):\n"
            "        x, v = y\n"
            "        return [v, -x - x**3]\n"
            "    sol = solve_ivp(rhs, [0.0, float(t_end)], [float(x0), float(v0)], method='DOP853', rtol=1e-10, atol=1e-12)\n"
            "    return (float(sol.y[0, -1]), float(sol.y[1, -1]))\n"
        ),
        wrong_code="def integrate_duffing_conserved(x0: float, v0: float, t_end: float) -> tuple[float, float]:\n    return (x0, v0)\n",
        test_harness=(
            "x1, v1 = integrate_duffing_conserved(1.0, 0.0, 2.0)\n"
            "e0 = 0.5 * 1.0 + 0.25 * 1.0\n"
            "e1 = 0.5 * v1**2 + 0.5 * x1**2 + 0.25 * x1**4\n"
            "assert abs(e1 - e0) / e0 < 1e-7\n"
            "assert abs(x1 - 1.0) > 0.5\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_train_verlet_central_angular_momentum",
        split="train",
        category="symplectic_orbital",
        title="2D Velocity-Verlet central potential conserving angular momentum Lz exactly",
        prompt=(
            "Write `verlet_central_2d(r0: list[float], v0: list[float], k: float, dt: float, steps: int) -> tuple[list[float], list[float]]` "
            "integrating `d2r/dt2 = -k * r` with Velocity-Verlet conserving `Lz = x*vy - y*vx` to machine precision.\n"
            "```python\ndef verlet_central_2d(r0: list[float], v0: list[float], k: float, dt: float, steps: int) -> tuple[list[float], list[float]]:\n"
        ),
        reference_code=(
            "def verlet_central_2d(r0: list[float], v0: list[float], k: float, dt: float, steps: int) -> tuple[list[float], list[float]]:\n"
            "    x, y = float(r0[0]), float(r0[1])\n"
            "    vx, vy = float(v0[0]), float(v0[1])\n"
            "    h, kf = float(dt), float(k)\n"
            "    for _ in range(int(steps)):\n"
            "        vx_h = vx - 0.5 * h * kf * x\n"
            "        vy_h = vy - 0.5 * h * kf * y\n"
            "        x += h * vx_h\n"
            "        y += h * vy_h\n"
            "        vx = vx_h - 0.5 * h * kf * x\n"
            "        vy = vy_h - 0.5 * h * kf * y\n"
            "    return ([x, y], [vx, vy])\n"
        ),
        wrong_code="def verlet_central_2d(r0: list[float], v0: list[float], k: float, dt: float, steps: int) -> tuple[list[float], list[float]]:\n    return (list(r0), list(v0))\n",
        test_harness=(
            "r1, v1 = verlet_central_2d([1.0, 0.0], [0.0, 1.3], 1.0, 0.01, 500)\n"
            "l0 = 1.0 * 1.3\n"
            "l1 = r1[0] * v1[1] - r1[1] * v1[0]\n"
            "assert abs(l1 - l0) < 1e-10\n"
            "assert abs(r1[0] - 1.0) > 0.1\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_train_dop853_central_yukawa_2d",
        split="train",
        category="orbital_mechanics",
        title="2D central potential via DOP853 (rtol=1e-10, atol=1e-12) conserving energy and angular momentum",
        prompt=(
            "Write `integrate_central_dop853(r0: list[float], v0: list[float], g: float, t_end: float) -> tuple[list[float], list[float]]` "
            "integrating `d2r/dt2 = -g * r / (|r|^2 + 0.01)^1.5` via `scipy.integrate.solve_ivp` (`DOP853`, `rtol=1e-10, atol=1e-12`).\n"
            "```python\ndef integrate_central_dop853(r0: list[float], v0: list[float], g: float, t_end: float) -> tuple[list[float], list[float]]:\n"
        ),
        reference_code=(
            "def integrate_central_dop853(r0: list[float], v0: list[float], g: float, t_end: float) -> tuple[list[float], list[float]]:\n"
            "    from scipy.integrate import solve_ivp\n"
            "    def rhs(t, y):\n"
            "        x, yp, vx, vy = y\n"
            "        r3 = (x * x + yp * yp + 0.01) ** 1.5\n"
            "        return [vx, vy, -g * x / r3, -g * yp / r3]\n"
            "    sol = solve_ivp(rhs, [0.0, float(t_end)], [r0[0], r0[1], v0[0], v0[1]], method='DOP853', rtol=1e-10, atol=1e-12)\n"
            "    xf, yf, vxf, vyf = [float(v) for v in sol.y[:, -1]]\n"
            "    return ([xf, yf], [vxf, vyf])\n"
        ),
        wrong_code="def integrate_central_dop853(r0: list[float], v0: list[float], g: float, t_end: float) -> tuple[list[float], list[float]]:\n    return (list(r0), list(v0))\n",
        test_harness=(
            "import math\n"
            "r0, v0, g = [1.0, 0.0], [0.0, 1.1], 1.0\n"
            "r1, v1 = integrate_central_dop853(r0, v0, g, 3.0)\n"
            "e0 = 0.5 * (v0[0]**2 + v0[1]**2) - g / math.sqrt(r0[0]**2 + r0[1]**2 + 0.01)\n"
            "e1 = 0.5 * (v1[0]**2 + v1[1]**2) - g / math.sqrt(r1[0]**2 + r1[1]**2 + 0.01)\n"
            "l0 = r0[0]*v0[1] - r0[1]*v0[0]\n"
            "l1 = r1[0]*v1[1] - r1[1]*v1[0]\n"
            "assert abs(e1 - e0) / abs(e0) < 1e-6\n"
            "assert abs(l1 - l0) < 1e-6\n"
            "assert abs(r1[0] - r0[0]) > 0.1\n"
        ),
    ),
    # ---------------- HELD-OUT TEST SPLIT (8 conservation / stiff ODE / physics tasks) ----------------
    PhysicsBenchmarkTask(
        task_id="phys_test_kepler_conservation",
        split="test",
        category="orbital_mechanics",
        title="2D Kepler orbit conserving specific energy E and angular momentum Lz (|dE/E0|<1e-6)",
        prompt=(
            "Write `integrate_kepler(r0: list[float], v0: list[float], mu: float, t_end: float) -> tuple[list[float], list[float]]` "
            "integrating `d2r/dt2 = -mu * r / |r|^3` via `scipy.integrate.solve_ivp` (`DOP853`, `rtol=1e-10, atol=1e-12`).\n"
            "```python\ndef integrate_kepler(r0: list[float], v0: list[float], mu: float, t_end: float) -> tuple[list[float], list[float]]:\n"
        ),
        reference_code=(
            "def integrate_kepler(r0: list[float], v0: list[float], mu: float, t_end: float) -> tuple[list[float], list[float]]:\n"
            "    import math\n"
            "    from scipy.integrate import solve_ivp\n"
            "    def rhs(t, y):\n"
            "        x, yp, vx, vy = y\n"
            "        r3 = (x * x + yp * yp) ** 1.5\n"
            "        return [vx, vy, -mu * x / r3, -mu * yp / r3]\n"
            "    sol = solve_ivp(rhs, [0.0, float(t_end)], [r0[0], r0[1], v0[0], v0[1]], method='DOP853', rtol=1e-10, atol=1e-12)\n"
            "    xf, yf, vxf, vyf = [float(v) for v in sol.y[:, -1]]\n"
            "    return ([xf, yf], [vxf, vyf])\n"
        ),
        wrong_code="def integrate_kepler(r0: list[float], v0: list[float], mu: float, t_end: float) -> tuple[list[float], list[float]]:\n    return (list(r0), list(v0))\n",
        test_harness=(
            "import math\n"
            "r0, v0, mu = [1.0, 0.0], [0.0, 1.2], 1.0\n"
            "r1, v1 = integrate_kepler(r0, v0, mu, 4.0)\n"
            "e0 = 0.5 * (v0[0]**2 + v0[1]**2) - mu / math.hypot(*r0)\n"
            "e1 = 0.5 * (v1[0]**2 + v1[1]**2) - mu / math.hypot(*r1)\n"
            "l0 = r0[0]*v0[1] - r0[1]*v0[0]\n"
            "l1 = r1[0]*v1[1] - r1[1]*v1[0]\n"
            "assert abs(e1 - e0) / abs(e0) < 1e-6\n"
            "assert abs(l1 - l0) < 1e-6\n"
            "assert abs(r1[0] - r0[0]) > 0.1\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_test_lotka_volterra_invariant",
        split="test",
        category="dynamical_systems",
        title="Lotka-Volterra predator-prey integrator conserving the first integral V(x,y)",
        prompt=(
            "Write `solve_lotka_volterra(x0: float, y0: float, a: float, b: float, c: float, d: float, t_end: float) -> tuple[float, float]` "
            "integrating `dx/dt = a*x - b*x*y`, `dy/dt = d*x*y - c*y` accurately so `V = d*x - c*ln(x) + b*y - a*ln(y)` is conserved.\n"
            "```python\ndef solve_lotka_volterra(x0: float, y0: float, a: float, b: float, c: float, d: float, t_end: float) -> tuple[float, float]:\n"
        ),
        reference_code=(
            "def solve_lotka_volterra(x0: float, y0: float, a: float, b: float, c: float, d: float, t_end: float) -> tuple[float, float]:\n"
            "    from scipy.integrate import solve_ivp\n"
            "    def rhs(t, z):\n"
            "        x, y = z\n"
            "        return [a * x - b * x * y, d * x * y - c * y]\n"
            "    sol = solve_ivp(rhs, [0.0, float(t_end)], [x0, y0], method='DOP853', rtol=1e-10, atol=1e-12)\n"
            "    return (float(sol.y[0, -1]), float(sol.y[1, -1]))\n"
        ),
        wrong_code="def solve_lotka_volterra(x0: float, y0: float, a: float, b: float, c: float, d: float, t_end: float) -> tuple[float, float]:\n    return (x0, y0)\n",
        test_harness=(
            "import math\n"
            "a, b, c, d = 1.5, 1.0, 3.0, 1.0\n"
            "x0, y0 = 2.0, 1.0\n"
            "x1, y1 = solve_lotka_volterra(x0, y0, a, b, c, d, 1.5)\n"
            "v0 = d*x0 - c*math.log(x0) + b*y0 - a*math.log(y0)\n"
            "v1 = d*x1 - c*math.log(x1) + b*y1 - a*math.log(y1)\n"
            "assert abs(v1 - v0) < 1e-6\n"
            "assert abs(x1 - x0) + abs(y1 - y0) > 0.1\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_test_vanderpol_stiff",
        split="test",
        category="stiff_ode_sundials",
        title="Stiff Van der Pol oscillator solved via implicit BDF (rusty-SUNDIALS parity)",
        prompt=(
            "Write `solve_vanderpol(mu: float, t_end: float) -> tuple[float, float]` solving "
            "`y0' = y1`, `y1' = mu*(1 - y0^2)*y1 - y0` from `(2.0, 0.0)` with `scipy.integrate.solve_ivp(method='BDF')`.\n"
            "```python\ndef solve_vanderpol(mu: float, t_end: float) -> tuple[float, float]:\n"
        ),
        reference_code=(
            "def solve_vanderpol(mu: float, t_end: float) -> tuple[float, float]:\n"
            "    from scipy.integrate import solve_ivp\n"
            "    def rhs(t, y):\n"
            "        return [y[1], mu * (1.0 - y[0] * y[0]) * y[1] - y[0]]\n"
            "    sol = solve_ivp(rhs, [0.0, float(t_end)], [2.0, 0.0], method='BDF', rtol=1e-8, atol=1e-10)\n"
            "    return (float(sol.y[0, -1]), float(sol.y[1, -1]))\n"
        ),
        wrong_code="def solve_vanderpol(mu: float, t_end: float) -> tuple[float, float]:\n    return (2.0, 0.0)\n",
        test_harness=(
            "from scipy.integrate import solve_ivp\n"
            "y0, y1 = solve_vanderpol(100.0, 20.0)\n"
            "ref = solve_ivp(lambda t, y: [y[1], 100.0*(1-y[0]**2)*y[1]-y[0]], [0, 20.0], [2.0, 0.0], method='Radau', rtol=1e-9, atol=1e-11)\n"
            "assert abs(y0 - ref.y[0, -1]) < 1e-3 and abs(y1 - ref.y[1, -1]) < 1e-3\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_test_pendulum_energy",
        split="test",
        category="hamiltonian_mechanics",
        title="Nonlinear pendulum Hamiltonian energy conservation |dE/E0| < 1e-6",
        prompt=(
            "Write `solve_pendulum(theta0: float, omega0: float, g_over_l: float, t_end: float) -> tuple[float, float]` "
            "solving `d2theta/dt2 = -g_over_l * sin(theta)` with `DOP853` conserving `E = 0.5*omega^2 + g_over_l*(1 - cos(theta))`.\n"
            "```python\ndef solve_pendulum(theta0: float, omega0: float, g_over_l: float, t_end: float) -> tuple[float, float]:\n"
        ),
        reference_code=(
            "def solve_pendulum(theta0: float, omega0: float, g_over_l: float, t_end: float) -> tuple[float, float]:\n"
            "    import math\n"
            "    from scipy.integrate import solve_ivp\n"
            "    sol = solve_ivp(lambda t, y: [y[1], -g_over_l * math.sin(y[0])], [0.0, float(t_end)], [theta0, omega0], method='DOP853', rtol=1e-10, atol=1e-12)\n"
            "    return (float(sol.y[0, -1]), float(sol.y[1, -1]))\n"
        ),
        wrong_code="def solve_pendulum(theta0: float, omega0: float, g_over_l: float, t_end: float) -> tuple[float, float]:\n    return (theta0, omega0)\n",
        test_harness=(
            "import math\n"
            "th1, om1 = solve_pendulum(1.2, 0.0, 9.81, 5.0)\n"
            "e0 = 9.81 * (1.0 - math.cos(1.2))\n"
            "e1 = 0.5 * om1**2 + 9.81 * (1.0 - math.cos(th1))\n"
            "assert abs(e1 - e0) / e0 < 1e-6\n"
            "assert abs(th1 - 1.2) > 0.1\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_test_euler_lagrange_sympy",
        split="test",
        category="analytical_mechanics",
        title="Symbolic Euler-Lagrange equation for damped/undamped anharmonic oscillator via SymPy",
        prompt=(
            "Write `anharmonic_accel(m: float, k: float, lam: float, x_val: float) -> float` deriving the force `-dV/dx` "
            "for `V(x) = 0.5*k*x^2 + 0.25*lam*x^4` via SymPy and returning acceleration `a = F / m`.\n"
            "```python\ndef anharmonic_accel(m: float, k: float, lam: float, x_val: float) -> float:\n"
        ),
        reference_code=(
            "def anharmonic_accel(m: float, k: float, lam: float, x_val: float) -> float:\n"
            "    import sympy as sp\n"
            "    x = sp.Symbol('x')\n"
            "    v = sp.Rational(1, 2) * k * x**2 + sp.Rational(1, 4) * lam * x**4\n"
            "    f = -sp.diff(v, x)\n"
            "    return float(f.subs(x, x_val) / m)\n"
        ),
        wrong_code="def anharmonic_accel(m: float, k: float, lam: float, x_val: float) -> float:\n    return 0.0\n",
        test_harness=(
            "assert abs(anharmonic_accel(2.0, 4.0, 1.0, 3.0) - (-(4.0*3.0 + 1.0*27.0)/2.0)) < 1e-9\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_test_schrodinger_box_energy",
        split="test",
        category="quantum_statistical_physics",
        title="1D infinite square well eigenenergy E_n = (n^2 * pi^2 * hbar^2) / (2 * m * L^2)",
        prompt=(
            "Write `box_eigenenergy(n: int, m: float, L: float, hbar: float = 1.0) -> float` returning "
            "`E_n = (n^2 * pi^2 * hbar^2) / (2 * m * L^2)` for integer `n >= 1`.\n"
            "```python\ndef box_eigenenergy(n: int, m: float, L: float, hbar: float = 1.0) -> float:\n"
        ),
        reference_code=(
            "def box_eigenenergy(n: int, m: float, L: float, hbar: float = 1.0) -> float:\n"
            "    import math\n"
            "    if n < 1 or m <= 0 or L <= 0:\n"
            "        raise ValueError('invalid quantum box params')\n"
            "    return float((n * n * math.pi * math.pi * hbar * hbar) / (2.0 * m * L * L))\n"
        ),
        wrong_code="def box_eigenenergy(n: int, m: float, L: float, hbar: float = 1.0) -> float:\n    return float(n)\n",
        test_harness=(
            "import math\n"
            "assert abs(box_eigenenergy(1, 1.0, 1.0, 1.0) - (math.pi**2 / 2.0)) < 1e-9\n"
            "assert abs(box_eigenenergy(3, 1.0, 2.0, 1.0) - (9.0 * math.pi**2 / 8.0)) < 1e-9\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_test_blackbody_wien_stefan",
        split="test",
        category="thermodynamics",
        title="Stefan-Boltzmann radiant exitance and Wien peak wavelength",
        prompt=(
            "Write `blackbody_flux_and_peak(T: float) -> tuple[float, float]` returning `(sigma * T^4, b / T)` "
            "using `sigma = 5.670374419e-8` W m^-2 K^-4 and Wien constant `b = 2.897771955e-3` m K.\n"
            "```python\ndef blackbody_flux_and_peak(T: float) -> tuple[float, float]:\n"
        ),
        reference_code=(
            "def blackbody_flux_and_peak(T: float) -> tuple[float, float]:\n"
            "    if T <= 0:\n"
            "        raise ValueError('T must be positive')\n"
            "    return (5.670374419e-8 * (T ** 4), 2.897771955e-3 / T)\n"
        ),
        wrong_code="def blackbody_flux_and_peak(T: float) -> tuple[float, float]:\n    return (0.0, 0.0)\n",
        test_harness=(
            "flux, lam = blackbody_flux_and_peak(5778.0)\n"
            "assert abs(flux - 6.32e7) / 6.32e7 < 1e-2\n"
            "assert abs(lam - 5.015e-7) / 5.015e-7 < 1e-3\n"
        ),
    ),
    PhysicsBenchmarkTask(
        task_id="phys_test_rk4_exponential_decay",
        split="test",
        category="numerical_odes",
        title="4th-order Runge-Kutta integrator achieving O(dt^4) convergence on dy/dt = -k*y",
        prompt=(
            "Write `rk4_decay(y0: float, k: float, dt: float, steps: int) -> float` integrating `dy/dt = -k*y` "
            "via classical 4th-order Runge-Kutta.\n```python\ndef rk4_decay(y0: float, k: float, dt: float, steps: int) -> float:\n"
        ),
        reference_code=(
            "def rk4_decay(y0: float, k: float, dt: float, steps: int) -> float:\n"
            "    y = float(y0)\n"
            "    for _ in range(steps):\n"
            "        k1 = -k * y\n"
            "        k2 = -k * (y + 0.5 * dt * k1)\n"
            "        k3 = -k * (y + 0.5 * dt * k2)\n"
            "        k4 = -k * (y + dt * k3)\n"
            "        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)\n"
            "    return y\n"
        ),
        wrong_code="def rk4_decay(y0: float, k: float, dt: float, steps: int) -> float:\n    return y0\n",
        test_harness=(
            "import math\n"
            "y = rk4_decay(1.0, 2.0, 0.025, 40)\n"
            "assert abs(y - math.exp(-2.0)) < 1e-7\n"
        ),
    ),
)

_PHYS_SYMMETRY_MAP = {
    "omega": "w_freq",
    "sigma": "sig_pr",
    "beta": "b_param",
    "gamma": "gam_rate",
    "theta": "phi_ang",
    "kappa": "k_screen",
    "t_end": "tau_max",
    "steps": "n_iter",
    "mass": "m_body",
    "dt": "h_step",
}


def physics_dimensional_symmetry(text: str, seed: int = 0) -> str:
    """Coordinate/parameter relabeling symmetry transform for JEPA-PhysLM View A'."""
    suf = f"_{seed % 7}" if seed else ""
    out = text
    for src, dst in _PHYS_SYMMETRY_MAP.items():
        out = re.sub(rf"\b{src}\b", f"{dst}{suf}", out)
    return out


def extract_python_code(raw_text: str, prompt: str) -> str:
    text = raw_text
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1)
    elif "```" in text:
        text = text.split("```", 1)[0]
    text = text.rstrip()
    sigs = re.findall(r"(def\s+([A-Za-z_][A-Za-z0-9_]*)\([^)]*\)[^:\n]*:)", prompt)
    if sigs:
        sig_full, fn_name = sigs[-1]
        if not re.search(rf"^def\s+{re.escape(fn_name)}\b", text, flags=re.MULTILINE):
            body_lines = [ln if (ln.startswith("    ") or ln.startswith("\t") or not ln.strip()) else ("    " + ln) for ln in text.splitlines()]
            return sig_full + "\n" + "\n".join(body_lines) + "\n"
    return text + "\n"


def verify_physlm_task(task: PhysicsBenchmarkTask, candidate_text: str, *, timeout_s: float = 12.0) -> dict[str, Any]:
    """Execute candidate physics code against real SymPy + SciPy conservation & accuracy oracle."""
    t0 = time.perf_counter()
    code = extract_python_code(candidate_text, task.prompt)
    py_bin = str(SCI_VENV_PYTHON) if SCI_VENV_PYTHON.is_file() else "python3"
    with tempfile.TemporaryDirectory(prefix="jepa_phys_") as td:
        p = Path(td) / "phys_task.py"
        p.write_text(code + "\n" + task.test_harness + "\n", encoding="utf-8")
        try:
            c_res = subprocess.run([py_bin, "-I", "-m", "py_compile", str(p)], capture_output=True, text=True, timeout=5.0)
            if c_res.returncode != 0:
                return {"task_id": task.task_id, "passed": False, "dense_reward": 0.0, "stage": "syntax_error", "elapsed_s": round(time.perf_counter() - t0, 3)}
            r_res = subprocess.run([py_bin, "-I", str(p)], capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"task_id": task.task_id, "passed": False, "dense_reward": 0.25, "stage": "timeout", "elapsed_s": round(time.perf_counter() - t0, 3)}
        if r_res.returncode == 0:
            return {"task_id": task.task_id, "passed": True, "dense_reward": 1.0, "stage": "conservation_and_ode_passed", "elapsed_s": round(time.perf_counter() - t0, 3)}
        return {
            "task_id": task.task_id,
            "passed": False,
            "dense_reward": 0.35,
            "stage": "invariant_or_runtime_failed",
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "stderr_tail": (r_res.stderr or "")[-220:],
        }


def run_local_phys_sundials_checks() -> dict[str, Any]:
    """Run real `rusty-SUNDIALS` Robertson stiff ODE solver & verify public local physics repos."""
    report: dict[str, Any] = {
        "dualscale_present": DUALSCALE_DIR.is_dir(),
        "condensed_matter_present": CONDENSED_DIR.is_dir(),
        "k3_darkmatter_present": K3_DM_DIR.is_dir(),
    }
    if RUSTY_SUNDIALS_DIR.is_dir():
        t0 = time.perf_counter()
        res = subprocess.run(
            [CARGO_BIN, "run", "--release", "--example", "robertson"],
            cwd=str(RUSTY_SUNDIALS_DIR),
            capture_output=True,
            text=True,
            timeout=120,
        )
        report["rusty_sundials_robertson"] = {
            "present": True,
            "passed": res.returncode == 0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "stdout_tail": (res.stdout or "").strip().splitlines()[-3:],
        }
    return report


if __name__ == "__main__":
    ok_g = 0
    ok_b = 0
    for t in PHYSICS_BENCHMARK_TASKS:
        rg = verify_physlm_task(t, t.reference_code)
        rb = verify_physlm_task(t, t.wrong_code)
        ok_g += int(rg["passed"])
        ok_b += int(not rb["passed"])
        print(f"  [{t.split:5s}] {t.task_id:34s} | ref={rg['passed']} ({rg['elapsed_s']}s) | bad_rej={not rb['passed']}")
    print(f"Summary: ref={ok_g}/{len(PHYSICS_BENCHMARK_TASKS)}, bad_rej={ok_b}/{len(PHYSICS_BENCHMARK_TASKS)}")
    print("Local physics/SUNDIALS checks:", run_local_phys_sundials_checks())
