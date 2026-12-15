# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Certified JEPA-X World-Model Pruning, Exact-Law Pre-Filtering, and E8 Cell Rollout Caching.

Implements the four JEPA-X world-model upgrades derived from the E8 / frustration bridge:
  1. Stage 0 Exact-Law Pre-Filter (zero-learning deterministic rejection before any neural surrogate):
     - Exact rational harmonic Hamiltonian H(q, p) = (q^2 + p^2) / 2.
     - CHALLENGE-X3 elastoplastic Clausius-Duhem dissipation (dw_pl >= 0) and momentum conservation
       via `hivemind.jepa.crash_elastoplastic_oracle.audit_crash_trajectory_invariants`.
     - Pollen Robotics Reachy Mini 9-DoF non-clamping Control Barrier Function (CBF) envelopes
       via `hivemind.jepa.reachy_mini_jepa.compute_reachy_cbf_margins`.
  2. Sound Interval Bound Propagation (IBP) & Spectral-Norm Lipschitz Certification for compact
     PyTorch JEPA energy heads and latent predictors (including `ReachyMiniJEPAWorldModel`):
     - Outward-rounded IEEE-754 interval propagation through Linear, ReLU, Tanh, Sigmoid, GELU,
       SiLU, and Identity layers, plus certified global Lipschitz constant L = prod_k ||W_k||_2 * L_act.
     - Uniform surrogate error certification epsilon_cert on bounded compact domains via grid +
       Lipschitz triangle-inequality covering bound (explicitly noting OOD/dimensionality limits).
  3. Certified Interval Branch Pruner:
     - Prunes a candidate branch iff the certified surrogate interval [H_hat_lo - eps, H_hat_hi + eps]
       is strictly disjoint from the physically valid window [E0 - tol, E0 + tol].
     - Guarantees 0 false rejections whenever eps is sound, with explicit negative-control checks.
  4. E8 Voronoi-Cell Trajectory Clustering & Certified Rollout Cache:
     - Quantizes R^(8k) latent states (exact 8x8 blocks on Reachy Mini's 64D latent space) onto
       s * E8^k using `hivemind.compress.lattice_quantizer.nearest_e8`.
     - Because R_cov(E8) = 1.0 (29.3% tighter than Z^8's sqrt(2)), same-cell states satisfy
       ||x - y||_2 <= 2 * s * sqrt(k), giving ||f^t(x) - f^t(y)||_2 <= L^t * 2 * s * sqrt(k)
       for L-Lipschitz dynamics f.
     - Reuses cached rollout verdicts ONLY when the certified margin exceeds the propagated bound;
       otherwise transparently falls back to exact rollout (honest about high-dim / large-L limits).
  5. Margin-Enforced JEPA Energy Training Loss:
     - Hinged valid-vs-trap energy loss enforcing separation > 2 * eps_target in training
       (explicit caveat: in-distribution margin improves prune efficiency, not OOD soundness).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hivemind.compress.certified_lattice_bridge import Interval, interval_l2_norm
from hivemind.compress.lattice_quantizer import nearest_e8
from hivemind.jepa.crash_elastoplastic_oracle import audit_crash_trajectory_invariants
from hivemind.jepa.reachy_mini_jepa import compute_reachy_cbf_margins

# Exact analytical global Lipschitz upper bounds for common PyTorch activations:
#   - GELU'(x) attains its global maximum ~= 1.128903 at x ~= 1.08876 (< 1.13).
#   - SiLU'(x) attains its global maximum ~= 1.099840 at x ~= 2.39936 (< 1.10).
_ACTIVATION_LIPSCHITZ_UPPER: dict[type[nn.Module], float] = {
    nn.ReLU: 1.0,
    nn.Tanh: 1.0,
    nn.Identity: 1.0,
    nn.Sigmoid: 0.25,
    nn.GELU: 1.13,
    nn.SiLU: 1.10,
}

# Exact unimodal global minimum locations for GELU and SiLU (for sound non-monotone IBP).
_GELU_MIN_X: float = -0.751791524115
_GELU_MIN_Y_LOWER: float = -0.1700405  # true min ~= -0.170040427 (strict lower bound)
_SILU_MIN_X: float = -1.278464542761
_SILU_MIN_Y_LOWER: float = -0.2784646  # true min ~= -0.278464543 (strict lower bound)


def _rd_down_arr(x: np.ndarray) -> np.ndarray:
    return np.nextafter(x, -np.inf)


def _rd_up_arr(x: np.ndarray) -> np.ndarray:
    return np.nextafter(x, np.inf)


# ---------------------------------------------------------------------------
# 1. Stage 0 Exact-Law Pre-Filter (Zero-Learning Deterministic Gate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExactLawCheckResult:
    """Deterministic Stage-0 exact physical law audit outcome."""

    law_name: str
    passed: bool
    margin: float
    details: dict[str, Any]
    stage: str = "stage0_exact_law"


class ExactPhysicalLawPreFilter:
    """Deterministic pre-filter rejecting physically impossible branches before learned surrogates."""

    @staticmethod
    def check_harmonic_energy_rational(
        q: Fraction,
        p: Fraction,
        target_e0: Fraction,
        *,
        tol: Fraction = Fraction(0),
    ) -> ExactLawCheckResult:
        """Exact rational check of harmonic Hamiltonian H(q, p) = (q^2 + p^2) / 2 against target_e0."""
        if tol < 0:
            raise ValueError("tol must be >= 0")
        energy = (q * q + p * p) / 2
        dev = abs(energy - target_e0)
        passed = dev <= tol
        margin = float(tol - dev)
        return ExactLawCheckResult(
            law_name="harmonic_hamiltonian_exact_rational",
            passed=passed,
            margin=margin,
            details={
                "energy_exact": str(energy),
                "target_e0_exact": str(target_e0),
                "deviation_exact": str(dev),
            },
        )

    @staticmethod
    def check_crash_elastoplastic_trajectory(
        traj: dict[str, Any],
        *,
        momentum_tol: float = 1e-8,
        energy_rel_tol: float = 2e-3,
        require_plastic_yield: bool = False,
    ) -> ExactLawCheckResult:
        """Exact Clausius-Duhem dissipation (dw_pl >= 0), momentum, and energy balance pre-filter."""
        audit = audit_crash_trajectory_invariants(
            traj,
            momentum_tol=momentum_tol,
            energy_rel_tol=energy_rel_tol,
            require_plastic_yield=require_plastic_yield,
        )
        margin = min(
            momentum_tol - float(audit["max_momentum_drift"]),
            float(audit["min_step_plastic_dissipation"]) + 1e-12,
            energy_rel_tol - float(audit["max_rel_energy_error"]),
        )
        return ExactLawCheckResult(
            law_name="crash_clausius_duhem_and_momentum",
            passed=bool(audit["passed"]),
            margin=float(margin),
            details=audit,
        )

    @staticmethod
    def check_reachy_mini_cbf_envelope(
        q: np.ndarray,
        *,
        min_margin_threshold: float = 0.0,
    ) -> ExactLawCheckResult:
        """Exact 9-DoF Reachy Mini Stewart-Gough & neck/antenna non-clamping CBF envelope check."""
        margins = compute_reachy_cbf_margins(q)
        min_m = float(margins["min_margin"])
        return ExactLawCheckResult(
            law_name="reachy_mini_non_clamping_cbf",
            passed=bool(min_m >= min_margin_threshold),
            margin=float(min_m - min_margin_threshold),
            details=margins,
        )


# ---------------------------------------------------------------------------
# 2. Sound PyTorch MLP Interval Bound Propagation & Spectral Lipschitz Bound
# ---------------------------------------------------------------------------


def _iter_layers(module: nn.Module) -> list[nn.Module]:
    if isinstance(module, nn.Sequential):
        return list(module.children())
    return [module]


@torch.no_grad()
def compute_linear_spectral_norm_upper(weight: torch.Tensor) -> float:
    """Outward-rounded upper bound on the L2 operator norm ||W||_2 via float64 SVD."""
    w64 = weight.detach().cpu().to(torch.float64)
    if w64.ndim != 2 or w64.numel() == 0:
        raise ValueError("weight must be a non-empty 2D tensor")
    smax = float(torch.linalg.svdvals(w64).max().item())
    # Conservative 1e-12 relative guard + 2 ULP outward rounding covers LAPACK SVD accuracy.
    upper = smax * (1.0 + 1e-12)
    return float(math.nextafter(math.nextafter(upper, math.inf), math.inf))


@torch.no_grad()
def compute_mlp_lipschitz_upper_bound(module: nn.Module) -> float:
    """Certified global L2 Lipschitz upper bound L = prod_k ||W_k||_2 * L_act for a PyTorch MLP."""
    lip = Interval(1.0, 1.0)
    for layer in _iter_layers(module):
        if isinstance(layer, nn.Linear):
            norm_ub = compute_linear_spectral_norm_upper(layer.weight)
            lip = lip * Interval(0.0, norm_ub)
        elif type(layer) in _ACTIVATION_LIPSCHITZ_UPPER:
            lip = lip * Interval(0.0, _ACTIVATION_LIPSCHITZ_UPPER[type(layer)])
        else:
            raise TypeError(f"Unsupported layer type for Lipschitz certification: {type(layer).__name__}")
    return lip.hi


def _gelu_np(x: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(x.astype(np.float64))
    return F.gelu(t).numpy().astype(np.float64)


def _silu_np(x: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(x.astype(np.float64))
    return F.silu(t).numpy().astype(np.float64)


@torch.no_grad()
def propagate_mlp_intervals(
    module: nn.Module,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sound outward-rounded Interval Bound Propagation (IBP) through a PyTorch MLP.

    Accepts 1D `[in_dim]` or 2D `[batch, in_dim]` finite arrays with `lo <= hi` and returns
    outward-rounded `(out_lo, out_hi)` enclosing `module(x)` for every `x` in `[lo, hi]`.
    """
    cur_lo = np.asarray(lo, dtype=np.float64)
    cur_hi = np.asarray(hi, dtype=np.float64)
    if cur_lo.shape != cur_hi.shape or cur_lo.ndim not in (1, 2):
        raise ValueError("lo and hi must be 1D or 2D arrays with matching shapes")
    if not (bool(np.all(np.isfinite(cur_lo))) and bool(np.all(np.isfinite(cur_hi)))):
        raise ValueError("lo and hi must be finite")
    if bool(np.any(cur_lo > cur_hi)):
        raise ValueError("lo must be <= hi elementwise")

    squeeze = cur_lo.ndim == 1
    if squeeze:
        cur_lo = cur_lo[None, :]
        cur_hi = cur_hi[None, :]

    for layer in _iter_layers(module):
        if isinstance(layer, nn.Linear):
            w = layer.weight.detach().cpu().to(torch.float64).numpy()
            w_pos = np.maximum(w, 0.0)
            w_neg = np.minimum(w, 0.0)
            in_dim = w.shape[1]
            # Standard linear IBP with explicit dot-product FP rounding error guard:
            # |fl(w.x) - w.x| <= (in_dim + 2) * eps_f64 * (|w| . max(|lo|, |hi|)).
            next_lo = cur_lo @ w_pos.T + cur_hi @ w_neg.T
            next_hi = cur_hi @ w_pos.T + cur_lo @ w_neg.T
            if layer.bias is not None:
                b = layer.bias.detach().cpu().to(torch.float64).numpy()[None, :]
                next_lo = next_lo + b
                next_hi = next_hi + b
            abs_x = np.maximum(np.abs(cur_lo), np.abs(cur_hi))
            mag = abs_x @ np.abs(w).T + (np.abs(layer.bias.detach().cpu().to(torch.float64).numpy())[None, :] if layer.bias is not None else 0.0)
            fp_guard = (in_dim + 4) * np.finfo(np.float64).eps * np.maximum(mag, 1.0)
            cur_lo = _rd_down_arr(next_lo - fp_guard)
            cur_hi = _rd_up_arr(next_hi + fp_guard)
        elif isinstance(layer, nn.ReLU):
            cur_lo = np.maximum(cur_lo, 0.0)
            cur_hi = np.maximum(cur_hi, 0.0)
        elif isinstance(layer, nn.Tanh):
            cur_lo = _rd_down_arr(np.tanh(cur_lo))
            cur_hi = _rd_up_arr(np.tanh(cur_hi))
        elif isinstance(layer, nn.Sigmoid):
            cur_lo = _rd_down_arr(1.0 / (1.0 + np.exp(-cur_lo)))
            cur_hi = _rd_up_arr(1.0 / (1.0 + np.exp(-cur_hi)))
        elif isinstance(layer, nn.Identity):
            continue
        elif isinstance(layer, nn.GELU):
            y_lo = _gelu_np(cur_lo)
            y_hi = _gelu_np(cur_hi)
            contains_min = (cur_lo <= _GELU_MIN_X) & (cur_hi >= _GELU_MIN_X)
            out_lo = np.minimum(y_lo, y_hi)
            out_lo = np.where(contains_min, np.minimum(out_lo, _GELU_MIN_Y_LOWER), out_lo)
            out_hi = np.maximum(y_lo, y_hi)
            cur_lo = _rd_down_arr(out_lo - 1e-12)
            cur_hi = _rd_up_arr(out_hi + 1e-12)
        elif isinstance(layer, nn.SiLU):
            y_lo = _silu_np(cur_lo)
            y_hi = _silu_np(cur_hi)
            contains_min = (cur_lo <= _SILU_MIN_X) & (cur_hi >= _SILU_MIN_X)
            out_lo = np.minimum(y_lo, y_hi)
            out_lo = np.where(contains_min, np.minimum(out_lo, _SILU_MIN_Y_LOWER), out_lo)
            out_hi = np.maximum(y_lo, y_hi)
            cur_lo = _rd_down_arr(out_lo - 1e-12)
            cur_hi = _rd_up_arr(out_hi + 1e-12)
        else:
            raise TypeError(f"Unsupported layer type for IBP: {type(layer).__name__}")

    if squeeze:
        return cur_lo[0], cur_hi[0]
    return cur_lo, cur_hi


@dataclass(frozen=True)
class SurrogateErrorCertificate:
    """Certified uniform error bound |H_hat(x) - H(x)| <= eps_cert on a compact box [box_lo, box_hi]."""

    epsilon_cert: float
    max_grid_residual: float
    lipschitz_discretization_slack: float
    surrogate_lipschitz_upper: float
    exact_lipschitz_upper: float
    grid_covering_radius: float
    n_grid_points: int
    domain_box_lo: tuple[float, ...]
    domain_box_hi: tuple[float, ...]


@torch.no_grad()
def certify_surrogate_error_on_compact_box(
    surrogate_mlp: nn.Module,
    exact_fn: Callable[[np.ndarray], np.ndarray],
    box_lo: Sequence[float],
    box_hi: Sequence[float],
    *,
    exact_lipschitz_upper: float,
    grid_points_per_dim: int = 41,
) -> SurrogateErrorCertificate:
    """Certify uniform surrogate error |H_hat(x) - H(x)| <= eps_cert over a compact box.

    By the triangle inequality, if every x in [box_lo, box_hi] lies within Euclidean distance
    r_grid of a grid center g in G, then:
        |H_hat(x) - H(x)| <= max_{g in G} |H_hat(g) - H(g)| + (L_hat + L_exact) * r_grid.
    Honest scope: practical in low/moderate dimensions (or low-dim invariant projections); does
    not circumvent the curse of dimensionality for unprojected high-dimensional LLM latents.
    """
    lo_arr = np.asarray(box_lo, dtype=np.float64)
    hi_arr = np.asarray(box_hi, dtype=np.float64)
    if lo_arr.ndim != 1 or lo_arr.shape != hi_arr.shape or lo_arr.size == 0:
        raise ValueError("box_lo and box_hi must be non-empty 1D sequences with matching length")
    if bool(np.any(lo_arr >= hi_arr)):
        raise ValueError("box_lo must be strictly less than box_hi in every dimension")
    if isinstance(grid_points_per_dim, bool) or grid_points_per_dim < 2:
        raise ValueError("grid_points_per_dim must be >= 2")
    if exact_lipschitz_upper < 0.0 or not math.isfinite(exact_lipschitz_upper):
        raise ValueError("exact_lipschitz_upper must be finite and >= 0")

    dim = lo_arr.size
    steps = (hi_arr - lo_arr) / float(grid_points_per_dim)
    # Cell centers cover every point in the box within half-diagonal r_grid = 0.5 * ||steps||_2.
    axes = [lo_arr[i] + (np.arange(grid_points_per_dim, dtype=np.float64) + 0.5) * steps[i] for i in range(dim)]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, dim)

    # Evaluate exact_fn and surrogate_mlp (using IBP on point intervals for float64 soundness).
    exact_vals = np.asarray(exact_fn(mesh), dtype=np.float64).reshape(-1)
    surr_lo, surr_hi = propagate_mlp_intervals(surrogate_mlp, mesh, mesh)
    surr_lo = surr_lo.reshape(-1)
    surr_hi = surr_hi.reshape(-1)
    max_res = float(np.max(np.maximum(np.abs(surr_lo - exact_vals), np.abs(surr_hi - exact_vals))))

    lip_surr = compute_mlp_lipschitz_upper_bound(surrogate_mlp)
    r_grid_sq = Interval(0.0, 0.0)
    for step_i in steps.tolist():
        half_step = Interval.point(step_i).div_positive(Interval.point(2.0))
        r_grid_sq = r_grid_sq + half_step.square()
    r_grid_iv = r_grid_sq.sqrt()

    lip_sum_iv = Interval.point(lip_surr) + Interval.point(float(exact_lipschitz_upper))
    slack_iv = lip_sum_iv * r_grid_iv
    eps_iv = Interval.point(max_res) + slack_iv

    return SurrogateErrorCertificate(
        epsilon_cert=eps_iv.hi,
        max_grid_residual=max_res,
        lipschitz_discretization_slack=slack_iv.hi,
        surrogate_lipschitz_upper=lip_surr,
        exact_lipschitz_upper=float(exact_lipschitz_upper),
        grid_covering_radius=r_grid_iv.hi,
        n_grid_points=int(mesh.shape[0]),
        domain_box_lo=tuple(float(v) for v in lo_arr),
        domain_box_hi=tuple(float(v) for v in hi_arr),
    )


# ---------------------------------------------------------------------------
# 3. Certified Interval Branch Pruner (0 False Rejections Guarantee)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BranchPruningAudit:
    """Summary of certified interval branch pruning across a batch of candidates."""

    n_branches: int
    n_valid: int
    n_pruned: int
    n_escalated: int
    false_rejections: int
    pruned_fraction: float
    epsilon_used: float
    certified_zero_false_rejections: bool


class CertifiedJepaBranchPruner:
    """Prunes physically impossible branches iff |H_hat - E0| > eps_cert + target_tol."""

    def __init__(self, target_e0: float, epsilon_cert: float, *, target_tol: float = 0.0) -> None:
        if not math.isfinite(target_e0):
            raise ValueError("target_e0 must be finite")
        if epsilon_cert < 0.0 or not math.isfinite(epsilon_cert):
            raise ValueError("epsilon_cert must be finite and >= 0")
        if target_tol < 0.0 or not math.isfinite(target_tol):
            raise ValueError("target_tol must be finite and >= 0")
        self.target_e0 = float(target_e0)
        self.epsilon_cert = float(epsilon_cert)
        self.target_tol = float(target_tol)
        self.target_window = Interval(
            math.nextafter(self.target_e0 - self.target_tol, -math.inf) if self.target_tol > 0 else self.target_e0,
            math.nextafter(self.target_e0 + self.target_tol, math.inf) if self.target_tol > 0 else self.target_e0,
        )

    def should_prune_interval(self, surrogate_iv: Interval) -> bool:
        """Return True iff the expanded interval [lo - eps, hi + eps] is disjoint from target_window."""
        eps_iv = Interval(-self.epsilon_cert, self.epsilon_cert)
        expanded = surrogate_iv + eps_iv
        return expanded.disjoint_from(self.target_window)

    def should_prune_point(self, surrogate_val: float) -> bool:
        return self.should_prune_interval(Interval.point(surrogate_val))

    def audit_batch(
        self,
        surrogate_values: np.ndarray,
        exact_values: np.ndarray,
    ) -> BranchPruningAudit:
        """Audit prune rate and false rejections against ground-truth exact values."""
        s_arr = np.asarray(surrogate_values, dtype=np.float64).reshape(-1)
        e_arr = np.asarray(exact_values, dtype=np.float64).reshape(-1)
        if s_arr.shape != e_arr.shape or s_arr.size == 0:
            raise ValueError("surrogate_values and exact_values must be non-empty arrays with matching shape")
        valid_mask = np.abs(e_arr - self.target_e0) <= self.target_tol
        pruned_mask = np.array([self.should_prune_point(float(v)) for v in s_arr], dtype=bool)
        false_rej = int(np.sum(pruned_mask & valid_mask))
        n_branches = int(s_arr.size)
        n_pruned = int(np.sum(pruned_mask))
        return BranchPruningAudit(
            n_branches=n_branches,
            n_valid=int(np.sum(valid_mask)),
            n_pruned=n_pruned,
            n_escalated=n_branches - n_pruned,
            false_rejections=false_rej,
            pruned_fraction=float(n_pruned / n_branches),
            epsilon_used=self.epsilon_cert,
            certified_zero_false_rejections=(false_rej == 0),
        )


def run_harmonic_rational_pruning_benchmark(
    *,
    n_branches: int = 4000,
    seed: int = 42,
    eps_divisor: int = 1,
) -> BranchPruningAudit:
    """Exact rational harmonic-oscillator certified pruning benchmark (Document de pont §4 quinquies).

    H(q, p) = (q^2 + p^2) / 2 on [-3, 3]^2 (Q = P = 3), surrogate H_hat = H + (1/50) * q * p
    with exact uniform error eps = (1/50) * 3 * 3 = 9/50.
    Setting `eps_divisor = 1` guarantees 0 false rejections; setting `eps_divisor = 10` acts as
    the negative control detecting violations when the error bound is underestimated.
    """
    if n_branches < 10 or eps_divisor < 1:
        raise ValueError("n_branches must be >= 10 and eps_divisor >= 1")
    rng = np.random.default_rng(seed)
    e0 = Fraction(2, 1)  # H = 2.0
    valid_tol = Fraction(3, 20)  # |H - 2.0| <= 0.15 (~5% valid branches on [-3, 3]^2)
    eps_true = Fraction(9, 50)  # exact (1/50) * Q * P = (1/50) * 3 * 3
    eps_used = eps_true / eps_divisor

    n_valid = 0
    n_pruned = 0
    false_rej = 0

    for _ in range(n_branches):
        q = Fraction(int(rng.integers(-3000, 3001)), 1000)
        p = Fraction(int(rng.integers(-3000, 3001)), 1000)
        h_exact = (q * q + p * p) / 2
        h_hat = h_exact + Fraction(1, 50) * q * p
        is_valid = abs(h_exact - e0) <= valid_tol
        pruned = abs(h_hat - e0) > (eps_used + valid_tol)
        if is_valid:
            n_valid += 1
        if pruned:
            n_pruned += 1
            if is_valid:
                false_rej += 1

    return BranchPruningAudit(
        n_branches=n_branches,
        n_valid=n_valid,
        n_pruned=n_pruned,
        n_escalated=n_branches - n_pruned,
        false_rejections=false_rej,
        pruned_fraction=float(n_pruned / n_branches),
        epsilon_used=float(eps_used),
        certified_zero_false_rejections=(false_rej == 0),
    )


# ---------------------------------------------------------------------------
# 4. E8 Voronoi-Cell Trajectory Clustering & Certified Rollout Cache
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CachedE8Rollout:
    """Cached reference rollout anchored inside a single s * E8^k Voronoi cell."""

    cell_key: tuple[int, ...]
    anchor_state: np.ndarray
    trajectory: np.ndarray  # shape [horizon + 1, dim]
    step_margins: tuple[float, ...]  # signed scalar margin at t = 1..horizon (>0 safe, <0 unsafe)


@dataclass(frozen=True)
class CertifiedRolloutLookup:
    """Result of querying an E8 Voronoi-cell rollout cache for a new state."""

    cache_hit: bool
    reused_safely: bool
    cell_key: tuple[int, ...]
    anchor_distance_upper: float
    cell_diameter_bound: float
    propagated_margin_error_upper: float
    verdict_safe: bool | None
    trajectory: np.ndarray


class E8TrajectoryCellCache:
    """Groups R^(8k) latent/physical states by s * E8^k Voronoi cells with Lipschitz rollout reuse.

    Because E8 has covering radius R_cov(E8) = 1.0 (29.3% tighter than Z^8's sqrt(2)), any two
    states mapping to the same s * E8^k cell satisfy ||x - y||_2 <= 2 * s * sqrt(k). For an
    L-Lipschitz dynamics map f and L_head-Lipschitz safety/energy head, step-t deviation is
    provably bounded by L_head * L^t * ||x - x_anchor||_2 <= L_head * L^t * 2 * s * sqrt(k).
    """

    def __init__(
        self,
        *,
        dim: int,
        scale: float,
        dynamics_lipschitz: float,
        head_lipschitz: float = 1.0,
    ) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError("dim must be an integer >= 1")
        if scale <= 0.0 or not math.isfinite(scale):
            raise ValueError("scale must be positive and finite")
        if dynamics_lipschitz < 0.0 or not math.isfinite(dynamics_lipschitz):
            raise ValueError("dynamics_lipschitz must be finite and >= 0")
        if head_lipschitz < 0.0 or not math.isfinite(head_lipschitz):
            raise ValueError("head_lipschitz must be finite and >= 0")
        self.dim = dim
        self.n_e8_blocks = (dim + 7) // 8
        self.padded_dim = self.n_e8_blocks * 8
        self.scale = float(scale)
        self.dynamics_lipschitz = float(dynamics_lipschitz)
        self.head_lipschitz = float(head_lipschitz)
        self._cells: dict[tuple[int, ...], CachedE8Rollout] = {}
        self.total_queries: int = 0
        self.cell_hits: int = 0
        self.certified_reuses: int = 0
        self.fallbacks_loose_bound: int = 0

    def cell_diameter_bound(self) -> float:
        """Outward-rounded upper bound on 2 * s * sqrt(k) for k E8 blocks (R_cov(E8) = 1)."""
        iv = Interval.point(2.0) * Interval.point(self.scale) * Interval.point(float(self.n_e8_blocks)).sqrt()
        return iv.hi

    def step_deviation_bound(self, step: int, initial_dist_upper: float | None = None) -> float:
        """Outward-rounded upper bound on L^step * d0 (defaults to cell diameter 2*s*sqrt(k))."""
        if step < 0:
            raise ValueError("step must be >= 0")
        d0 = self.cell_diameter_bound() if initial_dist_upper is None else float(initial_dist_upper)
        acc = Interval.point(d0)
        lip_iv = Interval.point(self.dynamics_lipschitz)
        for _ in range(step):
            acc = acc * lip_iv
        return acc.hi

    def quantize_to_e8_cell(self, state: np.ndarray) -> tuple[tuple[int, ...], np.ndarray]:
        """Map `state` in R^dim to its exact E8 integer-doubled cell key and scaled center."""
        vec = np.asarray(state, dtype=np.float64).reshape(-1)
        if vec.size != self.dim or not bool(np.all(np.isfinite(vec))):
            raise ValueError(f"state must be a finite vector of length {self.dim}")
        pad = self.padded_dim - self.dim
        padded = np.concatenate([vec, np.zeros(pad, dtype=np.float64)]) if pad else vec
        rows = padded.reshape(self.n_e8_blocks, 8) / self.scale
        codewords = nearest_e8(rows)
        # Double E8 codewords to exact integers (E8 subset of (1/2) Z^8) for collision-free dict key.
        key = tuple(int(v) for v in np.rint(2.0 * codewords).astype(np.int64).reshape(-1).tolist())
        center = (codewords * self.scale).reshape(-1)[: self.dim]
        return key, center

    def query_or_rollout(
        self,
        state: np.ndarray,
        *,
        horizon: int,
        step_fn: Callable[[np.ndarray], np.ndarray],
        margin_fn: Callable[[np.ndarray], float],
    ) -> CertifiedRolloutLookup:
        """Reuse a cached E8-cell rollout verdict iff the Lipschitz margin bound certifies safety/unsafety."""
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        vec = np.asarray(state, dtype=np.float64).reshape(-1)
        key, _ = self.quantize_to_e8_cell(vec)
        self.total_queries += 1
        diam = self.cell_diameter_bound()

        cached = self._cells.get(key)
        if cached is not None and len(cached.step_margins) >= horizon:
            self.cell_hits += 1
            dist_iv = interval_l2_norm(vec, cached.anchor_state)
            # Check whether EVERY horizon step's cached margin strictly dominates its propagated error.
            max_err = 0.0
            all_certified = True
            all_safe = True
            for t in range(1, horizon + 1):
                state_err_ub = self.step_deviation_bound(t, dist_iv.hi)
                margin_err_ub = (Interval.point(self.head_lipschitz) * Interval.point(state_err_ub)).hi
                if margin_err_ub > max_err:
                    max_err = margin_err_ub
                m_t = cached.step_margins[t - 1]
                if abs(m_t) <= margin_err_ub:
                    all_certified = False
                    break
                if m_t < 0.0:
                    all_safe = False
            if all_certified:
                self.certified_reuses += 1
                return CertifiedRolloutLookup(
                    cache_hit=True,
                    reused_safely=True,
                    cell_key=key,
                    anchor_distance_upper=dist_iv.hi,
                    cell_diameter_bound=diam,
                    propagated_margin_error_upper=max_err,
                    verdict_safe=all_safe,
                    trajectory=cached.trajectory[: horizon + 1].copy(),
                )
            self.fallbacks_loose_bound += 1

        # Exact rollout (cache miss or bound too loose to certify reuse).
        traj = np.zeros((horizon + 1, self.dim), dtype=np.float64)
        traj[0] = vec
        margins: list[float] = []
        cur = vec.copy()
        for t in range(1, horizon + 1):
            cur = np.asarray(step_fn(cur), dtype=np.float64).reshape(self.dim)
            traj[t] = cur
            margins.append(float(margin_fn(cur)))
        if key not in self._cells or len(self._cells[key].step_margins) < horizon:
            self._cells[key] = CachedE8Rollout(
                cell_key=key,
                anchor_state=vec.copy(),
                trajectory=traj.copy(),
                step_margins=tuple(margins),
            )
        return CertifiedRolloutLookup(
            cache_hit=(cached is not None),
            reused_safely=False,
            cell_key=key,
            anchor_distance_upper=0.0 if cached is None else interval_l2_norm(vec, cached.anchor_state).hi,
            cell_diameter_bound=diam,
            propagated_margin_error_upper=0.0,
            verdict_safe=all(m >= 0.0 for m in margins),
            trajectory=traj,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "n_e8_blocks": self.n_e8_blocks,
            "scale": self.scale,
            "dynamics_lipschitz": self.dynamics_lipschitz,
            "cell_diameter_bound": self.cell_diameter_bound(),
            "unique_cells": len(self._cells),
            "total_queries": self.total_queries,
            "cell_hits": self.cell_hits,
            "certified_reuses": self.certified_reuses,
            "fallbacks_loose_bound": self.fallbacks_loose_bound,
            "reuse_rate": float(self.certified_reuses / self.total_queries) if self.total_queries else 0.0,
        }


@dataclass(frozen=True)
class E8GroupingAuditResult:
    """Empirical verification of E8 cell Lipschitz trajectory grouping (Document de pont §4 sexies)."""

    case_name: str
    true_lipschitz: float
    claimed_lipschitz: float
    scale: float
    horizon: int
    n_pairs: int
    violations: int
    worst_measured_to_bound_ratio: float
    passed: bool


def audit_e8_trajectory_grouping(
    *,
    case_name: str,
    true_lipschitz: float,
    claimed_lipschitz: float,
    linear_mode: bool = False,
    scale: float = 0.05,
    horizon: int = 5,
    n_pairs: int = 600,
    seed: int = 42,
) -> E8GroupingAuditResult:
    """Test E8 cell trajectory grouping across contractive, neutral, expanding, and negative-control cases.

    Generates pairs (x, y) belonging to the SAME s * E8 Voronoi cell (by rejecting pairs that
    cross a cell boundary) and rolls out x_{t+1} = tanh(W x_t) (or linear W x_t when
    `linear_mode=True`) with ||W||_2 = true_lipschitz, checking ||x_t - y_t||_2 <= claimed_L^t * 2s.
    """
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((8, 8))
    u, _, _ = np.linalg.svd(mat)
    # Symmetric matrix W = U diag(sv) U^T guarantees ||W||_2 == spectral_radius(W) == true_lipschitz,
    # so perturbations along the leading eigenvector u[:, 0] dilate cleanly at true_lipschitz^t.
    sv = np.linspace(true_lipschitz, max(0.2 * true_lipschitz, 1e-3), 8)
    w = (u * sv[None, :]) @ u.T
    lead_dir = u[:, 0]

    cache = E8TrajectoryCellCache(dim=8, scale=scale, dynamics_lipschitz=claimed_lipschitz)
    bound_t = cache.step_deviation_bound(horizon)

    violations = 0
    worst_ratio = 0.0
    tested = 0
    while tested < n_pairs:
        center = rng.normal(0.0, 0.4, size=8)
        key_x, cell_c = cache.quantize_to_e8_cell(center)
        if linear_mode:
            # Perturb along the most expanding singular direction inside the same E8 Voronoi cell.
            x0 = cell_c - 0.35 * scale * lead_dir
            y0 = cell_c + 0.35 * scale * lead_dir
        else:
            x0 = cell_c + rng.normal(0.0, 0.22 * scale, size=8)
            y0 = cell_c + rng.normal(0.0, 0.22 * scale, size=8)
        kx, _ = cache.quantize_to_e8_cell(x0)
        ky, _ = cache.quantize_to_e8_cell(y0)
        if kx != key_x or ky != key_x:
            continue
        xt, yt = x0.copy(), y0.copy()
        for _ in range(horizon):
            if linear_mode:
                xt = w @ xt
                yt = w @ yt
            else:
                xt = np.tanh(w @ xt)
                yt = np.tanh(w @ yt)
        dist = float(np.linalg.norm(xt - yt))
        ratio = dist / max(bound_t, 1e-12)
        if ratio > worst_ratio:
            worst_ratio = ratio
        if dist > bound_t:
            violations += 1
        tested += 1

    return E8GroupingAuditResult(
        case_name=case_name,
        true_lipschitz=float(true_lipschitz),
        claimed_lipschitz=float(claimed_lipschitz),
        scale=float(scale),
        horizon=horizon,
        n_pairs=tested,
        violations=violations,
        worst_measured_to_bound_ratio=float(worst_ratio),
        passed=(violations == 0),
    )


# ---------------------------------------------------------------------------
# 5. Margin-Enforced JEPA Energy Training Loss (Document de pont §4 septies)
# ---------------------------------------------------------------------------


def margin_enforced_jepa_energy_loss(
    pred_energy: torch.Tensor,
    exact_energy: torch.Tensor,
    *,
    target_e0: float,
    valid_mask: torch.Tensor,
    target_epsilon: float,
    valid_tol: float = 0.0,
    margin_weight: float = 1.0,
) -> torch.Tensor:
    """Train a JEPA energy surrogate with explicit valid/impossible separation > 2 * target_epsilon.

    Combines exact MSE regression with a hinged safety-margin penalty:
      - Valid branches (`valid_mask == True`): penalize |H_hat - E0| > valid_tol.
      - Impossible branches (`valid_mask == False`): push |H_hat - E0| >= 2 * target_epsilon + valid_tol
        so certified interval pruning can reject them cleanly.
    Epistemic caveat (Document de pont §4 septies): training margin improves prune efficiency on
    in-distribution states, but does NOT prove an OOD error bound; always pair with interval certification.
    """
    if target_epsilon < 0.0 or valid_tol < 0.0 or margin_weight < 0.0:
        raise ValueError("target_epsilon, valid_tol, and margin_weight must be >= 0")
    pred = pred_energy.reshape(-1)
    exact = exact_energy.reshape(-1)
    vmask = valid_mask.reshape(-1).to(dtype=torch.bool)
    if pred.shape != exact.shape or pred.shape != vmask.shape or pred.numel() == 0:
        raise ValueError("pred_energy, exact_energy, and valid_mask must be non-empty tensors with matching length")

    mse_loss = F.mse_loss(pred, exact)
    dev = torch.abs(pred - float(target_e0))
    valid_pen = torch.zeros((), device=pred.device, dtype=pred.dtype)
    trap_pen = torch.zeros((), device=pred.device, dtype=pred.dtype)
    if bool(vmask.any()):
        valid_pen = F.relu(dev[vmask] - float(valid_tol)).pow(2).mean()
    if bool((~vmask).any()):
        required_gap = 2.0 * float(target_epsilon) + float(valid_tol)
        trap_pen = F.relu(required_gap - dev[~vmask]).pow(2).mean()
    return mse_loss + float(margin_weight) * (valid_pen + trap_pen)
