# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Certified Interval Lattice Compression (Z^n, A2, E8) and Arithmetic Frustration Bridge.

Bridges two HiveMind pillars with strict Tier A/B/L/C provenance hygiene:
  1. Certified Lattice Compression & Adaptive Selection (HiveMind `compress`):
     - Outward-rounded IEEE-754 interval arithmetic (`math.nextafter`) certifying
       per-block and global Euclidean quantization error bounds for Z^n, A2, and E8
       against exact Conway-Sloane covering radii (R_cov(E8) = 1.0, R_cov(A2) = 1/sqrt(3),
       R_cov(Z^8) = sqrt(2)), including negative-control rejection of tampered codewords.
     - Data-driven rate-matched adaptive lattice selector choosing between Z, A2, and E8
       based on measured distortion and tensor statistics (handling both isotropic dense
       deltas where E8 beats Z8 and sparse/axis-aligned tensors where Z beats E8).
  2. Exact Arithmetic Frustration, Euler/Mobius Defects & Auto-Dual Scale Symmetry:
     - Exact integer Ramanujan tau(n) via Jacobi's triple-product cube ((P^3)^8) and exact
       theta-series coefficients a_L(n) for A2, E8, Leech, and all 24 Niemeier lattices.
     - Frozen-normalization Euler multiplicativity defect delta_N(L) and exact rational
       Dirichlet inverse (Mobius frustration sequence mu_L) kill-testing eigenforms
       (A2, E8: exact 0) vs non-eigenforms (all 24 Niemeier lattices: strictly > 0).
     - Outward-rounded interval certification of the Leech Epstein-zeta dominance bound
       sigma* (with optional independent mpmath.iv cross-check; kill criterion < 1e-6).
     - High-precision Decimal auto-dual scale symmetry |F(u) - F(-u)| and indicative
       normalization-dependent curvature kappa(L) = F''(0) / F(0).

Scientific tiers (never conflated):
  - Tier A: Machine-checked formal proof (Lean 4 kernel).
  - Tier B: Exact rational/integer or outward-rounded interval reproducible computation.
  - Tier L: Classical literature constants (Conway-Sloane NSM / covering radii / Deligne bound).
  - Tier C: Open conjectures / readings (e.g., phi <= 0 <=> Hecke eigenform; double-scale link).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import math
from typing import Any, Sequence

import numpy as np
import torch

from hivemind.compress.lattice_quantizer import (
    DECODERS,
    LATTICE_DIM,
    NSM_REFERENCE,
    LatticeDeltaQuantizer,
    calibrate_scale_for_rate,
    factorised_rate_bits_per_dim,
    is_lattice_point,
)

# Classical Conway-Sloane covering radii for the exact normalizations in `lattice_quantizer.py`:
#   - Z^d: unit integer cube, R_cov(Z^d) = sqrt(d) / 2  (sqrt(2) for d = 8)
#   - A2: minimal norm 1 hexagonal lattice, circumradius R_cov(A2) = 1 / sqrt(3)
#   - E8: D8 U (D8 + 1/2), minimal norm sqrt(2), exact deep hole at (1,0,...,0) => R_cov(E8) = 1.0
COVERING_RADIUS_REFERENCE: dict[str, float] = {
    "Z": math.sqrt(2.0),
    "A2": 1.0 / math.sqrt(3.0),
    "E8": 1.0,
}

# Literature reference for Leech NSM (Conway & Sloane, SPLAG; explicitly Tier L, not re-integrated here).
LEECH_NSM_LITERATURE_TIER_L: float = 0.065771

# All 24 Niemeier even unimodular 24-dimensional lattices (Conway & Sloane, Table 16.1).
# Each entry: (canonical_name, root_system, coxeter_number_h, n_roots == 24 * h).
NIEMEIER_LATTICE_SPECS: tuple[tuple[str, str, int, int], ...] = (
    ("Leech", "empty", 0, 0),
    ("24A1", "24 A1", 2, 48),
    ("12A2", "12 A2", 3, 72),
    ("8A3", "8 A3", 4, 96),
    ("6A4", "6 A4", 5, 120),
    ("6D4", "6 D4", 6, 144),
    ("4A5+D4", "4 A5 + D4", 6, 144),
    ("4A6", "4 A6", 7, 168),
    ("2A7+2D5", "2 A7 + 2 D5", 8, 192),
    ("3A8", "3 A8", 9, 216),
    ("4D6", "4 D6", 10, 240),
    ("2A9+D6", "2 A9 + D6", 10, 240),
    ("4E6", "4 E6", 12, 288),
    ("A11+D7+E6", "A11 + D7 + E6", 12, 288),
    ("2A12", "2 A12", 13, 312),
    ("3D8", "3 D8", 14, 336),
    ("A15+D9", "A15 + D9", 16, 384),
    ("D10+2E7", "D10 + 2 E7", 18, 432),
    ("A17+E7", "A17 + E7", 18, 432),
    ("2D12", "2 D12", 22, 528),
    ("A24", "A24", 25, 600),
    ("D16+E8", "D16 + E8", 30, 720),
    ("3E8", "3 E8", 30, 720),
    ("D24", "D24", 46, 1104),
)

NIEMEIER_ROOT_COUNTS: dict[str, int] = {name: n_roots for name, _, _, n_roots in NIEMEIER_LATTICE_SPECS}

# Exact Eisenstein E_12 coefficient 65520 / 691.
E12_COEFF = Fraction(65520, 691)


# ---------------------------------------------------------------------------
# 1. Sound Outward-Rounded IEEE-754 Interval Arithmetic
# ---------------------------------------------------------------------------


def _rd_down(x: float) -> float:
    """Round a finite float strictly downward by 1 ULP for sound lower bounds."""
    if not math.isfinite(x):
        raise ValueError("interval endpoint must be finite")
    return math.nextafter(x, -math.inf)


def _rd_up(x: float) -> float:
    """Round a finite float strictly upward by 1 ULP for sound upper bounds."""
    if not math.isfinite(x):
        raise ValueError("interval endpoint must be finite")
    return math.nextafter(x, math.inf)


@dataclass(frozen=True)
class Interval:
    """Closed finite real interval [lo, hi] with outward-rounded IEEE-754 operations."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.lo, bool)
            or isinstance(self.hi, bool)
            or not math.isfinite(float(self.lo))
            or not math.isfinite(float(self.hi))
            or float(self.lo) > float(self.hi)
        ):
            raise ValueError(f"invalid interval [{self.lo!r}, {self.hi!r}]")
        object.__setattr__(self, "lo", float(self.lo))
        object.__setattr__(self, "hi", float(self.hi))

    @classmethod
    def point(cls, x: float) -> "Interval":
        fx = float(x)
        return cls(fx, fx)

    @classmethod
    def from_rational(cls, q: Fraction) -> "Interval":
        """Enclose an exact rational number q in a 1-ULP outward-rounded float64 interval."""
        approx = float(q)
        if not math.isfinite(approx):
            raise OverflowError("rational magnitude overflows float64")
        f_exact = Fraction(approx)
        if f_exact == q:
            return cls(approx, approx)
        if f_exact < q:
            return cls(approx, _rd_up(approx))
        return cls(_rd_down(approx), approx)

    @property
    def width(self) -> float:
        return self.hi - self.lo

    def contains(self, x: float) -> bool:
        return self.lo <= float(x) <= self.hi

    def disjoint_from(self, other: "Interval") -> bool:
        return self.hi < other.lo or other.hi < self.lo

    def __add__(self, other: "Interval") -> "Interval":
        lo = _rd_down(self.lo + other.lo)
        hi = _rd_up(self.hi + other.hi)
        return Interval(lo, hi)

    def __sub__(self, other: "Interval") -> "Interval":
        lo = _rd_down(self.lo - other.hi)
        hi = _rd_up(self.hi - other.lo)
        return Interval(lo, hi)

    def __mul__(self, other: "Interval") -> "Interval":
        prods = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return Interval(_rd_down(min(prods)), _rd_up(max(prods)))

    def div_positive(self, denom: "Interval") -> "Interval":
        """Divide by a strictly positive interval denom (denom.lo > 0)."""
        if denom.lo <= 0.0:
            raise ValueError("denominator interval must be strictly positive")
        quots = (
            self.lo / denom.lo,
            self.lo / denom.hi,
            self.hi / denom.lo,
            self.hi / denom.hi,
        )
        return Interval(_rd_down(min(quots)), _rd_up(max(quots)))

    def square(self) -> "Interval":
        if self.lo <= 0.0 <= self.hi:
            lo = 0.0
        else:
            lo = max(0.0, _rd_down(min(self.lo * self.lo, self.hi * self.hi)))
        hi = _rd_up(max(self.lo * self.lo, self.hi * self.hi))
        return Interval(lo, hi)

    def sqrt(self) -> "Interval":
        if self.hi < 0.0:
            raise ValueError("cannot take sqrt of strictly negative interval")
        lo = 0.0 if self.lo <= 0.0 else max(0.0, _rd_down(math.sqrt(self.lo)))
        hi = 0.0 if self.hi == 0.0 else _rd_up(math.sqrt(self.hi))
        return Interval(lo, hi)

    def pow_neg_int_base(self, base_int: int) -> "Interval":
        """Enclose base_int^(-s) for integer base_int >= 2 and s in self (monotone decreasing)."""
        if base_int < 2:
            raise ValueError("base_int must be >= 2")
        # For base >= 2, s -> base^(-s) is strictly decreasing:
        #   min at s = self.hi, max at s = self.lo.
        lo_raw = float(base_int) ** (-self.hi)
        hi_raw = float(base_int) ** (-self.lo)
        # Double-ULP outward guard covers libm pow() <= 1 ULP accuracy across platforms.
        lo = max(0.0, _rd_down(_rd_down(lo_raw)))
        hi = _rd_up(_rd_up(hi_raw))
        return Interval(lo, hi)


def interval_l2_norm(v: np.ndarray, q: np.ndarray) -> Interval:
    """Outward-rounded interval enclosure of ||v - q||_2 for two finite float vectors."""
    va = np.asarray(v, dtype=np.float64).reshape(-1)
    qa = np.asarray(q, dtype=np.float64).reshape(-1)
    if va.shape != qa.shape or va.size == 0:
        raise ValueError("v and q must be non-empty arrays with identical shape")
    if not (bool(np.all(np.isfinite(va))) and bool(np.all(np.isfinite(qa)))):
        raise ValueError("v and q must be finite")
    acc = Interval(0.0, 0.0)
    for vi, qi in zip(va.tolist(), qa.tolist()):
        diff = Interval.point(vi) - Interval.point(qi)
        acc = acc + diff.square()
    return acc.sqrt()


def covering_radius(kind: str, block: int | None = None) -> float:
    """Exact covering radius R_cov(L) for Z^d, A2, or E8 in `lattice_quantizer.py` units."""
    if kind not in DECODERS:
        raise KeyError(kind)
    eff_block = int(block) if block is not None else LATTICE_DIM[kind]
    if eff_block < 1:
        raise ValueError("block must be >= 1")
    if kind == "Z":
        return math.sqrt(float(eff_block)) / 2.0
    if eff_block != LATTICE_DIM[kind]:
        raise ValueError(f"{kind} requires block == {LATTICE_DIM[kind]}")
    return COVERING_RADIUS_REFERENCE[kind]


def _covering_radius_interval(kind: str, eff_block: int) -> Interval:
    """Sound interval enclosure of the exact covering radius R_cov(L)."""
    if kind == "E8":
        return Interval(1.0, 1.0)
    if kind == "A2":
        return Interval.point(1.0).div_positive(Interval.point(3.0).sqrt())
    if kind == "Z":
        return Interval.point(float(eff_block)).sqrt().div_positive(Interval.point(2.0))
    raise KeyError(kind)


# ---------------------------------------------------------------------------
# 2. Certified Interval Lattice Compression & Adaptive Selector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LatticeErrorCertificate:
    """Interval-certified quantization error audit for a lattice-coded vector."""

    kind: str
    scale: float
    block: int
    n_elements: int
    n_blocks: int
    certified: bool
    violation_reason: str | None
    all_codewords_valid: bool
    max_block_error_upper: float
    theoretical_block_bound: float
    global_l2_error_lo: float
    global_l2_error_hi: float
    global_l2_theoretical_bound: float
    rate_bits_per_dim: float
    relative_mse: float
    dequantized: torch.Tensor


def _exact_lattice_membership(kind: str, codewords: np.ndarray) -> bool:
    """Check membership via `is_lattice_point` plus exact algebraic parity for Z and E8."""
    if not bool(np.all(is_lattice_point(kind, codewords, tol=1e-9))):
        return False
    if kind == "Z":
        return bool(np.all(codewords == np.rint(codewords)))
    if kind == "E8":
        doubled = np.rint(2.0 * codewords).astype(np.int64)
        if not bool(np.all(np.abs(2.0 * codewords - doubled) < 1e-9)):
            return False
        parities = np.mod(doubled, 2)
        same_coset = np.all(parities == parities[:, :1], axis=1)
        even_sum = np.mod(doubled.sum(axis=1), 4) == 0
        return bool(np.all(same_coset & even_sum))
    return True


def certify_quantized_codewords(
    vec: torch.Tensor,
    kind: str,
    scale: float,
    codewords: np.ndarray,
    *,
    block: int | None = None,
) -> LatticeErrorCertificate:
    """Certify externally supplied unscaled lattice `codewords` against `vec` and `scale * L`.

    Rejects both non-lattice codewords and covering-radius violations (negative control).
    """
    if kind not in DECODERS:
        raise KeyError(kind)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale <= 0.0 or not math.isfinite(float(scale)):
        raise ValueError("scale must be positive and finite")
    if not isinstance(vec, torch.Tensor) or vec.dtype == torch.bool:
        raise ValueError("vec must be a torch.Tensor")
    v = vec.detach().to(torch.float64).reshape(-1)
    if v.numel() == 0 or not bool(torch.isfinite(v).all()):
        raise ValueError("vec must be non-empty and finite")

    eff_block = int(block) if block is not None else LATTICE_DIM[kind]
    if kind in ("A2", "E8") and eff_block != LATTICE_DIM[kind]:
        raise ValueError(f"{kind} requires block == {LATTICE_DIM[kind]}")
    if eff_block < 1:
        raise ValueError("block must be >= 1")

    n = v.numel()
    pad = (-n) % eff_block
    v_pad = torch.cat([v, torch.zeros(pad, dtype=torch.float64)]) if pad else v
    rows = v_pad.numpy().reshape(-1, eff_block)
    c = np.atleast_2d(np.asarray(codewords, dtype=np.float64))
    if c.shape != rows.shape or not bool(np.all(np.isfinite(c))):
        raise ValueError(f"codewords must be finite with shape {rows.shape}")

    valid_members = _exact_lattice_membership(kind, c)
    scale_iv = Interval.point(float(scale))
    rcov_iv = _covering_radius_interval(kind, eff_block)
    block_bound_iv = scale_iv * rcov_iv
    # Small outward tolerance for float64 scaling c * scale rounding (4 ULP of scale * R_cov).
    block_bound_hi = _rd_up(_rd_up(_rd_up(_rd_up(block_bound_iv.hi))))

    n_blocks = rows.shape[0]
    global_bound_iv = block_bound_iv * Interval.point(float(n_blocks)).sqrt()
    global_bound_hi = _rd_up(_rd_up(_rd_up(_rd_up(global_bound_iv.hi))))

    q_rows = c * float(scale)
    max_block_hi = 0.0
    total_sq_iv = Interval(0.0, 0.0)
    radius_violated = False

    for b_idx in range(n_blocks):
        err_iv = interval_l2_norm(rows[b_idx], q_rows[b_idx])
        if err_iv.hi > max_block_hi:
            max_block_hi = err_iv.hi
        if err_iv.hi > block_bound_hi:
            radius_violated = True
        total_sq_iv = total_sq_iv + err_iv.square()

    # Exact global L2 norm on unpadded elements (always <= padded L2 norm).
    deq_f64 = q_rows.reshape(-1)[:n]
    global_err_iv = interval_l2_norm(v.numpy(), deq_f64)
    if global_err_iv.hi > global_bound_hi:
        radius_violated = True

    violation_reason: str | None = None
    if not valid_members:
        violation_reason = "non_lattice_codeword"
    elif radius_violated:
        violation_reason = "covering_radius_exceeded"

    rate = factorised_rate_bits_per_dim(kind, c) if valid_members else float("nan")
    if math.isnan(rate):
        rate = 0.0
    vn = float(np.dot(v.numpy(), v.numpy()))
    res = v.numpy() - deq_f64
    rel_mse = float(np.dot(res, res)) / vn if vn > 0.0 else 0.0

    return LatticeErrorCertificate(
        kind=kind,
        scale=float(scale),
        block=eff_block,
        n_elements=n,
        n_blocks=n_blocks,
        certified=(violation_reason is None),
        violation_reason=violation_reason,
        all_codewords_valid=valid_members,
        max_block_error_upper=max_block_hi,
        theoretical_block_bound=block_bound_hi,
        global_l2_error_lo=global_err_iv.lo,
        global_l2_error_hi=global_err_iv.hi,
        global_l2_theoretical_bound=global_bound_hi,
        rate_bits_per_dim=float(rate),
        relative_mse=rel_mse,
        dequantized=torch.from_numpy(deq_f64.astype(np.float32)),
    )


def certify_lattice_quantization_error(
    vec: torch.Tensor,
    kind: str,
    scale: float,
    *,
    block: int | None = None,
) -> LatticeErrorCertificate:
    """Quantize `vec` on `scale * L` (L in {Z, A2, E8}) and emit an interval error certificate."""
    if kind not in DECODERS:
        raise KeyError(kind)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale <= 0.0 or not math.isfinite(float(scale)):
        raise ValueError("scale must be positive and finite")
    if not isinstance(vec, torch.Tensor) or vec.dtype == torch.bool:
        raise ValueError("vec must be a torch.Tensor")
    v = vec.detach().to(torch.float64).reshape(-1)
    if v.numel() == 0 or not bool(torch.isfinite(v).all()):
        raise ValueError("vec must be non-empty and finite")
    eff_block = int(block) if block is not None else LATTICE_DIM[kind]
    if kind in ("A2", "E8") and eff_block != LATTICE_DIM[kind]:
        raise ValueError(f"{kind} requires block == {LATTICE_DIM[kind]}")
    pad = (-v.numel()) % eff_block
    v_pad = torch.cat([v, torch.zeros(pad, dtype=torch.float64)]) if pad else v
    rows = v_pad.numpy().reshape(-1, eff_block) / float(scale)
    c = DECODERS[kind](rows)
    return certify_quantized_codewords(vec, kind, float(scale), c, block=eff_block)


@dataclass(frozen=True)
class LatticeCandidateEvaluation:
    """Rate-matched empirical evaluation and interval certificate for one lattice."""

    kind: str
    scale: float
    achieved_rate_bits_per_dim: float
    relative_mse: float
    certified: bool
    global_l2_error_hi: float
    global_l2_theoretical_bound: float
    nsm_reference_tier_l: float


@dataclass(frozen=True)
class AdaptiveLatticeSelection:
    """Result of data-driven rate-matched lattice selection across {Z, A2, E8}."""

    selected_kind: str
    target_bits_per_dim: float
    evaluations: tuple[LatticeCandidateEvaluation, ...]
    mse_gain_vs_z_pct: float
    covering_bound_gain_vs_z_pct: float
    distribution_diagnostics: dict[str, float]


def _tensor_distribution_diagnostics(vec: np.ndarray) -> dict[str, float]:
    """Summarize sparsity, kurtosis, and 8-lane anisotropy driving Z vs A2 vs E8 choice."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    std = float(np.std(v))
    zero_frac = float(np.mean(np.abs(v) <= 1e-12))
    if std > 1e-12:
        centered = (v - float(np.mean(v))) / std
        excess_kurtosis = float(np.mean(centered**4) - 3.0)
    else:
        excess_kurtosis = 0.0
    pad = (-v.size) % 8
    padded = np.concatenate([v, np.zeros(pad, dtype=np.float64)]) if pad else v
    lane_vars = np.var(padded.reshape(-1, 8), axis=0)
    med_var = float(np.median(lane_vars))
    anisotropy = float(np.max(lane_vars) / med_var) if med_var > 1e-12 else 1.0
    return {
        "std": std,
        "zero_fraction": zero_frac,
        "excess_kurtosis": excess_kurtosis,
        "block8_anisotropy_ratio": anisotropy,
    }


def select_optimal_lattice_for_tensor(
    tensor: torch.Tensor,
    *,
    target_bits_per_dim: float = 2.5,
    candidates: Sequence[str] = ("Z", "A2", "E8"),
    rate_tol: float = 0.02,
) -> AdaptiveLatticeSelection:
    """Measure rate-matched distortion and certified error across candidate lattices and pick the best.

    Implements the adaptive selection principle (Document de pont §4 ter / §4 septies):
    E8 is selected when it empirically outperforms Z at matched rate (e.g. dense isotropic
    deltas), while Z is selected automatically on sparse/axis-aligned tensors where E8
    coset-parity coupling increases distortion.
    """
    if not isinstance(tensor, torch.Tensor) or tensor.dtype == torch.bool:
        raise ValueError("tensor must be a torch.Tensor")
    v = tensor.detach().to(torch.float32).reshape(-1)
    if v.numel() == 0 or not bool(torch.isfinite(v).all()):
        raise ValueError("tensor must be non-empty and finite")
    if not candidates:
        raise ValueError("candidates must be non-empty")

    diag = _tensor_distribution_diagnostics(v.numpy())
    evals: list[LatticeCandidateEvaluation] = []
    for kind in candidates:
        if kind not in DECODERS:
            raise KeyError(kind)
        try:
            scale, _ = calibrate_scale_for_rate(kind, v, target_bits_per_dim, tol=rate_tol)
        except ValueError:
            # Fallback to 1-std scale when target rate sits outside reachable range (e.g. near-zero tensor).
            scale = max(diag["std"], 1e-3)
        q_delta = LatticeDeltaQuantizer(kind, scale).quantize(v)
        cert = certify_lattice_quantization_error(v, kind, scale)
        evals.append(
            LatticeCandidateEvaluation(
                kind=kind,
                scale=float(scale),
                achieved_rate_bits_per_dim=float(q_delta.rate_bits_per_dim),
                relative_mse=float(q_delta.relative_mse),
                certified=cert.certified,
                global_l2_error_hi=cert.global_l2_error_hi,
                global_l2_theoretical_bound=cert.global_l2_theoretical_bound,
                nsm_reference_tier_l=float(NSM_REFERENCE[kind]),
            )
        )

    certified_evals = [e for e in evals if e.certified]
    pool = certified_evals if certified_evals else evals
    winner = min(pool, key=lambda e: (e.relative_mse, e.global_l2_theoretical_bound))

    z_eval = next((e for e in evals if e.kind == "Z"), None)
    if z_eval is not None and z_eval.relative_mse > 0.0:
        mse_gain_pct = 100.0 * (z_eval.relative_mse - winner.relative_mse) / z_eval.relative_mse
    else:
        mse_gain_pct = 0.0
    if z_eval is not None and z_eval.global_l2_theoretical_bound > 0.0:
        bound_gain_pct = (
            100.0
            * (z_eval.global_l2_theoretical_bound - winner.global_l2_theoretical_bound)
            / z_eval.global_l2_theoretical_bound
        )
    else:
        bound_gain_pct = 0.0

    return AdaptiveLatticeSelection(
        selected_kind=winner.kind,
        target_bits_per_dim=float(target_bits_per_dim),
        evaluations=tuple(evals),
        mse_gain_vs_z_pct=float(mse_gain_pct),
        covering_bound_gain_vs_z_pct=float(bound_gain_pct),
        distribution_diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# 3. Exact Arithmetic Frustration, Euler/Mobius Defects & Auto-Dual Curvature
# ---------------------------------------------------------------------------


def _poly_square_trunc(poly: list[int], length: int) -> list[int]:
    """Exact integer truncated polynomial squaring modulo q^length."""
    out = [0] * length
    nz = [(i, v) for i, v in enumerate(poly) if v]
    for i, vi in nz:
        for j, vj in nz:
            k = i + j
            if k < length:
                out[k] += vi * vj
    return out


def compute_ramanujan_tau(n_max: int) -> list[int]:
    """Compute exact Ramanujan tau(n) for 0 <= n <= n_max (tau[0] = 0) via Jacobi's P^3 identity."""
    if isinstance(n_max, bool) or not isinstance(n_max, int) or n_max < 1:
        raise ValueError("n_max must be an integer >= 1")
    # P(q)^3 = sum_{k>=0} (-1)^k (2k+1) q^{k(k+1)/2}, and Delta(q)/q = P(q)^24 = (((P^3)^2)^2)^2.
    p3 = [0] * n_max
    k = 0
    while True:
        exp = k * (k + 1) // 2
        if exp >= n_max:
            break
        p3[exp] = (2 * k + 1) if (k % 2 == 0) else -(2 * k + 1)
        k += 1
    p6 = _poly_square_trunc(p3, n_max)
    p12 = _poly_square_trunc(p6, n_max)
    p24 = _poly_square_trunc(p12, n_max)
    return [0] + p24


def _divisor_power_sum(power: int, n_max: int) -> list[int]:
    """Exact sigma_k(n) for 0 <= n <= n_max (sigma[0] = 0)."""
    sig = [0] * (n_max + 1)
    for d in range(1, n_max + 1):
        dp = d**power
        for m in range(d, n_max + 1, d):
            sig[m] += dp
    return sig


def theta_coefficients_exact(lattice_name: str, n_max: int) -> list[int]:
    """Exact theta-series coefficients a_L[0..n_max] (a_L[0] = 1) for A2, E8, or any Niemeier lattice."""
    if isinstance(n_max, bool) or not isinstance(n_max, int) or n_max < 1:
        raise ValueError("n_max must be an integer >= 1")
    if lattice_name == "A2":
        coeffs = [1] + [0] * n_max
        for d in range(1, n_max + 1):
            rem = d % 3
            chi = 0 if rem == 0 else (1 if rem == 1 else -1)
            if chi:
                for m in range(d, n_max + 1, d):
                    coeffs[m] += 6 * chi
        return coeffs
    if lattice_name == "E8":
        sig3 = _divisor_power_sum(3, n_max)
        return [1] + [240 * sig3[n] for n in range(1, n_max + 1)]
    if lattice_name in NIEMEIER_ROOT_COUNTS:
        n_roots = NIEMEIER_ROOT_COUNTS[lattice_name]
        sig11 = _divisor_power_sum(11, n_max)
        tau = compute_ramanujan_tau(n_max)
        coeffs = [1] + [0] * n_max
        for n in range(1, n_max + 1):
            # theta_L = E_12 + (n_roots - 65520/691) * Delta
            # By Ramanujan's congruence sigma_11(n) === tau(n) (mod 691), this is ALWAYS an exact integer.
            num = 65520 * (sig11[n] - tau[n])
            if num % 691 != 0:  # pragma: no cover - algebraically impossible by Ramanujan congruence
                raise RuntimeError(f"Ramanujan congruence failed at n={n}")
            val = (num // 691) + n_roots * tau[n]
            if val < 0:  # pragma: no cover - impossible for theta coefficients
                raise RuntimeError(f"Negative theta coefficient at n={n}")
            coeffs[n] = val
        return coeffs
    raise KeyError(f"Unknown lattice {lattice_name!r}; expected 'A2', 'E8', or one of the 24 Niemeier lattices")


def dirichlet_inverse_exact(seq_1based: Sequence[Fraction]) -> list[Fraction]:
    """Compute exact rational Dirichlet inverse mu_f[0..N] satisfying sum_{d|n} f(d) mu_f(n/d) = [n=1]."""
    if len(seq_1based) < 2:
        raise ValueError("seq_1based must have length >= 2 (index 0 unused, index 1 = f(1))")
    f1 = Fraction(seq_1based[1])
    if f1 == 0:
        raise ValueError("Dirichlet inverse requires f(1) != 0")
    n_max = len(seq_1based) - 1
    mu = [Fraction(0)] * (n_max + 1)
    mu[1] = Fraction(1, f1)
    for n in range(2, n_max + 1):
        acc = Fraction(0)
        # Sum over divisors d > 1 of n
        d = 1
        while d * d <= n:
            if n % d == 0:
                if d > 1:
                    acc += Fraction(seq_1based[d]) * mu[n // d]
                q = n // d
                if q != d and q > 1:
                    acc += Fraction(seq_1based[q]) * mu[d]
            d += 1
        mu[n] = -acc / f1
    return mu


def _max_multiplicativity_defect(seq_1based: Sequence[Fraction], n_max: int) -> tuple[Fraction, float, tuple[int, int] | None]:
    """Compute max |f(mn) - f(m)f(n)| (exact Fraction) and max normalized relative defect over coprime mn <= n_max."""
    max_abs = Fraction(0)
    max_rel = 0.0
    worst_pair: tuple[int, int] | None = None
    for m in range(2, n_max + 1):
        max_n = n_max // m
        if max_n < m:
            break
        fm = seq_1based[m]
        for n in range(m, max_n + 1):
            if math.gcd(m, n) != 1:
                continue
            fmn = seq_1based[m * n]
            prod = fm * seq_1based[n]
            diff = abs(fmn - prod)
            if diff > max_abs:
                max_abs = diff
                worst_pair = (m, n)
            denom = max(Fraction(1), abs(fmn), abs(prod))
            rel = float(diff / denom)
            if rel > max_rel:
                max_rel = rel
    return max_abs, max_rel, worst_pair


@dataclass(frozen=True)
class FrustrationDefectReport:
    """Exact Euler & Mobius-Dirichlet multiplicativity defect audit for one lattice (Tier B)."""

    lattice_name: str
    n_max: int
    a1_exact: int
    normalization_rule: str
    dirichlet_invertible_unshifted: bool
    euler_defect_max_abs_str: str
    euler_defect_max_rel: float
    euler_worst_coprime_pair: tuple[int, int] | None
    mobius_defect_max_rel: float
    mobius_worst_coprime_pair: tuple[int, int] | None
    is_exact_hecke_eigenform_up_to_n: bool
    tier: str = "B"


def measure_euler_and_mobius_defects(lattice_name: str, *, n_max: int = 120) -> FrustrationDefectReport:
    """Measure frozen-normalization Euler defect delta_N(L) and Mobius inverse defect delta_{mu,N}(L).

    Frozen normalization rule (fixed before calculation per Document de pont §4 & §4 bis):
      - Exclude a_L(0) = 1 (zero vector; Dirichlet series sums over L \\ {0}).
      - If a_L(1) != 0 (A2, E8, and the 23 rooted Niemeier lattices): normalize by a_L(1),
        so tilde_a(n) = a_L(n) / a_L(1) with tilde_a(1) = 1.
      - If a_L(1) == 0 (Leech): normalize by the Eisenstein leading coefficient 65520/691,
        so b_Leech(n) = (691/65520) * a_Leech(n) = sigma_11(n) - tau(n). Because a_Leech(1) = 0,
        Leech is NOT Dirichlet-invertible without shift (`dirichlet_invertible_unshifted = False`);
        for the Mobius inverse check we additionally evaluate the unit-augmented sequence
        g(n) = [n=1] + b_Leech(n) (which satisfies g(1)=1).
    """
    if isinstance(n_max, bool) or not isinstance(n_max, int) or n_max < 6:
        raise ValueError("n_max must be an integer >= 6")
    a = theta_coefficients_exact(lattice_name, n_max)
    a1 = a[1]
    if a1 != 0:
        norm_rule = f"a(n)/a(1) with a(1)={a1}; a(0)=1 excluded"
        seq = [Fraction(0)] + [Fraction(a[n], a1) for n in range(1, n_max + 1)]
        dirichlet_invertible = True
        seq_for_mobius = seq
    else:
        norm_rule = "Eisenstein-normalized (691/65520)*a(n) because a(1)=0; unit-augmented [n=1]+b(n) for Mobius inverse"
        seq = [Fraction(0)] + [Fraction(a[n], 1) / E12_COEFF for n in range(1, n_max + 1)]
        dirichlet_invertible = False
        seq_for_mobius = [Fraction(0), Fraction(1)] + seq[2:]

    euler_abs, euler_rel, euler_pair = _max_multiplicativity_defect(seq, n_max)
    mu = dirichlet_inverse_exact(seq_for_mobius)
    _, mobius_rel, mobius_pair = _max_multiplicativity_defect(mu, n_max)

    is_eigenform = dirichlet_invertible and (euler_abs == 0) and (mobius_rel == 0.0)
    return FrustrationDefectReport(
        lattice_name=lattice_name,
        n_max=n_max,
        a1_exact=a1,
        normalization_rule=norm_rule,
        dirichlet_invertible_unshifted=dirichlet_invertible,
        euler_defect_max_abs_str=str(euler_abs),
        euler_defect_max_rel=float(euler_rel),
        euler_worst_coprime_pair=euler_pair,
        mobius_defect_max_rel=float(mobius_rel),
        mobius_worst_coprime_pair=mobius_pair,
        is_exact_hecke_eigenform_up_to_n=is_eigenform,
    )


@dataclass(frozen=True)
class LeechDominanceCertificate:
    """Outward-rounded interval upper bound sigma* guaranteeing Z_Leech(s) != 0 for Re(s) >= sigma*."""

    n_exact_terms: int
    sigma_star_ieee_interval_ub: float
    phi_upper_bound: float
    ratio_at_sigma_star_hi: float
    mpmath_cross_check_sigma_star: float | None
    mpmath_discrepancy: float | None
    kill_criterion_1e6_passed: bool
    tier: str = "B"


def _leech_dominance_ratio_upper_ieee(sigma: float, a_leech: Sequence[int], n_exact: int) -> float:
    """Rigorous outward-rounded IEEE-754 upper bound on sum_{n>=3} a(n) n^-sigma / (a(2) 2^-sigma)."""
    if sigma <= 12.0:
        return math.inf
    s_iv = Interval.point(sigma)
    head_iv = Interval(0.0, 0.0)
    for n in range(3, n_exact + 1):
        term = Interval.from_rational(Fraction(a_leech[n], 1)) * s_iv.pow_neg_int_base(n)
        head_iv = head_iv + term

    # Exact proven tail bound for n > N using Deligne |tau(n)| <= d(n) n^(11/2) <= 2 n^6
    # and sigma_11(n) <= zeta(11) n^11 with zeta(11) <= 1 + 11/20480:
    #   sum_{n>N} a_Leech(n) n^-sigma <= (65520/691) * (zeta11_ub * N^(12-sigma)/(sigma-12) + 2 * N^(7-sigma)/(sigma-7)).
    e12_iv = Interval.from_rational(E12_COEFF)
    zeta11_ub_iv = Interval.from_rational(Fraction(20491, 20480))
    n_iv = Interval.point(float(n_exact))

    # Bound N^(12-sigma) = N^12 * N^(-sigma) and N^(7-sigma) = N^7 * N^(-sigma) safely via pow_neg_int_base:
    n_pow_neg_s = s_iv.pow_neg_int_base(n_exact)
    term_eis = (
        zeta11_ub_iv
        * Interval.from_rational(Fraction(n_exact**12, 1))
        * n_pow_neg_s
    ).div_positive(s_iv - Interval.point(12.0))
    term_cusp = (
        Interval.point(2.0)
        * Interval.from_rational(Fraction(n_exact**7, 1))
        * n_pow_neg_s
    ).div_positive(s_iv - Interval.point(7.0))
    tail_iv = e12_iv * (term_eis + term_cusp)

    denom_iv = Interval.from_rational(Fraction(a_leech[2], 1)) * s_iv.pow_neg_int_base(2)
    ratio_iv = (head_iv + tail_iv).div_positive(denom_iv)
    return ratio_iv.hi


def certify_leech_dominance_sigma_star(
    *,
    n_exact: int = 400,
    cross_check_mpmath: bool = True,
) -> LeechDominanceCertificate:
    """Certify the Leech Epstein-zeta zero-free dominance bound sigma* via interval arithmetic.

    Replays Document de pont §3 & §5 step 1 with outward-rounded IEEE-754 intervals and an
    independent mpmath arbitrary-precision interval (`mpmath.iv`) cross-check (kill: |diff| > 1e-6).
    """
    if isinstance(n_exact, bool) or not isinstance(n_exact, int) or n_exact < 20:
        raise ValueError("n_exact must be an integer >= 20")
    a_leech = theta_coefficients_exact("Leech", n_exact)

    lo, hi = 12.05, 16.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _leech_dominance_ratio_upper_ieee(mid, a_leech, n_exact) < 1.0:
            hi = mid
        else:
            lo = mid
    sigma_ieee = hi
    ratio_hi = _leech_dominance_ratio_upper_ieee(sigma_ieee, a_leech, n_exact)

    mp_sigma: float | None = None
    disc: float | None = None
    kill_ok = ratio_hi < 1.0

    if cross_check_mpmath:
        try:
            import mpmath as mp  # type: ignore

            mp.iv.dps = 35
            e12_mp = mp.iv.mpf(65520) / mp.iv.mpf(691)
            z11_mp = mp.iv.mpf(20491) / mp.iv.mpf(20480)
            a2_mp = mp.iv.mpf(a_leech[2])
            n_iv = mp.iv.mpf(n_exact)

            def _ratio_mp_ub(sig_val: float) -> float:
                s = mp.iv.mpf(sig_val)
                head = mp.iv.mpf(0)
                for n in range(3, n_exact + 1):
                    head += mp.iv.mpf(a_leech[n]) * (mp.iv.mpf(n) ** (-s))
                tail = e12_mp * (
                    z11_mp * (n_iv ** (12 - s)) / (s - 12) + 2 * (n_iv ** (7 - s)) / (s - 7)
                )
                ratio = (head + tail) / (a2_mp * (mp.iv.mpf(2) ** (-s)))
                return float(ratio.b)

            lo_m, hi_m = 12.05, 16.0
            for _ in range(70):
                mid_m = 0.5 * (lo_m + hi_m)
                if _ratio_mp_ub(mid_m) < 1.0:
                    hi_m = mid_m
                else:
                    lo_m = mid_m
            mp_sigma = hi_m
            disc = abs(sigma_ieee - mp_sigma)
            kill_ok = bool(ratio_hi < 1.0 and disc <= 1e-6)
        except ImportError:  # pragma: no cover - mpmath present in repo venv
            mp_sigma = None
            disc = None

    return LeechDominanceCertificate(
        n_exact_terms=n_exact,
        sigma_star_ieee_interval_ub=float(sigma_ieee),
        phi_upper_bound=float(sigma_ieee - 12.0),
        ratio_at_sigma_star_hi=float(ratio_hi),
        mpmath_cross_check_sigma_star=mp_sigma,
        mpmath_discrepancy=disc,
        kill_criterion_1e6_passed=kill_ok,
    )


def _decimal_pi(prec: int) -> Decimal:
    """Compute pi to `prec` decimal digits using the Gauss-Legendre AGM iteration."""
    with localcontext() as ctx:
        ctx.prec = prec + 10
        a = Decimal(1)
        b = Decimal(1) / Decimal(2).sqrt()
        t = Decimal(1) / Decimal(4)
        p = Decimal(1)
        for _ in range(10):
            an = (a + b) / 2
            bn = (a * b).sqrt()
            t -= p * (a - an) * (a - an)
            a, b, p = an, bn, p * 2
        pi_val = (a + b) * (a + b) / (4 * t)
    with localcontext() as ctx:
        ctx.prec = prec
        return +pi_val


@dataclass(frozen=True)
class AutoDualScaleReport:
    """High-precision Decimal auto-dual scale symmetry and indicative curvature kappa(L)."""

    lattice_name: str
    dimension: int
    level: int
    self_dual_point_t0: float
    max_evenness_error: float
    first_derivative_abs_at_zero: float
    kappa_indicative: float
    normalization_dependent: bool = True
    tier: str = "B"


def compute_auto_dual_curvature(
    lattice_name: str,
    *,
    precision_digits: int = 50,
    n_terms: int = 48,
) -> AutoDualScaleReport:
    """Verify F_L(u) = F_L(-u) and compute indicative curvature kappa(L) = F_L''(0)/F_L(0).

    - Even unimodular lattices (E8, Leech, and all Niemeier lattices): level 1, t0 = 1,
      F_L(u) = exp(u*d/4) * Theta_L(exp(u)).
    - A2: level 3, t -> 1/(3t), fixed point t0 = 1/sqrt(3),
      F_A2(u) = exp(u/2) * Theta_A2(exp(u) / sqrt(3)).
    Note (Document de pont §3): kappa depends on the scale normalization and is indicative only.
    """
    if lattice_name == "A2":
        dim, level = 2, 3
    elif lattice_name == "E8":
        dim, level = 8, 1
    elif lattice_name in NIEMEIER_ROOT_COUNTS:
        dim, level = 24, 1
    else:
        raise KeyError(lattice_name)

    coeffs = theta_coefficients_exact(lattice_name, n_terms)
    with localcontext() as ctx:
        ctx.prec = precision_digits + 12
        pi = _decimal_pi(precision_digits + 8)
        two_pi = Decimal(2) * pi
        t0 = Decimal(1) / Decimal(3).sqrt() if level == 3 else Decimal(1)
        c = Decimal(dim) / Decimal(4)

        def _eval_f(u_dec: Decimal) -> Decimal:
            t_val = t0 * u_dec.exp()
            theta = Decimal(1)
            for n in range(1, n_terms + 1):
                an = coeffs[n]
                if an:
                    theta += Decimal(an) * (-two_pi * Decimal(n) * t_val).exp()
            return (c * u_dec).exp() * theta

        max_err = Decimal(0)
        for u_probe in (Decimal("0.25"), Decimal("0.5")):
            diff = abs(_eval_f(u_probe) - _eval_f(-u_probe))
            if diff > max_err:
                max_err = diff

        # Exact analytical derivatives at u = 0
        f0 = Decimal(1)
        f1 = c
        f2 = c * c
        for n in range(1, n_terms + 1):
            an = coeffs[n]
            if not an:
                continue
            alpha = two_pi * Decimal(n) * t0
            e_val = (-alpha).exp()
            an_d = Decimal(an)
            f0 += an_d * e_val
            f1 += an_d * (c - alpha) * e_val
            f2 += an_d * ((c - alpha) * (c - alpha) - alpha) * e_val

        kappa = f2 / f0

    return AutoDualScaleReport(
        lattice_name=lattice_name,
        dimension=dim,
        level=level,
        self_dual_point_t0=float(t0),
        max_evenness_error=float(max_err),
        first_derivative_abs_at_zero=float(abs(f1)),
        kappa_indicative=float(kappa),
    )


def build_frustration_bridge_ledger(
    *,
    n_max: int = 120,
    n_exact_dominance: int = 400,
    cross_check_mpmath: bool = True,
) -> dict[str, Any]:
    """Assemble the honest 4-component bridge vector (phi, delta, kappa, G) across A2, E8, and 24 Niemeier lattices.

    Strictly enforces Tier A/B/L/C boundaries and kill criteria from Document de pont §4-§7.
    """
    dominance = certify_leech_dominance_sigma_star(
        n_exact=n_exact_dominance,
        cross_check_mpmath=cross_check_mpmath,
    )
    entries: list[dict[str, Any]] = []
    eigenform_kill_ok = True
    niemeier_non_eigenform_count = 0

    all_lattices = ["A2", "E8"] + [name for name, _, _, _ in NIEMEIER_LATTICE_SPECS]
    for name in all_lattices:
        defect = measure_euler_and_mobius_defects(name, n_max=n_max)
        auto = compute_auto_dual_curvature(name, precision_digits=45, n_terms=36)
        if name in ("A2", "E8"):
            if not defect.is_exact_hecke_eigenform_up_to_n:
                eigenform_kill_ok = False  # pragma: no cover - killed if math fails
            phi_info: dict[str, Any] = {
                "value_under_grh": -0.5,
                "zero_free_in_abs_conv_half_plane": True,
                "tier": "L/C (GRH for exact -0.5; no zeros in Re(s) > d/2)",
            }
            nsm_info: dict[str, Any] = {"value": float(NSM_REFERENCE[name]), "tier": "L"}
        elif name == "Leech":
            if defect.is_exact_hecke_eigenform_up_to_n:
                eigenform_kill_ok = False  # pragma: no cover
            niemeier_non_eigenform_count += 1
            phi_info = {
                "certified_upper_bound_phi": dominance.phi_upper_bound,
                "certified_sigma_star_ub": dominance.sigma_star_ieee_interval_ub,
                "lower_bound_note": "Unverified externally; independent zero certification required for lower bound",
                "tier": "B (upper bound certified here)",
            }
            nsm_info = {"value": LEECH_NSM_LITERATURE_TIER_L, "tier": "L (Conway-Sloane; not re-integrated)"}
        else:
            if defect.is_exact_hecke_eigenform_up_to_n:
                eigenform_kill_ok = False  # pragma: no cover
            niemeier_non_eigenform_count += 1
            phi_info = {
                "status": "uncomputed_zero_search",
                "conjecture_c_prediction": "phi > 0 (non-eigenform: c_L = N_roots - 65520/691 != 0)",
                "tier": "C",
            }
            nsm_info = {"value": None, "tier": "uncomputed"}

        entries.append(
            {
                "lattice": name,
                "dimension": auto.dimension,
                "phi_arithmetic": phi_info,
                "delta_euler_max_rel": defect.euler_defect_max_rel,
                "delta_mobius_max_rel": defect.mobius_defect_max_rel,
                "dirichlet_invertible_unshifted": defect.dirichlet_invertible_unshifted,
                "is_exact_hecke_eigenform_up_to_n": defect.is_exact_hecke_eigenform_up_to_n,
                "kappa_auto_dual_indicative": auto.kappa_indicative,
                "auto_dual_evenness_error": auto.max_evenness_error,
                "g_nsm_compression": nsm_info,
            }
        )

    return {
        "schema": "hivemind.e8_frustration_bridge_ledger.v1",
        "n_max_arithmetic": n_max,
        "total_lattices": len(entries),
        "niemeier_non_eigenform_count": niemeier_non_eigenform_count,
        "kill_criteria": {
            "mobius_euler_eigenform_separation_passed": bool(eigenform_kill_ok and niemeier_non_eigenform_count == 24),
            "leech_sigma_star_interval_cross_check_passed": dominance.kill_criterion_1e6_passed,
            "leech_sigma_star_ieee_ub": dominance.sigma_star_ieee_interval_ub,
            "leech_sigma_star_mpmath_ub": dominance.mpmath_cross_check_sigma_star,
            "leech_sigma_star_discrepancy": dominance.mpmath_discrepancy,
        },
        "epistemic_boundaries": {
            "kappa_status": "Tier B computation, normalization-dependent / indicative only",
            "g_vs_phi_correlation": "Not claimed (NSM only known for Z, A2, E8, Leech; >=10 lattices required before scalarization)",
            "double_scale_k3_link": "Tier C hypothesis only; no proven theorem links arithmetic phi to double-scale IR/UV roots",
            "frobenius_reading": "Tier C reading only",
        },
        "entries": entries,
    }
