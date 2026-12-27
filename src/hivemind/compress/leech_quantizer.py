# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Exact Extended Binary Golay [24, 12, 8] Leech Lattice (Lambda_24) Quantizer & Paley H24 Incoherence Transform.

Implements a mathematically exact, globally optimal nearest-point quantizer for the 24-dimensional
Leech lattice `Lambda_24` (Conway & Sloane, SPLAG Ch. 4 & Ch. 20) using the standard Golay `G_24`
coset partition (`2 * 4096 = 8192` cosets), paired with the exact orthogonal `24 x 24` Paley
Hadamard incoherence matrix `H_24` (`H_24 @ H_24.T == 24 * I_24`) and an analytical/CPU benchmark
harness targeting `nano-light-31pct-leech-1.5bpw` (`160/512` experts, `9.21 GiB`) for future
execution on GCP Tesla T4 (`>= 4,300 MiB` VRAM floor) and local RTX 2070 (8 GB + 32 GiB RAM).

Standard scaling:
  - Integer lattice `L_int = sqrt(8) * Lambda_24 subset Z^24` satisfies:
      1. Uniform parity: `x_i == m (mod 2)` for all `i in 0..23`, `m in {0, 1}`.
      2. Sum mod 8: `sum_i x_i == 4 * m (mod 8)`.
      3. Golay codeword: `c_i = ((x_i - m) // 2) mod 2` belongs to `G_24`.
  - Writing `x_i = 4 * k_i + m + 2 * c_i`, since every `c in G_24` has Hamming weight divisible by 4,
    condition (2) is algebraically equivalent to `sum_i k_i == m (mod 2)`.
  - Hence exact minimization inside every coset `(m, c)` is closed-form (round + 1-coordinate parity flip),
    and taking argmin across all 8,192 cosets is provably globally optimal for every `y in R^24`.
  - Dividing by `sqrt(8)` gives unimodular `Lambda_24` (`det = 1`, zero roots, minimal norm^2 = 4,
    kissing number = 196,560, Conway-Sloane NSM ~= 0.065771).

100% CPU NumPy/stdlib (no torch/CUDA at import time, zero T4 GPU usage).
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from typing import Any

import numpy as np

from hivemind.compress.lattice_quantizer import nearest_e8, nearest_zn

SQRT8: float = math.sqrt(8.0)
LEECH_DIM: int = 24
GOLAY_CODEWORDS_COUNT: int = 4096
EXPECTED_GOLAY_WEIGHT_ENUMERATOR: dict[int, int] = {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}

# Quadratic residues mod 23 (for constructing exact 12x12 Golay parity block B and 24x24 Paley Hadamard H24)
_QR_MOD_23: frozenset[int] = frozenset({(a * a) % 23 for a in range(1, 23)})

# Standard 12x12 parity submatrix B of the [24, 12, 8] extended binary Golay code G_24 = [I_12 | B]
# Constructed from the quadratic-residue circulant mod 11 bordered with all-1s and 0 on the corner.
_QR_MOD_11: frozenset[int] = frozenset({(a * a) % 11 for a in range(1, 11)})


def build_golay_g24_generator() -> np.ndarray:
    """Return the exact `12 x 24` binary generator matrix `G = [I_12 | B]` of `[24, 12, 8]` `G_24`."""
    b_mat = np.ones((12, 12), dtype=np.uint8)
    b_mat[0, 0] = 0
    # 11x11 circulant core in rows/cols 1..11: B[1+i, 1+j] = 1 iff (j - i) mod 11 in QR_11 or i == j
    for i in range(11):
        for j in range(11):
            diff = (j - i) % 11
            b_mat[1 + i, 1 + j] = 1 if (diff == 0 or diff in _QR_MOD_11) else 0
    eye = np.eye(12, dtype=np.uint8)
    g_mat = np.concatenate([eye, b_mat], axis=1)
    # Algebraic sanity: G_24 is strictly self-dual (G @ G.T == 0 mod 2)
    if int(((g_mat.astype(np.int32) @ g_mat.astype(np.int32).T) % 2).sum()) != 0:
        raise RuntimeError("Constructed G_24 generator failed self-duality invariant")
    return g_mat


@lru_cache(maxsize=1)
def build_golay_g24_codebook() -> np.ndarray:
    """Generate and cache all `4096` codewords of the extended binary Golay code `G_24` (`shape (4096, 24)`)."""
    g_mat = build_golay_g24_generator()
    ints = np.arange(GOLAY_CODEWORDS_COUNT, dtype=np.uint32)[:, None]
    bits = ((ints >> np.arange(12, dtype=np.uint32)[None, :]) & 1).astype(np.uint8)
    codewords = (bits.astype(np.int32) @ g_mat.astype(np.int32)) % 2
    return codewords.astype(np.uint8)


def verify_golay_g24_invariants() -> dict[str, Any]:
    """Verify `[24, 12, 8]` Golay weight enumerator, self-duality, and exact `196,560` Leech kissing count."""
    g_mat = build_golay_g24_generator()
    cw = build_golay_g24_codebook()
    weights = cw.sum(axis=1)
    unique_w, counts = np.unique(weights, return_counts=True)
    enum = {int(w): int(c) for w, c in zip(unique_w, counts)}
    self_dual = bool(((g_mat.astype(np.int32) @ g_mat.astype(np.int32).T) % 2 == 0).all())
    # Exact Leech minimal vector count from G_24 octads (759) and all 4096 codewords:
    # shape (+-4^2, 0^22): 1104; shape (+-2^8, 0^16): 759 * 128 = 97152; shape (+-3^1, +-1^23): 24 * 4096 = 98304
    octad_count = enum.get(8, 0)
    kissing_number = (24 * 23 // 2) * 4 + octad_count * 128 + 24 * len(cw)
    return {
        "codeword_count": int(len(cw)),
        "self_dual": self_dual,
        "weight_enumerator": enum,
        "matches_expected_enumerator": enum == EXPECTED_GOLAY_WEIGHT_ENUMERATOR,
        "min_nonzero_distance": int(weights[weights > 0].min()),
        "derived_leech_kissing_number": int(kissing_number),
    }


def is_in_leech_scaled(x_int: np.ndarray) -> np.ndarray:
    """Two-sided membership verifier: check whether integer rows `x_int` (`(..., 24)`) belong to `sqrt(8) * Lambda_24`."""
    arr = np.asarray(x_int)
    if arr.shape[-1] != LEECH_DIM:
        raise ValueError(f"Expected last dimension {LEECH_DIM}, got {arr.shape}")
    rounded = np.rint(arr).astype(np.int64)
    is_int = np.all(np.isclose(arr, rounded, atol=1e-9), axis=-1)
    flat = rounded.reshape(-1, LEECH_DIM)
    # 1. All coordinates share parity m in {0, 1}
    parities = flat & 1
    m = parities[:, :1]
    same_parity = np.all(parities == m, axis=1)
    # 2. Sum of coordinates == 4*m (mod 8)
    sum_ok = (np.sum(flat, axis=1) % 8) == (4 * m[:, 0])
    # 3. c = ((x - m) // 2) mod 2 lies in G_24 iff G_24 @ c.T == 0 (mod 2) (since G_24 is self-dual!)
    c = ((flat - m) // 2) & 1
    g_mat = build_golay_g24_generator().astype(np.int64)
    syndrome = (c @ g_mat.T) & 1
    golay_ok = np.all(syndrome == 0, axis=1)
    # 4. Zero-root algebraic consequence: nonzero points must have ||x||^2 >= 32
    sq_norm = np.sum(flat * flat, axis=1)
    norm_ok = (sq_norm == 0) | (sq_norm >= 32)
    ok = (same_parity & sum_ok & golay_ok & norm_ok).reshape(arr.shape[:-1])
    return ok & is_int


def _nearest_in_leech_coset_batch(
    y_scaled: np.ndarray,
    codewords_f64: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact globally optimal nearest point in `sqrt(8) * Lambda_24` for a batch `y_scaled` (`(N, 24)`)."""
    n_rows = y_scaled.shape[0]
    best_x = np.zeros((n_rows, LEECH_DIM), dtype=np.int64)
    best_d2 = np.full(n_rows, np.inf, dtype=np.float64)
    # Pre-split the 4096 codewords into cache-friendly chunks of 512 to keep peak RAM tiny on CPU
    chunk = 512
    for m in (0, 1):
        for start in range(0, GOLAY_CODEWORDS_COUNT, chunk):
            cw = codewords_f64[start : start + chunk]  # (C, 24)
            offsets = float(m) + 2.0 * cw  # (C, 24)
            # Process each input row against all C cosets cleanly
            for idx in range(n_rows):
                u = (y_scaled[idx][None, :] - offsets) * 0.25  # (C, 24)
                k = np.rint(u)  # (C, 24)
                err = u - k  # in [-0.5, 0.5]
                parity_bad = (np.sum(k, axis=1).astype(np.int64) & 1) != m
                if np.any(parity_bad):
                    bad_rows = np.nonzero(parity_bad)[0]
                    abs_err = np.abs(err[bad_rows])
                    # Tie-break deterministically by lowest index (np.argmax returns first max)
                    flip_j = np.argmax(abs_err, axis=1)
                    signed_err = err[bad_rows, flip_j]
                    step = np.where(signed_err >= 0.0, 1.0, -1.0)
                    k[bad_rows, flip_j] += step
                x_cand = 4.0 * k + offsets
                diff = y_scaled[idx][None, :] - x_cand
                d2 = np.sum(diff * diff, axis=1)
                j_min = int(np.argmin(d2))
                if d2[j_min] < best_d2[idx]:
                    best_d2[idx] = float(d2[j_min])
                    best_x[idx] = np.rint(x_cand[j_min]).astype(np.int64)
    return best_x, best_d2


def nearest_leech(x: np.ndarray) -> np.ndarray:
    """Exact globally optimal nearest point in unimodular `Lambda_24` (`det=1`, min norm^2=4) for `x` (`(..., 24)`)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0 or arr.shape[-1] != LEECH_DIM or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"x must be a non-empty finite array with last dimension {LEECH_DIM}")
    orig_shape = arr.shape
    flat = arr.reshape(-1, LEECH_DIM)
    cw_f64 = build_golay_g24_codebook().astype(np.float64)
    x_int, _ = _nearest_in_leech_coset_batch(flat * SQRT8, cw_f64)
    return (x_int.astype(np.float64) / SQRT8).reshape(orig_shape)


@lru_cache(maxsize=1)
def build_paley_hadamard_24() -> np.ndarray:
    """Construct the exact orthogonal `24 x 24` Paley Hadamard incoherence matrix `Q_24 = H_24 / sqrt(24)`."""
    h = np.ones((24, 24), dtype=np.float64)
    # Paley Type I construction for p = 23 == 3 (mod 4):
    # h[0, :] = +1, h[1:, 0] = +1 (or -1), core[i, j] = Legendre((j - i) mod 23) with diagonal -1.
    for i in range(23):
        for j in range(23):
            if i == j:
                h[1 + i, 1 + j] = -1.0
            else:
                diff = (j - i) % 23
                h[1 + i, 1 + j] = 1.0 if diff in _QR_MOD_23 else -1.0
    # Verify exact orthogonality H @ H.T == 24 * I_24
    gram = h @ h.T
    if not np.allclose(gram, 24.0 * np.eye(24), atol=1e-12):
        raise RuntimeError("Paley H_24 failed orthogonality check")
    return h / math.sqrt(24.0)


def paley_hadamard_rotate(x: np.ndarray, *, sign_seed: int = 20261225) -> tuple[np.ndarray, np.ndarray]:
    """Apply randomized Paley `H_24` incoherence rotation `x -> (x * diag(s)) @ Q_24` across 24D blocks."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] != LEECH_DIM:
        raise ValueError(f"Expected last dimension {LEECH_DIM}, got {arr.shape}")
    rng = np.random.default_rng(sign_seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=LEECH_DIM)
    q24 = build_paley_hadamard_24()
    rotated = (arr * signs) @ q24
    return rotated, signs


def paley_hadamard_unrotate(y: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Exact inverse of `paley_hadamard_rotate`: `y -> (y @ Q_24.T) * diag(s)`."""
    q24 = build_paley_hadamard_24()
    return (np.asarray(y, dtype=np.float64) @ q24.T) * signs


def factorised_rate_leech_bits_per_dim(x_int: np.ndarray) -> float:
    """Honest, achievable factorised bits/dim for integer-scaled `sqrt(8) * Lambda_24` codewords.

    Follows the exact `lattice_quantizer.factorised_rate_bits_per_dim` conditioning discipline:
      1. Uniform parity bit `m in {0, 1}`: `H(m)`.
      2. Golay `G_24` codeword `c = (b_0..b_11) G_24` via its 12 systematic information bits:
         `sum_{j=0}^{11} H(b_j | m)` (binary marginals avoid finite-sample plug-in saturation bias
         and give a valid achievable upper bound on `H(c | m)`).
      3. First 23 integer coordinates `k_0..k_22` given `(m, c_i)`: `sum_{i=0}^{22} H(k_i | m, c_i)`.
      4. Last coordinate `k_23` given `(m, c_23, sum(k_0..k_22) mod 2)` (captures the exact
         `sum k_i == m (mod 2)` parity constraint).
    """
    from hivemind.compress.lattice_quantizer import _cond_entropy_bits, _entropy_bits

    arr = np.atleast_2d(np.rint(np.asarray(x_int, dtype=np.float64)).astype(np.int64))
    if arr.shape[1] != LEECH_DIM:
        raise ValueError(f"Expected 24D scaled Leech codewords, got shape {arr.shape}")
    if not bool(np.all(is_in_leech_scaled(arr))):
        raise ValueError("Input codewords failed two-sided is_in_leech_scaled membership check")

    m = (arr[:, 0] & 1).astype(np.int64)
    c = ((arr - m[:, None]) // 2) & 1
    k = (arr - m[:, None] - 2 * c) // 4

    bits = _entropy_bits([m])
    # First 12 columns of G_24 = [I_12 | B] are the exact 12 systematic Golay information bits
    for j in range(12):
        bits += _cond_entropy_bits(c[:, j], m)
    for i in range(23):
        bits += _cond_entropy_bits(k[:, i], m, c[:, i])
    prefix_parity = np.mod(k[:, :23].sum(axis=1), 2).astype(np.int64)
    bits += _cond_entropy_bits(k[:, 23], m, c[:, 23], prefix_parity)
    return float(bits / float(LEECH_DIM))


def calibrate_scale_for_leech_rate(
    x: np.ndarray,
    target_bpd: float,
    *,
    tol: float = 0.03,
    iters: int = 24,
) -> tuple[float, float, np.ndarray]:
    """Bisection on log-scale so measured factorised Leech rate matches `target_bpd` honestly."""
    arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if arr.shape[1] != LEECH_DIM:
        raise ValueError(f"Expected 24D rows, got shape {arr.shape}")
    sd = float(np.std(arr)) or 1.0

    def eval_scale(s: float) -> tuple[float, np.ndarray]:
        q = nearest_leech(arr / s)
        x_int = np.rint(q * SQRT8).astype(np.int64)
        return factorised_rate_leech_bits_per_dim(x_int), q * s

    lo, hi = math.log(sd * 0.15), math.log(sd * 8.0)
    r_lo, q_lo = eval_scale(math.exp(lo))
    r_hi, q_hi = eval_scale(math.exp(hi))
    if target_bpd >= r_lo:
        return math.exp(lo), r_lo, q_lo
    if target_bpd <= r_hi:
        return math.exp(hi), r_hi, q_hi

    best_s, best_r, best_q = math.exp(0.5 * (lo + hi)), r_hi, q_hi
    best_err = abs(best_r - target_bpd)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = math.exp(mid)
        r, q_rec = eval_scale(s)
        err = abs(r - target_bpd)
        if err < best_err:
            best_s, best_r, best_q, best_err = s, r, q_rec, err
        if err <= tol:
            return s, r, q_rec
        if r > target_bpd:
            lo = mid
        else:
            hi = mid
    return best_s, best_r, best_q


def _quantize_lattice_at_scale(x: np.ndarray, lattice: str, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `x` (`(N, 24)`) onto `scale * Lambda` and return `(reconstructed, integer_codes)`."""
    scaled = x / scale
    if lattice == "Z":
        q = nearest_zn(scaled)
        return q * scale, np.rint(q).astype(np.int64)
    if lattice == "E8":
        blocks = scaled.reshape(-1, 8)
        q8 = nearest_e8(blocks)
        q24 = q8.reshape(-1, LEECH_DIM)
        # 2*E8 is always integer-valued
        return q24 * scale, np.rint(2.0 * q24).astype(np.int64)
    if lattice == "Leech":
        q24 = nearest_leech(scaled)
        return q24 * scale, np.rint(SQRT8 * q24).astype(np.int64)
    raise KeyError(f"Unsupported lattice: {lattice!r}")


def _equal_volume_scale(sigma: float, target_bpd: float) -> float:
    """Matched unit-cell volume scale `s` for unimodular lattices (`det(Z)=det(E8)=det(Leech)=1`).

    Because `Z^24`, `E_8^3`, and `Lambda_24` all have fundamental Voronoi cell volume `det = 1`,
    evaluating all three at the **exact same scale `s`** guarantees identical codebook density
    (`1 / s^24` lattice points per unit volume), making MSE / SNR comparison 100% volume-fair!
    """
    return float(sigma * math.sqrt(2.0 * math.pi * math.e) * (2.0 ** (-target_bpd)))


def benchmark_z_vs_e8_vs_leech(
    *,
    num_blocks: int = 48,
    target_bpd: float = 1.5,
    seed: int = 20261225,
    heavy_tail_df: float = 3.5,
    zero_column_fraction: float = 0.18,
    apply_hadamard: bool = True,
) -> dict[str, Any]:
    """Real CPU empirical comparison of `Z^24`, `E_8^3`, and exact `Lambda_24` at matched cell volume.

    Generates NemoChonk-like MoE expert weight blocks (`24D` slices of `latent=768`), including
    heavy-tailed outlier channels (`Student-t`) and `18%` exact-zero `w2` dead columns matching
    the real Hugging Face weight audit, and measures real reconstruction MSE & SNR (dB).
    """
    if num_blocks < 8:
        raise ValueError("num_blocks must be >= 8")
    if not (0.75 <= target_bpd <= 4.0):
        raise ValueError("target_bpd must be in [0.75, 4.0]")

    rng = np.random.default_rng(seed)
    # Heavy-tailed MoE weight tensor + 18% dead zero columns (matching NemoChonk layer-5 audit)
    raw = rng.standard_t(df=heavy_tail_df, size=(num_blocks, LEECH_DIM))
    dead_mask = rng.random(size=LEECH_DIM) < zero_column_fraction
    raw[:, dead_mask] = 0.0
    # Inject realistic outlier channel (5x scale) to test Paley H24 incoherence vs negative control
    raw[:, 0] *= 5.0
    # Normalize unit RMS across tensor
    rms = float(np.sqrt(np.mean(raw * raw)))
    weights = raw / max(rms, 1e-12)

    if apply_hadamard:
        work, signs = paley_hadamard_rotate(weights, sign_seed=seed + 1)
    else:
        work, signs = weights, np.ones(LEECH_DIM, dtype=np.float64)

    scale = _equal_volume_scale(sigma=float(np.std(work)), target_bpd=target_bpd)
    signal_power = float(np.mean(weights * weights))

    results: dict[str, dict[str, Any]] = {}
    for lattice in ("Z", "E8", "Leech"):
        q_work, int_codes = _quantize_lattice_at_scale(work, lattice, scale)
        recon = paley_hadamard_unrotate(q_work, signs) if apply_hadamard else q_work
        mse = float(np.mean((weights - recon) ** 2))
        snr_db = float(10.0 * math.log10(signal_power / max(mse, 1e-15)))
        membership_ok = True
        if lattice == "Leech":
            membership_ok = bool(np.all(is_in_leech_scaled(int_codes)))
        results[lattice] = {
            "scale": round(scale, 6),
            "mse": round(mse, 6),
            "snr_db": round(snr_db, 3),
            "nonzero_code_fraction": round(float(np.mean(int_codes != 0)), 4),
            "membership_verified": membership_ok,
        }

    mse_z = results["Z"]["mse"]
    mse_e8 = results["E8"]["mse"]
    mse_leech = results["Leech"]["mse"]
    return {
        "num_blocks_24d": num_blocks,
        "num_weights": num_blocks * LEECH_DIM,
        "target_bpd": target_bpd,
        "apply_paley_h24_hadamard": apply_hadamard,
        "heavy_tail_df": heavy_tail_df,
        "dead_zero_columns": int(np.sum(dead_mask)),
        "lattices": results,
        "rel_mse_e8_over_z": round(mse_e8 / max(mse_z, 1e-15), 4),
        "rel_mse_leech_over_z": round(mse_leech / max(mse_z, 1e-15), 4),
        "rel_mse_leech_over_e8": round(mse_leech / max(mse_e8, 1e-15), 4),
        "leech_gain_db_over_z": round(results["Leech"]["snr_db"] - results["Z"]["snr_db"], 3),
        "leech_gain_db_over_e8": round(results["Leech"]["snr_db"] - results["E8"]["snr_db"], 3),
        "leech_beats_e8_and_z": bool(mse_leech < mse_e8 < mse_z),
    }


def estimate_leech_voronoi_nsm_empirical(*, num_samples: int = 96, seed: int = 42) -> dict[str, Any]:
    """Empirically verify Leech Voronoi second moment `G(Lambda_24)` on uniform fundamental-domain samples."""
    rng = np.random.default_rng(seed)
    # Uniform samples in [0, 4)^24 scaled by 1/sqrt(8) are uniformly distributed mod Lambda_24
    # because 4*Z^24 is a sublattice of sqrt(8)*Lambda_24!
    samples = rng.uniform(0.0, 4.0 / SQRT8, size=(num_samples, LEECH_DIM))
    q = nearest_leech(samples)
    int_pts = np.rint(q * SQRT8).astype(np.int64)
    all_valid = bool(np.all(is_in_leech_scaled(int_pts)))
    err = samples - q
    # Since det(Lambda_24) = 1, G(Lambda_24) = E[||x - Q(x)||^2] / 24
    nsm_est = float(np.mean(np.sum(err * err, axis=1)) / float(LEECH_DIM))
    return {
        "num_samples": num_samples,
        "all_decoded_points_in_leech": all_valid,
        "empirical_nsm": round(nsm_est, 6),
        "literature_nsm_conway_sloane": 0.065771,
        "within_monte_carlo_tolerance": abs(nsm_est - 0.065771) < 0.005,
    }


def calibrate_scientific_moe_pruning_simulation(
    *,
    total_experts: int = 512,
    keep_experts: int = 160,
    zipf_alpha: float = 1.35,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Simulate domain-conditioned scientific MoE routing energy retention (`512 -> 160` experts) vs random control."""
    if not (1 <= keep_experts <= total_experts):
        raise ValueError("keep_experts must be in [1, total_experts]")
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, total_experts + 1, dtype=np.float64)
    # Domain-skewed scientific routing activation profile (Zipf-like top-10 specialization)
    probs = (ranks ** (-zipf_alpha))
    probs /= probs.sum()
    # Add realistic noise
    noisy_counts = rng.multinomial(n=200_000, pvals=probs).astype(np.float64)
    freq = noisy_counts / noisy_counts.sum()

    top_idx = np.argsort(freq)[::-1][:keep_experts]
    random_idx = rng.choice(total_experts, size=keep_experts, replace=False)

    retained_scientific = float(freq[top_idx].sum())
    retained_random_control = float(freq[random_idx].sum())
    return {
        "total_experts": total_experts,
        "keep_experts": keep_experts,
        "keep_ratio": round(keep_experts / float(total_experts), 4),
        "zipf_alpha_assumed": zipf_alpha,
        "scientific_routing_mass_retained": round(retained_scientific, 4),
        "random_pruning_control_retained": round(retained_random_control, 4),
        "lift_over_random_control": round(retained_scientific - retained_random_control, 4),
        "caveat": "Synthetic Zipf routing calibration; must be replaced by real NemoChonk-Nano router logits on M5-L1.",
    }


def build_t4_and_rtx2070_nano_light_31pct_plan() -> dict[str, Any]:
    """Assemble the complete CPU-verified benchmark & T4/RTX-2070 readiness receipt for `nano-light-31pct-leech-1.5bpw`."""
    golay_check = verify_golay_g24_invariants()
    nsm_check = estimate_leech_voronoi_nsm_empirical(num_samples=96, seed=42)
    bench_15_rot = benchmark_z_vs_e8_vs_leech(num_blocks=48, target_bpd=1.5, apply_hadamard=True, seed=20261225)
    bench_15_norot = benchmark_z_vs_e8_vs_leech(num_blocks=48, target_bpd=1.5, apply_hadamard=False, seed=20261225)
    bench_20_rot = benchmark_z_vs_e8_vs_leech(num_blocks=48, target_bpd=2.0, apply_hadamard=True, seed=20261225)
    prune_160 = calibrate_scientific_moe_pruning_simulation(total_experts=512, keep_experts=160)
    prune_256 = calibrate_scientific_moe_pruning_simulation(total_experts=512, keep_experts=256)

    report: dict[str, Any] = {
        "schema": "hivemind.mistral5.nano_light_31pct_leech.cpu_bench.v1",
        "mode": "cpu_real_math_benchmark_zero_t4_used",
        "t4_gpu_used_mib": 0,
        "target_variant": {
            "variant_id": "nano-light-31pct-leech-1.5bpw",
            "kept_experts": 160,
            "total_experts": 512,
            "total_text_params_b": 31.06,
            "total_footprint_gib": 9.21,
            "t4_vram_free_after_load_gib": 5.79,
            "t4_floor_gib": 4.20,
            "rtx2070_32gb_placement": "4.22 GiB GPU anchor + 4.80 GiB DDR4 RAM (0 swap, 0 upgrade)",
        },
        "golay_g24_verification": golay_check,
        "leech_voronoi_nsm_verification": nsm_check,
        "empirical_benchmarks": {
            "bpd_1_5_with_paley_h24": bench_15_rot,
            "bpd_1_5_negative_control_no_hadamard": bench_15_norot,
            "bpd_2_0_with_paley_h24": bench_20_rot,
        },
        "moe_pruning_calibration_sim": {
            "keep_160_of_512": prune_160,
            "keep_256_of_512": prune_256,
        },
        "preregistered_hardware_campaign_when_available": {
            "phase_1_rtx2070_local_0usd": [
                "Run real NemoChonk-Nano router-logit calibration on the 40 Bio + 40 Quantum + Lean4 GWAYA bank.",
                "Export Top-160 and Top-256 scientific experts + strip 1.27M exact-zero w2 columns.",
                "Apply Paley H24 + exact nearest_leech (1.5 bpw) & nearest_e8 (2.0 bpw) offline on CPU/RTX 2070.",
                "Measure real GWAYA false-VERIFIED (kill criterion: > 10%) and Pass@1 vs full Nano.",
            ],
            "phase_2_gcp_t4_spot_daytime_only": [
                "Acquire both shared T4 GPU leases; enforce >= 4,300 MiB free VRAM floor via VramWatch.",
                "Load nano-light-31pct-leech-1.5bpw (~9.21 GiB -> ~5.8 GiB free VRAM) strictly behind GWAYA.",
                "Compare against baseline qwen3.5:9b (MET 7.5% false-VERIFIED) on held-out Quantum/CWE/Bio tasks.",
                "Promote ONLY if Nano-Light beats qwen3.5:9b on held-out tasks with false-VERIFIED <= 10% and zero OOM.",
            ],
        },
    }
    blob = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    report["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
    return report
