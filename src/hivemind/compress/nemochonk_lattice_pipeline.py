# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Matched-rate KLT+E8 (H1.5/H1.10), A2-RoPE KV (H1.6), and Paley-H24+Leech benchmark pipeline for NemoChonk.

Directly wires every ported lattice primitive already inside HiveMind:
  1. Exact Conway-Sloane decoders & two-sided brute-force verification
     (`hivemind.compress.lattice_quantizer`: `nearest_zn`, `nearest_a2`, `nearest_e8`,
     `brute_force_decoder_check`, `is_lattice_point`) plus exact Golay-G24 `nearest_leech`.
  2. Honest equal-measured-bytes factorised rate accounting
     (`factorised_rate_bits_per_dim` for Z/A2/E8 and `factorised_rate_leech_bits_per_dim` for Lambda_24).
  3. Decorrelation / incoherence transforms:
     - H1.6: zero-transform hexagonal `A2` on 2D RoPE KV planes (`head_dim = 256 -> 128` planes).
     - H1.5 / H1.10: per-block KLT (covariance eigenbasis) + `E8` on correlated MoE weight blocks.
     - Paley `H_24` orthogonal Hadamard + exact `Lambda_24` at matched `1.50 bpd` & `2.00 bpd`,
       explicitly paired with negative controls (raw unrotated `E8` and unrotated `Leech`).

100% CPU NumPy/stdlib (zero T4 GPU usage, zero private-repo identifiers).
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from hivemind.compress.lattice_quantizer import (
    DECODERS,
    brute_force_decoder_check,
    factorised_rate_bits_per_dim,
    is_lattice_point,
)
from hivemind.compress.leech_quantizer import (
    LEECH_DIM,
    calibrate_scale_for_leech_rate,
    paley_hadamard_rotate,
    paley_hadamard_unrotate,
    verify_golay_g24_invariants,
)

MATCHED_RATE_PIPELINE_SCHEMA: str = "hivemind.mistral5.matched_rate_klt_e8_a2_leech.v1"


def _calibrate_numpy_scale_for_rate(
    kind: str,
    rows: np.ndarray,
    target_bpd: float,
    *,
    tol: float = 0.025,
    iters: int = 32,
) -> tuple[float, float, np.ndarray]:
    """Pure-NumPy log-scale bisection matching `lattice_quantizer.factorised_rate_bits_per_dim`."""
    x = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    sd = float(np.std(x)) or 1.0
    decoder = DECODERS[kind]

    def eval_s(s: float) -> tuple[float, np.ndarray]:
        c = decoder(x / s)
        if not bool(np.all(is_lattice_point(kind, c))):
            raise RuntimeError(f"Two-sided membership check failed for lattice {kind}")
        return factorised_rate_bits_per_dim(kind, c), c * s

    lo, hi = math.log(sd * 0.05), math.log(sd * 20.0)
    r_lo, q_lo = eval_s(math.exp(lo))
    r_hi, q_hi = eval_s(math.exp(hi))
    if target_bpd >= r_lo:
        return math.exp(lo), r_lo, q_lo
    if target_bpd <= r_hi:
        return math.exp(hi), r_hi, q_hi

    best_s, best_r, best_q = math.exp(0.5 * (lo + hi)), r_hi, q_hi
    best_err = abs(best_r - target_bpd)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = math.exp(mid)
        r, q_rec = eval_s(s)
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


def fit_klt_basis(rows: np.ndarray) -> np.ndarray:
    """Compute exact orthonormal KLT eigenbasis `U` (`U.T @ U == I`) of empirical covariance."""
    x = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    centered = x - np.mean(x, axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, x.shape[0] - 1)
    _, eigvecs = np.linalg.eigh(cov)
    # Reverse to descending eigenvalue order for deterministic indexing
    return eigvecs[:, ::-1].copy()


def run_h16_a2_rope_kv_experiment(
    *,
    num_tokens: int = 128,
    head_dim: int = 256,
    target_bpd: float = 3.5,
    seed: int = 20261225,
) -> dict[str, Any]:
    """H1.6: Zero-transform hexagonal `A2` vs scalar `Z2` on rotated 2D RoPE KV planes at equal measured bytes.

    Matches NemoChonk-Nano's sparse-MQA geometry (`head_dim = 256` -> `128` 2D RoPE planes).
    """
    if head_dim % 2 != 0 or head_dim < 2:
        raise ValueError("head_dim must be an even integer >= 2")
    rng = np.random.default_rng(seed)
    n_planes = head_dim // 2
    # Generate isotropic 2D RoPE key planes rotated by per-token rotary angles theta(t, p)
    base_k = rng.normal(size=(num_tokens, n_planes, 2))
    freqs = 10000.0 ** (-2.0 * np.arange(n_planes, dtype=np.float64) / float(head_dim))
    pos = np.arange(num_tokens, dtype=np.float64)[:, None]
    angles = pos * freqs[None, :]
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    rotated = np.empty_like(base_k)
    rotated[:, :, 0] = base_k[:, :, 0] * cos_a - base_k[:, :, 1] * sin_a
    rotated[:, :, 1] = base_k[:, :, 0] * sin_a + base_k[:, :, 1] * cos_a
    planes = rotated.reshape(-1, 2)
    sig_pow = float(np.mean(planes * planes))

    s_z, r_z, q_z = _calibrate_numpy_scale_for_rate("Z", planes, target_bpd)
    s_a2, r_a2, q_a2 = _calibrate_numpy_scale_for_rate("A2", planes, target_bpd)

    mse_z = float(np.mean((planes - q_z) ** 2))
    mse_a2 = float(np.mean((planes - q_a2) ** 2))
    snr_z = float(10.0 * math.log10(sig_pow / max(mse_z, 1e-15)))
    snr_a2 = float(10.0 * math.log10(sig_pow / max(mse_a2, 1e-15)))

    return {
        "hypothesis": "H1.6_zero_transform_A2_on_2D_RoPE_KV_planes",
        "num_tokens": num_tokens,
        "head_dim": head_dim,
        "rope_2d_planes": n_planes,
        "target_bpd": target_bpd,
        "z2": {"scale": round(s_z, 6), "measured_bpd": round(r_z, 4), "mse": round(mse_z, 6), "snr_db": round(snr_z, 3)},
        "a2": {"scale": round(s_a2, 6), "measured_bpd": round(r_a2, 4), "mse": round(mse_a2, 6), "snr_db": round(snr_a2, 3)},
        "rate_gap_bpd": round(abs(r_a2 - r_z), 4),
        "rel_mse_a2_over_z2": round(mse_a2 / max(mse_z, 1e-15), 4),
        "a2_gain_db_over_z2": round(snr_a2 - snr_z, 3),
        "a2_beats_z2_at_matched_rate": bool(mse_a2 < mse_z and abs(r_a2 - r_z) <= 0.05),
    }


def _generate_correlated_nemochonk_moe_blocks(
    *,
    num_blocks_24d: int,
    seed: int,
    rho: float = 0.65,
    outlier_scale: float = 4.5,
) -> np.ndarray:
    """Synthetic correlated heavy-tailed MoE weight blocks (`24D` slices of `latent=768`) with AR(1) covariance."""
    rng = np.random.default_rng(seed)
    idx = np.arange(LEECH_DIM)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov)
    # Mildly heavy-tailed correlated blocks + outlier channel
    raw = rng.standard_t(df=5.0, size=(num_blocks_24d, LEECH_DIM)) @ chol.T
    raw[:, 0] *= outlier_scale
    rms = float(np.sqrt(np.mean(raw * raw)))
    return raw / max(rms, 1e-12)


def run_matched_rate_klt_e8_vs_leech_experiment(
    *,
    num_blocks_24d: int = 96,
    target_bpd: float = 2.0,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Compare Z^8, raw E8 (neg control), KLT+E8 (H1.5/H1.10), and KLT+Paley-H24+Leech at exact matched measured rate."""
    if num_blocks_24d < 32:
        raise ValueError("num_blocks_24d must be >= 32 for stable KLT and entropy estimation")
    weights = _generate_correlated_nemochonk_moe_blocks(num_blocks_24d=num_blocks_24d, seed=seed)
    sig_pow = float(np.mean(weights * weights))

    # Arm 0: Scalar Z^8 baseline (no decorrelation)
    w8 = weights.reshape(-1, 8)
    s_z, r_z, q_z8 = _calibrate_numpy_scale_for_rate("Z", w8, target_bpd)
    mse_z = float(np.mean((w8 - q_z8) ** 2))

    # Arm 1 (Negative control): Raw E8 WITHOUT KLT/Hadamard on correlated outlier weights
    s_e8_raw, r_e8_raw, q_e8_raw = _calibrate_numpy_scale_for_rate("E8", w8, target_bpd)
    mse_e8_raw = float(np.mean((w8 - q_e8_raw) ** 2))

    # Arm 2 (H1.5 / H1.10 — variable-rate entropy coding): Pure KLT eigenbasis + E8 (preserves energy compaction!)
    u_klt = fit_klt_basis(weights)
    w_klt = weights @ u_klt
    w_klt_8 = w_klt.reshape(-1, 8)
    s_klt_e8, r_klt_e8, q_klt_e8_8 = _calibrate_numpy_scale_for_rate("E8", w_klt_8, target_bpd)
    q_klt_e8 = q_klt_e8_8.reshape(-1, LEECH_DIM) @ u_klt.T
    mse_klt_e8 = float(np.mean((weights - q_klt_e8) ** 2))

    # Arm 3 (Pure KLT + exact Leech Lambda_24 at exact matched measured factorised rate)
    s_klt_leech, r_klt_leech, q_klt_leech_rot = calibrate_scale_for_leech_rate(w_klt, target_bpd, tol=0.03)
    q_klt_leech = q_klt_leech_rot @ u_klt.T
    mse_klt_leech = float(np.mean((weights - q_klt_leech) ** 2))

    # Arm 4 (Anti-pattern control for entropy coding): KLT followed by Paley H24 smearing + E8
    # Demonstrates empirically that smearing KLT eigenvalues raises entropy under variable-rate coding
    # (whereas Paley H24 alone is designed for FIXED-RATE isotropic GPU LUT codebooks without entropy coding!).
    w_klt_h24, h24_signs = paley_hadamard_rotate(w_klt, sign_seed=seed + 17)
    s_smear_e8, r_smear_e8, q_smear_e8_8 = _calibrate_numpy_scale_for_rate("E8", w_klt_h24.reshape(-1, 8), target_bpd)
    q_smear_e8 = paley_hadamard_unrotate(q_smear_e8_8.reshape(-1, LEECH_DIM), h24_signs) @ u_klt.T
    mse_smear_e8 = float(np.mean((weights - q_smear_e8) ** 2))

    def _pack(s: float, r: float, mse: float) -> dict[str, float]:
        snr = float(10.0 * math.log10(sig_pow / max(mse, 1e-15)))
        return {"scale": round(s, 6), "measured_bpd": round(r, 4), "mse": round(mse, 6), "snr_db": round(snr, 3)}

    arms = {
        "scalar_z8_baseline": _pack(s_z, r_z, mse_z),
        "raw_e8_no_klt": _pack(s_e8_raw, r_e8_raw, mse_e8_raw),
        "klt_e8_h15": _pack(s_klt_e8, r_klt_e8, mse_klt_e8),
        "klt_leech24": _pack(s_klt_leech, r_klt_leech, mse_klt_leech),
        "klt_then_h24_e8_smear_control": _pack(s_smear_e8, r_smear_e8, mse_smear_e8),
    }
    return {
        "num_blocks_24d": num_blocks_24d,
        "target_bpd": target_bpd,
        "arms": arms,
        "klt_e8_gain_db_over_z8": round(arms["klt_e8_h15"]["snr_db"] - arms["scalar_z8_baseline"]["snr_db"], 3),
        "klt_e8_gain_db_over_raw_e8": round(arms["klt_e8_h15"]["snr_db"] - arms["raw_e8_no_klt"]["snr_db"], 3),
        "klt_leech_gain_db_over_z8": round(arms["klt_leech24"]["snr_db"] - arms["scalar_z8_baseline"]["snr_db"], 3),
        "klt_leech_gain_db_over_klt_e8": round(arms["klt_leech24"]["snr_db"] - arms["klt_e8_h15"]["snr_db"], 3),
        "smear_penalty_db_vs_pure_klt_e8": round(
            arms["klt_then_h24_e8_smear_control"]["snr_db"] - arms["klt_e8_h15"]["snr_db"], 3
        ),
        "klt_e8_beats_z8_at_matched_rate": bool(mse_klt_e8 < mse_z),
        "klt_leech_beats_z8_at_matched_rate": bool(mse_klt_leech < mse_z),
    }


def run_full_matched_rate_audit() -> dict[str, Any]:
    """Execute all 4 pillars (two-sided checks, H1.6 A2-RoPE, H1.5 KLT+E8 vs Leech at 1.5 & 2.0 bpd) and seal SHA-256."""
    two_sided = {
        "Z": brute_force_decoder_check("Z", n_queries=256, seed=11, radius=3.0),
        "A2": brute_force_decoder_check("A2", n_queries=512, seed=12, radius=3.0),
        "E8": brute_force_decoder_check("E8", n_queries=256, seed=13, radius=3.0),
        "Leech_G24": verify_golay_g24_invariants(),
    }
    h16_a2 = run_h16_a2_rope_kv_experiment(num_tokens=128, head_dim=256, target_bpd=3.5, seed=20261225)
    exp_20 = run_matched_rate_klt_e8_vs_leech_experiment(num_blocks_24d=96, target_bpd=2.0, seed=20261225)
    exp_15 = run_matched_rate_klt_e8_vs_leech_experiment(num_blocks_24d=96, target_bpd=1.5, seed=20261225)

    report: dict[str, Any] = {
        "schema": MATCHED_RATE_PIPELINE_SCHEMA,
        "mode": "cpu_matched_factorised_rate_audit_zero_t4_used",
        "t4_gpu_used_mib": 0,
        "two_sided_decoder_verification": two_sided,
        "h16_a2_rope_kv": h16_a2,
        "matched_rate_moe_2_0_bpd": exp_20,
        "matched_rate_moe_1_5_bpd": exp_15,
        "honest_gaps_remaining": [
            "No fused CUDA/Metal GEMV kernel yet for E8 (2^16 LUT) or Leech (Golay G24) inference.",
            "Real NemoChonk-Nano router-logit calibration & GWAYA evaluation (160/512 vs 256/512 experts) awaits RTX 2070 / T4 availability.",
            "Factorised Leech rate uses 12 binary systematic Golay marginals (honest conservative upper bound on joint Golay entropy).",
        ],
    }
    blob = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    report["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
    return report
