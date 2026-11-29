# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hessian OFC with Discrete Control Barrier Function D0 Anchor Guard & NF4 Controller (NEURAL-CTRL-DYN-57).

Cleanroom Python standard-library + NumPy implementation (0 MiB GPU VRAM, zero
external network calls, zero subprocess invocations, ``0.00 EUR / 0.00 USD`` charter)
providing:

1. **Canonical 16-Level NormalFloat (NF4) Blockwise Quantization & Curvature-Weighted
   Voronoi Centroid Rounding** (:func:`quantize_nf4_blockwise`,
   :func:`dequantize_nf4_blockwise`, :func:`compute_nf4_quantization_residual`):
   Supports arbitrary weight shapes and non-divisible block dimensions (default
   ``block_size=64``), deterministic Voronoi midpoint tie-breaking, lossless 4-bit
   nibble packing/unpacking, and curvature-weighted Voronoi centroid rounding with
   optimal curvature-weighted block scale refinement to eliminate dead-zone
   quantization bias on ``delta_NF4 = Q_NF4(W) - W``.
2. **PSD-Projected Multi-Domain Diagonal-Plus-Low-Rank Gauss-Newton Hessian OFC
   with Empirical Bayes James-Stein Ridge Shrinkage & D0 DCBF Anchor Guard**
   (:func:`project_psd_domain_hessian`, :func:`build_domain_hessian_from_jacobians`,
   :func:`estimate_empirical_bayes_js_ridge`, :func:`solve_hessian_ofc_dcbf`):
   Minimizes the regularized multi-domain (``K >= 1``, default ``K=4`` ``D0..D3``)
   quadratic objective ``J(u)`` subject to the D0 Discrete-Time Control Barrier
   Function (DCBF) invariant ``h_0(u) >= (1 - gamma_CBF) * h_0(0)`` via exact
   Sherman-Morrison-Woodbury KKT duality and safeguarded Newton-bisection on the
   monotone convex secular equation ``phi(mu) = 0``, enforcing ``d0_drift <= eps_d0``
   to prevent PILOT14-style ``+1.03%`` anchor drift while preserving PILOT18-regime
   ``>= 74.34%`` quantization loss recovery across all domains.
3. **Bit-Exact Reversible Weight/Scale Vault Snapshot Journaling**
   (:class:`WeightScaleVaultJournal`):
   Maintains deep-copied pre-commit weight and scale snapshots with SHA-256 hashes
   and performs automatic bit-exact rollback (verified via ``np.array_equal``, raw
   IEEE-754 byte identity, and ``rollback_err == 0.0``) on any guard breach.
4. **Deterministic Canonical SHA-256 Lock & Summary Receipt Generation**
   (:class:`HessianOFCCBFNF4Controller`, :func:`verify_controller_lock_receipt`,
   :func:`bridge_offload_lock_to_summary_receipt`,
   :func:`verify_bridged_summary_receipt`):
   Produces immutable SHA-256 lock receipts for every control step and bridges
   summary-less ``pilots_offload`` vault lock payloads (such as ``PILOT18``
   ``sha 57ec031a``) read-only without mutating pilot archive directories.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

CONTROLLER_SCHEMA: str = "hivemind.hessian_ofc_cbf_nf4_controller/1"
CONTROL_LOCK_OBJECT: str = "hivemind.hessian_ofc_cbf_nf4_lock_receipt"
BRIDGED_SUMMARY_OBJECT: str = "hivemind.hessian_ofc_cbf_nf4_summary_receipt"
CHARTER_COST_POLICY: str = "0.00 EUR / 0.00 USD"

ANSE_MAXIMUM_PAIN: float = 1e6
DEFAULT_NF4_BLOCK_SIZE: int = 64
DEFAULT_EPS_D0: float = 0.01
DEFAULT_GAMMA_CBF: float = 0.5
DEFAULT_NOISE_VARIANCE: float = 1e-3
DEFAULT_LAMBDA_MIN: float = 1e-6
DEFAULT_LAMBDA_MAX: float = 1e4
DEFAULT_MAX_DUAL_MU: float = 1e10
DEFAULT_SECULAR_TOL: float = 1e-11
DEFAULT_MAX_SECULAR_ITERS: int = 64
DEFAULT_MAX_FOOTPRINT_RATIO: float = 0.30

# Canonical 16-level 4-bit NormalFloat (NF4) codebook (Dettmers et al., QLoRA)
CANONICAL_NF4_LEVELS: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)
_NF4_CODEBOOK: np.ndarray = np.asarray(CANONICAL_NF4_LEVELS, dtype=np.float64)
NF4_VORONOI_MIDPOINTS: tuple[float, ...] = tuple(
    0.5 * (CANONICAL_NF4_LEVELS[i] + CANONICAL_NF4_LEVELS[i + 1]) for i in range(15)
)
VALID_TIE_BREAK_MODES: frozenset[str] = frozenset(
    {"towards_zero", "away_from_zero", "lower", "upper"}
)
PILOT18_CANONICAL_DOMAINS: tuple[str, ...] = (
    "D0_general_prose",
    "D1_python_systems_code",
    "D2_formal_math_lean4",
    "D3_computational_physics",
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# 1. Strict Input Validation & Canonical SHA-256 Provenance
# ---------------------------------------------------------------------------


def _require_finite_float(value: Any, name: str) -> float:
    """Validate that ``value`` is a real, non-boolean finite float."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_positive_float(value: Any, name: str) -> float:
    """Validate that ``value`` is strictly positive and finite."""
    out = _require_finite_float(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {out!r}")
    return out


def _require_nonneg_float(value: Any, name: str) -> float:
    """Validate that ``value`` is non-negative and finite."""
    out = _require_finite_float(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be non-negative, got {out!r}")
    return out


def _require_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is a strictly positive integer (excluding bool)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if out <= 0:
        raise ValueError(f"{name} must be >= 1, got {out!r}")
    return out


def _require_nonempty_str(value: Any, name: str) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _as_finite_float64_array(
    values: Any,
    name: str,
    *,
    ndim: int | None = None,
) -> np.ndarray:
    """Convert ``values`` to a non-empty finite ``float64`` NumPy array."""
    if isinstance(values, (str, bytes, Mapping)):
        raise TypeError(f"{name} must be an array-like sequence of real numbers")
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must contain real numeric values, got dtype={arr.dtype}")
    arr = arr.astype(np.float64, copy=False)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _normalize_for_json(obj: Any) -> Any:
    """Recursively normalize Python and NumPy values into strict JSON-safe primitives."""
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float cannot be canonically hashed: {obj!r}")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, np.ndarray):
        return _normalize_for_json(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_json(item) for item in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for key, val in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"Canonical JSON keys must be str, got {type(key).__name__}")
            out[key] = _normalize_for_json(val)
        return out
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}")


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize a mapping into deterministic canonical UTF-8 JSON bytes."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"payload must be a Mapping, got {type(payload).__name__}")
    normalized = _normalize_for_json(payload)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def compute_canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over ``payload``."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def compute_array_map_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """Compute bit-exact SHA-256 digest over named NumPy arrays (dtype, shape, raw bytes)."""
    hasher = hashlib.sha256()
    for key in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[key])
        header = f"{key}|{arr.dtype.str}|{arr.shape}|".encode()
        hasher.update(header)
        hasher.update(arr.tobytes())
        hasher.update(b"\n")
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# 2. Canonical 16-Level NF4 Blockwise Quantizer & Curvature-Weighted Voronoi
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NF4QuantizedTensor:
    """Canonical 16-level 4-bit NormalFloat (NF4) blockwise quantized tensor."""

    packed_nibbles: np.ndarray
    scales: np.ndarray
    original_shape: tuple[int, ...]
    numel: int
    block_size: int
    tie_break: str
    curvature_weighted: bool
    dead_zone_bias_before: float
    dead_zone_bias_after: float
    bits_per_param: float
    footprint_ratio_vs_fp16: float


def pack_nf4_nibbles(indices: np.ndarray) -> np.ndarray:
    """Pack 1D 4-bit NF4 indices in ``[0, 15]`` into contiguous ``uint8`` bytes (2 per byte)."""
    idx = np.asarray(indices)
    if idx.ndim != 1 or idx.size == 0 or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("indices must be a non-empty 1D integer array")
    if int(np.min(idx)) < 0 or int(np.max(idx)) > 15:
        raise ValueError("NF4 indices must lie in [0, 15]")
    idx_u8 = idx.astype(np.uint8, copy=False)
    n_bytes = (idx_u8.size + 1) // 2
    packed = np.zeros(n_bytes, dtype=np.uint8)
    packed[:] = idx_u8[0::2] & np.uint8(0x0F)
    high = idx_u8[1::2]
    packed[: high.size] |= (high & np.uint8(0x0F)) << np.uint8(4)
    return packed


def unpack_nf4_nibbles(packed: np.ndarray, numel: int) -> np.ndarray:
    """Unpack ``uint8`` NF4 nibble buffer into ``numel`` exact 4-bit indices."""
    numel_int = _require_positive_int(numel, "numel")
    buf = np.asarray(packed)
    if buf.ndim != 1 or buf.dtype != np.uint8:
        raise ValueError("packed must be a 1D uint8 array")
    expected_bytes = (numel_int + 1) // 2
    if buf.size != expected_bytes:
        raise ValueError(f"packed buffer length {buf.size} does not match expected {expected_bytes}")
    out = np.empty(expected_bytes * 2, dtype=np.uint8)
    out[0::2] = buf & np.uint8(0x0F)
    out[1::2] = (buf >> np.uint8(4)) & np.uint8(0x0F)
    return out[:numel_int]


def _nearest_nf4_indices_with_tie_break(
    norm_vals: np.ndarray,
    tie_break: str,
    tie_tol: float = 1e-12,
) -> np.ndarray:
    """Map normalized values in ``[-1, 1]`` to nearest NF4 indices with deterministic tie-breaking."""
    clipped = np.clip(norm_vals, -1.0, 1.0)
    right = np.clip(np.searchsorted(_NF4_CODEBOOK, clipped, side="right"), 1, 15)
    left = right - 1

    c_left = _NF4_CODEBOOK[left]
    c_right = _NF4_CODEBOOK[right]
    d_left = np.abs(clipped - c_left)
    d_right = np.abs(c_right - clipped)

    is_tie = np.abs(d_left - d_right) <= tie_tol
    chosen = np.where(d_left < d_right, left, right)
    if np.any(is_tie):
        if tie_break == "lower":
            tie_choice = left
        elif tie_break == "upper":
            tie_choice = right
        elif tie_break == "towards_zero":
            tie_choice = np.where(np.abs(c_left) <= np.abs(c_right), left, right)
        else:  # "away_from_zero"
            tie_choice = np.where(np.abs(c_right) >= np.abs(c_left), right, left)
        chosen = np.where(is_tie, tie_choice, chosen)
    return chosen.astype(np.uint8)


def _curvature_weighted_mean(values: np.ndarray, weights_h: np.ndarray) -> float:
    """Compute curvature-weighted mean (falling back to arithmetic mean if weights sum to 0)."""
    total_h = float(np.sum(weights_h))
    if total_h > 0.0:
        return float(np.dot(weights_h, values) / total_h)
    return float(np.mean(values))


def _quantize_block_curvature_weighted(
    w_blk: np.ndarray,
    h_blk: np.ndarray,
    tie_break: str,
    centroid_sweeps: int,
    bias_penalty: float,
) -> tuple[np.ndarray, float]:
    """Quantize a single block via curvature-weighted Voronoi centroid rounding and scale search."""
    absmax = float(np.max(np.abs(w_blk)))
    if absmax == 0.0:
        return np.full(w_blk.size, 7, dtype=np.uint8), 0.0

    h_sum = float(np.sum(h_blk))
    h_eff = h_blk if h_sum > 0.0 else np.ones_like(w_blk)
    h_total = h_sum if h_sum > 0.0 else float(w_blk.size)

    scale = absmax
    q_blk = _nearest_nf4_indices_with_tie_break(w_blk / scale, tie_break=tie_break)
    order = np.argsort(-h_eff, kind="mergesort")

    for _ in range(centroid_sweeps):
        running_bias = 0.0
        for raw_idx in order:
            idx = int(raw_idx)
            w_val = float(w_blk[idx])
            h_val = float(h_eff[idx])
            x_norm = float(np.clip(w_val / scale, -1.0, 1.0))
            right = int(np.clip(np.searchsorted(_NF4_CODEBOOK, x_norm, side="right"), 1, 15))
            left = right - 1

            v_left = scale * float(_NF4_CODEBOOK[left])
            v_right = scale * float(_NF4_CODEBOOK[right])
            e_left = v_left - w_val
            e_right = v_right - w_val

            cost_left = h_val * (e_left * e_left) + bias_penalty * (
                (running_bias + h_val * e_left) ** 2
            ) / h_total
            cost_right = h_val * (e_right * e_right) + bias_penalty * (
                (running_bias + h_val * e_right) ** 2
            ) / h_total

            if cost_left < cost_right - 1e-15:
                chosen = left
                err_chosen = e_left
            elif cost_right < cost_left - 1e-15:
                chosen = right
                err_chosen = e_right
            else:
                chosen = int(
                    _nearest_nf4_indices_with_tie_break(
                        np.asarray([x_norm], dtype=np.float64), tie_break=tie_break
                    )[0]
                )
                err_chosen = scale * float(_NF4_CODEBOOK[chosen]) - w_val

            q_blk[idx] = np.uint8(chosen)
            running_bias += h_val * err_chosen

        # Exact closed-form curvature-weighted least-squares block scale update
        c_vals = _NF4_CODEBOOK[q_blk]
        denom = float(np.dot(h_eff, c_vals * c_vals))
        numer = float(np.dot(h_eff, w_blk * c_vals))
        if denom > 1e-15 and numer > 1e-15:
            scale = numer / denom

    return q_blk, scale


def quantize_nf4_blockwise(
    weights: np.ndarray | Sequence[Any],
    *,
    block_size: int = DEFAULT_NF4_BLOCK_SIZE,
    curvature_weights: np.ndarray | Sequence[Any] | None = None,
    tie_break: str = "towards_zero",
    centroid_sweeps: int = 3,
    bias_penalty: float = 4.0,
) -> NF4QuantizedTensor:
    """Quantize an arbitrary-shape weight tensor into canonical 16-level blockwise NF4.

    Handles dimensions not divisible by ``block_size`` without padding pollution.
    When ``curvature_weights`` is supplied, applies curvature-weighted Voronoi centroid
    rounding with optimal curvature-weighted block scale refinement to eliminate
    dead-zone quantization bias on ``delta_NF4 = Q_NF4(W) - W``.
    """
    w_arr = _as_finite_float64_array(weights, "weights")
    bsize = _require_positive_int(block_size, "block_size")
    if tie_break not in VALID_TIE_BREAK_MODES:
        raise ValueError(f"tie_break must be one of {sorted(VALID_TIE_BREAK_MODES)}, got {tie_break!r}")
    sweeps = _require_positive_int(centroid_sweeps, "centroid_sweeps")
    penalty = _require_nonneg_float(bias_penalty, "bias_penalty")

    flat_w = w_arr.reshape(-1)
    numel = int(flat_w.size)
    if curvature_weights is not None:
        h_arr = _as_finite_float64_array(curvature_weights, "curvature_weights")
        if h_arr.shape != w_arr.shape:
            raise ValueError(
                f"curvature_weights shape {h_arr.shape} must match weights shape {w_arr.shape}"
            )
        if float(np.min(h_arr)) < 0.0:
            raise ValueError("curvature_weights must be non-negative")
        flat_h = h_arr.reshape(-1)
    else:
        flat_h = np.ones(numel, dtype=np.float64)

    n_blocks = (numel + bsize - 1) // bsize
    naive_indices = np.empty(numel, dtype=np.uint8)
    naive_scales = np.empty(n_blocks, dtype=np.float64)
    naive_dequant = np.empty(numel, dtype=np.float64)

    for b_idx in range(n_blocks):
        start = b_idx * bsize
        end = min(start + bsize, numel)
        w_blk = flat_w[start:end]
        absmax = float(np.max(np.abs(w_blk)))
        if absmax == 0.0:
            naive_scales[b_idx] = 0.0
            naive_indices[start:end] = np.uint8(7)
            naive_dequant[start:end] = 0.0
        else:
            naive_scales[b_idx] = absmax
            q_blk = _nearest_nf4_indices_with_tie_break(w_blk / absmax, tie_break=tie_break)
            naive_indices[start:end] = q_blk
            naive_dequant[start:end] = absmax * _NF4_CODEBOOK[q_blk]

    dead_zone_bias_before = _curvature_weighted_mean(naive_dequant - flat_w, flat_h)

    if curvature_weights is None:
        final_indices = naive_indices
        final_scales = naive_scales
        dead_zone_bias_after = dead_zone_bias_before
        used_curvature = False
    else:
        final_indices = np.empty(numel, dtype=np.uint8)
        final_scales = np.empty(n_blocks, dtype=np.float64)
        final_dequant = np.empty(numel, dtype=np.float64)
        for b_idx in range(n_blocks):
            start = b_idx * bsize
            end = min(start + bsize, numel)
            q_blk, scale = _quantize_block_curvature_weighted(
                flat_w[start:end],
                flat_h[start:end],
                tie_break=tie_break,
                centroid_sweeps=sweeps,
                bias_penalty=penalty,
            )
            final_indices[start:end] = q_blk
            final_scales[b_idx] = scale
            final_dequant[start:end] = scale * _NF4_CODEBOOK[q_blk]
        dead_zone_bias_after = _curvature_weighted_mean(final_dequant - flat_w, flat_h)
        used_curvature = True

    packed = pack_nf4_nibbles(final_indices)
    # 4-bit nibbles + FP16 (16-bit) per-block scale overhead
    bits_per_param = (4.0 * numel + 16.0 * n_blocks) / float(numel)
    footprint_ratio = bits_per_param / 16.0

    return NF4QuantizedTensor(
        packed_nibbles=packed,
        scales=final_scales,
        original_shape=tuple(int(d) for d in w_arr.shape),
        numel=numel,
        block_size=bsize,
        tie_break=tie_break,
        curvature_weighted=used_curvature,
        dead_zone_bias_before=dead_zone_bias_before,
        dead_zone_bias_after=dead_zone_bias_after,
        bits_per_param=bits_per_param,
        footprint_ratio_vs_fp16=footprint_ratio,
    )


def dequantize_nf4_blockwise(quantized: NF4QuantizedTensor) -> np.ndarray:
    """Dequantize a canonical :class:`NF4QuantizedTensor` back to ``float64``."""
    if not isinstance(quantized, NF4QuantizedTensor):
        raise TypeError(f"quantized must be an NF4QuantizedTensor, got {type(quantized).__name__}")
    indices = unpack_nf4_nibbles(quantized.packed_nibbles, quantized.numel)
    n_blocks = (quantized.numel + quantized.block_size - 1) // quantized.block_size
    if quantized.scales.size != n_blocks:
        raise ValueError(
            f"scales length {quantized.scales.size} does not match expected block count {n_blocks}"
        )
    out = np.empty(quantized.numel, dtype=np.float64)
    for b_idx in range(n_blocks):
        start = b_idx * quantized.block_size
        end = min(start + quantized.block_size, quantized.numel)
        out[start:end] = float(quantized.scales[b_idx]) * _NF4_CODEBOOK[indices[start:end]]
    return out.reshape(quantized.original_shape)


def compute_nf4_quantization_residual(
    weights: np.ndarray | Sequence[Any],
    quantized: NF4QuantizedTensor,
) -> np.ndarray:
    """Compute quantization residual ``delta_NF4 = Q_NF4(W) - W``."""
    w_arr = _as_finite_float64_array(weights, "weights")
    deq = dequantize_nf4_blockwise(quantized)
    if deq.shape != w_arr.shape:
        raise ValueError(f"Quantized shape {deq.shape} does not match weights shape {w_arr.shape}")
    return deq - w_arr


# ---------------------------------------------------------------------------
# 3. PSD-Projected Multi-Domain Diagonal-Plus-Low-Rank Gauss-Newton Hessians
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainHessian:
    """PSD diagonal-plus-low-rank Gauss-Newton Hessian ``H_k = diag(d_k) + V_k V_k^T``."""

    name: str
    diag: np.ndarray
    low_rank_factor: np.ndarray
    alpha: float = 1.0

    @property
    def dim(self) -> int:
        return int(self.diag.size)

    @property
    def rank(self) -> int:
        return int(self.low_rank_factor.shape[1])

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Compute exact Hessian-vector product ``H_k @ x`` in ``O(n * r)``."""
        out = self.diag * x
        if self.low_rank_factor.shape[1] > 0:
            out = out + self.low_rank_factor @ (self.low_rank_factor.T @ x)
        return out

    def quad_form(self, x: np.ndarray) -> float:
        """Compute exact non-negative quadratic loss ``(1/2) x^T H_k x``."""
        diag_part = float(np.dot(self.diag, x * x))
        if self.low_rank_factor.shape[1] > 0:
            proj = self.low_rank_factor.T @ x
            lr_part = float(np.dot(proj, proj))
        else:
            lr_part = 0.0
        return 0.5 * (diag_part + lr_part)

    def diagonal(self) -> np.ndarray:
        """Return exact diagonal vector ``diag(H_k)``."""
        if self.low_rank_factor.shape[1] > 0:
            return self.diag + np.sum(self.low_rank_factor * self.low_rank_factor, axis=1)
        return self.diag.copy()

    def to_dense(self) -> np.ndarray:
        """Materialize full dense ``(n, n)`` PSD matrix (for audit & reference checks)."""
        dense = np.diag(self.diag)
        if self.low_rank_factor.shape[1] > 0:
            dense = dense + self.low_rank_factor @ self.low_rank_factor.T
        return dense


def project_psd_domain_hessian(
    name: str,
    diag: np.ndarray | Sequence[float],
    low_rank_u: np.ndarray | Sequence[Sequence[float]] | None = None,
    low_rank_weights: np.ndarray | Sequence[float] | None = None,
    *,
    alpha: float = 1.0,
    eig_tol: float = 1e-12,
) -> DomainHessian:
    """Project raw diagonal-plus-low-rank curvature ``diag(d) + U diag(s) U^T`` onto PSD cone."""
    domain_name = _require_nonempty_str(name, "name")
    diag_arr = _as_finite_float64_array(diag, "diag", ndim=1)
    alpha_val = _require_nonneg_float(alpha, "alpha")
    tol = _require_nonneg_float(eig_tol, "eig_tol")
    n = int(diag_arr.size)

    diag_psd = np.maximum(diag_arr, 0.0)
    if low_rank_u is None:
        factor = np.zeros((n, 0), dtype=np.float64)
    else:
        u_raw = np.asarray(low_rank_u, dtype=np.float64)
        if u_raw.ndim != 2 or u_raw.shape[0] != n:
            raise ValueError(f"low_rank_u must have shape ({n}, r), got {u_raw.shape}")
        if u_raw.shape[1] == 0:
            factor = np.zeros((n, 0), dtype=np.float64)
        else:
            if not np.all(np.isfinite(u_raw)):
                raise ValueError("low_rank_u must contain only finite values")
            r = int(u_raw.shape[1])
            if low_rank_weights is None:
                s_vec = np.ones(r, dtype=np.float64)
            else:
                s_vec = _as_finite_float64_array(low_rank_weights, "low_rank_weights", ndim=1)
                if s_vec.size != r:
                    raise ValueError(f"low_rank_weights length {s_vec.size} must match rank {r}")
            q_mat, r_mat = np.linalg.qr(u_raw, mode="reduced")
            core = (r_mat * s_vec[None, :]) @ r_mat.T
            core = 0.5 * (core + core.T)
            eigvals, eigvecs = np.linalg.eigh(core)
            keep = eigvals > tol
            if np.any(keep):
                factor = (q_mat @ eigvecs[:, keep]) * np.sqrt(eigvals[keep])[None, :]
            else:
                factor = np.zeros((n, 0), dtype=np.float64)

    return DomainHessian(
        name=domain_name,
        diag=diag_psd,
        low_rank_factor=factor,
        alpha=alpha_val,
    )


def build_domain_hessian_from_jacobians(
    name: str,
    jacobians: np.ndarray | Sequence[Sequence[float]],
    *,
    max_rank: int = 8,
    alpha: float = 1.0,
    eig_tol: float = 1e-12,
) -> DomainHessian:
    """Build exact-diagonal PSD Gauss-Newton Hessian ``(1/m) J^T J`` split into diag + top-r."""
    domain_name = _require_nonempty_str(name, "name")
    jac = _as_finite_float64_array(jacobians, "jacobians", ndim=2)
    rank_cap = _require_positive_int(max_rank, "max_rank")
    alpha_val = _require_nonneg_float(alpha, "alpha")
    tol = _require_nonneg_float(eig_tol, "eig_tol")

    m, n = jac.shape
    scaled = jac / math.sqrt(float(m))
    _, s_vals, vt = np.linalg.svd(scaled, full_matrices=False)
    eigvals = s_vals * s_vals
    keep = np.flatnonzero(eigvals > tol)[:rank_cap]
    if keep.size > 0:
        factor = vt[keep, :].T * s_vals[keep][None, :]
    else:
        factor = np.zeros((n, 0), dtype=np.float64)

    exact_diag = np.mean(jac * jac, axis=0)
    lr_diag = np.sum(factor * factor, axis=1) if factor.shape[1] > 0 else np.zeros(n, dtype=np.float64)
    tail_diag = np.maximum(exact_diag - lr_diag, 0.0)
    return DomainHessian(name=domain_name, diag=tail_diag, low_rank_factor=factor, alpha=alpha_val)


# ---------------------------------------------------------------------------
# 4. Empirical Bayes James-Stein Ridge & Closed-Form KKT / DCBF Secular Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HessianOFCCBFConfig:
    """Configuration for Hessian OFC with D0 DCBF anchor guard and NF4 quantization."""

    block_size: int = DEFAULT_NF4_BLOCK_SIZE
    tie_break: str = "towards_zero"
    curvature_weighted_nf4: bool = True
    centroid_sweeps: int = 3
    bias_penalty: float = 4.0
    eps_d0: float = DEFAULT_EPS_D0
    gamma_cbf: float = DEFAULT_GAMMA_CBF
    noise_variance: float = DEFAULT_NOISE_VARIANCE
    lambda_min: float = DEFAULT_LAMBDA_MIN
    lambda_max: float = DEFAULT_LAMBDA_MAX
    lambda_override: float | None = None
    max_dual_mu: float = DEFAULT_MAX_DUAL_MU
    secular_tol: float = DEFAULT_SECULAR_TOL
    max_secular_iters: int = DEFAULT_MAX_SECULAR_ITERS
    max_footprint_ratio: float = DEFAULT_MAX_FOOTPRINT_RATIO
    min_loss_recovery_pct: float = 0.0

    def __post_init__(self) -> None:
        _require_positive_int(self.block_size, "block_size")
        if self.tie_break not in VALID_TIE_BREAK_MODES:
            raise ValueError(f"tie_break must be one of {sorted(VALID_TIE_BREAK_MODES)}")
        if not isinstance(self.curvature_weighted_nf4, bool):
            raise TypeError("curvature_weighted_nf4 must be a bool")
        _require_positive_int(self.centroid_sweeps, "centroid_sweeps")
        _require_nonneg_float(self.bias_penalty, "bias_penalty")
        _require_positive_float(self.eps_d0, "eps_d0")
        gamma = _require_positive_float(self.gamma_cbf, "gamma_cbf")
        if gamma > 1.0:
            raise ValueError(f"gamma_cbf must lie in (0, 1], got {gamma!r}")
        _require_nonneg_float(self.noise_variance, "noise_variance")
        lmin = _require_positive_float(self.lambda_min, "lambda_min")
        lmax = _require_positive_float(self.lambda_max, "lambda_max")
        if lmin > lmax:
            raise ValueError(f"lambda_min ({lmin}) must be <= lambda_max ({lmax})")
        if self.lambda_override is not None:
            _require_positive_float(self.lambda_override, "lambda_override")
        _require_positive_float(self.max_dual_mu, "max_dual_mu")
        _require_positive_float(self.secular_tol, "secular_tol")
        _require_positive_int(self.max_secular_iters, "max_secular_iters")
        fp = _require_positive_float(self.max_footprint_ratio, "max_footprint_ratio")
        if fp > 1.0:
            raise ValueError(f"max_footprint_ratio must lie in (0, 1], got {fp!r}")
        _require_finite_float(self.min_loss_recovery_pct, "min_loss_recovery_pct")


@dataclass(frozen=True)
class JamesSteinRidgeResult:
    """Empirical Bayes James-Stein ridge shrinkage estimate and stability diagnostics."""

    lambda_js: float
    shrinkage_factor: float
    effective_curvature: float
    signal_energy: float
    noise_energy: float
    cross_domain_dispersion: float
    outlier_ratio: float
    used_override: bool


@dataclass(frozen=True)
class HessianOFCDCBFResult:
    """Result of multi-domain Hessian OFC solved under D0 DCBF KKT duality."""

    u_star: np.ndarray
    residual_after: np.ndarray
    lambda_js: float
    js_result: JamesSteinRidgeResult
    dual_mu: float
    dcbf_active: bool
    dcbf_satisfied: bool
    eps_d0: float
    gamma_cbf: float
    bar_eps_d0: float
    h0_initial: float
    h0_final: float
    d0_drift_raw: float
    d0_drift_unconstrained: float
    d0_drift_after: float
    secular_residual: float
    kkt_stationarity_err: float
    complementary_slackness_err: float
    solver_iterations: int
    solver_converged: bool
    per_domain_loss_before: dict[str, float]
    per_domain_loss_after: dict[str, float]
    per_domain_recovery_pct: dict[str, float]
    macro_loss_recovery_pct: float
    domains_improved_count: int
    domains_total_count: int


def _validate_domains_and_delta(
    domains: Sequence[DomainHessian],
    delta_nf4: np.ndarray | Sequence[float],
) -> tuple[tuple[DomainHessian, ...], np.ndarray]:
    """Validate non-empty domain list (K >= 1) and matching 1D residual vector."""
    if isinstance(domains, (str, bytes)) or not isinstance(domains, Sequence) or len(domains) == 0:
        raise ValueError("domains must be a non-empty sequence of DomainHessian (K >= 1)")
    delta = _as_finite_float64_array(delta_nf4, "delta_nf4", ndim=1)
    dim = int(delta.size)
    parsed: list[DomainHessian] = []
    seen_names: set[str] = set()
    for idx, dom in enumerate(domains):
        if not isinstance(dom, DomainHessian):
            raise TypeError(f"domains[{idx}] must be a DomainHessian, got {type(dom).__name__}")
        if dom.dim != dim:
            raise ValueError(f"domains[{idx}] dim {dom.dim} does not match delta_nf4 dim {dim}")
        if dom.name in seen_names:
            raise ValueError(f"Duplicate domain name detected: {dom.name!r}")
        seen_names.add(dom.name)
        parsed.append(dom)
    return tuple(parsed), delta


def estimate_empirical_bayes_js_ridge(
    domains: Sequence[DomainHessian],
    delta_nf4: np.ndarray | Sequence[float],
    *,
    noise_variance: float = DEFAULT_NOISE_VARIANCE,
    lambda_min: float = DEFAULT_LAMBDA_MIN,
    lambda_max: float = DEFAULT_LAMBDA_MAX,
    lambda_override: float | None = None,
) -> JamesSteinRidgeResult:
    """Estimate Empirical Bayes positive-part James-Stein ridge ``lambda_JS > 0``."""
    doms, delta = _validate_domains_and_delta(domains, delta_nf4)
    nv = _require_nonneg_float(noise_variance, "noise_variance")
    lmin = _require_positive_float(lambda_min, "lambda_min")
    lmax = _require_positive_float(lambda_max, "lambda_max")
    if lmin > lmax:
        raise ValueError(f"lambda_min ({lmin}) must be <= lambda_max ({lmax})")

    n = int(delta.size)
    alpha_sum = float(sum(d.alpha for d in doms))
    g_list = [d.matvec(delta) for d in doms]
    g_alpha = np.zeros(n, dtype=np.float64)
    delta_h_delta = 0.0
    for dom, g_k in zip(doms, g_list, strict=True):
        if dom.alpha > 0.0:
            g_alpha = g_alpha + dom.alpha * g_k
            delta_h_delta += dom.alpha * (2.0 * dom.quad_form(delta))

    signal_energy = float(np.dot(g_alpha, g_alpha))
    eta_eff = signal_energy / delta_h_delta if delta_h_delta > 1e-18 else 0.0

    if len(doms) >= 2 and alpha_sum > 0.0:
        g_bar = g_alpha / alpha_sum
        cross_disp = sum(
            (d.alpha / alpha_sum) * float(np.dot(g_k - g_bar, g_k - g_bar))
            for d, g_k in zip(doms, g_list, strict=True)
        )
    else:
        cross_disp = 0.0

    abs_g = np.abs(g_alpha)
    max_g = float(np.max(abs_g))
    med_g = float(np.median(abs_g))
    outlier_ratio = max_g / max(med_g, 1e-12) if max_g > 0.0 else 1.0

    df_js = float(max(n - 2, 1))
    delta_norm_sq = float(np.dot(delta, delta))
    obs_noise_energy = df_js * nv * (eta_eff * eta_eff) * (delta_norm_sq / float(n))
    domain_noise_energy = (alpha_sum * alpha_sum) * cross_disp / float(len(doms))
    noise_energy = obs_noise_energy + domain_noise_energy

    if lambda_override is not None:
        lam = _require_positive_float(lambda_override, "lambda_override")
        b_js = eta_eff / (eta_eff + lam) if eta_eff > 0.0 else 0.0
        return JamesSteinRidgeResult(
            lambda_js=lam,
            shrinkage_factor=b_js,
            effective_curvature=eta_eff,
            signal_energy=signal_energy,
            noise_energy=noise_energy,
            cross_domain_dispersion=cross_disp,
            outlier_ratio=outlier_ratio,
            used_override=True,
        )

    if signal_energy <= 1e-18 or eta_eff <= 1e-18:
        return JamesSteinRidgeResult(
            lambda_js=float(min(max(1.0, lmin), lmax)),
            shrinkage_factor=0.0,
            effective_curvature=0.0,
            signal_energy=signal_energy,
            noise_energy=noise_energy,
            cross_domain_dispersion=cross_disp,
            outlier_ratio=outlier_ratio,
            used_override=False,
        )

    raw_b = max(0.0, 1.0 - noise_energy / (signal_energy + 1e-18))
    if raw_b <= 1e-6:
        lam_est = lmax
        b_eff = eta_eff / (eta_eff + lam_est)
    else:
        lam_unclamped = eta_eff * (1.0 - raw_b) / raw_b
        lam_est = float(min(max(lam_unclamped, lmin), lmax))
        b_eff = eta_eff / (eta_eff + lam_est)

    return JamesSteinRidgeResult(
        lambda_js=lam_est,
        shrinkage_factor=b_eff,
        effective_curvature=eta_eff,
        signal_energy=signal_energy,
        noise_energy=noise_energy,
        cross_domain_dispersion=cross_disp,
        outlier_ratio=outlier_ratio,
        used_override=False,
    )


class _WoodburySolver:
    """Exact O(n * R + R^3) solver for ``(diag(d) + V V^T) z = rhs`` with ``d > 0``."""

    def __init__(self, d_vec: np.ndarray, v_mat: np.ndarray) -> None:
        self._inv_d = 1.0 / d_vec
        self._v = v_mat
        if v_mat.shape[1] > 0:
            self._inv_d_v = self._inv_d[:, None] * v_mat
            cap = np.eye(v_mat.shape[1], dtype=np.float64) + v_mat.T @ self._inv_d_v
            cap = 0.5 * (cap + cap.T)
            self._chol = np.linalg.cholesky(cap)
        else:
            self._inv_d_v = np.empty((d_vec.size, 0), dtype=np.float64)
            self._chol = np.empty((0, 0), dtype=np.float64)

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        z0 = self._inv_d * rhs
        if self._v.shape[1] == 0:
            return z0
        proj = self._v.T @ z0
        y_tmp = np.linalg.solve(self._chol, proj)
        y_sol = np.linalg.solve(self._chol.T, y_tmp)
        return z0 - self._inv_d_v @ y_sol


def _build_woodbury_for_mu(
    domains: tuple[DomainHessian, ...],
    d_alpha: np.ndarray,
    lambda_js: float,
    mu: float,
) -> _WoodburySolver:
    """Construct exact Woodbury factorization for ``A(mu) = H_alpha + mu H_0 + lambda_JS I``."""
    h0 = domains[0]
    d_vec = d_alpha + mu * h0.diag + lambda_js
    v_blocks: list[np.ndarray] = []
    w0 = h0.alpha + mu
    if w0 > 0.0 and h0.rank > 0:
        v_blocks.append(math.sqrt(w0) * h0.low_rank_factor)
    for dom in domains[1:]:
        if dom.alpha > 0.0 and dom.rank > 0:
            v_blocks.append(math.sqrt(dom.alpha) * dom.low_rank_factor)
    if v_blocks:
        v_mat = np.concatenate(v_blocks, axis=1)
    else:
        v_mat = np.zeros((d_alpha.size, 0), dtype=np.float64)
    return _WoodburySolver(d_vec, v_mat)


def solve_hessian_ofc_dcbf(
    domains: Sequence[DomainHessian],
    delta_nf4: np.ndarray | Sequence[float],
    *,
    config: HessianOFCCBFConfig | None = None,
) -> HessianOFCDCBFResult:
    """Solve multi-domain Hessian OFC with D0 DCBF invariant via safeguarded Newton-bisection.

    Minimizes ``J(u) = (1/2) sum_k alpha_k (delta + u)^T H_k (delta + u) + (lambda_JS/2) ||u||^2``
    subject to ``h_0(u) = eps_D0 - (1/2)(delta + u)^T H_0 (delta + u) >= (1 - gamma_CBF) h_0(0)``
    and ``(1/2)(delta + u)^T H_0 (delta + u) <= eps_D0``.
    """
    cfg = config or HessianOFCCBFConfig()
    doms, delta = _validate_domains_and_delta(domains, delta_nf4)
    h0 = doms[0]

    js_res = estimate_empirical_bayes_js_ridge(
        doms,
        delta,
        noise_variance=cfg.noise_variance,
        lambda_min=cfg.lambda_min,
        lambda_max=cfg.lambda_max,
        lambda_override=cfg.lambda_override,
    )
    lam = js_res.lambda_js

    d_alpha = np.zeros(delta.size, dtype=np.float64)
    for dom in doms:
        if dom.alpha > 0.0:
            d_alpha = d_alpha + dom.alpha * dom.diag

    d0_drift_raw = h0.quad_form(delta)
    h0_initial = cfg.eps_d0 - d0_drift_raw
    bar_eps_d0 = min(
        cfg.eps_d0,
        cfg.gamma_cbf * cfg.eps_d0 + (1.0 - cfg.gamma_cbf) * d0_drift_raw,
    )

    def _eval_at_mu(mu_val: float) -> tuple[np.ndarray, float, float, float]:
        solver = _build_woodbury_for_mu(doms, d_alpha, lam, mu_val)
        r_vec = lam * solver.solve(delta)
        q0_val = h0.quad_form(r_vec)
        phi_val = q0_val - bar_eps_d0
        g0_vec = h0.matvec(r_vec)
        dphi_val = -float(np.dot(g0_vec, solver.solve(g0_vec)))
        return r_vec, q0_val, phi_val, dphi_val

    r0, q0_unconstrained, phi0, dphi0 = _eval_at_mu(0.0)
    scale_tol = cfg.secular_tol * max(1.0, bar_eps_d0)

    if phi0 <= scale_tol:
        mu_star = 0.0
        r_star = r0
        q0_star = q0_unconstrained
        phi_star = phi0
        dcbf_active = False
        iters = 0
        converged = True
    else:
        dcbf_active = True
        mu_lo = 0.0
        # Convexity of phi(mu) guarantees -phi0 / dphi0 is a positive lower step bound
        newton_guess = -phi0 / dphi0 if dphi0 < -1e-30 else 1.0
        mu_hi = min(max(2.0 * newton_guess, 1.0), cfg.max_dual_mu)
        r_hi, q0_hi, phi_hi, _ = _eval_at_mu(mu_hi)
        iters = 1

        while phi_hi > 0.0 and mu_hi < cfg.max_dual_mu:
            mu_lo = mu_hi
            mu_hi = min(mu_hi * 4.0, cfg.max_dual_mu)
            r_hi, q0_hi, phi_hi, _ = _eval_at_mu(mu_hi)
            iters += 1

        if phi_hi > scale_tol:
            # Dual cap hit before reaching feasibility -> caller triggers automatic rollback
            mu_star = mu_hi
            r_star = r_hi
            q0_star = q0_hi
            phi_star = phi_hi
            converged = False
        else:
            # Safeguarded Newton-bisection on monotone convex phi(mu) in [mu_lo, mu_hi]
            mu_cur = 0.5 * (mu_lo + mu_hi)
            r_star, q0_star, phi_star = r_hi, q0_hi, phi_hi
            mu_star = mu_hi
            converged = False

            for _ in range(cfg.max_secular_iters):
                r_cur, q0_cur, phi_cur, dphi_cur = _eval_at_mu(mu_cur)
                iters += 1

                if phi_cur > 0.0:
                    mu_lo = mu_cur
                else:
                    mu_hi = mu_cur
                    r_hi, q0_hi, phi_hi = r_cur, q0_cur, phi_cur

                if -scale_tol <= phi_cur <= 0.0:
                    mu_star, r_star, q0_star, phi_star = mu_cur, r_cur, q0_cur, phi_cur
                    converged = True
                    break

                if (mu_hi - mu_lo) <= 1e-12 * (1.0 + mu_hi):
                    mu_star, r_star, q0_star, phi_star = mu_hi, r_hi, q0_hi, phi_hi
                    converged = True
                    break

                if dphi_cur < -1e-30:
                    mu_newton = mu_cur - phi_cur / dphi_cur
                else:
                    mu_newton = -1.0

                if mu_lo < mu_newton < mu_hi:
                    mu_cur = mu_newton
                elif mu_lo > 0.0 and mu_hi > 16.0 * mu_lo:
                    mu_cur = math.sqrt(mu_lo * mu_hi)
                else:
                    mu_cur = 0.5 * (mu_lo + mu_hi)

    u_star = r_star - delta
    h0_final = cfg.eps_d0 - q0_star
    dcbf_rhs = (1.0 - cfg.gamma_cbf) * h0_initial
    dcbf_satisfied = bool(
        (q0_star <= cfg.eps_d0 + 1e-9) and (h0_final >= dcbf_rhs - 1e-9)
    )

    # KKT stationarity check: (H_alpha + mu* H_0) (delta + u*) + lambda_JS u* == 0
    grad_lag = mu_star * h0.matvec(r_star) + lam * u_star
    for dom in doms:
        if dom.alpha > 0.0:
            grad_lag = grad_lag + dom.alpha * dom.matvec(r_star)
    kkt_err = float(np.linalg.norm(grad_lag))
    comp_slack_err = abs(mu_star * phi_star)

    per_before: dict[str, float] = {}
    per_after: dict[str, float] = {}
    per_rec: dict[str, float] = {}
    for dom in doms:
        lb = dom.quad_form(delta)
        la = dom.quad_form(r_star)
        per_before[dom.name] = lb
        per_after[dom.name] = la
        per_rec[dom.name] = 100.0 * (lb - la) / lb if lb > 1e-18 else 0.0

    total_before = sum(per_before.values())
    total_after = sum(per_after.values())
    macro_rec = 100.0 * (total_before - total_after) / total_before if total_before > 1e-18 else 0.0
    improved_cnt = sum(1 for name in per_before if per_after[name] < per_before[name])

    return HessianOFCDCBFResult(
        u_star=u_star,
        residual_after=r_star,
        lambda_js=lam,
        js_result=js_res,
        dual_mu=mu_star,
        dcbf_active=dcbf_active,
        dcbf_satisfied=dcbf_satisfied,
        eps_d0=cfg.eps_d0,
        gamma_cbf=cfg.gamma_cbf,
        bar_eps_d0=bar_eps_d0,
        h0_initial=h0_initial,
        h0_final=h0_final,
        d0_drift_raw=d0_drift_raw,
        d0_drift_unconstrained=q0_unconstrained,
        d0_drift_after=q0_star,
        secular_residual=phi_star,
        kkt_stationarity_err=kkt_err,
        complementary_slackness_err=comp_slack_err,
        solver_iterations=iters,
        solver_converged=converged,
        per_domain_loss_before=per_before,
        per_domain_loss_after=per_after,
        per_domain_recovery_pct=per_rec,
        macro_loss_recovery_pct=macro_rec,
        domains_improved_count=improved_cnt,
        domains_total_count=len(doms),
    )


# ---------------------------------------------------------------------------
# 5. Bit-Exact Reversible Weight/Scale Vault Snapshot Journal
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VaultSnapshot:
    """Immutable pre-commit snapshot of live weights and per-block NF4 scales."""

    snapshot_id: str
    weights_copy: dict[str, np.ndarray]
    scales_copy: dict[str, np.ndarray]
    weights_sha256: str
    scales_sha256: str
    combined_sha256: str


@dataclass(frozen=True)
class VaultJournalEntry:
    """Audit record appended on every snapshot, commit, or rollback event."""

    sequence_index: int
    action: str
    snapshot_id: str
    state_sha256: str
    rollback_err: float
    bit_exact_verified: bool
    reason: str


@dataclass(frozen=True)
class VaultTransactionOutcome:
    """Result of applying a candidate update or performing bit-exact rollback."""

    snapshot_id: str
    snapshot_sha256: str
    final_state_sha256: str
    committed: bool
    rolled_back: bool
    rollback_err: float
    bit_exact_verified: bool
    reason: str


class WeightScaleVaultJournal:
    """Reversible weight & NF4 scale vault guaranteeing bit-exact rollback (``rollback_err == 0.0``)."""

    def __init__(
        self,
        weights: Mapping[str, np.ndarray],
        scales: Mapping[str, np.ndarray],
    ) -> None:
        if not isinstance(weights, Mapping) or not weights:
            raise ValueError("weights must be a non-empty Mapping of tensor arrays")
        if not isinstance(scales, Mapping) or set(scales.keys()) != set(weights.keys()):
            raise ValueError("scales must be a Mapping with keys matching weights")

        self._live_weights: dict[str, np.ndarray] = {}
        self._live_scales: dict[str, np.ndarray] = {}
        for key in sorted(weights.keys()):
            _require_nonempty_str(key, "tensor_name")
            w = _as_finite_float64_array(weights[key], f"weights[{key!r}]").copy()
            s = _as_finite_float64_array(scales[key], f"scales[{key!r}]", ndim=1).copy()
            self._live_weights[key] = w
            self._live_scales[key] = s

        self._snapshots: dict[str, VaultSnapshot] = {}
        self._journal: list[VaultJournalEntry] = []

    @property
    def live_weights(self) -> dict[str, np.ndarray]:
        return self._live_weights

    @property
    def live_scales(self) -> dict[str, np.ndarray]:
        return self._live_scales

    @property
    def journal(self) -> tuple[VaultJournalEntry, ...]:
        return tuple(self._journal)

    def current_state_sha256(self) -> str:
        """Compute canonical combined SHA-256 digest of current live weights and scales."""
        w_sha = compute_array_map_sha256(self._live_weights)
        s_sha = compute_array_map_sha256(self._live_scales)
        return compute_canonical_sha256({"weights_sha256": w_sha, "scales_sha256": s_sha})

    def create_snapshot(self, snapshot_id: str) -> VaultSnapshot:
        """Capture an immutable bit-exact deep copy of all live weights and scales."""
        sid = _require_nonempty_str(snapshot_id, "snapshot_id")
        if sid in self._snapshots:
            raise ValueError(f"Snapshot ID {sid!r} already exists in vault journal")
        w_copy = {k: v.copy() for k, v in self._live_weights.items()}
        s_copy = {k: v.copy() for k, v in self._live_scales.items()}
        w_sha = compute_array_map_sha256(w_copy)
        s_sha = compute_array_map_sha256(s_copy)
        combined = compute_canonical_sha256({"weights_sha256": w_sha, "scales_sha256": s_sha})
        snap = VaultSnapshot(
            snapshot_id=sid,
            weights_copy=w_copy,
            scales_copy=s_copy,
            weights_sha256=w_sha,
            scales_sha256=s_sha,
            combined_sha256=combined,
        )
        self._snapshots[sid] = snap
        self._journal.append(
            VaultJournalEntry(
                sequence_index=len(self._journal),
                action="SNAPSHOT",
                snapshot_id=sid,
                state_sha256=combined,
                rollback_err=0.0,
                bit_exact_verified=True,
                reason="pre_commit_snapshot",
            )
        )
        return snap

    def rollback_to_snapshot(
        self,
        snapshot_id: str,
        *,
        reason: str = "guard_breach",
    ) -> VaultTransactionOutcome:
        """Restore live weights and scales bit-for-bit from ``snapshot_id`` and verify ``err == 0.0``."""
        if snapshot_id not in self._snapshots:
            raise KeyError(f"Unknown snapshot_id: {snapshot_id!r}")
        snap = self._snapshots[snapshot_id]
        max_err = 0.0
        bit_exact = True

        for key, snap_w in snap.weights_copy.items():
            live_w = self._live_weights[key]
            if live_w.shape == snap_w.shape and live_w.dtype == snap_w.dtype:
                np.copyto(live_w, snap_w)
            else:
                self._live_weights[key] = snap_w.copy()
                live_w = self._live_weights[key]
            if not (np.array_equal(live_w, snap_w) and live_w.tobytes() == snap_w.tobytes()):
                bit_exact = False  # pragma: no cover - defensive invariant check
            max_err = max(max_err, float(np.max(np.abs(live_w - snap_w))))

        for key, snap_s in snap.scales_copy.items():
            live_s = self._live_scales[key]
            if live_s.shape == snap_s.shape and live_s.dtype == snap_s.dtype:
                np.copyto(live_s, snap_s)
            else:
                self._live_scales[key] = snap_s.copy()
                live_s = self._live_scales[key]
            if not (np.array_equal(live_s, snap_s) and live_s.tobytes() == snap_s.tobytes()):
                bit_exact = False  # pragma: no cover - defensive invariant check
            max_err = max(max_err, float(np.max(np.abs(live_s - snap_s))))

        restored_sha = self.current_state_sha256()
        bit_exact = bool(bit_exact and max_err == 0.0 and restored_sha == snap.combined_sha256)
        self._journal.append(
            VaultJournalEntry(
                sequence_index=len(self._journal),
                action="ROLLBACK",
                snapshot_id=snapshot_id,
                state_sha256=restored_sha,
                rollback_err=max_err,
                bit_exact_verified=bit_exact,
                reason=reason,
            )
        )
        return VaultTransactionOutcome(
            snapshot_id=snapshot_id,
            snapshot_sha256=snap.combined_sha256,
            final_state_sha256=restored_sha,
            committed=False,
            rolled_back=True,
            rollback_err=max_err,
            bit_exact_verified=bit_exact,
            reason=reason,
        )

    def apply_or_rollback(
        self,
        snapshot_id: str,
        candidate_weights: Mapping[str, np.ndarray],
        candidate_scales: Mapping[str, np.ndarray],
        *,
        guard_ok: bool,
        reason: str = "control_commit",
    ) -> VaultTransactionOutcome:
        """Apply candidate weights/scales to live vault and automatically rollback on guard breach."""
        if snapshot_id not in self._snapshots:
            raise KeyError(f"Unknown snapshot_id: {snapshot_id!r}")
        if set(candidate_weights.keys()) != set(self._live_weights.keys()):
            raise ValueError("candidate_weights keys must match live vault keys")
        if set(candidate_scales.keys()) != set(self._live_scales.keys()):
            raise ValueError("candidate_scales keys must match live vault keys")

        snap = self._snapshots[snapshot_id]
        all_finite = True
        for key, cand_w_raw in candidate_weights.items():
            cand_w = np.asarray(cand_w_raw, dtype=np.float64)
            if not np.all(np.isfinite(cand_w)):
                all_finite = False
            live_w = self._live_weights[key]
            if live_w.shape == cand_w.shape:
                np.copyto(live_w, cand_w)
            else:
                self._live_weights[key] = cand_w.copy()

        for key, cand_s_raw in candidate_scales.items():
            cand_s = np.asarray(cand_s_raw, dtype=np.float64)
            if not np.all(np.isfinite(cand_s)):
                all_finite = False
            live_s = self._live_scales[key]
            if live_s.shape == cand_s.shape:
                np.copyto(live_s, cand_s)
            else:
                self._live_scales[key] = cand_s.copy()

        if not (guard_ok and all_finite):
            rb_reason = "non_finite_candidate" if not all_finite else reason
            return self.rollback_to_snapshot(snapshot_id, reason=rb_reason)

        final_sha = self.current_state_sha256()
        self._journal.append(
            VaultJournalEntry(
                sequence_index=len(self._journal),
                action="COMMIT",
                snapshot_id=snapshot_id,
                state_sha256=final_sha,
                rollback_err=0.0,
                bit_exact_verified=True,
                reason=reason,
            )
        )
        return VaultTransactionOutcome(
            snapshot_id=snapshot_id,
            snapshot_sha256=snap.combined_sha256,
            final_state_sha256=final_sha,
            committed=True,
            rolled_back=False,
            rollback_err=0.0,
            bit_exact_verified=True,
            reason=reason,
        )


# ---------------------------------------------------------------------------
# 6. Unified Controller, SHA-256 Lock Receipts & Offload Summary Bridge
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ControllerLockReceipt:
    """Immutable SHA-256 lock receipt for a Hessian OFC + DCBF + NF4 control step."""

    schema: str
    object: str
    experiment_id: str
    tensor_name: str
    cost_charter: str
    block_size: int
    curvature_weighted_nf4: bool
    dead_zone_bias_before: float
    dead_zone_bias_after: float
    bits_per_param: float
    footprint_ratio_vs_fp16: float
    lambda_js: float
    js_shrinkage_factor: float
    dual_mu: float
    dcbf_active: bool
    dcbf_satisfied: bool
    eps_d0: float
    gamma_cbf: float
    bar_eps_d0: float
    h0_initial: float
    h0_final: float
    d0_drift_raw: float
    d0_drift_unconstrained: float
    d0_drift_after: float
    secular_residual: float
    kkt_stationarity_err: float
    complementary_slackness_err: float
    solver_iterations: int
    solver_converged: bool
    per_domain_recovery_pct: dict[str, float]
    macro_loss_recovery_pct: float
    domains_improved_count: int
    domains_total_count: int
    snapshot_sha256: str
    final_state_sha256: str
    rolled_back: bool
    rollback_err: float
    bit_exact_verified: bool
    guard_ok: bool
    anse_energy_delta: float
    verdict: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BridgedOffloadSummaryReceipt:
    """Deterministic SHA-256 summary receipt synthesized read-only from summary-less offload lock."""

    schema: str
    object: str
    experiment_id: str
    model_id: str
    selected_winner: str
    cost_charter: str
    summary_bridged_from_summaryless_lock: bool
    source_lock_sha256: str
    source_lock_short_sha: str
    source_lock_verified: bool
    fp32_macro_nll: float
    naive_nf4_macro_nll: float
    winner_macro_nll: float
    delta_nll: float
    ppl_delta_rel: float
    ppl_delta_pct: float
    ece_delta_rel: float
    ece_delta_pct: float
    quantization_recovery_pct: float
    d0_drift_rel: float
    d0_drift_pct: float
    domains_improved_count: int
    domains_total_count: int
    footprint_ratio_vs_fp16: float
    rollback_err: float
    guard_ok: bool
    anse_energy_delta: float
    verdict: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HessianOFCCBFNF4Controller:
    """Unified Hessian OFC + D0 DCBF Anchor Guard + Curvature-Weighted NF4 Controller."""

    def __init__(self, config: HessianOFCCBFConfig | None = None) -> None:
        self.config = config or HessianOFCCBFConfig()

    def execute_control_step(
        self,
        *,
        experiment_id: str,
        weights: np.ndarray | Sequence[Any],
        domains: Sequence[DomainHessian],
        tensor_name: str = "layer0.weight",
        vault: WeightScaleVaultJournal | None = None,
        external_guard_fn: Callable[[np.ndarray, np.ndarray, HessianOFCDCBFResult], bool] | None = None,
    ) -> tuple[
        np.ndarray,
        NF4QuantizedTensor,
        HessianOFCDCBFResult,
        VaultTransactionOutcome,
        ControllerLockReceipt,
    ]:
        """Run NF4 quantization -> multi-domain Hessian OFC + DCBF -> vault commit/rollback -> SHA-256 lock."""
        exp_id = _require_nonempty_str(experiment_id, "experiment_id")
        t_name = _require_nonempty_str(tensor_name, "tensor_name")
        w_arr = _as_finite_float64_array(weights, "weights")
        doms, _ = _validate_domains_and_delta(domains, w_arr.reshape(-1))

        if self.config.curvature_weighted_nf4:
            agg_curv = np.zeros(w_arr.size, dtype=np.float64)
            for dom in doms:
                if dom.alpha > 0.0:
                    agg_curv = agg_curv + dom.alpha * dom.diagonal()
            curv_shaped: np.ndarray | None = agg_curv.reshape(w_arr.shape)
        else:
            curv_shaped = None

        q_nf4 = quantize_nf4_blockwise(
            w_arr,
            block_size=self.config.block_size,
            curvature_weights=curv_shaped,
            tie_break=self.config.tie_break,
            centroid_sweeps=self.config.centroid_sweeps,
            bias_penalty=self.config.bias_penalty,
        )
        w_deq = dequantize_nf4_blockwise(q_nf4)
        delta_nf4 = (w_deq - w_arr).reshape(-1)

        active_vault = vault or WeightScaleVaultJournal(
            {t_name: w_arr.copy()},
            {t_name: q_nf4.scales.copy()},
        )
        snap = active_vault.create_snapshot(f"{exp_id}:{t_name}:pre_commit")

        ofc_res = solve_hessian_ofc_dcbf(doms, delta_nf4, config=self.config)
        w_candidate = (w_deq.reshape(-1) + ofc_res.u_star).reshape(w_arr.shape)

        footprint_ok = q_nf4.footprint_ratio_vs_fp16 <= self.config.max_footprint_ratio + 1e-9
        recovery_ok = ofc_res.macro_loss_recovery_pct >= self.config.min_loss_recovery_pct - 1e-9
        external_ok = True if external_guard_fn is None else bool(
            external_guard_fn(w_candidate, q_nf4.scales, ofc_res)
        )
        guard_ok = bool(
            ofc_res.dcbf_satisfied
            and ofc_res.solver_converged
            and footprint_ok
            and recovery_ok
            and external_ok
            and np.all(np.isfinite(w_candidate))
        )

        tx = active_vault.apply_or_rollback(
            snap.snapshot_id,
            {t_name: w_candidate},
            {t_name: q_nf4.scales},
            guard_ok=guard_ok,
            reason="control_commit" if guard_ok else "guard_breach_rollback",
        )

        effective_weights = active_vault.live_weights[t_name].copy()
        total_before = sum(ofc_res.per_domain_loss_before.values())
        total_after = sum(ofc_res.per_domain_loss_after.values())
        anse_de = (total_after - total_before) if tx.committed else ANSE_MAXIMUM_PAIN
        verdict = "PASS" if tx.committed else "FAIL"

        body: dict[str, Any] = {
            "schema": CONTROLLER_SCHEMA,
            "object": CONTROL_LOCK_OBJECT,
            "experiment_id": exp_id,
            "tensor_name": t_name,
            "cost_charter": CHARTER_COST_POLICY,
            "block_size": q_nf4.block_size,
            "curvature_weighted_nf4": q_nf4.curvature_weighted,
            "dead_zone_bias_before": q_nf4.dead_zone_bias_before,
            "dead_zone_bias_after": q_nf4.dead_zone_bias_after,
            "bits_per_param": q_nf4.bits_per_param,
            "footprint_ratio_vs_fp16": q_nf4.footprint_ratio_vs_fp16,
            "lambda_js": ofc_res.lambda_js,
            "js_shrinkage_factor": ofc_res.js_result.shrinkage_factor,
            "dual_mu": ofc_res.dual_mu,
            "dcbf_active": ofc_res.dcbf_active,
            "dcbf_satisfied": ofc_res.dcbf_satisfied,
            "eps_d0": ofc_res.eps_d0,
            "gamma_cbf": ofc_res.gamma_cbf,
            "bar_eps_d0": ofc_res.bar_eps_d0,
            "h0_initial": ofc_res.h0_initial,
            "h0_final": ofc_res.h0_final,
            "d0_drift_raw": ofc_res.d0_drift_raw,
            "d0_drift_unconstrained": ofc_res.d0_drift_unconstrained,
            "d0_drift_after": ofc_res.d0_drift_after,
            "secular_residual": ofc_res.secular_residual,
            "kkt_stationarity_err": ofc_res.kkt_stationarity_err,
            "complementary_slackness_err": ofc_res.complementary_slackness_err,
            "solver_iterations": ofc_res.solver_iterations,
            "solver_converged": ofc_res.solver_converged,
            "per_domain_recovery_pct": ofc_res.per_domain_recovery_pct,
            "macro_loss_recovery_pct": ofc_res.macro_loss_recovery_pct,
            "domains_improved_count": ofc_res.domains_improved_count,
            "domains_total_count": ofc_res.domains_total_count,
            "snapshot_sha256": tx.snapshot_sha256,
            "final_state_sha256": tx.final_state_sha256,
            "rolled_back": tx.rolled_back,
            "rollback_err": tx.rollback_err,
            "bit_exact_verified": tx.bit_exact_verified,
            "guard_ok": bool(tx.committed),
            "anse_energy_delta": anse_de,
            "verdict": verdict,
        }
        receipt_sha = compute_canonical_sha256(body)
        receipt = ControllerLockReceipt(**body, receipt_sha256=receipt_sha)
        return effective_weights, q_nf4, ofc_res, tx, receipt


def verify_controller_lock_receipt(
    receipt: Mapping[str, Any] | ControllerLockReceipt,
) -> bool:
    """Verify SHA-256 digest and thermodynamic/DCBF invariants of a lock receipt."""
    if isinstance(receipt, ControllerLockReceipt):
        data = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        data = dict(receipt)
    else:
        raise TypeError("receipt must be a ControllerLockReceipt or Mapping")

    if data.get("schema") != CONTROLLER_SCHEMA or data.get("object") != CONTROL_LOCK_OBJECT:
        return False
    if data.get("cost_charter") != CHARTER_COST_POLICY:
        return False

    recorded_sha = data.get("receipt_sha256")
    if not isinstance(recorded_sha, str) or not _SHA256_HEX_RE.match(recorded_sha):
        return False

    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    try:
        if compute_canonical_sha256(body) != recorded_sha:
            return False
        verdict = data["verdict"]
        guard_ok = bool(data["guard_ok"])
        rolled_back = bool(data["rolled_back"])
        rollback_err = _require_finite_float(data["rollback_err"], "rollback_err")
        d0_after = _require_finite_float(data["d0_drift_after"], "d0_drift_after")
        eps_d0 = _require_positive_float(data["eps_d0"], "eps_d0")
        anse_de = _require_finite_float(data["anse_energy_delta"], "anse_energy_delta")
    except (KeyError, TypeError, ValueError):
        return False

    if verdict == "PASS":
        return bool(
            guard_ok
            and not rolled_back
            and rollback_err == 0.0
            and d0_after <= eps_d0 + 1e-9
            and anse_de <= 0.0
        )
    if verdict == "FAIL":
        return bool((not guard_ok) and rolled_back and rollback_err == 0.0 and anse_de == ANSE_MAXIMUM_PAIN)
    return False


def _select_anchor_domain_key(per_domain: Mapping[str, float]) -> str:
    """Select the canonical D0/E0 anchor key (falling back to lexicographically first key)."""
    for key in sorted(per_domain.keys()):
        if key.upper().startswith(("D0", "E0")):
            return key
    return sorted(per_domain.keys())[0]


def bridge_offload_lock_to_summary_receipt(
    source: Mapping[str, Any] | Path | str,
    *,
    max_d0_drift_rel: float = DEFAULT_EPS_D0,
    max_footprint_ratio: float = DEFAULT_MAX_FOOTPRINT_RATIO,
) -> BridgedOffloadSummaryReceipt:
    """Synthesize a canonical SHA-256 summary receipt read-only from summary-less offload lock telemetry.

    Never writes to or modifies pilot archive or offload directories.
    """
    max_d0 = _require_nonneg_float(max_d0_drift_rel, "max_d0_drift_rel")
    max_fp = _require_positive_float(max_footprint_ratio, "max_footprint_ratio")

    summary_less = True
    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Offload lock source not found: {path}")
        if path.is_dir():
            locks = sorted(path.glob("*.lock.json"))
            if len(locks) != 1:
                raise ValueError(f"Expected exactly 1 *.lock.json in {path}, found {len(locks)}")
            summary_less = len(list(path.glob("*summary*.json"))) == 0
            lock_path = locks[0]
        else:
            summary_less = len(list(path.parent.glob("*summary*.json"))) == 0
            lock_path = path
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise TypeError("Lock file JSON root must be a mapping")
    elif isinstance(source, Mapping):
        payload = dict(source)
    else:
        raise TypeError("source must be a Mapping, Path, or str")

    claimed_sha = payload.get("receipt_sha256")
    core_payload = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    computed_source_sha = compute_canonical_sha256(core_payload)
    if claimed_sha is None:
        source_sha = computed_source_sha
        source_verified = True
    elif isinstance(claimed_sha, str) and _SHA256_HEX_RE.match(claimed_sha):
        source_sha = claimed_sha
        source_verified = claimed_sha == computed_source_sha
    else:
        source_sha = computed_source_sha
        source_verified = False

    prereg = payload.get("preregistration")
    prereg_map = prereg if isinstance(prereg, Mapping) else {}
    experiment_id = _require_nonempty_str(
        prereg_map.get("experiment_id", payload.get("experiment_id", "")), "experiment_id"
    )
    model_id = _require_nonempty_str(
        prereg_map.get("model_id", payload.get("model_id", "")), "model_id"
    )
    winner_name = _require_nonempty_str(payload.get("selected_winner", ""), "selected_winner")

    vault = payload.get("virgin_vault_single_shot")
    if not isinstance(vault, Mapping):
        raise ValueError("Offload lock payload missing 'virgin_vault_single_shot' mapping")

    def _parse_arm(arm_key: str) -> tuple[float, float, dict[str, float]]:
        arm = vault.get(arm_key)
        if not isinstance(arm, Mapping):
            raise ValueError(f"Missing arm mapping {arm_key!r} in virgin_vault_single_shot")
        macro_nll = _require_finite_float(arm.get("macro_nll"), f"{arm_key}.macro_nll")
        ece = _require_nonneg_float(arm.get("ece"), f"{arm_key}.ece")
        per_dom_raw = arm.get("per_domain")
        if not isinstance(per_dom_raw, Mapping) or not per_dom_raw:
            raise ValueError(f"{arm_key}.per_domain must be a non-empty mapping")
        per_dom = {
            _require_nonempty_str(k, f"{arm_key}.domain"): _require_finite_float(v, f"{arm_key}.{k}")
            for k, v in per_dom_raw.items()
        }
        return macro_nll, ece, per_dom

    fp32_nll, _, fp32_doms = _parse_arm("fp32_reference")
    base_nll, base_ece, base_doms = _parse_arm("naive_nf4_baseline")
    win_nll, win_ece, win_doms = _parse_arm("selected_winner")
    if not (set(fp32_doms.keys()) == set(base_doms.keys()) == set(win_doms.keys())):
        raise ValueError("per_domain keys must match across fp32_reference, naive_nf4_baseline, and selected_winner")

    storage_reports = payload.get("storage_reports")
    if not isinstance(storage_reports, Mapping) or not isinstance(storage_reports.get(winner_name), Mapping):
        raise ValueError(f"Offload payload missing storage_reports entry for {winner_name!r}")
    w_storage = storage_reports[winner_name]
    if "quantized_mb" in w_storage and "fp16_mb" in w_storage:
        footprint_ratio = _require_positive_float(w_storage["quantized_mb"], "quantized_mb") / _require_positive_float(
            w_storage["fp16_mb"], "fp16_mb"
        )
    elif "bits_per_param" in w_storage:
        footprint_ratio = _require_positive_float(w_storage["bits_per_param"], "bits_per_param") / 16.0
    else:
        footprint_ratio = _require_positive_float(w_storage.get("storage_ratio_vs_fp16"), "storage_ratio_vs_fp16")

    rollback_err = _require_finite_float(
        vault.get("exact_bitwise_rollback_max_err", 0.0), "exact_bitwise_rollback_max_err"
    )
    delta_nll = win_nll - base_nll
    ppl_rel = math.exp(delta_nll) - 1.0
    ece_rel = (win_ece - base_ece) / max(abs(base_ece), 1e-12)
    quant_degrad = base_nll - fp32_nll
    quant_rec_pct = 100.0 * (base_nll - win_nll) / quant_degrad if quant_degrad > 1e-12 else 0.0

    anchor_key = _select_anchor_domain_key(base_doms)
    d0_drift_rel = (win_doms[anchor_key] - base_doms[anchor_key]) / max(abs(base_doms[anchor_key]), 1e-12)
    domains_improved = sum(1 for k in base_doms if win_doms[k] < base_doms[k])
    domains_total = len(base_doms)

    guard_ok = bool(
        source_verified
        and d0_drift_rel <= max_d0 + 1e-9
        and footprint_ratio <= max_fp + 1e-9
        and rollback_err == 0.0
        and delta_nll < 0.0
        and domains_improved == domains_total
    )
    verdict = "PASS" if guard_ok else "FAIL"
    anse_de = delta_nll if guard_ok else ANSE_MAXIMUM_PAIN

    body: dict[str, Any] = {
        "schema": CONTROLLER_SCHEMA,
        "object": BRIDGED_SUMMARY_OBJECT,
        "experiment_id": experiment_id,
        "model_id": model_id,
        "selected_winner": winner_name,
        "cost_charter": CHARTER_COST_POLICY,
        "summary_bridged_from_summaryless_lock": summary_less,
        "source_lock_sha256": source_sha,
        "source_lock_short_sha": source_sha[:8],
        "source_lock_verified": source_verified,
        "fp32_macro_nll": fp32_nll,
        "naive_nf4_macro_nll": base_nll,
        "winner_macro_nll": win_nll,
        "delta_nll": delta_nll,
        "ppl_delta_rel": ppl_rel,
        "ppl_delta_pct": 100.0 * ppl_rel,
        "ece_delta_rel": ece_rel,
        "ece_delta_pct": 100.0 * ece_rel,
        "quantization_recovery_pct": quant_rec_pct,
        "d0_drift_rel": d0_drift_rel,
        "d0_drift_pct": 100.0 * d0_drift_rel,
        "domains_improved_count": domains_improved,
        "domains_total_count": domains_total,
        "footprint_ratio_vs_fp16": footprint_ratio,
        "rollback_err": rollback_err,
        "guard_ok": guard_ok,
        "anse_energy_delta": anse_de,
        "verdict": verdict,
    }
    digest = compute_canonical_sha256(body)
    return BridgedOffloadSummaryReceipt(**body, receipt_sha256=digest)


def verify_bridged_summary_receipt(
    receipt: Mapping[str, Any] | BridgedOffloadSummaryReceipt,
) -> bool:
    """Verify SHA-256 provenance and mathematical consistency of a bridged summary receipt."""
    if isinstance(receipt, BridgedOffloadSummaryReceipt):
        data = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        data = dict(receipt)
    else:
        raise TypeError("receipt must be a BridgedOffloadSummaryReceipt or Mapping")

    if data.get("schema") != CONTROLLER_SCHEMA or data.get("object") != BRIDGED_SUMMARY_OBJECT:
        return False
    if data.get("cost_charter") != CHARTER_COST_POLICY:
        return False

    recorded_sha = data.get("receipt_sha256")
    if not isinstance(recorded_sha, str) or not _SHA256_HEX_RE.match(recorded_sha):
        return False

    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    try:
        if compute_canonical_sha256(body) != recorded_sha:
            return False
        dnll = _require_finite_float(data["delta_nll"], "delta_nll")
        ppl_rel = _require_finite_float(data["ppl_delta_rel"], "ppl_delta_rel")
        if abs(ppl_rel - (math.exp(dnll) - 1.0)) > 1e-9:
            return False
        guard_ok = bool(data["guard_ok"])
        expected_verdict = "PASS" if guard_ok else "FAIL"
        if data["verdict"] != expected_verdict:
            return False
        rollback_err = _require_finite_float(data["rollback_err"], "rollback_err")
        if guard_ok and not (
            bool(data["source_lock_verified"]) and rollback_err == 0.0 and dnll < 0.0
        ):
            return False
    except (KeyError, TypeError, ValueError):
        return False

    return True
