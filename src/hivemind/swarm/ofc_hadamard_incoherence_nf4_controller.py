# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""OFC-Partitioned Walsh-Hadamard Incoherence Preconditioning, Curvature-Rotated D4 NF4
Recovery, and Empirical-Bernstein Vault Stopping Gate (NEURAL-CTRL-DYN-61).

Cleanroom Python 3.11+ standard-library + NumPy implementation (0 MiB GPU VRAM, zero
external network I/O, zero subprocess calls, ``0.00 EUR / 0.00 USD`` charter) providing:

1. **OFC-Partitioned Block-Orthogonal Walsh-Hadamard Incoherence Preconditioning**
   (:func:`build_ofc_partitioned_hadamard_operator`,
   :func:`apply_ofc_partitioned_rotation`, :func:`compute_weight_incoherence`):
   Preserves an exact identity block ``I_{|S|}`` on protected ``<1%`` OFC value-neuron and
   massive-activation indices ``S`` (guaranteeing bitwise ``max_ofc_leak == 0.0``) while
   decomposing arbitrary complement dimension ``m = dim - |S|`` into maximal dyadic powers
   of two with Rademacher-signed normalized Sylvester Walsh-Hadamard blocks plus a
   deterministic orthogonal cross-block Givens/butterfly mixer whenever ``m`` is not a power
   of two (certifying ``||Q_part^T Q_part - I_d||_F < 1e-12`` for every ``m >= 1``).
2. **Canonical 16-Level Dettmers NF4 Block64 Quantization & Curvature-Rotated D4 SVD
   Recovery** (:func:`quantize_dequantize_nf4_blockwise`,
   :func:`recover_weight_ofc_hadamard_d4_nf4`):
   Rotates weights into the OFC-partitioned incoherence frame ``W_rot = W @ Q_part^T``,
   transports diagonal curvature trace-preservingly via ``h_rot_j = sum_l Q_part[j, l]^2 h_l``,
   quantizes complement columns ``S_perp`` with NF4 block64 while restoring ``S`` to exact
   FP16 precision, computes the globally optimal Eckart-Young D4 diagonal-Hessian
   right-weighted thin SVD residual of
   ``M = (W_rot[:, S_perp] - W_q[:, S_perp]) @ Q_perp @ diag(h_{S_perp}^{1/2})`` folded
   cleanly back into original coordinates with exact zero residual leakage onto ``S``, and
   accounts exact ``bits_per_param <= 4.80`` (``<= 0.30x`` FP16).
3. **Finite-Sample Maurer-Pontil Empirical-Bernstein Vault Stopping Gate**
   (:func:`compute_empirical_bernstein_ucb`,
   :func:`evaluate_empirical_bernstein_stopping_gate`):
   Applies Bonferroni family-wise control (``alpha / K`` across ``K`` domains) to certify
   ``CERTIFIED_PROMOTE`` (``burn_virgin_vault=True``) for PILOT18-grade multi-domain
   improvements while halting before burning the single-shot virgin vault
   (``ABSTAIN_HIGH_VARIANCE`` or ``HONEST_FAIL_GUARD_BREACH``, ``burn_virgin_vault=False``,
   ``anse_energy=1e6``) on high-variance or guard-breaching PILOT14-grade regimes.
4. **Bit-Exact Atomic Rollback Controller & Canonical SHA-256 Provenance**
   (:class:`OFCHadamardNF4Controller`, :func:`verify_control_receipt`):
   Journals a bit-exact pre-edit weight snapshot, verifies ``np.array_equal`` and
   ``rollback_err == 0.0`` on any rejection, bit-budget breach, or non-finite anomaly, and
   emits tamper-evident canonical sorted-JSON SHA-256 receipts.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

CONTROLLER_SCHEMA: str = "hivemind.ofc_hadamard_incoherence_nf4_controller/1"
CONTROL_RECEIPT_OBJECT: str = "hivemind.ofc_hadamard_incoherence_nf4_control_receipt"
CHARTER_COST_POLICY: str = "0.00 EUR / 0.00 USD"

ANSE_MAXIMUM_PAIN: float = 1e6
DEFAULT_NF4_BLOCK_SIZE: int = 64
DEFAULT_D4_SVD_RANK: int = 16
DEFAULT_RADEMACHER_SEED: int = 42
DEFAULT_HESSIAN_EPS: float = 1e-6
DEFAULT_MAX_AVG_BPP: float = 4.80
MAX_STORAGE_RATIO_VS_FP16: float = 0.30
DEFAULT_D0_REL_GUARD: float = 0.01
DEFAULT_BERNSTEIN_ALPHA: float = 0.05
MAX_SEED_U32: int = 0xFFFFFFFF
_FP16_FINITE_MAX: float = float(np.finfo(np.float16).max)

DECISION_CERTIFIED_PROMOTE: str = "CERTIFIED_PROMOTE"
DECISION_ABSTAIN_HIGH_VARIANCE: str = "ABSTAIN_HIGH_VARIANCE"
DECISION_HONEST_FAIL_GUARD_BREACH: str = "HONEST_FAIL_GUARD_BREACH"
DECISION_REJECT_NON_FINITE: str = "REJECT_NON_FINITE"

VALID_DECISIONS: frozenset[str] = frozenset(
    {
        DECISION_CERTIFIED_PROMOTE,
        DECISION_ABSTAIN_HIGH_VARIANCE,
        DECISION_HONEST_FAIL_GUARD_BREACH,
        DECISION_REJECT_NON_FINITE,
    }
)

PILOT18_WINNER_ARM: str = "ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"
PILOT18_LOCK_FILENAME: str = "pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json"
PILOT18_CANONICAL_DOMAINS: tuple[str, ...] = (
    "D0_general_prose",
    "D1_python_systems_code",
    "D2_formal_math_lean4",
    "D3_computational_physics",
)

# Canonical 16-level Dettmers QLoRA NormalFloat-4 (NF4) quantile codebook.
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
_NF4_MIDPOINTS: np.ndarray = 0.5 * (_NF4_CODEBOOK[:-1] + _NF4_CODEBOOK[1:])
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdef")


# ---------------------------------------------------------------------------
# 1. Strict Validation & Canonical SHA-256 Helpers
# ---------------------------------------------------------------------------


def _require_int(value: Any, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {ival}")
    if max_value is not None and ival > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {ival}")
    return ival


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if strict_min and not (fval > min_value):
            raise ValueError(f"{name} must be > {min_value}, got {fval}")
        if not strict_min and fval < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    if max_value is not None:
        if strict_max and not (fval < max_value):
            raise ValueError(f"{name} must be < {max_value}, got {fval}")
        if not strict_max and fval > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {fval}")
    return fval


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def _validate_protected_indices(dim: int, protected_indices: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate protected indices ``S`` in ``[0, dim)`` and return sorted ``(S, S_perp)``."""
    _require_int(dim, "dim", min_value=1)
    if isinstance(protected_indices, (str, bytes)) or not isinstance(protected_indices, (Sequence, np.ndarray)):
        raise ValueError("protected_indices must be a sequence of integer column indices")
    seen: set[int] = set()
    ordered: list[int] = []
    for raw_idx in protected_indices:
        idx = _require_int(raw_idx, "protected_index", min_value=0, max_value=dim - 1)
        if idx in seen:
            raise ValueError(f"duplicate protected index {idx}")
        seen.add(idx)
        ordered.append(idx)
    ordered.sort()
    complement = tuple(j for j in range(dim) if j not in seen)
    return tuple(ordered), complement


def _validate_array(
    array: Any,
    name: str,
    *,
    allowed_ndims: tuple[int, ...] = (2,),
    require_finite: bool = True,
) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float64)
    if arr.ndim not in allowed_ndims:
        raise ValueError(f"{name} must have ndim in {allowed_ndims}, got ndim={arr.ndim}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if require_finite and not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _cast_fp16_roundtrip(values: np.ndarray) -> np.ndarray:
    """Round finite float64 values to exact IEEE-754 FP16 values represented in float64."""
    clipped = np.clip(values, -_FP16_FINITE_MAX, _FP16_FINITE_MAX)
    return clipped.astype(np.float16).astype(np.float64)


def _array_bytes_sha256(array: np.ndarray) -> str:
    """Compute exact content digest over array shape, dtype descriptor, and raw IEEE-754 bytes."""
    contiguous = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    header = json.dumps(
        {"shape": list(contiguous.shape), "dtype": str(contiguous.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    hasher.update(header)
    hasher.update(b"\x00")
    hasher.update(contiguous.tobytes())
    return hasher.hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    """Encode a JSON-compatible payload into canonical sorted-key UTF-8 bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def compute_canonical_sha256(payload: Any, *, exclude_keys: Sequence[str] = ()) -> str:
    """Compute lowercase SHA-256 hex digest over canonical sorted-key JSON."""
    if exclude_keys and isinstance(payload, Mapping):
        excluded = set(exclude_keys)
        filtered = {k: v for k, v in payload.items() if k not in excluded}
        return hashlib.sha256(canonical_json_bytes(filtered)).hexdigest()
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


# ---------------------------------------------------------------------------
# 2. Immutable Validated Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OFCHadamardNF4Config:
    """Validated immutable configuration for OFC-Hadamard D4 NF4 recovery & stopping gate."""

    rank: int = DEFAULT_D4_SVD_RANK
    block_size: int = DEFAULT_NF4_BLOCK_SIZE
    seed: int = DEFAULT_RADEMACHER_SEED
    eps: float = DEFAULT_HESSIAN_EPS
    max_avg_bpp: float = DEFAULT_MAX_AVG_BPP
    max_storage_ratio_vs_fp16: float = MAX_STORAGE_RATIO_VS_FP16
    d0_rel_guard: float = DEFAULT_D0_REL_GUARD
    alpha: float = DEFAULT_BERNSTEIN_ALPHA
    charter_cost_policy: str = CHARTER_COST_POLICY

    def __post_init__(self) -> None:
        _require_int(self.rank, "rank", min_value=1)
        _require_int(self.block_size, "block_size", min_value=1)
        _require_int(self.seed, "seed", min_value=0, max_value=MAX_SEED_U32)
        _require_finite_float(self.eps, "eps", min_value=0.0, strict_min=True)
        ratio = _require_finite_float(
            self.max_storage_ratio_vs_fp16,
            "max_storage_ratio_vs_fp16",
            min_value=0.0,
            max_value=MAX_STORAGE_RATIO_VS_FP16,
            strict_min=True,
        )
        _require_finite_float(
            self.max_avg_bpp,
            "max_avg_bpp",
            min_value=0.0,
            max_value=16.0 * ratio + 1e-12,
            strict_min=True,
        )
        _require_finite_float(self.d0_rel_guard, "d0_rel_guard", min_value=0.0)
        _require_finite_float(self.alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)
        if self.charter_cost_policy != CHARTER_COST_POLICY:
            raise ValueError(f"charter_cost_policy must equal {CHARTER_COST_POLICY!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a canonical JSON-compatible dictionary."""
        return {
            "rank": self.rank,
            "block_size": self.block_size,
            "seed": self.seed,
            "eps": self.eps,
            "max_avg_bpp": self.max_avg_bpp,
            "max_storage_ratio_vs_fp16": self.max_storage_ratio_vs_fp16,
            "d0_rel_guard": self.d0_rel_guard,
            "alpha": self.alpha,
            "charter_cost_policy": self.charter_cost_policy,
        }


@dataclass(frozen=True)
class IncoherenceRecoveryMetrics:
    """Validated telemetry for OFC-partitioned Walsh-Hadamard + D4 NF4 weight recovery."""

    shape: tuple[int, int]
    protected_count: int
    complement_dim: int
    effective_rank: int
    block_size: int
    seed_u32: int
    dyadic_block_sizes: tuple[int, ...]
    used_cross_block_mixer: bool
    orthogonality_error_fro: float
    max_ofc_leak: float
    hessian_trace_original: float
    hessian_trace_rotated: float
    hessian_trace_rel_err: float
    incoherence_mu_before: float
    incoherence_mu: float
    incoherence_reduction_ratio: float
    naive_nf4_hessian_error: float
    unrotated_d4_nf4_hessian_error: float
    recovered_hessian_error: float
    quant_loss_recovered_pct: float
    beats_naive_nf4: bool
    beats_unrotated_d4_nf4: bool
    nf4_nibble_bits: int
    scale_bits: int
    ofc_fp16_bits: int
    svd_factor_bits: int
    seed_bits: int
    total_bits: int
    bits_per_param: float
    storage_ratio_vs_fp16: float
    max_avg_bpp: float
    bit_budget_ok: bool

    def __post_init__(self) -> None:
        if len(self.shape) != 2:
            raise ValueError("shape must be a 2-tuple (d_out, d_in)")
        d_out = _require_int(self.shape[0], "shape[0]", min_value=1)
        d_in = _require_int(self.shape[1], "shape[1]", min_value=1)
        prot = _require_int(self.protected_count, "protected_count", min_value=0, max_value=d_in)
        comp = _require_int(self.complement_dim, "complement_dim", min_value=1, max_value=d_in)
        if prot + comp != d_in:
            raise ValueError("protected_count + complement_dim must equal shape[1]")
        _require_int(self.effective_rank, "effective_rank", min_value=1, max_value=min(d_out, comp))
        _require_int(self.block_size, "block_size", min_value=1)
        _require_int(self.seed_u32, "seed_u32", min_value=0, max_value=MAX_SEED_U32)
        if sum(self.dyadic_block_sizes) != comp:
            raise ValueError("sum(dyadic_block_sizes) must equal complement_dim")
        _require_bool(self.used_cross_block_mixer, "used_cross_block_mixer")
        _require_finite_float(self.orthogonality_error_fro, "orthogonality_error_fro", min_value=0.0)
        _require_finite_float(self.max_ofc_leak, "max_ofc_leak", min_value=0.0)
        _require_finite_float(self.hessian_trace_original, "hessian_trace_original", min_value=0.0)
        _require_finite_float(self.hessian_trace_rotated, "hessian_trace_rotated", min_value=0.0)
        _require_finite_float(self.hessian_trace_rel_err, "hessian_trace_rel_err", min_value=0.0)
        _require_finite_float(self.incoherence_mu_before, "incoherence_mu_before", min_value=0.0)
        _require_finite_float(self.incoherence_mu, "incoherence_mu", min_value=0.0)
        _require_finite_float(self.incoherence_reduction_ratio, "incoherence_reduction_ratio", min_value=0.0)
        _require_finite_float(self.naive_nf4_hessian_error, "naive_nf4_hessian_error", min_value=0.0)
        _require_finite_float(self.unrotated_d4_nf4_hessian_error, "unrotated_d4_nf4_hessian_error", min_value=0.0)
        _require_finite_float(self.recovered_hessian_error, "recovered_hessian_error", min_value=0.0)
        _require_finite_float(self.quant_loss_recovered_pct, "quant_loss_recovered_pct")
        _require_bool(self.beats_naive_nf4, "beats_naive_nf4")
        _require_bool(self.beats_unrotated_d4_nf4, "beats_unrotated_d4_nf4")
        nf4_b = _require_int(self.nf4_nibble_bits, "nf4_nibble_bits", min_value=0)
        sc_b = _require_int(self.scale_bits, "scale_bits", min_value=0)
        ofc_b = _require_int(self.ofc_fp16_bits, "ofc_fp16_bits", min_value=0)
        svd_b = _require_int(self.svd_factor_bits, "svd_factor_bits", min_value=0)
        sd_b = _require_int(self.seed_bits, "seed_bits", min_value=0)
        tot_b = _require_int(self.total_bits, "total_bits", min_value=1)
        if nf4_b + sc_b + ofc_b + svd_b + sd_b != tot_b:
            raise ValueError("total_bits must equal sum of component bit fields")
        _require_finite_float(self.bits_per_param, "bits_per_param", min_value=0.0, strict_min=True)
        _require_finite_float(self.storage_ratio_vs_fp16, "storage_ratio_vs_fp16", min_value=0.0, strict_min=True)
        _require_finite_float(self.max_avg_bpp, "max_avg_bpp", min_value=0.0, strict_min=True)
        _require_bool(self.bit_budget_ok, "bit_budget_ok")

    def to_dict(self) -> dict[str, Any]:
        """Serialize recovery metrics to a canonical JSON-compatible dictionary."""
        return {
            "shape": [self.shape[0], self.shape[1]],
            "protected_count": self.protected_count,
            "complement_dim": self.complement_dim,
            "effective_rank": self.effective_rank,
            "block_size": self.block_size,
            "seed_u32": self.seed_u32,
            "dyadic_block_sizes": list(self.dyadic_block_sizes),
            "used_cross_block_mixer": self.used_cross_block_mixer,
            "orthogonality_error_fro": self.orthogonality_error_fro,
            "max_ofc_leak": self.max_ofc_leak,
            "hessian_trace_original": self.hessian_trace_original,
            "hessian_trace_rotated": self.hessian_trace_rotated,
            "hessian_trace_rel_err": self.hessian_trace_rel_err,
            "incoherence_mu_before": self.incoherence_mu_before,
            "incoherence_mu": self.incoherence_mu,
            "incoherence_reduction_ratio": self.incoherence_reduction_ratio,
            "naive_nf4_hessian_error": self.naive_nf4_hessian_error,
            "unrotated_d4_nf4_hessian_error": self.unrotated_d4_nf4_hessian_error,
            "recovered_hessian_error": self.recovered_hessian_error,
            "quant_loss_recovered_pct": self.quant_loss_recovered_pct,
            "beats_naive_nf4": self.beats_naive_nf4,
            "beats_unrotated_d4_nf4": self.beats_unrotated_d4_nf4,
            "nf4_nibble_bits": self.nf4_nibble_bits,
            "scale_bits": self.scale_bits,
            "ofc_fp16_bits": self.ofc_fp16_bits,
            "svd_factor_bits": self.svd_factor_bits,
            "seed_bits": self.seed_bits,
            "total_bits": self.total_bits,
            "bits_per_param": self.bits_per_param,
            "storage_ratio_vs_fp16": self.storage_ratio_vs_fp16,
            "max_avg_bpp": self.max_avg_bpp,
            "bit_budget_ok": self.bit_budget_ok,
        }


@dataclass(frozen=True)
class EmpiricalBernsteinCertificate:
    """Validated finite-sample Maurer-Pontil Empirical-Bernstein vault stopping certificate."""

    decision: str
    burn_virgin_vault: bool
    anse_energy: float
    domain_count: int
    alpha: float
    bonferroni_alpha: float
    d0_domain_key: str
    d0_base_nll: float
    d0_point_delta: float
    d0_relative_point: float
    d0_bernstein_ucb: float
    d0_relative_ucb: float
    d0_rel_guard: float
    nll_mean: float
    bernstein_ucb: float
    ppl_delta_pct: float
    ece_value: float
    quant_loss_recovered_pct: float
    bits_per_param: float
    max_avg_bpp: float
    domains_improved_count: int
    all_domains_point_non_positive: bool
    domain_point_means: tuple[tuple[str, float], ...]
    domain_bernstein_ucbs: tuple[tuple[str, float], ...]
    domain_sample_variances: tuple[tuple[str, float], ...]
    domain_chunk_counts: tuple[tuple[str, int], ...]
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.decision not in {
            DECISION_CERTIFIED_PROMOTE,
            DECISION_ABSTAIN_HIGH_VARIANCE,
            DECISION_HONEST_FAIL_GUARD_BREACH,
        }:
            raise ValueError(f"invalid stopping-gate decision {self.decision!r}")
        _require_bool(self.burn_virgin_vault, "burn_virgin_vault")
        _require_finite_float(self.anse_energy, "anse_energy")
        k_dom = _require_int(self.domain_count, "domain_count", min_value=1)
        _require_finite_float(self.alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)
        _require_finite_float(
            self.bonferroni_alpha,
            "bonferroni_alpha",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
        )
        if not isinstance(self.d0_domain_key, str) or not self.d0_domain_key:
            raise ValueError("d0_domain_key must be a non-empty string")
        _require_finite_float(self.d0_base_nll, "d0_base_nll", min_value=0.0, strict_min=True)
        _require_finite_float(self.d0_point_delta, "d0_point_delta")
        _require_finite_float(self.d0_relative_point, "d0_relative_point")
        _require_finite_float(self.d0_bernstein_ucb, "d0_bernstein_ucb")
        _require_finite_float(self.d0_relative_ucb, "d0_relative_ucb")
        _require_finite_float(self.d0_rel_guard, "d0_rel_guard", min_value=0.0)
        _require_finite_float(self.nll_mean, "nll_mean")
        _require_finite_float(self.bernstein_ucb, "bernstein_ucb")
        _require_finite_float(self.ppl_delta_pct, "ppl_delta_pct")
        _require_finite_float(self.ece_value, "ece_value")
        _require_finite_float(self.quant_loss_recovered_pct, "quant_loss_recovered_pct")
        _require_finite_float(self.bits_per_param, "bits_per_param", min_value=0.0, strict_min=True)
        _require_finite_float(self.max_avg_bpp, "max_avg_bpp", min_value=0.0, strict_min=True)
        _require_int(self.domains_improved_count, "domains_improved_count", min_value=0, max_value=k_dom)
        _require_bool(self.all_domains_point_non_positive, "all_domains_point_non_positive")
        if (
            len(self.domain_point_means) != k_dom
            or len(self.domain_bernstein_ucbs) != k_dom
            or len(self.domain_sample_variances) != k_dom
            or len(self.domain_chunk_counts) != k_dom
        ):
            raise ValueError("domain summary tuples must match domain_count")

    def to_dict(self) -> dict[str, Any]:
        """Serialize Empirical-Bernstein stopping certificate to canonical JSON dictionary."""
        return {
            "decision": self.decision,
            "burn_virgin_vault": self.burn_virgin_vault,
            "anse_energy": self.anse_energy,
            "domain_count": self.domain_count,
            "alpha": self.alpha,
            "bonferroni_alpha": self.bonferroni_alpha,
            "d0_domain_key": self.d0_domain_key,
            "d0_base_nll": self.d0_base_nll,
            "d0_point_delta": self.d0_point_delta,
            "d0_relative_point": self.d0_relative_point,
            "d0_bernstein_ucb": self.d0_bernstein_ucb,
            "d0_relative_ucb": self.d0_relative_ucb,
            "d0_rel_guard": self.d0_rel_guard,
            "nll_mean": self.nll_mean,
            "bernstein_ucb": self.bernstein_ucb,
            "ppl_delta_pct": self.ppl_delta_pct,
            "ece_value": self.ece_value,
            "quant_loss_recovered_pct": self.quant_loss_recovered_pct,
            "bits_per_param": self.bits_per_param,
            "max_avg_bpp": self.max_avg_bpp,
            "domains_improved_count": self.domains_improved_count,
            "all_domains_point_non_positive": self.all_domains_point_non_positive,
            "domain_point_means": dict(self.domain_point_means),
            "domain_bernstein_ucbs": dict(self.domain_bernstein_ucbs),
            "domain_sample_variances": dict(self.domain_sample_variances),
            "domain_chunk_counts": dict(self.domain_chunk_counts),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class HadamardNF4ControlReceipt:
    """Tamper-evident canonical SHA-256 provenance receipt for verified recovery execution."""

    schema: str
    object_type: str
    charter_cost_policy: str
    decision: str
    burn_virgin_vault: bool
    accepted: bool
    rollback_triggered: bool
    rollback_err: float
    rollback_bit_exact: bool
    anse_energy: float
    pre_edit_weight_sha256: str
    final_weight_sha256: str
    config: OFCHadamardNF4Config
    recovery_metrics: IncoherenceRecoveryMetrics | None
    bernstein_certificate: EmpiricalBernsteinCertificate | None
    reasons: tuple[str, ...]
    receipt_sha256: str

    def __post_init__(self) -> None:
        if self.schema != CONTROLLER_SCHEMA:
            raise ValueError(f"schema must equal {CONTROLLER_SCHEMA!r}")
        if self.object_type != CONTROL_RECEIPT_OBJECT:
            raise ValueError(f"object_type must equal {CONTROL_RECEIPT_OBJECT!r}")
        if self.charter_cost_policy != CHARTER_COST_POLICY:
            raise ValueError(f"charter_cost_policy must equal {CHARTER_COST_POLICY!r}")
        if self.decision not in VALID_DECISIONS:
            raise ValueError(f"invalid receipt decision {self.decision!r}")
        _require_bool(self.burn_virgin_vault, "burn_virgin_vault")
        _require_bool(self.accepted, "accepted")
        _require_bool(self.rollback_triggered, "rollback_triggered")
        _require_finite_float(self.rollback_err, "rollback_err", min_value=0.0)
        _require_bool(self.rollback_bit_exact, "rollback_bit_exact")
        _require_finite_float(self.anse_energy, "anse_energy")
        if not _is_sha256_hex(self.pre_edit_weight_sha256):
            raise ValueError("pre_edit_weight_sha256 must be a 64-char lowercase hex SHA-256")
        if not _is_sha256_hex(self.final_weight_sha256):
            raise ValueError("final_weight_sha256 must be a 64-char lowercase hex SHA-256")
        if not _is_sha256_hex(self.receipt_sha256):
            raise ValueError("receipt_sha256 must be a 64-char lowercase hex SHA-256")

    def to_dict(self) -> dict[str, Any]:
        """Serialize control receipt to canonical JSON-compatible dictionary."""
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "charter_cost_policy": self.charter_cost_policy,
            "decision": self.decision,
            "burn_virgin_vault": self.burn_virgin_vault,
            "accepted": self.accepted,
            "rollback_triggered": self.rollback_triggered,
            "rollback_err": self.rollback_err,
            "rollback_bit_exact": self.rollback_bit_exact,
            "anse_energy": self.anse_energy,
            "pre_edit_weight_sha256": self.pre_edit_weight_sha256,
            "final_weight_sha256": self.final_weight_sha256,
            "config": self.config.to_dict(),
            "recovery_metrics": None if self.recovery_metrics is None else self.recovery_metrics.to_dict(),
            "bernstein_certificate": (
                None if self.bernstein_certificate is None else self.bernstein_certificate.to_dict()
            ),
            "reasons": list(self.reasons),
            "receipt_sha256": self.receipt_sha256,
        }


# ---------------------------------------------------------------------------
# 3. OFC-Partitioned Block-Orthogonal Walsh-Hadamard Incoherence Preconditioning
# ---------------------------------------------------------------------------


def _dyadic_decomposition(m: int) -> tuple[int, ...]:
    """Decompose positive integer ``m`` into descending maximal powers of two."""
    sizes: list[int] = []
    bit = 1 << (m.bit_length() - 1)
    rem = m
    while bit > 0:
        if rem & bit:
            sizes.append(bit)
            rem -= bit
        bit >>= 1
    return tuple(sizes)


def _normalized_sylvester_hadamard(size: int) -> np.ndarray:
    """Build exact normalized Sylvester Walsh-Hadamard matrix ``H_size`` (``size = 2^k``)."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < size:
        top = np.concatenate((h, h), axis=1)
        bot = np.concatenate((h, -h), axis=1)
        h = np.concatenate((top, bot), axis=0)
    return h / math.sqrt(float(size))


def _rademacher_signs(length: int, seed_u32: int, stream_id: int) -> np.ndarray:
    """Generate deterministic ``{-1.0, +1.0}`` Rademacher signs from a 32-bit seed."""
    n_bytes = (length + 7) // 8
    buf = bytearray()
    counter = 0
    while len(buf) < n_bytes:
        msg = f"hivemind.ofc_hadamard.rademacher:{seed_u32}:{stream_id}:{counter}".encode("ascii")
        buf.extend(hashlib.sha256(msg).digest())
        counter += 1
    bits = np.unpackbits(np.frombuffer(bytes(buf[:n_bytes]), dtype=np.uint8))[:length]
    return np.where(bits == 1, 1.0, -1.0).astype(np.float64)


def _build_complement_hadamard_operator(
    m: int,
    seed_u32: int,
) -> tuple[np.ndarray, tuple[int, ...], bool]:
    """Build exact orthogonal ``m x m`` Walsh-Hadamard + cross-block Givens mixer operator."""
    dyadic_sizes = _dyadic_decomposition(m)
    signs_1 = _rademacher_signs(m, seed_u32, stream_id=0)

    q_perp = np.zeros((m, m), dtype=np.float64)
    hadamard_cache: dict[int, np.ndarray] = {}
    offset = 0
    for blk_size in dyadic_sizes:
        h_blk = _normalized_sylvester_hadamard(blk_size)
        hadamard_cache[blk_size] = h_blk
        q_perp[offset : offset + blk_size, offset : offset + blk_size] = (
            h_blk * signs_1[offset : offset + blk_size][None, :]
        )
        offset += blk_size

    if len(dyadic_sizes) == 1:
        return q_perp, dyadic_sizes, False

    # Non-power-of-two complement dimension: apply energy-equilibrating orthogonal cross-block
    # Givens/butterfly rotations pairing every tail index t in [n0, m) with a unique partner
    # i = t - n0 in the largest dyadic block [0, n0) (since m - n0 < n0 holds for all m), then
    # apply a second Rademacher-signed dyadic Walsh-Hadamard pass to spread energy uniformly.
    n0 = dyadic_sizes[0]
    m_tail = m - n0
    tail_block_sizes = np.empty(m_tail, dtype=np.float64)
    pos = 0
    for blk_size in dyadic_sizes[1:]:
        tail_block_sizes[pos : pos + blk_size] = float(blk_size)
        pos += blk_size

    n0_f = float(n0)
    cos_vals = np.sqrt(tail_block_sizes / (n0_f + tail_block_sizes))
    sin_vals = np.sqrt(n0_f / (n0_f + tail_block_sizes))

    top_rows = q_perp[:m_tail].copy()
    tail_rows = q_perp[n0:].copy()
    q_perp[:m_tail] = cos_vals[:, None] * top_rows - sin_vals[:, None] * tail_rows
    q_perp[n0:] = sin_vals[:, None] * top_rows + cos_vals[:, None] * tail_rows

    signs_2 = _rademacher_signs(m, seed_u32, stream_id=1)
    offset = 0
    for blk_size in dyadic_sizes:
        h_blk = hadamard_cache[blk_size]
        blk_slice = q_perp[offset : offset + blk_size]
        blk_signs = signs_2[offset : offset + blk_size]
        q_perp[offset : offset + blk_size] = h_blk @ (blk_signs[:, None] * blk_slice)
        offset += blk_size

    return q_perp, dyadic_sizes, True


def build_ofc_partitioned_hadamard_operator(
    dim: int,
    protected_indices: Sequence[int],
    *,
    seed: int = DEFAULT_RADEMACHER_SEED,
) -> np.ndarray:
    """Construct exact OFC-partitioned orthogonal Walsh-Hadamard operator ``Q_part``.

    Keeps an exact identity block ``I_{|S|}`` on ``protected_indices`` ``S`` (zero cross-talk
    with complement ``S_perp``) while applying a Rademacher-signed dyadic Walsh-Hadamard
    operator (plus orthogonal cross-block Givens/butterfly mixer when ``m = dim - |S|`` is
    not a power of two) on ``S_perp``.
    """
    dim_i = _require_int(dim, "dim", min_value=1)
    seed_u32 = _require_int(seed, "seed", min_value=0, max_value=MAX_SEED_U32)
    prot_idx, comp_idx = _validate_protected_indices(dim_i, protected_indices)

    q_part = np.zeros((dim_i, dim_i), dtype=np.float64)
    for s_idx in prot_idx:
        q_part[s_idx, s_idx] = 1.0

    m = len(comp_idx)
    if m > 0:
        q_perp, _, _ = _build_complement_hadamard_operator(m, seed_u32)
        comp_arr = np.asarray(comp_idx, dtype=np.int64)
        q_part[np.ix_(comp_arr, comp_arr)] = q_perp

    return q_part


def apply_ofc_partitioned_rotation(
    weight: np.ndarray,
    protected_indices: Sequence[int],
    *,
    seed: int = DEFAULT_RADEMACHER_SEED,
    inverse: bool = False,
) -> np.ndarray:
    """Apply forward (``W @ Q_part^T``) or inverse (``W @ Q_part``) OFC-partitioned rotation.

    Protected slices ``S`` are copied bitwise intact, guaranteeing ``max_ofc_leak == 0.0``.
    """
    w = _validate_array(weight, "weight", allowed_ndims=(1, 2), require_finite=True)
    inv_flag = _require_bool(inverse, "inverse")
    seed_u32 = _require_int(seed, "seed", min_value=0, max_value=MAX_SEED_U32)
    dim = int(w.shape[-1])
    prot_idx, comp_idx = _validate_protected_indices(dim, protected_indices)

    out = np.array(w, copy=True)
    m = len(comp_idx)
    if m == 0:
        return out

    q_perp, _, _ = _build_complement_hadamard_operator(m, seed_u32)
    op = q_perp if inv_flag else q_perp.T
    comp_arr = np.asarray(comp_idx, dtype=np.int64)
    if w.ndim == 2:
        out[:, comp_arr] = w[:, comp_arr] @ op
        if prot_idx:
            prot_arr = np.asarray(prot_idx, dtype=np.int64)
            out[:, prot_arr] = w[:, prot_arr]
    else:
        out[comp_arr] = w[comp_arr] @ op
        if prot_idx:
            prot_arr = np.asarray(prot_idx, dtype=np.int64)
            out[prot_arr] = w[prot_arr]
    return out


def compute_weight_incoherence(
    weight: np.ndarray,
    protected_indices: Sequence[int] = (),
    *,
    eps: float = 1e-12,
) -> float:
    """Compute complement incoherence ``mu(W_{S_perp}) = sqrt(m) * max|W_{S_perp}| / max(||W_{S_perp}||_F, eps)``."""
    w = _validate_array(weight, "weight", allowed_ndims=(1, 2), require_finite=True)
    eps_f = _require_finite_float(eps, "eps", min_value=0.0, strict_min=True)
    dim = int(w.shape[-1])
    _, comp_idx = _validate_protected_indices(dim, protected_indices)
    m = len(comp_idx)
    if m == 0:
        return 0.0
    comp_arr = np.asarray(comp_idx, dtype=np.int64)
    w_perp = w[:, comp_arr] if w.ndim == 2 else w[comp_arr]
    max_abs = float(np.max(np.abs(w_perp)))
    fro_norm = float(np.linalg.norm(w_perp))
    return math.sqrt(float(m)) * max_abs / max(fro_norm, eps_f)


# ---------------------------------------------------------------------------
# 4. Canonical 16-Level Dettmers NF4 Block64 & Curvature-Rotated D4 Recovery
# ---------------------------------------------------------------------------


def quantize_dequantize_nf4_blockwise(
    weight: np.ndarray,
    *,
    block_size: int = DEFAULT_NF4_BLOCK_SIZE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Quantize and dequantize arbitrary-shape weights using 16-level Dettmers NF4 blockwise quantization."""
    w = _validate_array(weight, "weight", allowed_ndims=(1, 2), require_finite=True)
    blk = _require_int(block_size, "block_size", min_value=1)
    orig_shape = tuple(int(d) for d in w.shape)

    flat = w.reshape(-1)
    n_params = int(flat.size)
    num_blocks = (n_params + blk - 1) // blk
    pad = num_blocks * blk - n_params
    flat_padded = np.pad(flat, (0, pad), mode="constant", constant_values=0.0) if pad > 0 else flat
    blocks = flat_padded.reshape(num_blocks, blk)

    absmax_raw = np.max(np.abs(blocks), axis=1)
    scales_fp16 = _cast_fp16_roundtrip(absmax_raw)
    nonzero_mask = scales_fp16 > 0.0
    safe_scales = np.where(nonzero_mask, scales_fp16, 1.0)
    normed = np.clip(blocks / safe_scales[:, None], -1.0, 1.0)

    q_idx = np.searchsorted(_NF4_MIDPOINTS, normed, side="left")
    q_idx = np.where(nonzero_mask[:, None], q_idx, 7)
    deq_blocks = _NF4_CODEBOOK[q_idx] * scales_fp16[:, None]
    deq = deq_blocks.reshape(-1)[:n_params].reshape(orig_shape)

    flat_idx = q_idx.reshape(-1)[:n_params].astype(np.uint8)
    if n_params % 2 == 1:
        flat_idx = np.concatenate((flat_idx, np.zeros(1, dtype=np.uint8)))
    packed_bytes = ((flat_idx[0::2] << 4) | flat_idx[1::2]).tobytes()

    nibble_bits = 4 * n_params
    scale_bits = 16 * num_blocks
    total_bits = nibble_bits + scale_bits
    diff = w - deq
    fro_err = float(np.linalg.norm(diff))
    w_norm = float(np.linalg.norm(w))
    stats: dict[str, Any] = {
        "shape": list(orig_shape),
        "num_params": n_params,
        "block_size": blk,
        "num_blocks": num_blocks,
        "nibble_bits": nibble_bits,
        "scale_bits": scale_bits,
        "total_bits": total_bits,
        "bits_per_param": float(total_bits) / float(n_params),
        "storage_ratio_vs_fp16": float(total_bits) / float(16 * n_params),
        "packed_nibbles_sha256": hashlib.sha256(packed_bytes).hexdigest(),
        "frobenius_error": fro_err,
        "relative_error": fro_err / max(w_norm, 1e-12),
    }
    return deq, stats


def _compute_d4_weighted_svd_fp16_residual(
    residual_orig_perp: np.ndarray,
    h_sqrt_perp: np.ndarray,
    h_inv_sqrt_perp: np.ndarray,
    rank: int,
) -> tuple[np.ndarray, int]:
    """Compute globally optimal Eckart-Young D4 right-weighted thin SVD residual in FP16 factors."""
    m_weighted = residual_orig_perp * h_sqrt_perp[None, :]
    u_svd, s_svd, vt_svd = np.linalg.svd(m_weighted, full_matrices=False)
    r_eff = min(rank, int(s_svd.shape[0]))

    u_r = u_svd[:, :r_eff]
    s_r = s_svd[:r_eff]
    vt_unweighted = vt_svd[:r_eff, :] * h_inv_sqrt_perp[None, :]

    d_out = residual_orig_perp.shape[0]
    m_comp = residual_orig_perp.shape[1]
    u_fac = np.zeros((d_out, r_eff), dtype=np.float64)
    v_fac = np.zeros((m_comp, r_eff), dtype=np.float64)
    for k in range(r_eff):
        sigma = float(s_r[k])
        if sigma <= 0.0:
            continue
        u_max = max(float(np.max(np.abs(u_r[:, k]))), 1e-12)
        v_max = max(float(np.max(np.abs(vt_unweighted[k, :]))), 1e-12)
        alpha = math.sqrt(sigma * v_max / u_max)
        u_fac[:, k] = alpha * u_r[:, k]
        v_fac[:, k] = (sigma / alpha) * vt_unweighted[k, :]

    u_fp16 = _cast_fp16_roundtrip(u_fac)
    v_fp16 = _cast_fp16_roundtrip(v_fac)
    delta_perp = u_fp16 @ v_fp16.T
    return delta_perp, r_eff


def recover_weight_ofc_hadamard_d4_nf4(
    weight_fp32: np.ndarray,
    diag_hessian: np.ndarray,
    protected_indices: Sequence[int],
    *,
    rank: int = DEFAULT_D4_SVD_RANK,
    block_size: int = DEFAULT_NF4_BLOCK_SIZE,
    seed: int = DEFAULT_RADEMACHER_SEED,
    eps: float = DEFAULT_HESSIAN_EPS,
    max_avg_bpp: float = DEFAULT_MAX_AVG_BPP,
    enforce_budget: bool = True,
) -> tuple[np.ndarray, np.ndarray, IncoherenceRecoveryMetrics]:
    """Perform OFC-partitioned Walsh-Hadamard + D4 diagonal-Hessian NF4 weight recovery.

    Returns ``(recovered_weight, rotated_diag_hessian, metrics)`` where:
    - Protected columns ``S`` are untouched by rotation and SVD residuals (``max_ofc_leak == 0.0``)
      and restored to exact FP16 precision.
    - Complement columns ``S_perp`` are preconditioned into the orthogonal Walsh-Hadamard frame,
      quantized with canonical 16-level NF4 block64, and compensated via the globally optimal
      Eckart-Young D4 right-weighted thin SVD residual of
      ``M = (W_rot[:, S_perp] - W_q[:, S_perp]) @ Q_perp @ diag(h_{S_perp}^{1/2})``.
    """
    w = _validate_array(weight_fp32, "weight_fp32", allowed_ndims=(2,), require_finite=True)
    d_out, d_in = int(w.shape[0]), int(w.shape[1])
    h_raw = _validate_array(diag_hessian, "diag_hessian", allowed_ndims=(1,), require_finite=True)
    if int(h_raw.shape[0]) != d_in:
        raise ValueError(f"diag_hessian length {h_raw.shape[0]} must match weight columns {d_in}")
    if bool(np.any(h_raw < 0.0)):
        raise ValueError("diag_hessian entries must be non-negative")

    rank_i = _require_int(rank, "rank", min_value=1)
    blk_i = _require_int(block_size, "block_size", min_value=1)
    seed_u32 = _require_int(seed, "seed", min_value=0, max_value=MAX_SEED_U32)
    eps_f = _require_finite_float(eps, "eps", min_value=0.0, strict_min=True)
    max_bpp_f = _require_finite_float(max_avg_bpp, "max_avg_bpp", min_value=0.0, strict_min=True)
    enforce_flag = _require_bool(enforce_budget, "enforce_budget")

    prot_idx, comp_idx = _validate_protected_indices(d_in, protected_indices)
    m_comp = len(comp_idx)
    if m_comp == 0:
        raise ValueError("complement dimension m = dim - |S| must be >= 1 for Hadamard D4 NF4 recovery")

    prot_arr = np.asarray(prot_idx, dtype=np.int64)
    comp_arr = np.asarray(comp_idx, dtype=np.int64)

    # (a) OFC-partitioned Walsh-Hadamard incoherence rotation & trace-preserving curvature transport
    q_perp, dyadic_sizes, used_mixer = _build_complement_hadamard_operator(m_comp, seed_u32)
    q_part = np.zeros((d_in, d_in), dtype=np.float64)
    if prot_idx:
        q_part[prot_arr, prot_arr] = 1.0
    q_part[np.ix_(comp_arr, comp_arr)] = q_perp

    ortho_err = float(np.linalg.norm(q_part.T @ q_part - np.eye(d_in, dtype=np.float64), ord="fro"))

    w_rot = np.array(w, copy=True)
    w_rot[:, comp_arr] = w[:, comp_arr] @ q_perp.T
    if prot_idx:
        w_rot[:, prot_arr] = w[:, prot_arr]

    h_rot = (q_part * q_part) @ h_raw
    if prot_idx:
        h_rot[prot_arr] = h_raw[prot_arr]
    h_trace_orig = float(np.sum(h_raw))
    h_trace_rot = float(np.sum(h_rot))
    h_trace_rel_err = abs(h_trace_rot - h_trace_orig) / max(h_trace_orig, eps_f)

    mu_before = compute_weight_incoherence(w, prot_idx)
    mu_after = compute_weight_incoherence(w_rot, prot_idx)
    mu_reduction = mu_before / max(mu_after, 1e-12)

    # (b) Quantize S_perp with NF4 block64 in rotated frame; restore S to exact FP16 precision
    w_q_perp_rot, _ = quantize_dequantize_nf4_blockwise(w_rot[:, comp_arr], block_size=blk_i)
    w_fp16_prot = _cast_fp16_roundtrip(w[:, prot_arr]) if prot_idx else np.empty((d_out, 0), dtype=np.float64)

    # (c) Globally optimal Eckart-Young D4 diagonal-Hessian right-weighted thin SVD strictly on S_perp
    h_eff = np.maximum(h_raw, eps_f)
    h_sqrt = np.sqrt(h_eff)
    h_inv_sqrt = 1.0 / h_sqrt

    r_orig_perp = (w_rot[:, comp_arr] - w_q_perp_rot) @ q_perp
    delta_perp, r_eff = _compute_d4_weighted_svd_fp16_residual(
        r_orig_perp,
        h_sqrt[comp_arr],
        h_inv_sqrt[comp_arr],
        rank_i,
    )

    w_rec = np.empty_like(w)
    w_rec[:, comp_arr] = (w_q_perp_rot @ q_perp) + delta_perp
    if prot_idx:
        w_rec[:, prot_arr] = w_fp16_prot

    # Certify exact zero OFC leakage across rotation, residual injection, and FP16 restoration
    if prot_idx:
        rot_leak = float(np.max(np.abs(w_rot[:, prot_arr] - w[:, prot_arr])))
        rec_ofc_leak = float(np.max(np.abs(w_rec[:, prot_arr] - w_fp16_prot)))
        max_ofc_leak = max(rot_leak, rec_ofc_leak)
    else:
        max_ofc_leak = 0.0

    # Baselines: (1) Naive NF4 block64 and (2) Unrotated D4 NF4 (+ same OFC FP16)
    w_naive, _ = quantize_dequantize_nf4_blockwise(w, block_size=blk_i)
    naive_err = float(np.sum(((w - w_naive) * h_sqrt[None, :]) ** 2))

    w_q_unrot_perp, _ = quantize_dequantize_nf4_blockwise(w[:, comp_arr], block_size=blk_i)
    delta_unrot_perp, _ = _compute_d4_weighted_svd_fp16_residual(
        w[:, comp_arr] - w_q_unrot_perp,
        h_sqrt[comp_arr],
        h_inv_sqrt[comp_arr],
        rank_i,
    )
    w_unrot_d4 = np.empty_like(w)
    w_unrot_d4[:, comp_arr] = w_q_unrot_perp + delta_unrot_perp
    if prot_idx:
        w_unrot_d4[:, prot_arr] = w_fp16_prot
    unrot_d4_err = float(np.sum(((w - w_unrot_d4) * h_sqrt[None, :]) ** 2))

    rec_err = float(np.sum(((w - w_rec) * h_sqrt[None, :]) ** 2))
    quant_loss_recovered_pct = (
        100.0 * (naive_err - rec_err) / naive_err if naive_err > 1e-15 else 0.0
    )

    # (d) Exact bit accounting: NF4 nibbles + FP16 block scales + OFC FP16 + rank-r FP16 SVD + 32-bit seed
    n_total = d_out * d_in
    n_comp = d_out * m_comp
    n_prot = d_out * len(prot_idx)
    num_blocks_comp = (n_comp + blk_i - 1) // blk_i
    nf4_nibble_bits = 4 * n_comp
    scale_bits = 16 * num_blocks_comp
    ofc_fp16_bits = 16 * n_prot
    svd_factor_bits = 16 * r_eff * (d_out + m_comp)
    seed_bits = 32
    total_bits = nf4_nibble_bits + scale_bits + ofc_fp16_bits + svd_factor_bits + seed_bits
    bits_per_param = float(total_bits) / float(n_total)
    storage_ratio_vs_fp16 = bits_per_param / 16.0
    bit_budget_ok = (bits_per_param <= max_bpp_f + 1e-12) and (
        storage_ratio_vs_fp16 <= MAX_STORAGE_RATIO_VS_FP16 + 1e-12
    )

    metrics = IncoherenceRecoveryMetrics(
        shape=(d_out, d_in),
        protected_count=len(prot_idx),
        complement_dim=m_comp,
        effective_rank=r_eff,
        block_size=blk_i,
        seed_u32=seed_u32,
        dyadic_block_sizes=dyadic_sizes,
        used_cross_block_mixer=used_mixer,
        orthogonality_error_fro=ortho_err,
        max_ofc_leak=max_ofc_leak,
        hessian_trace_original=h_trace_orig,
        hessian_trace_rotated=h_trace_rot,
        hessian_trace_rel_err=h_trace_rel_err,
        incoherence_mu_before=mu_before,
        incoherence_mu=mu_after,
        incoherence_reduction_ratio=mu_reduction,
        naive_nf4_hessian_error=naive_err,
        unrotated_d4_nf4_hessian_error=unrot_d4_err,
        recovered_hessian_error=rec_err,
        quant_loss_recovered_pct=quant_loss_recovered_pct,
        beats_naive_nf4=rec_err < naive_err,
        beats_unrotated_d4_nf4=rec_err < unrot_d4_err,
        nf4_nibble_bits=nf4_nibble_bits,
        scale_bits=scale_bits,
        ofc_fp16_bits=ofc_fp16_bits,
        svd_factor_bits=svd_factor_bits,
        seed_bits=seed_bits,
        total_bits=total_bits,
        bits_per_param=bits_per_param,
        storage_ratio_vs_fp16=storage_ratio_vs_fp16,
        max_avg_bpp=max_bpp_f,
        bit_budget_ok=bit_budget_ok,
    )

    if enforce_flag and not bit_budget_ok:
        raise ValueError(
            f"bit budget exceeded: bits_per_param={bits_per_param:.4f} "
            f"(ratio={storage_ratio_vs_fp16:.4f}x FP16) exceeds ceiling "
            f"max_avg_bpp={max_bpp_f:.4f} / {MAX_STORAGE_RATIO_VS_FP16:.2f}x FP16"
        )

    return w_rec, h_rot, metrics


# ---------------------------------------------------------------------------
# 5. Maurer-Pontil Empirical-Bernstein Concentration Vault Stopping Gate
# ---------------------------------------------------------------------------


def _empirical_bernstein_components(
    deltas: Sequence[float] | np.ndarray,
    *,
    alpha: float = DEFAULT_BERNSTEIN_ALPHA,
    range_bound: float | None = None,
) -> tuple[float, float, float, float, int]:
    """Validate sample deltas and compute ``(mean, sample_var, range_r, ucb, n)``."""
    arr = _validate_array(deltas, "deltas", allowed_ndims=(1,), require_finite=True)
    n = int(arr.shape[0])
    if n < 2:
        raise ValueError(f"Empirical-Bernstein bound requires n >= 2 samples, got n={n}")
    alpha_f = _require_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)

    mean_val = float(np.mean(arr))
    sample_var = max(0.0, float(np.var(arr, ddof=1)))
    observed_span = float(np.max(arr) - np.min(arr))
    if range_bound is None:
        r_val = observed_span
    else:
        r_val = _require_finite_float(range_bound, "range_bound", min_value=0.0)
        if r_val + 1e-12 < observed_span:
            raise ValueError(f"range_bound={r_val} cannot be smaller than observed data span {observed_span}")

    log_term = math.log(2.0 / alpha_f)
    variance_term = math.sqrt(2.0 * sample_var * log_term / float(n))
    range_term = (7.0 * r_val * log_term) / (3.0 * float(n - 1))
    ucb = mean_val + variance_term + range_term
    return mean_val, sample_var, r_val, ucb, n


def compute_empirical_bernstein_ucb(
    deltas: Sequence[float] | np.ndarray,
    *,
    alpha: float = DEFAULT_BERNSTEIN_ALPHA,
    range_bound: float | None = None,
) -> float:
    """Compute Maurer-Pontil finite-sample Empirical-Bernstein upper confidence bound.

    Formula::

        UCB = mean(deltas)
            + sqrt(2 * V_n * ln(2 / alpha) / n)
            + 7 * R * ln(2 / alpha) / (3 * (n - 1))

    where ``V_n`` is the unbiased sample variance (``ddof=1``) and ``R`` is the
    bounded-support range (defaulting to the observed sample span).
    """
    _, _, _, ucb, _ = _empirical_bernstein_components(deltas, alpha=alpha, range_bound=range_bound)
    return ucb


def _resolve_d0_domain_key(domain_keys: Sequence[str], explicit_key: str | None) -> str:
    if explicit_key is not None:
        if explicit_key not in domain_keys:
            raise ValueError(f"d0_domain_key {explicit_key!r} not found in domain_chunk_deltas")
        return explicit_key
    for key in domain_keys:
        lower = key.lower()
        if lower.startswith(("d0", "e0", "general")):
            return key
    return domain_keys[0]


def evaluate_empirical_bernstein_stopping_gate(
    domain_chunk_deltas: Mapping[str, Sequence[float] | np.ndarray],
    *,
    d0_base_nll: float,
    ece_delta_pct: float,
    quant_loss_recovered_pct: float,
    avg_bpp: float,
    max_avg_bpp: float = DEFAULT_MAX_AVG_BPP,
    d0_rel_guard: float = DEFAULT_D0_REL_GUARD,
    alpha: float = DEFAULT_BERNSTEIN_ALPHA,
    range_bound: float | None = None,
    d0_domain_key: str | None = None,
) -> EmpiricalBernsteinCertificate:
    """Evaluate Bonferroni-controlled Maurer-Pontil Empirical-Bernstein stopping gate.

    Applies per-domain significance ``alpha / K`` across ``K`` domains so that simultaneously
    with probability ``>= 1 - alpha`` both the D0 anchor relative drift and the macro average
    delta are upper-bounded by their Empirical-Bernstein UCBs.

    Certifies ``CERTIFIED_PROMOTE`` (``burn_virgin_vault=True``) strictly when:
    - ``bernstein_ucb < 0.0``
    - ``d0_relative_ucb <= d0_rel_guard`` (default ``+1.0%``)
    - every domain point mean delta ``<= 0.0``
    - ``ece_delta_pct <= 0.0``
    - ``avg_bpp <= max_avg_bpp`` and ``avg_bpp / 16.0 <= 0.30``

    Otherwise halts before burning the single-shot virgin vault (``burn_virgin_vault=False``,
    ``anse_energy=1e6``) with ``HONEST_FAIL_GUARD_BREACH`` on deterministic/point guard
    failures or ``ABSTAIN_HIGH_VARIANCE`` when small-probe variance pushes UCBs past the
    certification thresholds despite passing raw selection point estimates.
    """
    if not isinstance(domain_chunk_deltas, Mapping) or len(domain_chunk_deltas) == 0:
        raise ValueError("domain_chunk_deltas must be a non-empty mapping of domain -> chunk deltas")

    d0_base_f = _require_finite_float(d0_base_nll, "d0_base_nll", min_value=0.0, strict_min=True)
    ece_f = _require_finite_float(ece_delta_pct, "ece_delta_pct")
    rec_pct_f = _require_finite_float(quant_loss_recovered_pct, "quant_loss_recovered_pct")
    avg_bpp_f = _require_finite_float(avg_bpp, "avg_bpp", min_value=0.0, strict_min=True)
    max_bpp_f = _require_finite_float(max_avg_bpp, "max_avg_bpp", min_value=0.0, strict_min=True)
    d0_guard_f = _require_finite_float(d0_rel_guard, "d0_rel_guard", min_value=0.0)
    alpha_f = _require_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)

    domain_keys: list[str] = []
    for key in domain_chunk_deltas:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"domain name must be a non-empty string, got {key!r}")
        domain_keys.append(key)

    resolved_d0 = _resolve_d0_domain_key(domain_keys, d0_domain_key)
    k_dom = len(domain_keys)
    bonf_alpha = alpha_f / float(k_dom)

    means_list: list[tuple[str, float]] = []
    ucbs_list: list[tuple[str, float]] = []
    vars_list: list[tuple[str, float]] = []
    counts_list: list[tuple[str, int]] = []

    for key in domain_keys:
        mean_k, var_k, _, ucb_k, n_k = _empirical_bernstein_components(
            domain_chunk_deltas[key],
            alpha=bonf_alpha,
            range_bound=range_bound,
        )
        means_list.append((key, mean_k))
        ucbs_list.append((key, ucb_k))
        vars_list.append((key, var_k))
        counts_list.append((key, n_k))

    means_map = dict(means_list)
    ucbs_map = dict(ucbs_list)

    nll_mean = float(sum(v for _, v in means_list) / float(k_dom))
    bernstein_ucb = float(sum(v for _, v in ucbs_list) / float(k_dom))
    ppl_delta_pct = (math.exp(nll_mean) - 1.0) * 100.0

    d0_point = means_map[resolved_d0]
    d0_ucb = ucbs_map[resolved_d0]
    d0_rel_point = d0_point / d0_base_f
    d0_rel_ucb = d0_ucb / d0_base_f

    domains_improved = sum(1 for _, m_val in means_list if m_val <= 0.0)
    all_domains_non_pos = domains_improved == k_dom
    bit_budget_ok = (avg_bpp_f <= max_bpp_f + 1e-12) and ((avg_bpp_f / 16.0) <= MAX_STORAGE_RATIO_VS_FP16 + 1e-12)

    hard_reasons: list[str] = []
    if d0_rel_point > d0_guard_f + 1e-12:
        hard_reasons.append("d0_point_guard_breach")
    if nll_mean >= 0.0:
        hard_reasons.append("aggregate_nll_non_improving")
    if ece_f > 0.0:
        hard_reasons.append("ece_regression")
    if not bit_budget_ok:
        hard_reasons.append("bit_budget_breach")

    variance_reasons: list[str] = []
    if d0_rel_ucb > d0_guard_f + 1e-12:
        variance_reasons.append("d0_bernstein_ucb_exceeds_guard")
    if bernstein_ucb >= 0.0:
        variance_reasons.append("aggregate_bernstein_ucb_non_negative")

    if hard_reasons:
        decision = DECISION_HONEST_FAIL_GUARD_BREACH
        burn_vault = False
        anse_energy = ANSE_MAXIMUM_PAIN
        reasons = tuple(hard_reasons + variance_reasons)
    elif variance_reasons:
        decision = DECISION_ABSTAIN_HIGH_VARIANCE
        burn_vault = False
        anse_energy = ANSE_MAXIMUM_PAIN
        reasons = tuple(variance_reasons)
    elif not all_domains_non_pos:
        decision = DECISION_HONEST_FAIL_GUARD_BREACH
        burn_vault = False
        anse_energy = ANSE_MAXIMUM_PAIN
        reasons = ("domain_point_regression",)
    else:
        decision = DECISION_CERTIFIED_PROMOTE
        burn_vault = True
        anse_energy = nll_mean
        reasons = ("certified_bonferroni_empirical_bernstein_promote",)

    return EmpiricalBernsteinCertificate(
        decision=decision,
        burn_virgin_vault=burn_vault,
        anse_energy=anse_energy,
        domain_count=k_dom,
        alpha=alpha_f,
        bonferroni_alpha=bonf_alpha,
        d0_domain_key=resolved_d0,
        d0_base_nll=d0_base_f,
        d0_point_delta=d0_point,
        d0_relative_point=d0_rel_point,
        d0_bernstein_ucb=d0_ucb,
        d0_relative_ucb=d0_rel_ucb,
        d0_rel_guard=d0_guard_f,
        nll_mean=nll_mean,
        bernstein_ucb=bernstein_ucb,
        ppl_delta_pct=ppl_delta_pct,
        ece_value=ece_f,
        quant_loss_recovered_pct=rec_pct_f,
        bits_per_param=avg_bpp_f,
        max_avg_bpp=max_bpp_f,
        domains_improved_count=domains_improved,
        all_domains_point_non_positive=all_domains_non_pos,
        domain_point_means=tuple(means_list),
        domain_bernstein_ucbs=tuple(ucbs_list),
        domain_sample_variances=tuple(vars_list),
        domain_chunk_counts=tuple(counts_list),
        reasons=reasons,
    )


# ---------------------------------------------------------------------------
# 6. Verified Atomic-Rollback Controller & Receipt Tamper Detection
# ---------------------------------------------------------------------------


def _has_non_finite_anomaly(
    weight: np.ndarray,
    diag_hessian: np.ndarray,
    domain_chunk_deltas: Mapping[str, Sequence[float] | np.ndarray],
    d0_base_nll: float,
    ece_delta_pct: float,
    quant_loss_recovered_pct_override: float | None,
) -> list[str]:
    """Detect non-finite anomalies in validated numeric payloads without raising."""
    anomalies: list[str] = []
    if not bool(np.all(np.isfinite(weight))):
        anomalies.append("non_finite_weight")
    if not bool(np.all(np.isfinite(diag_hessian))):
        anomalies.append("non_finite_diag_hessian")
    for key, seq in domain_chunk_deltas.items():
        arr = np.asarray(seq, dtype=np.float64)
        if not bool(np.all(np.isfinite(arr))):
            anomalies.append(f"non_finite_domain_deltas:{key}")
    if not math.isfinite(float(d0_base_nll)):
        anomalies.append("non_finite_d0_base_nll")
    if not math.isfinite(float(ece_delta_pct)):
        anomalies.append("non_finite_ece_delta_pct")
    if quant_loss_recovered_pct_override is not None and not math.isfinite(float(quant_loss_recovered_pct_override)):
        anomalies.append("non_finite_quant_loss_recovered_pct_override")
    return anomalies


class OFCHadamardNF4Controller:
    """Verified OFC-Hadamard D4 NF4 recovery controller with bit-exact atomic rollback."""

    def __init__(self, config: OFCHadamardNF4Config | None = None) -> None:
        if config is not None and not isinstance(config, OFCHadamardNF4Config):
            raise ValueError("config must be an OFCHadamardNF4Config instance")
        self.config: OFCHadamardNF4Config = config if config is not None else OFCHadamardNF4Config()

    def _build_signed_receipt(
        self,
        *,
        decision: str,
        burn_virgin_vault: bool,
        accepted: bool,
        rollback_triggered: bool,
        rollback_err: float,
        rollback_bit_exact: bool,
        anse_energy: float,
        pre_edit_weight_sha256: str,
        final_weight_sha256: str,
        recovery_metrics: IncoherenceRecoveryMetrics | None,
        bernstein_certificate: EmpiricalBernsteinCertificate | None,
        reasons: tuple[str, ...],
    ) -> HadamardNF4ControlReceipt:
        body: dict[str, Any] = {
            "schema": CONTROLLER_SCHEMA,
            "object_type": CONTROL_RECEIPT_OBJECT,
            "charter_cost_policy": CHARTER_COST_POLICY,
            "decision": decision,
            "burn_virgin_vault": burn_virgin_vault,
            "accepted": accepted,
            "rollback_triggered": rollback_triggered,
            "rollback_err": rollback_err,
            "rollback_bit_exact": rollback_bit_exact,
            "anse_energy": anse_energy,
            "pre_edit_weight_sha256": pre_edit_weight_sha256,
            "final_weight_sha256": final_weight_sha256,
            "config": self.config.to_dict(),
            "recovery_metrics": None if recovery_metrics is None else recovery_metrics.to_dict(),
            "bernstein_certificate": (
                None if bernstein_certificate is None else bernstein_certificate.to_dict()
            ),
            "reasons": list(reasons),
        }
        digest = compute_canonical_sha256(body)
        return HadamardNF4ControlReceipt(
            schema=CONTROLLER_SCHEMA,
            object_type=CONTROL_RECEIPT_OBJECT,
            charter_cost_policy=CHARTER_COST_POLICY,
            decision=decision,
            burn_virgin_vault=burn_virgin_vault,
            accepted=accepted,
            rollback_triggered=rollback_triggered,
            rollback_err=rollback_err,
            rollback_bit_exact=rollback_bit_exact,
            anse_energy=anse_energy,
            pre_edit_weight_sha256=pre_edit_weight_sha256,
            final_weight_sha256=final_weight_sha256,
            config=self.config,
            recovery_metrics=recovery_metrics,
            bernstein_certificate=bernstein_certificate,
            reasons=reasons,
            receipt_sha256=digest,
        )

    def execute_verified_recovery(
        self,
        weight_fp32: np.ndarray,
        diag_hessian: np.ndarray,
        protected_indices: Sequence[int],
        domain_chunk_deltas: Mapping[str, Sequence[float] | np.ndarray],
        *,
        d0_base_nll: float,
        ece_delta_pct: float,
        quant_loss_recovered_pct_override: float | None = None,
        range_bound: float | None = None,
        d0_domain_key: str | None = None,
    ) -> tuple[np.ndarray, HadamardNF4ControlReceipt]:
        """Journal a bit-exact pre-edit snapshot, run OFC-Hadamard D4 NF4 recovery + stopping gate,
        and atomically roll back on any guard rejection, bit-budget breach, or non-finite anomaly.
        """
        raw_weight = np.asarray(weight_fp32)
        if raw_weight.ndim != 2 or raw_weight.size == 0 or not np.issubdtype(raw_weight.dtype, np.floating):
            raise ValueError("weight_fp32 must be a non-empty 2D floating-point array")
        d_in = int(raw_weight.shape[1])

        raw_hess = np.asarray(diag_hessian, dtype=np.float64)
        if raw_hess.ndim != 1 or int(raw_hess.shape[0]) != d_in:
            raise ValueError(f"diag_hessian must be 1D with length {d_in}")

        prot_idx, comp_idx = _validate_protected_indices(d_in, protected_indices)
        if len(comp_idx) == 0:
            raise ValueError("complement dimension m = dim - |S| must be >= 1")

        if not isinstance(domain_chunk_deltas, Mapping) or len(domain_chunk_deltas) == 0:
            raise ValueError("domain_chunk_deltas must be a non-empty mapping")
        for key, seq in domain_chunk_deltas.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("domain names must be non-empty strings")
            arr = np.asarray(seq, dtype=np.float64)
            if arr.ndim != 1 or arr.shape[0] < 2:
                raise ValueError(f"domain {key!r} must provide 1D sequence with >= 2 chunks")

        # Journal bit-exact pre-edit weight snapshot before any numerical mutation.
        snapshot = np.array(raw_weight, copy=True)
        pre_edit_sha = _array_bytes_sha256(snapshot)

        # Fail-closed atomic rollback on any non-finite numerical anomaly.
        anomalies = _has_non_finite_anomaly(
            snapshot,
            raw_hess,
            domain_chunk_deltas,
            d0_base_nll,
            ece_delta_pct,
            quant_loss_recovered_pct_override,
        )
        if anomalies:
            restored = np.array(snapshot, copy=True)
            bit_exact = bool(
                restored.tobytes() == snapshot.tobytes()
                and np.array_equal(restored, snapshot, equal_nan=True)
            )
            final_sha = _array_bytes_sha256(restored)
            receipt = self._build_signed_receipt(
                decision=DECISION_REJECT_NON_FINITE,
                burn_virgin_vault=False,
                accepted=False,
                rollback_triggered=True,
                rollback_err=0.0,
                rollback_bit_exact=bit_exact,
                anse_energy=ANSE_MAXIMUM_PAIN,
                pre_edit_weight_sha256=pre_edit_sha,
                final_weight_sha256=final_sha,
                recovery_metrics=None,
                bernstein_certificate=None,
                reasons=tuple(anomalies),
            )
            return restored, receipt

        if bool(np.any(raw_hess < 0.0)):
            raise ValueError("diag_hessian entries must be non-negative")

        cfg = self.config
        w_candidate_64, _, rec_metrics = recover_weight_ofc_hadamard_d4_nf4(
            snapshot,
            raw_hess,
            prot_idx,
            rank=cfg.rank,
            block_size=cfg.block_size,
            seed=cfg.seed,
            eps=cfg.eps,
            max_avg_bpp=cfg.max_avg_bpp,
            enforce_budget=False,
        )

        rec_pct = (
            float(quant_loss_recovered_pct_override)
            if quant_loss_recovered_pct_override is not None
            else rec_metrics.quant_loss_recovered_pct
        )
        cert = evaluate_empirical_bernstein_stopping_gate(
            domain_chunk_deltas,
            d0_base_nll=d0_base_nll,
            ece_delta_pct=ece_delta_pct,
            quant_loss_recovered_pct=rec_pct,
            avg_bpp=rec_metrics.bits_per_param,
            max_avg_bpp=cfg.max_avg_bpp,
            d0_rel_guard=cfg.d0_rel_guard,
            alpha=cfg.alpha,
            range_bound=range_bound,
            d0_domain_key=d0_domain_key,
        )

        can_promote = (
            rec_metrics.bit_budget_ok
            and rec_metrics.max_ofc_leak == 0.0
            and cert.decision == DECISION_CERTIFIED_PROMOTE
            and cert.burn_virgin_vault
            and bool(np.all(np.isfinite(w_candidate_64)))
        )

        if can_promote:
            final_weight = np.array(w_candidate_64, dtype=snapshot.dtype, copy=True)
            final_sha = _array_bytes_sha256(final_weight)
            receipt = self._build_signed_receipt(
                decision=DECISION_CERTIFIED_PROMOTE,
                burn_virgin_vault=True,
                accepted=True,
                rollback_triggered=False,
                rollback_err=0.0,
                rollback_bit_exact=True,
                anse_energy=cert.anse_energy,
                pre_edit_weight_sha256=pre_edit_sha,
                final_weight_sha256=final_sha,
                recovery_metrics=rec_metrics,
                bernstein_certificate=cert,
                reasons=cert.reasons,
            )
            return final_weight, receipt

        # Atomic bit-exact rollback to pre-edit snapshot.
        restored = np.array(snapshot, copy=True)
        rollback_err = float(np.max(np.abs(restored.astype(np.float64) - snapshot.astype(np.float64))))
        rollback_bit_exact = bool(
            restored.tobytes() == snapshot.tobytes()
            and np.array_equal(restored, snapshot)
            and rollback_err == 0.0
        )
        final_sha = _array_bytes_sha256(restored)
        receipt = self._build_signed_receipt(
            decision=cert.decision,
            burn_virgin_vault=False,
            accepted=False,
            rollback_triggered=True,
            rollback_err=rollback_err,
            rollback_bit_exact=rollback_bit_exact,
            anse_energy=ANSE_MAXIMUM_PAIN,
            pre_edit_weight_sha256=pre_edit_sha,
            final_weight_sha256=final_sha,
            recovery_metrics=rec_metrics,
            bernstein_certificate=cert,
            reasons=cert.reasons,
        )
        return restored, receipt


def verify_control_receipt(receipt: HadamardNF4ControlReceipt | Mapping[str, Any]) -> bool:
    """Verify canonical SHA-256 integrity and internal decision invariants of a control receipt."""
    if isinstance(receipt, HadamardNF4ControlReceipt):
        payload = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        payload = dict(receipt)
    else:
        return False

    if payload.get("schema") != CONTROLLER_SCHEMA:
        return False
    if payload.get("object_type") != CONTROL_RECEIPT_OBJECT:
        return False
    if payload.get("charter_cost_policy") != CHARTER_COST_POLICY:
        return False

    claimed_sha = payload.get("receipt_sha256")
    if not _is_sha256_hex(claimed_sha):
        return False
    if not _is_sha256_hex(payload.get("pre_edit_weight_sha256")):
        return False
    if not _is_sha256_hex(payload.get("final_weight_sha256")):
        return False

    try:
        expected_sha = compute_canonical_sha256(payload, exclude_keys=("receipt_sha256",))
    except (TypeError, ValueError):
        return False
    if claimed_sha != expected_sha:
        return False

    decision = payload.get("decision")
    if decision not in VALID_DECISIONS:
        return False

    burn_vault = payload.get("burn_virgin_vault")
    accepted = payload.get("accepted")
    rollback_triggered = payload.get("rollback_triggered")
    rollback_bit_exact = payload.get("rollback_bit_exact")
    rollback_err = payload.get("rollback_err")
    anse_energy = payload.get("anse_energy")
    if not (
        isinstance(burn_vault, bool)
        and isinstance(accepted, bool)
        and isinstance(rollback_triggered, bool)
        and isinstance(rollback_bit_exact, bool)
        and isinstance(rollback_err, (int, float))
        and not isinstance(rollback_err, bool)
        and isinstance(anse_energy, (int, float))
        and not isinstance(anse_energy, bool)
    ):
        return False

    if decision == DECISION_CERTIFIED_PROMOTE:
        if not (burn_vault and accepted and not rollback_triggered and rollback_err == 0.0 and anse_energy < 0.0):
            return False
        cert = payload.get("bernstein_certificate")
        rec = payload.get("recovery_metrics")
        if not isinstance(cert, Mapping) or not isinstance(rec, Mapping):
            return False
        if not (
            cert.get("decision") == DECISION_CERTIFIED_PROMOTE
            and cert.get("burn_virgin_vault") is True
            and cert.get("all_domains_point_non_positive") is True
            and float(cert.get("bernstein_ucb", 1.0)) < 0.0
            and float(cert.get("d0_relative_ucb", 1.0)) <= float(cert.get("d0_rel_guard", 0.0)) + 1e-12
            and float(cert.get("ece_value", 1.0)) <= 0.0
            and float(cert.get("bits_per_param", 99.0)) <= float(cert.get("max_avg_bpp", 0.0)) + 1e-12
            and rec.get("bit_budget_ok") is True
            and float(rec.get("max_ofc_leak", 1.0)) == 0.0
        ):
            return False
    else:
        if not (
            not burn_vault
            and not accepted
            and rollback_triggered
            and rollback_bit_exact
            and rollback_err == 0.0
            and anse_energy == ANSE_MAXIMUM_PAIN
            and payload.get("pre_edit_weight_sha256") == payload.get("final_weight_sha256")
        ):
            return False

    return True
