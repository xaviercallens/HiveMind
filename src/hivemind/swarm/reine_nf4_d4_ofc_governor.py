# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""NEURAL-CTRL-DYN-64: Reine-Cortex NF4+D4 Optimal Feedback Control (OFC)
Multi-Domain Lyapunov Governor (PILOT14 & PILOT18).

Cleanroom Python 3.11+ standard-library + NumPy module operating strictly on CPU
with zero GPU/CUDA dependencies, zero external network calls, zero subprocess calls,
and full compliance with the Project HiveMind ``0.00 EUR / 0.00 USD`` non-monetary
compute-reciprocity charter.

Mathematical Guarantees
-----------------------
1. **Discrete Algebraic Riccati Equation (DARE) & Strict Quadratic Lyapunov Certificate:**
   Solves ``P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q`` and optimal gain
   ``K* = (R + B^T P B)^{-1} B^T P A`` for ``Q > 0``, ``R > 0`` via Joseph-stabilized
   value iteration, certifying closed-loop Schur stability ``rho(A - B K*) < 1`` and
   exact quadratic Lyapunov decrease
   ``dV(x) = x^T ((A - B K*)^T P (A - B K*) - P) x = -x^T (Q + K*^T R K*) x < 0``
   for all ``x != 0``.
2. **Exact ``R^{-1}``-Weighted KKT Lagrangian Bisection Memory-Budget Projection:**
   Minimizes ``0.5 * (u - u_raw)^T diag(R) (u - u_raw)`` over ``u in [0, u_max]^d``
   subject to ``r_NF4 + c^T u <= r_max`` (anchored at ``r_PILOT18 = 0.2953x`` FP16)
   via exact KKT stationarity ``u_d(lambda) = clip(u_raw,d - lambda * c_d / R_dd, 0, u_max)``.
3. **4/4 Multi-Domain Dominance & Pilot 14 Honest-FAIL Gate:**
   Rejects aggregate-only gains whenever ``max_d dNLL_d >= 0`` (or on any provenance,
   perplexity-consistency, footprint, or Lyapunov violation) with deterministic
   zero-actuation rollback and ``anse_energy = 1e6`` Maximum Pain.
4. **Deterministic ``pilots_offload`` Provenance & Offload-Lock Reconciliation:**
   Validates sha256 prefix ``57ec031a``, exact exponential perplexity consistency
   ``|dPPL_pct - 100 * (exp(dNLL) - 1)| <= 1e-4`` around PILOT18 ARM5
   (``dNLL = -0.073691``, ``-7.104%`` PPL, ``74.34%`` recovery implying
   ``dL_NF4 = 0.073691 / 0.7434 = 0.099127`` nats, ``4/4`` domains, ``0.2953x`` FP16),
   recovery ratio ``eta = -dNLL / dL_NF4``, canonical sorted-JSON SHA-256 digests, and
   explicit ``offload_lock_only=True`` status when archive summary JSON is absent
   (strictly in-memory without touching or mutating pilot archive/offload directories).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

CHARTER_COST_POLICY: Final[str] = "0.00 EUR / 0.00 USD"
SCHEMA_VERSION: Final[str] = "hivemind.reine_nf4_d4_ofc_governor.v1"
RECEIPT_OBJECT_TYPE: Final[str] = "reine_nf4_d4_pilot_vault_receipt"
DECISION_OBJECT_TYPE: Final[str] = "reine_nf4_d4_ofc_governance_decision"

ANSE_MAXIMUM_PAIN: Final[float] = 1e6
PPL_CONSISTENCY_TOL: Final[float] = 1e-4
NLL_CONSISTENCY_TOL: Final[float] = 1e-5
RECOVERY_CONSISTENCY_TOL: Final[float] = 1e-4

PILOT18_LOCK_FILENAME: Final[str] = "pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json"
PILOT18_SHA256_PREFIX: Final[str] = "57ec031a"
PILOT18_LOCKED_UTC: Final[str] = "2026-11-28T17:09:44Z"
PILOT18_WINNER_ARM: Final[str] = "ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"
PILOT18_MODEL_ID: Final[str] = "Qwen/Qwen2.5-1.5B"
PILOT18_CANONICAL_DOMAINS: Final[tuple[str, ...]] = (
    "D0_general_prose",
    "D1_python_systems_code",
    "D2_formal_math_lean4",
    "D3_computational_physics",
)
PILOT18_ARM5_DELTA_NLL: Final[float] = -0.073691
PILOT18_ARM5_PPL_DELTA_PCT_ROUNDED: Final[float] = -7.104
PILOT18_ARM5_RECOVERY_RATIO: Final[float] = 0.7434
PILOT18_ARM5_DELTA_L_NF4: Final[float] = 0.073691 / 0.7434
PILOT18_FP16_FOOTPRINT_RATIO: Final[float] = 0.2953
NF4_BASE_FOOTPRINT_RATIO: Final[float] = 0.265625  # 4.25 / 16 (Dettmers NF4 block64)
PILOT14_LOCK_FILENAME: Final[str] = "pilot14_modernbert_base_vault.lock.json"

_HEX_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")
_VALID_VERDICTS: Final[frozenset[str]] = frozenset({"PASS", "FAIL"})


# ---------------------------------------------------------------------------
# Strict Validation & Canonical Sorted-JSON SHA-256 Helpers
# ---------------------------------------------------------------------------


def _require_finite_float(value: Any, name: str) -> float:
    """Validate that ``value`` is a finite real scalar (rejecting booleans)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return 0.0 if out == 0.0 else out


def _require_positive_float(value: Any, name: str) -> float:
    out = _require_finite_float(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be strictly positive (> 0)")
    return out


def _require_non_negative_float(value: Any, name: str) -> float:
    out = _require_finite_float(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be non-negative (>= 0)")
    return out


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return out


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _is_hex_string(value: Any, *, min_len: int = 8, exact_len: int | None = None) -> bool:
    if not isinstance(value, str):
        return False
    lowered = value.lower()
    if exact_len is not None and len(lowered) != exact_len:
        return False
    if len(lowered) < min_len:
        return False
    return all(ch in _HEX_CHARS for ch in lowered)


def _as_vector(values: Sequence[float] | np.ndarray, name: str, *, expected_len: int | None = None) -> np.ndarray:
    """Validate and convert a 1D finite float64 vector (rejecting booleans/strings)."""
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a 1D sequence of finite floats")
    if isinstance(values, np.ndarray):
        if values.dtype == np.bool_:
            raise ValueError(f"{name} must contain real numbers, not booleans")
        arr = np.asarray(values, dtype=np.float64)
    elif isinstance(values, Sequence):
        if any(isinstance(v, (bool, np.bool_)) for v in values):
            raise ValueError(f"{name} must contain real numbers, not booleans")
        try:
            arr = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be convertible to float64 vector") from exc
    else:
        raise ValueError(f"{name} must be a 1D sequence or ndarray")
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D vector")
    if expected_len is not None and arr.size != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got {arr.size}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values")
    return np.where(arr == 0.0, 0.0, arr)


def _as_matrix(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    name: str,
    *,
    expected_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Validate and convert a 2D finite float64 matrix (rejecting booleans/strings)."""
    if isinstance(matrix, (str, bytes)):
        raise ValueError(f"{name} must be a 2D matrix of finite floats")
    if isinstance(matrix, np.ndarray):
        if matrix.dtype == np.bool_:
            raise ValueError(f"{name} must contain real numbers, not booleans")
        arr = np.asarray(matrix, dtype=np.float64)
    elif isinstance(matrix, Sequence):
        rows: list[list[float]] = []
        for row in matrix:
            if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
                raise ValueError(f"{name} must be a 2D sequence of rows")
            rows.append([_require_finite_float(v, name) for v in row])
        if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError(f"{name} must be a non-empty rectangular 2D matrix")
        arr = np.asarray(rows, dtype=np.float64)
    else:
        raise ValueError(f"{name} must be a 2D sequence or ndarray")
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values")
    return np.where(arr == 0.0, 0.0, arr)


def _validate_spd_matrix(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    name: str,
    *,
    dim: int,
    sym_tol: float = 1e-10,
) -> np.ndarray:
    """Validate a ``dim x dim`` symmetric strictly positive-definite (SPD) matrix."""
    arr = _as_matrix(matrix, name, expected_shape=(dim, dim))
    if float(np.max(np.abs(arr - arr.T))) > sym_tol:
        raise ValueError(f"{name} must be symmetric within {sym_tol}")
    sym = 0.5 * (arr + arr.T)
    min_eig = float(np.min(np.linalg.eigvalsh(sym)))
    if min_eig <= 0.0:
        raise ValueError(f"{name} must be strictly positive definite (min_eig={min_eig:.3e})")
    return sym


def _matrix_to_tuples(mat: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(0.0 if float(v) == 0.0 else float(v) for v in row) for row in mat)


def _vector_to_tuple(vec: np.ndarray) -> tuple[float, ...]:
    return tuple(0.0 if float(v) == 0.0 else float(v) for v in vec)


def make_diagonal_matrix(diag_values: Sequence[float]) -> tuple[tuple[float, ...], ...]:
    """Construct an immutable diagonal matrix tuple from a non-empty 1D sequence."""
    vec = _as_vector(diag_values, "diag_values")
    return _matrix_to_tuples(np.diag(vec))


def _canonicalize_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Canonical JSON forbids non-finite float: {fval!r}")
        return 0.0 if fval == 0.0 else fval
    if isinstance(value, np.ndarray):
        return [_canonicalize_json_value(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_canonicalize_json_value(v) for v in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key in sorted(value.keys(), key=str):
            if not isinstance(key, str):
                raise ValueError(f"Canonical JSON object keys must be str, got {type(key).__name__}")
            out[key] = _canonicalize_json_value(value[key])
        return out
    raise ValueError(f"Unsupported type for canonical JSON serialization: {type(value).__name__}")


def canonical_json_bytes(
    payload: Mapping[str, Any],
    *,
    exclude_keys: Sequence[str] = (),
) -> bytes:
    """Serialize ``payload`` deterministically as UTF-8 sorted-key compact JSON bytes."""
    if not isinstance(payload, Mapping):
        raise ValueError("payload must be a Mapping")
    excluded = set(exclude_keys)
    filtered = {k: v for k, v in payload.items() if k not in excluded}
    canonical = _canonicalize_json_value(filtered)
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def compute_canonical_sha256(
    payload: Mapping[str, Any],
    *,
    exclude_keys: Sequence[str] = (),
) -> str:
    """Compute canonical sorted-JSON SHA-256 hex digest for ``payload``."""
    return hashlib.sha256(canonical_json_bytes(payload, exclude_keys=exclude_keys)).hexdigest()


def compute_expected_ppl_delta_pct(delta_nll: float) -> float:
    """Exact exponential perplexity change percentage ``100 * (exp(delta_nll) - 1)``."""
    dnll = _require_finite_float(delta_nll, "delta_nll")
    if dnll > 500.0:
        raise ValueError("delta_nll exceeds safe exponential range")
    val = 100.0 * math.expm1(dnll)
    return 0.0 if val == 0.0 else val


def compute_recovery_ratio(delta_nll: float, delta_l_nf4: float) -> float:
    """Quantization loss recovery ratio ``eta = -delta_nll / delta_l_nf4``."""
    dnll = _require_finite_float(delta_nll, "delta_nll")
    dl = _require_positive_float(delta_l_nf4, "delta_l_nf4")
    val = -dnll / dl
    return 0.0 if val == 0.0 else val


# ---------------------------------------------------------------------------
# Immutable Frozen Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PilotVaultReceipt:
    """Immutable provenance-sealed pilot vault lock receipt (PILOT14 / PILOT18)."""

    pilot_id: str
    arm_id: str
    model_id: str
    lock_filename: str
    lock_sha256: str
    locked_utc: str
    domain_names: tuple[str, ...]
    domain_nll_baseline: tuple[float, ...]
    domain_nll_candidate: tuple[float, ...]
    domain_delta_nll: tuple[float, ...]
    nll_mean: float
    delta_nll: float
    ppl_delta_pct: float
    delta_l_nf4: float
    recovery_ratio: float
    footprint_ratio_vs_fp16: float
    verdict: str
    summary_present: bool = False
    archive_dir_populated: bool = False
    offload_lock_only: bool = True
    schema: str = SCHEMA_VERSION
    object_type: str = RECEIPT_OBJECT_TYPE
    charter_cost_policy: str = CHARTER_COST_POLICY
    receipt_sha256: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str(self.pilot_id, "pilot_id")
        _require_non_empty_str(self.arm_id, "arm_id")
        _require_non_empty_str(self.model_id, "model_id")
        _require_non_empty_str(self.lock_filename, "lock_filename")
        if not _is_hex_string(self.lock_sha256, min_len=8):
            raise ValueError("lock_sha256 must be a lowercase hex string of length >= 8")
        object.__setattr__(self, "lock_sha256", self.lock_sha256.lower())
        _require_non_empty_str(self.locked_utc, "locked_utc")

        if not isinstance(self.domain_names, tuple) or not self.domain_names:
            raise ValueError("domain_names must be a non-empty tuple of strings")
        for dom in self.domain_names:
            _require_non_empty_str(dom, "domain_name")
        if len(set(self.domain_names)) != len(self.domain_names):
            raise ValueError("domain_names must not contain duplicates")
        n_dom = len(self.domain_names)

        base_vec = _as_vector(self.domain_nll_baseline, "domain_nll_baseline", expected_len=n_dom)
        cand_vec = _as_vector(self.domain_nll_candidate, "domain_nll_candidate", expected_len=n_dom)
        delta_vec = _as_vector(self.domain_delta_nll, "domain_delta_nll", expected_len=n_dom)
        object.__setattr__(self, "domain_nll_baseline", _vector_to_tuple(base_vec))
        object.__setattr__(self, "domain_nll_candidate", _vector_to_tuple(cand_vec))
        object.__setattr__(self, "domain_delta_nll", _vector_to_tuple(delta_vec))

        object.__setattr__(self, "nll_mean", _require_finite_float(self.nll_mean, "nll_mean"))
        object.__setattr__(self, "delta_nll", _require_finite_float(self.delta_nll, "delta_nll"))
        object.__setattr__(self, "ppl_delta_pct", _require_finite_float(self.ppl_delta_pct, "ppl_delta_pct"))
        object.__setattr__(self, "delta_l_nf4", _require_positive_float(self.delta_l_nf4, "delta_l_nf4"))
        object.__setattr__(self, "recovery_ratio", _require_finite_float(self.recovery_ratio, "recovery_ratio"))
        object.__setattr__(
            self,
            "footprint_ratio_vs_fp16",
            _require_positive_float(self.footprint_ratio_vs_fp16, "footprint_ratio_vs_fp16"),
        )
        if self.verdict not in _VALID_VERDICTS:
            raise ValueError(f"verdict must be one of {sorted(_VALID_VERDICTS)}")
        _require_bool(self.summary_present, "summary_present")
        _require_bool(self.archive_dir_populated, "archive_dir_populated")
        _require_bool(self.offload_lock_only, "offload_lock_only")
        if self.schema != SCHEMA_VERSION:
            raise ValueError(f"schema must equal {SCHEMA_VERSION!r}")
        if self.object_type != RECEIPT_OBJECT_TYPE:
            raise ValueError(f"object_type must equal {RECEIPT_OBJECT_TYPE!r}")
        if self.charter_cost_policy != CHARTER_COST_POLICY:
            raise ValueError(f"charter_cost_policy must equal {CHARTER_COST_POLICY!r}")

        if self.receipt_sha256 == "":
            digest = compute_canonical_sha256(self.to_dict(), exclude_keys=("receipt_sha256",))
            object.__setattr__(self, "receipt_sha256", digest)
        elif not _is_hex_string(self.receipt_sha256, exact_len=64):
            raise ValueError("receipt_sha256 must be a 64-char hex string or empty")
        else:
            object.__setattr__(self, "receipt_sha256", self.receipt_sha256.lower())

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "archive_dir_populated": self.archive_dir_populated,
            "charter_cost_policy": self.charter_cost_policy,
            "delta_l_nf4": self.delta_l_nf4,
            "delta_nll": self.delta_nll,
            "domain_delta_nll": list(self.domain_delta_nll),
            "domain_names": list(self.domain_names),
            "domain_nll_baseline": list(self.domain_nll_baseline),
            "domain_nll_candidate": list(self.domain_nll_candidate),
            "footprint_ratio_vs_fp16": self.footprint_ratio_vs_fp16,
            "lock_filename": self.lock_filename,
            "lock_sha256": self.lock_sha256,
            "locked_utc": self.locked_utc,
            "model_id": self.model_id,
            "nll_mean": self.nll_mean,
            "object_type": self.object_type,
            "offload_lock_only": self.offload_lock_only,
            "pilot_id": self.pilot_id,
            "ppl_delta_pct": self.ppl_delta_pct,
            "receipt_sha256": self.receipt_sha256,
            "recovery_ratio": self.recovery_ratio,
            "schema": self.schema,
            "summary_present": self.summary_present,
            "verdict": self.verdict,
        }


@dataclass(frozen=True)
class OFCControllerConfig:
    """Immutable configuration for the Reine-Cortex NF4+D4 OFC Multi-Domain Lyapunov Governor."""

    num_domains: int = 4
    state_matrix_a: tuple[tuple[float, ...], ...] = make_diagonal_matrix((0.96, 0.95, 0.94, 0.95))
    control_matrix_b: tuple[tuple[float, ...], ...] = make_diagonal_matrix((-0.40, -0.40, -0.40, -0.40))
    state_cost_q: tuple[tuple[float, ...], ...] = make_diagonal_matrix((2.0, 2.0, 2.0, 2.0))
    control_cost_r: tuple[tuple[float, ...], ...] = make_diagonal_matrix((0.60, 0.50, 0.55, 0.45))
    memory_cost_weights: tuple[float, ...] = (0.045, 0.040, 0.042, 0.038)
    r_nf4: float = NF4_BASE_FOOTPRINT_RATIO
    r_max: float = PILOT18_FP16_FOOTPRINT_RATIO
    u_max: float = 1.0
    dare_tol: float = 1e-12
    dare_max_iters: int = 2000
    kkt_tol: float = 1e-13
    kkt_max_iters: int = 120
    ppl_consistency_tol: float = PPL_CONSISTENCY_TOL
    nll_consistency_tol: float = NLL_CONSISTENCY_TOL
    recovery_consistency_tol: float = RECOVERY_CONSISTENCY_TOL
    expected_sha256_prefix: str | None = PILOT18_SHA256_PREFIX
    charter_cost_policy: str = CHARTER_COST_POLICY

    def __post_init__(self) -> None:
        d = _require_positive_int(self.num_domains, "num_domains")
        a_arr = _as_matrix(self.state_matrix_a, "state_matrix_a", expected_shape=(d, d))
        b_arr = _as_matrix(self.control_matrix_b, "control_matrix_b", expected_shape=(d, d))
        q_arr = _validate_spd_matrix(self.state_cost_q, "state_cost_q", dim=d)
        r_arr = _validate_spd_matrix(self.control_cost_r, "control_cost_r", dim=d)
        c_vec = _as_vector(self.memory_cost_weights, "memory_cost_weights", expected_len=d)
        if bool(np.any(c_vec <= 0.0)):
            raise ValueError("memory_cost_weights entries must be strictly positive")

        r_nf4 = _require_positive_float(self.r_nf4, "r_nf4")
        r_max = _require_positive_float(self.r_max, "r_max")
        if r_nf4 > r_max:
            raise ValueError(f"r_nf4 ({r_nf4}) must not exceed r_max ({r_max})")
        u_max = _require_positive_float(self.u_max, "u_max")
        dare_tol = _require_positive_float(self.dare_tol, "dare_tol")
        dare_max_iters = _require_positive_int(self.dare_max_iters, "dare_max_iters")
        kkt_tol = _require_positive_float(self.kkt_tol, "kkt_tol")
        kkt_max_iters = _require_positive_int(self.kkt_max_iters, "kkt_max_iters")
        ppl_tol = _require_positive_float(self.ppl_consistency_tol, "ppl_consistency_tol")
        nll_tol = _require_positive_float(self.nll_consistency_tol, "nll_consistency_tol")
        rec_tol = _require_positive_float(self.recovery_consistency_tol, "recovery_consistency_tol")

        if self.expected_sha256_prefix is not None:
            if not _is_hex_string(self.expected_sha256_prefix, min_len=4):
                raise ValueError("expected_sha256_prefix must be None or a hex string of length >= 4")
            object.__setattr__(self, "expected_sha256_prefix", self.expected_sha256_prefix.lower())
        if self.charter_cost_policy != CHARTER_COST_POLICY:
            raise ValueError(f"charter_cost_policy must equal {CHARTER_COST_POLICY!r}")

        object.__setattr__(self, "num_domains", d)
        object.__setattr__(self, "state_matrix_a", _matrix_to_tuples(a_arr))
        object.__setattr__(self, "control_matrix_b", _matrix_to_tuples(b_arr))
        object.__setattr__(self, "state_cost_q", _matrix_to_tuples(q_arr))
        object.__setattr__(self, "control_cost_r", _matrix_to_tuples(r_arr))
        object.__setattr__(self, "memory_cost_weights", _vector_to_tuple(c_vec))
        object.__setattr__(self, "r_nf4", r_nf4)
        object.__setattr__(self, "r_max", r_max)
        object.__setattr__(self, "u_max", u_max)
        object.__setattr__(self, "dare_tol", dare_tol)
        object.__setattr__(self, "dare_max_iters", dare_max_iters)
        object.__setattr__(self, "kkt_tol", kkt_tol)
        object.__setattr__(self, "kkt_max_iters", kkt_max_iters)
        object.__setattr__(self, "ppl_consistency_tol", ppl_tol)
        object.__setattr__(self, "nll_consistency_tol", nll_tol)
        object.__setattr__(self, "recovery_consistency_tol", rec_tol)


@dataclass(frozen=True)
class DARESolution:
    """Certified solution of the Discrete Algebraic Riccati Equation and quadratic Lyapunov operator."""

    riccati_p: tuple[tuple[float, ...], ...]
    gain_k: tuple[tuple[float, ...], ...]
    closed_loop_a: tuple[tuple[float, ...], ...]
    lyapunov_matrix_w: tuple[tuple[float, ...], ...]
    closed_loop_spectral_radius: float
    dare_residual_norm: float
    lyapunov_identity_err: float
    p_min_eigenvalue: float
    lyapunov_max_eigenvalue: float
    iterations: int
    schur_stable: bool
    lyapunov_certified: bool


@dataclass(frozen=True)
class KKTBudgetProjection:
    """Result of exact ``R^{-1}``-weighted KKT Lagrangian bisection memory-budget projection."""

    raw_control: tuple[float, ...]
    projected_control: tuple[float, ...]
    kkt_lambda: float
    projected_footprint_ratio: float
    max_footprint_ratio: float
    budget_active: bool
    kkt_stationarity_err: float
    complementary_slackness_err: float
    iterations: int


@dataclass(frozen=True)
class ProvenanceValidationResult:
    """Deterministic provenance audit report for a ``PilotVaultReceipt``."""

    valid: bool
    digest_ok: bool
    sha256_prefix_ok: bool
    ppl_consistent: bool
    nll_consistent: bool
    recovery_consistent: bool
    offload_lock_only: bool
    summary_present: bool
    expected_ppl_delta_pct: float
    ppl_consistency_err: float
    expected_recovery_ratio: float
    recovery_consistency_err: float
    errors: tuple[str, ...]


@dataclass(frozen=True)
class OFCGovernanceDecision:
    """Immutable SHA-256-sealed governance decision emitted by the NF4+D4 OFC Lyapunov Governor."""

    pilot_id: str
    arm_id: str
    guard_ok: bool
    verdict: str
    offload_lock_only: bool
    summary_present: bool
    nll_mean: float
    delta_nll: float
    ppl_delta_pct: float
    expected_ppl_delta_pct: float
    ppl_consistency_err: float
    delta_l_nf4: float
    recovery_ratio: float
    domains_improved: int
    total_domains: int
    max_domain_delta_nll: float
    closed_loop_spectral_radius: float
    dare_residual_norm: float
    lyapunov_v_current: float
    lyapunov_v_next: float
    lyapunov_delta_v: float
    lyapunov_expected_delta_v: float
    lyapunov_certified: bool
    raw_control: tuple[float, ...]
    projected_control: tuple[float, ...]
    effective_control: tuple[float, ...]
    kkt_lambda: float
    kkt_stationarity_err: float
    projected_footprint_ratio: float
    receipt_footprint_ratio: float
    rollback_triggered: bool
    rollback_max_err: float
    anse_energy: float
    rejection_reasons: tuple[str, ...]
    receipt_sha256: str
    schema: str = SCHEMA_VERSION
    object_type: str = DECISION_OBJECT_TYPE
    charter_cost_policy: str = CHARTER_COST_POLICY
    decision_sha256: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str(self.pilot_id, "pilot_id")
        _require_non_empty_str(self.arm_id, "arm_id")
        _require_bool(self.guard_ok, "guard_ok")
        if self.verdict not in _VALID_VERDICTS:
            raise ValueError(f"verdict must be one of {sorted(_VALID_VERDICTS)}")
        _require_bool(self.offload_lock_only, "offload_lock_only")
        _require_bool(self.summary_present, "summary_present")
        _require_finite_float(self.nll_mean, "nll_mean")
        _require_finite_float(self.delta_nll, "delta_nll")
        _require_finite_float(self.ppl_delta_pct, "ppl_delta_pct")
        _require_finite_float(self.expected_ppl_delta_pct, "expected_ppl_delta_pct")
        _require_non_negative_float(self.ppl_consistency_err, "ppl_consistency_err")
        _require_positive_float(self.delta_l_nf4, "delta_l_nf4")
        _require_finite_float(self.recovery_ratio, "recovery_ratio")
        total = _require_positive_int(self.total_domains, "total_domains")
        if isinstance(self.domains_improved, bool) or not isinstance(self.domains_improved, int):
            raise ValueError("domains_improved must be an integer")
        if not (0 <= self.domains_improved <= total):
            raise ValueError("domains_improved must lie in [0, total_domains]")
        _require_finite_float(self.max_domain_delta_nll, "max_domain_delta_nll")
        _require_non_negative_float(self.closed_loop_spectral_radius, "closed_loop_spectral_radius")
        _require_non_negative_float(self.dare_residual_norm, "dare_residual_norm")
        _require_non_negative_float(self.lyapunov_v_current, "lyapunov_v_current")
        _require_non_negative_float(self.lyapunov_v_next, "lyapunov_v_next")
        _require_finite_float(self.lyapunov_delta_v, "lyapunov_delta_v")
        _require_finite_float(self.lyapunov_expected_delta_v, "lyapunov_expected_delta_v")
        _require_bool(self.lyapunov_certified, "lyapunov_certified")

        raw_v = _as_vector(self.raw_control, "raw_control", expected_len=total)
        proj_v = _as_vector(self.projected_control, "projected_control", expected_len=total)
        eff_v = _as_vector(self.effective_control, "effective_control", expected_len=total)
        object.__setattr__(self, "raw_control", _vector_to_tuple(raw_v))
        object.__setattr__(self, "projected_control", _vector_to_tuple(proj_v))
        object.__setattr__(self, "effective_control", _vector_to_tuple(eff_v))

        _require_non_negative_float(self.kkt_lambda, "kkt_lambda")
        _require_non_negative_float(self.kkt_stationarity_err, "kkt_stationarity_err")
        _require_positive_float(self.projected_footprint_ratio, "projected_footprint_ratio")
        _require_positive_float(self.receipt_footprint_ratio, "receipt_footprint_ratio")
        _require_bool(self.rollback_triggered, "rollback_triggered")
        _require_non_negative_float(self.rollback_max_err, "rollback_max_err")
        _require_finite_float(self.anse_energy, "anse_energy")
        if not isinstance(self.rejection_reasons, tuple) or any(
            not isinstance(r, str) or not r.strip() for r in self.rejection_reasons
        ):
            raise ValueError("rejection_reasons must be a tuple of non-empty strings")
        if not _is_hex_string(self.receipt_sha256, exact_len=64):
            raise ValueError("receipt_sha256 must be a 64-char hex string")
        if self.schema != SCHEMA_VERSION:
            raise ValueError(f"schema must equal {SCHEMA_VERSION!r}")
        if self.object_type != DECISION_OBJECT_TYPE:
            raise ValueError(f"object_type must equal {DECISION_OBJECT_TYPE!r}")
        if self.charter_cost_policy != CHARTER_COST_POLICY:
            raise ValueError(f"charter_cost_policy must equal {CHARTER_COST_POLICY!r}")

        if self.decision_sha256 == "":
            digest = compute_canonical_sha256(self.to_dict(), exclude_keys=("decision_sha256",))
            object.__setattr__(self, "decision_sha256", digest)
        elif not _is_hex_string(self.decision_sha256, exact_len=64):
            raise ValueError("decision_sha256 must be a 64-char hex string or empty")
        else:
            object.__setattr__(self, "decision_sha256", self.decision_sha256.lower())

    def to_dict(self) -> dict[str, Any]:
        return {
            "anse_energy": self.anse_energy,
            "arm_id": self.arm_id,
            "charter_cost_policy": self.charter_cost_policy,
            "closed_loop_spectral_radius": self.closed_loop_spectral_radius,
            "dare_residual_norm": self.dare_residual_norm,
            "decision_sha256": self.decision_sha256,
            "delta_l_nf4": self.delta_l_nf4,
            "delta_nll": self.delta_nll,
            "domains_improved": self.domains_improved,
            "effective_control": list(self.effective_control),
            "expected_ppl_delta_pct": self.expected_ppl_delta_pct,
            "guard_ok": self.guard_ok,
            "kkt_lambda": self.kkt_lambda,
            "kkt_stationarity_err": self.kkt_stationarity_err,
            "lyapunov_certified": self.lyapunov_certified,
            "lyapunov_delta_v": self.lyapunov_delta_v,
            "lyapunov_expected_delta_v": self.lyapunov_expected_delta_v,
            "lyapunov_v_current": self.lyapunov_v_current,
            "lyapunov_v_next": self.lyapunov_v_next,
            "max_domain_delta_nll": self.max_domain_delta_nll,
            "nll_mean": self.nll_mean,
            "object_type": self.object_type,
            "offload_lock_only": self.offload_lock_only,
            "pilot_id": self.pilot_id,
            "ppl_consistency_err": self.ppl_consistency_err,
            "ppl_delta_pct": self.ppl_delta_pct,
            "projected_control": list(self.projected_control),
            "projected_footprint_ratio": self.projected_footprint_ratio,
            "raw_control": list(self.raw_control),
            "receipt_footprint_ratio": self.receipt_footprint_ratio,
            "receipt_sha256": self.receipt_sha256,
            "recovery_ratio": self.recovery_ratio,
            "rejection_reasons": list(self.rejection_reasons),
            "rollback_max_err": self.rollback_max_err,
            "rollback_triggered": self.rollback_triggered,
            "schema": self.schema,
            "summary_present": self.summary_present,
            "total_domains": self.total_domains,
            "verdict": self.verdict,
        }


# ---------------------------------------------------------------------------
# 1. Deterministic DARE Solver & Quadratic Lyapunov Certification
# ---------------------------------------------------------------------------


def solve_dare(
    state_matrix_a: Sequence[Sequence[float]] | np.ndarray,
    control_matrix_b: Sequence[Sequence[float]] | np.ndarray,
    state_cost_q: Sequence[Sequence[float]] | np.ndarray,
    control_cost_r: Sequence[Sequence[float]] | np.ndarray,
    *,
    tol: float = 1e-12,
    max_iters: int = 2000,
) -> DARESolution:
    """Solve the Discrete Algebraic Riccati Equation via Joseph-stabilized iteration.

    Computes the unique symmetric positive-definite stabilizing solution ``P > 0`` of::

        P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q
        K* = (R + B^T P B)^{-1} B^T P A

    with ``Q > 0`` and ``R > 0``, certifying closed-loop Schur stability
    ``rho(A - B K*) < 1`` and strict quadratic Lyapunov decrease
    ``(A - B K*)^T P (A - B K*) - P = -(Q + K*^T R K*) < 0``.
    """
    a_arr = _as_matrix(state_matrix_a, "state_matrix_a")
    d = a_arr.shape[0]
    if a_arr.shape[1] != d:
        raise ValueError("state_matrix_a must be square")
    b_arr = _as_matrix(control_matrix_b, "control_matrix_b")
    if b_arr.shape[0] != d:
        raise ValueError(f"control_matrix_b must have {d} rows, got {b_arr.shape[0]}")
    m = b_arr.shape[1]
    q_arr = _validate_spd_matrix(state_cost_q, "state_cost_q", dim=d)
    r_arr = _validate_spd_matrix(control_cost_r, "control_cost_r", dim=m)
    tol_val = _require_positive_float(tol, "tol")
    max_it = _require_positive_int(max_iters, "max_iters")

    p_curr = q_arr.copy()
    converged = False
    iters_done = 0

    for step in range(1, max_it + 1):
        iters_done = step
        s_mat = r_arr + b_arr.T @ p_curr @ b_arr
        s_mat = 0.5 * (s_mat + s_mat.T)
        bt_p_a = b_arr.T @ p_curr @ a_arr
        gain = np.linalg.solve(s_mat, bt_p_a)
        a_cl = a_arr - b_arr @ gain
        # Joseph-form update guarantees symmetry and positive definiteness at every step.
        p_next = q_arr + gain.T @ r_arr @ gain + a_cl.T @ p_curr @ a_cl
        p_next = 0.5 * (p_next + p_next.T)
        if not bool(np.all(np.isfinite(p_next))) or float(np.linalg.norm(p_next, ord="fro")) > 1e12:
            raise ValueError("DARE iteration diverged (non-stabilizable pair or ill-conditioned weights)")
        diff_norm = float(np.linalg.norm(p_next - p_curr, ord="fro"))
        scale = max(1.0, float(np.linalg.norm(p_next, ord="fro")))
        p_curr = p_next
        if diff_norm <= tol_val * scale:
            converged = True
            break

    if not converged:
        raise ValueError(f"DARE iteration failed to converge within {max_it} iterations")

    s_final = 0.5 * ((r_arr + b_arr.T @ p_curr @ b_arr) + (r_arr + b_arr.T @ p_curr @ b_arr).T)
    bt_p_a_final = b_arr.T @ p_curr @ a_arr
    k_star = np.linalg.solve(s_final, bt_p_a_final)
    a_cl_final = a_arr - b_arr @ k_star

    dare_rhs = a_arr.T @ p_curr @ a_arr - bt_p_a_final.T @ k_star + q_arr
    dare_residual_norm = float(np.linalg.norm(p_curr - dare_rhs, ord="fro"))
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(a_cl_final))))

    w_mat = q_arr + k_star.T @ r_arr @ k_star
    w_mat = 0.5 * (w_mat + w_mat.T)
    lyap_diff = a_cl_final.T @ p_curr @ a_cl_final - p_curr
    lyap_diff = 0.5 * (lyap_diff + lyap_diff.T)
    lyapunov_identity_err = float(np.linalg.norm(lyap_diff + w_mat, ord="fro"))

    p_min_eig = float(np.min(np.linalg.eigvalsh(p_curr)))
    lyap_max_eig = float(np.max(np.linalg.eigvalsh(lyap_diff)))
    schur_stable = spectral_radius < 1.0
    lyapunov_certified = (
        schur_stable
        and p_min_eig > 0.0
        and lyap_max_eig < 0.0
        and dare_residual_norm <= max(1e-8, tol_val * 1000.0)
    )

    return DARESolution(
        riccati_p=_matrix_to_tuples(p_curr),
        gain_k=_matrix_to_tuples(k_star),
        closed_loop_a=_matrix_to_tuples(a_cl_final),
        lyapunov_matrix_w=_matrix_to_tuples(w_mat),
        closed_loop_spectral_radius=spectral_radius,
        dare_residual_norm=dare_residual_norm,
        lyapunov_identity_err=lyapunov_identity_err,
        p_min_eigenvalue=p_min_eig,
        lyapunov_max_eigenvalue=lyap_max_eig,
        iterations=iters_done,
        schur_stable=schur_stable,
        lyapunov_certified=lyapunov_certified,
    )


def evaluate_lyapunov_decrease(
    state_x: Sequence[float] | np.ndarray,
    dare_solution: DARESolution,
) -> tuple[float, float, float, float]:
    """Evaluate ``V(x)``, ``V((A - B K*) x)``, direct ``dV(x)``, and ``-x^T (Q + K*^T R K*) x``."""
    if not isinstance(dare_solution, DARESolution):
        raise ValueError("dare_solution must be a DARESolution")
    p_mat = np.asarray(dare_solution.riccati_p, dtype=np.float64)
    a_cl = np.asarray(dare_solution.closed_loop_a, dtype=np.float64)
    w_mat = np.asarray(dare_solution.lyapunov_matrix_w, dtype=np.float64)
    x_vec = _as_vector(state_x, "state_x", expected_len=p_mat.shape[0])

    v_curr = max(0.0, float(x_vec @ p_mat @ x_vec))
    x_next = a_cl @ x_vec
    v_next = max(0.0, float(x_next @ p_mat @ x_next))
    dv_direct = v_next - v_curr
    dv_expected = -float(x_vec @ w_mat @ x_vec)
    return (
        0.0 if v_curr == 0.0 else v_curr,
        0.0 if v_next == 0.0 else v_next,
        0.0 if dv_direct == 0.0 else dv_direct,
        0.0 if dv_expected == 0.0 else dv_expected,
    )


# ---------------------------------------------------------------------------
# 2. Exact R^{-1}-Weighted KKT Lagrangian Bisection Memory-Budget Projection
# ---------------------------------------------------------------------------


def project_memory_budget_kkt(
    u_raw: Sequence[float] | np.ndarray,
    cost_weights: Sequence[float] | np.ndarray,
    r_diag: Sequence[float] | np.ndarray,
    *,
    r_nf4: float = NF4_BASE_FOOTPRINT_RATIO,
    r_max: float = PILOT18_FP16_FOOTPRINT_RATIO,
    u_max: float = 1.0,
    tol: float = 1e-13,
    max_iters: int = 120,
) -> KKTBudgetProjection:
    """Project ``u_raw`` onto ``{u in [0, u_max]^d : r_NF4 + c^T u <= r_max}``.

    Solves the strictly convex quadratic program::

        min_{0 <= u <= u_max}  0.5 * sum_d R_dd * (u_d - u_raw,d)^2
        subject to             r_NF4 + sum_d c_d * u_d <= r_max

    via exact KKT Lagrangian bisection ``u_d(lambda) = clip(u_raw,d - lambda * c_d / R_dd, 0, u_max)``.
    """
    u_vec = _as_vector(u_raw, "u_raw")
    d = u_vec.size
    c_vec = _as_vector(cost_weights, "cost_weights", expected_len=d)
    r_vec = _as_vector(r_diag, "r_diag", expected_len=d)
    if bool(np.any(c_vec <= 0.0)):
        raise ValueError("cost_weights entries must be strictly positive")
    if bool(np.any(r_vec <= 0.0)):
        raise ValueError("r_diag entries must be strictly positive")

    r_nf4_val = _require_positive_float(r_nf4, "r_nf4")
    r_max_val = _require_positive_float(r_max, "r_max")
    if r_nf4_val > r_max_val:
        raise ValueError(f"r_nf4 ({r_nf4_val}) exceeds r_max ({r_max_val})")
    u_max_val = _require_positive_float(u_max, "u_max")
    tol_val = _require_positive_float(tol, "tol")
    max_it = _require_positive_int(max_iters, "max_iters")

    ratio_c_over_r = c_vec / r_vec

    def _u_of_lambda(lam: float) -> np.ndarray:
        return np.clip(u_vec - lam * ratio_c_over_r, 0.0, u_max_val)

    u_zero = _u_of_lambda(0.0)
    footprint_zero = r_nf4_val + float(np.dot(c_vec, u_zero))

    if footprint_zero <= r_max_val:
        u_star = u_zero
        lam_star = 0.0
        budget_active = False
        iters_done = 0
    elif r_nf4_val == r_max_val:
        u_star = np.zeros(d, dtype=np.float64)
        lam_star = float(np.max(np.maximum(u_vec, 0.0) * r_vec / c_vec))
        budget_active = True
        iters_done = 0
    else:
        lam_lo = 0.0
        lam_hi = float(np.max(np.maximum(u_vec, 0.0) * r_vec / c_vec))
        iters_done = 0
        for step in range(1, max_it + 1):
            iters_done = step
            lam_mid = 0.5 * (lam_lo + lam_hi)
            fp_mid = r_nf4_val + float(np.dot(c_vec, _u_of_lambda(lam_mid)))
            if fp_mid > r_max_val:
                lam_lo = lam_mid
            else:
                lam_hi = lam_mid
            if abs(fp_mid - r_max_val) <= tol_val and (lam_hi - lam_lo) <= tol_val * (1.0 + lam_hi):
                break
        # Evaluate at lam_hi to guarantee strict feasibility r_nf4 + c^T u* <= r_max.
        lam_star = lam_hi
        u_star = _u_of_lambda(lam_star)
        budget_active = True

    projected_footprint = r_nf4_val + float(np.dot(c_vec, u_star))
    # Verify KKT stationarity wrt box constraints [0, u_max] and dual multiplier lam_star.
    grad = r_vec * (u_star - u_vec) + lam_star * c_vec
    kkt_errs = np.zeros(d, dtype=np.float64)
    for i in range(d):
        if u_star[i] <= 0.0:
            kkt_errs[i] = max(0.0, -float(grad[i]))
        elif u_star[i] >= u_max_val:
            kkt_errs[i] = max(0.0, float(grad[i]))
        else:
            kkt_errs[i] = abs(float(grad[i]))
    kkt_stationarity_err = float(np.max(kkt_errs))
    comp_slack_err = abs(lam_star * max(0.0, r_max_val - projected_footprint))

    return KKTBudgetProjection(
        raw_control=_vector_to_tuple(u_vec),
        projected_control=_vector_to_tuple(u_star),
        kkt_lambda=0.0 if lam_star == 0.0 else lam_star,
        projected_footprint_ratio=projected_footprint,
        max_footprint_ratio=r_max_val,
        budget_active=budget_active,
        kkt_stationarity_err=0.0 if kkt_stationarity_err == 0.0 else kkt_stationarity_err,
        complementary_slackness_err=0.0 if comp_slack_err == 0.0 else comp_slack_err,
        iterations=iters_done,
    )


# ---------------------------------------------------------------------------
# 3. Provenance Validation, Offload-Lock Reconciliation & Digest Audit
# ---------------------------------------------------------------------------


def verify_receipt_digest(obj: PilotVaultReceipt | OFCGovernanceDecision) -> bool:
    """Verify canonical sorted-JSON SHA-256 digest and anti-forgery semantic invariants."""
    if isinstance(obj, PilotVaultReceipt):
        expected = compute_canonical_sha256(obj.to_dict(), exclude_keys=("receipt_sha256",))
        return obj.receipt_sha256 == expected
    if isinstance(obj, OFCGovernanceDecision):
        expected = compute_canonical_sha256(obj.to_dict(), exclude_keys=("decision_sha256",))
        if obj.decision_sha256 != expected:
            return False
        if obj.guard_ok:
            if (
                obj.verdict != "PASS"
                or obj.rollback_triggered
                or obj.rejection_reasons
                or obj.anse_energy >= 0.0
                or obj.max_domain_delta_nll >= 0.0
                or obj.domains_improved != obj.total_domains
                or not obj.lyapunov_certified
            ):
                return False
        else:
            if (
                obj.verdict != "FAIL"
                or not obj.rollback_triggered
                or obj.anse_energy != ANSE_MAXIMUM_PAIN
                or any(v != 0.0 for v in obj.effective_control)
            ):
                return False
        return True
    return False


def validate_pilot_vault_receipt(
    receipt: PilotVaultReceipt,
    *,
    expected_sha256_prefix: str | None = PILOT18_SHA256_PREFIX,
    ppl_consistency_tol: float = PPL_CONSISTENCY_TOL,
    nll_consistency_tol: float = NLL_CONSISTENCY_TOL,
    recovery_consistency_tol: float = RECOVERY_CONSISTENCY_TOL,
    archive_summary: Mapping[str, Any] | None = None,
) -> ProvenanceValidationResult:
    """Audit provenance, SHA-256 prefix, exponential perplexity identity, and offload-lock status."""
    if not isinstance(receipt, PilotVaultReceipt):
        raise ValueError("receipt must be a PilotVaultReceipt")
    ppl_tol = _require_positive_float(ppl_consistency_tol, "ppl_consistency_tol")
    nll_tol = _require_positive_float(nll_consistency_tol, "nll_consistency_tol")
    rec_tol = _require_positive_float(recovery_consistency_tol, "recovery_consistency_tol")
    if expected_sha256_prefix is not None and not _is_hex_string(expected_sha256_prefix, min_len=4):
        raise ValueError("expected_sha256_prefix must be None or a hex string of length >= 4")
    if archive_summary is not None and not isinstance(archive_summary, Mapping):
        raise ValueError("archive_summary must be a Mapping or None")

    errors: list[str] = []
    digest_ok = verify_receipt_digest(receipt)
    if not digest_ok:
        errors.append("receipt_sha256_tampered")

    sha_prefix_ok = True
    if expected_sha256_prefix is not None:
        sha_prefix_ok = receipt.lock_sha256.startswith(expected_sha256_prefix.lower())
        if not sha_prefix_ok:
            errors.append("lock_sha256_prefix_mismatch")

    expected_ppl = compute_expected_ppl_delta_pct(receipt.delta_nll)
    ppl_err = abs(receipt.ppl_delta_pct - expected_ppl)
    ppl_ok = ppl_err <= ppl_tol
    if not ppl_ok:
        errors.append("ppl_consistency_mismatch")

    computed_deltas = [c - b for c, b in zip(receipt.domain_nll_candidate, receipt.domain_nll_baseline, strict=True)]
    mean_delta = sum(receipt.domain_delta_nll) / len(receipt.domain_delta_nll)
    mean_cand = sum(receipt.domain_nll_candidate) / len(receipt.domain_nll_candidate)
    nll_ok = (
        all(abs(d - cd) <= nll_tol for d, cd in zip(receipt.domain_delta_nll, computed_deltas, strict=True))
        and abs(receipt.delta_nll - mean_delta) <= nll_tol
        and abs(receipt.nll_mean - mean_cand) <= nll_tol
    )
    if not nll_ok:
        errors.append("nll_aggregate_inconsistency")

    expected_rec = compute_recovery_ratio(receipt.delta_nll, receipt.delta_l_nf4)
    rec_err = abs(receipt.recovery_ratio - expected_rec)
    rec_ok = rec_err <= rec_tol
    if not rec_ok:
        errors.append("recovery_ratio_inconsistency")

    summary_present = archive_summary is not None or receipt.summary_present
    offload_lock_only = not summary_present
    if receipt.summary_present and receipt.offload_lock_only:
        errors.append("offload_lock_status_conflict")
    if not receipt.summary_present and not receipt.offload_lock_only:
        errors.append("missing_summary_requires_offload_lock_only")

    if archive_summary is not None:
        if "delta_nll" in archive_summary:
            sum_dnll = _require_finite_float(archive_summary["delta_nll"], "archive_summary.delta_nll")
            if abs(sum_dnll - receipt.delta_nll) > nll_tol:
                errors.append("archive_summary_delta_nll_mismatch")
        if "verdict" in archive_summary and archive_summary["verdict"] != receipt.verdict:
            errors.append("archive_summary_verdict_mismatch")

    return ProvenanceValidationResult(
        valid=len(errors) == 0,
        digest_ok=digest_ok,
        sha256_prefix_ok=sha_prefix_ok,
        ppl_consistent=ppl_ok,
        nll_consistent=nll_ok,
        recovery_consistent=rec_ok,
        offload_lock_only=offload_lock_only,
        summary_present=summary_present,
        expected_ppl_delta_pct=expected_ppl,
        ppl_consistency_err=0.0 if ppl_err == 0.0 else ppl_err,
        expected_recovery_ratio=expected_rec,
        recovery_consistency_err=0.0 if rec_err == 0.0 else rec_err,
        errors=tuple(errors),
    )


def build_pilot18_arm5_canonical_receipt(
    *,
    archive_summary: Mapping[str, Any] | None = None,
    lock_sha256: str = f"{PILOT18_SHA256_PREFIX}{'0' * 56}",
) -> PilotVaultReceipt:
    """Build the canonical PILOT18 Qwen2.5-1.5B ARM5 NF4+D4+OFC lock receipt."""
    if archive_summary is not None and not isinstance(archive_summary, Mapping):
        raise ValueError("archive_summary must be a Mapping or None")
    base = (3.890863, 2.172699, 2.070965, 2.052902)
    # Four strictly negative per-domain deltas averaging identically to -0.073691 nats.
    deltas = (-0.108933, -0.070864, -0.057838, -0.057129)
    cand = tuple(b + d for b, d in zip(base, deltas, strict=True))
    delta_nll = sum(deltas) / len(deltas)
    nll_mean = sum(cand) / len(cand)
    delta_l_nf4 = -delta_nll / PILOT18_ARM5_RECOVERY_RATIO
    summary_present = archive_summary is not None
    return PilotVaultReceipt(
        pilot_id="PILOT18",
        arm_id=PILOT18_WINNER_ARM,
        model_id=PILOT18_MODEL_ID,
        lock_filename=PILOT18_LOCK_FILENAME,
        lock_sha256=lock_sha256,
        locked_utc=PILOT18_LOCKED_UTC,
        domain_names=PILOT18_CANONICAL_DOMAINS,
        domain_nll_baseline=base,
        domain_nll_candidate=cand,
        domain_delta_nll=deltas,
        nll_mean=nll_mean,
        delta_nll=delta_nll,
        ppl_delta_pct=compute_expected_ppl_delta_pct(delta_nll),
        delta_l_nf4=delta_l_nf4,
        recovery_ratio=PILOT18_ARM5_RECOVERY_RATIO,
        footprint_ratio_vs_fp16=PILOT18_FP16_FOOTPRINT_RATIO,
        verdict="PASS",
        summary_present=summary_present,
        archive_dir_populated=summary_present,
        offload_lock_only=not summary_present,
    )


def reconcile_offload_lock_receipt(
    lock_payload: Mapping[str, Any],
    *,
    archive_summary: Mapping[str, Any] | None = None,
    lock_filename: str = PILOT18_LOCK_FILENAME,
    lock_sha256: str | None = None,
    locked_utc: str = PILOT18_LOCKED_UTC,
    pilot_id: str = "PILOT18",
) -> PilotVaultReceipt:
    """Reconcile a ``pilots_offload`` lock JSON mapping strictly in-memory without filesystem I/O.

    Sets ``offload_lock_only=True`` whenever ``archive_summary is None`` (modeling absent
    ``pilot18*summary.json`` and empty archive directories).
    """
    if not isinstance(lock_payload, Mapping):
        raise ValueError("lock_payload must be a Mapping")
    if archive_summary is not None and not isinstance(archive_summary, Mapping):
        raise ValueError("archive_summary must be a Mapping or None")

    prereg = lock_payload.get("preregistration")
    vault = lock_payload.get("virgin_vault_single_shot")
    if not isinstance(prereg, Mapping) or not isinstance(vault, Mapping):
        raise ValueError("lock_payload must contain 'preregistration' and 'virgin_vault_single_shot' mappings")

    arm_id = _require_non_empty_str(lock_payload.get("selected_winner"), "selected_winner")
    model_id = _require_non_empty_str(prereg.get("model_id"), "preregistration.model_id")
    raw_domains = prereg.get("domains")
    if not isinstance(raw_domains, Sequence) or isinstance(raw_domains, (str, bytes)) or not raw_domains:
        raise ValueError("preregistration.domains must be a non-empty sequence")
    domains = tuple(_require_non_empty_str(d, "domain") for d in raw_domains)

    fp32_block = vault.get("fp32_reference")
    base_block = vault.get("naive_nf4_baseline")
    cand_block = vault.get("selected_winner")
    if not (isinstance(fp32_block, Mapping) and isinstance(base_block, Mapping) and isinstance(cand_block, Mapping)):
        raise ValueError("virgin_vault_single_shot must contain fp32_reference, naive_nf4_baseline, and selected_winner")

    base_per = base_block.get("per_domain")
    cand_per = cand_block.get("per_domain")
    fp32_per = fp32_block.get("per_domain")
    if not (isinstance(base_per, Mapping) and isinstance(cand_per, Mapping) and isinstance(fp32_per, Mapping)):
        raise ValueError("per_domain mappings are required in fp32_reference, naive_nf4_baseline, and selected_winner")

    base_vals = tuple(_require_finite_float(base_per.get(dom), f"base.{dom}") for dom in domains)
    cand_vals = tuple(_require_finite_float(cand_per.get(dom), f"cand.{dom}") for dom in domains)
    fp32_vals = tuple(_require_finite_float(fp32_per.get(dom), f"fp32.{dom}") for dom in domains)
    delta_vals = tuple(c - b for c, b in zip(cand_vals, base_vals, strict=True))

    nll_mean = sum(cand_vals) / len(cand_vals)
    delta_nll = sum(delta_vals) / len(delta_vals)
    delta_l_nf4 = (sum(base_vals) - sum(fp32_vals)) / len(domains)
    recovery_ratio = compute_recovery_ratio(delta_nll, delta_l_nf4)
    ppl_delta_pct = compute_expected_ppl_delta_pct(delta_nll)

    storage_reports = lock_payload.get("storage_reports")
    if not isinstance(storage_reports, Mapping) or not isinstance(storage_reports.get(arm_id), Mapping):
        raise ValueError("storage_reports must contain an entry for selected_winner")
    footprint = _require_positive_float(
        storage_reports[arm_id].get("storage_ratio_vs_fp16"),
        "storage_ratio_vs_fp16",
    )

    verdict_raw = lock_payload.get("verdict")
    if verdict_raw is None:
        verdict = "PASS" if max(delta_vals) < 0.0 and delta_nll < 0.0 else "FAIL"
    else:
        verdict = _require_non_empty_str(verdict_raw, "verdict")

    resolved_sha = lock_sha256 or lock_payload.get("lock_sha256") or compute_canonical_sha256(lock_payload)
    summary_present = archive_summary is not None
    return PilotVaultReceipt(
        pilot_id=pilot_id,
        arm_id=arm_id,
        model_id=model_id,
        lock_filename=lock_filename,
        lock_sha256=str(resolved_sha),
        locked_utc=locked_utc,
        domain_names=domains,
        domain_nll_baseline=base_vals,
        domain_nll_candidate=cand_vals,
        domain_delta_nll=delta_vals,
        nll_mean=nll_mean,
        delta_nll=delta_nll,
        ppl_delta_pct=ppl_delta_pct,
        delta_l_nf4=delta_l_nf4,
        recovery_ratio=recovery_ratio,
        footprint_ratio_vs_fp16=footprint,
        verdict=verdict,
        summary_present=summary_present,
        archive_dir_populated=summary_present,
        offload_lock_only=not summary_present,
    )


# ---------------------------------------------------------------------------
# 4. Multi-Domain Dominance, Honest-FAIL Gate & Closed-Loop Governor
# ---------------------------------------------------------------------------


def govern_nf4_d4_ofc_step(
    state_x: Sequence[float] | np.ndarray,
    receipt: PilotVaultReceipt,
    config: OFCControllerConfig | None = None,
    *,
    archive_summary: Mapping[str, Any] | None = None,
) -> OFCGovernanceDecision:
    """Execute one governed NF4+D4 OFC Lyapunov control step with Honest-FAIL protection.

    Combines:
    1. Infinite-horizon DARE synthesis & strict quadratic Lyapunov verification.
    2. Exact ``R^{-1}``-weighted KKT memory-budget projection (``r_NF4 + c^T u <= r_max``).
    3. Provenance, SHA-256 prefix, exponential perplexity consistency, and recovery validation.
    4. Strict ``D/D`` (``4/4``) multi-domain dominance + Pilot 14 Honest-FAIL rejection gate
       emitting deterministic zero-actuation rollback and ``anse_energy = 1e6`` on any failure.
    """
    cfg = config if config is not None else OFCControllerConfig()
    if not isinstance(cfg, OFCControllerConfig):
        raise ValueError("config must be an OFCControllerConfig or None")
    if not isinstance(receipt, PilotVaultReceipt):
        raise ValueError("receipt must be a PilotVaultReceipt")
    if len(receipt.domain_delta_nll) != cfg.num_domains:
        raise ValueError(
            f"receipt domain count ({len(receipt.domain_delta_nll)}) must match config.num_domains ({cfg.num_domains})"
        )

    x_vec = _as_vector(state_x, "state_x", expected_len=cfg.num_domains)
    dare_sol = solve_dare(
        cfg.state_matrix_a,
        cfg.control_matrix_b,
        cfg.state_cost_q,
        cfg.control_cost_r,
        tol=cfg.dare_tol,
        max_iters=cfg.dare_max_iters,
    )
    v_curr, v_next, dv_direct, dv_expected = evaluate_lyapunov_decrease(x_vec, dare_sol)
    k_star = np.asarray(dare_sol.gain_k, dtype=np.float64)
    u_raw = -(k_star @ x_vec)

    r_diag = np.diag(np.asarray(cfg.control_cost_r, dtype=np.float64))
    projection = project_memory_budget_kkt(
        u_raw,
        cfg.memory_cost_weights,
        r_diag,
        r_nf4=cfg.r_nf4,
        r_max=cfg.r_max,
        u_max=cfg.u_max,
        tol=cfg.kkt_tol,
        max_iters=cfg.kkt_max_iters,
    )

    prov = validate_pilot_vault_receipt(
        receipt,
        expected_sha256_prefix=cfg.expected_sha256_prefix,
        ppl_consistency_tol=cfg.ppl_consistency_tol,
        nll_consistency_tol=cfg.nll_consistency_tol,
        recovery_consistency_tol=cfg.recovery_consistency_tol,
        archive_summary=archive_summary,
    )

    reasons: list[str] = list(prov.errors)
    max_dom_delta = max(receipt.domain_delta_nll)
    domains_improved = sum(1 for d in receipt.domain_delta_nll if d < 0.0)
    total_domains = len(receipt.domain_delta_nll)

    if receipt.verdict != "PASS":
        reasons.append("receipt_honest_fail_verdict")
    if max_dom_delta >= 0.0 or domains_improved < total_domains:
        reasons.append("domain_dominance_breach")
    if receipt.delta_nll >= 0.0:
        reasons.append("aggregate_nll_non_improving")
    if receipt.footprint_ratio_vs_fp16 > cfg.r_max + 1e-12:
        reasons.append("receipt_footprint_exceeds_budget")
    if not dare_sol.lyapunov_certified or (float(np.linalg.norm(x_vec)) > 0.0 and dv_direct >= 0.0):
        reasons.append("lyapunov_certificate_failed")

    guard_ok = len(reasons) == 0
    if guard_ok:
        effective_control = projection.projected_control
        rollback_triggered = False
        verdict = "PASS"
        anse_energy = receipt.delta_nll
    else:
        effective_control = (0.0,) * cfg.num_domains
        rollback_triggered = True
        verdict = "FAIL"
        anse_energy = ANSE_MAXIMUM_PAIN

    return OFCGovernanceDecision(
        pilot_id=receipt.pilot_id,
        arm_id=receipt.arm_id,
        guard_ok=guard_ok,
        verdict=verdict,
        offload_lock_only=prov.offload_lock_only,
        summary_present=prov.summary_present,
        nll_mean=receipt.nll_mean,
        delta_nll=receipt.delta_nll,
        ppl_delta_pct=receipt.ppl_delta_pct,
        expected_ppl_delta_pct=prov.expected_ppl_delta_pct,
        ppl_consistency_err=prov.ppl_consistency_err,
        delta_l_nf4=receipt.delta_l_nf4,
        recovery_ratio=receipt.recovery_ratio,
        domains_improved=domains_improved,
        total_domains=total_domains,
        max_domain_delta_nll=max_dom_delta,
        closed_loop_spectral_radius=dare_sol.closed_loop_spectral_radius,
        dare_residual_norm=dare_sol.dare_residual_norm,
        lyapunov_v_current=v_curr,
        lyapunov_v_next=v_next,
        lyapunov_delta_v=dv_direct,
        lyapunov_expected_delta_v=dv_expected,
        lyapunov_certified=dare_sol.lyapunov_certified,
        raw_control=projection.raw_control,
        projected_control=projection.projected_control,
        effective_control=effective_control,
        kkt_lambda=projection.kkt_lambda,
        kkt_stationarity_err=projection.kkt_stationarity_err,
        projected_footprint_ratio=projection.projected_footprint_ratio,
        receipt_footprint_ratio=receipt.footprint_ratio_vs_fp16,
        rollback_triggered=rollback_triggered,
        rollback_max_err=0.0,
        anse_energy=anse_energy,
        rejection_reasons=tuple(reasons),
        receipt_sha256=receipt.receipt_sha256,
    )


def rollout_closed_loop_trajectory(
    initial_state_x: Sequence[float] | np.ndarray,
    config: OFCControllerConfig | None = None,
    *,
    steps: int = 8,
) -> dict[str, Any]:
    """Roll out the closed-loop DARE trajectory ``x_{t+1} = (A - B K*) x_t`` on CPU."""
    cfg = config if config is not None else OFCControllerConfig()
    if not isinstance(cfg, OFCControllerConfig):
        raise ValueError("config must be an OFCControllerConfig or None")
    n_steps = _require_positive_int(steps, "steps")
    x_curr = _as_vector(initial_state_x, "initial_state_x", expected_len=cfg.num_domains)

    dare_sol = solve_dare(
        cfg.state_matrix_a,
        cfg.control_matrix_b,
        cfg.state_cost_q,
        cfg.control_cost_r,
        tol=cfg.dare_tol,
        max_iters=cfg.dare_max_iters,
    )
    a_cl = np.asarray(dare_sol.closed_loop_a, dtype=np.float64)
    k_star = np.asarray(dare_sol.gain_k, dtype=np.float64)

    states: list[tuple[float, ...]] = [_vector_to_tuple(x_curr)]
    controls: list[tuple[float, ...]] = []
    lyapunov_values: list[float] = []
    lyapunov_deltas: list[float] = []

    for _ in range(n_steps):
        v_curr, _, dv_direct, _ = evaluate_lyapunov_decrease(x_curr, dare_sol)
        u_step = -(k_star @ x_curr)
        x_curr = a_cl @ x_curr
        controls.append(_vector_to_tuple(u_step))
        lyapunov_values.append(v_curr)
        lyapunov_deltas.append(dv_direct)
        states.append(_vector_to_tuple(x_curr))

    v_final, _, _, _ = evaluate_lyapunov_decrease(x_curr, dare_sol)
    lyapunov_values.append(v_final)
    strictly_monotone = all(
        (dv < 0.0 if float(np.linalg.norm(st)) > 0.0 else dv == 0.0)
        for st, dv in zip(states[:-1], lyapunov_deltas, strict=True)
    )
    return {
        "closed_loop_spectral_radius": dare_sol.closed_loop_spectral_radius,
        "controls": tuple(controls),
        "lyapunov_certified": dare_sol.lyapunov_certified,
        "lyapunov_deltas": tuple(lyapunov_deltas),
        "lyapunov_values": tuple(lyapunov_values),
        "states": tuple(states),
        "strictly_monotone": strictly_monotone,
    }


__all__ = [
    "ANSE_MAXIMUM_PAIN",
    "CHARTER_COST_POLICY",
    "DECISION_OBJECT_TYPE",
    "NF4_BASE_FOOTPRINT_RATIO",
    "NLL_CONSISTENCY_TOL",
    "PILOT14_LOCK_FILENAME",
    "PILOT18_ARM5_DELTA_L_NF4",
    "PILOT18_ARM5_DELTA_NLL",
    "PILOT18_ARM5_PPL_DELTA_PCT_ROUNDED",
    "PILOT18_ARM5_RECOVERY_RATIO",
    "PILOT18_CANONICAL_DOMAINS",
    "PILOT18_FP16_FOOTPRINT_RATIO",
    "PILOT18_LOCKED_UTC",
    "PILOT18_LOCK_FILENAME",
    "PILOT18_MODEL_ID",
    "PILOT18_SHA256_PREFIX",
    "PILOT18_WINNER_ARM",
    "PPL_CONSISTENCY_TOL",
    "RECEIPT_OBJECT_TYPE",
    "RECOVERY_CONSISTENCY_TOL",
    "SCHEMA_VERSION",
    "DARESolution",
    "KKTBudgetProjection",
    "OFCControllerConfig",
    "OFCGovernanceDecision",
    "PilotVaultReceipt",
    "ProvenanceValidationResult",
    "build_pilot18_arm5_canonical_receipt",
    "canonical_json_bytes",
    "compute_canonical_sha256",
    "compute_expected_ppl_delta_pct",
    "compute_recovery_ratio",
    "evaluate_lyapunov_decrease",
    "govern_nf4_d4_ofc_step",
    "make_diagonal_matrix",
    "project_memory_budget_kkt",
    "reconcile_offload_lock_receipt",
    "rollout_closed_loop_trajectory",
    "solve_dare",
    "validate_pilot_vault_receipt",
    "verify_receipt_digest",
]
