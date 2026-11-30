# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""NEURAL-CTRL-DYN-63 — Reine-Cortex Rank-4 NF4 Hessian Optimal Feedback Controller
with Multi-Domain James-Stein Shrinkage Governor and Honest-FAIL Vault Gate (PILOT14 & PILOT18).

Cleanroom Python 3.11+ standard-library implementation (zero GPU, network, subprocess,
or external numeric dependencies; 0.00 EUR / 0.00 USD charter) providing:

1. Immutable validated rank-4 NF4 residual subspace curvature receipts and Tikhonov-damped
   Hessian OFC configuration (`H_k = diag(h_{k,1}, ..., h_{k,4}) + lambda * I_4`,
   `lambda > 0`, `K >= 3` domains, effective pooled dimension `K * d >= 12 >= 3`).
2. Positive-part multi-domain James-Stein shrinkage in the damped Hessian metric
   `z_k^{JS} = bar{z} + max(0, 1 - ((K - 2) * sigma^2) / ||z_k - bar{z}||_{H_k}^2) * (z_k - bar{z})`
   with zero-dispersion clamping and precision-weighted pooling.
3. Discrete-time Infinite-Horizon Riccati Optimal Feedback Control (OFC) gain synthesis
   `K_OFC = (R + B^T P B)^{-1} B^T P A` solving
   `P = H_JS + A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A`,
   spectral-norm step clipping, and exact discrete-time Lyapunov contraction
   `V(x_{t+1}) - V(x_t) = -x_t^T (H_JS + K_OFC^T R K_OFC) x_t < 0`.
4. Vault admissibility gating verifying exact NLL-to-perplexity identity
   `ppl_rel_pct = 100 * (exp(delta_nll) - 1)`, NF4 quantization recovery ratio
   `rho = (NLL_nf4 - NLL_arm5) / (NLL_nf4 - NLL_fp16)`, Pareto domain unanimity
   (`delta_nll_k < 0` on all `K/K` domains), PILOT14-style Honest-FAIL circuit breaking
   (`u_t = 0` rollback, `anse_energy = 1e6` Maximum Pain), and deterministic in-memory
   SHA-256 summary receipt synthesis remediating absent `pilot18*summary.json` files
   without mutating archive or offload artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

SCHEMA_VERSION: Final[str] = "hivemind.reine_cortex.hessian_ofc_js_governor.v1"
CHARTER_COST_POLICY: Final[str] = "0.00 EUR / 0.00 USD"
ANSE_MAXIMUM_PAIN: Final[float] = 1e6
DEFAULT_SUBSPACE_RANK: Final[int] = 4
DEFAULT_NUM_DOMAINS: Final[int] = 4
MIN_JS_DOMAINS: Final[int] = 3
MIN_JS_EFFECTIVE_DIM: Final[int] = 3

PILOT18_WINNER_ARM: Final[str] = "ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"
PILOT18_LOCK_FILENAME: Final[str] = "pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json"
PILOT14_LOCK_FILENAME: Final[str] = "pilot14_modernbert_base_vault.lock.json"
PILOT18_CANONICAL_DOMAINS: Final[tuple[str, ...]] = (
    "D0_general_prose",
    "D1_python_systems_code",
    "D2_formal_math_lean4",
    "D3_computational_physics",
)

STEP_RECEIPT_OBJECT: Final[str] = "hessian_ofc_js_step_receipt"
ADMISSIBILITY_RECEIPT_OBJECT: Final[str] = "vault_admissibility_receipt"
SUMMARY_RECEIPT_OBJECT: Final[str] = "vault_summary_receipt"
TRAJECTORY_RECEIPT_OBJECT: Final[str] = "ofc_trajectory_receipt"

_HEX_DIGITS: Final[frozenset[str]] = frozenset("0123456789abcdef")

Matrix4 = tuple[tuple[float, ...], ...]
Vector4 = tuple[float, ...]


# ---------------------------------------------------------------------------
# Strict Validation & Canonical SHA-256 Helpers
# ---------------------------------------------------------------------------


def _validate_finite_float(value: object, name: str) -> float:
    """Validate that ``value`` is a real finite number (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return 0.0 if val == 0.0 else val


def _validate_positive_float(value: object, name: str) -> float:
    """Validate that ``value`` is strictly positive and finite."""
    val = _validate_finite_float(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {val!r}")
    return val


def _validate_non_negative_float(value: object, name: str) -> float:
    """Validate that ``value`` is non-negative and finite."""
    val = _validate_finite_float(value, name)
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative, got {val!r}")
    return val


def _validate_int_range(value: object, name: str, *, minimum: int, maximum: int | None = None) -> int:
    """Validate an integer (excluding bool) within ``[minimum, maximum]``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _validate_non_empty_str(value: object, name: str) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_vector(
    values: object,
    name: str,
    *,
    expected_dim: int,
    non_negative: bool = False,
) -> tuple[float, ...]:
    """Validate a fixed-dimension finite real vector."""
    if not isinstance(values, (tuple, list)):
        raise ValueError(f"{name} must be a tuple or list of length {expected_dim}")
    if len(values) != expected_dim:
        raise ValueError(f"{name} must have dimension {expected_dim}, got {len(values)}")
    validator = _validate_non_negative_float if non_negative else _validate_finite_float
    return tuple(validator(v, f"{name}[{idx}]") for idx, v in enumerate(values))


def _validate_square_matrix(
    matrix: object,
    name: str,
    *,
    dim: int,
    require_symmetric_pd: bool = False,
) -> Matrix4:
    """Validate a ``dim x dim`` finite real matrix and optional symmetric PD spectrum."""
    if not isinstance(matrix, (tuple, list)) or len(matrix) != dim:
        raise ValueError(f"{name} must be a {dim}x{dim} matrix")
    rows = tuple(_validate_vector(row, f"{name}[{r}]", expected_dim=dim) for r, row in enumerate(matrix))
    if require_symmetric_pd:
        for i in range(dim):
            for j in range(i + 1, dim):
                if abs(rows[i][j] - rows[j][i]) > 1e-10:
                    raise ValueError(f"{name} must be symmetric within 1e-10")
        eigs = _jacobi_symmetric_eigenvalues(rows)
        if min(eigs) <= 0.0:
            raise ValueError(f"{name} must be strictly positive definite, min_eig={min(eigs):.6e}")
    return rows


def _is_valid_sha256_hex(digest: object) -> bool:
    """Return True iff ``digest`` is a 64-character lowercase hexadecimal SHA-256 string."""
    return isinstance(digest, str) and len(digest) == 64 and all(ch in _HEX_DIGITS for ch in digest)


def make_diagonal_matrix(diag: Sequence[float]) -> Matrix4:
    """Build a square immutable diagonal matrix from a finite real sequence."""
    if not isinstance(diag, (tuple, list)) or len(diag) == 0:
        raise ValueError("diag must be a non-empty tuple or list of finite floats")
    vals = tuple(_validate_finite_float(v, f"diag[{i}]") for i, v in enumerate(diag))
    dim = len(vals)
    return tuple(
        tuple(vals[r] if r == c else 0.0 for c in range(dim))
        for r in range(dim)
    )


def _canonicalize_json_value(value: Any) -> Any:
    """Recursively normalize a Python value for strict canonical sorted JSON."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Canonical JSON forbids non-finite float: {value!r}")
        return 0.0 if value == 0.0 else value
    if isinstance(value, (tuple, list)):
        return [_canonicalize_json_value(item) for item in value]
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Canonical JSON object keys must be str, got {type(key).__name__}")
            normalized[key] = _canonicalize_json_value(item)
        return normalized
    raise ValueError(f"Unsupported value type for canonical JSON: {type(value).__name__}")


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize a mapping into canonical sorted-key UTF-8 JSON bytes."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"payload must be a Mapping, got {type(payload).__name__}")
    normalized = _canonicalize_json_value(payload)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def compute_canonical_sha256(
    payload: Mapping[str, Any],
    *,
    exclude_keys: tuple[str, ...] = (),
) -> str:
    """Compute canonical SHA-256 hex digest over ``payload`` excluding ``exclude_keys``."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"payload must be a Mapping, got {type(payload).__name__}")
    excluded = set(exclude_keys)
    filtered = {k: v for k, v in payload.items() if k not in excluded}
    return hashlib.sha256(canonical_json_bytes(filtered)).hexdigest()


# ---------------------------------------------------------------------------
# Pure-Python Small-Dimension Linear Algebra (Rank d = 4)
# ---------------------------------------------------------------------------


def _vec_dot(u: Sequence[float], v: Sequence[float]) -> float:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2] + u[3] * v[3]


def _vec_norm(u: Sequence[float]) -> float:
    return math.sqrt(max(0.0, u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3]))


def _mat_vec(mat: Matrix4, vec: Sequence[float]) -> tuple[float, ...]:
    v0, v1, v2, v3 = vec[0], vec[1], vec[2], vec[3]
    return tuple(r[0] * v0 + r[1] * v1 + r[2] * v2 + r[3] * v3 for r in mat)


def _quad_form(vec: Sequence[float], mat: Matrix4) -> float:
    return _vec_dot(vec, _mat_vec(mat, vec))


def _mat_transpose(mat: Matrix4) -> Matrix4:
    m0, m1, m2, m3 = mat
    return (
        (m0[0], m1[0], m2[0], m3[0]),
        (m0[1], m1[1], m2[1], m3[1]),
        (m0[2], m1[2], m2[2], m3[2]),
        (m0[3], m1[3], m2[3], m3[3]),
    )


def _mat_mul(left: Matrix4, right: Matrix4) -> Matrix4:
    r0, r1, r2, r3 = right
    return tuple(
        (
            row[0] * r0[0] + row[1] * r1[0] + row[2] * r2[0] + row[3] * r3[0],
            row[0] * r0[1] + row[1] * r1[1] + row[2] * r2[1] + row[3] * r3[1],
            row[0] * r0[2] + row[1] * r1[2] + row[2] * r2[2] + row[3] * r3[2],
            row[0] * r0[3] + row[1] * r1[3] + row[2] * r2[3] + row[3] * r3[3],
        )
        for row in left
    )


def _mat_add(left: Matrix4, right: Matrix4) -> Matrix4:
    return tuple(
        (row_l[0] + row_r[0], row_l[1] + row_r[1], row_l[2] + row_r[2], row_l[3] + row_r[3])
        for row_l, row_r in zip(left, right, strict=True)
    )


def _mat_sub(left: Matrix4, right: Matrix4) -> Matrix4:
    return tuple(
        (row_l[0] - row_r[0], row_l[1] - row_r[1], row_l[2] - row_r[2], row_l[3] - row_r[3])
        for row_l, row_r in zip(left, right, strict=True)
    )


def _mat_symmetrize(mat: Matrix4) -> Matrix4:
    return (
        (mat[0][0], 0.5 * (mat[0][1] + mat[1][0]), 0.5 * (mat[0][2] + mat[2][0]), 0.5 * (mat[0][3] + mat[3][0])),
        (0.5 * (mat[1][0] + mat[0][1]), mat[1][1], 0.5 * (mat[1][2] + mat[2][1]), 0.5 * (mat[1][3] + mat[3][1])),
        (0.5 * (mat[2][0] + mat[0][2]), 0.5 * (mat[2][1] + mat[1][2]), mat[2][2], 0.5 * (mat[2][3] + mat[3][2])),
        (0.5 * (mat[3][0] + mat[0][3]), 0.5 * (mat[3][1] + mat[1][3]), 0.5 * (mat[3][2] + mat[2][3]), mat[3][3]),
    )


def _mat_frobenius_norm(mat: Matrix4) -> float:
    return math.sqrt(max(0.0, sum(v * v for row in mat for v in row)))


def _solve_linear_matrix(coeff: Matrix4, rhs: Matrix4) -> Matrix4:
    """Solve ``coeff @ X = rhs`` via Gaussian elimination with partial pivoting."""
    n = len(coeff)
    m = len(rhs[0])
    aug = [list(coeff[r]) + list(rhs[r]) for r in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-15 or not math.isfinite(pivot_val):
            raise ValueError(f"Singular or non-finite linear system at pivot {col}")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_pivot = 1.0 / pivot_val
        for j in range(col, n + m):
            aug[col][j] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, n + m):
                    aug[r][j] -= factor * aug[col][j]

    return tuple(tuple(0.0 if aug[r][n + c] == 0.0 else aug[r][n + c] for c in range(m)) for r in range(n))


def _jacobi_symmetric_eigenvalues(mat: Matrix4, *, max_sweeps: int = 60, tol: float = 1e-14) -> tuple[float, ...]:
    """Compute exact eigenvalues of a small symmetric matrix via cyclic Jacobi rotations."""
    n = len(mat)
    a = [[0.5 * (mat[r][c] + mat[c][r]) for c in range(n)] for r in range(n)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                val = abs(a[p][q])
                if val > max_off:
                    max_off = val
        if max_off <= tol:
            break
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= tol:
                    continue
                tau = (a[q][q] - a[p][p]) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.hypot(1.0, tau))
                else:
                    t = -1.0 / (-tau + math.hypot(1.0, tau))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p] -= t * apq
                a[q][q] += t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(n):
                    if r == p or r == q:
                        continue
                    arp = a[r][p]
                    arq = a[r][q]
                    nrp = c * arp - s * arq
                    nrq = s * arp + c * arq
                    a[r][p] = nrp
                    a[p][r] = nrp
                    a[r][q] = nrq
                    a[q][r] = nrq
    return tuple(sorted(a[i][i] for i in range(n)))


def _matrix_spectral_norm(mat: Matrix4) -> float:
    """Compute exact spectral norm ``||M||_2 = sqrt(lambda_max(M^T M))``."""
    gram = _mat_mul(_mat_transpose(mat), mat)
    eigs = _jacobi_symmetric_eigenvalues(gram)
    return math.sqrt(max(0.0, eigs[-1]))


# ---------------------------------------------------------------------------
# Immutable Validated Configuration & Receipt Schemas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainCurvatureReceipt:
    """Rank-4 NF4 residual subspace gradient, diagonal curvature, and NLL telemetry for one domain."""

    domain_id: str
    gradient: Vector4
    hessian_diag: Vector4
    nll_nf4: float
    nll_arm5: float
    nll_fp16: float | None = None
    min_eigenvalue_probe: float | None = None
    observed_rank: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain_id", _validate_non_empty_str(self.domain_id, "domain_id"))
        object.__setattr__(
            self,
            "gradient",
            _validate_vector(self.gradient, "gradient", expected_dim=DEFAULT_SUBSPACE_RANK, non_negative=False),
        )
        object.__setattr__(
            self,
            "hessian_diag",
            _validate_vector(self.hessian_diag, "hessian_diag", expected_dim=DEFAULT_SUBSPACE_RANK, non_negative=True),
        )
        object.__setattr__(self, "nll_nf4", _validate_non_negative_float(self.nll_nf4, "nll_nf4"))
        object.__setattr__(self, "nll_arm5", _validate_non_negative_float(self.nll_arm5, "nll_arm5"))
        if self.nll_fp16 is not None:
            object.__setattr__(self, "nll_fp16", _validate_non_negative_float(self.nll_fp16, "nll_fp16"))
        if self.min_eigenvalue_probe is not None:
            object.__setattr__(
                self,
                "min_eigenvalue_probe",
                _validate_finite_float(self.min_eigenvalue_probe, "min_eigenvalue_probe"),
            )
        if self.observed_rank is not None:
            object.__setattr__(
                self,
                "observed_rank",
                _validate_int_range(self.observed_rank, "observed_rank", minimum=0, maximum=DEFAULT_SUBSPACE_RANK),
            )

    @property
    def delta_nll(self) -> float:
        return self.nll_arm5 - self.nll_nf4

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "gradient": list(self.gradient),
            "hessian_diag": list(self.hessian_diag),
            "nll_nf4": self.nll_nf4,
            "nll_arm5": self.nll_arm5,
            "nll_fp16": self.nll_fp16,
            "delta_nll": self.delta_nll,
            "min_eigenvalue_probe": self.min_eigenvalue_probe,
            "observed_rank": self.observed_rank,
        }


@dataclass(frozen=True)
class HessianOFCConfig:
    """Validated configuration enforcing rank d = 4 NF4 subspace, lambda > 0, and K >= 3 JS shrinkage."""

    subspace_rank: int = DEFAULT_SUBSPACE_RANK
    num_domains: int = DEFAULT_NUM_DOMAINS
    tikhonov_lambda: float = 1e-3
    noise_variance_sigma2: float = 1e-2
    dispersion_eps: float = 1e-12
    state_matrix_a: Matrix4 = make_diagonal_matrix((0.95, 0.95, 0.95, 0.95))
    input_matrix_b: Matrix4 = make_diagonal_matrix((1.0, 1.0, 1.0, 1.0))
    control_cost_r: Matrix4 = make_diagonal_matrix((0.5, 0.5, 0.5, 0.5))
    max_step_norm: float = 1.0
    riccati_tol: float = 1e-12
    riccati_max_iters: int = 500
    min_effective_rank: int = DEFAULT_SUBSPACE_RANK
    rank_collapse_tol: float = 1e-9
    indefiniteness_tol: float = 1e-12
    charter_cost_policy: str = CHARTER_COST_POLICY

    def __post_init__(self) -> None:
        rank = _validate_int_range(
            self.subspace_rank,
            "subspace_rank",
            minimum=DEFAULT_SUBSPACE_RANK,
            maximum=DEFAULT_SUBSPACE_RANK,
        )
        k_domains = _validate_int_range(self.num_domains, "num_domains", minimum=MIN_JS_DOMAINS)
        object.__setattr__(self, "subspace_rank", rank)
        object.__setattr__(self, "num_domains", k_domains)
        object.__setattr__(self, "tikhonov_lambda", _validate_positive_float(self.tikhonov_lambda, "tikhonov_lambda"))
        object.__setattr__(
            self,
            "noise_variance_sigma2",
            _validate_positive_float(self.noise_variance_sigma2, "noise_variance_sigma2"),
        )
        object.__setattr__(self, "dispersion_eps", _validate_positive_float(self.dispersion_eps, "dispersion_eps"))
        object.__setattr__(
            self,
            "state_matrix_a",
            _validate_square_matrix(self.state_matrix_a, "state_matrix_a", dim=rank),
        )
        object.__setattr__(
            self,
            "input_matrix_b",
            _validate_square_matrix(self.input_matrix_b, "input_matrix_b", dim=rank),
        )
        object.__setattr__(
            self,
            "control_cost_r",
            _validate_square_matrix(self.control_cost_r, "control_cost_r", dim=rank, require_symmetric_pd=True),
        )
        object.__setattr__(self, "max_step_norm", _validate_positive_float(self.max_step_norm, "max_step_norm"))
        object.__setattr__(self, "riccati_tol", _validate_positive_float(self.riccati_tol, "riccati_tol"))
        object.__setattr__(
            self,
            "riccati_max_iters",
            _validate_int_range(self.riccati_max_iters, "riccati_max_iters", minimum=1),
        )
        object.__setattr__(
            self,
            "min_effective_rank",
            _validate_int_range(self.min_effective_rank, "min_effective_rank", minimum=1, maximum=rank),
        )
        object.__setattr__(
            self,
            "rank_collapse_tol",
            _validate_non_negative_float(self.rank_collapse_tol, "rank_collapse_tol"),
        )
        object.__setattr__(
            self,
            "indefiniteness_tol",
            _validate_non_negative_float(self.indefiniteness_tol, "indefiniteness_tol"),
        )
        if self.charter_cost_policy != CHARTER_COST_POLICY:
            raise ValueError(f"charter_cost_policy must be {CHARTER_COST_POLICY!r}")

    @property
    def effective_js_dimension(self) -> int:
        return self.num_domains * self.subspace_rank

    def to_dict(self) -> dict[str, Any]:
        return {
            "subspace_rank": self.subspace_rank,
            "num_domains": self.num_domains,
            "effective_js_dimension": self.effective_js_dimension,
            "tikhonov_lambda": self.tikhonov_lambda,
            "noise_variance_sigma2": self.noise_variance_sigma2,
            "dispersion_eps": self.dispersion_eps,
            "state_matrix_a": [list(r) for r in self.state_matrix_a],
            "input_matrix_b": [list(r) for r in self.input_matrix_b],
            "control_cost_r": [list(r) for r in self.control_cost_r],
            "max_step_norm": self.max_step_norm,
            "riccati_tol": self.riccati_tol,
            "riccati_max_iters": self.riccati_max_iters,
            "min_effective_rank": self.min_effective_rank,
            "rank_collapse_tol": self.rank_collapse_tol,
            "indefiniteness_tol": self.indefiniteness_tol,
            "charter_cost_policy": self.charter_cost_policy,
        }


@dataclass(frozen=True)
class HessianOFCStepReceipt:
    """Immutable receipt for one multi-domain James-Stein Hessian-norm Riccati OFC step."""

    schema: str
    object_type: str
    charter_cost_policy: str
    subspace_rank: int
    num_domains: int
    effective_js_dimension: int
    domain_ids: tuple[str, ...]
    domain_newton_proposals: tuple[Vector4, ...]
    grand_mean_proposal: Vector4
    domain_js_proposals: tuple[Vector4, ...]
    pooled_js_proposal: Vector4
    shrinkage_factors: tuple[float, ...]
    domain_dispersions_h_sq: tuple[float, ...]
    zero_dispersion_clamped: tuple[bool, ...]
    h_js_diag: Vector4
    h_js_matrix: Matrix4
    riccati_p: Matrix4
    gain_k_ofc: Matrix4
    riccati_residual: float
    riccati_iters: int
    closed_loop_spectral_norm: float
    state_x: Vector4
    raw_control_u: Vector4
    clipped_control_u: Vector4
    clip_scale: float
    step_clipped: bool
    state_next: Vector4
    lyapunov_before: float
    lyapunov_after: float
    lyapunov_delta: float
    lyapunov_exact_rhs: float
    lyapunov_certified: bool
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "charter_cost_policy": self.charter_cost_policy,
            "subspace_rank": self.subspace_rank,
            "num_domains": self.num_domains,
            "effective_js_dimension": self.effective_js_dimension,
            "domain_ids": list(self.domain_ids),
            "domain_newton_proposals": [list(v) for v in self.domain_newton_proposals],
            "grand_mean_proposal": list(self.grand_mean_proposal),
            "domain_js_proposals": [list(v) for v in self.domain_js_proposals],
            "pooled_js_proposal": list(self.pooled_js_proposal),
            "shrinkage_factors": list(self.shrinkage_factors),
            "domain_dispersions_h_sq": list(self.domain_dispersions_h_sq),
            "zero_dispersion_clamped": list(self.zero_dispersion_clamped),
            "h_js_diag": list(self.h_js_diag),
            "h_js_matrix": [list(r) for r in self.h_js_matrix],
            "riccati_p": [list(r) for r in self.riccati_p],
            "gain_k_ofc": [list(r) for r in self.gain_k_ofc],
            "riccati_residual": self.riccati_residual,
            "riccati_iters": self.riccati_iters,
            "closed_loop_spectral_norm": self.closed_loop_spectral_norm,
            "state_x": list(self.state_x),
            "raw_control_u": list(self.raw_control_u),
            "clipped_control_u": list(self.clipped_control_u),
            "clip_scale": self.clip_scale,
            "step_clipped": self.step_clipped,
            "state_next": list(self.state_next),
            "lyapunov_before": self.lyapunov_before,
            "lyapunov_after": self.lyapunov_after,
            "lyapunov_delta": self.lyapunov_delta,
            "lyapunov_exact_rhs": self.lyapunov_exact_rhs,
            "lyapunov_certified": self.lyapunov_certified,
            "receipt_sha256": self.receipt_sha256,
        }


@dataclass(frozen=True)
class OFCTrajectoryReceipt:
    """Immutable receipt certifying multi-step Riccati OFC Lyapunov contraction over d = 4 states."""

    schema: str
    object_type: str
    charter_cost_policy: str
    steps: int
    states: tuple[Vector4, ...]
    controls: tuple[Vector4, ...]
    clip_scales: tuple[float, ...]
    lyapunov_values: tuple[float, ...]
    lyapunov_deltas: tuple[float, ...]
    lyapunov_exact_rhs_values: tuple[float, ...]
    strictly_contracting: bool
    initial_norm: float
    terminal_norm: float
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "charter_cost_policy": self.charter_cost_policy,
            "steps": self.steps,
            "states": [list(v) for v in self.states],
            "controls": [list(v) for v in self.controls],
            "clip_scales": list(self.clip_scales),
            "lyapunov_values": list(self.lyapunov_values),
            "lyapunov_deltas": list(self.lyapunov_deltas),
            "lyapunov_exact_rhs_values": list(self.lyapunov_exact_rhs_values),
            "strictly_contracting": self.strictly_contracting,
            "initial_norm": self.initial_norm,
            "terminal_norm": self.terminal_norm,
            "receipt_sha256": self.receipt_sha256,
        }


@dataclass(frozen=True)
class VaultAdmissibilityReceipt:
    """Immutable vault gate verdict with PILOT14 Honest-FAIL circuit breaking & PILOT18 metrics."""

    schema: str
    object_type: str
    charter_cost_policy: str
    experiment_id: str
    arm_name: str
    lock_filename: str
    verdict: str
    admissible: bool
    rollback_triggered: bool
    rollback_max_err: float
    applied_control_u: Vector4
    nll_nf4_mean: float
    nll_mean: float
    nll_fp16_mean: float | None
    delta_nll: float
    ppl_rel_pct: float
    recovery_ratio: float
    domains_improved: int
    domains_total: int
    pareto_unanimous: bool
    d0_drift_pct: float
    min_observed_rank: int
    curvature_definite: bool
    anse_energy: float
    domain_delta_nlls: tuple[float, ...]
    failure_reasons: tuple[str, ...]
    step_receipt_sha256: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "charter_cost_policy": self.charter_cost_policy,
            "experiment_id": self.experiment_id,
            "arm_name": self.arm_name,
            "lock_filename": self.lock_filename,
            "verdict": self.verdict,
            "admissible": self.admissible,
            "rollback_triggered": self.rollback_triggered,
            "rollback_max_err": self.rollback_max_err,
            "applied_control_u": list(self.applied_control_u),
            "nll_nf4_mean": self.nll_nf4_mean,
            "nll_mean": self.nll_mean,
            "nll_fp16_mean": self.nll_fp16_mean,
            "delta_nll": self.delta_nll,
            "ppl_rel_pct": self.ppl_rel_pct,
            "recovery_ratio": self.recovery_ratio,
            "domains_improved": self.domains_improved,
            "domains_total": self.domains_total,
            "pareto_unanimous": self.pareto_unanimous,
            "d0_drift_pct": self.d0_drift_pct,
            "min_observed_rank": self.min_observed_rank,
            "curvature_definite": self.curvature_definite,
            "anse_energy": self.anse_energy,
            "domain_delta_nlls": list(self.domain_delta_nlls),
            "failure_reasons": list(self.failure_reasons),
            "step_receipt_sha256": self.step_receipt_sha256,
            "receipt_sha256": self.receipt_sha256,
        }


@dataclass(frozen=True)
class VaultSummaryReceipt:
    """In-memory canonical SHA-256 summary receipt remediating absent ``pilot18*summary.json``."""

    schema: str
    object_type: str
    charter_cost_policy: str
    experiment_id: str
    arm_name: str
    lock_filename: str
    vault_lock_sha256: str
    summary_file_absent: bool
    in_memory_synthesized: bool
    verdict: str
    admissible: bool
    nll_mean: float
    delta_nll: float
    ppl_rel_pct: float
    recovery_ratio: float
    recovery_pct: float
    domains_improved: int
    domains_total: int
    pareto_unanimous: bool
    d0_drift_pct: float
    anse_energy: float
    rollback_triggered: bool
    rollback_max_err: float
    applied_control_u: Vector4
    lyapunov_delta: float
    mean_js_shrinkage: float
    step_receipt_sha256: str
    admissibility_receipt_sha256: str
    failure_reasons: tuple[str, ...]
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "charter_cost_policy": self.charter_cost_policy,
            "experiment_id": self.experiment_id,
            "arm_name": self.arm_name,
            "lock_filename": self.lock_filename,
            "vault_lock_sha256": self.vault_lock_sha256,
            "summary_file_absent": self.summary_file_absent,
            "in_memory_synthesized": self.in_memory_synthesized,
            "verdict": self.verdict,
            "admissible": self.admissible,
            "nll_mean": self.nll_mean,
            "delta_nll": self.delta_nll,
            "ppl_rel_pct": self.ppl_rel_pct,
            "recovery_ratio": self.recovery_ratio,
            "recovery_pct": self.recovery_pct,
            "domains_improved": self.domains_improved,
            "domains_total": self.domains_total,
            "pareto_unanimous": self.pareto_unanimous,
            "d0_drift_pct": self.d0_drift_pct,
            "anse_energy": self.anse_energy,
            "rollback_triggered": self.rollback_triggered,
            "rollback_max_err": self.rollback_max_err,
            "applied_control_u": list(self.applied_control_u),
            "lyapunov_delta": self.lyapunov_delta,
            "mean_js_shrinkage": self.mean_js_shrinkage,
            "step_receipt_sha256": self.step_receipt_sha256,
            "admissibility_receipt_sha256": self.admissibility_receipt_sha256,
            "failure_reasons": list(self.failure_reasons),
            "receipt_sha256": self.receipt_sha256,
        }


# ---------------------------------------------------------------------------
# Core Mathematical Operators: James-Stein Shrinkage & Infinite-Horizon DARE
# ---------------------------------------------------------------------------


def compute_hessian_quadratic_risk(
    estimates: Sequence[Sequence[float]],
    truth: Sequence[Sequence[float]],
    hessian_diags: Sequence[Sequence[float]],
    tikhonov_lambda: float,
) -> float:
    """Compute exact multi-domain quadratic Hessian risk ``sum_k ||hat{z}_k - z_k*||_{H_k}^2``."""
    lam = _validate_positive_float(tikhonov_lambda, "tikhonov_lambda")
    if not (isinstance(estimates, (tuple, list)) and isinstance(truth, (tuple, list)) and isinstance(hessian_diags, (tuple, list))):
        raise ValueError("estimates, truth, and hessian_diags must be tuples or lists")
    if not (len(estimates) == len(truth) == len(hessian_diags)) or len(estimates) == 0:
        raise ValueError("estimates, truth, and hessian_diags must be non-empty with identical length")

    total = 0.0
    for k, (est_k, tru_k, h_k) in enumerate(zip(estimates, truth, hessian_diags, strict=True)):
        e_vec = _validate_vector(est_k, f"estimates[{k}]", expected_dim=DEFAULT_SUBSPACE_RANK)
        t_vec = _validate_vector(tru_k, f"truth[{k}]", expected_dim=DEFAULT_SUBSPACE_RANK)
        h_vec = _validate_vector(h_k, f"hessian_diags[{k}]", expected_dim=DEFAULT_SUBSPACE_RANK, non_negative=True)
        for j in range(DEFAULT_SUBSPACE_RANK):
            diff = e_vec[j] - t_vec[j]
            total += (h_vec[j] + lam) * diff * diff
    return total


def solve_infinite_horizon_riccati(
    state_matrix_a: Matrix4,
    input_matrix_b: Matrix4,
    state_cost_q: Matrix4,
    control_cost_r: Matrix4,
    *,
    tol: float = 1e-12,
    max_iters: int = 500,
) -> tuple[Matrix4, Matrix4, float, int]:
    """Solve discrete-time Infinite-Horizon Riccati equation via Joseph-stabilized iteration.

    Solves ``P = Q + A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A`` and returns
    ``(P, K_OFC, residual_frobenius, iterations)`` with ``K_OFC = (R + B^T P B)^{-1} B^T P A``.
    """
    dim = DEFAULT_SUBSPACE_RANK
    a_mat = _validate_square_matrix(state_matrix_a, "state_matrix_a", dim=dim)
    b_mat = _validate_square_matrix(input_matrix_b, "input_matrix_b", dim=dim)
    q_mat = _validate_square_matrix(state_cost_q, "state_cost_q", dim=dim, require_symmetric_pd=True)
    r_mat = _validate_square_matrix(control_cost_r, "control_cost_r", dim=dim, require_symmetric_pd=True)
    tol_val = _validate_positive_float(tol, "tol")
    iters_max = _validate_int_range(max_iters, "max_iters", minimum=1)

    a_t = _mat_transpose(a_mat)
    b_t = _mat_transpose(b_mat)
    p_cur = q_mat
    k_cur = make_diagonal_matrix((0.0, 0.0, 0.0, 0.0))
    converged = False
    used_iters = 0

    for step_idx in range(1, iters_max + 1):
        used_iters = step_idx
        bt_p = _mat_mul(b_t, p_cur)
        s_mat = _mat_symmetrize(_mat_add(r_mat, _mat_mul(bt_p, b_mat)))
        rhs = _mat_mul(bt_p, a_mat)
        k_cur = _solve_linear_matrix(s_mat, rhs)

        # Joseph-stabilized update: P_{m+1} = Q + K^T R K + (A - B K)^T P_m (A - B K)
        a_cl = _mat_sub(a_mat, _mat_mul(b_mat, k_cur))
        kt_r_k = _mat_mul(_mat_transpose(k_cur), _mat_mul(r_mat, k_cur))
        acl_p_acl = _mat_mul(_mat_transpose(a_cl), _mat_mul(p_cur, a_cl))
        p_next = _mat_symmetrize(_mat_add(q_mat, _mat_add(kt_r_k, acl_p_acl)))

        diff_norm = _mat_frobenius_norm(_mat_sub(p_next, p_cur))
        if not math.isfinite(diff_norm) or _mat_frobenius_norm(p_next) > 1e15:
            raise ValueError("Riccati iteration diverged to non-finite or unbounded matrix")
        p_cur = p_next
        if diff_norm <= tol_val:
            converged = True
            break

    # Final gain and exact DARE algebraic residual
    bt_p = _mat_mul(b_t, p_cur)
    s_final = _mat_symmetrize(_mat_add(r_mat, _mat_mul(bt_p, b_mat)))
    bt_p_a = _mat_mul(bt_p, a_mat)
    k_ofc = _solve_linear_matrix(s_final, bt_p_a)
    dare_rhs = _mat_symmetrize(
        _mat_sub(
            _mat_add(q_mat, _mat_mul(a_t, _mat_mul(p_cur, a_mat))),
            _mat_mul(_mat_transpose(bt_p_a), k_ofc),
        )
    )
    residual = _mat_frobenius_norm(_mat_sub(p_cur, dare_rhs))
    if not converged and residual > 1e3 * tol_val:
        raise ValueError(f"Riccati iteration failed to converge within {iters_max} iterations (residual={residual:.3e})")
    return p_cur, k_ofc, residual, used_iters


def _validate_domain_receipts(
    domain_receipts: Sequence[DomainCurvatureReceipt],
    config: HessianOFCConfig,
) -> tuple[DomainCurvatureReceipt, ...]:
    if not isinstance(domain_receipts, (tuple, list)):
        raise ValueError("domain_receipts must be a tuple or list of DomainCurvatureReceipt")
    if len(domain_receipts) != config.num_domains:
        raise ValueError(
            f"Expected {config.num_domains} domain receipts, got {len(domain_receipts)}"
        )
    seen_ids: set[str] = set()
    validated: list[DomainCurvatureReceipt] = []
    for idx, item in enumerate(domain_receipts):
        if not isinstance(item, DomainCurvatureReceipt):
            raise ValueError(f"domain_receipts[{idx}] must be a DomainCurvatureReceipt")
        if item.domain_id in seen_ids:
            raise ValueError(f"Duplicate domain_id detected: {item.domain_id!r}")
        seen_ids.add(item.domain_id)
        validated.append(item)
    return tuple(validated)


def _apply_ofc_control_and_lyapunov(
    state_x: Vector4,
    gain_k_ofc: Matrix4,
    riccati_p: Matrix4,
    h_js_matrix: Matrix4,
    config: HessianOFCConfig,
) -> tuple[Vector4, Vector4, float, bool, Vector4, float, float, float, float, bool, float]:
    """Compute clipped OFC control, next state, spectral norm, and exact Lyapunov contraction."""
    dim = config.subspace_rank
    raw_u = tuple(-v for v in _mat_vec(gain_k_ofc, state_x))
    raw_norm = _vec_norm(raw_u)
    if raw_norm > config.max_step_norm:
        clip_scale = config.max_step_norm / raw_norm
        clipped_u = tuple(clip_scale * v for v in raw_u)
        step_clipped = True
    else:
        clip_scale = 1.0
        clipped_u = raw_u
        step_clipped = False

    ax = _mat_vec(config.state_matrix_a, state_x)
    bu = _mat_vec(config.input_matrix_b, clipped_u)
    state_next = tuple(a_j + b_j for a_j, b_j in zip(ax, bu, strict=True))

    v_before = _quad_form(state_x, riccati_p)
    v_after = _quad_form(state_next, riccati_p)
    v_delta = v_after - v_before

    kt_r_k = _mat_mul(_mat_transpose(gain_k_ofc), _mat_mul(config.control_cost_r, gain_k_ofc))
    lyap_metric = _mat_symmetrize(_mat_add(h_js_matrix, kt_r_k))
    lyap_exact_rhs = -_quad_form(state_x, lyap_metric)

    bk = _mat_mul(config.input_matrix_b, gain_k_ofc)
    a_cl = tuple(
        tuple(config.state_matrix_a[r][c] - clip_scale * bk[r][c] for c in range(dim))
        for r in range(dim)
    )
    cl_spec_norm = _matrix_spectral_norm(a_cl)

    x_norm = _vec_norm(state_x)
    if x_norm == 0.0:
        lyap_certified = abs(v_delta) <= 1e-15 and abs(lyap_exact_rhs) <= 1e-15
    elif not step_clipped:
        lyap_certified = (
            v_delta < 0.0
            and lyap_exact_rhs < 0.0
            and abs(v_delta - lyap_exact_rhs) <= 1e-9 * (1.0 + abs(lyap_exact_rhs))
        )
    else:
        lyap_certified = (
            v_delta < 0.0
            and lyap_exact_rhs < 0.0
            and v_delta <= clip_scale * lyap_exact_rhs + 1e-9 * (1.0 + abs(lyap_exact_rhs))
        )

    return (
        raw_u,
        clipped_u,
        clip_scale,
        step_clipped,
        state_next,
        v_before,
        v_after,
        v_delta,
        lyap_exact_rhs,
        lyap_certified,
        cl_spec_norm,
    )


def compute_james_stein_hessian_norm_step(
    domain_receipts: Sequence[DomainCurvatureReceipt],
    config: HessianOFCConfig | None = None,
    *,
    state_x: Sequence[float] | None = None,
) -> HessianOFCStepReceipt:
    """Compute multi-domain positive-part James-Stein Hessian-norm shrinkage and Riccati OFC step.

    1. Forms Tikhonov-damped diagonal Hessians ``H_k = diag(h_k) + lambda * I_4`` and
       domain Newton-OFC proposals ``z_k = -H_k^{-1} g_k``.
    2. Computes precision-weighted grand mean ``bar{z} = (sum_k H_k)^{-1} sum_k H_k z_k``
       and positive-part James-Stein shrunk proposals
       ``z_k^{JS} = bar{z} + max(0, 1 - ((K - 2) * sigma^2) / ||z_k - bar{z}||_{H_k}^2) * (z_k - bar{z})``
       with zero-dispersion clamping when ``||z_k - bar{z}||_{H_k}^2 <= dispersion_eps``.
    3. Synthesizes Infinite-Horizon Riccati gain ``K_OFC = (R + B^T P B)^{-1} B^T P A``
       solving ``P = H_JS + A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A``, applies
       spectral-norm step clipping, and certifies discrete-time Lyapunov decrease
       ``V(x_{t+1}) - V(x_t) = -x_t^T (H_JS + K_OFC^T R K_OFC) x_t < 0``.
    """
    cfg = config if config is not None else HessianOFCConfig()
    if not isinstance(cfg, HessianOFCConfig):
        raise ValueError("config must be a HessianOFCConfig instance")
    receipts = _validate_domain_receipts(domain_receipts, cfg)
    dim = cfg.subspace_rank
    k_count = len(receipts)

    # 1. Tikhonov-damped diagonal Hessians and domain-wise Newton-OFC proposals z_k = -H_k^{-1} g_k
    damped_hessians: list[Vector4] = []
    newton_proposals: list[Vector4] = []
    for rec in receipts:
        h_k = tuple(h_j + cfg.tikhonov_lambda for h_j in rec.hessian_diag)
        z_k = tuple(-g_j / h_j for g_j, h_j in zip(rec.gradient, h_k, strict=True))
        damped_hessians.append(h_k)
        newton_proposals.append(z_k)

    # 2. Precision-weighted grand mean bar{z}
    sum_h = tuple(math.fsum(h_k[j] for h_k in damped_hessians) for j in range(dim))
    grand_mean = tuple(
        math.fsum(h_k[j] * z_k[j] for h_k, z_k in zip(damped_hessians, newton_proposals, strict=True)) / sum_h[j]
        for j in range(dim)
    )

    # 3. Positive-part James-Stein shrinkage in damped Hessian metric with zero-dispersion clamping
    js_numerator = float(k_count - 2) * cfg.noise_variance_sigma2
    js_proposals: list[Vector4] = []
    shrinkage_factors: list[float] = []
    dispersions_h_sq: list[float] = []
    zero_clamped: list[bool] = []

    for h_k, z_k in zip(damped_hessians, newton_proposals, strict=True):
        diff_k = tuple(z_k[j] - grand_mean[j] for j in range(dim))
        disp_sq = math.fsum(h_k[j] * diff_k[j] * diff_k[j] for j in range(dim))
        if disp_sq <= cfg.dispersion_eps:
            c_k = 0.0
            clamped = True
        else:
            c_k = max(0.0, 1.0 - (js_numerator / disp_sq))
            clamped = c_k == 0.0
        z_js_k = tuple(grand_mean[j] + c_k * diff_k[j] for j in range(dim))
        js_proposals.append(z_js_k)
        shrinkage_factors.append(c_k)
        dispersions_h_sq.append(disp_sq)
        zero_clamped.append(clamped)

    # Precision-weighted pooled JS proposal and shrunk consensus Hessian H_JS
    pooled_js = tuple(
        math.fsum(h_k[j] * z_js_k[j] for h_k, z_js_k in zip(damped_hessians, js_proposals, strict=True)) / sum_h[j]
        for j in range(dim)
    )
    js_weights = tuple(2.0 - c_k for c_k in shrinkage_factors)
    weight_total = math.fsum(js_weights)
    h_js_diag = tuple(
        math.fsum(w_k * h_k[j] for w_k, h_k in zip(js_weights, damped_hessians, strict=True)) / weight_total
        for j in range(dim)
    )
    h_js_matrix = make_diagonal_matrix(h_js_diag)

    # 4. Infinite-Horizon Discrete-Time Riccati OFC gain synthesis
    riccati_p, gain_k_ofc, riccati_res, riccati_iters = solve_infinite_horizon_riccati(
        cfg.state_matrix_a,
        cfg.input_matrix_b,
        h_js_matrix,
        cfg.control_cost_r,
        tol=cfg.riccati_tol,
        max_iters=cfg.riccati_max_iters,
    )

    x_vec = (
        _validate_vector(state_x, "state_x", expected_dim=dim)
        if state_x is not None
        else pooled_js
    )
    (
        raw_u,
        clipped_u,
        clip_scale,
        step_clipped,
        state_next,
        v_before,
        v_after,
        v_delta,
        lyap_exact_rhs,
        lyap_certified,
        cl_spec_norm,
    ) = _apply_ofc_control_and_lyapunov(x_vec, gain_k_ofc, riccati_p, h_js_matrix, cfg)

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "object_type": STEP_RECEIPT_OBJECT,
        "charter_cost_policy": cfg.charter_cost_policy,
        "subspace_rank": dim,
        "num_domains": k_count,
        "effective_js_dimension": k_count * dim,
        "domain_ids": [r.domain_id for r in receipts],
        "domain_newton_proposals": [list(v) for v in newton_proposals],
        "grand_mean_proposal": list(grand_mean),
        "domain_js_proposals": [list(v) for v in js_proposals],
        "pooled_js_proposal": list(pooled_js),
        "shrinkage_factors": shrinkage_factors,
        "domain_dispersions_h_sq": dispersions_h_sq,
        "zero_dispersion_clamped": zero_clamped,
        "h_js_diag": list(h_js_diag),
        "h_js_matrix": [list(r) for r in h_js_matrix],
        "riccati_p": [list(r) for r in riccati_p],
        "gain_k_ofc": [list(r) for r in gain_k_ofc],
        "riccati_residual": riccati_res,
        "riccati_iters": riccati_iters,
        "closed_loop_spectral_norm": cl_spec_norm,
        "state_x": list(x_vec),
        "raw_control_u": list(raw_u),
        "clipped_control_u": list(clipped_u),
        "clip_scale": clip_scale,
        "step_clipped": step_clipped,
        "state_next": list(state_next),
        "lyapunov_before": v_before,
        "lyapunov_after": v_after,
        "lyapunov_delta": v_delta,
        "lyapunov_exact_rhs": lyap_exact_rhs,
        "lyapunov_certified": lyap_certified,
    }
    digest = compute_canonical_sha256(payload)

    return HessianOFCStepReceipt(
        schema=SCHEMA_VERSION,
        object_type=STEP_RECEIPT_OBJECT,
        charter_cost_policy=cfg.charter_cost_policy,
        subspace_rank=dim,
        num_domains=k_count,
        effective_js_dimension=k_count * dim,
        domain_ids=tuple(r.domain_id for r in receipts),
        domain_newton_proposals=tuple(newton_proposals),
        grand_mean_proposal=grand_mean,
        domain_js_proposals=tuple(js_proposals),
        pooled_js_proposal=pooled_js,
        shrinkage_factors=tuple(shrinkage_factors),
        domain_dispersions_h_sq=tuple(dispersions_h_sq),
        zero_dispersion_clamped=tuple(zero_clamped),
        h_js_diag=h_js_diag,
        h_js_matrix=h_js_matrix,
        riccati_p=riccati_p,
        gain_k_ofc=gain_k_ofc,
        riccati_residual=riccati_res,
        riccati_iters=riccati_iters,
        closed_loop_spectral_norm=cl_spec_norm,
        state_x=x_vec,
        raw_control_u=raw_u,
        clipped_control_u=clipped_u,
        clip_scale=clip_scale,
        step_clipped=step_clipped,
        state_next=state_next,
        lyapunov_before=v_before,
        lyapunov_after=v_after,
        lyapunov_delta=v_delta,
        lyapunov_exact_rhs=lyap_exact_rhs,
        lyapunov_certified=lyap_certified,
        receipt_sha256=digest,
    )


def rollout_ofc_trajectory(
    initial_state: Sequence[float],
    step_receipt: HessianOFCStepReceipt,
    config: HessianOFCConfig | None = None,
    *,
    steps: int = 8,
) -> OFCTrajectoryReceipt:
    """Roll out discrete-time Riccati OFC dynamics certifying monotonic Lyapunov contraction."""
    cfg = config if config is not None else HessianOFCConfig()
    if not isinstance(cfg, HessianOFCConfig):
        raise ValueError("config must be a HessianOFCConfig instance")
    if not isinstance(step_receipt, HessianOFCStepReceipt):
        raise ValueError("step_receipt must be a HessianOFCStepReceipt instance")
    num_steps = _validate_int_range(steps, "steps", minimum=1)
    x_cur = _validate_vector(initial_state, "initial_state", expected_dim=cfg.subspace_rank)

    states: list[Vector4] = [x_cur]
    controls: list[Vector4] = []
    clip_scales: list[float] = []
    lyap_vals: list[float] = [_quad_form(x_cur, step_receipt.riccati_p)]
    lyap_deltas: list[float] = []
    lyap_rhs_vals: list[float] = []
    all_contracting = True

    for _ in range(num_steps):
        (
            _raw_u,
            clipped_u,
            clip_scale,
            _step_clipped,
            x_next,
            _v_before,
            v_after,
            v_delta,
            lyap_rhs,
            certified,
            _cl_norm,
        ) = _apply_ofc_control_and_lyapunov(
            x_cur,
            step_receipt.gain_k_ofc,
            step_receipt.riccati_p,
            step_receipt.h_js_matrix,
            cfg,
        )
        controls.append(clipped_u)
        clip_scales.append(clip_scale)
        states.append(x_next)
        lyap_vals.append(v_after)
        lyap_deltas.append(v_delta)
        lyap_rhs_vals.append(lyap_rhs)
        if not certified:
            all_contracting = False
        x_cur = x_next

    init_norm = _vec_norm(states[0])
    term_norm = _vec_norm(states[-1])
    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "object_type": TRAJECTORY_RECEIPT_OBJECT,
        "charter_cost_policy": cfg.charter_cost_policy,
        "steps": num_steps,
        "states": [list(v) for v in states],
        "controls": [list(v) for v in controls],
        "clip_scales": clip_scales,
        "lyapunov_values": lyap_vals,
        "lyapunov_deltas": lyap_deltas,
        "lyapunov_exact_rhs_values": lyap_rhs_vals,
        "strictly_contracting": all_contracting,
        "initial_norm": init_norm,
        "terminal_norm": term_norm,
    }
    digest = compute_canonical_sha256(payload)
    return OFCTrajectoryReceipt(
        schema=SCHEMA_VERSION,
        object_type=TRAJECTORY_RECEIPT_OBJECT,
        charter_cost_policy=cfg.charter_cost_policy,
        steps=num_steps,
        states=tuple(states),
        controls=tuple(controls),
        clip_scales=tuple(clip_scales),
        lyapunov_values=tuple(lyap_vals),
        lyapunov_deltas=tuple(lyap_deltas),
        lyapunov_exact_rhs_values=tuple(lyap_rhs_vals),
        strictly_contracting=all_contracting,
        initial_norm=init_norm,
        terminal_norm=term_norm,
        receipt_sha256=digest,
    )


# ---------------------------------------------------------------------------
# Vault Admissibility Gate & In-Memory Summary Receipt Synthesis
# ---------------------------------------------------------------------------


def evaluate_vault_admissibility(
    domain_receipts: Sequence[DomainCurvatureReceipt],
    step_receipt: HessianOFCStepReceipt,
    config: HessianOFCConfig | None = None,
    *,
    experiment_id: str = "PILOT18-QWEN25-15B-NF4-D4-OFC",
    arm_name: str = PILOT18_WINNER_ARM,
    lock_filename: str = PILOT18_LOCK_FILENAME,
    raw_curvature_eigs: Sequence[float] | None = None,
) -> VaultAdmissibilityReceipt:
    """Evaluate vault admissibility with exact NLL/PPL/recovery identities and Honest-FAIL circuit breaker.

    Triggers fail-closed Honest-FAIL rollback (``applied_control_u = (0, 0, 0, 0)``,
    ``anse_energy = 1e6`` Maximum Pain, ``rollback_max_err = 0.0``) whenever any of the
    following holds:
      - Negative/indefinite curvature probe eigenvalue (``< -indefiniteness_tol``),
      - Curvature rank collapse (effective rank ``< config.min_effective_rank``),
      - Cross-domain NLL regression (not all ``K/K`` domains satisfy ``delta_nll_k < 0``),
      - Non-negative aggregate ``delta_nll >= 0.0``, or
      - Uncertified OFC discrete-time Lyapunov contractivity.
    """
    cfg = config if config is not None else HessianOFCConfig()
    if not isinstance(cfg, HessianOFCConfig):
        raise ValueError("config must be a HessianOFCConfig instance")
    if not isinstance(step_receipt, HessianOFCStepReceipt):
        raise ValueError("step_receipt must be a HessianOFCStepReceipt instance")
    receipts = _validate_domain_receipts(domain_receipts, cfg)
    exp_id = _validate_non_empty_str(experiment_id, "experiment_id")
    arm = _validate_non_empty_str(arm_name, "arm_name")
    lock_name = _validate_non_empty_str(lock_filename, "lock_filename")

    if raw_curvature_eigs is not None:
        if not isinstance(raw_curvature_eigs, (tuple, list)) or len(raw_curvature_eigs) == 0:
            raise ValueError("raw_curvature_eigs must be a non-empty tuple or list of finite floats")
        validated_raw_eigs = tuple(
            _validate_finite_float(ev, f"raw_curvature_eigs[{i}]") for i, ev in enumerate(raw_curvature_eigs)
        )
    else:
        validated_raw_eigs = ()

    k_count = len(receipts)
    nll_nf4_mean = math.fsum(r.nll_nf4 for r in receipts) / k_count
    nll_arm5_mean = math.fsum(r.nll_arm5 for r in receipts) / k_count
    delta_nll = nll_arm5_mean - nll_nf4_mean
    ppl_rel_pct = 100.0 * math.expm1(delta_nll)

    if all(r.nll_fp16 is not None for r in receipts):
        nll_fp16_mean: float | None = math.fsum(float(r.nll_fp16) for r in receipts if r.nll_fp16 is not None) / k_count
        quant_gap = nll_nf4_mean - nll_fp16_mean
        recovery_ratio = (nll_nf4_mean - nll_arm5_mean) / quant_gap if quant_gap > 0.0 else 0.0
    else:
        nll_fp16_mean = None
        recovery_ratio = 0.0

    domain_deltas = tuple(r.delta_nll for r in receipts)
    domains_improved = sum(1 for d in domain_deltas if d < 0.0)
    pareto_unanimous = domains_improved == k_count

    d0_base = receipts[0].nll_nf4
    d0_delta = domain_deltas[0]
    if d0_base > 0.0:
        d0_drift_pct = 100.0 * (d0_delta / d0_base)
    elif d0_delta == 0.0:
        d0_drift_pct = 0.0
    else:
        d0_drift_pct = 100.0 if d0_delta > 0.0 else -100.0

    failure_reasons: list[str] = []

    # 1. Curvature definiteness check
    indefinite_probe = any(
        r.min_eigenvalue_probe is not None and r.min_eigenvalue_probe < -cfg.indefiniteness_tol
        for r in receipts
    )
    indefinite_raw = any(ev < -cfg.indefiniteness_tol for ev in validated_raw_eigs)
    curvature_definite = not (indefinite_probe or indefinite_raw)
    if not curvature_definite:
        failure_reasons.append("curvature_indefiniteness")

    # 2. Rank-collapse check across all domains
    domain_ranks = tuple(
        r.observed_rank
        if r.observed_rank is not None
        else sum(1 for h in r.hessian_diag if h > cfg.rank_collapse_tol)
        for r in receipts
    )
    min_observed_rank = min(domain_ranks)
    if min_observed_rank < cfg.min_effective_rank:
        failure_reasons.append("rank_collapse")

    # 3. Pareto domain unanimity & aggregate NLL improvement check
    if not pareto_unanimous:
        failure_reasons.append("cross_domain_regression")
    if delta_nll >= 0.0:
        failure_reasons.append("aggregate_nll_regression")

    # 4. Riccati OFC Lyapunov certification check
    if not step_receipt.lyapunov_certified:
        failure_reasons.append("lyapunov_contractivity_breach")

    admissible = len(failure_reasons) == 0
    if admissible:
        verdict = "PASS"
        rollback_triggered = False
        applied_control_u = step_receipt.clipped_control_u
        anse_energy = delta_nll
    else:
        verdict = "FAIL"
        rollback_triggered = True
        applied_control_u = (0.0, 0.0, 0.0, 0.0)
        anse_energy = ANSE_MAXIMUM_PAIN

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "object_type": ADMISSIBILITY_RECEIPT_OBJECT,
        "charter_cost_policy": cfg.charter_cost_policy,
        "experiment_id": exp_id,
        "arm_name": arm,
        "lock_filename": lock_name,
        "verdict": verdict,
        "admissible": admissible,
        "rollback_triggered": rollback_triggered,
        "rollback_max_err": 0.0,
        "applied_control_u": list(applied_control_u),
        "nll_nf4_mean": nll_nf4_mean,
        "nll_mean": nll_arm5_mean,
        "nll_fp16_mean": nll_fp16_mean,
        "delta_nll": delta_nll,
        "ppl_rel_pct": ppl_rel_pct,
        "recovery_ratio": recovery_ratio,
        "domains_improved": domains_improved,
        "domains_total": k_count,
        "pareto_unanimous": pareto_unanimous,
        "d0_drift_pct": d0_drift_pct,
        "min_observed_rank": min_observed_rank,
        "curvature_definite": curvature_definite,
        "anse_energy": anse_energy,
        "domain_delta_nlls": list(domain_deltas),
        "failure_reasons": list(failure_reasons),
        "step_receipt_sha256": step_receipt.receipt_sha256,
    }
    digest = compute_canonical_sha256(payload)

    return VaultAdmissibilityReceipt(
        schema=SCHEMA_VERSION,
        object_type=ADMISSIBILITY_RECEIPT_OBJECT,
        charter_cost_policy=cfg.charter_cost_policy,
        experiment_id=exp_id,
        arm_name=arm,
        lock_filename=lock_name,
        verdict=verdict,
        admissible=admissible,
        rollback_triggered=rollback_triggered,
        rollback_max_err=0.0,
        applied_control_u=applied_control_u,
        nll_nf4_mean=nll_nf4_mean,
        nll_mean=nll_arm5_mean,
        nll_fp16_mean=nll_fp16_mean,
        delta_nll=delta_nll,
        ppl_rel_pct=ppl_rel_pct,
        recovery_ratio=recovery_ratio,
        domains_improved=domains_improved,
        domains_total=k_count,
        pareto_unanimous=pareto_unanimous,
        d0_drift_pct=d0_drift_pct,
        min_observed_rank=min_observed_rank,
        curvature_definite=curvature_definite,
        anse_energy=anse_energy,
        domain_delta_nlls=domain_deltas,
        failure_reasons=tuple(failure_reasons),
        step_receipt_sha256=step_receipt.receipt_sha256,
        receipt_sha256=digest,
    )


def synthesize_vault_summary_receipt(
    admissibility: VaultAdmissibilityReceipt,
    step_receipt: HessianOFCStepReceipt,
    *,
    vault_lock_sha256: str | None = None,
    summary_file_absent: bool = True,
) -> VaultSummaryReceipt:
    """Synthesize a deterministic in-memory SHA-256 summary receipt without mutating disk artifacts.

    Remediates absent ``pilot18*summary.json`` observability cleanly while cross-binding
    both step and admissibility SHA-256 digests.
    """
    if not isinstance(admissibility, VaultAdmissibilityReceipt):
        raise ValueError("admissibility must be a VaultAdmissibilityReceipt instance")
    if not isinstance(step_receipt, HessianOFCStepReceipt):
        raise ValueError("step_receipt must be a HessianOFCStepReceipt instance")
    if not isinstance(summary_file_absent, bool):
        raise ValueError("summary_file_absent must be a bool")
    if not verify_receipt_digest(step_receipt):
        raise ValueError("step_receipt failed integrity verification")
    if not verify_receipt_digest(admissibility):
        raise ValueError("admissibility receipt failed integrity verification")
    if admissibility.step_receipt_sha256 != step_receipt.receipt_sha256:
        raise ValueError("admissibility receipt is not bound to step_receipt_sha256")

    if vault_lock_sha256 is not None:
        lock_sha = _validate_non_empty_str(vault_lock_sha256, "vault_lock_sha256")
    else:
        lock_sha = compute_canonical_sha256(
            {
                "lock_filename": admissibility.lock_filename,
                "step_receipt_sha256": step_receipt.receipt_sha256,
                "admissibility_receipt_sha256": admissibility.receipt_sha256,
            }
        )

    mean_shrinkage = math.fsum(step_receipt.shrinkage_factors) / len(step_receipt.shrinkage_factors)
    recovery_pct = 100.0 * admissibility.recovery_ratio

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "object_type": SUMMARY_RECEIPT_OBJECT,
        "charter_cost_policy": admissibility.charter_cost_policy,
        "experiment_id": admissibility.experiment_id,
        "arm_name": admissibility.arm_name,
        "lock_filename": admissibility.lock_filename,
        "vault_lock_sha256": lock_sha,
        "summary_file_absent": summary_file_absent,
        "in_memory_synthesized": True,
        "verdict": admissibility.verdict,
        "admissible": admissibility.admissible,
        "nll_mean": admissibility.nll_mean,
        "delta_nll": admissibility.delta_nll,
        "ppl_rel_pct": admissibility.ppl_rel_pct,
        "recovery_ratio": admissibility.recovery_ratio,
        "recovery_pct": recovery_pct,
        "domains_improved": admissibility.domains_improved,
        "domains_total": admissibility.domains_total,
        "pareto_unanimous": admissibility.pareto_unanimous,
        "d0_drift_pct": admissibility.d0_drift_pct,
        "anse_energy": admissibility.anse_energy,
        "rollback_triggered": admissibility.rollback_triggered,
        "rollback_max_err": admissibility.rollback_max_err,
        "applied_control_u": list(admissibility.applied_control_u),
        "lyapunov_delta": step_receipt.lyapunov_delta,
        "mean_js_shrinkage": mean_shrinkage,
        "step_receipt_sha256": step_receipt.receipt_sha256,
        "admissibility_receipt_sha256": admissibility.receipt_sha256,
        "failure_reasons": list(admissibility.failure_reasons),
    }
    digest = compute_canonical_sha256(payload)

    return VaultSummaryReceipt(
        schema=SCHEMA_VERSION,
        object_type=SUMMARY_RECEIPT_OBJECT,
        charter_cost_policy=admissibility.charter_cost_policy,
        experiment_id=admissibility.experiment_id,
        arm_name=admissibility.arm_name,
        lock_filename=admissibility.lock_filename,
        vault_lock_sha256=lock_sha,
        summary_file_absent=summary_file_absent,
        in_memory_synthesized=True,
        verdict=admissibility.verdict,
        admissible=admissibility.admissible,
        nll_mean=admissibility.nll_mean,
        delta_nll=admissibility.delta_nll,
        ppl_rel_pct=admissibility.ppl_rel_pct,
        recovery_ratio=admissibility.recovery_ratio,
        recovery_pct=recovery_pct,
        domains_improved=admissibility.domains_improved,
        domains_total=admissibility.domains_total,
        pareto_unanimous=admissibility.pareto_unanimous,
        d0_drift_pct=admissibility.d0_drift_pct,
        anse_energy=admissibility.anse_energy,
        rollback_triggered=admissibility.rollback_triggered,
        rollback_max_err=admissibility.rollback_max_err,
        applied_control_u=admissibility.applied_control_u,
        lyapunov_delta=step_receipt.lyapunov_delta,
        mean_js_shrinkage=mean_shrinkage,
        step_receipt_sha256=step_receipt.receipt_sha256,
        admissibility_receipt_sha256=admissibility.receipt_sha256,
        failure_reasons=admissibility.failure_reasons,
        receipt_sha256=digest,
    )


def verify_receipt_digest(
    receipt: HessianOFCStepReceipt | OFCTrajectoryReceipt | VaultAdmissibilityReceipt | VaultSummaryReceipt | Mapping[str, Any],
) -> bool:
    """Verify canonical SHA-256 provenance digest and anti-forgery semantic invariants."""
    if isinstance(
        receipt,
        (HessianOFCStepReceipt, OFCTrajectoryReceipt, VaultAdmissibilityReceipt, VaultSummaryReceipt),
    ):
        payload: Mapping[str, Any] = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        payload = receipt
    else:
        return False

    digest = payload.get("receipt_sha256")
    if not _is_valid_sha256_hex(digest):
        return False
    if payload.get("schema") != SCHEMA_VERSION:
        return False
    if payload.get("charter_cost_policy") != CHARTER_COST_POLICY:
        return False

    try:
        expected = compute_canonical_sha256(payload, exclude_keys=("receipt_sha256",))
    except ValueError:
        return False
    if expected != digest:
        return False

    obj_type = payload.get("object_type")
    if obj_type == STEP_RECEIPT_OBJECT:
        lyap_cert = payload.get("lyapunov_certified")
        lyap_before = payload.get("lyapunov_before")
        lyap_delta = payload.get("lyapunov_delta")
        if not isinstance(lyap_cert, bool):
            return False
        if lyap_cert and isinstance(lyap_before, (int, float)) and lyap_before > 0.0:
            if not (isinstance(lyap_delta, (int, float)) and lyap_delta < 0.0):
                return False
        return True

    if obj_type == TRAJECTORY_RECEIPT_OBJECT:
        return isinstance(payload.get("strictly_contracting"), bool)

    if obj_type in (ADMISSIBILITY_RECEIPT_OBJECT, SUMMARY_RECEIPT_OBJECT):
        verdict = payload.get("verdict")
        admissible = payload.get("admissible")
        rollback_triggered = payload.get("rollback_triggered")
        applied_u = payload.get("applied_control_u")
        delta_nll = payload.get("delta_nll")
        ppl_rel_pct = payload.get("ppl_rel_pct")
        anse_energy = payload.get("anse_energy")
        pareto_unanimous = payload.get("pareto_unanimous")

        if not (
            isinstance(admissible, bool)
            and isinstance(rollback_triggered, bool)
            and isinstance(pareto_unanimous, bool)
            and isinstance(delta_nll, (int, float))
            and not isinstance(delta_nll, bool)
            and isinstance(ppl_rel_pct, (int, float))
            and not isinstance(ppl_rel_pct, bool)
            and isinstance(anse_energy, (int, float))
            and not isinstance(anse_energy, bool)
            and isinstance(applied_u, list)
            and len(applied_u) == DEFAULT_SUBSPACE_RANK
        ):
            return False

        expected_ppl = 100.0 * math.expm1(float(delta_nll))
        if abs(float(ppl_rel_pct) - expected_ppl) > 1e-8:
            return False

        if verdict == "PASS":
            return (
                admissible is True
                and rollback_triggered is False
                and pareto_unanimous is True
                and float(delta_nll) < 0.0
                and float(anse_energy) < 0.0
            )
        if verdict == "FAIL":
            return (
                admissible is False
                and rollback_triggered is True
                and float(anse_energy) == ANSE_MAXIMUM_PAIN
                and all(v == 0.0 for v in applied_u)
            )
        return False

    return False
