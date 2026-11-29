# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pareto-Barrier James-Stein Optimal Feedback Controller (NEURAL-CTRL-DYN-56).

Cleanroom pure-Python 3.11+ implementation coupling:

1. **Positive-Part Precision-Weighted James-Stein Multi-Domain Estimation**
   (:func:`estimate_james_stein_multidomain`, :func:`estimate_domain_statistics_from_samples`):
   Supports ``p >= 3`` domains (fixed prior target, ``df = p - 2``) and ``p >= 4``
   domains (Empirical-Bayes precision-weighted grand mean, ``df = p - 3``, matching
   the 4-domain ``PILOT18`` evaluation layout) with explicit ``p < 3`` boundary
   inactivation, zero-variance / zero-dispersion collinearity guards, and analytical
   Stein Unbiased Risk Estimate (SURE) reduction diagnostics.
2. **Backward Discrete-Time Riccati Recursion & Optimal Feedback Control (OFC)**
   (:func:`solve_discrete_riccati_ofc`, :func:`compute_quantization_recovery_ratio`,
   :func:`compute_perplexity_delta_rel`):
   Computes exact Joseph-stabilized discrete-time Riccati cost-to-go matrices ``P_t``
   and optimal feedback laws ``u_t* = -K_t x_t`` coupled with ``NF4+D4`` quantization
   footprint budget scaling (``footprint_ratio <= 0.30x`` FP16 reference),
   quantization recovery ratio ``eta_rec``, and exact perplexity delta conversion
   ``exp(dNLL) - 1``.
3. **Closed-Form Control Barrier Function (CBF) Active-Set Safety Filter**
   (:func:`project_cbf_active_set`):
   Solves the strictly convex minimum-norm projection onto joint linear safety
   barriers (``D0 <= 0.0`` anchor-drift guard, ``dECE <= 0.0`` calibration guard,
   and ``max_d dNLL_d <= 0.0`` domain-uniformity guard) using exact KKT primal-dual
   active-set pivoting to rescue marginal anchor drift into zero-rollback
   (``rollback = 0.0``) feasibility while mathematically intercepting ``PILOT14``-class
   calibration/anchor-drift decoupling with deterministic ``rollback = 0.0`` abort.
4. **Deterministic SHA-256 Vault Receipt Synthesizer**
   (:func:`synthesize_vault_receipt_from_offload`, :func:`verify_vault_receipt`):
   Verifies and locks summary-less ``pilots_offload`` raw arm telemetry (e.g.,
   ``PILOT18`` lock ``sha 57ec031a`` without ``summary.json``) into canonical
   immutable SHA-256 audit records under the ``0.00 EUR / 0.00 USD`` charter.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

CONTROLLER_SCHEMA: str = "hivemind.pareto_js_ofc_controller/1"
VAULT_RECEIPT_OBJECT: str = "hivemind.pareto_js_ofc_vault_receipt"
CONTROL_CYCLE_OBJECT: str = "hivemind.pareto_js_ofc_control_cycle"
CHARTER_COST_POLICY: str = "0.00 EUR / 0.00 USD"

ANSE_MAXIMUM_PAIN: float = 1e6
DEFAULT_MAX_FOOTPRINT_RATIO: float = 0.30
DEFAULT_MAX_ANCHOR_DRIFT: float = 0.0
DEFAULT_MAX_ECE_DELTA: float = 0.0
DEFAULT_MAX_DOMAIN_DNLL: float = 0.0
DEFAULT_DISPERSION_EPS: float = 1e-12
DEFAULT_VARIANCE_FLOOR: float = 1e-12
DEFAULT_FEASIBILITY_TOL: float = 1e-9
DEFAULT_PIVOT_TOL: float = 1e-12
DEFAULT_MAX_ACTIVE_SET_ITERS: int = 64
DEFAULT_ANSE_DRIFT_PENALTY: float = 0.05

PILOT18_CANONICAL_DOMAINS: tuple[str, ...] = (
    "D0_general_prose",
    "D1_python_systems_code",
    "D2_formal_math_lean4",
    "D3_computational_physics",
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]


# ---------------------------------------------------------------------------
# 1. Pure-Python Validation & Deterministic Linear Algebra Primitives
# ---------------------------------------------------------------------------


def _require_finite_float(value: Any, name: str) -> float:
    """Validate that ``value`` is a real, non-boolean finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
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


def _require_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is a strictly positive integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return value


def _to_vector(values: Sequence[float], name: str) -> Vector:
    """Convert a non-empty sequence into a validated finite float tuple."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    if len(values) == 0:
        raise ValueError(f"{name} must be non-empty")
    return tuple(_require_finite_float(v, f"{name}[{idx}]") for idx, v in enumerate(values))


def _to_matrix(rows: Sequence[Sequence[float]], name: str) -> Matrix:
    """Convert a non-empty rectangular 2D sequence into a validated float matrix."""
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or len(rows) == 0:
        raise ValueError(f"{name} must be a non-empty 2D sequence")
    parsed: list[Vector] = []
    width: int | None = None
    for r_idx, row in enumerate(rows):
        vec = _to_vector(row, f"{name}[{r_idx}]")
        if width is None:
            width = len(vec)
        elif len(vec) != width:
            raise ValueError(f"{name} rows must have equal width ({width} vs {len(vec)})")
        parsed.append(vec)
    return tuple(parsed)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact inner product of two equal-length vectors."""
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _vec_norm(v: Sequence[float]) -> float:
    """Euclidean norm of vector ``v``."""
    return math.sqrt(math.fsum(x * x for x in v))


def _mat_transpose(a: Matrix) -> Matrix:
    """Return transpose ``A^T``."""
    n_cols = len(a[0])
    return tuple(tuple(row[c] for row in a) for c in range(n_cols))


def _mat_vec(a: Matrix, x: Sequence[float]) -> Vector:
    """Matrix-vector product ``A @ x``."""
    return tuple(_dot(row, x) for row in a)


def _mat_mul(a: Matrix, b: Matrix) -> Matrix:
    """Matrix-matrix product ``A @ B``."""
    b_t = _mat_transpose(b)
    return tuple(tuple(_dot(row_a, col_b) for col_b in b_t) for row_a in a)


def _mat_add(a: Matrix, b: Matrix) -> Matrix:
    """Elementwise matrix sum ``A + B``."""
    return tuple(
        tuple(x + y for x, y in zip(ra, rb, strict=True))
        for ra, rb in zip(a, b, strict=True)
    )


def _mat_sub(a: Matrix, b: Matrix) -> Matrix:
    """Elementwise matrix difference ``A - B``."""
    return tuple(
        tuple(x - y for x, y in zip(ra, rb, strict=True))
        for ra, rb in zip(a, b, strict=True)
    )


def _symmetrize(a: Matrix) -> Matrix:
    """Enforce exact symmetry ``0.5 * (A + A^T)``."""
    n = len(a)
    return tuple(tuple(0.5 * (a[i][j] + a[j][i]) for j in range(n)) for i in range(n))


def _is_symmetric(a: Matrix, tol: float = 1e-8) -> bool:
    """Return True iff square matrix ``a`` is symmetric within ``tol``."""
    n = len(a)
    if n != len(a[0]):
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if abs(a[i][j] - a[j][i]) > tol:
                return False
    return True


def _quad_form(x: Sequence[float], q: Matrix) -> float:
    """Compute quadratic form ``x^T Q x``."""
    return _dot(x, _mat_vec(q, x))


def _cholesky_is_pd(a: Matrix, tol: float = 1e-12) -> bool:
    """Return True iff symmetric matrix ``a`` is strictly positive definite."""
    n = len(a)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            acc = a[i][j] - math.fsum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if acc <= tol:
                    return False
                lower[i][j] = math.sqrt(acc)
            else:
                lower[i][j] = acc / lower[j][j]
    return True


def _is_psd(a: Matrix, jitter: float = 1e-10) -> bool:
    """Return True iff symmetric matrix ``a`` is positive semi-definite."""
    n = len(a)
    shifted = tuple(
        tuple(a[i][j] + (jitter if i == j else 0.0) for j in range(n))
        for i in range(n)
    )
    return _cholesky_is_pd(shifted, tol=0.0)


def _solve_linear_system(a: Matrix, b_cols: Sequence[Sequence[float]], pivot_tol: float = DEFAULT_PIVOT_TOL) -> Matrix | None:
    """Solve ``A X = B`` via Gaussian elimination with partial pivoting.

    Returns ``None`` if ``A`` is singular within ``pivot_tol``.
    """
    n = len(a)
    m = len(b_cols)
    aug = [list(a[i]) + [float(b_cols[c][i]) for c in range(m)] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) <= pivot_tol:
            return None
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_pivot = 1.0 / aug[col][col]
        row_c = aug[col]
        for j in range(col, n + m):
            row_c[j] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                row_r = aug[r]
                for j in range(col, n + m):
                    row_r[j] -= factor * row_c[j]

    return tuple(tuple(aug[r][n + c] for c in range(m)) for r in range(n))


def _solve_linear_vector(a: Matrix, rhs: Sequence[float], pivot_tol: float = DEFAULT_PIVOT_TOL) -> Vector | None:
    """Solve ``A x = rhs`` for vector ``x``; returns ``None`` when singular."""
    sol = _solve_linear_system(a, (tuple(rhs),), pivot_tol=pivot_tol)
    if sol is None:
        return None
    return tuple(row[0] for row in sol)


def _validate_json_finite(obj: Any, path: str = "$") -> None:
    """Recursively verify that a JSON-compatible payload contains only finite numbers."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value at {path}: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Mapping key at {path} must be str, got {type(k).__name__}")
            _validate_json_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _validate_json_finite(item, f"{path}[{idx}]")
        return
    raise TypeError(f"Unsupported payload value type at {path}: {type(obj).__name__}")


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize ``payload`` into canonical UTF-8 JSON bytes with strict finite checks."""
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a Mapping")
    _validate_json_finite(payload)
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return encoded.encode("utf-8")


def compute_canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical lowercase 64-hex SHA-256 digest of a JSON mapping."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


# ---------------------------------------------------------------------------
# 2. Configuration & Immutable Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParetoJSOFCConfig:
    """Validated configuration for the Pareto-Barrier James-Stein OFC controller."""

    max_footprint_ratio: float = DEFAULT_MAX_FOOTPRINT_RATIO
    max_anchor_drift: float = DEFAULT_MAX_ANCHOR_DRIFT
    max_ece_delta: float = DEFAULT_MAX_ECE_DELTA
    max_domain_dnll: float = DEFAULT_MAX_DOMAIN_DNLL
    dispersion_eps: float = DEFAULT_DISPERSION_EPS
    variance_floor: float = DEFAULT_VARIANCE_FLOOR
    feasibility_tol: float = DEFAULT_FEASIBILITY_TOL
    max_control_norm: float | None = None
    anse_drift_penalty: float = DEFAULT_ANSE_DRIFT_PENALTY

    def __post_init__(self) -> None:
        ratio = _require_positive_float(self.max_footprint_ratio, "max_footprint_ratio")
        if ratio > 1.0:
            raise ValueError(f"max_footprint_ratio must be <= 1.0, got {ratio!r}")
        _require_finite_float(self.max_anchor_drift, "max_anchor_drift")
        _require_finite_float(self.max_ece_delta, "max_ece_delta")
        _require_finite_float(self.max_domain_dnll, "max_domain_dnll")
        _require_positive_float(self.dispersion_eps, "dispersion_eps")
        _require_positive_float(self.variance_floor, "variance_floor")
        _require_positive_float(self.feasibility_tol, "feasibility_tol")
        if self.max_control_norm is not None:
            _require_positive_float(self.max_control_norm, "max_control_norm")
        penalty = _require_finite_float(self.anse_drift_penalty, "anse_drift_penalty")
        if penalty < 0.0:
            raise ValueError("anse_drift_penalty must be >= 0.0")


@dataclass(frozen=True)
class JamesSteinMultiDomainResult:
    """Output and analytical SURE diagnostics of the James-Stein multi-domain estimator."""

    domain_names: tuple[str, ...]
    num_domains: int
    raw_observations: Vector
    effective_variances: Vector
    precision_weights: Vector
    shrinkage_target: float
    shrinkage_mode: str
    stein_degrees_of_freedom: int
    mahalanobis_dispersion: float
    shrinkage_factor: float
    shrunk_estimates: Vector
    shrinkage_active: bool
    positive_part_clipped: bool
    degenerate_dispersion_guarded: bool
    zero_variance_guarded: bool
    boundary_status: str
    mle_risk: float
    sure_risk: float
    sure_risk_reduction: float
    sure_relative_reduction_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DiscreteRiccatiOFCResult:
    """Backward discrete-time Riccati recursion and NF4+D4 budget-coupled OFC output."""

    horizon: int
    state_dim: int
    control_dim: int
    gain_matrices: tuple[Matrix, ...]
    cost_to_go_matrices: tuple[Matrix, ...]
    nominal_initial_control: Vector
    budget_scaled_initial_control: Vector
    closed_loop_states: tuple[Vector, ...]
    closed_loop_controls: tuple[Vector, ...]
    optimal_value_j0: float
    realized_trajectory_cost: float
    riccati_value_parity_err: float
    footprint_ratio_vs_fp16: float
    max_footprint_ratio: float
    footprint_budget_compliant: bool
    budget_scale_factor: float
    quantization_recovery_ratio: float | None
    quantization_recovery_pct: float | None
    perplexity_delta_rel: float | None
    perplexity_delta_pct: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "state_dim": self.state_dim,
            "control_dim": self.control_dim,
            "nominal_initial_control": list(self.nominal_initial_control),
            "budget_scaled_initial_control": list(self.budget_scaled_initial_control),
            "optimal_value_j0": self.optimal_value_j0,
            "realized_trajectory_cost": self.realized_trajectory_cost,
            "riccati_value_parity_err": self.riccati_value_parity_err,
            "footprint_ratio_vs_fp16": self.footprint_ratio_vs_fp16,
            "max_footprint_ratio": self.max_footprint_ratio,
            "footprint_budget_compliant": self.footprint_budget_compliant,
            "budget_scale_factor": self.budget_scale_factor,
            "quantization_recovery_ratio": self.quantization_recovery_ratio,
            "quantization_recovery_pct": self.quantization_recovery_pct,
            "perplexity_delta_rel": self.perplexity_delta_rel,
            "perplexity_delta_pct": self.perplexity_delta_pct,
        }


@dataclass(frozen=True)
class LinearBarrierConstraint:
    """Single linear CBF safety inequality ``sensitivity^T u <= upper_bound``.

    Corresponds to ``baseline_metric + sensitivity^T u <= limit`` so that
    ``upper_bound = limit - baseline_metric``.
    """

    name: str
    category: str
    baseline_metric: float
    limit: float
    sensitivity: Vector

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("LinearBarrierConstraint.name must be a non-empty string")
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("LinearBarrierConstraint.category must be a non-empty string")
        _require_finite_float(self.baseline_metric, f"{self.name}.baseline_metric")
        _require_finite_float(self.limit, f"{self.name}.limit")
        _to_vector(self.sensitivity, f"{self.name}.sensitivity")

    @property
    def upper_bound(self) -> float:
        return self.limit - self.baseline_metric

    def evaluate_metric(self, u: Sequence[float]) -> float:
        return self.baseline_metric + _dot(self.sensitivity, u)

    def barrier_margin(self, u: Sequence[float]) -> float:
        """Return ``h(u) = limit - (baseline_metric + sensitivity^T u) >= 0`` when safe."""
        return self.limit - self.evaluate_metric(u)


@dataclass(frozen=True)
class CBFProjectionResult:
    """Result of closed-form CBF active-set projection with deterministic rollback fallback."""

    u_nominal: Vector
    u_safe: Vector
    guard_ok: bool
    pareto_locked: bool
    feasible: bool
    verdict: str
    rollback_triggered: bool
    rollback_err: float
    decoupling_detected: bool
    active_barriers: tuple[str, ...]
    violated_barriers: tuple[str, ...]
    lagrange_multipliers: tuple[float, ...]
    projection_distance: float
    kkt_stationarity_err: float
    post_barrier_metrics: dict[str, float]
    post_barrier_margins: dict[str, float]
    anse_energy_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "u_nominal": list(self.u_nominal),
            "u_safe": list(self.u_safe),
            "guard_ok": self.guard_ok,
            "pareto_locked": self.pareto_locked,
            "feasible": self.feasible,
            "verdict": self.verdict,
            "rollback_triggered": self.rollback_triggered,
            "rollback_err": self.rollback_err,
            "decoupling_detected": self.decoupling_detected,
            "active_barriers": list(self.active_barriers),
            "violated_barriers": list(self.violated_barriers),
            "lagrange_multipliers": list(self.lagrange_multipliers),
            "projection_distance": self.projection_distance,
            "kkt_stationarity_err": self.kkt_stationarity_err,
            "post_barrier_metrics": dict(self.post_barrier_metrics),
            "post_barrier_margins": dict(self.post_barrier_margins),
            "anse_energy_delta": self.anse_energy_delta,
        }


@dataclass(frozen=True)
class ImmutableVaultReceipt:
    """Canonical SHA-256 immutable audit record synthesized from raw arm telemetry."""

    schema: str
    object: str
    experiment_id: str
    model_id: str
    selected_winner: str
    cost_charter: str
    synthesized_from_summary_less_offload: bool
    source_receipt_sha256: str
    source_lock_verified: bool
    fp32_macro_nll: float
    baseline_macro_nll: float
    candidate_macro_nll: float
    delta_nll: float
    quantization_degradation_nats: float
    quantization_recovery_ratio: float
    quantization_recovery_pct: float
    ppl_delta_rel: float
    ppl_delta_pct: float
    d0_rel_pct: float
    ece_delta: float
    ece_rel_pct: float
    worst_domain_dnll: float
    domains_improved_count: int
    domains_total_count: int
    per_domain_dnll: dict[str, float]
    footprint_ratio_vs_fp16: float
    max_footprint_ratio: float
    footprint_budget_ok: bool
    guard_ok: bool
    pareto_locked: bool
    decoupling_detected: bool
    rollback_err: float
    anse_energy_delta: float
    verdict: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParetoJSOFCControlCycleReceipt:
    """Unified SHA-256 attested audit receipt for a full JS + Riccati-OFC + CBF cycle."""

    schema: str
    object: str
    experiment_id: str
    cost_charter: str
    james_stein: dict[str, Any]
    riccati_ofc: dict[str, Any]
    cbf_projection: dict[str, Any]
    guard_ok: bool
    pareto_locked: bool
    rollback_err: float
    verdict: str
    anse_energy_delta: float
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 3. Positive-Part Precision-Weighted James-Stein Multi-Domain Estimator
# ---------------------------------------------------------------------------


def estimate_domain_statistics_from_samples(
    domain_samples: Mapping[str, Sequence[float]],
    *,
    variance_floor: float = DEFAULT_VARIANCE_FLOOR,
) -> tuple[tuple[str, ...], Vector, Vector, bool]:
    """Compute per-domain sample means and sampling variances of the mean.

    Handles zero-variance / constant-replicate collinearity deterministically by
    clamping degenerate sample variances to ``variance_floor`` and setting
    ``zero_variance_guarded = True``.
    """
    if not isinstance(domain_samples, Mapping) or len(domain_samples) == 0:
        raise ValueError("domain_samples must be a non-empty mapping of domain -> observations")
    floor = _require_positive_float(variance_floor, "variance_floor")

    names: list[str] = []
    means: list[float] = []
    variances: list[float] = []
    zero_var_guarded = False

    for domain, seq in domain_samples.items():
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("Domain keys must be non-empty strings")
        vec = _to_vector(seq, f"domain_samples[{domain!r}]")
        n = len(vec)
        mean_val = math.fsum(vec) / n
        if n == 1:
            sample_var_of_mean = floor
            zero_var_guarded = True
        else:
            sse = math.fsum((x - mean_val) ** 2 for x in vec)
            sample_var = sse / (n - 1)
            raw_var_of_mean = sample_var / n
            if raw_var_of_mean <= floor:
                sample_var_of_mean = floor
                zero_var_guarded = True
            else:
                sample_var_of_mean = raw_var_of_mean
        names.append(domain)
        means.append(mean_val)
        variances.append(sample_var_of_mean)

    return tuple(names), tuple(means), tuple(variances), zero_var_guarded


def estimate_james_stein_multidomain(
    observations: Sequence[float],
    variances: Sequence[float],
    *,
    domain_names: Sequence[str] | None = None,
    shrinkage_target: float | None = None,
    dispersion_eps: float = DEFAULT_DISPERSION_EPS,
    variance_floor: float = DEFAULT_VARIANCE_FLOOR,
) -> JamesSteinMultiDomainResult:
    """Positive-part precision-weighted James-Stein multi-domain estimator with SURE diagnostics.

    Parameters
    ----------
    observations:
        Length-``p`` vector of per-domain observed metrics (e.g., ``p = 4`` domains
        ``D0..D3`` as in ``PILOT18``).
    variances:
        Length-``p`` vector of non-negative per-domain sampling variances. Zero
        variances are guarded deterministically via ``variance_floor``; strictly
        negative variances raise ``ValueError``.
    domain_names:
        Optional domain labels matching ``len(observations)``.
    shrinkage_target:
        When provided (e.g. ``0.0``), shrinks toward the fixed target using
        ``df = p - 2`` (Stein dominance active for ``p >= 3``). When ``None``,
        shrinks toward the precision-weighted grand mean ``sum(w_i y_i)/sum(w_i)``
        using ``df = p - 3`` (Lindley-James-Stein dominance active for ``p >= 4``).
    """
    y = _to_vector(observations, "observations")
    raw_vars = _to_vector(variances, "variances")
    p = len(y)
    if len(raw_vars) != p:
        raise ValueError(f"observations ({p}) and variances ({len(raw_vars)}) must have equal length")

    disp_eps = _require_positive_float(dispersion_eps, "dispersion_eps")
    var_floor = _require_positive_float(variance_floor, "variance_floor")

    if domain_names is None:
        names = tuple(f"D{i}" for i in range(p))
    else:
        if len(domain_names) != p or any(not isinstance(d, str) or not d.strip() for d in domain_names):
            raise ValueError("domain_names must be a sequence of non-empty strings matching observations length")
        names = tuple(domain_names)

    eff_vars_list: list[float] = []
    zero_var_guarded = False
    for idx, v in enumerate(raw_vars):
        if v < 0.0:
            raise ValueError(f"variances[{idx}] must be >= 0.0, got {v!r}")
        if v <= var_floor:
            eff_vars_list.append(var_floor)
            zero_var_guarded = True
        else:
            eff_vars_list.append(v)
    eff_vars = tuple(eff_vars_list)
    precisions = tuple(1.0 / v for v in eff_vars)
    total_precision = math.fsum(precisions)

    if shrinkage_target is None:
        mu = math.fsum(w * val for w, val in zip(precisions, y, strict=True)) / total_precision
        mode = "precision_weighted_grand_mean"
        stein_df = p - 3
        subspace_dim = max(0, p - 1)
    else:
        mu = _require_finite_float(shrinkage_target, "shrinkage_target")
        mode = "fixed_prior_target"
        stein_df = p - 2
        subspace_dim = p

    dispersion = math.fsum(w * ((val - mu) ** 2) for w, val in zip(precisions, y, strict=True))
    mle_risk = float(p)

    # Boundary guard: Stein dominance requires p >= 3 (fixed target) or p >= 4 (estimated grand mean).
    if p < 3:
        return JamesSteinMultiDomainResult(
            domain_names=names,
            num_domains=p,
            raw_observations=y,
            effective_variances=eff_vars,
            precision_weights=precisions,
            shrinkage_target=mu,
            shrinkage_mode=mode,
            stein_degrees_of_freedom=stein_df,
            mahalanobis_dispersion=dispersion,
            shrinkage_factor=1.0,
            shrunk_estimates=y,
            shrinkage_active=False,
            positive_part_clipped=False,
            degenerate_dispersion_guarded=dispersion <= disp_eps,
            zero_variance_guarded=zero_var_guarded,
            boundary_status="below_stein_dimension_threshold",
            mle_risk=mle_risk,
            sure_risk=mle_risk,
            sure_risk_reduction=0.0,
            sure_relative_reduction_pct=0.0,
        )

    if stein_df <= 0:
        return JamesSteinMultiDomainResult(
            domain_names=names,
            num_domains=p,
            raw_observations=y,
            effective_variances=eff_vars,
            precision_weights=precisions,
            shrinkage_target=mu,
            shrinkage_mode=mode,
            stein_degrees_of_freedom=stein_df,
            mahalanobis_dispersion=dispersion,
            shrinkage_factor=1.0,
            shrunk_estimates=y,
            shrinkage_active=False,
            positive_part_clipped=False,
            degenerate_dispersion_guarded=dispersion <= disp_eps,
            zero_variance_guarded=zero_var_guarded,
            boundary_status="grand_mean_requires_at_least_4_domains",
            mle_risk=mle_risk,
            sure_risk=mle_risk,
            sure_risk_reduction=0.0,
            sure_relative_reduction_pct=0.0,
        )

    # Degenerate zero-dispersion / perfect-collinearity guard (prevents 0/0 or div-by-0).
    if dispersion <= disp_eps:
        collapsed = tuple(mu for _ in range(p))
        sure_collapsed = float(p - subspace_dim)
        reduction = mle_risk - sure_collapsed
        return JamesSteinMultiDomainResult(
            domain_names=names,
            num_domains=p,
            raw_observations=y,
            effective_variances=eff_vars,
            precision_weights=precisions,
            shrinkage_target=mu,
            shrinkage_mode=mode,
            stein_degrees_of_freedom=stein_df,
            mahalanobis_dispersion=dispersion,
            shrinkage_factor=0.0,
            shrunk_estimates=collapsed,
            shrinkage_active=True,
            positive_part_clipped=True,
            degenerate_dispersion_guarded=True,
            zero_variance_guarded=zero_var_guarded,
            boundary_status="degenerate_zero_dispersion_guarded",
            mle_risk=mle_risk,
            sure_risk=sure_collapsed,
            sure_risk_reduction=reduction,
            sure_relative_reduction_pct=100.0 * reduction / mle_risk,
        )

    raw_factor = 1.0 - (float(stein_df) / dispersion)
    if raw_factor <= 0.0:
        shrinkage_factor = 0.0
        clipped = True
        shrunk = tuple(mu for _ in range(p))
        # Exact unbiased SURE on the positive-part clipped region: p + S - 2 * subspace_dim
        sure_risk = mle_risk + dispersion - 2.0 * float(subspace_dim)
        status = "active_positive_part_clipped"
    else:
        shrinkage_factor = raw_factor
        clipped = False
        shrunk = tuple(mu + shrinkage_factor * (val - mu) for val in y)
        # Exact Stein unbiased risk estimate: p - df^2 / S
        sure_risk = mle_risk - (float(stein_df * stein_df) / dispersion)
        status = "active_james_stein_shrinkage"

    sure_reduction = mle_risk - sure_risk
    return JamesSteinMultiDomainResult(
        domain_names=names,
        num_domains=p,
        raw_observations=y,
        effective_variances=eff_vars,
        precision_weights=precisions,
        shrinkage_target=mu,
        shrinkage_mode=mode,
        stein_degrees_of_freedom=stein_df,
        mahalanobis_dispersion=dispersion,
        shrinkage_factor=shrinkage_factor,
        shrunk_estimates=shrunk,
        shrinkage_active=True,
        positive_part_clipped=clipped,
        degenerate_dispersion_guarded=False,
        zero_variance_guarded=zero_var_guarded,
        boundary_status=status,
        mle_risk=mle_risk,
        sure_risk=sure_risk,
        sure_risk_reduction=sure_reduction,
        sure_relative_reduction_pct=100.0 * sure_reduction / mle_risk,
    )


# ---------------------------------------------------------------------------
# 4. Discrete-Time Riccati Recursion & NF4+D4 Quantization-Budget OFC
# ---------------------------------------------------------------------------


def compute_quantization_recovery_ratio(
    fp32_nll: float,
    naive_nf4_nll: float,
    controlled_nll: float,
    *,
    eps: float = DEFAULT_DISPERSION_EPS,
) -> float:
    """Compute NF4 quantization recovery ratio ``eta_rec = (NLL_NF4 - NLL_ctrl) / (NLL_NF4 - NLL_FP32)``."""
    fp32 = _require_finite_float(fp32_nll, "fp32_nll")
    nf4 = _require_finite_float(naive_nf4_nll, "naive_nf4_nll")
    ctrl = _require_finite_float(controlled_nll, "controlled_nll")
    tol = _require_positive_float(eps, "eps")
    degradation = nf4 - fp32
    if degradation <= tol:
        return 0.0
    return (nf4 - ctrl) / degradation


def compute_perplexity_delta_rel(delta_nll: float) -> float:
    """Convert NLL delta to exact relative perplexity delta ``exp(dNLL) - 1``."""
    dnll = _require_finite_float(delta_nll, "delta_nll")
    return math.expm1(dnll)


def compute_footprint_ratio_vs_fp16(
    *,
    quantized_mb: float | None = None,
    fp16_mb: float | None = None,
    bits_per_param: float | None = None,
) -> float:
    """Compute quantized storage footprint ratio relative to FP16 reference."""
    if quantized_mb is not None or fp16_mb is not None:
        if quantized_mb is None or fp16_mb is None:
            raise ValueError("Both quantized_mb and fp16_mb must be provided together")
        q_mb = _require_positive_float(quantized_mb, "quantized_mb")
        ref_mb = _require_positive_float(fp16_mb, "fp16_mb")
        return q_mb / ref_mb
    if bits_per_param is not None:
        bpp = _require_positive_float(bits_per_param, "bits_per_param")
        return bpp / 16.0
    raise ValueError("Provide either (quantized_mb, fp16_mb) or bits_per_param")


def solve_discrete_riccati_ofc(
    a_mat: Sequence[Sequence[float]],
    b_mat: Sequence[Sequence[float]],
    q_mat: Sequence[Sequence[float]],
    r_mat: Sequence[Sequence[float]],
    x0: Sequence[float],
    *,
    horizon: int = 8,
    q_terminal: Sequence[Sequence[float]] | None = None,
    footprint_ratio_vs_fp16: float = 0.2953,
    max_footprint_ratio: float = DEFAULT_MAX_FOOTPRINT_RATIO,
    fp32_nll: float | None = None,
    naive_nf4_nll: float | None = None,
    controlled_nll: float | None = None,
) -> DiscreteRiccatiOFCResult:
    """Solve finite-horizon discrete-time Riccati recursion and couple NF4+D4 budget scaling.

    Computes backward Riccati matrices ``P_T = Q_f``,
    ``K_t = (R + B^T P_{t+1} B)^{-1} B^T P_{t+1} A``,
    and Joseph-stabilized ``P_t = Q + K_t^T R K_t + (A - B K_t)^T P_{t+1} (A - B K_t)``,
    yielding the Optimal Feedback Control law ``u_t* = -K_t x_t``.
    """
    a = _to_matrix(a_mat, "a_mat")
    b = _to_matrix(b_mat, "b_mat")
    q = _to_matrix(q_mat, "q_mat")
    r = _to_matrix(r_mat, "r_mat")
    x_init = _to_vector(x0, "x0")
    t_steps = _require_positive_int(horizon, "horizon")

    n = len(a)
    if len(a[0]) != n:
        raise ValueError("a_mat must be square (n x n)")
    if len(b) != n:
        raise ValueError(f"b_mat row count ({len(b)}) must match state_dim ({n})")
    m = len(b[0])
    if len(x_init) != n:
        raise ValueError(f"x0 length ({len(x_init)}) must match state_dim ({n})")
    if len(q) != n or len(q[0]) != n or not _is_symmetric(q) or not _is_psd(q):
        raise ValueError("q_mat must be square symmetric positive semi-definite (n x n)")
    if len(r) != m or len(r[0]) != m or not _is_symmetric(r) or not _cholesky_is_pd(r):
        raise ValueError("r_mat must be square symmetric positive definite (m x m)")

    qf = q if q_terminal is None else _to_matrix(q_terminal, "q_terminal")
    if len(qf) != n or len(qf[0]) != n or not _is_symmetric(qf) or not _is_psd(qf):
        raise ValueError("q_terminal must be square symmetric positive semi-definite (n x n)")

    fp_ratio = _require_positive_float(footprint_ratio_vs_fp16, "footprint_ratio_vs_fp16")
    max_fp_ratio = _require_positive_float(max_footprint_ratio, "max_footprint_ratio")
    if max_fp_ratio > 1.0:
        raise ValueError(f"max_footprint_ratio must be <= 1.0, got {max_fp_ratio!r}")

    b_t = _mat_transpose(b)
    p_seq: list[Matrix | None] = [None] * (t_steps + 1)
    k_seq: list[Matrix | None] = [None] * t_steps
    p_next = _symmetrize(qf)
    p_seq[t_steps] = p_next

    for step in range(t_steps - 1, -1, -1):
        bt_p = _mat_mul(b_t, p_next)
        s_mat = _symmetrize(_mat_add(r, _mat_mul(bt_p, b)))
        rhs = _mat_mul(bt_p, a)
        # Solve S_t K_t = B^T P_{t+1} A column-by-column
        rhs_cols = tuple(tuple(rhs[row_i][col_j] for row_i in range(m)) for col_j in range(n))
        k_mat = _solve_linear_system(s_mat, rhs_cols)
        if k_mat is None:
            raise ValueError(f"Singular Riccati gain matrix S_t at step {step}")

        a_cl = _mat_sub(a, _mat_mul(b, k_mat))
        k_t = _mat_transpose(k_mat)
        a_cl_t = _mat_transpose(a_cl)
        # Joseph-stabilized Riccati update guarantees exact symmetry & PSD preservation
        p_curr = _symmetrize(
            _mat_add(
                _mat_add(q, _mat_mul(_mat_mul(k_t, r), k_mat)),
                _mat_mul(_mat_mul(a_cl_t, p_next), a_cl),
            )
        )
        k_seq[step] = k_mat
        p_seq[step] = p_curr
        p_next = p_curr

    gains = tuple(k for k in k_seq if k is not None)
    costs_to_go = tuple(p for p in p_seq if p is not None)

    # Forward rollout of exact optimal trajectory u_t* = -K_t x_t
    states: list[Vector] = [x_init]
    controls: list[Vector] = []
    realized_cost = 0.0
    x_curr = x_init
    for step in range(t_steps):
        kx = _mat_vec(gains[step], x_curr)
        u_opt = tuple(-v for v in kx)
        controls.append(u_opt)
        realized_cost += _quad_form(x_curr, q) + _quad_form(u_opt, r)
        ax = _mat_vec(a, x_curr)
        bu = _mat_vec(b, u_opt)
        x_curr = tuple(xi + bi for xi, bi in zip(ax, bu, strict=True))
        states.append(x_curr)
    realized_cost += _quad_form(x_curr, qf)

    optimal_j0 = _quad_form(x_init, costs_to_go[0])
    parity_err = abs(optimal_j0 - realized_cost)

    budget_ok = fp_ratio <= max_fp_ratio + DEFAULT_FEASIBILITY_TOL
    budget_scale = 1.0 if budget_ok else (max_fp_ratio / fp_ratio)
    u0_nom = controls[0]
    u0_scaled = tuple(budget_scale * v for v in u0_nom)

    eta_rec: float | None = None
    eta_rec_pct: float | None = None
    ppl_rel: float | None = None
    ppl_pct: float | None = None
    if fp32_nll is not None and naive_nf4_nll is not None and controlled_nll is not None:
        eta_rec = compute_quantization_recovery_ratio(fp32_nll, naive_nf4_nll, controlled_nll)
        eta_rec_pct = 100.0 * eta_rec
        dnll = _require_finite_float(controlled_nll, "controlled_nll") - _require_finite_float(
            naive_nf4_nll, "naive_nf4_nll"
        )
        ppl_rel = compute_perplexity_delta_rel(dnll)
        ppl_pct = 100.0 * ppl_rel

    return DiscreteRiccatiOFCResult(
        horizon=t_steps,
        state_dim=n,
        control_dim=m,
        gain_matrices=gains,
        cost_to_go_matrices=costs_to_go,
        nominal_initial_control=u0_nom,
        budget_scaled_initial_control=u0_scaled,
        closed_loop_states=tuple(states),
        closed_loop_controls=tuple(controls),
        optimal_value_j0=optimal_j0,
        realized_trajectory_cost=realized_cost,
        riccati_value_parity_err=parity_err,
        footprint_ratio_vs_fp16=fp_ratio,
        max_footprint_ratio=max_fp_ratio,
        footprint_budget_compliant=budget_ok,
        budget_scale_factor=budget_scale,
        quantization_recovery_ratio=eta_rec,
        quantization_recovery_pct=eta_rec_pct,
        perplexity_delta_rel=ppl_rel,
        perplexity_delta_pct=ppl_pct,
    )


# ---------------------------------------------------------------------------
# 5. Closed-Form Control Barrier Function (CBF) Active-Set Safety Projection
# ---------------------------------------------------------------------------


def build_joint_safety_barriers(
    *,
    anchor_d0_baseline: float,
    anchor_d0_sensitivity: Sequence[float],
    ece_delta_baseline: float,
    ece_delta_sensitivity: Sequence[float],
    domain_dnll_baselines: Mapping[str, float],
    domain_dnll_sensitivities: Mapping[str, Sequence[float]],
    config: ParetoJSOFCConfig | None = None,
) -> tuple[LinearBarrierConstraint, ...]:
    """Assemble the joint CBF safety barrier set (D0 <= 0, dECE <= 0, max_d dNLL_d <= 0)."""
    cfg = config or ParetoJSOFCConfig()
    if not isinstance(domain_dnll_baselines, Mapping) or len(domain_dnll_baselines) == 0:
        raise ValueError("domain_dnll_baselines must be a non-empty mapping")
    if set(domain_dnll_baselines.keys()) != set(domain_dnll_sensitivities.keys()):
        raise ValueError("domain_dnll_baselines and domain_dnll_sensitivities keys must match")

    barriers: list[LinearBarrierConstraint] = [
        LinearBarrierConstraint(
            name="anchor_d0_guard",
            category="anchor_d0",
            baseline_metric=_require_finite_float(anchor_d0_baseline, "anchor_d0_baseline"),
            limit=cfg.max_anchor_drift,
            sensitivity=_to_vector(anchor_d0_sensitivity, "anchor_d0_sensitivity"),
        ),
        LinearBarrierConstraint(
            name="calibration_ece_guard",
            category="calibration_ece",
            baseline_metric=_require_finite_float(ece_delta_baseline, "ece_delta_baseline"),
            limit=cfg.max_ece_delta,
            sensitivity=_to_vector(ece_delta_sensitivity, "ece_delta_sensitivity"),
        ),
    ]
    for domain in sorted(domain_dnll_baselines.keys()):
        barriers.append(
            LinearBarrierConstraint(
                name=f"domain_dnll_guard:{domain}",
                category="domain_dnll",
                baseline_metric=_require_finite_float(
                    domain_dnll_baselines[domain], f"domain_dnll_baselines[{domain!r}]"
                ),
                limit=cfg.max_domain_dnll,
                sensitivity=_to_vector(
                    domain_dnll_sensitivities[domain], f"domain_dnll_sensitivities[{domain!r}]"
                ),
            )
        )
    return tuple(barriers)


def _solve_active_kkt(
    u_nom: Vector,
    barriers: Sequence[LinearBarrierConstraint],
    active_indices: Sequence[int],
) -> tuple[Vector, Vector] | None:
    """Solve closed-form KKT equality system for active subset ``active_indices``.

    Minimizes ``0.5 * ||u - u_nom||^2`` subject to ``A_act u = b_act``:
    ``lambda = (A_act A_act^T)^{-1} (A_act u_nom - b_act)``,
    ``u = u_nom - A_act^T lambda``.
    """
    k = len(active_indices)
    m = len(u_nom)
    if k == 0:
        return u_nom, ()
    rows = tuple(barriers[idx].sensitivity for idx in active_indices)
    rhs = tuple(_dot(barriers[idx].sensitivity, u_nom) - barriers[idx].upper_bound for idx in active_indices)
    gram = tuple(
        tuple(_dot(rows[i], rows[j]) for j in range(k))
        for i in range(k)
    )
    lambdas = _solve_linear_vector(gram, rhs)
    if lambdas is None:
        return None
    u_proj = tuple(
        u_nom[j] - math.fsum(lambdas[i] * rows[i][j] for i in range(k))
        for j in range(m)
    )
    return u_proj, lambdas


def _detect_calibration_anchor_decoupling(
    barriers: Sequence[LinearBarrierConstraint],
    u_eval: Sequence[float],
    tol: float,
) -> bool:
    """Detect PILOT14-class decoupling: calibration improves (dECE < 0) while D0 > limit."""
    d0_breach = False
    ece_improved = False
    for barrier in barriers:
        val = barrier.evaluate_metric(u_eval)
        if barrier.category == "anchor_d0" and val > barrier.limit + tol:
            d0_breach = True
        elif barrier.category == "calibration_ece" and val < -tol:
            ece_improved = True
    return d0_breach and ece_improved


def _evaluate_barrier_summary(
    barriers: Sequence[LinearBarrierConstraint],
    u_vec: Sequence[float],
    tol: float,
) -> tuple[dict[str, float], dict[str, float], tuple[str, ...]]:
    """Compute post-control metric values, barrier margins, and violated barrier names."""
    metrics: dict[str, float] = {}
    margins: dict[str, float] = {}
    violated: list[str] = []
    for barrier in barriers:
        val = barrier.evaluate_metric(u_vec)
        margin = barrier.limit - val
        metrics[barrier.name] = val
        margins[barrier.name] = margin
        if margin < -tol:
            violated.append(barrier.name)
    return metrics, margins, tuple(violated)


def _compute_anse_delta_e(
    barriers: Sequence[LinearBarrierConstraint],
    u_vec: Sequence[float],
    drift_penalty: float,
) -> float:
    """Compute ANSE energy delta from domain NLL deltas plus positive anchor drift penalty."""
    domain_vals = [b.evaluate_metric(u_vec) for b in barriers if b.category == "domain_dnll"]
    anchor_vals = [b.evaluate_metric(u_vec) for b in barriers if b.category == "anchor_d0"]
    mean_dnll = math.fsum(domain_vals) / len(domain_vals) if domain_vals else 0.0
    anchor_excess = max(0.0, max(anchor_vals, default=0.0))
    return mean_dnll + drift_penalty * anchor_excess


def project_cbf_active_set(
    u_nominal: Sequence[float],
    barriers: Sequence[LinearBarrierConstraint],
    *,
    config: ParetoJSOFCConfig | None = None,
    max_iters: int = DEFAULT_MAX_ACTIVE_SET_ITERS,
) -> CBFProjectionResult:
    """Closed-form CBF active-set projection onto joint safety half-spaces.

    Solves ``min 0.5 ||u - u_nominal||_2^2`` s.t. ``a_k^T u <= b_k`` for all
    constraints ``k`` via primal-dual KKT active-set pivoting. If the joint
    barrier polytope is infeasible (or violates ``max_control_norm``), triggers
    an exact deterministic ``rollback = 0.0`` abort with ``guard_ok = False`` and
    ``anse_energy_delta = ANSE_MAXIMUM_PAIN``.
    """
    cfg = config or ParetoJSOFCConfig()
    u_nom = _to_vector(u_nominal, "u_nominal")
    m = len(u_nom)
    n_iters = _require_positive_int(max_iters, "max_iters")
    if len(barriers) == 0:
        raise ValueError("barriers must be non-empty")
    for barrier in barriers:
        if len(barrier.sensitivity) != m:
            raise ValueError(
                f"Barrier {barrier.name!r} sensitivity dim ({len(barrier.sensitivity)}) "
                f"must match control dim ({m})"
            )

    tol = cfg.feasibility_tol
    zero_u = tuple(0.0 for _ in range(m))

    def _build_fail_result(
        violated_names: tuple[str, ...],
        eval_u_for_metrics: Vector,
        decoupled: bool,
    ) -> CBFProjectionResult:
        metrics, margins, _ = _evaluate_barrier_summary(barriers, eval_u_for_metrics, tol)
        return CBFProjectionResult(
            u_nominal=u_nom,
            u_safe=zero_u,
            guard_ok=False,
            pareto_locked=False,
            feasible=False,
            verdict="FAIL",
            rollback_triggered=True,
            rollback_err=0.0,
            decoupling_detected=decoupled,
            active_barriers=(),
            violated_barriers=violated_names,
            lagrange_multipliers=(),
            projection_distance=_vec_norm(u_nom),
            kkt_stationarity_err=0.0,
            post_barrier_metrics=metrics,
            post_barrier_margins=margins,
            anse_energy_delta=ANSE_MAXIMUM_PAIN,
        )

    # 1. Fail-closed check for zero-sensitivity (uncontrollable) violated barriers (e.g., PILOT14 lock evaluation)
    decoupled_nom = _detect_calibration_anchor_decoupling(barriers, u_nom, tol)
    uncontrollable_violations: list[str] = []
    for barrier in barriers:
        if _vec_norm(barrier.sensitivity) <= DEFAULT_PIVOT_TOL and barrier.barrier_margin(u_nom) < -tol:
            uncontrollable_violations.append(barrier.name)
    if uncontrollable_violations:
        _, _, all_violated = _evaluate_barrier_summary(barriers, u_nom, tol)
        return _build_fail_result(all_violated, u_nom, decoupled_nom)

    # 2. Fast path: nominal control already satisfies all joint safety barriers
    nom_metrics, nom_margins, nom_violated = _evaluate_barrier_summary(barriers, u_nom, tol)
    if not nom_violated:
        if cfg.max_control_norm is not None and _vec_norm(u_nom) > cfg.max_control_norm + tol:
            return _build_fail_result(("control_norm_bound",), u_nom, decoupled_nom)
        anse_de = _compute_anse_delta_e(barriers, u_nom, cfg.anse_drift_penalty)
        return CBFProjectionResult(
            u_nominal=u_nom,
            u_safe=u_nom,
            guard_ok=True,
            pareto_locked=True,
            feasible=True,
            verdict="PASS",
            rollback_triggered=False,
            rollback_err=0.0,
            decoupling_detected=False,
            active_barriers=(),
            violated_barriers=(),
            lagrange_multipliers=(),
            projection_distance=0.0,
            kkt_stationarity_err=0.0,
            post_barrier_metrics=nom_metrics,
            post_barrier_margins=nom_margins,
            anse_energy_delta=anse_de,
        )

    # 3. Primal-dual closed-form active-set KKT solver
    # Initialize with the most violated controllable constraint
    controllable = [i for i, b in enumerate(barriers) if _vec_norm(b.sensitivity) > DEFAULT_PIVOT_TOL]
    first_idx = max(controllable, key=lambda i: -barriers[i].barrier_margin(u_nom))
    active: list[int] = [first_idx]
    visited_states: set[tuple[int, ...]] = set()
    best_solution: tuple[Vector, tuple[int, ...], Vector] | None = None

    for _ in range(n_iters):
        state_key = tuple(sorted(active))
        if state_key in visited_states:
            break
        visited_states.add(state_key)

        solved = _solve_active_kkt(u_nom, barriers, active)
        if solved is None:
            break
        u_cand, lambdas = solved

        # Dual feasibility check: drop constraint with most negative Lagrange multiplier
        min_lam_pos = min(range(len(lambdas)), key=lambda idx: lambdas[idx])
        if lambdas[min_lam_pos] < -tol:
            active.pop(min_lam_pos)
            continue

        # Primal feasibility check across all barriers
        worst_idx: int | None = None
        worst_violation = tol
        for idx, barrier in enumerate(barriers):
            if idx in active:
                continue
            violation = -barrier.barrier_margin(u_cand)
            if violation > worst_violation:
                worst_violation = violation
                worst_idx = idx

        if worst_idx is None:
            best_solution = (u_cand, tuple(active), lambdas)
            break

        # Verify linear independence before adding worst_idx to active set
        trial_active = [*active, worst_idx]
        if _solve_active_kkt(u_nom, barriers, trial_active) is not None:
            active = trial_active
            continue

        # Dependent violated half-space: check if replacing a single active constraint yields feasibility
        replaced = False
        for drop_pos in range(len(active)):
            alt_active = [idx for pos, idx in enumerate(active) if pos != drop_pos] + [worst_idx]
            alt_key = tuple(sorted(alt_active))
            if alt_key in visited_states:
                continue
            if _solve_active_kkt(u_nom, barriers, alt_active) is not None:
                active = alt_active
                replaced = True
                break
        if not replaced:
            break

    if best_solution is None:
        return _build_fail_result(nom_violated, u_nom, decoupled_nom)

    u_safe, final_active, final_lambdas = best_solution
    if cfg.max_control_norm is not None and _vec_norm(u_safe) > cfg.max_control_norm + tol:
        return _build_fail_result(("control_norm_bound",), u_safe, decoupled_nom)

    # Verify exact KKT stationarity: (u_safe - u_nom) + A_act^T lambda == 0
    stationarity_vec = tuple(
        (u_safe[j] - u_nom[j])
        + math.fsum(final_lambdas[i] * barriers[final_active[i]].sensitivity[j] for i in range(len(final_active)))
        for j in range(m)
    )
    stationarity_err = _vec_norm(stationarity_vec)
    post_metrics, post_margins, post_violated = _evaluate_barrier_summary(barriers, u_safe, tol)
    if post_violated:
        return _build_fail_result(post_violated, u_safe, decoupled_nom)

    proj_dist = _vec_norm(tuple(us - un for us, un in zip(u_safe, u_nom, strict=True)))
    anse_de = _compute_anse_delta_e(barriers, u_safe, cfg.anse_drift_penalty)
    return CBFProjectionResult(
        u_nominal=u_nom,
        u_safe=u_safe,
        guard_ok=True,
        pareto_locked=True,
        feasible=True,
        verdict="PASS",
        rollback_triggered=False,
        rollback_err=0.0,
        decoupling_detected=False,
        active_barriers=tuple(barriers[idx].name for idx in final_active),
        violated_barriers=(),
        lagrange_multipliers=final_lambdas,
        projection_distance=proj_dist,
        kkt_stationarity_err=stationarity_err,
        post_barrier_metrics=post_metrics,
        post_barrier_margins=post_margins,
        anse_energy_delta=anse_de,
    )


# ---------------------------------------------------------------------------
# 6. Deterministic SHA-256 Vault Receipt Synthesizer (Summary-Less Offload)
# ---------------------------------------------------------------------------


def verify_offload_lock_payload(lock_payload: Mapping[str, Any]) -> tuple[bool, str, str]:
    """Verify canonical SHA-256 integrity of a ``pilots_offload`` vault lock payload.

    Returns ``(is_valid, recorded_sha256, recomputed_sha256)``.
    """
    if not isinstance(lock_payload, Mapping):
        raise TypeError("lock_payload must be a Mapping")
    recorded = lock_payload.get("receipt_sha256")
    if not isinstance(recorded, str) or not _SHA256_HEX_RE.match(recorded):
        return False, str(recorded or ""), ""
    body = {k: v for k, v in lock_payload.items() if k != "receipt_sha256"}
    try:
        recomputed = compute_canonical_sha256(body)
    except (TypeError, ValueError):
        return False, recorded, ""
    return recomputed == recorded, recorded, recomputed


def _select_anchor_domain_key(per_domain: Mapping[str, float]) -> str:
    """Resolve the anchor domain key (``D0*`` preferred, otherwise first sorted key)."""
    keys = sorted(per_domain.keys())
    for k in keys:
        if k.startswith("D0"):
            return k
    return keys[0]


def _extract_arm_metrics(arm: Mapping[str, Any], name: str) -> tuple[float, float, dict[str, float]]:
    """Extract validated ``(macro_nll, ece, per_domain)`` from raw arm telemetry."""
    if not isinstance(arm, Mapping):
        raise TypeError(f"{name} must be a Mapping")
    macro_nll = _require_finite_float(arm.get("macro_nll"), f"{name}.macro_nll")
    ece = _require_finite_float(arm.get("ece"), f"{name}.ece")
    raw_domains = arm.get("per_domain")
    if not isinstance(raw_domains, Mapping) or len(raw_domains) == 0:
        raise ValueError(f"{name}.per_domain must be a non-empty Mapping")
    per_domain = {
        str(k): _require_finite_float(v, f"{name}.per_domain[{k!r}]")
        for k, v in raw_domains.items()
    }
    return macro_nll, ece, per_domain


def synthesize_vault_receipt_from_offload(
    source: Mapping[str, Any] | str | Path,
    *,
    config: ParetoJSOFCConfig | None = None,
    strict_source_verify: bool = True,
) -> ImmutableVaultReceipt:
    """Synthesize a canonical immutable SHA-256 vault receipt from summary-less offload telemetry.

    Accepts either:
    - A directory path containing a ``*.lock.json`` file (even when ``summary.json`` is absent),
    - A direct path to a ``*.lock.json`` file, or
    - An in-memory mapping matching ``pilots_offload`` vault lock structure.

    All metrics (``delta_nll``, ``eta_rec``, ``exp(dNLL) - 1``, ``D0`` drift, ``dECE``,
    domain uniformity, footprint ratio, and CBF guard verdict) are recomputed directly
    from raw arm telemetry so precomputed summary fields cannot forge a verdict.
    """
    cfg = config or ParetoJSOFCConfig()
    summary_less = False
    if isinstance(source, (str, Path)):
        src_path = Path(source)
        if src_path.is_dir():
            summary_candidates = list(src_path.glob("*summary*.json"))
            summary_less = len(summary_candidates) == 0
            lock_files = sorted(src_path.glob("*.lock.json"))
            if len(lock_files) != 1:
                raise ValueError(
                    f"Expected exactly 1 *.lock.json in {src_path}, found {len(lock_files)}"
                )
            payload = json.loads(lock_files[0].read_text(encoding="utf-8"))
        elif src_path.is_file():
            summary_less = not any(src_path.parent.glob("*summary*.json"))
            payload = json.loads(src_path.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(f"Offload telemetry source not found: {src_path}")
    elif isinstance(source, Mapping):
        payload = dict(source)
        summary_less = "summary_json" not in payload
    else:
        raise TypeError("source must be a Mapping, str, or Path")

    source_sha = ""
    source_verified = False
    if "receipt_sha256" in payload:
        is_valid, recorded_sha, recomputed_sha = verify_offload_lock_payload(payload)
        source_sha = recorded_sha
        source_verified = is_valid
        if strict_source_verify and not is_valid:
            raise ValueError(
                f"Source offload lock SHA-256 tamper detected: recorded={recorded_sha!r}, "
                f"recomputed={recomputed_sha!r}"
            )

    vault = payload.get("virgin_vault_single_shot")
    if not isinstance(vault, Mapping):
        raise ValueError("Offload payload missing 'virgin_vault_single_shot' mapping")

    fp32_nll, _, _ = _extract_arm_metrics(vault.get("fp32_reference", {}), "fp32_reference")
    base_nll, base_ece, base_domains = _extract_arm_metrics(
        vault.get("naive_nf4_baseline", {}), "naive_nf4_baseline"
    )
    cand_nll, cand_ece, cand_domains = _extract_arm_metrics(
        vault.get("selected_winner", {}), "selected_winner"
    )
    if set(base_domains.keys()) != set(cand_domains.keys()):
        raise ValueError("Baseline and candidate per_domain keys must match exactly")

    prereg = payload.get("preregistration")
    prereg_map = prereg if isinstance(prereg, Mapping) else {}
    experiment_id = str(prereg_map.get("experiment_id", "UNKNOWN_EXPERIMENT"))
    model_id = str(prereg_map.get("model_id", "UNKNOWN_MODEL"))
    winner_name = str(payload.get("selected_winner", "UNKNOWN_WINNER"))

    storage_reports = payload.get("storage_reports")
    storage_map = storage_reports if isinstance(storage_reports, Mapping) else {}
    winner_storage = storage_map.get(winner_name)
    if isinstance(winner_storage, Mapping):
        if "quantized_mb" in winner_storage and "fp16_mb" in winner_storage:
            footprint_ratio = compute_footprint_ratio_vs_fp16(
                quantized_mb=winner_storage["quantized_mb"],
                fp16_mb=winner_storage["fp16_mb"],
            )
        elif "bits_per_param" in winner_storage:
            footprint_ratio = compute_footprint_ratio_vs_fp16(
                bits_per_param=winner_storage["bits_per_param"]
            )
        else:
            footprint_ratio = _require_positive_float(
                winner_storage.get("storage_ratio_vs_fp16"), "storage_ratio_vs_fp16"
            )
    else:
        raise ValueError(f"Offload payload missing storage_reports entry for {winner_name!r}")

    rollback_err = _require_finite_float(
        vault.get("exact_bitwise_rollback_max_err", 0.0), "exact_bitwise_rollback_max_err"
    )

    delta_nll = cand_nll - base_nll
    quant_degrad = base_nll - fp32_nll
    eta_rec = compute_quantization_recovery_ratio(fp32_nll, base_nll, cand_nll)
    ppl_rel = compute_perplexity_delta_rel(delta_nll)
    per_domain_dnll = {d: cand_domains[d] - base_domains[d] for d in sorted(base_domains.keys())}
    worst_domain_dnll = max(per_domain_dnll.values())
    domains_improved = sum(1 for v in per_domain_dnll.values() if v < 0.0)
    domains_total = len(per_domain_dnll)

    anchor_key = _select_anchor_domain_key(base_domains)
    anchor_denom = max(abs(base_domains[anchor_key]), cfg.dispersion_eps)
    d0_rel = (cand_domains[anchor_key] - base_domains[anchor_key]) / anchor_denom

    ece_delta = cand_ece - base_ece
    ece_rel = ece_delta / max(abs(base_ece), cfg.dispersion_eps)

    # Evaluate static CBF joint safety barriers at u = (0.0,) with zero remaining control sensitivity
    static_barriers = build_joint_safety_barriers(
        anchor_d0_baseline=d0_rel,
        anchor_d0_sensitivity=(0.0,),
        ece_delta_baseline=ece_delta,
        ece_delta_sensitivity=(0.0,),
        domain_dnll_baselines=per_domain_dnll,
        domain_dnll_sensitivities={d: (0.0,) for d in per_domain_dnll},
        config=cfg,
    )
    cbf_eval = project_cbf_active_set((0.0,), static_barriers, config=cfg)

    footprint_ok = footprint_ratio <= cfg.max_footprint_ratio + cfg.feasibility_tol
    rollback_ok = abs(rollback_err) == 0.0
    guard_ok = bool(cbf_eval.guard_ok and footprint_ok and rollback_ok and delta_nll < 0.0)
    pareto_locked = bool(guard_ok and domains_improved == domains_total)
    verdict = "PASS" if pareto_locked else "FAIL"
    anse_de = (
        delta_nll + cfg.anse_drift_penalty * max(0.0, d0_rel)
        if guard_ok
        else ANSE_MAXIMUM_PAIN
    )

    body: dict[str, Any] = {
        "schema": CONTROLLER_SCHEMA,
        "object": VAULT_RECEIPT_OBJECT,
        "experiment_id": experiment_id,
        "model_id": model_id,
        "selected_winner": winner_name,
        "cost_charter": CHARTER_COST_POLICY,
        "synthesized_from_summary_less_offload": summary_less,
        "source_receipt_sha256": source_sha,
        "source_lock_verified": source_verified,
        "fp32_macro_nll": fp32_nll,
        "baseline_macro_nll": base_nll,
        "candidate_macro_nll": cand_nll,
        "delta_nll": delta_nll,
        "quantization_degradation_nats": quant_degrad,
        "quantization_recovery_ratio": eta_rec,
        "quantization_recovery_pct": 100.0 * eta_rec,
        "ppl_delta_rel": ppl_rel,
        "ppl_delta_pct": 100.0 * ppl_rel,
        "d0_rel_pct": 100.0 * d0_rel,
        "ece_delta": ece_delta,
        "ece_rel_pct": 100.0 * ece_rel,
        "worst_domain_dnll": worst_domain_dnll,
        "domains_improved_count": domains_improved,
        "domains_total_count": domains_total,
        "per_domain_dnll": per_domain_dnll,
        "footprint_ratio_vs_fp16": footprint_ratio,
        "max_footprint_ratio": cfg.max_footprint_ratio,
        "footprint_budget_ok": footprint_ok,
        "guard_ok": guard_ok,
        "pareto_locked": pareto_locked,
        "decoupling_detected": cbf_eval.decoupling_detected,
        "rollback_err": rollback_err,
        "anse_energy_delta": anse_de,
        "verdict": verdict,
    }
    digest = compute_canonical_sha256(body)
    return ImmutableVaultReceipt(**body, receipt_sha256=digest)


def verify_vault_receipt(receipt: Mapping[str, Any] | ImmutableVaultReceipt) -> bool:
    """Verify cryptographic SHA-256 provenance and mathematical consistency of a vault receipt."""
    if isinstance(receipt, ImmutableVaultReceipt):
        data = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        data = dict(receipt)
    else:
        raise TypeError("receipt must be an ImmutableVaultReceipt or Mapping")

    if data.get("schema") != CONTROLLER_SCHEMA or data.get("object") != VAULT_RECEIPT_OBJECT:
        return False
    if data.get("cost_charter") != CHARTER_COST_POLICY:
        return False

    recorded_sha = data.get("receipt_sha256")
    if not isinstance(recorded_sha, str) or not _SHA256_HEX_RE.match(recorded_sha):
        return False

    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    try:
        recomputed_sha = compute_canonical_sha256(body)
    except (TypeError, ValueError):
        return False
    if recomputed_sha != recorded_sha:
        return False

    # Cross-check key mathematical invariants to reject forged payloads with re-hashed digests
    try:
        dnll = _require_finite_float(data["delta_nll"], "delta_nll")
        ppl_rel = _require_finite_float(data["ppl_delta_rel"], "ppl_delta_rel")
        if abs(ppl_rel - compute_perplexity_delta_rel(dnll)) > 1e-9:
            return False
        expected_verdict = "PASS" if data["pareto_locked"] else "FAIL"
        if data["verdict"] != expected_verdict:
            return False
        if data["pareto_locked"] and not (
            data["guard_ok"]
            and data["footprint_budget_ok"]
            and abs(float(data["rollback_err"])) == 0.0
        ):
            return False
    except (KeyError, TypeError, ValueError):
        return False

    return True


# ---------------------------------------------------------------------------
# 7. Unified Pareto-Barrier James-Stein OFC Controller
# ---------------------------------------------------------------------------


class ParetoJSOFCController:
    """Unified Pareto-Barrier James-Stein Optimal Feedback Controller."""

    def __init__(self, config: ParetoJSOFCConfig | None = None) -> None:
        self.config = config or ParetoJSOFCConfig()

    def execute_control_cycle(
        self,
        *,
        experiment_id: str,
        domain_observations: Sequence[float],
        domain_variances: Sequence[float],
        domain_names: Sequence[str],
        a_mat: Sequence[Sequence[float]],
        b_mat: Sequence[Sequence[float]],
        q_mat: Sequence[Sequence[float]],
        r_mat: Sequence[Sequence[float]],
        anchor_d0_baseline: float,
        anchor_d0_sensitivity: Sequence[float],
        ece_delta_baseline: float,
        ece_delta_sensitivity: Sequence[float],
        domain_dnll_sensitivities: Mapping[str, Sequence[float]],
        footprint_ratio_vs_fp16: float,
        horizon: int = 8,
        shrinkage_target: float | None = None,
        fp32_nll: float | None = None,
        naive_nf4_nll: float | None = None,
        controlled_nll: float | None = None,
    ) -> ParetoJSOFCControlCycleReceipt:
        """Execute full JS estimation -> Riccati OFC + NF4 budget -> CBF projection -> SHA-256 lock."""
        if not isinstance(experiment_id, str) or not experiment_id.strip():
            raise ValueError("experiment_id must be a non-empty string")

        js_res = estimate_james_stein_multidomain(
            domain_observations,
            domain_variances,
            domain_names=domain_names,
            shrinkage_target=shrinkage_target,
            dispersion_eps=self.config.dispersion_eps,
            variance_floor=self.config.variance_floor,
        )

        riccati_res = solve_discrete_riccati_ofc(
            a_mat=a_mat,
            b_mat=b_mat,
            q_mat=q_mat,
            r_mat=r_mat,
            x0=js_res.shrunk_estimates,
            horizon=horizon,
            footprint_ratio_vs_fp16=footprint_ratio_vs_fp16,
            max_footprint_ratio=self.config.max_footprint_ratio,
            fp32_nll=fp32_nll,
            naive_nf4_nll=naive_nf4_nll,
            controlled_nll=controlled_nll,
        )

        domain_baselines = {
            name: val
            for name, val in zip(js_res.domain_names, js_res.shrunk_estimates, strict=True)
        }
        barriers = build_joint_safety_barriers(
            anchor_d0_baseline=anchor_d0_baseline,
            anchor_d0_sensitivity=anchor_d0_sensitivity,
            ece_delta_baseline=ece_delta_baseline,
            ece_delta_sensitivity=ece_delta_sensitivity,
            domain_dnll_baselines=domain_baselines,
            domain_dnll_sensitivities=domain_dnll_sensitivities,
            config=self.config,
        )
        cbf_res = project_cbf_active_set(
            riccati_res.budget_scaled_initial_control,
            barriers,
            config=self.config,
        )

        guard_ok = bool(cbf_res.guard_ok and riccati_res.footprint_budget_compliant)
        pareto_locked = bool(guard_ok and cbf_res.pareto_locked)
        verdict = "PASS" if pareto_locked else "FAIL"
        anse_de = cbf_res.anse_energy_delta if guard_ok else ANSE_MAXIMUM_PAIN

        body: dict[str, Any] = {
            "schema": CONTROLLER_SCHEMA,
            "object": CONTROL_CYCLE_OBJECT,
            "experiment_id": experiment_id,
            "cost_charter": CHARTER_COST_POLICY,
            "james_stein": js_res.to_dict(),
            "riccati_ofc": riccati_res.to_dict(),
            "cbf_projection": cbf_res.to_dict(),
            "guard_ok": guard_ok,
            "pareto_locked": pareto_locked,
            "rollback_err": cbf_res.rollback_err,
            "verdict": verdict,
            "anse_energy_delta": anse_de,
        }
        digest = compute_canonical_sha256(body)
        return ParetoJSOFCControlCycleReceipt(**body, receipt_sha256=digest)


def verify_control_cycle_receipt(
    receipt: Mapping[str, Any] | ParetoJSOFCControlCycleReceipt,
) -> bool:
    """Verify SHA-256 provenance of a unified control cycle receipt."""
    if isinstance(receipt, ParetoJSOFCControlCycleReceipt):
        data = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        data = dict(receipt)
    else:
        raise TypeError("receipt must be a ParetoJSOFCControlCycleReceipt or Mapping")

    if data.get("schema") != CONTROLLER_SCHEMA or data.get("object") != CONTROL_CYCLE_OBJECT:
        return False
    if data.get("cost_charter") != CHARTER_COST_POLICY:
        return False
    recorded_sha = data.get("receipt_sha256")
    if not isinstance(recorded_sha, str) or not _SHA256_HEX_RE.match(recorded_sha):
        return False
    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    try:
        return compute_canonical_sha256(body) == recorded_sha
    except (TypeError, ValueError):
        return False
