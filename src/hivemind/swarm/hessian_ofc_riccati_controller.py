# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""NEURAL-CTRL-DYN-65: Hessian-Preconditioned Riccati Optimal Feedback Controller with
Multi-Domain Pareto Barrier for Rank-d NF4 Recovery (PILOT14 & PILOT18).

Cleanroom Python 3.11+ standard-library + NumPy controller operating strictly on CPU
with zero GPU requirements, zero external network egress, zero subprocess calls, and
full adherence to the Project HiveMind ``0.00 EUR / 0.00 USD`` non-monetary charter.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

CHARTER_COST_POLICY: str = "0.00 EUR / 0.00 USD"
SCHEMA_VERSION: str = "hivemind.hessian_ofc_riccati_controller/1"
LAYER_RECEIPT_OBJECT: str = "hessian_ofc_riccati_layer_gain_receipt"
HORIZON_SOLUTION_OBJECT: str = "hessian_ofc_riccati_horizon_solution"
PARETO_RESULT_OBJECT: str = "hessian_ofc_pareto_trust_region_result"
SYNTHESIS_RECEIPT_OBJECT: str = "hessian_ofc_riccati_synthesis_receipt"

ANSE_MAXIMUM_PAIN: float = 1e6
RECOVERY_DENOM_EPS: float = 1e-12
SYMMETRY_TOL: float = 1e-8
PSD_EIG_TOL: float = 1e-9

PILOT18_CANONICAL_DOMAINS: tuple[str, ...] = (
    "D0_general_prose",
    "D1_python_systems_code",
    "D2_formal_math_lean4",
    "D3_computational_physics",
)
PILOT18_WINNER_ARM: str = "ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"
PILOT18_LOCK_PATH: str = (
    "pilots_offload/pilot18_llm_guided_qwen25_15b_nf4_d4_ofc/"
    "pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json"
)
PILOT14_LOCK_FILENAME: str = "pilot14_modernbert_base_vault.lock.json"

_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdef")


# ---------------------------------------------------------------------------
# Strict Validation & Canonical Sorted-JSON SHA-256 Provenance Helpers
# ---------------------------------------------------------------------------


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite real number")
    return _normalize_zero(out)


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


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def _to_float_vector(raw: Any, name: str, *, expected_len: int | None = None) -> np.ndarray:
    if isinstance(raw, (str, bytes)):
        raise ValueError(f"{name} must be a 1D numeric sequence")
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_:
            raise ValueError(f"{name} must not contain boolean values")
        arr = np.asarray(raw, dtype=np.float64)
    elif isinstance(raw, Sequence):
        values = [_require_finite_float(item, f"{name}[{idx}]") for idx, item in enumerate(raw)]
        arr = np.asarray(values, dtype=np.float64)
    else:
        raise ValueError(f"{name} must be a 1D numeric sequence or ndarray")
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D vector")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite entries")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"{name} must have length {expected_len} (got {arr.shape[0]})")
    return arr


def _to_float_matrix(raw: Any, name: str) -> np.ndarray:
    if isinstance(raw, (str, bytes)):
        raise ValueError(f"{name} must be a 2D numeric matrix")
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_:
            raise ValueError(f"{name} must not contain boolean values")
        arr = np.asarray(raw, dtype=np.float64)
    elif isinstance(raw, Sequence):
        if len(raw) == 0:
            raise ValueError(f"{name} must be a non-empty 2D matrix")
        rows: list[list[float]] = []
        row_width: int | None = None
        for r_idx, row in enumerate(raw):
            if isinstance(row, (str, bytes)) or not isinstance(row, (Sequence, np.ndarray)):
                raise ValueError(f"{name}[{r_idx}] must be a 1D numeric row")
            vec = _to_float_vector(row, f"{name}[{r_idx}]")
            if row_width is None:
                row_width = int(vec.shape[0])
            elif int(vec.shape[0]) != row_width:
                raise ValueError(f"{name} rows must have uniform width")
            rows.append([float(v) for v in vec])
        arr = np.asarray(rows, dtype=np.float64)
    else:
        raise ValueError(f"{name} must be a 2D numeric sequence or ndarray")
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite entries")
    return arr


def _require_symmetric_psd_matrix(
    raw: Any,
    name: str,
    *,
    expected_dim: int | None = None,
) -> np.ndarray:
    mat = _to_float_matrix(raw, name)
    if mat.shape[0] != mat.shape[1]:
        raise ValueError(f"{name} must be square (got {mat.shape})")
    if expected_dim is not None and mat.shape[0] != expected_dim:
        raise ValueError(f"{name} must have dimension {expected_dim}x{expected_dim}")
    asym = float(np.max(np.abs(mat - mat.T)))
    if asym > SYMMETRY_TOL * (1.0 + float(np.max(np.abs(mat)))):
        raise ValueError(f"{name} must be symmetric (max asymmetry {asym:.3e})")
    sym = 0.5 * (mat + mat.T)
    min_eig = float(np.min(np.linalg.eigvalsh(sym)))
    scale = max(1.0, float(np.max(np.abs(sym))))
    if min_eig < -PSD_EIG_TOL * scale:
        raise ValueError(f"{name} must be positive semidefinite (min eigenvalue {min_eig:.3e})")
    return sym


def _vec_to_tuple(arr: np.ndarray) -> tuple[float, ...]:
    return tuple(_normalize_zero(float(v)) for v in arr.tolist())


def _mat_to_tuples(arr: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(_normalize_zero(float(v)) for v in row) for row in arr.tolist())


def _canonicalize_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError("Cannot canonicalize non-finite float value")
        return _normalize_zero(fval)
    if isinstance(value, np.ndarray):
        return [_canonicalize_value(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(item) for item in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key in sorted(value.keys(), key=lambda k: str(k)):
            if not isinstance(key, str):
                raise ValueError("Canonical JSON object keys must be str")
            out[key] = _canonicalize_value(value[key])
        return out
    raise ValueError(f"Unsupported value type for canonical JSON: {type(value).__name__}")


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize ``payload`` into deterministic sorted-key canonical JSON bytes."""
    if not isinstance(payload, Mapping):
        raise ValueError("canonical_json_bytes expects a Mapping payload")
    canonical = _canonicalize_value(payload)
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def compute_canonical_sha256(
    payload: Mapping[str, Any],
    *,
    exclude_keys: Sequence[str] = (),
) -> str:
    """Compute a deterministic SHA-256 digest over canonical sorted-JSON float64 summaries."""
    if not isinstance(payload, Mapping):
        raise ValueError("compute_canonical_sha256 expects a Mapping payload")
    excluded = set(exclude_keys)
    filtered = {k: v for k, v in payload.items() if k not in excluded}
    return hashlib.sha256(canonical_json_bytes(filtered)).hexdigest()


# ---------------------------------------------------------------------------
# Immutable Configuration, Input Specification & Audit Receipt Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HessianOFCConfig:
    """Immutable configuration for the Hessian-Preconditioned Riccati OFC & Pareto barrier."""

    rank_d: int = 4
    num_domains: int = 4
    min_damping_ridge: float = 1e-6
    pareto_margin_nll: float = 0.0
    max_ece_delta: float = 0.0
    curvature_eps: float = 1e-12
    svd_cond_threshold: float = 1e10
    charter_cost_policy: str = CHARTER_COST_POLICY

    def __post_init__(self) -> None:
        object.__setattr__(self, "rank_d", _require_positive_int(self.rank_d, "rank_d"))
        object.__setattr__(
            self, "num_domains", _require_positive_int(self.num_domains, "num_domains")
        )
        object.__setattr__(
            self,
            "min_damping_ridge",
            _require_positive_float(self.min_damping_ridge, "min_damping_ridge"),
        )
        object.__setattr__(
            self,
            "pareto_margin_nll",
            _require_non_negative_float(self.pareto_margin_nll, "pareto_margin_nll"),
        )
        object.__setattr__(
            self,
            "max_ece_delta",
            _require_non_negative_float(self.max_ece_delta, "max_ece_delta"),
        )
        object.__setattr__(
            self,
            "curvature_eps",
            _require_positive_float(self.curvature_eps, "curvature_eps"),
        )
        cond_thr = _require_positive_float(self.svd_cond_threshold, "svd_cond_threshold")
        if cond_thr <= 1.0:
            raise ValueError("svd_cond_threshold must be strictly greater than 1.0")
        object.__setattr__(self, "svd_cond_threshold", cond_thr)
        if self.charter_cost_policy != CHARTER_COST_POLICY:
            raise ValueError(f"charter_cost_policy must equal {CHARTER_COST_POLICY!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_d": self.rank_d,
            "num_domains": self.num_domains,
            "min_damping_ridge": self.min_damping_ridge,
            "pareto_margin_nll": self.pareto_margin_nll,
            "max_ece_delta": self.max_ece_delta,
            "curvature_eps": self.curvature_eps,
            "svd_cond_threshold": self.svd_cond_threshold,
            "charter_cost_policy": self.charter_cost_policy,
        }


@dataclass(frozen=True)
class LayerDynamicsSpec:
    """Immutable discrete-time linear layer dynamics and NF4 curvature specification."""

    layer_id: str
    state_matrix_a: tuple[tuple[float, ...], ...]
    control_matrix_b: tuple[tuple[float, ...], ...]
    state_cost_q: tuple[tuple[float, ...], ...]
    control_cost_r: tuple[tuple[float, ...], ...]
    nf4_residual_matrix: tuple[tuple[float, ...], ...] | None = None
    curvature_weights: tuple[float, ...] | tuple[tuple[float, ...], ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "layer_id", _require_non_empty_str(self.layer_id, "layer_id"))
        a_mat = _to_float_matrix(self.state_matrix_a, "state_matrix_a")
        if a_mat.shape[0] != a_mat.shape[1]:
            raise ValueError(f"state_matrix_a must be square (got {a_mat.shape})")
        s_dim = int(a_mat.shape[0])
        b_mat = _to_float_matrix(self.control_matrix_b, "control_matrix_b")
        if b_mat.shape[0] != s_dim:
            raise ValueError(
                f"control_matrix_b row count ({b_mat.shape[0]}) must match state_dim ({s_dim})"
            )
        c_dim = int(b_mat.shape[1])
        q_mat = _require_symmetric_psd_matrix(self.state_cost_q, "state_cost_q", expected_dim=s_dim)
        r_mat = _require_symmetric_psd_matrix(
            self.control_cost_r, "control_cost_r", expected_dim=c_dim
        )

        object.__setattr__(self, "state_matrix_a", _mat_to_tuples(a_mat))
        object.__setattr__(self, "control_matrix_b", _mat_to_tuples(b_mat))
        object.__setattr__(self, "state_cost_q", _mat_to_tuples(q_mat))
        object.__setattr__(self, "control_cost_r", _mat_to_tuples(r_mat))

        target_cols = s_dim
        if self.nf4_residual_matrix is not None:
            res_mat = _to_float_matrix(self.nf4_residual_matrix, "nf4_residual_matrix")
            object.__setattr__(self, "nf4_residual_matrix", _mat_to_tuples(res_mat))
            target_cols = int(res_mat.shape[1])

        if self.curvature_weights is not None:
            raw_cw = self.curvature_weights
            is_2d = (
                isinstance(raw_cw, np.ndarray) and raw_cw.ndim == 2
            ) or (
                isinstance(raw_cw, Sequence)
                and not isinstance(raw_cw, (str, bytes))
                and len(raw_cw) > 0
                and isinstance(raw_cw[0], (Sequence, np.ndarray))
                and not isinstance(raw_cw[0], (str, bytes))
            )
            if is_2d:
                cw_mat = _require_symmetric_psd_matrix(
                    raw_cw, "curvature_weights", expected_dim=target_cols
                )
                object.__setattr__(self, "curvature_weights", _mat_to_tuples(cw_mat))
            else:
                cw_vec = _to_float_vector(raw_cw, "curvature_weights", expected_len=target_cols)
                if bool(np.any(cw_vec < 0.0)):
                    raise ValueError("curvature_weights diagonal entries must be non-negative")
                object.__setattr__(self, "curvature_weights", _vec_to_tuple(cw_vec))

    @property
    def state_dim(self) -> int:
        return len(self.state_matrix_a)

    @property
    def control_dim(self) -> int:
        return len(self.control_cost_r)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "state_dim": self.state_dim,
            "control_dim": self.control_dim,
            "state_matrix_a": [list(row) for row in self.state_matrix_a],
            "control_matrix_b": [list(row) for row in self.control_matrix_b],
            "state_cost_q": [list(row) for row in self.state_cost_q],
            "control_cost_r": [list(row) for row in self.control_cost_r],
            "nf4_residual_matrix": (
                None
                if self.nf4_residual_matrix is None
                else [list(row) for row in self.nf4_residual_matrix]
            ),
            "curvature_weights": (
                None
                if self.curvature_weights is None
                else (
                    [list(row) for row in self.curvature_weights]
                    if isinstance(self.curvature_weights[0], tuple)
                    else list(self.curvature_weights)
                )
            ),
        }


@dataclass(frozen=True)
class DomainCurvatureProbe:
    """Immutable second-order domain Taylor probe for Pareto NLL & ECE barrier gating."""

    domain_id: str
    nll_nf4: float
    gradient: tuple[float, ...]
    hessian: tuple[tuple[float, ...], ...]
    nll_fp16: float | None = None
    ece_base: float = 0.0
    ece_delta_unit: float = 0.0
    ece_gradient: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain_id", _require_non_empty_str(self.domain_id, "domain_id"))
        object.__setattr__(self, "nll_nf4", _require_non_negative_float(self.nll_nf4, "nll_nf4"))
        if self.nll_fp16 is not None:
            object.__setattr__(
                self, "nll_fp16", _require_non_negative_float(self.nll_fp16, "nll_fp16")
            )
        ece_b = _require_non_negative_float(self.ece_base, "ece_base")
        if ece_b > 1.0:
            raise ValueError("ece_base must lie in [0.0, 1.0]")
        object.__setattr__(self, "ece_base", ece_b)
        object.__setattr__(
            self, "ece_delta_unit", _require_finite_float(self.ece_delta_unit, "ece_delta_unit")
        )

        g_vec = _to_float_vector(self.gradient, "gradient")
        dim = int(g_vec.shape[0])
        object.__setattr__(self, "gradient", _vec_to_tuple(g_vec))

        raw_h = self.hessian
        is_1d_diag = (
            isinstance(raw_h, np.ndarray) and raw_h.ndim == 1
        ) or (
            isinstance(raw_h, Sequence)
            and not isinstance(raw_h, (str, bytes))
            and len(raw_h) > 0
            and not isinstance(raw_h[0], (Sequence, np.ndarray))
        )
        if is_1d_diag:
            h_diag = _to_float_vector(raw_h, "hessian", expected_len=dim)
            if bool(np.any(h_diag < 0.0)):
                raise ValueError("hessian diagonal entries must be non-negative")
            h_mat = np.diag(h_diag)
        else:
            h_mat = _require_symmetric_psd_matrix(raw_h, "hessian", expected_dim=dim)
        object.__setattr__(self, "hessian", _mat_to_tuples(h_mat))

        if self.ece_gradient is not None:
            eg_vec = _to_float_vector(self.ece_gradient, "ece_gradient", expected_len=dim)
            object.__setattr__(self, "ece_gradient", _vec_to_tuple(eg_vec))

    @property
    def control_dim(self) -> int:
        return len(self.gradient)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "nll_nf4": self.nll_nf4,
            "nll_fp16": self.nll_fp16,
            "ece_base": self.ece_base,
            "ece_delta_unit": self.ece_delta_unit,
            "gradient": list(self.gradient),
            "hessian": [list(row) for row in self.hessian],
            "ece_gradient": None if self.ece_gradient is None else list(self.ece_gradient),
        }


@dataclass(frozen=True)
class LayerGainReceipt:
    """Immutable per-layer Riccati gain, spectral contraction, Lyapunov, and rank-d SVD receipt."""

    schema: str
    object_type: str
    layer_id: str
    layer_index: int
    state_dim: int
    control_dim: int
    requested_rank: int
    effective_rank: int
    gain_k: tuple[tuple[float, ...], ...]
    riccati_p: tuple[tuple[float, ...], ...]
    adapter_u: tuple[tuple[float, ...], ...]
    adapter_v: tuple[tuple[float, ...], ...]
    open_loop_spectral_radius: float
    closed_loop_spectral_radius: float
    damping_ridge_applied: float
    solver_method: str
    lyapunov_value_in: float
    lyapunov_value_out: float
    lyapunov_drop: float
    lyapunov_stage_cost: float
    lyapunov_identity_residual: float
    lyapunov_monotone: bool
    weighted_reconstruction_err: float
    weighted_energy_captured: float
    optimal_control_u: tuple[float, ...]
    charter_cost_policy: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "layer_id": self.layer_id,
            "layer_index": self.layer_index,
            "state_dim": self.state_dim,
            "control_dim": self.control_dim,
            "requested_rank": self.requested_rank,
            "effective_rank": self.effective_rank,
            "gain_k": [list(row) for row in self.gain_k],
            "riccati_p": [list(row) for row in self.riccati_p],
            "adapter_u": [list(row) for row in self.adapter_u],
            "adapter_v": [list(row) for row in self.adapter_v],
            "open_loop_spectral_radius": self.open_loop_spectral_radius,
            "closed_loop_spectral_radius": self.closed_loop_spectral_radius,
            "damping_ridge_applied": self.damping_ridge_applied,
            "solver_method": self.solver_method,
            "lyapunov_value_in": self.lyapunov_value_in,
            "lyapunov_value_out": self.lyapunov_value_out,
            "lyapunov_drop": self.lyapunov_drop,
            "lyapunov_stage_cost": self.lyapunov_stage_cost,
            "lyapunov_identity_residual": self.lyapunov_identity_residual,
            "lyapunov_monotone": self.lyapunov_monotone,
            "weighted_reconstruction_err": self.weighted_reconstruction_err,
            "weighted_energy_captured": self.weighted_energy_captured,
            "optimal_control_u": list(self.optimal_control_u),
            "charter_cost_policy": self.charter_cost_policy,
            "receipt_sha256": self.receipt_sha256,
        }


@dataclass(frozen=True)
class RiccatiHorizonSolution:
    """Immutable finite-horizon discrete Riccati recursion solution with Lyapunov audit."""

    schema: str
    object_type: str
    num_layers: int
    state_dim: int
    total_control_dim: int
    layer_receipts: tuple[LayerGainReceipt, ...]
    terminal_riccati_p: tuple[tuple[float, ...], ...]
    optimal_controls: tuple[tuple[float, ...], ...]
    flat_optimal_control: tuple[float, ...]
    state_trajectory: tuple[tuple[float, ...], ...]
    lyapunov_values: tuple[float, ...]
    lyapunov_monotone_all: bool
    max_closed_loop_spectral_radius: float
    all_layers_contracting: bool
    total_stage_cost: float
    charter_cost_policy: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "num_layers": self.num_layers,
            "state_dim": self.state_dim,
            "total_control_dim": self.total_control_dim,
            "layer_receipt_digests": [lr.receipt_sha256 for lr in self.layer_receipts],
            "terminal_riccati_p": [list(row) for row in self.terminal_riccati_p],
            "optimal_controls": [list(u) for u in self.optimal_controls],
            "flat_optimal_control": list(self.flat_optimal_control),
            "state_trajectory": [list(x) for x in self.state_trajectory],
            "lyapunov_values": list(self.lyapunov_values),
            "lyapunov_monotone_all": self.lyapunov_monotone_all,
            "max_closed_loop_spectral_radius": self.max_closed_loop_spectral_radius,
            "all_layers_contracting": self.all_layers_contracting,
            "total_stage_cost": self.total_stage_cost,
            "charter_cost_policy": self.charter_cost_policy,
            "receipt_sha256": self.receipt_sha256,
        }


@dataclass(frozen=True)
class ParetoTrustRegionResult:
    """Immutable multi-domain quadratic Pareto trust-region & ECE barrier decision."""

    schema: str
    object_type: str
    num_domains: int
    domain_ids: tuple[str, ...]
    alpha: float
    alpha_pareto_lower: float
    alpha_pareto_upper: float
    alpha_max_per_domain: tuple[float, ...]
    per_domain_directional_grad: tuple[float, ...]
    per_domain_directional_curv: tuple[float, ...]
    per_domain_uncontrolled_dnll: tuple[float, ...]
    per_domain_predicted_dnll: tuple[float, ...]
    per_domain_predicted_dece: tuple[float, ...]
    mean_predicted_dnll: float
    mean_predicted_dece: float
    pareto_satisfied: bool
    ece_guard_satisfied: bool
    damped: bool
    vetoed: bool
    veto_reason: str | None
    blocking_domains: tuple[str, ...]
    anse_energy: float
    charter_cost_policy: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "num_domains": self.num_domains,
            "domain_ids": list(self.domain_ids),
            "alpha": self.alpha,
            "alpha_pareto_lower": self.alpha_pareto_lower,
            "alpha_pareto_upper": self.alpha_pareto_upper,
            "alpha_max_per_domain": list(self.alpha_max_per_domain),
            "per_domain_directional_grad": list(self.per_domain_directional_grad),
            "per_domain_directional_curv": list(self.per_domain_directional_curv),
            "per_domain_uncontrolled_dnll": list(self.per_domain_uncontrolled_dnll),
            "per_domain_predicted_dnll": list(self.per_domain_predicted_dnll),
            "per_domain_predicted_dece": list(self.per_domain_predicted_dece),
            "mean_predicted_dnll": self.mean_predicted_dnll,
            "mean_predicted_dece": self.mean_predicted_dece,
            "pareto_satisfied": self.pareto_satisfied,
            "ece_guard_satisfied": self.ece_guard_satisfied,
            "damped": self.damped,
            "vetoed": self.vetoed,
            "veto_reason": self.veto_reason,
            "blocking_domains": list(self.blocking_domains),
            "anse_energy": self.anse_energy,
            "charter_cost_policy": self.charter_cost_policy,
            "receipt_sha256": self.receipt_sha256,
        }


@dataclass(frozen=True)
class HessianOFCSynthesisReceipt:
    """Immutable end-to-end NF4 Hessian OFC Riccati & Pareto synthesis audit receipt."""

    schema: str
    object_type: str
    experiment_id: str
    arm_name: str
    verdict: str
    rank_d: int
    num_layers: int
    num_domains: int
    domain_ids: tuple[str, ...]
    alpha: float
    damped: bool
    vetoed: bool
    veto_reason: str | None
    blocking_domains: tuple[str, ...]
    layer_receipts: tuple[LayerGainReceipt, ...]
    applied_controls: tuple[tuple[float, ...], ...]
    closed_loop_trajectory: tuple[tuple[float, ...], ...]
    optimal_lyapunov_values: tuple[float, ...]
    lyapunov_descent_verified: bool
    max_closed_loop_spectral_radius: float
    all_layers_contracting: bool
    per_domain_nll_nf4: tuple[float, ...]
    per_domain_nll_post: tuple[float, ...]
    per_domain_dnll: tuple[float, ...]
    per_domain_ppl_rel_pct: tuple[float, ...]
    per_domain_nf4_recovery_pct: tuple[float, ...]
    per_domain_ece_base: tuple[float, ...]
    per_domain_ece_post: tuple[float, ...]
    per_domain_ece_delta: tuple[float, ...]
    mean_nll_nf4: float
    mean_nll_post: float
    mean_nll_fp16: float | None
    mean_dnll: float
    ppl_rel_pct: float
    nf4_recovery_pct: float
    mean_ece_base: float
    mean_ece_post: float
    mean_ece_delta: float
    ece_rel_pct: float
    domains_improved: int
    domains_non_regressed: int
    pareto_satisfied: bool
    ece_guard_satisfied: bool
    anse_energy: float
    horizon_receipt_sha256: str
    pareto_receipt_sha256: str
    charter_cost_policy: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "experiment_id": self.experiment_id,
            "arm_name": self.arm_name,
            "verdict": self.verdict,
            "rank_d": self.rank_d,
            "num_layers": self.num_layers,
            "num_domains": self.num_domains,
            "domain_ids": list(self.domain_ids),
            "alpha": self.alpha,
            "damped": self.damped,
            "vetoed": self.vetoed,
            "veto_reason": self.veto_reason,
            "blocking_domains": list(self.blocking_domains),
            "layer_receipt_digests": [lr.receipt_sha256 for lr in self.layer_receipts],
            "applied_controls": [list(u) for u in self.applied_controls],
            "closed_loop_trajectory": [list(x) for x in self.closed_loop_trajectory],
            "optimal_lyapunov_values": list(self.optimal_lyapunov_values),
            "lyapunov_descent_verified": self.lyapunov_descent_verified,
            "max_closed_loop_spectral_radius": self.max_closed_loop_spectral_radius,
            "all_layers_contracting": self.all_layers_contracting,
            "per_domain_nll_nf4": list(self.per_domain_nll_nf4),
            "per_domain_nll_post": list(self.per_domain_nll_post),
            "per_domain_dnll": list(self.per_domain_dnll),
            "per_domain_ppl_rel_pct": list(self.per_domain_ppl_rel_pct),
            "per_domain_nf4_recovery_pct": list(self.per_domain_nf4_recovery_pct),
            "per_domain_ece_base": list(self.per_domain_ece_base),
            "per_domain_ece_post": list(self.per_domain_ece_post),
            "per_domain_ece_delta": list(self.per_domain_ece_delta),
            "mean_nll_nf4": self.mean_nll_nf4,
            "mean_nll_post": self.mean_nll_post,
            "mean_nll_fp16": self.mean_nll_fp16,
            "mean_dnll": self.mean_dnll,
            "ppl_rel_pct": self.ppl_rel_pct,
            "nf4_recovery_pct": self.nf4_recovery_pct,
            "mean_ece_base": self.mean_ece_base,
            "mean_ece_post": self.mean_ece_post,
            "mean_ece_delta": self.mean_ece_delta,
            "ece_rel_pct": self.ece_rel_pct,
            "domains_improved": self.domains_improved,
            "domains_non_regressed": self.domains_non_regressed,
            "pareto_satisfied": self.pareto_satisfied,
            "ece_guard_satisfied": self.ece_guard_satisfied,
            "anse_energy": self.anse_energy,
            "horizon_receipt_sha256": self.horizon_receipt_sha256,
            "pareto_receipt_sha256": self.pareto_receipt_sha256,
            "charter_cost_policy": self.charter_cost_policy,
            "receipt_sha256": self.receipt_sha256,
        }


# ---------------------------------------------------------------------------
# Numerically Stable Linear Algebra & Curvature-Weighted SVD Primitives
# ---------------------------------------------------------------------------


def _solve_psd_linear_system(
    s_mat: np.ndarray,
    rhs: np.ndarray,
    *,
    min_damping_ridge: float,
    svd_cond_threshold: float,
) -> tuple[np.ndarray, float, str]:
    """Solve ``(S + ridge * I) X = rhs`` without matrix inversion via Cholesky or SVD fallback."""
    s_sym = 0.5 * (s_mat + s_mat.T)
    n = s_sym.shape[0]
    eigs = np.linalg.eigvalsh(s_sym)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])

    ridge = 0.0
    if min_eig < min_damping_ridge:
        ridge = max(min_damping_ridge, min_damping_ridge - min_eig)

    s_reg = s_sym + ridge * np.eye(n, dtype=np.float64)
    eff_min = min_eig + ridge
    eff_max = max_eig + ridge
    cond = eff_max / max(eff_min, 1e-30)

    if cond <= svd_cond_threshold:
        chol = np.linalg.cholesky(s_reg)
        y = np.linalg.solve(chol, rhs)
        sol = np.linalg.solve(chol.T, y)
        return sol, _normalize_zero(ridge), "cholesky"

    # Ill-conditioned block: ridge-guarded SVD pseudoinverse solve avoids inversion blow-up
    u_svd, sigma, vt_svd = np.linalg.svd(s_reg, full_matrices=False)
    cutoff = max(min_damping_ridge * 1e-3, eff_max * 1e-12)
    inv_sigma = np.where(sigma > cutoff, 1.0 / sigma, 0.0)
    sol = vt_svd.T @ (inv_sigma[:, None] * (u_svd.T @ rhs))
    return sol, _normalize_zero(ridge), "svd"


def _project_curvature_weighted_low_rank_svd(
    target_matrix: np.ndarray,
    curvature_weights: tuple[float, ...] | tuple[tuple[float, ...], ...] | None,
    *,
    rank_d: int,
    min_damping_ridge: float,
) -> tuple[np.ndarray, np.ndarray, int, float, float]:
    """Compute exact rank-r Eckart-Young curvature-weighted SVD factors ``(U, V)``.

    Minimizes ``||(M - U @ V.T) @ H_eff^{1/2}||_F^2`` over ``rank(U @ V.T) <= r`` where
    ``r = min(rank_d, m, n)`` and signs are canonicalized for bit-exact CPU determinism.
    """
    m_rows, n_cols = target_matrix.shape
    eff_rank = min(rank_d, m_rows, n_cols)

    if curvature_weights is None:
        h_half = np.eye(n_cols, dtype=np.float64)
        h_inv_half = h_half
    elif isinstance(curvature_weights[0], tuple):
        h_mat = np.asarray(curvature_weights, dtype=np.float64)
        h_sym = 0.5 * (h_mat + h_mat.T)
        eigvals, eigvecs = np.linalg.eigh(h_sym)
        eig_eff = np.maximum(eigvals, 0.0) + min_damping_ridge
        h_half = (eigvecs * np.sqrt(eig_eff)) @ eigvecs.T
        h_inv_half = (eigvecs * (1.0 / np.sqrt(eig_eff))) @ eigvecs.T
    else:
        h_diag = np.asarray(curvature_weights, dtype=np.float64)
        s_diag = np.sqrt(np.maximum(h_diag, 0.0) + min_damping_ridge)
        h_half = np.diag(s_diag)
        h_inv_half = np.diag(1.0 / s_diag)

    weighted = target_matrix @ h_half
    u_full, s_vals, vt_full = np.linalg.svd(weighted, full_matrices=False)

    u_r = u_full[:, :eff_rank].copy()
    v_r = vt_full[:eff_rank, :].T.copy()
    s_r = s_vals[:eff_rank]

    # Deterministic column sign canonicalization across BLAS/LAPACK backends
    for idx in range(eff_rank):
        pivot = int(np.argmax(np.abs(u_r[:, idx])))
        if u_r[pivot, idx] < 0.0:
            u_r[:, idx] = -u_r[:, idx]
            v_r[:, idx] = -v_r[:, idx]

    sqrt_s = np.sqrt(np.maximum(s_r, 0.0))
    adapter_u = u_r * sqrt_s[None, :]
    adapter_v = (h_inv_half @ v_r) * sqrt_s[None, :]

    reconstructed = adapter_u @ adapter_v.T
    weighted_err = float(np.linalg.norm((target_matrix - reconstructed) @ h_half, ord="fro"))
    total_energy_sq = float(np.sum(s_vals * s_vals))
    captured_energy_sq = float(np.sum(s_r * s_r))
    energy_frac = 1.0 if total_energy_sq <= 1e-30 else min(1.0, captured_energy_sq / total_energy_sq)
    return adapter_u, adapter_v, eff_rank, _normalize_zero(weighted_err), _normalize_zero(energy_frac)


# ---------------------------------------------------------------------------
# Core Algorithms: Backward Finite-Horizon Riccati, Pareto Barrier, Orchestrator
# ---------------------------------------------------------------------------


def solve_discrete_riccati_horizon(
    layers: Sequence[LayerDynamicsSpec],
    *,
    terminal_cost_q: Sequence[Sequence[float]] | np.ndarray | None = None,
    config: HessianOFCConfig | None = None,
    initial_state: Sequence[float] | np.ndarray | None = None,
) -> RiccatiHorizonSolution:
    """Solve finite-horizon discrete-time Riccati recursion with Lyapunov check & rank-d SVD.

    Backward recursion for ``l = L - 1, ..., 0``:
      - ``P_L = Q_L``
      - ``S_l = R_l + B_l^T P_{l+1} B_l``
      - ``K_l = S_l^{-1} B_l^T P_{l+1} A_l`` (via ridge-guarded Cholesky / SVD)
      - ``P_l = 0.5 * (P_l_raw + P_l_raw^T)`` with exact Joseph stabilization preserving PSD
        symmetry and the Lyapunov identity
        ``x_l^T P_l x_l - x_{l+1}^T P_{l+1} x_{l+1} = x_l^T Q_l x_l + u_l*^T R_l u_l* >= 0``.
    """
    cfg = config if config is not None else HessianOFCConfig()
    if not isinstance(cfg, HessianOFCConfig):
        raise ValueError("config must be a HessianOFCConfig instance")
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence) or len(layers) == 0:
        raise ValueError("layers must be a non-empty sequence of LayerDynamicsSpec")
    for idx, layer in enumerate(layers):
        if not isinstance(layer, LayerDynamicsSpec):
            raise ValueError(f"layers[{idx}] must be a LayerDynamicsSpec instance")

    num_layers = len(layers)
    state_dim = layers[0].state_dim
    seen_layer_ids: set[str] = set()
    for idx, layer in enumerate(layers):
        if layer.state_dim != state_dim:
            raise ValueError(
                f"layers[{idx}] state_dim ({layer.state_dim}) must match layer 0 ({state_dim})"
            )
        if layer.layer_id in seen_layer_ids:
            raise ValueError(f"Duplicate layer_id detected: {layer.layer_id!r}")
        seen_layer_ids.add(layer.layer_id)

    if terminal_cost_q is None:
        p_terminal = np.asarray(layers[-1].state_cost_q, dtype=np.float64)
    else:
        p_terminal = _require_symmetric_psd_matrix(
            terminal_cost_q, "terminal_cost_q", expected_dim=state_dim
        )

    if initial_state is None:
        x0 = np.ones(state_dim, dtype=np.float64) / math.sqrt(float(state_dim))
    else:
        x0 = _to_float_vector(initial_state, "initial_state", expected_len=state_dim)

    # Backward Riccati recursion: l = L - 1 .. 0
    p_seq: list[np.ndarray] = [np.zeros((state_dim, state_dim), dtype=np.float64)] * (
        num_layers + 1
    )
    p_seq[num_layers] = 0.5 * (p_terminal + p_terminal.T)

    k_list: list[np.ndarray] = [np.zeros((1, 1), dtype=np.float64)] * num_layers
    r_eff_list: list[np.ndarray] = [np.zeros((1, 1), dtype=np.float64)] * num_layers
    ridge_list: list[float] = [0.0] * num_layers
    solver_list: list[str] = ["cholesky"] * num_layers
    open_rho_list: list[float] = [0.0] * num_layers
    closed_rho_list: list[float] = [0.0] * num_layers

    for idx in range(num_layers - 1, -1, -1):
        layer = layers[idx]
        a_mat = np.asarray(layer.state_matrix_a, dtype=np.float64)
        b_mat = np.asarray(layer.control_matrix_b, dtype=np.float64)
        q_mat = np.asarray(layer.state_cost_q, dtype=np.float64)
        r_mat = np.asarray(layer.control_cost_r, dtype=np.float64)
        p_next = p_seq[idx + 1]

        s_mat = r_mat + b_mat.T @ p_next @ b_mat
        rhs = b_mat.T @ p_next @ a_mat
        k_mat, applied_ridge, solver_method = _solve_psd_linear_system(
            s_mat,
            rhs,
            min_damping_ridge=cfg.min_damping_ridge,
            svd_cond_threshold=cfg.svd_cond_threshold,
        )
        r_eff = r_mat + applied_ridge * np.eye(layer.control_dim, dtype=np.float64)
        a_cl = a_mat - b_mat @ k_mat

        # Riccati update with explicit PSD symmetrization and Joseph fallback for SVD solves
        if solver_method == "cholesky":
            p_raw = q_mat + a_mat.T @ p_next @ a_cl
        else:
            p_raw = q_mat + k_mat.T @ r_eff @ k_mat + a_cl.T @ p_next @ a_cl
        p_sym = 0.5 * (p_raw + p_raw.T)

        p_seq[idx] = p_sym
        k_list[idx] = k_mat
        r_eff_list[idx] = r_eff
        ridge_list[idx] = applied_ridge
        solver_list[idx] = solver_method
        open_rho_list[idx] = _normalize_zero(float(np.max(np.abs(np.linalg.eigvals(a_mat)))))
        closed_rho_list[idx] = _normalize_zero(float(np.max(np.abs(np.linalg.eigvals(a_cl)))))

    # Forward rollout to verify exact Lyapunov value monotonicity & rank-d adapter projections
    state_traj: list[np.ndarray] = [x0]
    lyap_vals: list[float] = [_normalize_zero(float(x0 @ p_seq[0] @ x0))]
    layer_receipts: list[LayerGainReceipt] = []
    optimal_controls: list[tuple[float, ...]] = []
    flat_controls: list[float] = []
    total_stage_cost = 0.0

    for idx in range(num_layers):
        layer = layers[idx]
        a_mat = np.asarray(layer.state_matrix_a, dtype=np.float64)
        b_mat = np.asarray(layer.control_matrix_b, dtype=np.float64)
        q_mat = np.asarray(layer.state_cost_q, dtype=np.float64)
        k_mat = k_list[idx]
        r_eff = r_eff_list[idx]

        x_curr = state_traj[-1]
        u_star = -(k_mat @ x_curr)
        x_next = a_mat @ x_curr + b_mat @ u_star

        v_in = lyap_vals[-1]
        v_out = _normalize_zero(float(x_next @ p_seq[idx + 1] @ x_next))
        lyap_drop = _normalize_zero(v_in - v_out)
        stage_cost = _normalize_zero(float(x_curr @ q_mat @ x_curr + u_star @ r_eff @ u_star))
        lyap_resid = _normalize_zero(abs(lyap_drop - stage_cost))
        lyap_tol = 1e-8 * (1.0 + abs(stage_cost) + abs(v_in))
        lyap_ok = (lyap_drop >= -1e-10) and (lyap_resid <= lyap_tol)

        state_traj.append(x_next)
        lyap_vals.append(v_out)
        total_stage_cost += stage_cost

        if layer.nf4_residual_matrix is not None:
            proj_target = np.asarray(layer.nf4_residual_matrix, dtype=np.float64)
        else:
            proj_target = k_mat

        adapter_u, adapter_v, eff_rank, w_err, w_energy = _project_curvature_weighted_low_rank_svd(
            proj_target,
            layer.curvature_weights,
            rank_d=cfg.rank_d,
            min_damping_ridge=cfg.min_damping_ridge,
        )

        u_tuple = _vec_to_tuple(u_star)
        optimal_controls.append(u_tuple)
        flat_controls.extend(u_tuple)

        lr_payload: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "object_type": LAYER_RECEIPT_OBJECT,
            "layer_id": layer.layer_id,
            "layer_index": idx,
            "state_dim": layer.state_dim,
            "control_dim": layer.control_dim,
            "requested_rank": cfg.rank_d,
            "effective_rank": eff_rank,
            "gain_k": _mat_to_tuples(k_mat),
            "riccati_p": _mat_to_tuples(p_seq[idx]),
            "adapter_u": _mat_to_tuples(adapter_u),
            "adapter_v": _mat_to_tuples(adapter_v),
            "open_loop_spectral_radius": open_rho_list[idx],
            "closed_loop_spectral_radius": closed_rho_list[idx],
            "damping_ridge_applied": ridge_list[idx],
            "solver_method": solver_list[idx],
            "lyapunov_value_in": v_in,
            "lyapunov_value_out": v_out,
            "lyapunov_drop": lyap_drop,
            "lyapunov_stage_cost": stage_cost,
            "lyapunov_identity_residual": lyap_resid,
            "lyapunov_monotone": lyap_ok,
            "weighted_reconstruction_err": w_err,
            "weighted_energy_captured": w_energy,
            "optimal_control_u": u_tuple,
            "charter_cost_policy": cfg.charter_cost_policy,
        }
        lr_sha = compute_canonical_sha256(lr_payload)
        layer_receipts.append(LayerGainReceipt(**lr_payload, receipt_sha256=lr_sha))

    lyap_all_ok = all(lr.lyapunov_monotone for lr in layer_receipts)
    max_cl_rho = max(lr.closed_loop_spectral_radius for lr in layer_receipts)
    all_contracting = max_cl_rho < 1.0

    horizon_payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "object_type": HORIZON_SOLUTION_OBJECT,
        "num_layers": num_layers,
        "state_dim": state_dim,
        "total_control_dim": len(flat_controls),
        "layer_receipt_digests": [lr.receipt_sha256 for lr in layer_receipts],
        "terminal_riccati_p": _mat_to_tuples(p_seq[num_layers]),
        "optimal_controls": [list(u) for u in optimal_controls],
        "flat_optimal_control": list(flat_controls),
        "state_trajectory": [list(_vec_to_tuple(x)) for x in state_traj],
        "lyapunov_values": list(lyap_vals),
        "lyapunov_monotone_all": lyap_all_ok,
        "max_closed_loop_spectral_radius": max_cl_rho,
        "all_layers_contracting": all_contracting,
        "total_stage_cost": _normalize_zero(total_stage_cost),
        "charter_cost_policy": cfg.charter_cost_policy,
    }
    horizon_sha = compute_canonical_sha256(horizon_payload)

    return RiccatiHorizonSolution(
        schema=SCHEMA_VERSION,
        object_type=HORIZON_SOLUTION_OBJECT,
        num_layers=num_layers,
        state_dim=state_dim,
        total_control_dim=len(flat_controls),
        layer_receipts=tuple(layer_receipts),
        terminal_riccati_p=_mat_to_tuples(p_seq[num_layers]),
        optimal_controls=tuple(optimal_controls),
        flat_optimal_control=tuple(flat_controls),
        state_trajectory=tuple(_vec_to_tuple(x) for x in state_traj),
        lyapunov_values=tuple(lyap_vals),
        lyapunov_monotone_all=lyap_all_ok,
        max_closed_loop_spectral_radius=max_cl_rho,
        all_layers_contracting=all_contracting,
        total_stage_cost=_normalize_zero(total_stage_cost),
        charter_cost_policy=cfg.charter_cost_policy,
        receipt_sha256=horizon_sha,
    )


def compute_pareto_trust_region_alpha(
    optimal_control: Sequence[float] | np.ndarray,
    domain_probes: Sequence[DomainCurvatureProbe],
    *,
    config: HessianOFCConfig | None = None,
) -> ParetoTrustRegionResult:
    """Compute exact closed-form multi-domain Pareto trust-region step size ``alpha in [0, 1]``.

    Enforces:
      1. Second-order Taylor Pareto non-regression across all ``M`` domains:
         ``Delta NLL_hat_m(alpha) = alpha * (g_m^T u*) + 0.5 * alpha^2 * (u*^T H_m u*) <= -tau_nll``
         with closed-form per-domain quadratic roots
         ``alpha_max,m = min(1, -2 * (g_m^T u*) / max(u*^T H_m u*, eps))`` at ``tau_nll = 0``
         (and exact quadratic root intersection when ``tau_nll > 0``).
      2. Expected Calibration Error guard ``Delta ECE <= max_ece_delta`` (both per-domain and mean).
    Any infeasible domain or calibration degradation triggers fail-closed veto
    (``alpha = 0.0``, ``anse_energy = 1e6``) with an explicit ``veto_reason``.
    """
    cfg = config if config is not None else HessianOFCConfig()
    if not isinstance(cfg, HessianOFCConfig):
        raise ValueError("config must be a HessianOFCConfig instance")
    u_vec = _to_float_vector(optimal_control, "optimal_control")
    ctrl_dim = int(u_vec.shape[0])

    if (
        isinstance(domain_probes, (str, bytes))
        or not isinstance(domain_probes, Sequence)
        or len(domain_probes) != cfg.num_domains
    ):
        raise ValueError(
            f"domain_probes must be a sequence of exactly {cfg.num_domains} DomainCurvatureProbe items"
        )

    seen_domains: set[str] = set()
    for idx, probe in enumerate(domain_probes):
        if not isinstance(probe, DomainCurvatureProbe):
            raise ValueError(f"domain_probes[{idx}] must be a DomainCurvatureProbe instance")
        if probe.control_dim != ctrl_dim:
            raise ValueError(
                f"domain_probes[{idx}] dimension ({probe.control_dim}) must match optimal_control ({ctrl_dim})"
            )
        if probe.domain_id in seen_domains:
            raise ValueError(f"Duplicate domain_id detected: {probe.domain_id!r}")
        seen_domains.add(probe.domain_id)

    domain_ids = tuple(p.domain_id for p in domain_probes)
    tau_nll = cfg.pareto_margin_nll
    eps = cfg.curvature_eps
    u_norm = float(np.linalg.norm(u_vec))

    dir_grads: list[float] = []
    dir_curvs: list[float] = []
    uncontrolled_dnlls: list[float] = []
    ece_slopes: list[float] = []
    alpha_lo_list: list[float] = []
    alpha_hi_list: list[float] = []
    non_descent_domains: list[str] = []
    infeasible_margin_domains: list[str] = []
    damped_domains: list[str] = []

    for probe in domain_probes:
        g_vec = np.asarray(probe.gradient, dtype=np.float64)
        h_mat = np.asarray(probe.hessian, dtype=np.float64)
        a_m = _normalize_zero(float(g_vec @ u_vec))
        q_m = _normalize_zero(max(0.0, float(u_vec @ h_mat @ u_vec)))
        dir_grads.append(a_m)
        dir_curvs.append(q_m)
        uncontrolled_dnlls.append(_normalize_zero(a_m + 0.5 * q_m))

        if probe.ece_gradient is not None:
            eg_vec = np.asarray(probe.ece_gradient, dtype=np.float64)
            ece_slopes.append(_normalize_zero(float(eg_vec @ u_vec)))
        else:
            ece_slopes.append(probe.ece_delta_unit)

        if u_norm <= 1e-15:
            if tau_nll > 0.0:
                alpha_lo_list.append(1.0)
                alpha_hi_list.append(0.0)
                infeasible_margin_domains.append(probe.domain_id)
            else:
                alpha_lo_list.append(0.0)
                alpha_hi_list.append(0.0)
            continue

        if a_m >= 0.0:
            alpha_lo_list.append(1.0)
            alpha_hi_list.append(0.0)
            non_descent_domains.append(probe.domain_id)
            continue

        if tau_nll == 0.0:
            root_hi = min(1.0, (-2.0 * a_m) / max(q_m, eps))
            alpha_lo_list.append(0.0)
            alpha_hi_list.append(_normalize_zero(root_hi))
            if root_hi < 1.0:
                damped_domains.append(probe.domain_id)
        elif q_m <= eps:
            req_lo = tau_nll / (-a_m)
            if req_lo > 1.0:
                alpha_lo_list.append(req_lo)
                alpha_hi_list.append(0.0)
                infeasible_margin_domains.append(probe.domain_id)
            else:
                alpha_lo_list.append(_normalize_zero(req_lo))
                alpha_hi_list.append(1.0)
        else:
            disc = a_m * a_m - 2.0 * q_m * tau_nll
            if disc < 0.0:
                alpha_lo_list.append(1.0)
                alpha_hi_list.append(0.0)
                infeasible_margin_domains.append(probe.domain_id)
            else:
                sqrt_disc = math.sqrt(disc)
                root_lo = max(0.0, (-a_m - sqrt_disc) / q_m)
                root_hi = min(1.0, (-a_m + sqrt_disc) / q_m)
                if root_lo > root_hi:
                    infeasible_margin_domains.append(probe.domain_id)
                elif root_hi < 1.0:
                    damped_domains.append(probe.domain_id)
                alpha_lo_list.append(_normalize_zero(root_lo))
                alpha_hi_list.append(_normalize_zero(root_hi))

    alpha_lower = _normalize_zero(max(alpha_lo_list))
    alpha_upper = _normalize_zero(min(alpha_hi_list))

    vetoed = False
    veto_reason: str | None = None
    blocking_domains: list[str] = []
    ece_guard_satisfied = True

    if non_descent_domains:
        vetoed = True
        veto_reason = "pareto_domain_non_descent_veto"
        blocking_domains = non_descent_domains
        alpha_final = 0.0
    elif infeasible_margin_domains or alpha_lower > alpha_upper:
        vetoed = True
        veto_reason = "pareto_margin_infeasible_veto"
        blocking_domains = (
            infeasible_margin_domains if infeasible_margin_domains else list(domain_ids)
        )
        alpha_final = 0.0
    elif u_norm <= 1e-15:
        alpha_final = 0.0
    else:
        mean_a = sum(dir_grads) / len(dir_grads)
        mean_q = sum(dir_curvs) / len(dir_curvs)
        if mean_q <= eps:
            alpha_opt = alpha_upper
        else:
            alpha_opt = (-mean_a) / mean_q
        alpha_cand = min(alpha_upper, max(alpha_lower, alpha_opt))

        # Back off tiny IEEE-754 boundary rounding so every domain satisfies <= -tau_nll
        worst_pred = max(
            alpha_cand * a_m + 0.5 * alpha_cand * alpha_cand * q_m
            for a_m, q_m in zip(dir_grads, dir_curvs, strict=True)
        )
        if worst_pred > -tau_nll:
            alpha_cand = max(alpha_lower, alpha_cand * (1.0 - 1e-12))

        cand_deces = [alpha_cand * s for s in ece_slopes]
        cand_mean_dece = sum(cand_deces) / len(cand_deces)
        ece_breach_domains = [
            dom
            for dom, dece in zip(domain_ids, cand_deces, strict=True)
            if dece > cfg.max_ece_delta + 1e-15
        ]
        if ece_breach_domains or cand_mean_dece > cfg.max_ece_delta + 1e-15:
            vetoed = True
            ece_guard_satisfied = False
            veto_reason = "ece_miscalibration_veto"
            blocking_domains = ece_breach_domains if ece_breach_domains else list(domain_ids)
            alpha_final = 0.0
        else:
            alpha_final = _normalize_zero(alpha_cand)
            blocking_domains = damped_domains

    pred_dnlls = tuple(
        _normalize_zero(alpha_final * a_m + 0.5 * alpha_final * alpha_final * q_m)
        for a_m, q_m in zip(dir_grads, dir_curvs, strict=True)
    )
    pred_deces = tuple(_normalize_zero(alpha_final * s) for s in ece_slopes)
    mean_pred_dnll = _normalize_zero(sum(pred_dnlls) / len(pred_dnlls))
    mean_pred_dece = _normalize_zero(sum(pred_deces) / len(pred_deces))
    pareto_ok = (not vetoed) and all(dnll <= -tau_nll + 1e-12 for dnll in pred_dnlls)
    damped = (not vetoed) and (0.0 < alpha_final < 1.0)
    anse_energy = ANSE_MAXIMUM_PAIN if vetoed else mean_pred_dnll

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "object_type": PARETO_RESULT_OBJECT,
        "num_domains": cfg.num_domains,
        "domain_ids": list(domain_ids),
        "alpha": alpha_final,
        "alpha_pareto_lower": alpha_lower,
        "alpha_pareto_upper": alpha_upper,
        "alpha_max_per_domain": list(alpha_hi_list),
        "per_domain_directional_grad": list(dir_grads),
        "per_domain_directional_curv": list(dir_curvs),
        "per_domain_uncontrolled_dnll": list(uncontrolled_dnlls),
        "per_domain_predicted_dnll": list(pred_dnlls),
        "per_domain_predicted_dece": list(pred_deces),
        "mean_predicted_dnll": mean_pred_dnll,
        "mean_predicted_dece": mean_pred_dece,
        "pareto_satisfied": pareto_ok,
        "ece_guard_satisfied": ece_guard_satisfied,
        "damped": damped,
        "vetoed": vetoed,
        "veto_reason": veto_reason,
        "blocking_domains": list(blocking_domains),
        "anse_energy": anse_energy,
        "charter_cost_policy": cfg.charter_cost_policy,
    }
    digest = compute_canonical_sha256(payload)

    return ParetoTrustRegionResult(
        schema=SCHEMA_VERSION,
        object_type=PARETO_RESULT_OBJECT,
        num_domains=cfg.num_domains,
        domain_ids=domain_ids,
        alpha=alpha_final,
        alpha_pareto_lower=alpha_lower,
        alpha_pareto_upper=alpha_upper,
        alpha_max_per_domain=tuple(alpha_hi_list),
        per_domain_directional_grad=tuple(dir_grads),
        per_domain_directional_curv=tuple(dir_curvs),
        per_domain_uncontrolled_dnll=tuple(uncontrolled_dnlls),
        per_domain_predicted_dnll=pred_dnlls,
        per_domain_predicted_dece=pred_deces,
        mean_predicted_dnll=mean_pred_dnll,
        mean_predicted_dece=mean_pred_dece,
        pareto_satisfied=pareto_ok,
        ece_guard_satisfied=ece_guard_satisfied,
        damped=damped,
        vetoed=vetoed,
        veto_reason=veto_reason,
        blocking_domains=tuple(blocking_domains),
        anse_energy=anse_energy,
        charter_cost_policy=cfg.charter_cost_policy,
        receipt_sha256=digest,
    )


def synthesize_nf4_ofc_control_plan(
    layers: Sequence[LayerDynamicsSpec],
    domain_probes: Sequence[DomainCurvatureProbe],
    initial_state: Sequence[float] | np.ndarray,
    *,
    terminal_cost_q: Sequence[Sequence[float]] | np.ndarray | None = None,
    config: HessianOFCConfig | None = None,
    experiment_id: str = "PILOT18-NF4-D4-HESSIAN-OFC",
    arm_name: str = PILOT18_WINNER_ARM,
) -> HessianOFCSynthesisReceipt:
    """End-to-end Hessian-Preconditioned Riccati OFC + Multi-Domain Pareto NF4 control planner."""
    cfg = config if config is not None else HessianOFCConfig()
    if not isinstance(cfg, HessianOFCConfig):
        raise ValueError("config must be a HessianOFCConfig instance")
    exp_id = _require_non_empty_str(experiment_id, "experiment_id")
    arm = _require_non_empty_str(arm_name, "arm_name")

    horizon = solve_discrete_riccati_horizon(
        layers,
        terminal_cost_q=terminal_cost_q,
        config=cfg,
        initial_state=initial_state,
    )
    pareto = compute_pareto_trust_region_alpha(
        horizon.flat_optimal_control,
        domain_probes,
        config=cfg,
    )

    x0 = _to_float_vector(initial_state, "initial_state", expected_len=horizon.state_dim)
    alpha = pareto.alpha
    vetoed = pareto.vetoed
    veto_reason = pareto.veto_reason

    applied_controls: list[tuple[float, ...]] = []
    closed_loop_traj: list[np.ndarray] = [x0]
    for layer, u_opt_tuple in zip(layers, horizon.optimal_controls, strict=True):
        a_mat = np.asarray(layer.state_matrix_a, dtype=np.float64)
        b_mat = np.asarray(layer.control_matrix_b, dtype=np.float64)
        u_applied = alpha * np.asarray(u_opt_tuple, dtype=np.float64)
        x_next = a_mat @ closed_loop_traj[-1] + b_mat @ u_applied
        applied_controls.append(_vec_to_tuple(u_applied))
        closed_loop_traj.append(x_next)

    per_dom_nll_nf4 = tuple(p.nll_nf4 for p in domain_probes)
    per_dom_dnll = pareto.per_domain_predicted_dnll
    per_dom_nll_post = tuple(
        _normalize_zero(base + dnll)
        for base, dnll in zip(per_dom_nll_nf4, per_dom_dnll, strict=True)
    )
    per_dom_ppl_rel_pct = tuple(
        _normalize_zero((math.exp(dnll) - 1.0) * 100.0) for dnll in per_dom_dnll
    )
    per_dom_recovery_pct: list[float] = []
    for probe, nll_post in zip(domain_probes, per_dom_nll_post, strict=True):
        if probe.nll_fp16 is None:
            per_dom_recovery_pct.append(0.0)
        else:
            gap = max(probe.nll_nf4 - probe.nll_fp16, RECOVERY_DENOM_EPS)
            rec = (probe.nll_nf4 - nll_post) / gap * 100.0
            per_dom_recovery_pct.append(_normalize_zero(rec))

    per_dom_ece_base = tuple(p.ece_base for p in domain_probes)
    per_dom_ece_delta = pareto.per_domain_predicted_dece
    per_dom_ece_post = tuple(
        _normalize_zero(base + delta)
        for base, delta in zip(per_dom_ece_base, per_dom_ece_delta, strict=True)
    )

    num_dom = len(domain_probes)
    mean_nll_nf4 = _normalize_zero(sum(per_dom_nll_nf4) / num_dom)
    mean_nll_post = _normalize_zero(sum(per_dom_nll_post) / num_dom)
    mean_dnll = _normalize_zero(mean_nll_post - mean_nll_nf4)
    ppl_rel_pct = _normalize_zero((math.exp(mean_dnll) - 1.0) * 100.0)

    if all(p.nll_fp16 is not None for p in domain_probes):
        mean_nll_fp16: float | None = _normalize_zero(
            sum(float(p.nll_fp16) for p in domain_probes if p.nll_fp16 is not None) / num_dom
        )
        nf4_recovery_pct = _normalize_zero(
            (mean_nll_nf4 - mean_nll_post)
            / max(mean_nll_nf4 - mean_nll_fp16, RECOVERY_DENOM_EPS)
            * 100.0
        )
    else:
        mean_nll_fp16 = None
        nf4_recovery_pct = 0.0

    mean_ece_base = _normalize_zero(sum(per_dom_ece_base) / num_dom)
    mean_ece_post = _normalize_zero(sum(per_dom_ece_post) / num_dom)
    mean_ece_delta = _normalize_zero(mean_ece_post - mean_ece_base)
    if mean_ece_base > 0.0:
        ece_rel_pct = _normalize_zero((mean_ece_delta / mean_ece_base) * 100.0)
    elif mean_ece_delta == 0.0:
        ece_rel_pct = 0.0
    else:
        ece_rel_pct = 100.0 if mean_ece_delta > 0.0 else -100.0

    domains_improved = sum(1 for dnll in per_dom_dnll if dnll < 0.0)
    domains_non_regressed = sum(1 for dnll in per_dom_dnll if dnll <= 1e-12)
    verdict = "VETOED" if vetoed else "PASS"
    anse_energy = ANSE_MAXIMUM_PAIN if vetoed else mean_dnll

    traj_tuples = tuple(_vec_to_tuple(x) for x in closed_loop_traj)
    summary_payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "object_type": SYNTHESIS_RECEIPT_OBJECT,
        "experiment_id": exp_id,
        "arm_name": arm,
        "verdict": verdict,
        "rank_d": cfg.rank_d,
        "num_layers": horizon.num_layers,
        "num_domains": num_dom,
        "domain_ids": list(pareto.domain_ids),
        "alpha": alpha,
        "damped": pareto.damped,
        "vetoed": vetoed,
        "veto_reason": veto_reason,
        "blocking_domains": list(pareto.blocking_domains),
        "layer_receipt_digests": [lr.receipt_sha256 for lr in horizon.layer_receipts],
        "applied_controls": [list(u) for u in applied_controls],
        "closed_loop_trajectory": [list(x) for x in traj_tuples],
        "optimal_lyapunov_values": list(horizon.lyapunov_values),
        "lyapunov_descent_verified": horizon.lyapunov_monotone_all,
        "max_closed_loop_spectral_radius": horizon.max_closed_loop_spectral_radius,
        "all_layers_contracting": horizon.all_layers_contracting,
        "per_domain_nll_nf4": list(per_dom_nll_nf4),
        "per_domain_nll_post": list(per_dom_nll_post),
        "per_domain_dnll": list(per_dom_dnll),
        "per_domain_ppl_rel_pct": list(per_dom_ppl_rel_pct),
        "per_domain_nf4_recovery_pct": list(per_dom_recovery_pct),
        "per_domain_ece_base": list(per_dom_ece_base),
        "per_domain_ece_post": list(per_dom_ece_post),
        "per_domain_ece_delta": list(per_dom_ece_delta),
        "mean_nll_nf4": mean_nll_nf4,
        "mean_nll_post": mean_nll_post,
        "mean_nll_fp16": mean_nll_fp16,
        "mean_dnll": mean_dnll,
        "ppl_rel_pct": ppl_rel_pct,
        "nf4_recovery_pct": nf4_recovery_pct,
        "mean_ece_base": mean_ece_base,
        "mean_ece_post": mean_ece_post,
        "mean_ece_delta": mean_ece_delta,
        "ece_rel_pct": ece_rel_pct,
        "domains_improved": domains_improved,
        "domains_non_regressed": domains_non_regressed,
        "pareto_satisfied": pareto.pareto_satisfied,
        "ece_guard_satisfied": pareto.ece_guard_satisfied,
        "anse_energy": anse_energy,
        "horizon_receipt_sha256": horizon.receipt_sha256,
        "pareto_receipt_sha256": pareto.receipt_sha256,
        "charter_cost_policy": cfg.charter_cost_policy,
    }
    digest = compute_canonical_sha256(summary_payload)

    return HessianOFCSynthesisReceipt(
        schema=SCHEMA_VERSION,
        object_type=SYNTHESIS_RECEIPT_OBJECT,
        experiment_id=exp_id,
        arm_name=arm,
        verdict=verdict,
        rank_d=cfg.rank_d,
        num_layers=horizon.num_layers,
        num_domains=num_dom,
        domain_ids=pareto.domain_ids,
        alpha=alpha,
        damped=pareto.damped,
        vetoed=vetoed,
        veto_reason=veto_reason,
        blocking_domains=pareto.blocking_domains,
        layer_receipts=horizon.layer_receipts,
        applied_controls=tuple(applied_controls),
        closed_loop_trajectory=traj_tuples,
        optimal_lyapunov_values=horizon.lyapunov_values,
        lyapunov_descent_verified=horizon.lyapunov_monotone_all,
        max_closed_loop_spectral_radius=horizon.max_closed_loop_spectral_radius,
        all_layers_contracting=horizon.all_layers_contracting,
        per_domain_nll_nf4=per_dom_nll_nf4,
        per_domain_nll_post=per_dom_nll_post,
        per_domain_dnll=per_dom_dnll,
        per_domain_ppl_rel_pct=per_dom_ppl_rel_pct,
        per_domain_nf4_recovery_pct=tuple(per_dom_recovery_pct),
        per_domain_ece_base=per_dom_ece_base,
        per_domain_ece_post=per_dom_ece_post,
        per_domain_ece_delta=per_dom_ece_delta,
        mean_nll_nf4=mean_nll_nf4,
        mean_nll_post=mean_nll_post,
        mean_nll_fp16=mean_nll_fp16,
        mean_dnll=mean_dnll,
        ppl_rel_pct=ppl_rel_pct,
        nf4_recovery_pct=nf4_recovery_pct,
        mean_ece_base=mean_ece_base,
        mean_ece_post=mean_ece_post,
        mean_ece_delta=mean_ece_delta,
        ece_rel_pct=ece_rel_pct,
        domains_improved=domains_improved,
        domains_non_regressed=domains_non_regressed,
        pareto_satisfied=pareto.pareto_satisfied,
        ece_guard_satisfied=pareto.ece_guard_satisfied,
        anse_energy=anse_energy,
        horizon_receipt_sha256=horizon.receipt_sha256,
        pareto_receipt_sha256=pareto.receipt_sha256,
        charter_cost_policy=cfg.charter_cost_policy,
        receipt_sha256=digest,
    )


def verify_synthesis_receipt(receipt: HessianOFCSynthesisReceipt | Mapping[str, Any]) -> bool:
    """Verify cryptographic SHA-256 integrity and semantic invariants of a synthesis receipt."""
    if isinstance(receipt, HessianOFCSynthesisReceipt):
        data: Mapping[str, Any] = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        data = receipt
    else:
        return False

    digest = data.get("receipt_sha256")
    if not _is_sha256_hex(digest):
        return False
    if data.get("schema") != SCHEMA_VERSION or data.get("object_type") != SYNTHESIS_RECEIPT_OBJECT:
        return False
    if data.get("charter_cost_policy") != CHARTER_COST_POLICY:
        return False

    try:
        expected = compute_canonical_sha256(data, exclude_keys=("receipt_sha256",))
    except ValueError:
        return False
    if expected != digest:
        return False

    verdict = data.get("verdict")
    vetoed = data.get("vetoed")
    if verdict not in {"PASS", "VETOED"} or not isinstance(vetoed, bool):
        return False
    if vetoed != (verdict == "VETOED"):
        return False

    mean_dnll = data.get("mean_dnll")
    ppl_rel = data.get("ppl_rel_pct")
    anse_energy = data.get("anse_energy")
    alpha = data.get("alpha")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (mean_dnll, ppl_rel, anse_energy, alpha)):
        return False

    expected_ppl = (math.exp(float(mean_dnll)) - 1.0) * 100.0
    if not math.isclose(float(ppl_rel), expected_ppl, rel_tol=1e-9, abs_tol=1e-9):
        return False

    if vetoed:
        if float(alpha) != 0.0 or float(anse_energy) != ANSE_MAXIMUM_PAIN:
            return False
    elif float(anse_energy) > 1e-12:
        return False

    return True


__all__ = [
    "ANSE_MAXIMUM_PAIN",
    "CHARTER_COST_POLICY",
    "HORIZON_SOLUTION_OBJECT",
    "LAYER_RECEIPT_OBJECT",
    "PARETO_RESULT_OBJECT",
    "PILOT14_LOCK_FILENAME",
    "PILOT18_CANONICAL_DOMAINS",
    "PILOT18_LOCK_PATH",
    "PILOT18_WINNER_ARM",
    "RECOVERY_DENOM_EPS",
    "SCHEMA_VERSION",
    "SYNTHESIS_RECEIPT_OBJECT",
    "DomainCurvatureProbe",
    "HessianOFCConfig",
    "HessianOFCSynthesisReceipt",
    "LayerDynamicsSpec",
    "LayerGainReceipt",
    "ParetoTrustRegionResult",
    "RiccatiHorizonSolution",
    "canonical_json_bytes",
    "compute_canonical_sha256",
    "compute_pareto_trust_region_alpha",
    "solve_discrete_riccati_horizon",
    "synthesize_nf4_ofc_control_plan",
    "verify_synthesis_receipt",
]
