# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Risk-Sensitive H-Infinity OFC Innovation Controller with Censored-Receipt Filtering (NEURAL-CTRL-DYN-58).

Cleanroom Python standard-library + NumPy implementation (0 MiB GPU VRAM, zero
external network I/O, zero subprocess calls, ``0.00 EUR / 0.00 USD`` charter)
for closed-loop NF4 subspace control over arbitrary state dimension ``d >= 1``
(default calibrated to ``d = 4`` over ``D0..D3`` from PILOT14 & PILOT18):

1. **Game-Theoretic Discrete-Time H-Infinity Riccati Solver & Minimax Saddle
   Certification** (:func:`solve_hinf_riccati`, :class:`RiccatiCertificate`):
   Solves the generalized discrete-time Riccati recursion
   ``P_t = Q + A^T P_{t+1} Lambda_t^{-1} A`` with
   ``Lambda_t = I + (B R^{-1} B^T - gamma^{-2} D D^T) P_{t+1}`` and enforces the
   strict minimax concavity check ``lambda_min(gamma^2 I - D^T P D) > tol``
   (equivalently ``lambda_max(D^T P D) < gamma^2``), certifying bounded ``l2``
   disturbance gain ``||z||_2 / ||w||_2 <= gamma`` when feasible.
2. **Honest-Fail Discipline & Stabilizing LQR Fallback** (:func:`solve_lqr_riccati`):
   Whenever ``gamma`` breaches the critical H-infinity breakdown bound, emits an
   explicit ``honest_fail=True`` :class:`RiccatiCertificate` (honoring Pilot 14
   Honest-FAIL discipline) and falls back deterministically to the stabilizing
   ``theta = 0`` LQR gain ``K = (R + B^T P_lqr B)^{-1} B^T P_lqr A`` with verified
   Schur stability ``rho(A - B K) < 1.0``.
3. **Intermittent / Censored Observation Kalman Innovation Filter**
   (:class:`HInfInnovationController`, :class:`CensoredStepReceipt`):
   Handles gated observations ``y_t = c_t (C x_t + v_t)`` with ``c_t in {0, 1}``:
   performs Joseph-form symmetric PSD covariance updates
   ``P_{t|t} = (I - L_t C) P_{t|t-1} (I - L_t C)^T + L_t R_v L_t^T`` on
   receipt-present steps (``c_t = 1``) and pure open-loop prior propagation
   ``P_{t|t} = P_{t|t-1}`` without innovation injection on locked/missing-summary
   vault epochs (``c_t = 0``, modeling Pilot 11/17/18 vault-only epochs such as
   ``pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json`` sha256 ``bb371477``).
4. **NLL Surrogate Recovery Metrics & Canonical SHA-256 Vault Provenance**
   (:class:`HInfTrajectoryReceipt`, :func:`compute_canonical_sha256`,
   :func:`verify_riccati_certificate`, :func:`verify_step_receipt`,
   :func:`verify_trajectory_receipt`):
   Computes closed-loop NLL surrogate delta, quantization recovery percentage
   benchmarked against Pilot 18 (``delta_nll = -0.073691``, ``74.34%`` recovery),
   and deterministic SHA-256 hash-chained audit digests.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

CONTROLLER_SCHEMA: str = "hivemind.ofc_hinf_innovation_controller/1"
CERTIFICATE_OBJECT: str = "hivemind.ofc_hinf_riccati_certificate"
STEP_RECEIPT_OBJECT: str = "hivemind.ofc_hinf_censored_step_receipt"
TRAJECTORY_RECEIPT_OBJECT: str = "hivemind.ofc_hinf_trajectory_receipt"
CHARTER_COST_POLICY: str = "0.00 EUR / 0.00 USD"

ANSE_MAXIMUM_PAIN: float = 1e6
PILOT18_BENCHMARK_DELTA_NLL: float = -0.073691
PILOT18_BENCHMARK_RECOVERY_PCT: float = 74.34
PILOT18_BASELINE_DEGRADATION_NATS: float = 0.099131
PILOT18_OFFLOAD_LOCK_SHA256_PREFIX: str = "bb371477"
PILOT18_CANONICAL_DOMAINS: tuple[str, ...] = (
    "D0_general_prose",
    "D1_python_systems_code",
    "D2_formal_math_lean4",
    "D3_computational_physics",
)

DEFAULT_GAMMA: float = 1.5
DEFAULT_SYMMETRY_TOL: float = 1e-10
DEFAULT_PSD_TOL: float = 1e-10
DEFAULT_SADDLE_TOL: float = 1e-9
DEFAULT_RICCATI_TOL: float = 1e-12
DEFAULT_MAX_RICCATI_ITERS: int = 2000

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_GENESIS_SHA256: str = "0" * 64


# ---------------------------------------------------------------------------
# 1. Strict Input Validation & Canonical SHA-256 Provenance
# ---------------------------------------------------------------------------


def _require_finite_float(value: Any, name: str) -> float:
    """Validate that ``value`` is a non-boolean finite real number."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_positive_float(value: Any, name: str) -> float:
    """Validate that ``value`` is strictly positive and finite."""
    out = _require_finite_float(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {out!r}")
    return out


def _require_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is an integer >= 1 (excluding booleans)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1, got {type(value).__name__}")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {out!r}")
    return out


def _require_nonempty_str(value: Any, name: str) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_censoring_flag(c_t: Any) -> int:
    """Validate censoring indicator ``c_t in {0, 1}``."""
    if isinstance(c_t, (bool, np.bool_)):
        return 1 if bool(c_t) else 0
    if isinstance(c_t, (int, np.integer)) and int(c_t) in (0, 1):
        return int(c_t)
    raise ValueError(f"c_t must be in {{0, 1}}, got {c_t!r}")


def _as_finite_matrix(
    value: Any,
    name: str,
    expected_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Convert ``value`` to a finite 2D ``float64`` NumPy matrix with optional shape check."""
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a 2D numeric matrix")
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} could not be converted to a numeric matrix") from exc
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must contain real numeric entries, got dtype={arr.dtype}")
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2D matrix, got shape={arr.shape}")
    out = np.array(arr, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    if expected_shape is not None and out.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {out.shape}")
    return out


def _as_finite_vector(value: Any, name: str, expected_len: int) -> np.ndarray:
    """Convert ``value`` to a finite 1D ``float64`` NumPy vector of length ``expected_len``."""
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a 1D numeric vector")
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must contain real numeric entries, got dtype={arr.dtype}")
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(f"{name} must have shape ({expected_len},), got {arr.shape}")
    out = np.array(arr, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def _require_symmetric_psd(
    mat: np.ndarray,
    name: str,
    *,
    sym_tol: float,
    psd_tol: float,
    strictly_pd: bool = False,
) -> np.ndarray:
    """Validate matrix symmetry and positive-(semi)definiteness, returning symmetrized copy."""
    if mat.shape[0] != mat.shape[1]:
        raise ValueError(f"{name} must be square, got shape={mat.shape}")
    asym = float(np.max(np.abs(mat - mat.T)))
    if asym > sym_tol:
        raise ValueError(f"{name} must be symmetric within {sym_tol}, max asymmetry={asym:.3e}")
    sym = 0.5 * (mat + mat.T)
    min_eig = float(np.min(np.linalg.eigvalsh(sym)))
    if strictly_pd:
        if min_eig <= psd_tol:
            raise ValueError(
                f"{name} must be symmetric positive definite (lambda_min > {psd_tol}), "
                f"got lambda_min={min_eig:.3e}"
            )
    elif min_eig < -psd_tol:
        raise ValueError(
            f"{name} must be symmetric positive semidefinite (lambda_min >= -{psd_tol}), "
            f"got lambda_min={min_eig:.3e}"
        )
    return sym


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    """Return a read-only ``float64`` copy of ``arr``."""
    out = np.array(arr, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _normalize_for_json(obj: Any) -> Any:
    """Recursively normalize Python/NumPy values into canonical JSON primitives."""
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
                raise ValueError(f"Canonical JSON keys must be str, got {type(key).__name__}")
            out[key] = _normalize_for_json(val)
        return out
    raise ValueError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}")


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize ``payload`` into deterministic UTF-8 canonical JSON bytes."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"payload must be a mapping, got {type(payload).__name__}")
    normalized = _normalize_for_json(payload)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def compute_canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical 64-character lowercase SHA-256 hex digest of ``payload``."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


# ---------------------------------------------------------------------------
# 2. Default d=4 PILOT18 NF4 Subspace Dynamics & Configuration
# ---------------------------------------------------------------------------


def _default_nf4_d4_matrices() -> dict[str, np.ndarray]:
    """Return calibrated ``d=4`` NF4 subspace dynamics over ``D0..D3`` (PILOT18 regime)."""
    a_mat = np.array(
        [
            [0.94, 0.02, 0.01, 0.01],
            [0.01, 0.92, 0.02, 0.01],
            [0.01, 0.01, 0.93, 0.02],
            [0.01, 0.01, 0.01, 0.91],
        ],
        dtype=np.float64,
    )
    b_mat = np.diag([0.85, 0.80, 0.82, 0.80]).astype(np.float64)
    d_mat = 0.40 * np.eye(4, dtype=np.float64)
    c_mat = np.eye(4, dtype=np.float64)
    q_mat = np.diag([2.0, 1.2, 1.2, 1.2]).astype(np.float64)
    r_mat = 0.40 * np.eye(4, dtype=np.float64)
    return {"A": a_mat, "B": b_mat, "D": d_mat, "C": c_mat, "Q": q_mat, "R": r_mat}


@dataclass(frozen=True)
class HInfOFCConfig:
    """Validated configuration for the Risk-Sensitive H-Infinity OFC Innovation Controller.

    Supports arbitrary state dimension ``d >= 1`` over
    ``x_{t+1} = A x_t + B u_t + D w_t`` and gated observations
    ``y_t = c_t (C x_t + v_t)`` with ``c_t in {0, 1}``. When matrices are
    omitted, defaults to the calibrated ``d = 4`` NF4 subspace system over
    ``D0..D3`` from PILOT14 & PILOT18.
    """

    A: Any = None
    B: Any = None
    D: Any = None
    C: Any = None
    Q: Any = None
    R: Any = None
    Q_w: Any = None
    R_v: Any = None
    P0: Any = None
    gamma: float = DEFAULT_GAMMA
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL
    psd_tol: float = DEFAULT_PSD_TOL
    saddle_tol: float = DEFAULT_SADDLE_TOL
    riccati_tol: float = DEFAULT_RICCATI_TOL
    max_riccati_iters: int = DEFAULT_MAX_RICCATI_ITERS
    nll_surrogate_scale: float = PILOT18_BASELINE_DEGRADATION_NATS
    vault_lock_sha256_ref: str = PILOT18_OFFLOAD_LOCK_SHA256_PREFIX

    def __post_init__(self) -> None:
        sym_tol = _require_positive_float(self.symmetry_tol, "symmetry_tol")
        psd_tol = _require_positive_float(self.psd_tol, "psd_tol")
        saddle_tol = _require_positive_float(self.saddle_tol, "saddle_tol")
        riccati_tol = _require_positive_float(self.riccati_tol, "riccati_tol")
        max_iters = _require_positive_int(self.max_riccati_iters, "max_riccati_iters")
        gamma = _require_positive_float(self.gamma, "gamma")
        nll_scale = _require_positive_float(self.nll_surrogate_scale, "nll_surrogate_scale")
        lock_ref = _require_nonempty_str(self.vault_lock_sha256_ref, "vault_lock_sha256_ref")

        defaults = _default_nf4_d4_matrices()
        raw_a = defaults["A"] if self.A is None else self.A
        a_mat = _as_finite_matrix(raw_a, "A")
        if a_mat.shape[0] != a_mat.shape[1]:
            raise ValueError(f"A must be square (d, d), got shape={a_mat.shape}")
        d = a_mat.shape[0]

        raw_b = defaults["B"] if (self.B is None and d == 4) else self.B
        raw_d = defaults["D"] if (self.D is None and d == 4) else self.D
        raw_c = defaults["C"] if (self.C is None and d == 4) else self.C
        raw_q = defaults["Q"] if (self.Q is None and d == 4) else self.Q
        raw_r = defaults["R"] if (self.R is None and d == 4) else self.R

        if raw_b is None:
            raw_b = np.eye(d, dtype=np.float64)
        if raw_d is None:
            raw_d = 0.40 * np.eye(d, dtype=np.float64)
        if raw_c is None:
            raw_c = np.eye(d, dtype=np.float64)
        if raw_q is None:
            raw_q = np.eye(d, dtype=np.float64)

        b_mat = _as_finite_matrix(raw_b, "B")
        if b_mat.shape[0] != d:
            raise ValueError(f"B must have {d} rows to match A, got shape={b_mat.shape}")
        m = b_mat.shape[1]

        d_mat = _as_finite_matrix(raw_d, "D")
        if d_mat.shape[0] != d:
            raise ValueError(f"D must have {d} rows to match A, got shape={d_mat.shape}")
        p = d_mat.shape[1]

        c_mat = _as_finite_matrix(raw_c, "C")
        if c_mat.shape[1] != d:
            raise ValueError(f"C must have {d} columns to match A, got shape={c_mat.shape}")
        q_obs = c_mat.shape[0]

        if raw_r is None:
            raw_r = 0.40 * np.eye(m, dtype=np.float64)

        q_mat = _require_symmetric_psd(
            _as_finite_matrix(raw_q, "Q", expected_shape=(d, d)),
            "Q",
            sym_tol=sym_tol,
            psd_tol=psd_tol,
            strictly_pd=False,
        )
        r_mat = _require_symmetric_psd(
            _as_finite_matrix(raw_r, "R", expected_shape=(m, m)),
            "R",
            sym_tol=sym_tol,
            psd_tol=psd_tol,
            strictly_pd=True,
        )

        raw_qw = 0.04 * np.eye(p, dtype=np.float64) if self.Q_w is None else self.Q_w
        raw_rv = 0.01 * np.eye(q_obs, dtype=np.float64) if self.R_v is None else self.R_v
        raw_p0 = 0.05 * np.eye(d, dtype=np.float64) if self.P0 is None else self.P0

        qw_mat = _require_symmetric_psd(
            _as_finite_matrix(raw_qw, "Q_w", expected_shape=(p, p)),
            "Q_w",
            sym_tol=sym_tol,
            psd_tol=psd_tol,
            strictly_pd=False,
        )
        rv_mat = _require_symmetric_psd(
            _as_finite_matrix(raw_rv, "R_v", expected_shape=(q_obs, q_obs)),
            "R_v",
            sym_tol=sym_tol,
            psd_tol=psd_tol,
            strictly_pd=True,
        )
        p0_mat = _require_symmetric_psd(
            _as_finite_matrix(raw_p0, "P0", expected_shape=(d, d)),
            "P0",
            sym_tol=sym_tol,
            psd_tol=psd_tol,
            strictly_pd=False,
        )

        object.__setattr__(self, "A", _freeze_array(a_mat))
        object.__setattr__(self, "B", _freeze_array(b_mat))
        object.__setattr__(self, "D", _freeze_array(d_mat))
        object.__setattr__(self, "C", _freeze_array(c_mat))
        object.__setattr__(self, "Q", _freeze_array(q_mat))
        object.__setattr__(self, "R", _freeze_array(r_mat))
        object.__setattr__(self, "Q_w", _freeze_array(qw_mat))
        object.__setattr__(self, "R_v", _freeze_array(rv_mat))
        object.__setattr__(self, "P0", _freeze_array(p0_mat))
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "symmetry_tol", sym_tol)
        object.__setattr__(self, "psd_tol", psd_tol)
        object.__setattr__(self, "saddle_tol", saddle_tol)
        object.__setattr__(self, "riccati_tol", riccati_tol)
        object.__setattr__(self, "max_riccati_iters", max_iters)
        object.__setattr__(self, "nll_surrogate_scale", nll_scale)
        object.__setattr__(self, "vault_lock_sha256_ref", lock_ref)

    @property
    def state_dim(self) -> int:
        """State vector dimension ``d``."""
        return int(self.A.shape[0])

    @property
    def control_dim(self) -> int:
        """Control input vector dimension ``m``."""
        return int(self.B.shape[1])

    @property
    def disturbance_dim(self) -> int:
        """Disturbance vector dimension ``p``."""
        return int(self.D.shape[1])

    @property
    def obs_dim(self) -> int:
        """Observation vector dimension ``q``."""
        return int(self.C.shape[0])


# ---------------------------------------------------------------------------
# 3. Riccati Certificate, Step Receipt & Trajectory Receipt Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiccatiCertificate:
    """Immutable certificate for the H-Infinity GDARE or Honest-Fail LQR fallback."""

    schema: str
    object: str
    mode: str
    honest_fail: bool
    fail_reason: str | None
    gamma: float
    theta: float
    P: np.ndarray
    K: np.ndarray
    K_w: np.ndarray
    lambda_min_saddle: float
    lambda_max_dt_p_d: float
    saddle_concave: bool
    riccati_residual: float
    closed_loop_spectral_radius: float
    worst_case_spectral_radius: float
    schur_stable: bool
    l2_gain_certified: bool
    certified_gamma_bound: float | None
    closed_loop_hinf_norm_estimate: float
    iterations: int
    converged: bool
    certificate_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize certificate into a canonical JSON-safe dictionary."""
        return {
            "schema": self.schema,
            "object": self.object,
            "mode": self.mode,
            "honest_fail": self.honest_fail,
            "fail_reason": self.fail_reason,
            "gamma": self.gamma,
            "theta": self.theta,
            "P": self.P.tolist(),
            "K": self.K.tolist(),
            "K_w": self.K_w.tolist(),
            "lambda_min_saddle": self.lambda_min_saddle,
            "lambda_max_dt_p_d": self.lambda_max_dt_p_d,
            "saddle_concave": self.saddle_concave,
            "riccati_residual": self.riccati_residual,
            "closed_loop_spectral_radius": self.closed_loop_spectral_radius,
            "worst_case_spectral_radius": self.worst_case_spectral_radius,
            "schur_stable": self.schur_stable,
            "l2_gain_certified": self.l2_gain_certified,
            "certified_gamma_bound": self.certified_gamma_bound,
            "closed_loop_hinf_norm_estimate": self.closed_loop_hinf_norm_estimate,
            "iterations": self.iterations,
            "converged": self.converged,
            "certificate_sha256": self.certificate_sha256,
        }


@dataclass(frozen=True)
class CensoredStepReceipt:
    """Immutable per-step audit receipt for censored Kalman innovation filtering."""

    schema: str
    object: str
    step_index: int
    c_t: int
    observation_injected: bool
    x_hat_prior: np.ndarray
    x_hat_post: np.ndarray
    innovation: np.ndarray
    kalman_gain: np.ndarray
    control_u: np.ndarray
    P_prior: np.ndarray
    P_post: np.ndarray
    covariance_trace: float
    covariance_min_eig: float
    covariance_asymmetry: float
    step_stage_cost_z_sq: float
    step_nll_delta: float
    vault_lock_sha256_ref: str
    prev_receipt_sha256: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize step receipt into a canonical JSON-safe dictionary."""
        return {
            "schema": self.schema,
            "object": self.object,
            "step_index": self.step_index,
            "c_t": self.c_t,
            "observation_injected": self.observation_injected,
            "x_hat_prior": self.x_hat_prior.tolist(),
            "x_hat_post": self.x_hat_post.tolist(),
            "innovation": self.innovation.tolist(),
            "kalman_gain": self.kalman_gain.tolist(),
            "control_u": self.control_u.tolist(),
            "P_prior": self.P_prior.tolist(),
            "P_post": self.P_post.tolist(),
            "covariance_trace": self.covariance_trace,
            "covariance_min_eig": self.covariance_min_eig,
            "covariance_asymmetry": self.covariance_asymmetry,
            "step_stage_cost_z_sq": self.step_stage_cost_z_sq,
            "step_nll_delta": self.step_nll_delta,
            "vault_lock_sha256_ref": self.vault_lock_sha256_ref,
            "prev_receipt_sha256": self.prev_receipt_sha256,
            "receipt_sha256": self.receipt_sha256,
        }


@dataclass(frozen=True)
class HInfTrajectoryReceipt:
    """Immutable closed-loop trajectory audit receipt with canonical SHA-256 vault digest."""

    schema: str
    object: str
    experiment_id: str
    cost_charter: str
    state_dim: int
    horizon: int
    observed_steps: int
    censored_steps: int
    certificate: RiccatiCertificate
    step_receipts: tuple[CensoredStepReceipt, ...]
    closed_loop_states: np.ndarray
    open_loop_states: np.ndarray
    controls: np.ndarray
    open_loop_nll_surrogate: float
    closed_loop_nll_surrogate: float
    delta_nll: float
    perplexity_delta_pct: float
    quantization_recovery_pct: float
    pilot18_benchmark_delta_nll: float
    pilot18_benchmark_recovery_pct: float
    meets_pilot18_recovery_benchmark: bool
    z_l2_norm: float
    w_l2_norm: float
    empirical_l2_gain: float
    dissipation_adjusted_l2_gain: float
    l2_gain_within_gamma: bool
    max_covariance_trace: float
    min_covariance_eigenvalue: float
    max_covariance_asymmetry: float
    vault_lock_sha256_ref: str
    verdict: str
    guard_ok: bool
    anse_energy_delta: float
    vault_audit_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize trajectory receipt into a canonical JSON-safe dictionary."""
        return {
            "schema": self.schema,
            "object": self.object,
            "experiment_id": self.experiment_id,
            "cost_charter": self.cost_charter,
            "state_dim": self.state_dim,
            "horizon": self.horizon,
            "observed_steps": self.observed_steps,
            "censored_steps": self.censored_steps,
            "certificate_sha256": self.certificate.certificate_sha256,
            "step_receipt_hashes": [step.receipt_sha256 for step in self.step_receipts],
            "closed_loop_states": self.closed_loop_states.tolist(),
            "open_loop_states": self.open_loop_states.tolist(),
            "controls": self.controls.tolist(),
            "open_loop_nll_surrogate": self.open_loop_nll_surrogate,
            "closed_loop_nll_surrogate": self.closed_loop_nll_surrogate,
            "delta_nll": self.delta_nll,
            "perplexity_delta_pct": self.perplexity_delta_pct,
            "quantization_recovery_pct": self.quantization_recovery_pct,
            "pilot18_benchmark_delta_nll": self.pilot18_benchmark_delta_nll,
            "pilot18_benchmark_recovery_pct": self.pilot18_benchmark_recovery_pct,
            "meets_pilot18_recovery_benchmark": self.meets_pilot18_recovery_benchmark,
            "z_l2_norm": self.z_l2_norm,
            "w_l2_norm": self.w_l2_norm,
            "empirical_l2_gain": self.empirical_l2_gain,
            "dissipation_adjusted_l2_gain": self.dissipation_adjusted_l2_gain,
            "l2_gain_within_gamma": self.l2_gain_within_gamma,
            "max_covariance_trace": self.max_covariance_trace,
            "min_covariance_eigenvalue": self.min_covariance_eigenvalue,
            "max_covariance_asymmetry": self.max_covariance_asymmetry,
            "vault_lock_sha256_ref": self.vault_lock_sha256_ref,
            "verdict": self.verdict,
            "guard_ok": self.guard_ok,
            "anse_energy_delta": self.anse_energy_delta,
            "vault_audit_sha256": self.vault_audit_sha256,
        }


# ---------------------------------------------------------------------------
# 4. Generalized Discrete-Time H-Infinity Riccati & LQR Fallback Solvers
# ---------------------------------------------------------------------------


def _matrix_psd_sqrt(mat: np.ndarray) -> np.ndarray:
    """Compute symmetric PSD square root ``M^{1/2}`` via eigendecomposition."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.sqrt(np.maximum(eigvals, 0.0))
    return (eigvecs * clipped) @ eigvecs.T


def estimate_closed_loop_hinf_norm(
    a_cl: np.ndarray,
    d_mat: np.ndarray,
    q_mat: np.ndarray,
    k_mat: np.ndarray,
    r_mat: np.ndarray,
    *,
    num_grid: int = 129,
) -> float:
    """Estimate closed-loop induced ``l2`` norm ``sup_w sigma_max(C_z (e^{jw} I - A_cl)^{-1} D)``."""
    rho = float(np.max(np.abs(np.linalg.eigvals(a_cl))))
    if rho >= 1.0:
        return float("inf")
    q_sqrt = _matrix_psd_sqrt(q_mat)
    r_sqrt = _matrix_psd_sqrt(r_mat)
    c_z = np.vstack([q_sqrt, -(r_sqrt @ k_mat)])
    d = a_cl.shape[0]
    i_d = np.eye(d, dtype=np.complex128)
    a_c = a_cl.astype(np.complex128)
    d_c = d_mat.astype(np.complex128)
    c_z_c = c_z.astype(np.complex128)

    max_sv = 0.0
    for omega in np.linspace(0.0, math.pi, num_grid):
        z_val = complex(math.cos(float(omega)), math.sin(float(omega)))
        transfer = c_z_c @ np.linalg.solve(z_val * i_d - a_c, d_c)
        sv = float(np.linalg.svd(transfer, compute_uv=False)[0])
        if sv > max_sv:
            max_sv = sv
    return max_sv


def solve_lqr_riccati(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    q_mat: np.ndarray,
    r_mat: np.ndarray,
    *,
    riccati_tol: float = DEFAULT_RICCATI_TOL,
    max_iters: int = DEFAULT_MAX_RICCATI_ITERS,
) -> tuple[np.ndarray, np.ndarray, float, float, int, bool]:
    """Solve ``theta = 0`` discrete-time LQR DARE via Joseph-form value iteration.

    Returns ``(P_lqr, K_lqr, riccati_residual, rho_cl, iterations, converged)``.
    """
    p_cur = np.array(q_mat, dtype=np.float64, copy=True)
    converged = False
    iters_run = 0
    for it in range(1, max_iters + 1):
        iters_run = it
        p_cur = 0.5 * (p_cur + p_cur.T)
        s_r = r_mat + b_mat.T @ p_cur @ b_mat
        s_r = 0.5 * (s_r + s_r.T)
        k_cur = np.linalg.solve(s_r, b_mat.T @ p_cur @ a_mat)
        a_cl = a_mat - b_mat @ k_cur
        p_next = q_mat + k_cur.T @ r_mat @ k_cur + a_cl.T @ p_cur @ a_cl
        p_next = 0.5 * (p_next + p_next.T)
        if not np.all(np.isfinite(p_next)) or float(np.linalg.norm(p_next, ord="fro")) > 1e12:
            break
        diff = float(np.linalg.norm(p_next - p_cur, ord="fro"))
        scale = max(1.0, float(np.linalg.norm(p_next, ord="fro")))
        p_cur = p_next
        if diff <= riccati_tol * scale:
            converged = True
            break

    s_r = 0.5 * ((r_mat + b_mat.T @ p_cur @ b_mat) + (r_mat + b_mat.T @ p_cur @ b_mat).T)
    k_lqr = np.linalg.solve(s_r, b_mat.T @ p_cur @ a_mat)
    a_cl = a_mat - b_mat @ k_lqr
    p_rhs = q_mat + a_mat.T @ p_cur @ a_mat - a_mat.T @ p_cur @ b_mat @ k_lqr
    p_rhs = 0.5 * (p_rhs + p_rhs.T)
    residual = float(np.linalg.norm(p_cur - p_rhs, ord="fro"))
    rho_cl = float(np.max(np.abs(np.linalg.eigvals(a_cl))))
    return p_cur, k_lqr, residual, rho_cl, iters_run, converged


def _build_certificate(
    *,
    mode: str,
    honest_fail: bool,
    fail_reason: str | None,
    gamma: float,
    theta: float,
    p_mat: np.ndarray,
    k_mat: np.ndarray,
    k_w_mat: np.ndarray,
    lambda_min_saddle: float,
    lambda_max_dt_p_d: float,
    saddle_concave: bool,
    riccati_residual: float,
    closed_loop_spectral_radius: float,
    worst_case_spectral_radius: float,
    schur_stable: bool,
    l2_gain_certified: bool,
    certified_gamma_bound: float | None,
    closed_loop_hinf_norm_estimate: float,
    iterations: int,
    converged: bool,
) -> RiccatiCertificate:
    """Assemble an immutable SHA-256 attested :class:`RiccatiCertificate`."""
    p_ro = _freeze_array(p_mat)
    k_ro = _freeze_array(k_mat)
    kw_ro = _freeze_array(k_w_mat)
    body = {
        "schema": CONTROLLER_SCHEMA,
        "object": CERTIFICATE_OBJECT,
        "mode": mode,
        "honest_fail": honest_fail,
        "fail_reason": fail_reason,
        "gamma": float(gamma),
        "theta": float(theta),
        "P": p_ro.tolist(),
        "K": k_ro.tolist(),
        "K_w": kw_ro.tolist(),
        "lambda_min_saddle": float(lambda_min_saddle),
        "lambda_max_dt_p_d": float(lambda_max_dt_p_d),
        "saddle_concave": bool(saddle_concave),
        "riccati_residual": float(riccati_residual),
        "closed_loop_spectral_radius": float(closed_loop_spectral_radius),
        "worst_case_spectral_radius": float(worst_case_spectral_radius),
        "schur_stable": bool(schur_stable),
        "l2_gain_certified": bool(l2_gain_certified),
        "certified_gamma_bound": None if certified_gamma_bound is None else float(certified_gamma_bound),
        "closed_loop_hinf_norm_estimate": float(closed_loop_hinf_norm_estimate),
        "iterations": int(iterations),
        "converged": bool(converged),
    }
    digest = compute_canonical_sha256(body)
    return RiccatiCertificate(
        schema=CONTROLLER_SCHEMA,
        object=CERTIFICATE_OBJECT,
        mode=mode,
        honest_fail=honest_fail,
        fail_reason=fail_reason,
        gamma=float(gamma),
        theta=float(theta),
        P=p_ro,
        K=k_ro,
        K_w=kw_ro,
        lambda_min_saddle=float(lambda_min_saddle),
        lambda_max_dt_p_d=float(lambda_max_dt_p_d),
        saddle_concave=bool(saddle_concave),
        riccati_residual=float(riccati_residual),
        closed_loop_spectral_radius=float(closed_loop_spectral_radius),
        worst_case_spectral_radius=float(worst_case_spectral_radius),
        schur_stable=bool(schur_stable),
        l2_gain_certified=bool(l2_gain_certified),
        certified_gamma_bound=None if certified_gamma_bound is None else float(certified_gamma_bound),
        closed_loop_hinf_norm_estimate=float(closed_loop_hinf_norm_estimate),
        iterations=int(iterations),
        converged=bool(converged),
        certificate_sha256=digest,
    )


def solve_hinf_riccati(config: HInfOFCConfig) -> RiccatiCertificate:
    """Solve game-theoretic discrete-time H-infinity GDARE with Honest-Fail LQR fallback.

    Solves ``P_t = Q + A^T P_{t+1} Lambda_t^{-1} A`` where
    ``Lambda_t = I + (B R^{-1} B^T - gamma^{-2} D D^T) P_{t+1}`` subject to
    ``lambda_min(gamma^2 I - D^T P D) > config.saddle_tol``. On any breakdown,
    emits ``honest_fail=True`` and falls back deterministically to the stabilizing
    ``theta = 0`` LQR gain ``K = (R + B^T P_lqr B)^{-1} B^T P_lqr A``.
    """
    a_mat = config.A
    b_mat = config.B
    d_mat = config.D
    q_mat = config.Q
    r_mat = config.R
    d = config.state_dim
    p = config.disturbance_dim
    gamma = config.gamma
    gamma_sq = gamma * gamma

    r_inv = np.linalg.inv(r_mat)
    m_coeff = b_mat @ r_inv @ b_mat.T - (1.0 / gamma_sq) * (d_mat @ d_mat.T)
    i_d = np.eye(d, dtype=np.float64)
    i_p = np.eye(p, dtype=np.float64)

    p_cur = np.array(q_mat, dtype=np.float64, copy=True)
    fail_reason: str | None = None
    last_lambda_min_saddle = 0.0
    last_lambda_max_dtpd = 0.0
    converged_hinf = False
    iters_run = 0

    for it in range(1, config.max_riccati_iters + 1):
        iters_run = it
        p_cur = 0.5 * (p_cur + p_cur.T)
        dt_p_d = d_mat.T @ p_cur @ d_mat
        dt_p_d = 0.5 * (dt_p_d + dt_p_d.T)
        saddle_mat = gamma_sq * i_p - dt_p_d
        last_lambda_min_saddle = float(np.min(np.linalg.eigvalsh(saddle_mat)))
        last_lambda_max_dtpd = float(np.max(np.linalg.eigvalsh(dt_p_d)))
        if last_lambda_min_saddle <= config.saddle_tol:
            fail_reason = "saddle_concavity_violated"
            break

        lam_mat = i_d + m_coeff @ p_cur
        try:
            lam_inv_a = np.linalg.solve(lam_mat, a_mat)
        except np.linalg.LinAlgError:
            fail_reason = "lambda_singular"
            break

        p_next = q_mat + a_mat.T @ p_cur @ lam_inv_a
        p_next = 0.5 * (p_next + p_next.T)
        if not np.all(np.isfinite(p_next)) or float(np.linalg.norm(p_next, ord="fro")) > 1e12:
            fail_reason = "riccati_diverged"
            break

        diff = float(np.linalg.norm(p_next - p_cur, ord="fro"))
        scale = max(1.0, float(np.linalg.norm(p_next, ord="fro")))
        p_cur = p_next
        if diff <= config.riccati_tol * scale:
            converged_hinf = True
            break

    if fail_reason is None and not converged_hinf:
        fail_reason = "riccati_not_converged"

    if fail_reason is None:
        dt_p_d = d_mat.T @ p_cur @ d_mat
        dt_p_d = 0.5 * (dt_p_d + dt_p_d.T)
        last_lambda_min_saddle = float(np.min(np.linalg.eigvalsh(gamma_sq * i_p - dt_p_d)))
        last_lambda_max_dtpd = float(np.max(np.linalg.eigvalsh(dt_p_d)))
        if last_lambda_min_saddle <= config.saddle_tol:
            fail_reason = "saddle_concavity_violated"

    if fail_reason is None:
        lam_mat = i_d + m_coeff @ p_cur
        lam_inv_a = np.linalg.solve(lam_mat, a_mat)
        p_rhs = q_mat + a_mat.T @ p_cur @ lam_inv_a
        p_rhs = 0.5 * (p_rhs + p_rhs.T)
        riccati_residual = float(np.linalg.norm(p_cur - p_rhs, ord="fro"))
        k_hinf = r_inv @ b_mat.T @ p_cur @ lam_inv_a
        k_w = (1.0 / gamma_sq) * d_mat.T @ p_cur @ lam_inv_a
        a_cl = a_mat - b_mat @ k_hinf
        rho_cl = float(np.max(np.abs(np.linalg.eigvals(a_cl))))
        rho_wc = float(np.max(np.abs(np.linalg.eigvals(lam_inv_a))))
        if rho_cl < 1.0 and rho_wc < 1.0:
            hinf_norm_est = estimate_closed_loop_hinf_norm(a_cl, d_mat, q_mat, k_hinf, r_mat)
            return _build_certificate(
                mode="hinf_minimax",
                honest_fail=False,
                fail_reason=None,
                gamma=gamma,
                theta=1.0 / gamma_sq,
                p_mat=p_cur,
                k_mat=k_hinf,
                k_w_mat=k_w,
                lambda_min_saddle=last_lambda_min_saddle,
                lambda_max_dt_p_d=last_lambda_max_dtpd,
                saddle_concave=True,
                riccati_residual=riccati_residual,
                closed_loop_spectral_radius=rho_cl,
                worst_case_spectral_radius=rho_wc,
                schur_stable=True,
                l2_gain_certified=True,
                certified_gamma_bound=gamma,
                closed_loop_hinf_norm_estimate=hinf_norm_est,
                iterations=iters_run,
                converged=True,
            )
        fail_reason = "non_schur_closed_loop"

    # Honest-Fail deterministic fallback to stabilizing theta = 0 LQR controller
    p_lqr, k_lqr, lqr_residual, rho_lqr, lqr_iters, lqr_conv = solve_lqr_riccati(
        a_mat,
        b_mat,
        q_mat,
        r_mat,
        riccati_tol=config.riccati_tol,
        max_iters=max(config.max_riccati_iters, DEFAULT_MAX_RICCATI_ITERS),
    )
    a_cl_lqr = a_mat - b_mat @ k_lqr
    schur_ok = rho_lqr < 1.0
    hinf_est_lqr = (
        estimate_closed_loop_hinf_norm(a_cl_lqr, d_mat, q_mat, k_lqr, r_mat)
        if schur_ok
        else ANSE_MAXIMUM_PAIN
    )
    return _build_certificate(
        mode="lqr_fallback",
        honest_fail=True,
        fail_reason=fail_reason,
        gamma=gamma,
        theta=0.0,
        p_mat=p_lqr,
        k_mat=k_lqr,
        k_w_mat=np.zeros((p, d), dtype=np.float64),
        lambda_min_saddle=last_lambda_min_saddle,
        lambda_max_dt_p_d=last_lambda_max_dtpd,
        saddle_concave=False,
        riccati_residual=lqr_residual,
        closed_loop_spectral_radius=rho_lqr,
        worst_case_spectral_radius=rho_lqr,
        schur_stable=schur_ok,
        l2_gain_certified=False,
        certified_gamma_bound=None,
        closed_loop_hinf_norm_estimate=hinf_est_lqr,
        iterations=lqr_iters,
        converged=lqr_conv,
    )


# ---------------------------------------------------------------------------
# 5. Censored-Receipt H-Infinity OFC Innovation Controller
# ---------------------------------------------------------------------------


class HInfInnovationController:
    """Closed-loop Risk-Sensitive H-Infinity OFC Controller with Censored Kalman Filtering."""

    def __init__(self, config: HInfOFCConfig | None = None) -> None:
        self._config: HInfOFCConfig = HInfOFCConfig() if config is None else config
        self._certificate: RiccatiCertificate = solve_hinf_riccati(self._config)
        self._x_hat_prior: np.ndarray = np.zeros(self._config.state_dim, dtype=np.float64)
        self._p_prior: np.ndarray = np.array(self._config.P0, dtype=np.float64, copy=True)
        self._step_index: int = 0
        self._prev_receipt_sha256: str = _GENESIS_SHA256

    @property
    def config(self) -> HInfOFCConfig:
        """Return immutable controller configuration."""
        return self._config

    @property
    def certificate(self) -> RiccatiCertificate:
        """Return Riccati H-infinity or Honest-Fail LQR fallback certificate."""
        return self._certificate

    @property
    def gain_k(self) -> np.ndarray:
        """Return active feedback gain matrix ``K``."""
        return self._certificate.K

    @property
    def x_hat_prior(self) -> np.ndarray:
        """Return a copy of the current prior state estimate ``x_hat_{t|t-1}``."""
        return self._x_hat_prior.copy()

    @property
    def p_prior(self) -> np.ndarray:
        """Return a copy of the current prior error covariance ``P_{t|t-1}``."""
        return self._p_prior.copy()

    def reset(
        self,
        x_hat0: Any = None,
        p0: Any = None,
    ) -> None:
        """Reset Kalman innovation filter state and receipt hash chain."""
        d = self._config.state_dim
        if x_hat0 is None:
            self._x_hat_prior = np.zeros(d, dtype=np.float64)
        else:
            self._x_hat_prior = _as_finite_vector(x_hat0, "x_hat0", d)
        if p0 is None:
            self._p_prior = np.array(self._config.P0, dtype=np.float64, copy=True)
        else:
            p0_mat = _as_finite_matrix(p0, "p0", expected_shape=(d, d))
            self._p_prior = _require_symmetric_psd(
                p0_mat,
                "p0",
                sym_tol=self._config.symmetry_tol,
                psd_tol=self._config.psd_tol,
                strictly_pd=False,
            )
        self._step_index = 0
        self._prev_receipt_sha256 = _GENESIS_SHA256

    def step(
        self,
        c_t: int,
        y_t: Any = None,
        *,
        true_state: Any = None,
        open_loop_state: Any = None,
    ) -> CensoredStepReceipt:
        """Execute one censored-receipt innovation filter + feedback control step.

        On ``c_t == 1``: applies Joseph-form symmetric PSD covariance update
        ``P_{t|t} = (I - L_t C) P_{t|t-1} (I - L_t C)^T + L_t R_v L_t^T``.
        On ``c_t == 0``: propagates prior ``P_{t|t} = P_{t|t-1}`` with zero
        innovation injection (modeling locked/summary-less vault epochs).
        """
        flag = _require_censoring_flag(c_t)
        cfg = self._config
        d = cfg.state_dim
        q_obs = cfg.obs_dim

        x_prior = self._x_hat_prior.copy()
        p_prior = 0.5 * (self._p_prior + self._p_prior.T)

        if flag == 1:
            if y_t is None:
                raise ValueError("y_t must be provided when c_t == 1")
            y_vec = _as_finite_vector(y_t, "y_t", q_obs)
            innovation = y_vec - cfg.C @ x_prior
            s_mat = cfg.C @ p_prior @ cfg.C.T + cfg.R_v
            s_mat = 0.5 * (s_mat + s_mat.T)
            kalman_gain = np.linalg.solve(s_mat, cfg.C @ p_prior).T
            x_post = x_prior + kalman_gain @ innovation
            i_lc = np.eye(d, dtype=np.float64) - kalman_gain @ cfg.C
            p_post = i_lc @ p_prior @ i_lc.T + kalman_gain @ cfg.R_v @ kalman_gain.T
            p_post = 0.5 * (p_post + p_post.T)
        else:
            if y_t is not None:
                _as_finite_vector(y_t, "y_t", q_obs)
            innovation = np.zeros(q_obs, dtype=np.float64)
            kalman_gain = np.zeros((d, q_obs), dtype=np.float64)
            x_post = x_prior.copy()
            p_post = p_prior.copy()

        control_u = -(self._certificate.K @ x_post)

        # Open-loop time update for next step prior (t+1|t)
        self._x_hat_prior = cfg.A @ x_post + cfg.B @ control_u
        p_next = cfg.A @ p_post @ cfg.A.T + cfg.D @ cfg.Q_w @ cfg.D.T
        self._p_prior = 0.5 * (p_next + p_next.T)

        eval_state = (
            _as_finite_vector(true_state, "true_state", d) if true_state is not None else x_post
        )
        stage_z_sq = float(eval_state @ cfg.Q @ eval_state + control_u @ cfg.R @ control_u)
        if open_loop_state is not None:
            ol_vec = _as_finite_vector(open_loop_state, "open_loop_state", d)
            step_nll_delta = cfg.nll_surrogate_scale * float(
                eval_state @ cfg.Q @ eval_state - ol_vec @ cfg.Q @ ol_vec
            )
        else:
            step_nll_delta = 0.0

        cov_trace = float(np.trace(p_post))
        cov_min_eig = float(np.min(np.linalg.eigvalsh(p_post)))
        cov_asym = float(np.max(np.abs(p_post - p_post.T)))

        x_prior_ro = _freeze_array(x_prior)
        x_post_ro = _freeze_array(x_post)
        innov_ro = _freeze_array(innovation)
        gain_ro = _freeze_array(kalman_gain)
        u_ro = _freeze_array(control_u)
        p_prior_ro = _freeze_array(p_prior)
        p_post_ro = _freeze_array(p_post)

        step_idx = self._step_index
        prev_sha = self._prev_receipt_sha256
        body = {
            "schema": CONTROLLER_SCHEMA,
            "object": STEP_RECEIPT_OBJECT,
            "step_index": step_idx,
            "c_t": flag,
            "observation_injected": flag == 1,
            "x_hat_prior": x_prior_ro.tolist(),
            "x_hat_post": x_post_ro.tolist(),
            "innovation": innov_ro.tolist(),
            "kalman_gain": gain_ro.tolist(),
            "control_u": u_ro.tolist(),
            "P_prior": p_prior_ro.tolist(),
            "P_post": p_post_ro.tolist(),
            "covariance_trace": cov_trace,
            "covariance_min_eig": cov_min_eig,
            "covariance_asymmetry": cov_asym,
            "step_stage_cost_z_sq": stage_z_sq,
            "step_nll_delta": step_nll_delta,
            "vault_lock_sha256_ref": cfg.vault_lock_sha256_ref,
            "prev_receipt_sha256": prev_sha,
        }
        receipt_sha = compute_canonical_sha256(body)
        self._step_index += 1
        self._prev_receipt_sha256 = receipt_sha

        return CensoredStepReceipt(
            schema=CONTROLLER_SCHEMA,
            object=STEP_RECEIPT_OBJECT,
            step_index=step_idx,
            c_t=flag,
            observation_injected=flag == 1,
            x_hat_prior=x_prior_ro,
            x_hat_post=x_post_ro,
            innovation=innov_ro,
            kalman_gain=gain_ro,
            control_u=u_ro,
            P_prior=p_prior_ro,
            P_post=p_post_ro,
            covariance_trace=cov_trace,
            covariance_min_eig=cov_min_eig,
            covariance_asymmetry=cov_asym,
            step_stage_cost_z_sq=stage_z_sq,
            step_nll_delta=step_nll_delta,
            vault_lock_sha256_ref=cfg.vault_lock_sha256_ref,
            prev_receipt_sha256=prev_sha,
            receipt_sha256=receipt_sha,
        )

    def run_closed_loop(
        self,
        x0: Any,
        disturbances: Any,
        censoring_mask: Sequence[int],
        *,
        measurement_noises: Any = None,
        x_hat0: Any = None,
        p0: Any = None,
        experiment_id: str = "PILOT18-HINF-OFC-CLOSED-LOOP",
    ) -> HInfTrajectoryReceipt:
        """Run a full deterministic closed-loop simulation against open-loop NF4 baseline."""
        exp_id = _require_nonempty_str(experiment_id, "experiment_id")
        cfg = self._config
        d = cfg.state_dim
        p = cfg.disturbance_dim
        q_obs = cfg.obs_dim

        x_init = _as_finite_vector(x0, "x0", d)
        w_seq = _as_finite_matrix(disturbances, "disturbances")
        if w_seq.shape[1] != p:
            raise ValueError(f"disturbances must have shape (T, {p}), got {w_seq.shape}")
        horizon = w_seq.shape[0]

        if isinstance(censoring_mask, (str, bytes)) or len(censoring_mask) != horizon:
            raise ValueError(f"censoring_mask must have length {horizon}")
        flags = [_require_censoring_flag(flag) for flag in censoring_mask]

        if measurement_noises is None:
            v_seq = np.zeros((horizon, q_obs), dtype=np.float64)
        else:
            v_seq = _as_finite_matrix(
                measurement_noises,
                "measurement_noises",
                expected_shape=(horizon, q_obs),
            )

        self.reset(x_hat0=x_hat0, p0=p0)

        cl_states = np.zeros((horizon + 1, d), dtype=np.float64)
        ol_states = np.zeros((horizon + 1, d), dtype=np.float64)
        controls = np.zeros((horizon, cfg.control_dim), dtype=np.float64)
        cl_states[0] = x_init
        ol_states[0] = x_init

        receipts: list[CensoredStepReceipt] = []
        z_sq_sum = 0.0
        w_sq_sum = 0.0

        for t in range(horizon):
            x_t = cl_states[t]
            x_ol_t = ol_states[t]
            w_t = w_seq[t]
            c_t = flags[t]
            y_t = (cfg.C @ x_t + v_seq[t]) if c_t == 1 else None

            step_rec = self.step(
                c_t,
                y_t,
                true_state=x_t,
                open_loop_state=x_ol_t,
            )
            receipts.append(step_rec)
            u_t = step_rec.control_u
            controls[t] = u_t

            z_sq_sum += step_rec.step_stage_cost_z_sq
            w_sq_sum += float(w_t @ w_t)

            cl_states[t + 1] = cfg.A @ x_t + cfg.B @ u_t + cfg.D @ w_t
            ol_states[t + 1] = cfg.A @ x_ol_t + cfg.D @ w_t

        # Post-control (t = 1..T) NLL surrogate energies vs uncompensated open-loop NF4
        ol_energy = float(
            np.mean([float(ol_states[t] @ cfg.Q @ ol_states[t]) for t in range(1, horizon + 1)])
        )
        cl_energy = float(
            np.mean([float(cl_states[t] @ cfg.Q @ cl_states[t]) for t in range(1, horizon + 1)])
        )
        ol_nll = cfg.nll_surrogate_scale * ol_energy
        cl_nll = cfg.nll_surrogate_scale * cl_energy
        delta_nll = cl_nll - ol_nll
        ppl_delta_pct = 100.0 * (math.exp(delta_nll) - 1.0)
        recovery_pct = (
            100.0 * (ol_nll - cl_nll) / ol_nll if ol_nll > 0.0 else 0.0
        )

        z_l2 = math.sqrt(max(0.0, z_sq_sum))
        w_l2 = math.sqrt(max(0.0, w_sq_sum))
        if w_l2 > 0.0:
            emp_l2_gain = z_l2 / w_l2
            p_cert = self._certificate.P
            v_init = float(cl_states[0] @ p_cert @ cl_states[0])
            v_final = float(cl_states[-1] @ p_cert @ cl_states[-1])
            adj_num = max(0.0, z_sq_sum + v_final - v_init)
            diss_adj_gain = math.sqrt(adj_num) / w_l2
        else:
            emp_l2_gain = 0.0
            diss_adj_gain = 0.0

        obs_count = sum(flags)
        cens_count = horizon - obs_count
        max_cov_trace = max(r.covariance_trace for r in receipts)
        min_cov_eig = min(r.covariance_min_eig for r in receipts)
        max_cov_asym = max(r.covariance_asymmetry for r in receipts)

        l2_within_gamma = bool(
            self._certificate.l2_gain_certified
            and diss_adj_gain <= cfg.gamma + 1e-6
            and self._certificate.closed_loop_hinf_norm_estimate <= cfg.gamma + 1e-6
        )
        cov_valid = bool(
            min_cov_eig >= -cfg.psd_tol
            and max_cov_asym <= cfg.symmetry_tol
            and math.isfinite(max_cov_trace)
        )
        guard_ok = bool(
            not self._certificate.honest_fail
            and self._certificate.schur_stable
            and l2_within_gamma
            and cov_valid
        )
        verdict = "PASS" if guard_ok else "HONEST_FAIL"
        anse_delta = delta_nll if guard_ok else ANSE_MAXIMUM_PAIN
        meets_p18 = bool(
            delta_nll < 0.0 and recovery_pct >= PILOT18_BENCHMARK_RECOVERY_PCT
        )

        cl_ro = _freeze_array(cl_states)
        ol_ro = _freeze_array(ol_states)
        u_ro = _freeze_array(controls)
        step_tuple = tuple(receipts)

        body = {
            "schema": CONTROLLER_SCHEMA,
            "object": TRAJECTORY_RECEIPT_OBJECT,
            "experiment_id": exp_id,
            "cost_charter": CHARTER_COST_POLICY,
            "state_dim": d,
            "horizon": horizon,
            "observed_steps": obs_count,
            "censored_steps": cens_count,
            "certificate_sha256": self._certificate.certificate_sha256,
            "step_receipt_hashes": [step.receipt_sha256 for step in step_tuple],
            "closed_loop_states": cl_ro.tolist(),
            "open_loop_states": ol_ro.tolist(),
            "controls": u_ro.tolist(),
            "open_loop_nll_surrogate": ol_nll,
            "closed_loop_nll_surrogate": cl_nll,
            "delta_nll": delta_nll,
            "perplexity_delta_pct": ppl_delta_pct,
            "quantization_recovery_pct": recovery_pct,
            "pilot18_benchmark_delta_nll": PILOT18_BENCHMARK_DELTA_NLL,
            "pilot18_benchmark_recovery_pct": PILOT18_BENCHMARK_RECOVERY_PCT,
            "meets_pilot18_recovery_benchmark": meets_p18,
            "z_l2_norm": z_l2,
            "w_l2_norm": w_l2,
            "empirical_l2_gain": emp_l2_gain,
            "dissipation_adjusted_l2_gain": diss_adj_gain,
            "l2_gain_within_gamma": l2_within_gamma,
            "max_covariance_trace": max_cov_trace,
            "min_covariance_eigenvalue": min_cov_eig,
            "max_covariance_asymmetry": max_cov_asym,
            "vault_lock_sha256_ref": cfg.vault_lock_sha256_ref,
            "verdict": verdict,
            "guard_ok": guard_ok,
            "anse_energy_delta": anse_delta,
        }
        vault_sha = compute_canonical_sha256(body)

        return HInfTrajectoryReceipt(
            schema=CONTROLLER_SCHEMA,
            object=TRAJECTORY_RECEIPT_OBJECT,
            experiment_id=exp_id,
            cost_charter=CHARTER_COST_POLICY,
            state_dim=d,
            horizon=horizon,
            observed_steps=obs_count,
            censored_steps=cens_count,
            certificate=self._certificate,
            step_receipts=step_tuple,
            closed_loop_states=cl_ro,
            open_loop_states=ol_ro,
            controls=u_ro,
            open_loop_nll_surrogate=ol_nll,
            closed_loop_nll_surrogate=cl_nll,
            delta_nll=delta_nll,
            perplexity_delta_pct=ppl_delta_pct,
            quantization_recovery_pct=recovery_pct,
            pilot18_benchmark_delta_nll=PILOT18_BENCHMARK_DELTA_NLL,
            pilot18_benchmark_recovery_pct=PILOT18_BENCHMARK_RECOVERY_PCT,
            meets_pilot18_recovery_benchmark=meets_p18,
            z_l2_norm=z_l2,
            w_l2_norm=w_l2,
            empirical_l2_gain=emp_l2_gain,
            dissipation_adjusted_l2_gain=diss_adj_gain,
            l2_gain_within_gamma=l2_within_gamma,
            max_covariance_trace=max_cov_trace,
            min_covariance_eigenvalue=min_cov_eig,
            max_covariance_asymmetry=max_cov_asym,
            vault_lock_sha256_ref=cfg.vault_lock_sha256_ref,
            verdict=verdict,
            guard_ok=guard_ok,
            anse_energy_delta=anse_delta,
            vault_audit_sha256=vault_sha,
        )


# ---------------------------------------------------------------------------
# 6. Cryptographic Receipt & Certificate Verifiers
# ---------------------------------------------------------------------------


def _verify_sha_envelope(
    data: Mapping[str, Any],
    *,
    expected_object: str,
    hash_key: str,
) -> bool:
    """Verify schema, object tag, hex digest format, and exact canonical SHA-256."""
    if data.get("schema") != CONTROLLER_SCHEMA or data.get("object") != expected_object:
        return False
    digest = data.get(hash_key)
    if not isinstance(digest, str) or not _SHA256_HEX_RE.match(digest):
        return False
    body = {k: v for k, v in data.items() if k != hash_key}
    try:
        recomputed = compute_canonical_sha256(body)
    except ValueError:
        return False
    return recomputed == digest


def verify_riccati_certificate(certificate: RiccatiCertificate | Mapping[str, Any]) -> bool:
    """Verify integrity and semantic consistency of a :class:`RiccatiCertificate`."""
    if isinstance(certificate, RiccatiCertificate):
        data = certificate.to_dict()
    elif isinstance(certificate, Mapping):
        data = dict(certificate)
    else:
        raise ValueError("certificate must be a RiccatiCertificate or mapping")
    if not _verify_sha_envelope(data, expected_object=CERTIFICATE_OBJECT, hash_key="certificate_sha256"):
        return False
    honest_fail = data.get("honest_fail")
    mode = data.get("mode")
    certified = data.get("l2_gain_certified")
    if honest_fail and (mode != "lqr_fallback" or certified is not False):
        return False
    if not honest_fail and (mode != "hinf_minimax" or certified is not True):
        return False
    return True


def verify_step_receipt(receipt: CensoredStepReceipt | Mapping[str, Any]) -> bool:
    """Verify integrity and censoring semantics of a :class:`CensoredStepReceipt`."""
    if isinstance(receipt, CensoredStepReceipt):
        data = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        data = dict(receipt)
    else:
        raise ValueError("receipt must be a CensoredStepReceipt or mapping")
    if not _verify_sha_envelope(data, expected_object=STEP_RECEIPT_OBJECT, hash_key="receipt_sha256"):
        return False
    c_t = data.get("c_t")
    injected = data.get("observation_injected")
    if c_t not in (0, 1) or injected is not (c_t == 1):
        return False
    return True


def verify_trajectory_receipt(receipt: HInfTrajectoryReceipt | Mapping[str, Any]) -> bool:
    """Verify integrity, charter, verdict semantics, and chain digest of a trajectory receipt."""
    if isinstance(receipt, HInfTrajectoryReceipt):
        if not verify_riccati_certificate(receipt.certificate):
            return False
        prev_hash = _GENESIS_SHA256
        for step in receipt.step_receipts:
            if step.prev_receipt_sha256 != prev_hash or not verify_step_receipt(step):
                return False
            prev_hash = step.receipt_sha256
        data = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        data = dict(receipt)
    else:
        raise ValueError("receipt must be an HInfTrajectoryReceipt or mapping")

    if data.get("cost_charter") != CHARTER_COST_POLICY:
        return False
    if not _verify_sha_envelope(data, expected_object=TRAJECTORY_RECEIPT_OBJECT, hash_key="vault_audit_sha256"):
        return False
    verdict = data.get("verdict")
    guard_ok = data.get("guard_ok")
    if verdict not in ("PASS", "HONEST_FAIL"):
        return False
    if (verdict == "PASS") is not bool(guard_ok):
        return False
    return True
