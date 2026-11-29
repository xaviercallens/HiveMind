# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Primal-Dual Control Barrier and Bit-Budget Lyapunov Gain Controller (NEURAL-CTRL-DYN-59).

Cleanroom Python 3.11+ standard-library-only implementation for NF4+OFC multi-domain
vaults (grounded in ``PILOT14`` and ``PILOT18``) under the ``0.00 EUR / 0.00 USD``
compute-reciprocity charter.

Core guarantees:

1. **Immutable Validated Telemetry, Config, Lock State & Step Certificates:**
   Frozen dataclasses :class:`DomainTelemetry`, :class:`ControllerConfig`,
   :class:`VaultLockState`, and :class:`StepCertificate` enforce strict finite-float,
   dimension, bit-budget, and compression-ratio invariants with canonical SHA-256
   receipt digests.
2. **Discrete-Time Exponential Control Barrier Function (CBF) Projection & Guard:**
   Defines ``h_k(x_t) = tau_k - Delta_k(x_t)`` with strict anchor non-regression
   ``tau_0 = 0.0`` and enforces ``h_k(x_{t+1}) >= (1 - gamma_cbf) * h_k(x_t)`` for
   ``gamma_cbf in (0, 1]``. Projects feasible updates inducing ``D0 > 0`` onto the safe
   half-space via Dykstra alternating projections and triggers deterministic fail-closed
   ``guard_ok=False`` rollback on unrecoverable anchor regressions (modeled on
   ``PILOT14`` ``D0 +1.025%``) while certifying ``PILOT18`` ARM5 ``D0 -2.8%`` margin.
3. **Primal-Dual Projected KKT Gain Allocation & Composite Lyapunov Descent:**
   Couples the composite energy-calibration-recovery Lyapunov function
   ``V(x_t) = 0.5 * ||Delta E(x_t)||_2^2 + (lambda_ece / 2) * max(0, Delta ECE(x_t))^2
   + (mu_rec / 2) * max(0, rho_target - rho_rec(x_t))^2`` with bit-budget dual dynamics
   ``nu_{t+1} = max(0, nu_t + eta_dual * (b(u_t) - b_max))`` enforcing effective
   bit-width ``b(u_t) = b_nf4 + sum_k w_k * r_ofc(u_{t,k}) <= b_max`` (``4.7245`` bpp,
   compression ratio ``b(u_t) / 16 = 0.29528125 <= 0.30x`` FP16) and strict discrete
   Lyapunov decrease ``V(x_{t+1}) - V(x_t) <= -alpha * ||u_t - u_ref||_2^2 <= 0``.
4. **Deterministic Lock-Only Vault Attestation:**
   Validates vault lock payload integrity, bit-budget/compression invariants, and
   exact bitwise fallback readiness even when auxiliary summary JSON and archive
   directories are absent (matching ``pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONTROLLER_SCHEMA: str = "hivemind.ofc_barrier_lyapunov_controller/1"
STEP_CERTIFICATE_OBJECT: str = "hivemind.ofc_barrier_lyapunov_step_certificate"
VAULT_ATTESTATION_OBJECT: str = "hivemind.ofc_barrier_lyapunov_vault_attestation"
CHARTER_COST_POLICY: str = "0.00 EUR / 0.00 USD"

ANSE_MAXIMUM_PAIN: float = 1e6
FP16_BIT_WIDTH: float = 16.0
DEFAULT_B_NF4: float = 4.25
DEFAULT_B_MAX: float = 4.7245
DEFAULT_MAX_COMPRESSION_RATIO: float = 0.30
DEFAULT_RHO_TARGET: float = 0.7434
DEFAULT_FEASIBILITY_TOL: float = 1e-9
DEFAULT_LYAPUNOV_TOL: float = 1e-12

PILOT18_CANONICAL_DOMAINS: tuple[str, ...] = (
    "D0_general_prose",
    "D1_python_systems_code",
    "D2_formal_math_lean4",
    "D3_computational_physics",
)
PILOT18_LOCK_FILENAME: str = "pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

Vector = tuple[float, ...]
Matrix = tuple[tuple[float, ...], ...]


# ---------------------------------------------------------------------------
# 1. Pure-Python Validation, Vector Algebra & Canonical SHA-256 Helpers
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


def _require_non_negative_float(value: Any, name: str) -> float:
    """Validate that ``value`` is finite and >= 0."""
    out = _require_finite_float(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {out!r}")
    return out


def _require_int(value: Any, name: str, *, min_value: int = 0) -> int:
    """Validate that ``value`` is a non-boolean int >= ``min_value``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    """Validate that ``value`` is strictly a bool."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_non_empty_str(value: Any, name: str) -> str:
    """Validate that ``value`` is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_sha256_hex(value: Any, name: str) -> str:
    """Validate that ``value`` is a 64-char lowercase hexadecimal SHA-256 digest."""
    if not isinstance(value, str) or _SHA256_HEX_RE.match(value) is None:
        raise ValueError(f"{name} must be a 64-character lowercase hex SHA-256 digest")
    return value


def _require_domain_names(names: Sequence[str], name: str = "domain_names") -> tuple[str, ...]:
    """Validate a non-empty tuple of unique, non-empty domain names."""
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise TypeError(f"{name} must be a sequence of domain name strings")
    if len(names) == 0:
        raise ValueError(f"{name} must be non-empty")
    out = tuple(_require_non_empty_str(item, f"{name}[{idx}]") for idx, item in enumerate(names))
    if len(set(out)) != len(out):
        raise ValueError(f"{name} must contain unique domain names")
    return out


def _to_vector(values: Sequence[float], name: str, *, expected_len: int | None = None) -> Vector:
    """Validate and convert a sequence of real numbers into an immutable float tuple."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    if len(values) == 0:
        raise ValueError(f"{name} must be non-empty")
    vec = tuple(_require_finite_float(v, f"{name}[{idx}]") for idx, v in enumerate(values))
    if expected_len is not None and len(vec) != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got {len(vec)}")
    return vec


def _to_square_matrix(rows: Sequence[Sequence[float]], name: str, *, expected_dim: int | None = None) -> Matrix:
    """Validate and convert a 2D sequence into an immutable square float matrix."""
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or len(rows) == 0:
        raise ValueError(f"{name} must be a non-empty 2D sequence")
    dim = len(rows)
    if expected_dim is not None and dim != expected_dim:
        raise ValueError(f"{name} must have dimension {expected_dim}x{expected_dim}, got {dim}")
    mat = tuple(_to_vector(row, f"{name}[{r}]", expected_len=dim) for r, row in enumerate(rows))
    return mat


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _norm_sq(a: Sequence[float]) -> float:
    return math.fsum(x * x for x in a)


def _norm2(a: Sequence[float]) -> float:
    return math.sqrt(_norm_sq(a))


def _matvec(mat: Matrix, vec: Sequence[float]) -> Vector:
    return tuple(_dot(row, vec) for row in mat)


def _matvec_t(mat: Matrix, vec: Sequence[float]) -> Vector:
    dim = len(mat)
    return tuple(math.fsum(mat[r][c] * vec[r] for r in range(dim)) for c in range(dim))


def _frobenius_norm_sq(mat: Matrix) -> float:
    return math.fsum(val * val for row in mat for val in row)


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize ``payload`` into deterministic canonical UTF-8 JSON bytes."""
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def compute_canonical_sha256(
    payload: Mapping[str, Any],
    *,
    exclude_keys: frozenset[str] = frozenset({"receipt_sha256", "attestation_sha256"}),
) -> str:
    """Compute a deterministic lowercase SHA-256 hex digest over a canonical payload."""
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    filtered = {k: v for k, v in payload.items() if k not in exclude_keys}
    return hashlib.sha256(canonical_json_bytes(filtered)).hexdigest()


# ---------------------------------------------------------------------------
# 2. Immutable Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainTelemetry:
    """Immutable multi-domain telemetry snapshot at discrete control step ``step_index``.

    ``energy_residuals`` represents per-domain quantization energy gap ``Delta E(x_t)``
    above the FP32 reference across ``K`` domains; ``domain_drifts`` represents per-domain
    drift ``Delta_k(x_t)`` where index ``0`` is the anchor domain ``D0``.
    """

    domain_names: tuple[str, ...]
    energy_residuals: Vector
    domain_drifts: Vector
    delta_ece: float
    rho_rec: float
    step_index: int = 0

    def __post_init__(self) -> None:
        names = _require_domain_names(self.domain_names, "domain_names")
        k = len(names)
        energies = _to_vector(self.energy_residuals, "energy_residuals", expected_len=k)
        drifts = _to_vector(self.domain_drifts, "domain_drifts", expected_len=k)
        d_ece = _require_finite_float(self.delta_ece, "delta_ece")
        rho = _require_finite_float(self.rho_rec, "rho_rec")
        step = _require_int(self.step_index, "step_index", min_value=0)
        object.__setattr__(self, "domain_names", names)
        object.__setattr__(self, "energy_residuals", energies)
        object.__setattr__(self, "domain_drifts", drifts)
        object.__setattr__(self, "delta_ece", d_ece)
        object.__setattr__(self, "rho_rec", rho)
        object.__setattr__(self, "step_index", step)

    @property
    def num_domains(self) -> int:
        return len(self.domain_names)

    @property
    def d0_drift(self) -> float:
        return self.domain_drifts[0]

    @property
    def mean_energy_residual(self) -> float:
        return math.fsum(self.energy_residuals) / float(self.num_domains)

    @property
    def all_domains_non_regressing(self) -> bool:
        return all(d <= 0.0 for d in self.domain_drifts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_names": list(self.domain_names),
            "energy_residuals": list(self.energy_residuals),
            "domain_drifts": list(self.domain_drifts),
            "d0_drift": self.d0_drift,
            "mean_energy_residual": self.mean_energy_residual,
            "delta_ece": self.delta_ece,
            "rho_rec": self.rho_rec,
            "step_index": self.step_index,
        }

    def digest_sha256(self) -> str:
        return compute_canonical_sha256(self.to_dict())


@dataclass(frozen=True)
class ControllerConfig:
    """Immutable configuration for the Primal-Dual CBF & Bit-Budget Lyapunov controller."""

    num_domains: int = 4
    domain_names: tuple[str, ...] = PILOT18_CANONICAL_DOMAINS
    domain_weights: Vector = (0.25, 0.25, 0.25, 0.25)
    tau_limits: Vector = (0.0, 0.0, 0.0, 0.0)
    gamma_cbf: float = 0.5
    u_max: float = 1.0
    u_ref: Vector = (0.0, 0.0, 0.0, 0.0)
    lambda_ece: float = 1.0
    mu_rec: float = 1.0
    rho_target: float = DEFAULT_RHO_TARGET
    alpha_lyapunov: float = 1e-3
    eta_primal: float = 0.95
    eta_dual: float = 0.5
    rho_reg: float = 1e-4
    b_nf4: float = DEFAULT_B_NF4
    ofc_bit_slope: float = 0.40
    ofc_bit_quad: float = 0.20
    b_max: float = DEFAULT_B_MAX
    fp16_bits: float = FP16_BIT_WIDTH
    max_compression_ratio: float = DEFAULT_MAX_COMPRESSION_RATIO
    nu_max: float = 100.0
    max_kkt_iters: int = 128
    kkt_tol: float = 1e-10
    charter_cost: str = CHARTER_COST_POLICY

    def __post_init__(self) -> None:
        k = _require_int(self.num_domains, "num_domains", min_value=1)
        names = _require_domain_names(self.domain_names, "domain_names")
        if len(names) != k:
            raise ValueError(f"domain_names length ({len(names)}) must match num_domains ({k})")

        weights = _to_vector(self.domain_weights, "domain_weights", expected_len=k)
        if any(w <= 0.0 for w in weights):
            raise ValueError("domain_weights entries must be strictly positive")
        if not math.isclose(math.fsum(weights), 1.0, abs_tol=1e-9):
            raise ValueError(f"domain_weights must sum to 1.0, got {math.fsum(weights)!r}")

        taus = _to_vector(self.tau_limits, "tau_limits", expected_len=k)
        if taus[0] != 0.0:
            raise ValueError(f"tau_limits[0] must equal 0.0 for D0 non-regression, got {taus[0]!r}")
        if any(t < 0.0 for t in taus):
            raise ValueError("tau_limits entries must be >= 0.0")

        gamma = _require_positive_float(self.gamma_cbf, "gamma_cbf")
        if gamma > 1.0:
            raise ValueError(f"gamma_cbf must lie in (0, 1], got {gamma!r}")

        u_max = _require_positive_float(self.u_max, "u_max")
        u_ref = _to_vector(self.u_ref, "u_ref", expected_len=k)
        if any(val < 0.0 or val > u_max for val in u_ref):
            raise ValueError(f"u_ref entries must lie within [0, u_max={u_max}]")

        lam_ece = _require_non_negative_float(self.lambda_ece, "lambda_ece")
        mu_rec = _require_non_negative_float(self.mu_rec, "mu_rec")
        rho_target = _require_positive_float(self.rho_target, "rho_target")
        if rho_target > 1.0:
            raise ValueError(f"rho_target must lie in (0, 1], got {rho_target!r}")

        alpha = _require_positive_float(self.alpha_lyapunov, "alpha_lyapunov")
        eta_p = _require_positive_float(self.eta_primal, "eta_primal")
        if eta_p > 1.0:
            raise ValueError(f"eta_primal must lie in (0, 1], got {eta_p!r}")
        eta_d = _require_positive_float(self.eta_dual, "eta_dual")
        rho_reg = _require_non_negative_float(self.rho_reg, "rho_reg")

        b_nf4 = _require_positive_float(self.b_nf4, "b_nf4")
        slope = _require_positive_float(self.ofc_bit_slope, "ofc_bit_slope")
        quad = _require_non_negative_float(self.ofc_bit_quad, "ofc_bit_quad")
        b_max = _require_positive_float(self.b_max, "b_max")
        if b_max <= b_nf4:
            raise ValueError(f"b_max ({b_max}) must be strictly greater than b_nf4 ({b_nf4})")

        fp16_bits = _require_positive_float(self.fp16_bits, "fp16_bits")
        max_ratio = _require_positive_float(self.max_compression_ratio, "max_compression_ratio")
        if max_ratio > 1.0:
            raise ValueError(f"max_compression_ratio must lie in (0, 1], got {max_ratio!r}")
        if b_max / fp16_bits > max_ratio + 1e-12:
            raise ValueError(
                f"b_max / fp16_bits ({b_max / fp16_bits:.8f}) exceeds max_compression_ratio ({max_ratio})"
            )

        nu_max = _require_positive_float(self.nu_max, "nu_max")
        max_kkt = _require_int(self.max_kkt_iters, "max_kkt_iters", min_value=1)
        kkt_tol = _require_positive_float(self.kkt_tol, "kkt_tol")
        if self.charter_cost != CHARTER_COST_POLICY:
            raise ValueError(f"charter_cost must equal {CHARTER_COST_POLICY!r}")

        object.__setattr__(self, "num_domains", k)
        object.__setattr__(self, "domain_names", names)
        object.__setattr__(self, "domain_weights", weights)
        object.__setattr__(self, "tau_limits", taus)
        object.__setattr__(self, "gamma_cbf", gamma)
        object.__setattr__(self, "u_max", u_max)
        object.__setattr__(self, "u_ref", u_ref)
        object.__setattr__(self, "lambda_ece", lam_ece)
        object.__setattr__(self, "mu_rec", mu_rec)
        object.__setattr__(self, "rho_target", rho_target)
        object.__setattr__(self, "alpha_lyapunov", alpha)
        object.__setattr__(self, "eta_primal", eta_p)
        object.__setattr__(self, "eta_dual", eta_d)
        object.__setattr__(self, "rho_reg", rho_reg)
        object.__setattr__(self, "b_nf4", b_nf4)
        object.__setattr__(self, "ofc_bit_slope", slope)
        object.__setattr__(self, "ofc_bit_quad", quad)
        object.__setattr__(self, "b_max", b_max)
        object.__setattr__(self, "fp16_bits", fp16_bits)
        object.__setattr__(self, "max_compression_ratio", max_ratio)
        object.__setattr__(self, "nu_max", nu_max)
        object.__setattr__(self, "max_kkt_iters", max_kkt)
        object.__setattr__(self, "kkt_tol", kkt_tol)

    @property
    def max_effective_compression_ratio(self) -> float:
        return self.b_max / self.fp16_bits

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_domains": self.num_domains,
            "domain_names": list(self.domain_names),
            "domain_weights": list(self.domain_weights),
            "tau_limits": list(self.tau_limits),
            "gamma_cbf": self.gamma_cbf,
            "u_max": self.u_max,
            "u_ref": list(self.u_ref),
            "lambda_ece": self.lambda_ece,
            "mu_rec": self.mu_rec,
            "rho_target": self.rho_target,
            "alpha_lyapunov": self.alpha_lyapunov,
            "eta_primal": self.eta_primal,
            "eta_dual": self.eta_dual,
            "rho_reg": self.rho_reg,
            "b_nf4": self.b_nf4,
            "ofc_bit_slope": self.ofc_bit_slope,
            "ofc_bit_quad": self.ofc_bit_quad,
            "b_max": self.b_max,
            "fp16_bits": self.fp16_bits,
            "max_compression_ratio": self.max_compression_ratio,
            "nu_max": self.nu_max,
            "max_kkt_iters": self.max_kkt_iters,
            "kkt_tol": self.kkt_tol,
            "charter_cost": self.charter_cost,
        }


@dataclass(frozen=True)
class DomainDynamicsModel:
    """Immutable linear-contractive multi-domain dynamics model for NF4+OFC residual gains."""

    energy_gain_matrix: Matrix
    drift_sensitivity_matrix: Matrix
    ece_sensitivity: Vector
    recovery_sensitivity: Vector | None = None
    initial_quant_gap: float | None = None
    energy_disturbance: Vector | None = None
    drift_disturbance: Vector | None = None
    ece_disturbance: float = 0.0

    def __post_init__(self) -> None:
        b_mat = _to_square_matrix(self.energy_gain_matrix, "energy_gain_matrix")
        k = len(b_mat)
        g_mat = _to_square_matrix(self.drift_sensitivity_matrix, "drift_sensitivity_matrix", expected_dim=k)
        s_ece = _to_vector(self.ece_sensitivity, "ece_sensitivity", expected_len=k)

        gap: float | None = None
        if self.initial_quant_gap is not None:
            gap = _require_positive_float(self.initial_quant_gap, "initial_quant_gap")

        s_rec: Vector | None = None
        if self.recovery_sensitivity is not None:
            s_rec = _to_vector(self.recovery_sensitivity, "recovery_sensitivity", expected_len=k)
        elif gap is None:
            raise ValueError("Provide either initial_quant_gap > 0 or recovery_sensitivity")

        e_dist = (
            tuple(0.0 for _ in range(k))
            if self.energy_disturbance is None
            else _to_vector(self.energy_disturbance, "energy_disturbance", expected_len=k)
        )
        d_dist = (
            tuple(0.0 for _ in range(k))
            if self.drift_disturbance is None
            else _to_vector(self.drift_disturbance, "drift_disturbance", expected_len=k)
        )
        ece_dist = _require_finite_float(self.ece_disturbance, "ece_disturbance")

        object.__setattr__(self, "energy_gain_matrix", b_mat)
        object.__setattr__(self, "drift_sensitivity_matrix", g_mat)
        object.__setattr__(self, "ece_sensitivity", s_ece)
        object.__setattr__(self, "recovery_sensitivity", s_rec)
        object.__setattr__(self, "initial_quant_gap", gap)
        object.__setattr__(self, "energy_disturbance", e_dist)
        object.__setattr__(self, "drift_disturbance", d_dist)
        object.__setattr__(self, "ece_disturbance", ece_dist)

    @property
    def num_domains(self) -> int:
        return len(self.energy_gain_matrix)

    def effective_recovery_sensitivity(self) -> Vector:
        """Return exact linear sensitivity ``d(rho_rec) / du``."""
        if self.recovery_sensitivity is not None:
            return self.recovery_sensitivity
        assert self.initial_quant_gap is not None
        k = self.num_domains
        ones = tuple(1.0 / (float(k) * self.initial_quant_gap) for _ in range(k))
        return _matvec_t(self.energy_gain_matrix, ones)


@dataclass(frozen=True)
class VaultLockState:
    """Immutable lock-only vault attestation record with SHA-256 provenance."""

    schema: str
    attestation_object: str
    vault_id: str
    lock_filename: str
    experiment_id: str
    model_id: str
    selected_winner: str
    domain_names: tuple[str, ...]
    bits_per_param: float
    compression_ratio: float
    fp16_mb: float
    quantized_mb: float
    delta_e: float
    ppl_delta_pct: float
    ece_delta_pct: float
    d0_drift_pct: float
    rho_rec: float
    domains_improved: int
    domains_total: int
    rollback_max_err: float
    fallback_ready: bool
    summary_present: bool
    archive_present: bool
    guard_ok: bool
    bit_budget_ok: bool
    verdict: str
    source_lock_sha256: str
    cost_charter: str
    attestation_sha256: str

    def __post_init__(self) -> None:
        if self.schema != CONTROLLER_SCHEMA:
            raise ValueError(f"schema must equal {CONTROLLER_SCHEMA!r}")
        if self.attestation_object != VAULT_ATTESTATION_OBJECT:
            raise ValueError(f"attestation_object must equal {VAULT_ATTESTATION_OBJECT!r}")
        _require_non_empty_str(self.vault_id, "vault_id")
        _require_non_empty_str(self.lock_filename, "lock_filename")
        _require_non_empty_str(self.experiment_id, "experiment_id")
        _require_non_empty_str(self.model_id, "model_id")
        _require_non_empty_str(self.selected_winner, "selected_winner")
        names = _require_domain_names(self.domain_names, "domain_names")

        bpp = _require_positive_float(self.bits_per_param, "bits_per_param")
        ratio = _require_positive_float(self.compression_ratio, "compression_ratio")
        if ratio > 1.0:
            raise ValueError(f"compression_ratio must lie in (0, 1], got {ratio!r}")
        if not math.isclose(ratio, bpp / FP16_BIT_WIDTH, abs_tol=1e-4):
            raise ValueError(
                f"compression_ratio ({ratio}) inconsistent with bits_per_param / 16 ({bpp / FP16_BIT_WIDTH})"
            )

        fp16_mb = _require_positive_float(self.fp16_mb, "fp16_mb")
        q_mb = _require_positive_float(self.quantized_mb, "quantized_mb")
        d_e = _require_finite_float(self.delta_e, "delta_e")
        ppl_pct = _require_finite_float(self.ppl_delta_pct, "ppl_delta_pct")
        ece_pct = _require_finite_float(self.ece_delta_pct, "ece_delta_pct")
        d0_pct = _require_finite_float(self.d0_drift_pct, "d0_drift_pct")
        rho = _require_finite_float(self.rho_rec, "rho_rec")

        dom_total = _require_int(self.domains_total, "domains_total", min_value=1)
        if dom_total != len(names):
            raise ValueError(f"domains_total ({dom_total}) must match len(domain_names) ({len(names)})")
        dom_imp = _require_int(self.domains_improved, "domains_improved", min_value=0)
        if dom_imp > dom_total:
            raise ValueError(f"domains_improved ({dom_imp}) cannot exceed domains_total ({dom_total})")

        rb_err = _require_non_negative_float(self.rollback_max_err, "rollback_max_err")
        fb_ready = _require_bool(self.fallback_ready, "fallback_ready")
        sum_pres = _require_bool(self.summary_present, "summary_present")
        arc_pres = _require_bool(self.archive_present, "archive_present")
        g_ok = _require_bool(self.guard_ok, "guard_ok")
        b_ok = _require_bool(self.bit_budget_ok, "bit_budget_ok")
        if self.verdict not in ("PASS", "FAIL"):
            raise ValueError(f"verdict must be 'PASS' or 'FAIL', got {self.verdict!r}")

        src_sha = _require_sha256_hex(self.source_lock_sha256, "source_lock_sha256")
        att_sha = _require_sha256_hex(self.attestation_sha256, "attestation_sha256")
        if self.cost_charter != CHARTER_COST_POLICY:
            raise ValueError(f"cost_charter must equal {CHARTER_COST_POLICY!r}")

        object.__setattr__(self, "domain_names", names)
        object.__setattr__(self, "bits_per_param", bpp)
        object.__setattr__(self, "compression_ratio", ratio)
        object.__setattr__(self, "fp16_mb", fp16_mb)
        object.__setattr__(self, "quantized_mb", q_mb)
        object.__setattr__(self, "delta_e", d_e)
        object.__setattr__(self, "ppl_delta_pct", ppl_pct)
        object.__setattr__(self, "ece_delta_pct", ece_pct)
        object.__setattr__(self, "d0_drift_pct", d0_pct)
        object.__setattr__(self, "rho_rec", rho)
        object.__setattr__(self, "domains_improved", dom_imp)
        object.__setattr__(self, "domains_total", dom_total)
        object.__setattr__(self, "rollback_max_err", rb_err)
        object.__setattr__(self, "fallback_ready", fb_ready)
        object.__setattr__(self, "summary_present", sum_pres)
        object.__setattr__(self, "archive_present", arc_pres)
        object.__setattr__(self, "guard_ok", g_ok)
        object.__setattr__(self, "bit_budget_ok", b_ok)
        object.__setattr__(self, "source_lock_sha256", src_sha)
        object.__setattr__(self, "attestation_sha256", att_sha)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "attestation_object": self.attestation_object,
            "vault_id": self.vault_id,
            "lock_filename": self.lock_filename,
            "experiment_id": self.experiment_id,
            "model_id": self.model_id,
            "selected_winner": self.selected_winner,
            "domain_names": list(self.domain_names),
            "bits_per_param": self.bits_per_param,
            "compression_ratio": self.compression_ratio,
            "fp16_mb": self.fp16_mb,
            "quantized_mb": self.quantized_mb,
            "delta_e": self.delta_e,
            "ppl_delta_pct": self.ppl_delta_pct,
            "ece_delta_pct": self.ece_delta_pct,
            "d0_drift_pct": self.d0_drift_pct,
            "rho_rec": self.rho_rec,
            "domains_improved": self.domains_improved,
            "domains_total": self.domains_total,
            "rollback_max_err": self.rollback_max_err,
            "fallback_ready": self.fallback_ready,
            "summary_present": self.summary_present,
            "archive_present": self.archive_present,
            "guard_ok": self.guard_ok,
            "bit_budget_ok": self.bit_budget_ok,
            "verdict": self.verdict,
            "source_lock_sha256": self.source_lock_sha256,
            "cost_charter": self.cost_charter,
            "attestation_sha256": self.attestation_sha256,
        }


@dataclass(frozen=True)
class StepCertificate:
    """Immutable certificate attesting one Primal-Dual CBF & Lyapunov control step."""

    schema: str
    certificate_object: str
    experiment_id: str
    step_index: int
    u_proposed: Vector
    u_applied: Vector
    u_ref: Vector
    nu_before: float
    nu_after: float
    effective_bpp: float
    compression_ratio: float
    bit_budget_ok: bool
    h_before: Vector
    h_after: Vector
    cbf_margins: Vector
    cbf_projected: bool
    cbf_satisfied: bool
    guard_ok: bool
    verdict: str
    lyapunov_before: float
    lyapunov_after: float
    lyapunov_delta: float
    lyapunov_upper_bound: float
    lyapunov_decrease_certified: bool
    kkt_residual: float
    anse_energy_delta: float
    rollback_triggered: bool
    rollback_max_err: float
    telemetry_after: DomainTelemetry
    cost_charter: str
    receipt_sha256: str

    def __post_init__(self) -> None:
        if self.schema != CONTROLLER_SCHEMA:
            raise ValueError(f"schema must equal {CONTROLLER_SCHEMA!r}")
        if self.certificate_object != STEP_CERTIFICATE_OBJECT:
            raise ValueError(f"certificate_object must equal {STEP_CERTIFICATE_OBJECT!r}")
        _require_non_empty_str(self.experiment_id, "experiment_id")
        step = _require_int(self.step_index, "step_index", min_value=0)
        if not isinstance(self.telemetry_after, DomainTelemetry):
            raise TypeError("telemetry_after must be a DomainTelemetry instance")
        k = self.telemetry_after.num_domains

        u_prop = _to_vector(self.u_proposed, "u_proposed", expected_len=k)
        u_app = _to_vector(self.u_applied, "u_applied", expected_len=k)
        u_ref = _to_vector(self.u_ref, "u_ref", expected_len=k)
        h_bef = _to_vector(self.h_before, "h_before", expected_len=k)
        h_aft = _to_vector(self.h_after, "h_after", expected_len=k)
        margins = _to_vector(self.cbf_margins, "cbf_margins", expected_len=k)

        nu_b = _require_non_negative_float(self.nu_before, "nu_before")
        nu_a = _require_non_negative_float(self.nu_after, "nu_after")
        bpp = _require_positive_float(self.effective_bpp, "effective_bpp")
        ratio = _require_positive_float(self.compression_ratio, "compression_ratio")
        if ratio > 1.0:
            raise ValueError(f"compression_ratio must lie in (0, 1], got {ratio!r}")

        bit_ok = _require_bool(self.bit_budget_ok, "bit_budget_ok")
        cbf_proj = _require_bool(self.cbf_projected, "cbf_projected")
        cbf_sat = _require_bool(self.cbf_satisfied, "cbf_satisfied")
        g_ok = _require_bool(self.guard_ok, "guard_ok")
        if self.verdict not in ("PASS", "FAIL"):
            raise ValueError(f"verdict must be 'PASS' or 'FAIL', got {self.verdict!r}")

        v_bef = _require_non_negative_float(self.lyapunov_before, "lyapunov_before")
        v_aft = _require_non_negative_float(self.lyapunov_after, "lyapunov_after")
        v_del = _require_finite_float(self.lyapunov_delta, "lyapunov_delta")
        v_ub = _require_finite_float(self.lyapunov_upper_bound, "lyapunov_upper_bound")
        if v_ub > 0.0:
            raise ValueError(f"lyapunov_upper_bound must be <= 0.0, got {v_ub!r}")
        v_cert = _require_bool(self.lyapunov_decrease_certified, "lyapunov_decrease_certified")
        kkt_res = _require_non_negative_float(self.kkt_residual, "kkt_residual")
        anse_de = _require_finite_float(self.anse_energy_delta, "anse_energy_delta")
        rb_trig = _require_bool(self.rollback_triggered, "rollback_triggered")
        rb_err = _require_non_negative_float(self.rollback_max_err, "rollback_max_err")
        if self.cost_charter != CHARTER_COST_POLICY:
            raise ValueError(f"cost_charter must equal {CHARTER_COST_POLICY!r}")
        sha = _require_sha256_hex(self.receipt_sha256, "receipt_sha256")

        object.__setattr__(self, "step_index", step)
        object.__setattr__(self, "u_proposed", u_prop)
        object.__setattr__(self, "u_applied", u_app)
        object.__setattr__(self, "u_ref", u_ref)
        object.__setattr__(self, "nu_before", nu_b)
        object.__setattr__(self, "nu_after", nu_a)
        object.__setattr__(self, "effective_bpp", bpp)
        object.__setattr__(self, "compression_ratio", ratio)
        object.__setattr__(self, "bit_budget_ok", bit_ok)
        object.__setattr__(self, "h_before", h_bef)
        object.__setattr__(self, "h_after", h_aft)
        object.__setattr__(self, "cbf_margins", margins)
        object.__setattr__(self, "cbf_projected", cbf_proj)
        object.__setattr__(self, "cbf_satisfied", cbf_sat)
        object.__setattr__(self, "guard_ok", g_ok)
        object.__setattr__(self, "lyapunov_before", v_bef)
        object.__setattr__(self, "lyapunov_after", v_aft)
        object.__setattr__(self, "lyapunov_delta", v_del)
        object.__setattr__(self, "lyapunov_upper_bound", v_ub)
        object.__setattr__(self, "lyapunov_decrease_certified", v_cert)
        object.__setattr__(self, "kkt_residual", kkt_res)
        object.__setattr__(self, "anse_energy_delta", anse_de)
        object.__setattr__(self, "rollback_triggered", rb_trig)
        object.__setattr__(self, "rollback_max_err", rb_err)
        object.__setattr__(self, "receipt_sha256", sha)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "certificate_object": self.certificate_object,
            "experiment_id": self.experiment_id,
            "step_index": self.step_index,
            "u_proposed": list(self.u_proposed),
            "u_applied": list(self.u_applied),
            "u_ref": list(self.u_ref),
            "nu_before": self.nu_before,
            "nu_after": self.nu_after,
            "effective_bpp": self.effective_bpp,
            "compression_ratio": self.compression_ratio,
            "bit_budget_ok": self.bit_budget_ok,
            "h_before": list(self.h_before),
            "h_after": list(self.h_after),
            "cbf_margins": list(self.cbf_margins),
            "cbf_projected": self.cbf_projected,
            "cbf_satisfied": self.cbf_satisfied,
            "guard_ok": self.guard_ok,
            "verdict": self.verdict,
            "lyapunov_before": self.lyapunov_before,
            "lyapunov_after": self.lyapunov_after,
            "lyapunov_delta": self.lyapunov_delta,
            "lyapunov_upper_bound": self.lyapunov_upper_bound,
            "lyapunov_decrease_certified": self.lyapunov_decrease_certified,
            "kkt_residual": self.kkt_residual,
            "anse_energy_delta": self.anse_energy_delta,
            "rollback_triggered": self.rollback_triggered,
            "rollback_max_err": self.rollback_max_err,
            "telemetry_after": self.telemetry_after.to_dict(),
            "cost_charter": self.cost_charter,
            "receipt_sha256": self.receipt_sha256,
        }


# ---------------------------------------------------------------------------
# 3. Bit-Budget, Lyapunov, CBF & Safe-Cone Projection Mathematics
# ---------------------------------------------------------------------------


def compute_ofc_domain_bits(u_k: float, slope: float, quad: float) -> float:
    """Evaluate strictly increasing convex OFC residual overhead ``r_ofc(u_k)``."""
    u_val = _require_non_negative_float(u_k, "u_k")
    s_val = _require_positive_float(slope, "slope")
    q_val = _require_non_negative_float(quad, "quad")
    return s_val * u_val + q_val * u_val * u_val


def compute_effective_bit_width(u: Sequence[float], config: ControllerConfig) -> float:
    """Compute ``b(u) = b_nf4 + sum_k w_k * r_ofc(u_k)``."""
    u_vec = _to_vector(u, "u", expected_len=config.num_domains)
    if any(val < -1e-12 for val in u_vec):
        raise ValueError("u entries must be non-negative")
    overhead = math.fsum(
        w_k * compute_ofc_domain_bits(max(0.0, u_k), config.ofc_bit_slope, config.ofc_bit_quad)
        for w_k, u_k in zip(config.domain_weights, u_vec, strict=True)
    )
    return config.b_nf4 + overhead


def compute_compression_ratio(effective_bpp: float, fp16_bits: float = FP16_BIT_WIDTH) -> float:
    """Compute compression ratio ``effective_bpp / fp16_bits``."""
    bpp = _require_positive_float(effective_bpp, "effective_bpp")
    ref = _require_positive_float(fp16_bits, "fp16_bits")
    return bpp / ref


def compute_lyapunov_value(telemetry: DomainTelemetry, config: ControllerConfig) -> float:
    """Evaluate the composite energy-calibration-recovery Lyapunov function ``V(x_t)``."""
    if telemetry.num_domains != config.num_domains:
        raise ValueError(
            f"telemetry.num_domains ({telemetry.num_domains}) != config.num_domains ({config.num_domains})"
        )
    energy_term = 0.5 * _norm_sq(telemetry.energy_residuals)
    ece_excess = max(0.0, telemetry.delta_ece)
    ece_term = 0.5 * config.lambda_ece * ece_excess * ece_excess
    rec_deficit = max(0.0, config.rho_target - telemetry.rho_rec)
    rec_term = 0.5 * config.mu_rec * rec_deficit * rec_deficit
    return energy_term + ece_term + rec_term


def compute_cbf_values(domain_drifts: Sequence[float], tau_limits: Sequence[float]) -> Vector:
    """Compute discrete CBF barrier values ``h_k(x_t) = tau_k - Delta_k(x_t)``."""
    drifts = _to_vector(domain_drifts, "domain_drifts")
    taus = _to_vector(tau_limits, "tau_limits", expected_len=len(drifts))
    return tuple(t - d for t, d in zip(taus, drifts, strict=True))


def propagate_telemetry(
    telemetry: DomainTelemetry,
    u: Sequence[float],
    dynamics: DomainDynamicsModel,
) -> DomainTelemetry:
    """Propagate ``DomainTelemetry`` one discrete step under gain vector ``u``."""
    k = telemetry.num_domains
    if dynamics.num_domains != k:
        raise ValueError(f"dynamics.num_domains ({dynamics.num_domains}) != telemetry.num_domains ({k})")
    u_vec = _to_vector(u, "u", expected_len=k)
    assert dynamics.energy_disturbance is not None
    assert dynamics.drift_disturbance is not None

    bu = _matvec(dynamics.energy_gain_matrix, u_vec)
    gu = _matvec(dynamics.drift_sensitivity_matrix, u_vec)

    next_energies = tuple(
        e - b_val + dist
        for e, b_val, dist in zip(telemetry.energy_residuals, bu, dynamics.energy_disturbance, strict=True)
    )
    next_drifts = tuple(
        d + g_val + dist
        for d, g_val, dist in zip(telemetry.domain_drifts, gu, dynamics.drift_disturbance, strict=True)
    )
    next_ece = telemetry.delta_ece - _dot(dynamics.ece_sensitivity, u_vec) + dynamics.ece_disturbance

    if dynamics.initial_quant_gap is not None:
        mean_next_e = math.fsum(next_energies) / float(k)
        next_rho = 1.0 - (mean_next_e / dynamics.initial_quant_gap)
    else:
        s_rec = dynamics.effective_recovery_sensitivity()
        next_rho = telemetry.rho_rec + _dot(s_rec, u_vec)

    return DomainTelemetry(
        domain_names=telemetry.domain_names,
        energy_residuals=next_energies,
        domain_drifts=next_drifts,
        delta_ece=next_ece,
        rho_rec=next_rho,
        step_index=telemetry.step_index + 1,
    )


def _project_bit_budget_box_fast(u_vec: Vector, config: ControllerConfig) -> tuple[Vector, float, bool]:
    """Internal validated fast exact projection onto ``{u in [0, u_max]^K : b(u) <= b_max}``."""
    u_max = config.u_max
    weights = config.domain_weights
    slope = config.ofc_bit_slope
    quad = config.ofc_bit_quad
    b_nf4 = config.b_nf4
    b_max = config.b_max

    clipped = tuple(u_max if val > u_max else (0.0 if val < 0.0 else val) for val in u_vec)
    b_clip = b_nf4 + math.fsum(w * (slope * u_k + quad * u_k * u_k) for w, u_k in zip(weights, clipped, strict=True))
    if b_clip <= b_max + 1e-12:
        return clipped, 0.0, False

    def _primal_and_bits(lam: float) -> tuple[Vector, float]:
        out: list[float] = []
        acc = b_nf4
        for val, w_k in zip(u_vec, weights, strict=True):
            raw = (val - lam * w_k * slope) / (1.0 + 2.0 * lam * w_k * quad)
            u_k = u_max if raw > u_max else (0.0 if raw < 0.0 else raw)
            out.append(u_k)
            acc += w_k * (slope * u_k + quad * u_k * u_k)
        return tuple(out), acc

    lam_lo = 0.0
    lam_hi = 1.0
    u_hi, b_hi = _primal_and_bits(lam_hi)
    while b_hi > b_max:
        lam_hi *= 2.0
        u_hi, b_hi = _primal_and_bits(lam_hi)

    for _ in range(56):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        u_mid, b_mid = _primal_and_bits(lam_mid)
        if b_mid > b_max:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid
            u_hi = u_mid
            if b_max - b_mid <= 1e-13:
                break

    return u_hi, lam_hi, True


def project_bit_budget_box(u: Sequence[float], config: ControllerConfig) -> tuple[Vector, float, bool]:
    """Compute exact Euclidean projection onto ``{u in [0, u_max]^K : b(u) <= b_max}``.

    Returns ``(u_projected, lambda_bit, bit_projected)`` where ``lambda_bit >= 0`` is the
    exact KKT Lagrange multiplier on the convex bit-budget inequality.
    """
    u_vec = _to_vector(u, "u", expected_len=config.num_domains)
    return _project_bit_budget_box_fast(u_vec, config)


def _project_cbf_and_bit_safe_cone_fast(
    u_in: Vector,
    g_mat: Matrix,
    rhs: Vector,
    config: ControllerConfig,
    max_iters: int = 240,
    tol: float = 1e-11,
) -> tuple[Vector, bool, bool, bool, float]:
    """Internal fast Dykstra safe-cone projection over pre-validated inputs."""
    k = config.num_domains
    row_norms = tuple(_norm_sq(row) for row in g_mat)

    # Fast exact necessary infeasibility check over box [0, u_max]^K.
    for row, limit in zip(g_mat, rhs, strict=True):
        min_box_val = math.fsum(min(0.0, g_j * config.u_max) for g_j in row)
        if min_box_val > limit + DEFAULT_FEASIBILITY_TOL:
            return tuple(0.0 for _ in range(k)), True, False, False, 0.0

    cbf_initially_violated = any(
        _dot(row, u_in) > limit + DEFAULT_FEASIBILITY_TOL for row, limit in zip(g_mat, rhs, strict=True)
    )
    u_bb_init, lam_init, bit_initially_violated = _project_bit_budget_box_fast(u_in, config)
    if not cbf_initially_violated and all(
        _dot(row, u_bb_init) <= limit + DEFAULT_FEASIBILITY_TOL for row, limit in zip(g_mat, rhs, strict=True)
    ):
        return u_bb_init, False, bit_initially_violated, True, lam_init

    u_cur = u_in
    p_hs = [tuple(0.0 for _ in range(k)) for _ in range(k)]
    p_bb = tuple(0.0 for _ in range(k))
    lam_bit = 0.0
    bit_proj_active = bit_initially_violated

    for _ in range(max_iters):
        u_prev = u_cur
        for idx in range(k):
            row_norm_sq = row_norms[idx]
            if row_norm_sq <= 1e-18:
                continue
            y_vec = tuple(a + b for a, b in zip(u_cur, p_hs[idx], strict=True))
            row = g_mat[idx]
            excess = _dot(row, y_vec) - rhs[idx]
            if excess > 0.0:
                step = excess / row_norm_sq
                u_next = tuple(y_j - step * g_j for y_j, g_j in zip(y_vec, row, strict=True))
            else:
                u_next = y_vec
            p_hs[idx] = tuple(y_j - n_j for y_j, n_j in zip(y_vec, u_next, strict=True))
            u_cur = u_next

        y_bb = tuple(a + b for a, b in zip(u_cur, p_bb, strict=True))
        u_next_bb, lam_bit, bit_step = _project_bit_budget_box_fast(y_bb, config)
        bit_proj_active = bit_proj_active or bit_step
        p_bb = tuple(y_j - n_j for y_j, n_j in zip(y_bb, u_next_bb, strict=True))
        u_cur = u_next_bb

        max_diff = max(abs(a - b) for a, b in zip(u_cur, u_prev, strict=True))
        if max_diff <= tol:
            break

    cbf_ok = all(_dot(row, u_cur) <= limit + DEFAULT_FEASIBILITY_TOL for row, limit in zip(g_mat, rhs, strict=True))
    bit_ok = compute_effective_bit_width(u_cur, config) <= config.b_max + DEFAULT_FEASIBILITY_TOL
    box_ok = all(-DEFAULT_FEASIBILITY_TOL <= val <= config.u_max + DEFAULT_FEASIBILITY_TOL for val in u_cur)
    feasible = cbf_ok and bit_ok and box_ok
    if not feasible:
        return tuple(0.0 for _ in range(k)), True, bit_proj_active, False, lam_bit
    return u_cur, True, bit_proj_active, True, lam_bit


def project_cbf_and_bit_safe_cone(
    u_cand: Sequence[float],
    drift_matrix: Matrix,
    rhs_limits: Sequence[float],
    config: ControllerConfig,
    *,
    max_iters: int = 240,
    tol: float = 1e-11,
) -> tuple[Vector, bool, bool, bool, float]:
    """Project ``u_cand`` onto ``[0, u_max]^K cap {b(u) <= b_max} cap {G u <= rhs}``.

    Uses exact closed-form half-space projections coupled with exact bit-budget box
    projection via Dykstra's alternating projection algorithm. Returns
    ``(u_safe, cbf_projected, bit_projected, feasible, lambda_bit)``.
    """
    k = config.num_domains
    u_in = _to_vector(u_cand, "u_cand", expected_len=k)
    g_mat = _to_square_matrix(drift_matrix, "drift_matrix", expected_dim=k)
    rhs = _to_vector(rhs_limits, "rhs_limits", expected_len=k)
    _require_int(max_iters, "max_iters", min_value=1)
    _require_positive_float(tol, "tol")
    return _project_cbf_and_bit_safe_cone_fast(u_in, g_mat, rhs, config, max_iters=max_iters, tol=tol)


# ---------------------------------------------------------------------------
# 4. Primal-Dual Projected KKT & Lyapunov Gain Controller
# ---------------------------------------------------------------------------


class OFCBarrierLyapunovController:
    """Primal-dual CBF & bit-budget Lyapunov gain controller for NF4+OFC vaults."""

    def __init__(self, config: ControllerConfig | None = None, *, initial_nu: float = 0.0) -> None:
        self._config = config if config is not None else ControllerConfig()
        if not isinstance(self._config, ControllerConfig):
            raise TypeError("config must be a ControllerConfig instance")
        self._nu = _require_non_negative_float(initial_nu, "initial_nu")
        if self._nu > self._config.nu_max:
            raise ValueError(f"initial_nu ({self._nu}) cannot exceed config.nu_max ({self._config.nu_max})")
        self._step_count = 0
        self._history: list[StepCertificate] = []

    @property
    def config(self) -> ControllerConfig:
        return self._config

    @property
    def nu(self) -> float:
        return self._nu

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def history(self) -> tuple[StepCertificate, ...]:
        return tuple(self._history)

    def reset(self, *, initial_nu: float = 0.0) -> None:
        nu_val = _require_non_negative_float(initial_nu, "initial_nu")
        if nu_val > self._config.nu_max:
            raise ValueError(f"initial_nu ({nu_val}) cannot exceed config.nu_max ({self._config.nu_max})")
        self._nu = nu_val
        self._step_count = 0
        self._history.clear()

    def _lagrangian_gradient(
        self,
        u: Vector,
        telemetry: DomainTelemetry,
        dynamics: DomainDynamicsModel,
        nu_weight: float,
        s_rec: Vector,
    ) -> Vector:
        """Compute exact gradient ``grad_u [V(x_{t+1}(u)) + nu * (b(u) - b_max) + 0.5*rho_reg*||u - u_ref||^2]``."""
        cfg = self._config
        k = cfg.num_domains
        assert dynamics.energy_disturbance is not None

        bu = _matvec(dynamics.energy_gain_matrix, u)
        next_energies = tuple(
            e - b_val + dist
            for e, b_val, dist in zip(telemetry.energy_residuals, bu, dynamics.energy_disturbance, strict=True)
        )
        next_ece = telemetry.delta_ece - _dot(dynamics.ece_sensitivity, u) + dynamics.ece_disturbance
        if dynamics.initial_quant_gap is not None:
            next_rho = 1.0 - (math.fsum(next_energies) / (float(k) * dynamics.initial_quant_gap))
        else:
            next_rho = telemetry.rho_rec + _dot(s_rec, u)

        # Energy term: -B^T Delta E(x_{t+1})
        grad_e = _matvec_t(dynamics.energy_gain_matrix, tuple(-e for e in next_energies))

        # Calibration & recovery hinge gradients
        ece_pos = max(0.0, next_ece)
        rec_def = max(0.0, cfg.rho_target - next_rho)

        grad_out: list[float] = []
        for idx in range(k):
            g_ece = -cfg.lambda_ece * ece_pos * dynamics.ece_sensitivity[idx]
            g_rec = -cfg.mu_rec * rec_def * s_rec[idx]
            bit_deriv = cfg.domain_weights[idx] * (cfg.ofc_bit_slope + 2.0 * cfg.ofc_bit_quad * u[idx])
            reg_deriv = cfg.rho_reg * (u[idx] - cfg.u_ref[idx])
            grad_out.append(grad_e[idx] + g_ece + g_rec + nu_weight * bit_deriv + reg_deriv)
        return tuple(grad_out)

    def _lipschitz_step_size(self, dynamics: DomainDynamicsModel, nu_weight: float, s_rec: Vector) -> float:
        cfg = self._config
        lip = (
            _frobenius_norm_sq(dynamics.energy_gain_matrix)
            + cfg.lambda_ece * _norm_sq(dynamics.ece_sensitivity)
            + cfg.mu_rec * _norm_sq(s_rec)
            + 2.0 * nu_weight * cfg.ofc_bit_quad * max(cfg.domain_weights)
            + cfg.rho_reg
            + 1e-12
        )
        return cfg.eta_primal / lip

    def _build_certificate(self, fields: dict[str, Any]) -> StepCertificate:
        telemetry_after: DomainTelemetry = fields["telemetry_after"]
        hash_payload = dict(fields)
        hash_payload["telemetry_after"] = telemetry_after.to_dict()
        receipt_sha = compute_canonical_sha256(hash_payload)
        return StepCertificate(receipt_sha256=receipt_sha, **fields)

    def step(
        self,
        telemetry: DomainTelemetry,
        dynamics: DomainDynamicsModel,
        *,
        experiment_id: str,
    ) -> StepCertificate:
        """Execute one certified Primal-Dual CBF & Bit-Budget Lyapunov control step."""
        cfg = self._config
        _require_non_empty_str(experiment_id, "experiment_id")
        if not isinstance(telemetry, DomainTelemetry):
            raise TypeError("telemetry must be a DomainTelemetry instance")
        if not isinstance(dynamics, DomainDynamicsModel):
            raise TypeError("dynamics must be a DomainDynamicsModel instance")
        if telemetry.num_domains != cfg.num_domains or telemetry.domain_names != cfg.domain_names:
            raise ValueError("telemetry domain schema must match controller config")
        if dynamics.num_domains != cfg.num_domains:
            raise ValueError("dynamics dimension must match controller config")

        k = cfg.num_domains
        nu_before = self._nu
        h_before = compute_cbf_values(telemetry.domain_drifts, cfg.tau_limits)
        v_before = compute_lyapunov_value(telemetry, cfg)

        # Required discrete-time ECBF bounds: h_0 >= max(0, (1-gamma)*h_0(x_t)) for strict D0 <= 0.
        h_req = tuple(
            max(0.0, (1.0 - cfg.gamma_cbf) * h_before[idx]) if idx == 0 else (1.0 - cfg.gamma_cbf) * h_before[idx]
            for idx in range(k)
        )
        assert dynamics.drift_disturbance is not None
        rhs_limits = tuple(
            cfg.tau_limits[idx] - (telemetry.domain_drifts[idx] + dynamics.drift_disturbance[idx]) - h_req[idx]
            for idx in range(k)
        )

        # Stage 1: Primal FISTA projected KKT solve on [0, u_max]^K at current dual price nu_before.
        s_rec = dynamics.effective_recovery_sensitivity()
        eta_primal_eff = self._lipschitz_step_size(dynamics, nu_before, s_rec)
        u_prop = cfg.u_ref
        y_prop = u_prop
        t_fista = 1.0
        for _ in range(cfg.max_kkt_iters):
            grad = self._lagrangian_gradient(y_prop, telemetry, dynamics, nu_before, s_rec)
            u_next = tuple(
                cfg.u_max if (y_j - eta_primal_eff * g_j) > cfg.u_max else max(0.0, y_j - eta_primal_eff * g_j)
                for y_j, g_j in zip(y_prop, grad, strict=True)
            )
            diff = tuple(a - b for a, b in zip(u_next, u_prop, strict=True))
            if _norm2(diff) <= cfg.kkt_tol:
                u_prop = u_next
                break
            # Adaptive gradient restart when momentum opposes descent direction
            if _dot(tuple(y_j - n_j for y_j, n_j in zip(y_prop, u_next, strict=True)), diff) > 0.0:
                t_fista = 1.0
                y_prop = u_next
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
                beta = (t_fista - 1.0) / t_next
                y_prop = tuple(n_j + beta * d_j for n_j, d_j in zip(u_next, diff, strict=True))
                t_fista = t_next
            u_prop = u_next

        # Stage 2: Dual bit-budget update nu_{t+1} = max(0, nu_t + eta_dual * (b(u_t) - b_max)).
        b_proposed = compute_effective_bit_width(u_prop, cfg)
        nu_candidate = min(cfg.nu_max, max(0.0, nu_before + cfg.eta_dual * (b_proposed - cfg.b_max)))

        # Stage 3: Joint CBF half-space & bit-budget safe-cone projection.
        u_safe, cbf_proj, bit_proj, feasible, _ = _project_cbf_and_bit_safe_cone_fast(
            u_prop, dynamics.drift_sensitivity_matrix, rhs_limits, cfg
        )

        if not feasible:
            zero_u = tuple(0.0 for _ in range(k))
            rb_bpp = compute_effective_bit_width(zero_u, cfg)
            rb_margins = tuple(hb - (1.0 - cfg.gamma_cbf) * hb for hb in h_before)
            cert = self._build_certificate(
                {
                    "schema": CONTROLLER_SCHEMA,
                    "certificate_object": STEP_CERTIFICATE_OBJECT,
                    "experiment_id": experiment_id,
                    "step_index": telemetry.step_index,
                    "u_proposed": u_prop,
                    "u_applied": zero_u,
                    "u_ref": cfg.u_ref,
                    "nu_before": nu_before,
                    "nu_after": nu_before,
                    "effective_bpp": rb_bpp,
                    "compression_ratio": compute_compression_ratio(rb_bpp, cfg.fp16_bits),
                    "bit_budget_ok": True,
                    "h_before": h_before,
                    "h_after": h_before,
                    "cbf_margins": rb_margins,
                    "cbf_projected": True,
                    "cbf_satisfied": False,
                    "guard_ok": False,
                    "verdict": "FAIL",
                    "lyapunov_before": v_before,
                    "lyapunov_after": v_before,
                    "lyapunov_delta": 0.0,
                    "lyapunov_upper_bound": -cfg.alpha_lyapunov * _norm_sq(
                        tuple(a - b for a, b in zip(zero_u, cfg.u_ref, strict=True))
                    ),
                    "lyapunov_decrease_certified": False,
                    "kkt_residual": 0.0,
                    "anse_energy_delta": ANSE_MAXIMUM_PAIN,
                    "rollback_triggered": True,
                    "rollback_max_err": 0.0,
                    "telemetry_after": telemetry,
                    "cost_charter": CHARTER_COST_POLICY,
                }
            )
            self._history.append(cert)
            return cert

        # Stage 4: FISTA polish inside safe cone so KKT stationarity holds on active constraints.
        polish_nu = 0.0 if bit_proj else nu_before
        eta_polish = self._lipschitz_step_size(dynamics, polish_nu, s_rec)
        u_app = u_safe
        if cbf_proj or bit_proj:
            y_app = u_app
            t_pol = 1.0
            for _ in range(cfg.max_kkt_iters):
                grad_p = self._lagrangian_gradient(y_app, telemetry, dynamics, polish_nu, s_rec)
                cand = tuple(y_j - eta_polish * g_j for y_j, g_j in zip(y_app, grad_p, strict=True))
                u_next_p, _, _, ok_p, _ = _project_cbf_and_bit_safe_cone_fast(
                    cand, dynamics.drift_sensitivity_matrix, rhs_limits, cfg
                )
                if not ok_p:
                    break
                diff_p = tuple(a - b for a, b in zip(u_next_p, u_app, strict=True))
                if _norm2(diff_p) <= cfg.kkt_tol:
                    u_app = u_next_p
                    break
                if _dot(tuple(y_j - n_j for y_j, n_j in zip(y_app, u_next_p, strict=True)), diff_p) > 0.0:
                    t_pol = 1.0
                    y_app = u_next_p
                else:
                    t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_pol * t_pol))
                    beta = (t_pol - 1.0) / t_next
                    y_app = tuple(n_j + beta * d_j for n_j, d_j in zip(u_next_p, diff_p, strict=True))
                    t_pol = t_next
                u_app = u_next_p

        # Projected KKT residual on the safe cone.
        grad_final = self._lagrangian_gradient(u_app, telemetry, dynamics, polish_nu, s_rec)
        kkt_probe = tuple(u_j - eta_polish * g_j for u_j, g_j in zip(u_app, grad_final, strict=True))
        u_kkt_proj, _, _, _, _ = _project_cbf_and_bit_safe_cone_fast(
            kkt_probe, dynamics.drift_sensitivity_matrix, rhs_limits, cfg
        )
        kkt_residual = _norm2(tuple(a - b for a, b in zip(u_app, u_kkt_proj, strict=True)))

        # Stage 5: Evaluate post-step telemetry, CBF margins, bit-budget & Lyapunov certificate.
        telemetry_after = propagate_telemetry(telemetry, u_app, dynamics)
        h_after = compute_cbf_values(telemetry_after.domain_drifts, cfg.tau_limits)
        cbf_margins = tuple(
            ha - (1.0 - cfg.gamma_cbf) * hb for ha, hb in zip(h_after, h_before, strict=True)
        )
        cbf_satisfied = all(m >= -DEFAULT_FEASIBILITY_TOL for m in cbf_margins) and (
            h_after[0] >= -DEFAULT_FEASIBILITY_TOL
        )

        eff_bpp = compute_effective_bit_width(u_app, cfg)
        comp_ratio = compute_compression_ratio(eff_bpp, cfg.fp16_bits)
        bit_budget_ok = (eff_bpp <= cfg.b_max + DEFAULT_FEASIBILITY_TOL) and (
            comp_ratio <= cfg.max_compression_ratio + DEFAULT_FEASIBILITY_TOL
        )

        v_after = compute_lyapunov_value(telemetry_after, cfg)
        v_delta = v_after - v_before
        u_ref_diff_sq = _norm_sq(tuple(a - b for a, b in zip(u_app, cfg.u_ref, strict=True)))
        v_upper = -cfg.alpha_lyapunov * u_ref_diff_sq
        lyapunov_ok = (v_delta <= v_upper + DEFAULT_LYAPUNOV_TOL) and (v_delta <= DEFAULT_LYAPUNOV_TOL)

        guard_ok = cbf_satisfied and bit_budget_ok and lyapunov_ok

        if not guard_ok:
            zero_u = tuple(0.0 for _ in range(k))
            rb_bpp = compute_effective_bit_width(zero_u, cfg)
            cert = self._build_certificate(
                {
                    "schema": CONTROLLER_SCHEMA,
                    "certificate_object": STEP_CERTIFICATE_OBJECT,
                    "experiment_id": experiment_id,
                    "step_index": telemetry.step_index,
                    "u_proposed": u_prop,
                    "u_applied": zero_u,
                    "u_ref": cfg.u_ref,
                    "nu_before": nu_before,
                    "nu_after": nu_before,
                    "effective_bpp": rb_bpp,
                    "compression_ratio": compute_compression_ratio(rb_bpp, cfg.fp16_bits),
                    "bit_budget_ok": bit_budget_ok,
                    "h_before": h_before,
                    "h_after": h_before,
                    "cbf_margins": cbf_margins,
                    "cbf_projected": cbf_proj,
                    "cbf_satisfied": cbf_satisfied,
                    "guard_ok": False,
                    "verdict": "FAIL",
                    "lyapunov_before": v_before,
                    "lyapunov_after": v_before,
                    "lyapunov_delta": 0.0,
                    "lyapunov_upper_bound": v_upper,
                    "lyapunov_decrease_certified": lyapunov_ok,
                    "kkt_residual": kkt_residual,
                    "anse_energy_delta": ANSE_MAXIMUM_PAIN,
                    "rollback_triggered": True,
                    "rollback_max_err": 0.0,
                    "telemetry_after": telemetry,
                    "cost_charter": CHARTER_COST_POLICY,
                }
            )
            self._history.append(cert)
            return cert

        # Commit certified step and advance dual state.
        self._nu = nu_candidate
        self._step_count += 1
        anse_de = telemetry_after.mean_energy_residual - telemetry.mean_energy_residual
        cert = self._build_certificate(
            {
                "schema": CONTROLLER_SCHEMA,
                "certificate_object": STEP_CERTIFICATE_OBJECT,
                "experiment_id": experiment_id,
                "step_index": telemetry.step_index,
                "u_proposed": u_prop,
                "u_applied": u_app,
                "u_ref": cfg.u_ref,
                "nu_before": nu_before,
                "nu_after": nu_candidate,
                "effective_bpp": eff_bpp,
                "compression_ratio": comp_ratio,
                "bit_budget_ok": bit_budget_ok,
                "h_before": h_before,
                "h_after": h_after,
                "cbf_margins": cbf_margins,
                "cbf_projected": cbf_proj,
                "cbf_satisfied": cbf_satisfied,
                "guard_ok": True,
                "verdict": "PASS",
                "lyapunov_before": v_before,
                "lyapunov_after": v_after,
                "lyapunov_delta": v_delta,
                "lyapunov_upper_bound": v_upper,
                "lyapunov_decrease_certified": True,
                "kkt_residual": kkt_residual,
                "anse_energy_delta": anse_de,
                "rollback_triggered": False,
                "rollback_max_err": 0.0,
                "telemetry_after": telemetry_after,
                "cost_charter": CHARTER_COST_POLICY,
            }
        )
        self._history.append(cert)
        return cert

    def run_horizon(
        self,
        initial_telemetry: DomainTelemetry,
        dynamics: DomainDynamicsModel,
        *,
        horizon: int,
        experiment_id: str,
    ) -> tuple[StepCertificate, ...]:
        """Run ``horizon`` closed-loop steps, stopping early if fail-closed rejection occurs."""
        steps = _require_int(horizon, "horizon", min_value=1)
        certs: list[StepCertificate] = []
        current = initial_telemetry
        for _ in range(steps):
            cert = self.step(current, dynamics, experiment_id=experiment_id)
            certs.append(cert)
            if not cert.guard_ok:
                break
            current = cert.telemetry_after
        return tuple(certs)


def verify_step_certificate(certificate: StepCertificate | Mapping[str, Any]) -> bool:
    """Verify SHA-256 digest and internal consistency of a :class:`StepCertificate`."""
    if isinstance(certificate, StepCertificate):
        data = certificate.to_dict()
    elif isinstance(certificate, Mapping):
        data = dict(certificate)
    else:
        raise TypeError("certificate must be a StepCertificate or Mapping")

    sha = data.get("receipt_sha256")
    if not isinstance(sha, str) or _SHA256_HEX_RE.match(sha) is None:
        return False
    if compute_canonical_sha256(data) != sha:
        return False
    if data.get("schema") != CONTROLLER_SCHEMA or data.get("certificate_object") != STEP_CERTIFICATE_OBJECT:
        return False
    if data.get("cost_charter") != CHARTER_COST_POLICY:
        return False

    guard_ok = data.get("guard_ok")
    verdict = data.get("verdict")
    if not isinstance(guard_ok, bool) or verdict != ("PASS" if guard_ok else "FAIL"):
        return False

    if guard_ok:
        if not (
            data.get("bit_budget_ok") is True
            and data.get("cbf_satisfied") is True
            and data.get("lyapunov_decrease_certified") is True
            and data.get("rollback_triggered") is False
            and data.get("rollback_max_err") == 0.0
        ):
            return False
        if float(data["lyapunov_delta"]) > float(data["lyapunov_upper_bound"]) + DEFAULT_LYAPUNOV_TOL:
            return False
    else:
        if data.get("rollback_triggered") is not True or data.get("anse_energy_delta") != ANSE_MAXIMUM_PAIN:
            return False
    return True


# ---------------------------------------------------------------------------
# 5. Deterministic Lock-Only Vault Attestation (Summary-less & Archive-less)
# ---------------------------------------------------------------------------


def _load_lock_payload(
    lock_source: Path | str | Mapping[str, Any],
    *,
    summary_path: Path | str | None = None,
    archive_dir: Path | str | None = None,
) -> tuple[dict[str, Any], str, bool, bool]:
    """Load lock payload read-only without mutating or requiring summary/archive files."""
    summary_present = False
    archive_present = False

    if isinstance(lock_source, Mapping):
        payload = dict(lock_source)
        lock_filename = str(payload.get("lock_filename") or PILOT18_LOCK_FILENAME)
        if summary_path is not None:
            summary_present = Path(summary_path).is_file()
        if archive_dir is not None:
            arc = Path(archive_dir)
            archive_present = arc.is_dir() and any(arc.iterdir())
        return payload, lock_filename, summary_present, archive_present

    if not isinstance(lock_source, (Path, str)):
        raise TypeError("lock_source must be a Path, str, or Mapping")

    path = Path(lock_source)
    if not path.exists():
        raise FileNotFoundError(f"Vault lock source does not exist: {path}")

    if path.is_dir():
        locks = sorted(path.glob("*.lock.json"))
        if len(locks) != 1:
            raise ValueError(f"Expected exactly 1 *.lock.json file in {path}, found {len(locks)}")
        lock_file = locks[0]
        base_dir = path
    else:
        lock_file = path
        base_dir = path.parent

    raw = json.loads(lock_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Vault lock JSON root must be an object")

    if summary_path is not None:
        summary_present = Path(summary_path).is_file()
    else:
        summary_present = any(base_dir.glob("*summary*.json"))

    if archive_dir is not None:
        arc = Path(archive_dir)
        archive_present = arc.is_dir() and any(arc.iterdir())
    else:
        arc = base_dir / "archive"
        archive_present = arc.is_dir() and any(arc.iterdir())

    return raw, lock_file.name, summary_present, archive_present


def _require_metrics_block(block: Any, name: str) -> tuple[float, float, dict[str, float]]:
    if not isinstance(block, Mapping):
        raise ValueError(f"{name} must be a mapping")
    macro_nll = _require_finite_float(block.get("macro_nll"), f"{name}.macro_nll")
    ece = _require_non_negative_float(block.get("ece"), f"{name}.ece")
    per_dom = block.get("per_domain")
    if not isinstance(per_dom, Mapping) or len(per_dom) == 0:
        raise ValueError(f"{name}.per_domain must be a non-empty mapping")
    cleaned = {
        _require_non_empty_str(dom, f"{name}.per_domain key"): _require_finite_float(val, f"{name}.per_domain[{dom}]")
        for dom, val in per_dom.items()
    }
    return macro_nll, ece, cleaned


def build_telemetry_from_lock_payload(
    payload: Mapping[str, Any],
    *,
    stage: str = "selected_winner",
    step_index: int = 0,
) -> DomainTelemetry:
    """Convert a locked vault payload into a validated :class:`DomainTelemetry` snapshot."""
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    if stage not in ("naive_nf4_baseline", "selected_winner"):
        raise ValueError("stage must be 'naive_nf4_baseline' or 'selected_winner'")

    vv = payload.get("virgin_vault_single_shot")
    if not isinstance(vv, Mapping):
        raise ValueError("payload missing 'virgin_vault_single_shot' mapping")

    fp32_nll, _, fp32_dom = _require_metrics_block(vv.get("fp32_reference"), "fp32_reference")
    base_nll, base_ece, base_dom = _require_metrics_block(vv.get("naive_nf4_baseline"), "naive_nf4_baseline")
    win_nll, win_ece, win_dom = _require_metrics_block(vv.get("selected_winner"), "selected_winner")

    prereg = payload.get("preregistration")
    if isinstance(prereg, Mapping) and isinstance(prereg.get("domains"), Sequence):
        domains = _require_domain_names(prereg["domains"], "preregistration.domains")
    else:
        domains = _require_domain_names(tuple(fp32_dom.keys()), "fp32_reference.per_domain")

    if set(fp32_dom.keys()) != set(domains) or set(base_dom.keys()) != set(domains) or set(win_dom.keys()) != set(domains):
        raise ValueError("per_domain keys must match across fp32_reference, naive_nf4_baseline, and selected_winner")

    gap = base_nll - fp32_nll
    if stage == "naive_nf4_baseline":
        energies = tuple(base_dom[d] - fp32_dom[d] for d in domains)
        drifts = tuple(0.0 for _ in domains)
        delta_ece = 0.0
        rho_rec = 0.0
    else:
        energies = tuple(win_dom[d] - fp32_dom[d] for d in domains)
        drifts = tuple((win_dom[d] - base_dom[d]) / base_dom[d] for d in domains)
        delta_ece = (win_ece - base_ece) / base_ece if base_ece > 0.0 else 0.0
        rho_rec = ((base_nll - win_nll) / gap) if gap > 0.0 else 0.0

    return DomainTelemetry(
        domain_names=domains,
        energy_residuals=energies,
        domain_drifts=drifts,
        delta_ece=delta_ece,
        rho_rec=rho_rec,
        step_index=step_index,
    )


def attest_lock_only_vault(
    lock_source: Path | str | Mapping[str, Any],
    *,
    config: ControllerConfig | None = None,
    summary_path: Path | str | None = None,
    archive_dir: Path | str | None = None,
) -> VaultLockState:
    """Deterministically attest a lock-only vault payload without summary or archive files.

    Validates payload SHA-256 integrity (when ``receipt_sha256`` is embedded), bit-budget
    and FP16 compression-ratio invariants, D0 non-regression, domain improvement parity,
    and exact bitwise rollback fallback readiness.
    """
    cfg = config if config is not None else ControllerConfig()
    if not isinstance(cfg, ControllerConfig):
        raise TypeError("config must be a ControllerConfig instance")

    payload, lock_filename, summary_present, archive_present = _load_lock_payload(
        lock_source, summary_path=summary_path, archive_dir=archive_dir
    )

    computed_source_sha = compute_canonical_sha256(payload)
    embedded_sha = payload.get("receipt_sha256")
    if embedded_sha is not None:
        _require_sha256_hex(embedded_sha, "receipt_sha256")
        if embedded_sha != computed_source_sha:
            raise ValueError("Vault lock payload receipt_sha256 integrity check failed")

    prereg = payload.get("preregistration")
    if not isinstance(prereg, Mapping):
        raise ValueError("Vault lock payload missing 'preregistration' mapping")
    experiment_id = _require_non_empty_str(prereg.get("experiment_id"), "preregistration.experiment_id")
    model_id = _require_non_empty_str(prereg.get("model_id"), "preregistration.model_id")
    domains = _require_domain_names(prereg.get("domains"), "preregistration.domains")
    selected_winner = _require_non_empty_str(payload.get("selected_winner"), "selected_winner")

    storage_reports = payload.get("storage_reports")
    if not isinstance(storage_reports, Mapping) or selected_winner not in storage_reports:
        raise ValueError(f"storage_reports missing selected_winner {selected_winner!r}")
    storage = storage_reports[selected_winner]
    if not isinstance(storage, Mapping):
        raise ValueError("storage_reports[selected_winner] must be a mapping")

    bits_per_param = _require_positive_float(storage.get("bits_per_param"), "bits_per_param")
    fp16_mb = _require_positive_float(storage.get("fp16_mb"), "fp16_mb")
    quantized_mb = _require_positive_float(storage.get("quantized_mb"), "quantized_mb")
    compression_ratio = compute_compression_ratio(bits_per_param, cfg.fp16_bits)
    mb_ratio = quantized_mb / fp16_mb
    if not math.isclose(mb_ratio, compression_ratio, abs_tol=1e-3):
        raise ValueError(
            f"quantized_mb / fp16_mb ({mb_ratio:.6f}) inconsistent with bpp / 16 ({compression_ratio:.6f})"
        )
    if "storage_ratio_vs_fp16" in storage:
        reported_ratio = _require_positive_float(storage["storage_ratio_vs_fp16"], "storage_ratio_vs_fp16")
        if not math.isclose(reported_ratio, compression_ratio, abs_tol=1e-3):
            raise ValueError(
                f"storage_ratio_vs_fp16 ({reported_ratio:.6f}) inconsistent with bpp / 16 ({compression_ratio:.6f})"
            )

    vv = payload.get("virgin_vault_single_shot")
    if not isinstance(vv, Mapping):
        raise ValueError("Vault lock payload missing 'virgin_vault_single_shot' mapping")
    rollback_max_err = _require_non_negative_float(
        vv.get("exact_bitwise_rollback_max_err"), "exact_bitwise_rollback_max_err"
    )
    fp32_nll, _, fp32_dom = _require_metrics_block(vv.get("fp32_reference"), "fp32_reference")
    base_nll, base_ece, base_dom = _require_metrics_block(vv.get("naive_nf4_baseline"), "naive_nf4_baseline")
    win_nll, win_ece, win_dom = _require_metrics_block(vv.get("selected_winner"), "selected_winner")

    if set(fp32_dom.keys()) != set(domains) or set(base_dom.keys()) != set(domains) or set(win_dom.keys()) != set(domains):
        raise ValueError("per_domain keys must match preregistration.domains")

    delta_e = win_nll - base_nll
    ppl_delta_pct = 100.0 * math.expm1(delta_e)
    ece_delta_pct = (100.0 * (win_ece - base_ece) / base_ece) if base_ece > 0.0 else 0.0
    d0_name = domains[0]
    d0_drift_pct = 100.0 * (win_dom[d0_name] - base_dom[d0_name]) / base_dom[d0_name]
    quant_gap = base_nll - fp32_nll
    rho_rec = ((base_nll - win_nll) / quant_gap) if quant_gap > 0.0 else 0.0
    domains_improved = sum(1 for d in domains if win_dom[d] < base_dom[d])
    domains_total = len(domains)

    bit_budget_ok = (bits_per_param <= cfg.b_max + DEFAULT_FEASIBILITY_TOL) and (
        compression_ratio <= cfg.max_compression_ratio + DEFAULT_FEASIBILITY_TOL
    )
    fallback_ready = rollback_max_err == 0.0
    d0_safe = d0_drift_pct <= cfg.tau_limits[0] * 100.0 + DEFAULT_FEASIBILITY_TOL
    guard_ok = d0_safe and (delta_e < 0.0) and (domains_improved == domains_total) and bit_budget_ok and fallback_ready
    verdict = "PASS" if guard_ok else "FAIL"
    vault_id = f"{experiment_id}:{computed_source_sha[:8]}"

    fields: dict[str, Any] = {
        "schema": CONTROLLER_SCHEMA,
        "attestation_object": VAULT_ATTESTATION_OBJECT,
        "vault_id": vault_id,
        "lock_filename": lock_filename,
        "experiment_id": experiment_id,
        "model_id": model_id,
        "selected_winner": selected_winner,
        "domain_names": domains,
        "bits_per_param": bits_per_param,
        "compression_ratio": compression_ratio,
        "fp16_mb": fp16_mb,
        "quantized_mb": quantized_mb,
        "delta_e": delta_e,
        "ppl_delta_pct": ppl_delta_pct,
        "ece_delta_pct": ece_delta_pct,
        "d0_drift_pct": d0_drift_pct,
        "rho_rec": rho_rec,
        "domains_improved": domains_improved,
        "domains_total": domains_total,
        "rollback_max_err": rollback_max_err,
        "fallback_ready": fallback_ready,
        "summary_present": summary_present,
        "archive_present": archive_present,
        "guard_ok": guard_ok,
        "bit_budget_ok": bit_budget_ok,
        "verdict": verdict,
        "source_lock_sha256": computed_source_sha,
        "cost_charter": CHARTER_COST_POLICY,
    }
    hash_payload = dict(fields)
    hash_payload["domain_names"] = list(domains)
    attestation_sha = compute_canonical_sha256(hash_payload)
    return VaultLockState(attestation_sha256=attestation_sha, **fields)


def verify_vault_lock_state(state: VaultLockState | Mapping[str, Any]) -> bool:
    """Verify SHA-256 integrity and internal invariant consistency of a :class:`VaultLockState`."""
    if isinstance(state, VaultLockState):
        data = state.to_dict()
    elif isinstance(state, Mapping):
        data = dict(state)
    else:
        raise TypeError("state must be a VaultLockState or Mapping")

    sha = data.get("attestation_sha256")
    if not isinstance(sha, str) or _SHA256_HEX_RE.match(sha) is None:
        return False
    if compute_canonical_sha256(data) != sha:
        return False
    if data.get("schema") != CONTROLLER_SCHEMA or data.get("attestation_object") != VAULT_ATTESTATION_OBJECT:
        return False
    if data.get("cost_charter") != CHARTER_COST_POLICY:
        return False

    guard_ok = data.get("guard_ok")
    verdict = data.get("verdict")
    if not isinstance(guard_ok, bool) or verdict != ("PASS" if guard_ok else "FAIL"):
        return False
    if data.get("fallback_ready") != (data.get("rollback_max_err") == 0.0):
        return False
    if guard_ok:
        if not (
            data.get("bit_budget_ok") is True
            and data.get("fallback_ready") is True
            and float(data["delta_e"]) < 0.0
            and float(data["d0_drift_pct"]) <= DEFAULT_FEASIBILITY_TOL
            and int(data["domains_improved"]) == int(data["domains_total"])
        ):
            return False
    return True
