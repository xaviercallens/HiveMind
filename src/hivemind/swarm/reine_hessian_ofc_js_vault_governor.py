# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""NEURAL-CTRL-DYN-62: Reine-Cortex Hessian-Preconditioned OFC Jensen-Shannon
Trust-Region Governor and Vault Lock Summary Reconciler (PILOT14 & PILOT18).

Cleanroom Python 3.11+ stdlib + NumPy module operating strictly on CPU with zero GPU,
zero external network calls, zero subprocess calls, and full compliance with the
Project HiveMind ``0.00 EUR / 0.00 USD`` non-monetary compute-reciprocity charter.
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
GOVERNOR_SCHEMA: str = "hivemind.reine_hessian_ofc_js_vault_governor/1"
VAULT_SUMMARY_OBJECT: str = "reine_hessian_ofc_js_vault_summary"
GOVERNOR_DECISION_OBJECT: str = "reine_hessian_ofc_js_governor_decision"

ANSE_MAXIMUM_PAIN: float = 1e6
MAX_JS_DIVERGENCE: float = math.log(2.0)
DEFAULT_JS_EPS: float = 1e-12
SIMPLEX_SUM_TOL: float = 1e-6

PILOT18_CANONICAL_DOMAINS: tuple[str, ...] = (
    "D0_general_prose",
    "D1_python_systems_code",
    "D2_formal_math_lean4",
    "D3_computational_physics",
)
PILOT18_WINNER_ARM: str = "ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"
PILOT18_LOCK_FILENAME: str = "pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json"

STATUS_VAULT_RECONCILED: str = "VAULT_RECONCILED"
STATUS_UNPOPULATED_TARGET: str = "UNPOPULATED_TARGET"
STATUS_REJECTED_MALFORMED: str = "REJECTED_MALFORMED"

_VALID_RECEIPT_STATUSES: frozenset[str] = frozenset(
    {STATUS_VAULT_RECONCILED, STATUS_UNPOPULATED_TARGET, STATUS_REJECTED_MALFORMED}
)
_VALID_RECEIPT_VERDICTS: frozenset[str] = frozenset({"PASS", "FAIL", STATUS_UNPOPULATED_TARGET, "REJECTED"})
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdef")


# ---------------------------------------------------------------------------
# Strict Validation & Canonical Sorted-JSON SHA-256 Provenance Helpers
# ---------------------------------------------------------------------------


def _is_finite_real(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(value))


def _require_finite_float(value: Any, name: str) -> float:
    if not _is_finite_real(value):
        raise ValueError(f"{name} must be a finite real number")
    out = float(value)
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


def _validate_probability_simplex(
    probs: Sequence[float] | np.ndarray,
    name: str,
    *,
    tol: float = SIMPLEX_SUM_TOL,
) -> np.ndarray:
    """Validate a 1D non-empty finite non-negative probability vector summing to 1 within ``tol``."""
    if isinstance(probs, (str, bytes)):
        raise ValueError(f"{name} must be a 1D sequence of finite non-negative probabilities")
    try:
        arr = np.asarray(probs, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to a 1D float64 array") from exc
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D probability simplex vector")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite entries")
    if bool(np.any(arr < 0.0)):
        raise ValueError(f"{name} must contain only non-negative probabilities")
    total = float(np.sum(arr))
    if not math.isfinite(total) or abs(total - 1.0) > tol:
        raise ValueError(f"{name} probabilities must sum to 1.0 within {tol} (got {total})")
    return arr / total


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
        return 0.0 if fval == 0.0 else fval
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


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize ``payload`` into deterministic sorted-key canonical JSON UTF-8 bytes."""
    normalized = _canonicalize_value(payload)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def compute_canonical_sha256(
    payload: Mapping[str, Any],
    *,
    exclude_keys: tuple[str, ...] = (),
) -> str:
    """Compute canonical sorted-JSON SHA-256 hex digest excluding ``exclude_keys``."""
    filtered = {k: v for k, v in payload.items() if k not in exclude_keys}
    return hashlib.sha256(canonical_json_bytes(filtered)).hexdigest()


def _coerce_cost_vector(cost: float | Sequence[float] | np.ndarray, dim: int, name: str) -> np.ndarray:
    """Coerce a positive scalar or length-``dim`` vector into a strict positive float64 vector."""
    if _is_finite_real(cost):
        val = _require_positive_float(cost, name)
        return np.full(dim, val, dtype=np.float64)
    if isinstance(cost, (str, bytes, bool, np.bool_)):
        raise ValueError(f"{name} must be a positive finite scalar or length-{dim} vector")
    try:
        arr = np.asarray(cost, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite scalar or length-{dim} vector") from exc
    if arr.ndim != 1 or arr.size != dim:
        raise ValueError(f"{name} must have shape ({dim},)")
    if not bool(np.all(np.isfinite(arr))) or bool(np.any(arr <= 0.0)):
        raise ValueError(f"{name} entries must be finite and strictly positive (> 0)")
    return arr


# ---------------------------------------------------------------------------
# Immutable Validated Schemas with Canonical SHA-256 Provenance Digests
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HessianOFCJSConfig:
    """Validated configuration for the Reine-Cortex Hessian-Preconditioned OFC JS Governor."""

    num_domains: int = 4
    lambda_reg: float = 1e-3
    js_budget: float = 0.05
    horizon: int = 1
    max_d0_drift_pct: float = 1.0
    margin_nll: float = 0.0
    max_ece_delta: float = 0.0
    d0_domain_index: int = 0
    domain_weights: tuple[float, ...] | None = None
    simplex_tol: float = SIMPLEX_SUM_TOL
    barrier_rho: float = 10.0
    dual_step_size: float = 1.0
    charter_cost_policy: str = CHARTER_COST_POLICY

    def __post_init__(self) -> None:
        dim = _require_positive_int(self.num_domains, "num_domains")
        _require_positive_float(self.lambda_reg, "lambda_reg")
        _require_positive_float(self.js_budget, "js_budget")
        _require_positive_int(self.horizon, "horizon")
        _require_non_negative_float(self.max_d0_drift_pct, "max_d0_drift_pct")
        _require_non_negative_float(self.margin_nll, "margin_nll")
        _require_non_negative_float(self.max_ece_delta, "max_ece_delta")
        tol = _require_positive_float(self.simplex_tol, "simplex_tol")
        _require_positive_float(self.barrier_rho, "barrier_rho")
        _require_positive_float(self.dual_step_size, "dual_step_size")
        if (
            isinstance(self.d0_domain_index, (bool, np.bool_))
            or not isinstance(self.d0_domain_index, (int, np.integer))
            or not (0 <= int(self.d0_domain_index) < dim)
        ):
            raise ValueError(f"d0_domain_index must be an integer in [0, {dim - 1}]")
        if self.domain_weights is not None:
            if not isinstance(self.domain_weights, tuple):
                raise ValueError("domain_weights must be a tuple of floats or None")
            arr = _validate_probability_simplex(self.domain_weights, "domain_weights", tol=tol)
            if arr.size != dim:
                raise ValueError(f"domain_weights length must equal num_domains ({dim})")
        if self.charter_cost_policy != CHARTER_COST_POLICY:
            raise ValueError(f"charter_cost_policy must equal {CHARTER_COST_POLICY!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": GOVERNOR_SCHEMA,
            "charter_cost_policy": self.charter_cost_policy,
            "num_domains": int(self.num_domains),
            "lambda_reg": float(self.lambda_reg),
            "js_budget": float(self.js_budget),
            "horizon": int(self.horizon),
            "max_d0_drift_pct": float(self.max_d0_drift_pct),
            "margin_nll": float(self.margin_nll),
            "max_ece_delta": float(self.max_ece_delta),
            "d0_domain_index": int(self.d0_domain_index),
            "domain_weights": list(self.domain_weights) if self.domain_weights is not None else None,
            "simplex_tol": float(self.simplex_tol),
            "barrier_rho": float(self.barrier_rho),
            "dual_step_size": float(self.dual_step_size),
        }

    @property
    def provenance_sha256(self) -> str:
        return compute_canonical_sha256(self.to_dict())


@dataclass(frozen=True)
class DomainTelemetry:
    """Validated per-domain evaluation telemetry with probability simplex verification."""

    domain_id: str
    nll: float
    ece: float
    probs: tuple[float, ...] = (1.0,)
    fp32_nll: float | None = None
    hessian_diag: float = 1.0

    def __post_init__(self) -> None:
        _require_non_empty_str(self.domain_id, "domain_id")
        _require_non_negative_float(self.nll, "nll")
        ece_val = _require_non_negative_float(self.ece, "ece")
        if ece_val > 1.0:
            raise ValueError("ece must lie in [0.0, 1.0]")
        if not isinstance(self.probs, tuple):
            raise ValueError("probs must be a tuple of finite probabilities")
        _validate_probability_simplex(self.probs, "probs", tol=SIMPLEX_SUM_TOL)
        if self.fp32_nll is not None:
            _require_non_negative_float(self.fp32_nll, "fp32_nll")
        _require_non_negative_float(self.hessian_diag, "hessian_diag")

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "nll": float(self.nll),
            "ece": float(self.ece),
            "probs": list(self.probs),
            "fp32_nll": float(self.fp32_nll) if self.fp32_nll is not None else None,
            "hessian_diag": float(self.hessian_diag),
        }

    @property
    def provenance_sha256(self) -> str:
        return compute_canonical_sha256(self.to_dict())


@dataclass(frozen=True)
class JSDivergenceNormResult:
    """Bounded Jensen-Shannon divergence and trust-region step damping factor."""

    js_divergence: float
    alpha: float
    js_budget: float
    within_budget: bool
    kl_base_mid: float
    kl_cand_mid: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "js_divergence": float(self.js_divergence),
            "alpha": float(self.alpha),
            "js_budget": float(self.js_budget),
            "within_budget": bool(self.within_budget),
            "kl_base_mid": float(self.kl_base_mid),
            "kl_cand_mid": float(self.kl_cand_mid),
        }


@dataclass(frozen=True)
class HessianOFCStepResult:
    """Certificate for a finite-horizon Hessian-preconditioned Riccati OFC step with JS damping."""

    num_domains: int
    horizon: int
    lambda_reg: float
    js_divergence: float
    alpha: float
    gain_matrix: tuple[tuple[float, ...], ...]
    riccati_p: tuple[tuple[float, ...], ...]
    preconditioner_b: tuple[tuple[float, ...], ...]
    control_u: tuple[float, ...]
    state_next: tuple[float, ...]
    terminal_state: tuple[float, ...]
    lyapunov_before: float
    lyapunov_after: float
    lyapunov_delta: float
    lyapunov_upper_bound: float
    cumulative_lyapunov_delta: float
    trajectory_lyapunov_deltas: tuple[float, ...]
    spectral_radius: float
    lyapunov_certified: bool
    provenance_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": GOVERNOR_SCHEMA,
            "charter_cost_policy": CHARTER_COST_POLICY,
            "num_domains": int(self.num_domains),
            "horizon": int(self.horizon),
            "lambda_reg": float(self.lambda_reg),
            "js_divergence": float(self.js_divergence),
            "alpha": float(self.alpha),
            "gain_matrix": [list(row) for row in self.gain_matrix],
            "riccati_p": [list(row) for row in self.riccati_p],
            "preconditioner_b": [list(row) for row in self.preconditioner_b],
            "control_u": list(self.control_u),
            "state_next": list(self.state_next),
            "terminal_state": list(self.terminal_state),
            "lyapunov_before": float(self.lyapunov_before),
            "lyapunov_after": float(self.lyapunov_after),
            "lyapunov_delta": float(self.lyapunov_delta),
            "lyapunov_upper_bound": float(self.lyapunov_upper_bound),
            "cumulative_lyapunov_delta": float(self.cumulative_lyapunov_delta),
            "trajectory_lyapunov_deltas": list(self.trajectory_lyapunov_deltas),
            "spectral_radius": float(self.spectral_radius),
            "lyapunov_certified": bool(self.lyapunov_certified),
            "provenance_sha256": self.provenance_sha256,
        }


@dataclass(frozen=True)
class GovernorDecision:
    """Immutable primal-dual multi-domain admissibility verdict with canonical SHA-256 digest."""

    schema: str
    object_type: str
    charter_cost_policy: str
    guard_ok: bool
    verdict: str
    num_domains: int
    domains_improved: int
    pareto_pass: bool
    base_nll: float
    cand_nll: float
    delta_nll: float
    ppl_ratio: float
    ppl_delta_pct: float
    base_ece: float
    cand_ece: float
    d_ece: float
    ece_delta_pct: float
    d0_drift_pct: float
    quant_loss_recovered_pct: float
    barrier_margins: tuple[tuple[str, float], ...]
    dual_multipliers: tuple[tuple[str, float], ...]
    primal_dual_barrier_penalty: float
    effective_control: tuple[float, ...]
    rollback_triggered: bool
    rollback_err: float
    anse_energy: float
    reasons: tuple[str, ...]
    provenance_sha256: str

    def __post_init__(self) -> None:
        if self.schema != GOVERNOR_SCHEMA:
            raise ValueError(f"schema must equal {GOVERNOR_SCHEMA!r}")
        if self.object_type != GOVERNOR_DECISION_OBJECT:
            raise ValueError(f"object_type must equal {GOVERNOR_DECISION_OBJECT!r}")
        if self.charter_cost_policy != CHARTER_COST_POLICY:
            raise ValueError(f"charter_cost_policy must equal {CHARTER_COST_POLICY!r}")
        if self.verdict not in ("PASS", "FAIL"):
            raise ValueError("verdict must be 'PASS' or 'FAIL'")
        dim = _require_positive_int(self.num_domains, "num_domains")
        if (
            isinstance(self.domains_improved, (bool, np.bool_))
            or not isinstance(self.domains_improved, (int, np.integer))
            or not (0 <= int(self.domains_improved) <= dim)
        ):
            raise ValueError("domains_improved must lie in [0, num_domains]")
        for fname in (
            "base_nll",
            "cand_nll",
            "delta_nll",
            "ppl_ratio",
            "ppl_delta_pct",
            "base_ece",
            "cand_ece",
            "d_ece",
            "ece_delta_pct",
            "d0_drift_pct",
            "quant_loss_recovered_pct",
            "primal_dual_barrier_penalty",
            "rollback_err",
            "anse_energy",
        ):
            _require_finite_float(getattr(self, fname), fname)
        if self.rollback_err < 0.0:
            raise ValueError("rollback_err must be non-negative")
        if len(self.effective_control) != dim:
            raise ValueError("effective_control length must equal num_domains")
        for val in self.effective_control:
            _require_finite_float(val, "effective_control element")
        if not _is_sha256_hex(self.provenance_sha256):
            raise ValueError("provenance_sha256 must be a 64-character lowercase hex digest")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "charter_cost_policy": self.charter_cost_policy,
            "guard_ok": bool(self.guard_ok),
            "verdict": self.verdict,
            "num_domains": int(self.num_domains),
            "domains_improved": int(self.domains_improved),
            "pareto_pass": bool(self.pareto_pass),
            "base_nll": float(self.base_nll),
            "cand_nll": float(self.cand_nll),
            "delta_nll": float(self.delta_nll),
            "ppl_ratio": float(self.ppl_ratio),
            "ppl_delta_pct": float(self.ppl_delta_pct),
            "base_ece": float(self.base_ece),
            "cand_ece": float(self.cand_ece),
            "d_ece": float(self.d_ece),
            "ece_delta_pct": float(self.ece_delta_pct),
            "d0_drift_pct": float(self.d0_drift_pct),
            "quant_loss_recovered_pct": float(self.quant_loss_recovered_pct),
            "barrier_margins": {k: float(v) for k, v in self.barrier_margins},
            "dual_multipliers": {k: float(v) for k, v in self.dual_multipliers},
            "primal_dual_barrier_penalty": float(self.primal_dual_barrier_penalty),
            "effective_control": [float(v) for v in self.effective_control],
            "rollback_triggered": bool(self.rollback_triggered),
            "rollback_err": float(self.rollback_err),
            "anse_energy": float(self.anse_energy),
            "reasons": list(self.reasons),
            "provenance_sha256": self.provenance_sha256,
        }


@dataclass(frozen=True)
class VaultLockReceipt:
    """Canonical reconciled summary receipt synthesized read-only from a vault lock payload."""

    schema: str
    object_type: str
    charter_cost_policy: str
    status: str
    valid: bool
    model_artifact_present: bool
    experiment_id: str
    model_id: str
    selected_winner: str
    verdict: str
    guard_ok: bool
    num_domains: int
    domains_improved: int
    delta_nll: float
    ppl_ratio: float
    ppl_delta_pct: float
    ece_delta_pct: float
    d0_drift_pct: float
    quant_loss_recovered_pct: float
    rollback_err: float
    anse_energy: float
    summary_synthesized: bool
    lock_sha256: str
    reasons: tuple[str, ...]
    provenance_sha256: str

    def __post_init__(self) -> None:
        if self.schema != GOVERNOR_SCHEMA:
            raise ValueError(f"schema must equal {GOVERNOR_SCHEMA!r}")
        if self.object_type != VAULT_SUMMARY_OBJECT:
            raise ValueError(f"object_type must equal {VAULT_SUMMARY_OBJECT!r}")
        if self.charter_cost_policy != CHARTER_COST_POLICY:
            raise ValueError(f"charter_cost_policy must equal {CHARTER_COST_POLICY!r}")
        if self.status not in _VALID_RECEIPT_STATUSES:
            raise ValueError(f"status must be one of {sorted(_VALID_RECEIPT_STATUSES)}")
        if self.verdict not in _VALID_RECEIPT_VERDICTS:
            raise ValueError(f"verdict must be one of {sorted(_VALID_RECEIPT_VERDICTS)}")
        dim = _require_positive_int(self.num_domains, "num_domains")
        if (
            isinstance(self.domains_improved, (bool, np.bool_))
            or not isinstance(self.domains_improved, (int, np.integer))
            or not (0 <= int(self.domains_improved) <= dim)
        ):
            raise ValueError("domains_improved must lie in [0, num_domains]")
        for fname in (
            "delta_nll",
            "ppl_ratio",
            "ppl_delta_pct",
            "ece_delta_pct",
            "d0_drift_pct",
            "quant_loss_recovered_pct",
            "rollback_err",
            "anse_energy",
        ):
            _require_finite_float(getattr(self, fname), fname)
        if self.rollback_err < 0.0:
            raise ValueError("rollback_err must be non-negative")
        if not _is_sha256_hex(self.lock_sha256):
            raise ValueError("lock_sha256 must be a 64-character lowercase hex digest")
        if not _is_sha256_hex(self.provenance_sha256):
            raise ValueError("provenance_sha256 must be a 64-character lowercase hex digest")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "charter_cost_policy": self.charter_cost_policy,
            "status": self.status,
            "valid": bool(self.valid),
            "model_artifact_present": bool(self.model_artifact_present),
            "experiment_id": self.experiment_id,
            "model_id": self.model_id,
            "selected_winner": self.selected_winner,
            "verdict": self.verdict,
            "guard_ok": bool(self.guard_ok),
            "num_domains": int(self.num_domains),
            "domains_improved": int(self.domains_improved),
            "delta_nll": float(self.delta_nll),
            "ppl_ratio": float(self.ppl_ratio),
            "ppl_delta_pct": float(self.ppl_delta_pct),
            "ece_delta_pct": float(self.ece_delta_pct),
            "d0_drift_pct": float(self.d0_drift_pct),
            "quant_loss_recovered_pct": float(self.quant_loss_recovered_pct),
            "rollback_err": float(self.rollback_err),
            "anse_energy": float(self.anse_energy),
            "summary_synthesized": bool(self.summary_synthesized),
            "lock_sha256": self.lock_sha256,
            "reasons": list(self.reasons),
            "provenance_sha256": self.provenance_sha256,
        }


# ---------------------------------------------------------------------------
# 1. Exact Bounded Jensen-Shannon Divergence & Trust-Region Damping
# ---------------------------------------------------------------------------


def compute_js_divergence_norm(
    p_base: Sequence[float] | np.ndarray,
    p_cand: Sequence[float] | np.ndarray,
    *,
    js_budget: float = 0.05,
) -> JSDivergenceNormResult:
    """Compute exact bounded ``JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)`` in ``[0, ln(2)]``
    with ``M = 0.5 * (P + Q)`` and trust-region damping ``alpha = min(1.0, sqrt(js_budget / max(js_div, 1e-12)))``.
    """
    budget = _require_positive_float(js_budget, "js_budget")
    p = _validate_probability_simplex(p_base, "p_base")
    q = _validate_probability_simplex(p_cand, "p_cand")
    if p.shape != q.shape:
        raise ValueError(f"p_base and p_cand must have identical length ({p.size} != {q.size})")

    mid = 0.5 * (p + q)
    mask_p = p > 0.0
    mask_q = q > 0.0
    kl_pm = float(np.sum(p[mask_p] * np.log(p[mask_p] / mid[mask_p])))
    kl_qm = float(np.sum(q[mask_q] * np.log(q[mask_q] / mid[mask_q])))

    js_raw = 0.5 * (kl_pm + kl_qm)
    js_div = float(min(max(js_raw, 0.0), MAX_JS_DIVERGENCE))
    alpha = min(1.0, math.sqrt(budget / max(js_div, DEFAULT_JS_EPS)))

    return JSDivergenceNormResult(
        js_divergence=js_div,
        alpha=alpha,
        js_budget=budget,
        within_budget=js_div <= budget,
        kl_base_mid=max(0.0, kl_pm),
        kl_cand_mid=max(0.0, kl_qm),
    )


# ---------------------------------------------------------------------------
# 2. Finite-Horizon Hessian-Preconditioned Riccati OFC with JS Damping
# ---------------------------------------------------------------------------


def solve_hessian_ofc_step(
    state_err: Sequence[float] | np.ndarray,
    hessian_diag: Sequence[float] | np.ndarray,
    q_cost: float | Sequence[float] | np.ndarray,
    r_cost: float | Sequence[float] | np.ndarray,
    js_budget: float,
    p_base: Sequence[float] | np.ndarray,
    p_cand: Sequence[float] | np.ndarray,
    *,
    lambda_reg: float = 1e-3,
    horizon: int = 1,
) -> HessianOFCStepResult:
    """Solve finite-horizon discrete-time Riccati / Hessian-preconditioned OFC with JS trust-region damping.

    Uses regularized curvature ``H_reg = diag(hessian_diag) + lambda_reg * I`` (``lambda_reg > 0``)
    to form the curvature-preconditioned actuation operator ``B = H_reg^{-1/2}`` and ``A = I_D``.
    Initializes the terminal value matrix at the exact positive-definite algebraic Riccati fixed
    point ``P*`` and performs ``horizon`` backward Riccati updates:
        ``K_k = (R + B^T P_{k+1} B)^{-1} B^T P_{k+1} A``,
        ``P_k = Q + A^T P_{k+1} A - A^T P_{k+1} B K_k``.

    With JS-normalized control attenuation ``u_k = -alpha_k K_k x_k`` (``alpha_k in (0, 1]``), the
    Lyapunov function ``V(x) = x^T P x`` satisfies the exact closed-form identity:
        ``V(x_{k+1}) - V(x_k) = -alpha_k x_k^T (Q + K_k^T R K_k) x_k
                                - alpha_k (1 - alpha_k) x_k^T (K_k^T B^T P B K_k) x_k
                              <= -alpha_k x_k^T (Q + K_k^T R K_k) x_k < 0``
    for all nonzero ``x_k``, reducing exactly to ``-x_k^T (Q + K_k^T R K_k) x_k`` at ``alpha_k = 1.0``.
    """
    lam = _require_positive_float(lambda_reg, "lambda_reg")
    hor = _require_positive_int(horizon, "horizon")

    if isinstance(state_err, (str, bytes)):
        raise ValueError("state_err must be a non-empty 1D numeric vector")
    try:
        x0 = np.asarray(state_err, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("state_err must be convertible to a 1D float64 vector") from exc
    if x0.ndim != 1 or x0.size == 0:
        raise ValueError("state_err must be a non-empty 1D vector (D >= 1)")
    if not bool(np.all(np.isfinite(x0))):
        raise ValueError("state_err contains non-finite values")
    dim = int(x0.size)

    if isinstance(hessian_diag, (str, bytes)):
        raise ValueError("hessian_diag must be a 1D non-negative numeric vector")
    try:
        h_diag = np.asarray(hessian_diag, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("hessian_diag must be convertible to a 1D float64 vector") from exc
    if h_diag.ndim != 1 or h_diag.size != dim:
        raise ValueError(f"hessian_diag must have shape ({dim},)")
    if not bool(np.all(np.isfinite(h_diag))) or bool(np.any(h_diag < 0.0)):
        raise ValueError("hessian_diag entries must be finite and non-negative (>= 0)")

    q_vec = _coerce_cost_vector(q_cost, dim, "q_cost")
    r_vec = _coerce_cost_vector(r_cost, dim, "r_cost")

    js_res = compute_js_divergence_norm(p_base, p_cand, js_budget=js_budget)
    alpha = js_res.alpha

    h_reg = h_diag + lam
    a_mat = np.eye(dim, dtype=np.float64)
    b_vec = 1.0 / np.sqrt(h_reg)
    b_mat = np.diag(b_vec)
    q_mat = np.diag(q_vec)
    r_mat = np.diag(r_vec)

    # Exact positive-definite DARE fixed point P* for (A=I, B=H_reg^{-1/2}, Q, R).
    p_star_diag = 0.5 * (q_vec + np.sqrt(q_vec * q_vec + 4.0 * q_vec * r_vec * h_reg))
    p_next = np.diag(p_star_diag)

    gains: list[np.ndarray] = []
    riccati_mats: list[np.ndarray] = []
    for _ in range(hor):
        m_mat = r_mat + b_mat.T @ p_next @ b_mat
        k_mat = np.linalg.solve(m_mat, b_mat.T @ p_next @ a_mat)
        p_curr = q_mat + a_mat.T @ p_next @ a_mat - a_mat.T @ p_next @ b_mat @ k_mat
        p_curr = 0.5 * (p_curr + p_curr.T)
        gains.append(k_mat)
        riccati_mats.append(p_curr)
        p_next = p_curr

    gains.reverse()
    riccati_mats.reverse()

    k0 = gains[0]
    p0 = riccati_mats[0]

    # Forward rollout over ``horizon`` steps using JS-damped control u_t = -alpha * K_t x_t.
    x_curr = x0.copy()
    u0 = np.zeros(dim, dtype=np.float64)
    x1 = x0.copy()
    step_deltas: list[float] = []
    step_bounds: list[float] = []

    for idx in range(hor):
        k_t = gains[idx]
        p_t = riccati_mats[idx]
        u_t = -alpha * (k_t @ x_curr)
        x_next = a_mat @ x_curr + b_mat @ u_t
        # Cancellation-free exact quadratic difference: (x_next - x_curr)^T P (x_next + x_curr).
        dv_t = float((x_next - x_curr) @ p_t @ (x_next + x_curr))
        q_plus_krk = q_mat + k_t.T @ r_mat @ k_t
        bound_t = float(-alpha * (x_curr @ q_plus_krk @ x_curr))
        step_deltas.append(0.0 if dv_t == 0.0 else dv_t)
        step_bounds.append(0.0 if bound_t == 0.0 else bound_t)
        if idx == 0:
            u0 = u_t
            x1 = x_next
        x_curr = x_next

    lyap_before = float(x0 @ p0 @ x0)
    lyap_after = float(x1 @ p0 @ x1)
    lyap_delta = step_deltas[0]
    lyap_bound = step_bounds[0]
    cum_delta = float(sum(step_deltas))

    cl_mat = a_mat - alpha * (b_mat @ k0)
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(cl_mat))))

    x0_norm = float(np.linalg.norm(x0))
    if x0_norm == 0.0:
        lyap_certified = lyap_delta == 0.0 and lyap_bound == 0.0
    else:
        lyap_certified = (
            lyap_delta < 0.0
            and lyap_bound < 0.0
            and lyap_delta <= lyap_bound + 1e-11 * max(1.0, abs(lyap_bound))
            and all(dv <= ub + 1e-11 * max(1.0, abs(ub)) and dv < 0.0 for dv, ub in zip(step_deltas, step_bounds, strict=True))
        )

    body = {
        "schema": GOVERNOR_SCHEMA,
        "charter_cost_policy": CHARTER_COST_POLICY,
        "num_domains": dim,
        "horizon": hor,
        "lambda_reg": lam,
        "js_divergence": js_res.js_divergence,
        "alpha": alpha,
        "gain_matrix": [[float(v) for v in row] for row in k0.tolist()],
        "riccati_p": [[float(v) for v in row] for row in p0.tolist()],
        "preconditioner_b": [[float(v) for v in row] for row in b_mat.tolist()],
        "control_u": [float(v) for v in u0.tolist()],
        "state_next": [float(v) for v in x1.tolist()],
        "terminal_state": [float(v) for v in x_curr.tolist()],
        "lyapunov_before": lyap_before,
        "lyapunov_after": lyap_after,
        "lyapunov_delta": lyap_delta,
        "lyapunov_upper_bound": lyap_bound,
        "cumulative_lyapunov_delta": cum_delta,
        "trajectory_lyapunov_deltas": list(step_deltas),
        "spectral_radius": spectral_radius,
        "lyapunov_certified": lyap_certified,
    }
    digest = compute_canonical_sha256(body)

    return HessianOFCStepResult(
        num_domains=dim,
        horizon=hor,
        lambda_reg=lam,
        js_divergence=js_res.js_divergence,
        alpha=alpha,
        gain_matrix=tuple(tuple(float(v) for v in row) for row in k0.tolist()),
        riccati_p=tuple(tuple(float(v) for v in row) for row in p0.tolist()),
        preconditioner_b=tuple(tuple(float(v) for v in row) for row in b_mat.tolist()),
        control_u=tuple(float(v) for v in u0.tolist()),
        state_next=tuple(float(v) for v in x1.tolist()),
        terminal_state=tuple(float(v) for v in x_curr.tolist()),
        lyapunov_before=lyap_before,
        lyapunov_after=lyap_after,
        lyapunov_delta=lyap_delta,
        lyapunov_upper_bound=lyap_bound,
        cumulative_lyapunov_delta=cum_delta,
        trajectory_lyapunov_deltas=tuple(step_deltas),
        spectral_radius=spectral_radius,
        lyapunov_certified=lyap_certified,
        provenance_sha256=digest,
    )


# ---------------------------------------------------------------------------
# 3. Primal-Dual Multi-Domain Conjunctive Admissibility Guard
# ---------------------------------------------------------------------------


def evaluate_multi_domain_guard(
    base_metrics: Sequence[DomainTelemetry],
    cand_metrics: Sequence[DomainTelemetry],
    config: HessianOFCJSConfig,
    *,
    proposed_control: Sequence[float] | np.ndarray | None = None,
) -> GovernorDecision:
    """Enforce conjunctive multi-domain admissibility via a primal-dual barrier.

    All five constraints must hold simultaneously:
      1. D0 anchor drift guard: ``d0_drift_pct <= config.max_d0_drift_pct``
      2. Strict NLL non-regression: ``cand_nll <= base_nll - config.margin_nll``
      3. Calibration non-degradation: ``d_ece <= config.max_ece_delta``
      4. Perplexity ratio non-regression: ``exp(dNLL) <= 1.0``
      5. ``D/D`` (4/4 default) domain Pareto pass: every domain ``cand_nll_d <= base_nll_d``

    Any breach triggers fail-closed zero-actuation rollback (``guard_ok=False``,
    ``anse_energy=1e6`` Maximum Pain, ``rollback_err=0.0``, zero control vector).
    """
    if not isinstance(config, HessianOFCJSConfig):
        raise ValueError("config must be a HessianOFCJSConfig instance")
    if isinstance(base_metrics, (str, bytes)) or isinstance(cand_metrics, (str, bytes)):
        raise ValueError("base_metrics and cand_metrics must be sequences of DomainTelemetry")
    base_seq = tuple(base_metrics)
    cand_seq = tuple(cand_metrics)
    dim = config.num_domains
    if len(base_seq) != dim or len(cand_seq) != dim:
        raise ValueError(f"base_metrics and cand_metrics must each contain exactly {dim} DomainTelemetry items")
    seen_ids: set[str] = set()
    for idx in range(dim):
        b_item = base_seq[idx]
        c_item = cand_seq[idx]
        if not isinstance(b_item, DomainTelemetry) or not isinstance(c_item, DomainTelemetry):
            raise ValueError("base_metrics and cand_metrics elements must be DomainTelemetry instances")
        if b_item.domain_id != c_item.domain_id:
            raise ValueError(
                f"Domain mismatch at index {idx}: {b_item.domain_id!r} != {c_item.domain_id!r}"
            )
        if b_item.domain_id in seen_ids:
            raise ValueError(f"Duplicate domain_id {b_item.domain_id!r}")
        seen_ids.add(b_item.domain_id)

    if proposed_control is None:
        prop_ctrl = tuple(0.0 for _ in range(dim))
    else:
        if isinstance(proposed_control, (str, bytes)):
            raise ValueError("proposed_control must be a 1D numeric sequence")
        ctrl_arr = np.asarray(proposed_control, dtype=np.float64)
        if ctrl_arr.ndim != 1 or ctrl_arr.size != dim or not bool(np.all(np.isfinite(ctrl_arr))):
            raise ValueError(f"proposed_control must be a finite 1D sequence of length {dim}")
        prop_ctrl = tuple(0.0 if float(v) == 0.0 else float(v) for v in ctrl_arr.tolist())

    weights = (
        config.domain_weights
        if config.domain_weights is not None
        else tuple(1.0 / float(dim) for _ in range(dim))
    )

    base_nll = float(sum(w * item.nll for w, item in zip(weights, base_seq, strict=True)))
    cand_nll = float(sum(w * item.nll for w, item in zip(weights, cand_seq, strict=True)))
    delta_nll = cand_nll - base_nll
    ppl_ratio = math.exp(min(delta_nll, 700.0))
    ppl_delta_pct = (ppl_ratio - 1.0) * 100.0

    base_ece = float(sum(w * item.ece for w, item in zip(weights, base_seq, strict=True)))
    cand_ece = float(sum(w * item.ece for w, item in zip(weights, cand_seq, strict=True)))
    d_ece = cand_ece - base_ece
    if base_ece > 0.0:
        ece_delta_pct = (d_ece / base_ece) * 100.0
    elif cand_ece == 0.0:
        ece_delta_pct = 0.0
    else:
        ece_delta_pct = 100.0

    d0_base = base_seq[config.d0_domain_index].nll
    d0_cand = cand_seq[config.d0_domain_index].nll
    if d0_base > 0.0:
        d0_drift_pct = ((d0_cand - d0_base) / d0_base) * 100.0
    elif d0_cand == 0.0:
        d0_drift_pct = 0.0
    else:
        d0_drift_pct = 100.0

    domain_deltas = [c.nll - b.nll for b, c in zip(base_seq, cand_seq, strict=True)]
    domains_improved = sum(1 for d in domain_deltas if d <= 0.0)
    worst_domain_delta = max(domain_deltas)
    pareto_pass = domains_improved == dim and worst_domain_delta <= 0.0

    if all(item.fp32_nll is not None for item in base_seq):
        fp32_nll = float(sum(w * float(item.fp32_nll) for w, item in zip(weights, base_seq, strict=True)))  # type: ignore[arg-type]
        quant_gap = base_nll - fp32_nll
        quant_loss_recovered_pct = ((base_nll - cand_nll) / quant_gap) * 100.0 if quant_gap > 1e-12 else 0.0
    else:
        quant_loss_recovered_pct = 0.0

    # Primal-dual safety barrier margins (>= 0.0 iff constraint satisfied).
    margins: tuple[tuple[str, float], ...] = (
        ("d0_drift", config.max_d0_drift_pct - d0_drift_pct),
        ("nll_non_regression", (base_nll - config.margin_nll) - cand_nll),
        ("ece_non_degradation", config.max_ece_delta - d_ece),
        ("ppl_ratio", 1.0 - ppl_ratio),
        ("pareto_all_domains", -worst_domain_delta),
    )

    dual_list: list[tuple[str, float]] = []
    barrier_penalty = 0.0
    for name, margin in margins:
        viol = max(0.0, -margin)
        dual_val = config.dual_step_size * viol
        dual_list.append((name, dual_val))
        barrier_penalty += dual_val * viol + 0.5 * config.barrier_rho * (viol * viol)

    reasons: list[str] = []
    if d0_drift_pct > config.max_d0_drift_pct:
        reasons.append("d0_drift_guard_breach")
    if cand_nll > base_nll - config.margin_nll:
        reasons.append("nll_regression_breach")
    if d_ece > config.max_ece_delta:
        reasons.append("ece_degradation_breach")
    if ppl_ratio > 1.0:
        reasons.append("ppl_ratio_breach")
    if not pareto_pass:
        reasons.append("pareto_domain_regression")

    guard_ok = len(reasons) == 0
    if guard_ok:
        verdict = "PASS"
        rollback_triggered = False
        effective_control = prop_ctrl
        anse_energy = delta_nll
    else:
        verdict = "FAIL"
        rollback_triggered = True
        effective_control = tuple(0.0 for _ in range(dim))
        anse_energy = ANSE_MAXIMUM_PAIN

    body = {
        "schema": GOVERNOR_SCHEMA,
        "object_type": GOVERNOR_DECISION_OBJECT,
        "charter_cost_policy": CHARTER_COST_POLICY,
        "guard_ok": guard_ok,
        "verdict": verdict,
        "num_domains": dim,
        "domains_improved": domains_improved,
        "pareto_pass": pareto_pass,
        "base_nll": base_nll,
        "cand_nll": cand_nll,
        "delta_nll": delta_nll,
        "ppl_ratio": ppl_ratio,
        "ppl_delta_pct": ppl_delta_pct,
        "base_ece": base_ece,
        "cand_ece": cand_ece,
        "d_ece": d_ece,
        "ece_delta_pct": ece_delta_pct,
        "d0_drift_pct": d0_drift_pct,
        "quant_loss_recovered_pct": quant_loss_recovered_pct,
        "barrier_margins": {k: float(v) for k, v in margins},
        "dual_multipliers": {k: float(v) for k, v in dual_list},
        "primal_dual_barrier_penalty": barrier_penalty,
        "effective_control": list(effective_control),
        "rollback_triggered": rollback_triggered,
        "rollback_err": 0.0,
        "anse_energy": anse_energy,
        "reasons": reasons,
    }
    digest = compute_canonical_sha256(body)

    return GovernorDecision(
        schema=GOVERNOR_SCHEMA,
        object_type=GOVERNOR_DECISION_OBJECT,
        charter_cost_policy=CHARTER_COST_POLICY,
        guard_ok=guard_ok,
        verdict=verdict,
        num_domains=dim,
        domains_improved=domains_improved,
        pareto_pass=pareto_pass,
        base_nll=base_nll,
        cand_nll=cand_nll,
        delta_nll=delta_nll,
        ppl_ratio=ppl_ratio,
        ppl_delta_pct=ppl_delta_pct,
        base_ece=base_ece,
        cand_ece=cand_ece,
        d_ece=d_ece,
        ece_delta_pct=ece_delta_pct,
        d0_drift_pct=d0_drift_pct,
        quant_loss_recovered_pct=quant_loss_recovered_pct,
        barrier_margins=margins,
        dual_multipliers=tuple(dual_list),
        primal_dual_barrier_penalty=barrier_penalty,
        effective_control=effective_control,
        rollback_triggered=rollback_triggered,
        rollback_err=0.0,
        anse_energy=anse_energy,
        reasons=tuple(reasons),
        provenance_sha256=digest,
    )


def run_governed_hessian_ofc_step(
    state_err: Sequence[float] | np.ndarray,
    hessian_diag: Sequence[float] | np.ndarray,
    q_cost: float | Sequence[float] | np.ndarray,
    r_cost: float | Sequence[float] | np.ndarray,
    p_base: Sequence[float] | np.ndarray,
    p_cand: Sequence[float] | np.ndarray,
    base_metrics: Sequence[DomainTelemetry],
    cand_metrics: Sequence[DomainTelemetry],
    config: HessianOFCJSConfig | None = None,
) -> tuple[HessianOFCStepResult, GovernorDecision]:
    """Execute Hessian-preconditioned OFC with JS damping and gate actuation via the primal-dual guard."""
    cfg = config if config is not None else HessianOFCJSConfig()
    step = solve_hessian_ofc_step(
        state_err,
        hessian_diag,
        q_cost,
        r_cost,
        cfg.js_budget,
        p_base,
        p_cand,
        lambda_reg=cfg.lambda_reg,
        horizon=cfg.horizon,
    )
    decision = evaluate_multi_domain_guard(
        base_metrics,
        cand_metrics,
        cfg,
        proposed_control=step.control_u,
    )
    return step, decision


# ---------------------------------------------------------------------------
# 4. Read-Only Vault Lock Summary Reconciler (PILOT18 & Empty Target Guard)
# ---------------------------------------------------------------------------


def _build_receipt(
    *,
    status: str,
    valid: bool,
    model_artifact_present: bool,
    experiment_id: str,
    model_id: str,
    selected_winner: str,
    verdict: str,
    guard_ok: bool,
    num_domains: int,
    domains_improved: int,
    delta_nll: float,
    ppl_ratio: float,
    ppl_delta_pct: float,
    ece_delta_pct: float,
    d0_drift_pct: float,
    quant_loss_recovered_pct: float,
    rollback_err: float,
    anse_energy: float,
    summary_synthesized: bool,
    lock_sha256: str,
    reasons: tuple[str, ...],
) -> VaultLockReceipt:
    body = {
        "schema": GOVERNOR_SCHEMA,
        "object_type": VAULT_SUMMARY_OBJECT,
        "charter_cost_policy": CHARTER_COST_POLICY,
        "status": status,
        "valid": valid,
        "model_artifact_present": model_artifact_present,
        "experiment_id": experiment_id,
        "model_id": model_id,
        "selected_winner": selected_winner,
        "verdict": verdict,
        "guard_ok": guard_ok,
        "num_domains": num_domains,
        "domains_improved": domains_improved,
        "delta_nll": delta_nll,
        "ppl_ratio": ppl_ratio,
        "ppl_delta_pct": ppl_delta_pct,
        "ece_delta_pct": ece_delta_pct,
        "d0_drift_pct": d0_drift_pct,
        "quant_loss_recovered_pct": quant_loss_recovered_pct,
        "rollback_err": rollback_err,
        "anse_energy": anse_energy,
        "summary_synthesized": summary_synthesized,
        "lock_sha256": lock_sha256,
        "reasons": list(reasons),
    }
    return VaultLockReceipt(
        schema=GOVERNOR_SCHEMA,
        object_type=VAULT_SUMMARY_OBJECT,
        charter_cost_policy=CHARTER_COST_POLICY,
        status=status,
        valid=valid,
        model_artifact_present=model_artifact_present,
        experiment_id=experiment_id,
        model_id=model_id,
        selected_winner=selected_winner,
        verdict=verdict,
        guard_ok=guard_ok,
        num_domains=num_domains,
        domains_improved=domains_improved,
        delta_nll=delta_nll,
        ppl_ratio=ppl_ratio,
        ppl_delta_pct=ppl_delta_pct,
        ece_delta_pct=ece_delta_pct,
        d0_drift_pct=d0_drift_pct,
        quant_loss_recovered_pct=quant_loss_recovered_pct,
        rollback_err=rollback_err,
        anse_energy=anse_energy,
        summary_synthesized=summary_synthesized,
        lock_sha256=lock_sha256,
        reasons=reasons,
        provenance_sha256=compute_canonical_sha256(body),
    )


def _safe_payload_hash(payload: Any) -> str:
    try:
        if isinstance(payload, Mapping):
            return compute_canonical_sha256(payload, exclude_keys=("receipt_sha256",))
        return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    except ValueError:
        return hashlib.sha256(
            canonical_json_bytes({"malformed_payload_type": type(payload).__name__})
        ).hexdigest()


def _extract_metadata_str(mapping: Any, key: str, default: str) -> str:
    if isinstance(mapping, Mapping):
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return default


def _parse_vault_eval_block(
    block: Any,
    block_name: str,
    domains: tuple[str, ...],
    reasons: list[str],
) -> tuple[float, dict[str, float]] | None:
    if not isinstance(block, Mapping):
        reasons.append(f"invalid_block_type:{block_name}")
        return None
    ece_raw = block.get("ece")
    macro_raw = block.get("macro_nll")
    per_dom = block.get("per_domain")
    if not _is_finite_real(ece_raw) or not (0.0 <= float(ece_raw) <= 1.0):
        reasons.append(f"invalid_ece:{block_name}")
        return None
    if not _is_finite_real(macro_raw) or float(macro_raw) < 0.0:
        reasons.append(f"invalid_macro_nll:{block_name}")
        return None
    if not isinstance(per_dom, Mapping):
        reasons.append(f"invalid_per_domain:{block_name}")
        return None
    if set(per_dom.keys()) != set(domains):
        reasons.append(f"domain_key_mismatch:{block_name}")
        return None
    parsed_dom: dict[str, float] = {}
    for dom in domains:
        val = per_dom[dom]
        if not _is_finite_real(val) or float(val) < 0.0:
            reasons.append(f"invalid_domain_nll:{block_name}:{dom}")
            return None
        parsed_dom[dom] = float(val)
    mean_nll = sum(parsed_dom.values()) / float(len(domains))
    if abs(mean_nll - float(macro_raw)) > 1e-4:
        reasons.append(f"macro_nll_mean_mismatch:{block_name}")
        return None
    return float(ece_raw), parsed_dom


def reconcile_vault_lock_summary(
    lock_payload: Any,
    model_artifact_present: bool,
    *,
    config: HessianOFCJSConfig | None = None,
) -> VaultLockReceipt:
    """Synthesize canonical SHA-256 summary metrics read-only from a locked vault receipt.

    - Never mutates ``lock_payload`` or writes to pilot directories.
    - Returns fail-closed ``UNPOPULATED_TARGET`` when ``model_artifact_present`` is ``False``
      (e.g. an empty ``qwen3_06b`` model directory with zero artifacts).
    - Rejects malformed, non-finite, tampered, or semantically forged lock payloads fail-closed
      with ``REJECTED_MALFORMED`` and ``anse_energy = 1e6`` Maximum Pain.
    """
    if not isinstance(model_artifact_present, bool):
        return _build_receipt(
            status=STATUS_REJECTED_MALFORMED,
            valid=False,
            model_artifact_present=False,
            experiment_id="unknown",
            model_id="unknown",
            selected_winner="unknown",
            verdict="REJECTED",
            guard_ok=False,
            num_domains=1,
            domains_improved=0,
            delta_nll=0.0,
            ppl_ratio=1.0,
            ppl_delta_pct=0.0,
            ece_delta_pct=0.0,
            d0_drift_pct=0.0,
            quant_loss_recovered_pct=0.0,
            rollback_err=0.0,
            anse_energy=ANSE_MAXIMUM_PAIN,
            summary_synthesized=False,
            lock_sha256=_safe_payload_hash(lock_payload),
            reasons=("invalid_model_artifact_present_flag",),
        )

    prereg_raw = lock_payload.get("preregistration") if isinstance(lock_payload, Mapping) else None
    exp_id = _extract_metadata_str(prereg_raw, "experiment_id", "unknown")
    model_id = _extract_metadata_str(prereg_raw, "model_id", "unknown")
    winner = _extract_metadata_str(lock_payload, "selected_winner", "unknown")

    if not model_artifact_present:
        return _build_receipt(
            status=STATUS_UNPOPULATED_TARGET,
            valid=False,
            model_artifact_present=False,
            experiment_id=exp_id,
            model_id=model_id,
            selected_winner=winner,
            verdict=STATUS_UNPOPULATED_TARGET,
            guard_ok=False,
            num_domains=1,
            domains_improved=0,
            delta_nll=0.0,
            ppl_ratio=1.0,
            ppl_delta_pct=0.0,
            ece_delta_pct=0.0,
            d0_drift_pct=0.0,
            quant_loss_recovered_pct=0.0,
            rollback_err=0.0,
            anse_energy=ANSE_MAXIMUM_PAIN,
            summary_synthesized=False,
            lock_sha256=_safe_payload_hash(lock_payload),
            reasons=("model_artifact_directory_empty",),
        )

    def _reject(reasons: Sequence[str], lock_hash: str, dom_count: int = 1) -> VaultLockReceipt:
        return _build_receipt(
            status=STATUS_REJECTED_MALFORMED,
            valid=False,
            model_artifact_present=True,
            experiment_id=exp_id,
            model_id=model_id,
            selected_winner=winner,
            verdict="REJECTED",
            guard_ok=False,
            num_domains=max(1, dom_count),
            domains_improved=0,
            delta_nll=0.0,
            ppl_ratio=1.0,
            ppl_delta_pct=0.0,
            ece_delta_pct=0.0,
            d0_drift_pct=0.0,
            quant_loss_recovered_pct=0.0,
            rollback_err=0.0,
            anse_energy=ANSE_MAXIMUM_PAIN,
            summary_synthesized=False,
            lock_sha256=lock_hash,
            reasons=tuple(reasons),
        )

    if not isinstance(lock_payload, Mapping):
        return _reject(("lock_payload_not_mapping",), _safe_payload_hash(lock_payload))

    try:
        canonical_json_bytes(lock_payload)
    except ValueError:
        return _reject(("non_finite_or_unserializable_lock_payload",), _safe_payload_hash(lock_payload))

    lock_sha256 = compute_canonical_sha256(lock_payload, exclude_keys=("receipt_sha256",))
    reasons: list[str] = []

    if "receipt_sha256" in lock_payload:
        claimed_sha = lock_payload["receipt_sha256"]
        if not _is_sha256_hex(claimed_sha):
            reasons.append("invalid_receipt_sha256_format")
        elif claimed_sha != lock_sha256:
            reasons.append("corrupted_receipt_sha256_mismatch")

    schema_val = lock_payload.get("schema")
    if not isinstance(schema_val, str) or not schema_val.strip():
        reasons.append("missing_or_invalid_schema")
    if winner == "unknown":
        reasons.append("missing_or_invalid_selected_winner")

    domains: tuple[str, ...] = ()
    if not isinstance(prereg_raw, Mapping):
        reasons.append("missing_or_invalid_preregistration")
    else:
        if exp_id == "unknown":
            reasons.append("missing_experiment_id")
        if model_id == "unknown":
            reasons.append("missing_model_id")
        doms_raw = prereg_raw.get("domains")
        if (
            isinstance(doms_raw, (str, bytes))
            or not isinstance(doms_raw, Sequence)
            or len(doms_raw) == 0
            or not all(isinstance(d, str) and d.strip() for d in doms_raw)
            or len(set(doms_raw)) != len(doms_raw)
        ):
            reasons.append("invalid_preregistration_domains")
        else:
            domains = tuple(doms_raw)

    vv = lock_payload.get("virgin_vault_single_shot")
    if not isinstance(vv, Mapping):
        reasons.append("missing_or_invalid_virgin_vault")
    if reasons or not domains or not isinstance(vv, Mapping):
        return _reject(reasons, lock_sha256, dom_count=max(1, len(domains)))

    rb_raw = vv.get("exact_bitwise_rollback_max_err")
    if not _is_finite_real(rb_raw) or float(rb_raw) < 0.0:
        reasons.append("invalid_exact_bitwise_rollback_max_err")

    base_block_raw = vv.get("naive_nf4_baseline", vv.get("baseline"))
    cand_block_raw = vv.get("selected_winner")
    fp32_block_raw = vv.get("fp32_reference")

    base_parsed = _parse_vault_eval_block(base_block_raw, "naive_nf4_baseline", domains, reasons)
    cand_parsed = _parse_vault_eval_block(cand_block_raw, "selected_winner", domains, reasons)
    fp32_parsed = (
        _parse_vault_eval_block(fp32_block_raw, "fp32_reference", domains, reasons)
        if fp32_block_raw is not None
        else None
    )

    storage_reports = lock_payload.get("storage_reports")
    if storage_reports is not None:
        if not isinstance(storage_reports, Mapping) or winner not in storage_reports:
            reasons.append("missing_or_invalid_storage_reports")
        else:
            rep = storage_reports[winner]
            if not isinstance(rep, Mapping):
                reasons.append("invalid_winner_storage_report")
            else:
                bpp = rep.get("bits_per_param")
                fp16_mb = rep.get("fp16_mb")
                q_mb = rep.get("quantized_mb")
                ratio = rep.get("storage_ratio_vs_fp16")
                if not all(_is_finite_real(v) and float(v) > 0.0 for v in (bpp, fp16_mb, q_mb, ratio)):
                    reasons.append("invalid_storage_report_metrics")
                else:
                    ratio_f = float(ratio)
                    if abs(float(q_mb) / float(fp16_mb) - ratio_f) > 1e-2 or abs(float(bpp) / 16.0 - ratio_f) > 1e-2:
                        reasons.append("storage_ratio_inconsistency")

    explicit_verdict = lock_payload.get("verdict")
    if explicit_verdict is not None and explicit_verdict not in ("PASS", "FAIL"):
        reasons.append("unknown_lock_verdict")

    if config is not None:
        if not isinstance(config, HessianOFCJSConfig) or config.num_domains != len(domains):
            reasons.append("config_domain_count_mismatch")

    if reasons or base_parsed is None or cand_parsed is None:
        return _reject(reasons, lock_sha256, dom_count=len(domains))

    base_ece, base_dom = base_parsed
    cand_ece, cand_dom = cand_parsed
    fp32_dom = fp32_parsed[1] if fp32_parsed is not None else None
    rollback_err = float(rb_raw)

    base_telemetry = tuple(
        DomainTelemetry(
            domain_id=dom,
            nll=base_dom[dom],
            ece=base_ece,
            fp32_nll=fp32_dom[dom] if fp32_dom is not None else None,
        )
        for dom in domains
    )
    cand_telemetry = tuple(
        DomainTelemetry(
            domain_id=dom,
            nll=cand_dom[dom],
            ece=cand_ece,
        )
        for dom in domains
    )

    eff_config = config if config is not None else HessianOFCJSConfig(num_domains=len(domains))
    decision = evaluate_multi_domain_guard(base_telemetry, cand_telemetry, eff_config)

    if decision.guard_ok and rollback_err > 0.0:
        return _reject(("nonzero_rollback_error_on_pass",), lock_sha256, dom_count=len(domains))
    if explicit_verdict == "PASS" and not decision.guard_ok:
        return _reject(("forged_pass_verdict_guard_violation",), lock_sha256, dom_count=len(domains))
    if explicit_verdict == "FAIL" and decision.guard_ok:
        return _reject(("inconsistent_fail_verdict_on_passing_metrics",), lock_sha256, dom_count=len(domains))

    return _build_receipt(
        status=STATUS_VAULT_RECONCILED,
        valid=True,
        model_artifact_present=True,
        experiment_id=exp_id,
        model_id=model_id,
        selected_winner=winner,
        verdict=decision.verdict,
        guard_ok=decision.guard_ok,
        num_domains=decision.num_domains,
        domains_improved=decision.domains_improved,
        delta_nll=decision.delta_nll,
        ppl_ratio=decision.ppl_ratio,
        ppl_delta_pct=decision.ppl_delta_pct,
        ece_delta_pct=decision.ece_delta_pct,
        d0_drift_pct=decision.d0_drift_pct,
        quant_loss_recovered_pct=decision.quant_loss_recovered_pct,
        rollback_err=rollback_err,
        anse_energy=decision.anse_energy,
        summary_synthesized=True,
        lock_sha256=lock_sha256,
        reasons=decision.reasons,
    )


def verify_provenance_receipt(receipt: VaultLockReceipt | GovernorDecision | HessianOFCStepResult) -> bool:
    """Verify canonical sorted-JSON SHA-256 provenance digest and semantic invariants."""
    if not isinstance(receipt, (VaultLockReceipt, GovernorDecision, HessianOFCStepResult)):
        return False
    payload = receipt.to_dict()
    expected = compute_canonical_sha256(payload, exclude_keys=("provenance_sha256",))
    if payload["provenance_sha256"] != expected:
        return False
    if isinstance(receipt, GovernorDecision):
        if receipt.guard_ok and (receipt.verdict != "PASS" or receipt.rollback_triggered):
            return False
        if not receipt.guard_ok and (receipt.verdict != "FAIL" or receipt.anse_energy != ANSE_MAXIMUM_PAIN):
            return False
    elif isinstance(receipt, VaultLockReceipt):
        if receipt.status == STATUS_VAULT_RECONCILED and not receipt.valid:
            return False
        if receipt.status != STATUS_VAULT_RECONCILED and (receipt.valid or receipt.anse_energy != ANSE_MAXIMUM_PAIN):
            return False
    return True
