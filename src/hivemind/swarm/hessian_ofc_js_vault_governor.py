# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rank-4 Hessian OFC Jensen-Shannon Trust-Region Governor & Offload Vault Reconciler (NEURAL-CTRL-DYN-60).

Cleanroom Python 3.11+ standard-library + NumPy implementation grounded in ``PILOT14`` and
``PILOT18`` empirical CPU receipts under the ``0.00 EUR / 0.00 USD`` compute-reciprocity
charter (zero GPU dependencies, zero network I/O, zero subprocess calls).

Core guarantees:

1. **Rank-d Hessian Optimal Feedback Controller (:class:`RankDHessianOFCController`):**
   Validates empirical Gauss-Newton / Hessian curvature matrices ``H`` in ``R^{d x d}``
   (default ``d = 4``) for finiteness, symmetry, and positive semi-definiteness via symmetric
   eigendecomposition. Minimizes the regularized one-step LQR-OFC objective
   ``J(u_t) = 1/2 (x_t + u_t)^T (H + lambda_reg I_d) (x_t + u_t) + 1/2 u_t^T (alpha_u I_d) u_t``
   with ``lambda_reg > 0, alpha_u > 0`` to synthesize
   ``K* = (H + (lambda_reg + alpha_u) I_d)^{-1} (H + lambda_reg I_d)`` and ``u_raw = -K* x_t``,
   paired with the analytical spectral contraction certificate
   ``rho(I_d - K*) = max_i (alpha_u / (mu_i + lambda_reg + alpha_u)) in (0, 1)`` guaranteeing
   strict Lyapunov state contraction ``V(x_{t+1}) < V(x_t)`` for every nonzero ``x_t``.
2. **Jensen-Shannon Divergence Trust-Region Radial Bisection & Calibration Verification:**
   Implements :func:`js_divergence_nats` computing ``JS(p || q) = 1/2 KL(p || m) + 1/2 KL(q || m)``
   in ``[0, ln(2)]`` with ``m = 1/2 (p + q)``, :func:`apply_js_trust_region_norm` using
   log-sum-exp stabilized softmax and exact monotone radial bisection ``beta* in (0, 1]`` so
   ``d_JS = sqrt(JS(softmax(logits_base + beta* * delta_logits) || softmax(logits_base))) <= tau_js``
   within ``1e-9`` tolerance, and :func:`compute_ece` for binned Expected Calibration Error.
3. **Multi-Domain OFC Non-Regression & Quantization-Gap Guard (:class:`MultiDomainOFCGuard`):**
   Enforces strict per-domain NLL non-regression across ``K`` domains (default ``K = 4``),
   catching ``PILOT14``-class single-domain regressions (``d0 = +1.03%``) with ``guard_ok=False``
   and deterministic zero-gain rollback (``rollback_triggered=True``, ``rollback_fraction=1.0``),
   while verifying aggregate ``delta_nll <= -delta_min``, ``ppl_reduction_pct = (exp(delta_nll) - 1) * 100``,
   FP32-to-NF4 quantization gap recovery ``rho_rec = (ppl_nf4 - ppl_ctrl) / max(ppl_nf4 - ppl_fp32, eps)``,
   NLL gap recovery ratio, and ``ece_delta_pct <= 0.0`` (reproducing ``PILOT18``
   ``ARM5_NF4_D4_HESSIAN_OFC_JS_NORM``).
4. **Offload Vault Lock Receipt Reconciler (:func:`reconcile_pilot_vault_lock`):**
   Read-only validation of locked pass/honest-fail vault receipts without mutating lock
   artifacts or touching pilot directories, flagging missing ``summary.json`` and empty
   archive directories (``archive_empty=True``), synthesizing a canonical RFC-8785-style
   SHA-256-bound summary receipt with ``status="vault_reconciled"``, and quarantining
   malformed or tampered schemas with ``status="quarantined"``.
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

GOVERNOR_SCHEMA: str = "hivemind.hessian_ofc_js_vault_governor/1"
RECONCILED_SUMMARY_OBJECT: str = "hivemind.pilot_vault_reconciled_summary"
GOVERNOR_STEP_OBJECT: str = "hivemind.hessian_ofc_js_governor_step"
CHARTER_COST_POLICY: str = "0.00 EUR / 0.00 USD"

ANSE_MAXIMUM_PAIN: float = 1e6
MAX_JS_NATS: float = math.log(2.0)
PILOT18_LOCK_FILENAME: str = "pilot18_qwen25_15b_nf4_d4_ofc_vault.lock.json"
PILOT18_WINNER_ARM: str = "ARM5_NF4_D4_HESSIAN_OFC_JS_NORM"
PILOT18_CANONICAL_DOMAINS: tuple[str, ...] = (
    "D0_general_prose",
    "D1_python_systems_code",
    "D2_formal_math_lean4",
    "D3_computational_physics",
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# 1. Validation & Canonical RFC-8785-Style SHA-256 Serialization Helpers
# ---------------------------------------------------------------------------


def _require_finite_float(value: Any, name: str) -> float:
    """Validate that ``value`` is a non-boolean finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_positive_float(value: Any, name: str) -> float:
    """Validate that ``value`` is finite and strictly positive."""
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


def _require_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer >= 1."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {out!r}")
    return out


def _normalize_canonical_value(value: Any) -> Any:
    """Recursively normalize Python/NumPy values for deterministic RFC-8785-style JSON."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Canonical JSON forbids non-finite float: {fval!r}")
        return 0.0 if fval == 0.0 else fval
    if isinstance(value, np.ndarray):
        return _normalize_canonical_value(value.tolist())
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key in sorted(value.keys(), key=str):
            if not isinstance(key, str):
                raise ValueError(f"Canonical JSON mapping keys must be str, got {type(key).__name__}")
            normalized[key] = _normalize_canonical_value(value[key])
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_canonical_value(item) for item in value]
    raise ValueError(f"Unsupported value type for canonical JSON: {type(value).__name__}")


def canonical_json_bytes(payload: Any) -> bytes:
    """Encode ``payload`` as deterministic sorted-key canonical UTF-8 JSON bytes."""
    normalized = _normalize_canonical_value(payload)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def compute_canonical_sha256(
    payload: Any,
    *,
    exclude_keys: Sequence[str] = (),
) -> str:
    """Compute lowercase SHA-256 hex digest over sorted canonical JSON."""
    if exclude_keys and isinstance(payload, Mapping):
        excluded = set(exclude_keys)
        filtered = {k: v for k, v in payload.items() if k not in excluded}
        return hashlib.sha256(canonical_json_bytes(filtered)).hexdigest()
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


# ---------------------------------------------------------------------------
# 2. Rank-d Hessian Optimal Feedback Controller (LQR-OFC + Lyapunov Bound)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OFCGainCertificate:
    """Analytical gain synthesis & spectral contraction certificate for Rank-d Hessian OFC."""

    rank: int
    lambda_reg: float
    alpha_u: float
    gain_matrix: tuple[tuple[float, ...], ...]
    closed_loop_matrix: tuple[tuple[float, ...], ...]
    hessian_eigenvalues: tuple[float, ...]
    closed_loop_eigenvalues: tuple[float, ...]
    spectral_radius: float
    condition_number: float
    effective_rank: int
    strict_contraction_certified: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize gain certificate to canonical JSON-compatible dict."""
        return {
            "rank": self.rank,
            "lambda_reg": self.lambda_reg,
            "alpha_u": self.alpha_u,
            "gain_matrix": [list(row) for row in self.gain_matrix],
            "closed_loop_matrix": [list(row) for row in self.closed_loop_matrix],
            "hessian_eigenvalues": list(self.hessian_eigenvalues),
            "closed_loop_eigenvalues": list(self.closed_loop_eigenvalues),
            "spectral_radius": self.spectral_radius,
            "condition_number": self.condition_number,
            "effective_rank": self.effective_rank,
            "strict_contraction_certified": self.strict_contraction_certified,
        }


@dataclass(frozen=True)
class OFCControlStep:
    """Single-step LQR-OFC control law output and Lyapunov contraction witness."""

    x_t: tuple[float, ...]
    u_raw: tuple[float, ...]
    x_next: tuple[float, ...]
    objective_value: float
    lyapunov_before: float
    lyapunov_after: float
    curvature_energy_before: float
    curvature_energy_after: float
    lyapunov_contracted: bool
    spectral_radius: float
    gain_certificate: OFCGainCertificate

    def to_dict(self) -> dict[str, Any]:
        """Serialize control step to canonical JSON-compatible dict."""
        return {
            "x_t": list(self.x_t),
            "u_raw": list(self.u_raw),
            "x_next": list(self.x_next),
            "objective_value": self.objective_value,
            "lyapunov_before": self.lyapunov_before,
            "lyapunov_after": self.lyapunov_after,
            "curvature_energy_before": self.curvature_energy_before,
            "curvature_energy_after": self.curvature_energy_after,
            "lyapunov_contracted": self.lyapunov_contracted,
            "spectral_radius": self.spectral_radius,
            "gain_certificate": self.gain_certificate.to_dict(),
        }


class RankDHessianOFCController:
    """Rank-d symmetric PSD Gauss-Newton / Hessian one-step LQR-OFC controller.

    Minimizes::

        J(u_t) = 1/2 (x_t + u_t)^T (H + lambda_reg I_d) (x_t + u_t)
               + 1/2 u_t^T (alpha_u I_d) u_t

    yielding ``K* = (H + (lambda_reg + alpha_u) I_d)^{-1} (H + lambda_reg I_d)``,
    ``u_raw = -K* x_t``, and analytical contraction bound
    ``rho(I_d - K*) = max_i (alpha_u / (mu_i + lambda_reg + alpha_u)) in (0, 1)``.
    """

    def __init__(
        self,
        rank: int = 4,
        lambda_reg: float = 1e-2,
        alpha_u: float = 1e-1,
        *,
        symmetry_tol: float = 1e-8,
        psd_tol: float = 1e-9,
    ) -> None:
        self.rank = _require_positive_int(rank, "rank")
        self.lambda_reg = _require_positive_float(lambda_reg, "lambda_reg")
        self.alpha_u = _require_positive_float(alpha_u, "alpha_u")
        self.symmetry_tol = _require_non_negative_float(symmetry_tol, "symmetry_tol")
        self.psd_tol = _require_non_negative_float(psd_tol, "psd_tol")

    def validate_hessian(
        self,
        hessian: Sequence[Sequence[float]] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Validate ``H`` in ``R^{d x d}`` for finiteness, symmetry, and PSD spectrum.

        Returns ``(H_psd, eigvals_clamped, eigvecs)`` where ``H_psd`` is symmetric PSD.
        """
        arr = np.asarray(hessian, dtype=np.float64)
        if arr.ndim != 2 or arr.shape != (self.rank, self.rank):
            raise ValueError(
                f"Hessian must have shape ({self.rank}, {self.rank}), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Hessian contains non-finite entries (NaN or Inf)")

        asym = float(np.max(np.abs(arr - arr.T)))
        if asym > self.symmetry_tol:
            raise ValueError(
                f"Hessian is not symmetric: max |H - H^T| = {asym:.3e} > {self.symmetry_tol:.3e}"
            )

        h_sym = 0.5 * (arr + arr.T)
        eigvals, eigvecs = np.linalg.eigh(h_sym)
        min_eig = float(eigvals[0])
        if min_eig < -self.psd_tol:
            raise ValueError(
                f"Hessian is not positive semi-definite: min eigenvalue = {min_eig:.3e} < -{self.psd_tol:.3e}"
            )

        eigvals_psd = np.maximum(eigvals, 0.0)
        h_psd = (eigvecs * eigvals_psd) @ eigvecs.T
        h_psd = 0.5 * (h_psd + h_psd.T)
        return h_psd, eigvals_psd, eigvecs

    def _build_gain_certificate(
        self,
        eigvals: np.ndarray,
        eigvecs: np.ndarray,
    ) -> OFCGainCertificate:
        """Construct gain matrix ``K*`` and spectral contraction certificate from PSD eigendecomposition."""
        denom = eigvals + self.lambda_reg + self.alpha_u
        gain_eigs = (eigvals + self.lambda_reg) / denom
        cl_eigs = self.alpha_u / denom

        k_star = (eigvecs * gain_eigs) @ eigvecs.T
        k_star = 0.5 * (k_star + k_star.T)
        cl_mat = (eigvecs * cl_eigs) @ eigvecs.T
        cl_mat = 0.5 * (cl_mat + cl_mat.T)

        rho = float(np.max(cl_eigs))
        cond = float(denom[-1] / denom[0])
        rank_tol = max(1e-12, float(eigvals[-1]) * 1e-12)
        eff_rank = int(np.sum(eigvals > rank_tol))

        return OFCGainCertificate(
            rank=self.rank,
            lambda_reg=self.lambda_reg,
            alpha_u=self.alpha_u,
            gain_matrix=tuple(tuple(float(v) for v in row) for row in k_star),
            closed_loop_matrix=tuple(tuple(float(v) for v in row) for row in cl_mat),
            hessian_eigenvalues=tuple(float(v) for v in eigvals),
            closed_loop_eigenvalues=tuple(float(v) for v in cl_eigs),
            spectral_radius=rho,
            condition_number=cond,
            effective_rank=eff_rank,
            strict_contraction_certified=bool(0.0 < rho < 1.0),
        )

    def synthesize_gain(
        self,
        hessian: Sequence[Sequence[float]] | np.ndarray,
    ) -> OFCGainCertificate:
        """Synthesize optimal one-step LQR-OFC gain ``K*`` and spectral contraction certificate."""
        _h_psd, eigvals, eigvecs = self.validate_hessian(hessian)
        return self._build_gain_certificate(eigvals, eigvecs)

    def compute_control(
        self,
        x_t: Sequence[float] | np.ndarray,
        hessian: Sequence[Sequence[float]] | np.ndarray,
    ) -> OFCControlStep:
        """Compute optimal control ``u_raw = -K* x_t`` and verify Lyapunov contraction."""
        x_arr = np.asarray(x_t, dtype=np.float64)
        if x_arr.ndim != 1 or x_arr.shape != (self.rank,):
            raise ValueError(f"State x_t must have shape ({self.rank},), got {x_arr.shape}")
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("State x_t contains non-finite entries")

        h_psd, eigvals, eigvecs = self.validate_hessian(hessian)
        cert = self._build_gain_certificate(eigvals, eigvecs)
        k_mat = np.asarray(cert.gain_matrix, dtype=np.float64)
        u_arr = -(k_mat @ x_arr)
        x_next = x_arr + u_arr

        h_reg = h_psd + self.lambda_reg * np.eye(self.rank, dtype=np.float64)
        curv_before = float(0.5 * (x_arr @ h_reg @ x_arr))
        curv_after = float(0.5 * (x_next @ h_reg @ x_next))
        obj_val = float(curv_after + 0.5 * self.alpha_u * float(u_arr @ u_arr))

        lyap_before = float(0.5 * (x_arr @ x_arr))
        lyap_after = float(0.5 * (x_next @ x_next))
        if lyap_before > 0.0:
            contracted = bool(lyap_after < lyap_before and curv_after < curv_before)
        else:
            contracted = bool(lyap_after == 0.0 and curv_after == 0.0)

        return OFCControlStep(
            x_t=tuple(float(v) for v in x_arr),
            u_raw=tuple(float(v) for v in u_arr),
            x_next=tuple(float(v) for v in x_next),
            objective_value=obj_val,
            lyapunov_before=lyap_before,
            lyapunov_after=lyap_after,
            curvature_energy_before=curv_before,
            curvature_energy_after=curv_after,
            lyapunov_contracted=contracted,
            spectral_radius=cert.spectral_radius,
            gain_certificate=cert,
        )

    def rollout_trajectory(
        self,
        x_0: Sequence[float] | np.ndarray,
        hessian: Sequence[Sequence[float]] | np.ndarray,
        steps: int,
    ) -> tuple[OFCControlStep, ...]:
        """Roll out ``steps`` closed-loop LQR-OFC transitions under fixed curvature ``H``."""
        n_steps = _require_positive_int(steps, "steps")
        h_psd, _eigvals, _eigvecs = self.validate_hessian(hessian)
        history: list[OFCControlStep] = []
        current = np.asarray(x_0, dtype=np.float64)
        for _ in range(n_steps):
            step_res = self.compute_control(current, h_psd)
            history.append(step_res)
            current = np.asarray(step_res.x_next, dtype=np.float64)
        return tuple(history)


# ---------------------------------------------------------------------------
# 3. Log-Sum-Exp Softmax, JS Divergence, Radial Bisection Trust Region & ECE
# ---------------------------------------------------------------------------


def stable_softmax(logits: Sequence[float] | Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Compute numerically stable log-sum-exp softmax for 1D ``(V,)`` or 2D ``(N, V)`` logits."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim not in (1, 2) or arr.size == 0 or arr.shape[-1] == 0:
        raise ValueError(f"logits must be non-empty 1D or 2D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits must contain only finite values")

    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return np.exp(shifted - log_z)


def js_divergence_nats(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
) -> float:
    """Compute Jensen-Shannon divergence ``JS(p || q) = 1/2 KL(p || m) + 1/2 KL(q || m)`` in nats.

    Strictly bounded in ``[0, ln(2)]`` where ``m = 1/2 (p + q)``.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.ndim != 1 or q_arr.ndim != 1 or p_arr.size == 0 or p_arr.shape != q_arr.shape:
        raise ValueError(
            f"p and q must be non-empty 1D arrays of equal length, got {p_arr.shape} and {q_arr.shape}"
        )
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(q_arr))):
        raise ValueError("Probability vectors p and q must be finite")
    if float(np.min(p_arr)) < 0.0 or float(np.min(q_arr)) < 0.0:
        raise ValueError("Probability vectors p and q must be non-negative")

    p_sum = float(np.sum(p_arr))
    q_sum = float(np.sum(q_arr))
    if abs(p_sum - 1.0) > 1e-6 or abs(q_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Probability vectors must sum to 1 within 1e-6, got sum(p)={p_sum:.6g}, sum(q)={q_sum:.6g}"
        )

    p_norm = p_arr / p_sum
    q_norm = q_arr / q_sum
    m = 0.5 * (p_norm + q_norm)

    p_mask = p_norm > 0.0
    q_mask = q_norm > 0.0
    kl_pm = float(np.sum(p_norm[p_mask] * np.log(p_norm[p_mask] / m[p_mask])))
    kl_qm = float(np.sum(q_norm[q_mask] * np.log(q_norm[q_mask] / m[q_mask])))
    js = 0.5 * (kl_pm + kl_qm)
    return float(min(max(js, 0.0), MAX_JS_NATS))


@dataclass(frozen=True)
class JSTrustRegionResult:
    """Result of radial bisection Jensen-Shannon trust-region scaling on ``delta_logits``."""

    beta_star: float
    d_js_before: float
    d_js_after: float
    mean_d_js_after: float
    js_divergence_after: float
    tau_js: float
    damping_applied: bool
    within_trust_region: bool
    iterations: int
    calibrated_logits: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Serialize trust-region result to canonical JSON-compatible dict."""
        return {
            "beta_star": self.beta_star,
            "d_js_before": self.d_js_before,
            "d_js_after": self.d_js_after,
            "mean_d_js_after": self.mean_d_js_after,
            "js_divergence_after": self.js_divergence_after,
            "tau_js": self.tau_js,
            "damping_applied": self.damping_applied,
            "within_trust_region": self.within_trust_region,
            "iterations": self.iterations,
            "calibrated_logits": self.calibrated_logits.tolist(),
        }


def _evaluate_batch_js_distances(p_base: np.ndarray, p_cand: np.ndarray) -> tuple[float, float]:
    """Return ``(max_d_js, mean_d_js)`` for 1D or 2D softmax distributions."""
    if p_base.ndim == 1:
        d_val = math.sqrt(js_divergence_nats(p_cand, p_base))
        return d_val, d_val
    m = 0.5 * (p_cand + p_base)
    safe_m = np.where(m > 0.0, m, 1.0)
    ratio_p = np.where(p_cand > 0.0, p_cand / safe_m, 1.0)
    ratio_q = np.where(p_base > 0.0, p_base / safe_m, 1.0)
    term_p = np.where(p_cand > 0.0, p_cand * np.log(ratio_p), 0.0)
    term_q = np.where(p_base > 0.0, p_base * np.log(ratio_q), 0.0)
    js_rows = np.clip(0.5 * np.sum(term_p + term_q, axis=-1), 0.0, MAX_JS_NATS)
    dists = np.sqrt(js_rows)
    return float(np.max(dists)), float(np.mean(dists))


def apply_js_trust_region_norm(
    logits_base: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    delta_logits: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    tau_js: float,
    *,
    tol: float = 1e-9,
    max_iter: int = 128,
) -> JSTrustRegionResult:
    """Scale ``delta_logits`` by exact monotone bisection ``beta* in (0, 1]`` under JS trust region.

    Enforces ``d_JS = sqrt(JS(softmax(logits_base + beta* * delta_logits) || softmax(logits_base))) <= tau_js``
    within ``tol`` (default ``1e-9``). Supports both 1D ``(V,)`` and 2D ``(N, V)`` logit arrays
    (for 2D batches, enforces worst-case row ``max_i d_JS_i <= tau_js``).
    """
    tau = _require_positive_float(tau_js, "tau_js")
    tolerance = _require_positive_float(tol, "tol")
    iters_budget = _require_positive_int(max_iter, "max_iter")

    base_arr = np.asarray(logits_base, dtype=np.float64)
    delta_arr = np.asarray(delta_logits, dtype=np.float64)
    if base_arr.ndim not in (1, 2) or base_arr.size == 0 or base_arr.shape != delta_arr.shape:
        raise ValueError(
            f"logits_base and delta_logits must be matching non-empty 1D/2D arrays, "
            f"got {base_arr.shape} and {delta_arr.shape}"
        )
    if not (np.all(np.isfinite(base_arr)) and np.all(np.isfinite(delta_arr))):
        raise ValueError("logits_base and delta_logits must contain only finite values")

    p_base = stable_softmax(base_arr)
    p_raw = stable_softmax(base_arr + delta_arr)
    d_before, mean_before = _evaluate_batch_js_distances(p_base, p_raw)

    if d_before <= tau:
        return JSTrustRegionResult(
            beta_star=1.0,
            d_js_before=d_before,
            d_js_after=d_before,
            mean_d_js_after=mean_before,
            js_divergence_after=d_before * d_before,
            tau_js=tau,
            damping_applied=False,
            within_trust_region=True,
            iterations=0,
            calibrated_logits=base_arr + delta_arr,
        )

    lo = 0.0
    hi = 1.0
    d_lo = 0.0
    mean_lo = 0.0
    used_iters = 0
    for it in range(1, iters_budget + 1):
        used_iters = it
        mid = 0.5 * (lo + hi)
        p_mid = stable_softmax(base_arr + mid * delta_arr)
        d_mid, mean_mid = _evaluate_batch_js_distances(p_base, p_mid)
        if d_mid <= tau:
            lo = mid
            d_lo = d_mid
            mean_lo = mean_mid
        else:
            hi = mid
        if lo > 0.0 and (tau - d_lo) <= tolerance * 0.05 and (hi - lo) <= 1e-12 * max(1.0, lo):
            break

    calibrated = base_arr + lo * delta_arr
    return JSTrustRegionResult(
        beta_star=lo,
        d_js_before=d_before,
        d_js_after=d_lo,
        mean_d_js_after=mean_lo,
        js_divergence_after=d_lo * d_lo,
        tau_js=tau,
        damping_applied=True,
        within_trust_region=bool(d_lo <= tau + tolerance),
        iterations=used_iters,
        calibrated_logits=calibrated,
    )


def compute_ece(
    probs_or_logits: Sequence[Sequence[float]] | np.ndarray,
    targets: Sequence[int] | np.ndarray,
    num_bins: int = 15,
    *,
    from_logits: bool = False,
) -> float:
    """Compute binned Expected Calibration Error (ECE) over ``num_bins`` equal-width bins."""
    bins = _require_positive_int(num_bins, "num_bins")
    arr = np.asarray(probs_or_logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(
            f"probs_or_logits must be 2D (N, C) with N >= 1 and C >= 2, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("probs_or_logits must contain only finite values")

    tgt = np.asarray(targets)
    if tgt.ndim != 1 or tgt.shape[0] != arr.shape[0] or tgt.dtype == np.bool_ or not np.issubdtype(tgt.dtype, np.integer):
        raise ValueError(
            f"targets must be a 1D integer array of length {arr.shape[0]}, got shape={tgt.shape}, dtype={tgt.dtype}"
        )
    if int(np.min(tgt)) < 0 or int(np.max(tgt)) >= arr.shape[1]:
        raise ValueError(f"targets values must lie in [0, {arr.shape[1] - 1}]")

    if from_logits:
        probs = stable_softmax(arr)
    else:
        if float(np.min(arr)) < 0.0:
            raise ValueError("Probabilities must be non-negative when from_logits=False")
        row_sums = np.sum(arr, axis=1)
        if float(np.max(np.abs(row_sums - 1.0))) > 1e-5:
            raise ValueError("Probability rows must sum to 1 within 1e-5 when from_logits=False")
        probs = arr / row_sums[:, None]

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == tgt).astype(np.float64)

    edges = np.linspace(0.0, 1.0, bins + 1)
    n_samples = float(arr.shape[0])
    ece = 0.0
    for idx in range(bins):
        left = float(edges[idx])
        right = float(edges[idx + 1])
        if idx == 0:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences > left) & (confidences <= right)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n_samples) * abs(avg_acc - avg_conf)
    return float(ece)


# ---------------------------------------------------------------------------
# 4. Multi-Domain OFC Non-Regression & Quantization-Gap Recovery Guard
# ---------------------------------------------------------------------------


def compute_quantization_gap_recovery(
    ppl_nf4: float,
    ppl_ctrl: float,
    ppl_fp32: float,
    *,
    eps: float = 1e-12,
) -> float:
    """Compute FP32-to-NF4 PPL quantization gap recovery ratio ``(ppl_nf4 - ppl_ctrl) / max(ppl_nf4 - ppl_fp32, eps)``."""
    nf4 = _require_positive_float(ppl_nf4, "ppl_nf4")
    ctrl = _require_positive_float(ppl_ctrl, "ppl_ctrl")
    fp32 = _require_positive_float(ppl_fp32, "ppl_fp32")
    tol = _require_positive_float(eps, "eps")
    return float((nf4 - ctrl) / max(nf4 - fp32, tol))


@dataclass(frozen=True)
class MultiDomainGuardVerdict:
    """Immutable evaluation receipt for :class:`MultiDomainOFCGuard`."""

    num_domains: int
    domains_improved: int
    domains_strictly_improved: int
    baseline_macro_nll: float
    candidate_macro_nll: float
    delta_nll: float
    ppl_fp32: float | None
    ppl_nf4: float
    ppl_ctrl: float
    ppl_reduction_pct: float
    rho_rec: float
    nll_recovery_ratio: float
    baseline_ece: float
    candidate_ece: float
    ece_delta_pct: float
    per_domain_relative_delta_pct: tuple[tuple[str, float], ...]
    max_domain_regression_pct_observed: float
    regressed_domains: tuple[str, ...]
    guard_ok: bool
    verdict: str
    rollback_triggered: bool
    rollback_fraction: float
    anse_penalty_energy: float
    effective_gain: tuple[float, ...]
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize guard verdict to canonical JSON-compatible dict."""
        return {
            "num_domains": self.num_domains,
            "domains_improved": self.domains_improved,
            "domains_strictly_improved": self.domains_strictly_improved,
            "baseline_macro_nll": self.baseline_macro_nll,
            "candidate_macro_nll": self.candidate_macro_nll,
            "delta_nll": self.delta_nll,
            "ppl_fp32": self.ppl_fp32,
            "ppl_nf4": self.ppl_nf4,
            "ppl_ctrl": self.ppl_ctrl,
            "ppl_reduction_pct": self.ppl_reduction_pct,
            "rho_rec": self.rho_rec,
            "nll_recovery_ratio": self.nll_recovery_ratio,
            "baseline_ece": self.baseline_ece,
            "candidate_ece": self.candidate_ece,
            "ece_delta_pct": self.ece_delta_pct,
            "per_domain_relative_delta_pct": dict(self.per_domain_relative_delta_pct),
            "max_domain_regression_pct_observed": self.max_domain_regression_pct_observed,
            "regressed_domains": list(self.regressed_domains),
            "guard_ok": self.guard_ok,
            "verdict": self.verdict,
            "rollback_triggered": self.rollback_triggered,
            "rollback_fraction": self.rollback_fraction,
            "anse_penalty_energy": self.anse_penalty_energy,
            "effective_gain": list(self.effective_gain),
            "failure_reasons": list(self.failure_reasons),
        }


class MultiDomainOFCGuard:
    """Strict multi-domain NLL non-regression, calibration, and quantization-gap recovery guard.

    Catches ``PILOT14``-class single-domain regressions (e.g., ``d0 = +1.03%``) with
    ``guard_ok=False`` and deterministic zero-gain rollback (``rollback_triggered=True``,
    ``rollback_fraction=1.0``), while certifying ``PILOT18`` ``ARM5_NF4_D4_HESSIAN_OFC_JS_NORM``
    4/4-domain recovery with ``rollback_fraction=0.0``.
    """

    def __init__(
        self,
        num_domains: int = 4,
        max_domain_regression_pct: float = 0.0,
        delta_min: float = 0.0,
        max_ece_delta_pct: float = 0.0,
        *,
        eps: float = 1e-12,
    ) -> None:
        self.num_domains = _require_positive_int(num_domains, "num_domains")
        self.max_domain_regression_pct = _require_non_negative_float(
            max_domain_regression_pct, "max_domain_regression_pct"
        )
        self.delta_min = _require_non_negative_float(delta_min, "delta_min")
        self.max_ece_delta_pct = _require_finite_float(max_ece_delta_pct, "max_ece_delta_pct")
        self.eps = _require_positive_float(eps, "eps")

    def evaluate(
        self,
        baseline_domain_nll: Mapping[str, float],
        candidate_domain_nll: Mapping[str, float],
        *,
        baseline_ece: float,
        candidate_ece: float,
        fp32_macro_nll: float | None = None,
        candidate_gain: Sequence[float] | np.ndarray | None = None,
        domain_weights: Mapping[str, float] | None = None,
    ) -> MultiDomainGuardVerdict:
        """Evaluate candidate multi-domain NLL & ECE against baseline with deterministic rollback."""
        if not isinstance(baseline_domain_nll, Mapping) or not isinstance(candidate_domain_nll, Mapping):
            raise ValueError("baseline_domain_nll and candidate_domain_nll must be mappings")

        base_keys = sorted(baseline_domain_nll.keys())
        cand_keys = sorted(candidate_domain_nll.keys())
        if len(base_keys) != self.num_domains or base_keys != cand_keys:
            raise ValueError(
                f"Expected identical {self.num_domains}-domain keys, got {base_keys} vs {cand_keys}"
            )

        weights: dict[str, float]
        if domain_weights is None:
            w_eq = 1.0 / float(self.num_domains)
            weights = {k: w_eq for k in base_keys}
        else:
            if sorted(domain_weights.keys()) != base_keys:
                raise ValueError("domain_weights keys must match domain keys exactly")
            weights = {k: _require_non_negative_float(domain_weights[k], f"domain_weights[{k}]") for k in base_keys}
            w_total = sum(weights.values())
            if abs(w_total - 1.0) > 1e-6:
                raise ValueError(f"domain_weights must sum to 1.0 within 1e-6, got {w_total:.6g}")

        base_vals: dict[str, float] = {}
        cand_vals: dict[str, float] = {}
        rel_deltas: list[tuple[str, float]] = []
        regressed: list[str] = []

        for key in base_keys:
            b_val = _require_positive_float(baseline_domain_nll[key], f"baseline_domain_nll[{key}]")
            c_val = _require_positive_float(candidate_domain_nll[key], f"candidate_domain_nll[{key}]")
            base_vals[key] = b_val
            cand_vals[key] = c_val
            rel_pct = ((c_val - b_val) / b_val) * 100.0
            rel_deltas.append((key, rel_pct))
            if rel_pct > self.max_domain_regression_pct:
                regressed.append(key)

        baseline_macro = float(sum(weights[k] * base_vals[k] for k in base_keys))
        candidate_macro = float(sum(weights[k] * cand_vals[k] for k in base_keys))
        delta_nll = candidate_macro - baseline_macro

        ppl_nf4 = math.exp(baseline_macro)
        ppl_ctrl = math.exp(candidate_macro)
        ppl_reduction_pct = (math.exp(delta_nll) - 1.0) * 100.0

        ppl_fp32: float | None = None
        rho_rec = 0.0
        nll_recovery_ratio = 0.0
        if fp32_macro_nll is not None:
            fp32_val = _require_positive_float(fp32_macro_nll, "fp32_macro_nll")
            ppl_fp32 = math.exp(fp32_val)
            rho_rec = compute_quantization_gap_recovery(ppl_nf4, ppl_ctrl, ppl_fp32, eps=self.eps)
            nll_recovery_ratio = float(
                (baseline_macro - candidate_macro) / max(baseline_macro - fp32_val, self.eps)
            )

        b_ece = _require_non_negative_float(baseline_ece, "baseline_ece")
        c_ece = _require_non_negative_float(candidate_ece, "candidate_ece")
        if b_ece > 0.0:
            ece_delta_pct = ((c_ece - b_ece) / b_ece) * 100.0
        else:
            ece_delta_pct = 0.0 if c_ece == 0.0 else 100.0

        max_rel_obs = max(v for _, v in rel_deltas)
        domains_improved = sum(1 for _, v in rel_deltas if v <= self.max_domain_regression_pct)
        domains_strictly_improved = sum(1 for _, v in rel_deltas if v < 0.0)

        failure_reasons: list[str] = []
        if regressed:
            detail = ",".join(f"{k}={dict(rel_deltas)[k]:+.2f}%" for k in regressed)
            failure_reasons.append(f"per_domain_regression:{detail}")
        if delta_nll > -self.delta_min:
            failure_reasons.append(f"aggregate_delta_nll:{delta_nll:+.6f}>{-self.delta_min:+.6f}")
        if ece_delta_pct > self.max_ece_delta_pct:
            failure_reasons.append(f"ece_regression:{ece_delta_pct:+.2f}%>{self.max_ece_delta_pct:+.2f}%")

        guard_ok = len(failure_reasons) == 0
        raw_gain: tuple[float, ...] = ()
        if candidate_gain is not None:
            g_arr = np.asarray(candidate_gain, dtype=np.float64).ravel()
            if not np.all(np.isfinite(g_arr)):
                raise ValueError("candidate_gain must contain only finite values")
            raw_gain = tuple(float(v) for v in g_arr)

        if guard_ok:
            rollback_triggered = False
            rollback_fraction = 0.0
            penalty = 0.0
            effective_gain = raw_gain
            verdict = "PASS"
        else:
            rollback_triggered = True
            rollback_fraction = 1.0
            penalty = ANSE_MAXIMUM_PAIN
            effective_gain = tuple(0.0 for _ in raw_gain)
            verdict = "FAIL"

        return MultiDomainGuardVerdict(
            num_domains=self.num_domains,
            domains_improved=domains_improved,
            domains_strictly_improved=domains_strictly_improved,
            baseline_macro_nll=baseline_macro,
            candidate_macro_nll=candidate_macro,
            delta_nll=delta_nll,
            ppl_fp32=ppl_fp32,
            ppl_nf4=ppl_nf4,
            ppl_ctrl=ppl_ctrl,
            ppl_reduction_pct=ppl_reduction_pct,
            rho_rec=rho_rec,
            nll_recovery_ratio=nll_recovery_ratio,
            baseline_ece=b_ece,
            candidate_ece=c_ece,
            ece_delta_pct=ece_delta_pct,
            per_domain_relative_delta_pct=tuple(rel_deltas),
            max_domain_regression_pct_observed=max_rel_obs,
            regressed_domains=tuple(regressed),
            guard_ok=guard_ok,
            verdict=verdict,
            rollback_triggered=rollback_triggered,
            rollback_fraction=rollback_fraction,
            anse_penalty_energy=penalty,
            effective_gain=effective_gain,
            failure_reasons=tuple(failure_reasons),
        )


# ---------------------------------------------------------------------------
# 5. Offload Vault Lock Receipt Reconciler (Read-Only, Quarantine on Tamper)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VaultReconciliationReceipt:
    """Deterministic reconciliation receipt emitted by :func:`reconcile_pilot_vault_lock`."""

    status: str
    valid: bool
    lock_verdict: str | None
    selected_winner: str | None
    summary_missing: bool
    archive_empty: bool
    archive_entry_count: int
    lock_sha256: str
    summary_sha256: str
    guard_ok: bool
    rollback_fraction: float
    anse_penalty_energy: float
    charter_cost_policy: str
    quarantine_reasons: tuple[str, ...]
    synthesized_summary: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize reconciliation receipt to canonical JSON-compatible dict."""
        return {
            "status": self.status,
            "valid": self.valid,
            "lock_verdict": self.lock_verdict,
            "selected_winner": self.selected_winner,
            "summary_missing": self.summary_missing,
            "archive_empty": self.archive_empty,
            "archive_entry_count": self.archive_entry_count,
            "lock_sha256": self.lock_sha256,
            "summary_sha256": self.summary_sha256,
            "guard_ok": self.guard_ok,
            "rollback_fraction": self.rollback_fraction,
            "anse_penalty_energy": self.anse_penalty_energy,
            "charter_cost_policy": self.charter_cost_policy,
            "quarantine_reasons": list(self.quarantine_reasons),
            "synthesized_summary": self.synthesized_summary,
        }


def _quarantine_receipt(
    reasons: Sequence[str],
    *,
    summary_missing: bool,
    archive_empty: bool,
    archive_entry_count: int,
    lock_sha256: str = "",
    selected_winner: str | None = None,
) -> VaultReconciliationReceipt:
    """Construct a standardized quarantined vault reconciliation receipt."""
    return VaultReconciliationReceipt(
        status="quarantined",
        valid=False,
        lock_verdict=None,
        selected_winner=selected_winner,
        summary_missing=summary_missing,
        archive_empty=archive_empty,
        archive_entry_count=archive_entry_count,
        lock_sha256=lock_sha256,
        summary_sha256="",
        guard_ok=False,
        rollback_fraction=1.0,
        anse_penalty_energy=ANSE_MAXIMUM_PAIN,
        charter_cost_policy=CHARTER_COST_POLICY,
        quarantine_reasons=tuple(reasons),
        synthesized_summary=None,
    )


def _extract_metric_block(
    block: Any,
    label: str,
    expected_domains: tuple[str, ...],
) -> tuple[float, float, dict[str, float]] | str:
    """Validate and extract ``(macro_nll, ece, per_domain)`` from a vault block or return error code."""
    if not isinstance(block, Mapping):
        return f"invalid_block_type:{label}"
    per_domain_raw = block.get("per_domain")
    if not isinstance(per_domain_raw, Mapping):
        return f"missing_or_invalid_per_domain:{label}"
    if sorted(per_domain_raw.keys()) != sorted(expected_domains):
        return f"domain_key_mismatch:{label}"

    per_domain: dict[str, float] = {}
    try:
        macro_nll = _require_positive_float(block.get("macro_nll"), f"{label}.macro_nll")
        ece = _require_non_negative_float(block.get("ece"), f"{label}.ece")
        for dom in expected_domains:
            per_domain[dom] = _require_positive_float(per_domain_raw[dom], f"{label}.per_domain[{dom}]")
    except ValueError:
        return f"non_finite_or_invalid_metric:{label}"

    mean_dom = sum(per_domain.values()) / float(len(expected_domains))
    if abs(macro_nll - mean_dom) > 1e-4:
        return f"macro_nll_mean_mismatch:{label}"
    return macro_nll, ece, per_domain


def reconcile_pilot_vault_lock(
    lock_payload: Any,
    summary_payload: Any = None,
    archive_entries: Sequence[str] = (),
) -> VaultReconciliationReceipt:
    """Deterministically validate an immutable pilot vault lock and synthesize a bound summary.

    Never mutates ``lock_payload`` or ``summary_payload`` and never performs filesystem writes.
    Flags missing ``summary.json`` (``summary_missing=True``) and empty archive directories
    (``archive_empty=True``), returning ``status="vault_reconciled"`` with canonical RFC-8785
    SHA-256 summary binding for valid receipts and ``status="quarantined"`` for malformed or
    tampered lock/summary schemas.
    """
    summary_missing = summary_payload is None
    if isinstance(archive_entries, (str, bytes)) or not isinstance(archive_entries, Sequence):
        return _quarantine_receipt(
            ("invalid_archive_entries_type",),
            summary_missing=summary_missing,
            archive_empty=True,
            archive_entry_count=0,
        )
    if any(not isinstance(entry, str) or not entry.strip() for entry in archive_entries):
        return _quarantine_receipt(
            ("invalid_archive_entry_element",),
            summary_missing=summary_missing,
            archive_empty=len(archive_entries) == 0,
            archive_entry_count=len(archive_entries),
        )
    archive_entry_count = len(archive_entries)
    archive_empty = archive_entry_count == 0

    if not isinstance(lock_payload, Mapping):
        return _quarantine_receipt(
            ("lock_payload_not_mapping",),
            summary_missing=summary_missing,
            archive_empty=archive_empty,
            archive_entry_count=archive_entry_count,
        )

    try:
        lock_sha256 = compute_canonical_sha256(
            lock_payload, exclude_keys=("receipt_sha256", "vault_lock_sha256")
        )
    except ValueError:
        return _quarantine_receipt(
            ("lock_payload_non_canonical_values",),
            summary_missing=summary_missing,
            archive_empty=archive_empty,
            archive_entry_count=archive_entry_count,
        )

    reasons: list[str] = []
    for digest_key in ("receipt_sha256", "vault_lock_sha256"):
        if digest_key in lock_payload:
            claimed = lock_payload[digest_key]
            if not isinstance(claimed, str) or not _SHA256_HEX_RE.match(claimed):
                reasons.append(f"invalid_digest_format:{digest_key}")
            elif claimed != lock_sha256:
                reasons.append(f"digest_mismatch:{digest_key}")

    schema_val = lock_payload.get("schema")
    winner_val = lock_payload.get("selected_winner")
    if not isinstance(schema_val, str) or not schema_val.strip():
        reasons.append("missing_or_invalid_schema")
    if not isinstance(winner_val, str) or not winner_val.strip():
        reasons.append("missing_or_invalid_selected_winner")
        winner_str: str | None = None
    else:
        winner_str = winner_val

    prereg = lock_payload.get("preregistration")
    domains: tuple[str, ...] = ()
    experiment_id = ""
    model_id = ""
    if not isinstance(prereg, Mapping):
        reasons.append("missing_or_invalid_preregistration")
    else:
        exp_raw = prereg.get("experiment_id")
        mod_raw = prereg.get("model_id")
        doms_raw = prereg.get("domains")
        if not isinstance(exp_raw, str) or not exp_raw.strip():
            reasons.append("missing_experiment_id")
        else:
            experiment_id = exp_raw
        if not isinstance(mod_raw, str) or not mod_raw.strip():
            reasons.append("missing_model_id")
        else:
            model_id = mod_raw
        if (
            isinstance(doms_raw, (str, bytes))
            or not isinstance(doms_raw, Sequence)
            or len(doms_raw) == 0
            or any(not isinstance(d, str) or not d.strip() for d in doms_raw)
            or len(set(doms_raw)) != len(doms_raw)
        ):
            reasons.append("invalid_preregistration_domains")
        else:
            domains = tuple(doms_raw)

    vv = lock_payload.get("virgin_vault_single_shot")
    if not isinstance(vv, Mapping):
        reasons.append("missing_or_invalid_virgin_vault_single_shot")

    if reasons:
        return _quarantine_receipt(
            reasons,
            summary_missing=summary_missing,
            archive_empty=archive_empty,
            archive_entry_count=archive_entry_count,
            lock_sha256=lock_sha256,
            selected_winner=winner_str,
        )

    assert isinstance(vv, Mapping) and winner_str is not None
    try:
        rollback_max_err = _require_non_negative_float(
            vv.get("exact_bitwise_rollback_max_err"), "exact_bitwise_rollback_max_err"
        )
    except ValueError:
        return _quarantine_receipt(
            ("invalid_exact_bitwise_rollback_max_err",),
            summary_missing=summary_missing,
            archive_empty=archive_empty,
            archive_entry_count=archive_entry_count,
            lock_sha256=lock_sha256,
            selected_winner=winner_str,
        )

    fp32_ext = _extract_metric_block(vv.get("fp32_reference"), "fp32_reference", domains)
    nf4_ext = _extract_metric_block(vv.get("naive_nf4_baseline"), "naive_nf4_baseline", domains)
    win_ext = _extract_metric_block(vv.get("selected_winner"), "selected_winner", domains)
    for ext in (fp32_ext, nf4_ext, win_ext):
        if isinstance(ext, str):
            reasons.append(ext)

    storage_summary: dict[str, float] | None = None
    if "storage_reports" in lock_payload:
        storage_reports = lock_payload["storage_reports"]
        if not isinstance(storage_reports, Mapping) or winner_str not in storage_reports:
            reasons.append("missing_winner_storage_report")
        else:
            rep = storage_reports[winner_str]
            if not isinstance(rep, Mapping):
                reasons.append("invalid_storage_report_mapping")
            else:
                try:
                    bpp = _require_positive_float(rep.get("bits_per_param"), "bits_per_param")
                    fp16_mb = _require_positive_float(rep.get("fp16_mb"), "fp16_mb")
                    quant_mb = _require_positive_float(rep.get("quantized_mb"), "quantized_mb")
                    ratio = _require_positive_float(rep.get("storage_ratio_vs_fp16"), "storage_ratio_vs_fp16")
                    if abs((quant_mb / fp16_mb) - ratio) > 1e-3:
                        reasons.append("storage_ratio_inconsistency")
                    else:
                        storage_summary = {
                            "bits_per_param": bpp,
                            "fp16_mb": fp16_mb,
                            "quantized_mb": quant_mb,
                            "storage_ratio_vs_fp16": ratio,
                        }
                except ValueError:
                    reasons.append("invalid_storage_report_metrics")

    if reasons:
        return _quarantine_receipt(
            reasons,
            summary_missing=summary_missing,
            archive_empty=archive_empty,
            archive_entry_count=archive_entry_count,
            lock_sha256=lock_sha256,
            selected_winner=winner_str,
        )

    assert not isinstance(fp32_ext, str) and not isinstance(nf4_ext, str) and not isinstance(win_ext, str)
    fp32_macro, _fp32_ece, _fp32_dom = fp32_ext
    _nf4_macro, nf4_ece, nf4_dom = nf4_ext
    _win_macro, win_ece, win_dom = win_ext

    guard = MultiDomainOFCGuard(num_domains=len(domains))
    guard_res = guard.evaluate(
        nf4_dom,
        win_dom,
        baseline_ece=nf4_ece,
        candidate_ece=win_ece,
        fp32_macro_nll=fp32_macro,
    )

    claimed_verdict = lock_payload.get("verdict")
    if claimed_verdict is None or claimed_verdict == "PASS":
        effective_verdict = "PASS"
        if not guard_res.guard_ok:
            reasons.append("forged_pass_guard_violation")
        if rollback_max_err > 1e-12:
            reasons.append("nonzero_rollback_error_on_pass")
    elif claimed_verdict == "FAIL":
        effective_verdict = "FAIL"
        if guard_res.guard_ok:
            reasons.append("inconsistent_fail_verdict_on_passing_metrics")
    else:
        effective_verdict = ""
        reasons.append("unknown_lock_verdict")

    if summary_payload is not None:
        if not isinstance(summary_payload, Mapping):
            reasons.append("summary_payload_not_mapping")
        else:
            if "selected_winner" in summary_payload and summary_payload["selected_winner"] != winner_str:
                reasons.append("summary_winner_mismatch")
            if "lock_sha256" in summary_payload and summary_payload["lock_sha256"] != lock_sha256:
                reasons.append("summary_lock_sha256_mismatch")
            if "delta_nll" in summary_payload:
                try:
                    sum_dnll = _require_finite_float(summary_payload["delta_nll"], "summary.delta_nll")
                    if abs(sum_dnll - guard_res.delta_nll) > 1e-4:
                        reasons.append("summary_delta_nll_mismatch")
                except ValueError:
                    reasons.append("summary_delta_nll_invalid")

    if reasons:
        return _quarantine_receipt(
            reasons,
            summary_missing=summary_missing,
            archive_empty=archive_empty,
            archive_entry_count=archive_entry_count,
            lock_sha256=lock_sha256,
            selected_winner=winner_str,
        )

    assert guard_res.ppl_fp32 is not None
    synthesized: dict[str, Any] = {
        "object": RECONCILED_SUMMARY_OBJECT,
        "schema": GOVERNOR_SCHEMA,
        "charter_cost_policy": CHARTER_COST_POLICY,
        "experiment_id": experiment_id,
        "model_id": model_id,
        "selected_winner": winner_str,
        "status": "vault_reconciled",
        "verdict": effective_verdict,
        "guard_ok": guard_res.guard_ok,
        "summary_missing": summary_missing,
        "archive_empty": archive_empty,
        "archive_entry_count": archive_entry_count,
        "lock_sha256": lock_sha256,
        "delta_nll": round(guard_res.delta_nll, 8),
        "ppl_fp32": round(guard_res.ppl_fp32, 6),
        "ppl_nf4": round(guard_res.ppl_nf4, 6),
        "ppl_ctrl": round(guard_res.ppl_ctrl, 6),
        "ppl_reduction_pct": round(guard_res.ppl_reduction_pct, 6),
        "rho_rec": round(guard_res.rho_rec, 6),
        "nll_recovery_ratio": round(guard_res.nll_recovery_ratio, 6),
        "ece_delta_pct": round(guard_res.ece_delta_pct, 6),
        "domains_improved": guard_res.domains_improved,
        "num_domains": guard_res.num_domains,
        "max_domain_regression_pct": round(guard_res.max_domain_regression_pct_observed, 6),
        "rollback_fraction": guard_res.rollback_fraction,
        "exact_bitwise_rollback_max_err": rollback_max_err,
        "per_domain_relative_delta_pct": {
            k: round(v, 6) for k, v in sorted(guard_res.per_domain_relative_delta_pct)
        },
    }
    if storage_summary is not None:
        synthesized["storage_report"] = storage_summary

    summary_sha256 = compute_canonical_sha256(synthesized)
    return VaultReconciliationReceipt(
        status="vault_reconciled",
        valid=True,
        lock_verdict=effective_verdict,
        selected_winner=winner_str,
        summary_missing=summary_missing,
        archive_empty=archive_empty,
        archive_entry_count=archive_entry_count,
        lock_sha256=lock_sha256,
        summary_sha256=summary_sha256,
        guard_ok=guard_res.guard_ok,
        rollback_fraction=guard_res.rollback_fraction,
        anse_penalty_energy=0.0 if guard_res.guard_ok else ANSE_MAXIMUM_PAIN,
        charter_cost_policy=CHARTER_COST_POLICY,
        quarantine_reasons=(),
        synthesized_summary=synthesized,
    )


def verify_reconciled_vault_receipt(receipt: VaultReconciliationReceipt) -> bool:
    """Verify cryptographic SHA-256 integrity and structural coherence of a reconciled receipt."""
    if receipt.status != "vault_reconciled" or not receipt.valid or receipt.synthesized_summary is None:
        return False
    if not _SHA256_HEX_RE.match(receipt.lock_sha256) or not _SHA256_HEX_RE.match(receipt.summary_sha256):
        return False
    if receipt.synthesized_summary.get("lock_sha256") != receipt.lock_sha256:
        return False
    expected_digest = compute_canonical_sha256(receipt.synthesized_summary)
    return expected_digest == receipt.summary_sha256


# ---------------------------------------------------------------------------
# 6. Integrated Hessian OFC + JS Trust-Region + Multi-Domain Vault Governor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GovernorStepReport:
    """End-to-end step report coupling Rank-d Hessian OFC, JS trust region, and multi-domain guard."""

    object_type: str
    schema: str
    charter_cost_policy: str
    ofc_step: OFCControlStep
    js_trust_region: JSTrustRegionResult
    guard_verdict: MultiDomainGuardVerdict
    report_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize integrated governor step report to canonical JSON-compatible dict."""
        return {
            "object": self.object_type,
            "schema": self.schema,
            "charter_cost_policy": self.charter_cost_policy,
            "ofc_step": self.ofc_step.to_dict(),
            "js_trust_region": self.js_trust_region.to_dict(),
            "guard_verdict": self.guard_verdict.to_dict(),
            "report_sha256": self.report_sha256,
        }


class HessianOFCJSVaultGovernor:
    """Unified governor combining Rank-d Hessian OFC, JS trust-region damping, and multi-domain guard."""

    def __init__(
        self,
        ofc_controller: RankDHessianOFCController | None = None,
        domain_guard: MultiDomainOFCGuard | None = None,
        *,
        tau_js: float = 0.10,
    ) -> None:
        self.ofc_controller = ofc_controller if ofc_controller is not None else RankDHessianOFCController()
        self.domain_guard = domain_guard if domain_guard is not None else MultiDomainOFCGuard()
        self.tau_js = _require_positive_float(tau_js, "tau_js")

    def govern_step(
        self,
        *,
        x_t: Sequence[float] | np.ndarray,
        hessian: Sequence[Sequence[float]] | np.ndarray,
        logits_base: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
        delta_logits: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
        baseline_domain_nll: Mapping[str, float],
        candidate_domain_nll: Mapping[str, float],
        baseline_ece: float,
        candidate_ece: float,
        fp32_macro_nll: float | None = None,
    ) -> GovernorStepReport:
        """Execute one governed Hessian OFC + JS trust-region + multi-domain safety step."""
        ofc_step = self.ofc_controller.compute_control(x_t, hessian)
        js_res = apply_js_trust_region_norm(logits_base, delta_logits, self.tau_js)
        guard_res = self.domain_guard.evaluate(
            baseline_domain_nll,
            candidate_domain_nll,
            baseline_ece=baseline_ece,
            candidate_ece=candidate_ece,
            fp32_macro_nll=fp32_macro_nll,
            candidate_gain=ofc_step.u_raw,
        )
        body = {
            "object": GOVERNOR_STEP_OBJECT,
            "schema": GOVERNOR_SCHEMA,
            "charter_cost_policy": CHARTER_COST_POLICY,
            "ofc_step": ofc_step.to_dict(),
            "js_trust_region": js_res.to_dict(),
            "guard_verdict": guard_res.to_dict(),
        }
        digest = compute_canonical_sha256(body)
        return GovernorStepReport(
            object_type=GOVERNOR_STEP_OBJECT,
            schema=GOVERNOR_SCHEMA,
            charter_cost_policy=CHARTER_COST_POLICY,
            ofc_step=ofc_step,
            js_trust_region=js_res,
            guard_verdict=guard_res,
            report_sha256=digest,
        )
